#!/usr/bin/env python3
"""
Batch Processing Utilities

This module provides utilities for batch processing frames, including batch size
determination, image loading, and single/batch frame inference.

Author: Lashuk1729
Date: 2025
"""

import time
import torch
import math
from typing import List, Tuple, Optional, Any, Dict
from collections import OrderedDict
from torchvision import transforms
from utils.preprocess import load_image, preprocess_image, resize_inputs, infer_output
from utils.keypoint_decoder import (
    get_keypoints_from_heatmap_batch_maxpool,
    scale_keypoints_to_original_image
)

# --- ad hoc sub-profiling for process_frame_batch (added for diagnostics) --
PROF_BREAKDOWN = {
    "image_load_decode_s": 0.0,
    "to_tensor_stack_s": 0.0,
    "to_device_resize_s": 0.0,
    "gpu_inference_s": 0.0,
    "keypoint_decode_s": 0.0,
    "postprocess_python_s": 0.0,
    "n_batches": 0,
}
# -----------------------------------------------------------------------


def determine_optimal_batch_size(requested_batch_size: Optional[int] = None,
                                 max_gpu_memory_gb: Optional[float] = None,
                                 round_to_power_of_2: bool = False,
                                 gpu_profile: Optional[Dict[str, float]] = None,
                                 test_image_path: Optional[str] = None,
                                 device=None,
                                 model=None) -> int:
    """
    Determine optimal batch size with automatic fallback on OOM.

    This function implements a hybrid approach that supports three modes:
    1. Fixed batch size: User specifies batch size, validates with fallback
    2. Memory-based: User specifies memory budget, calculates batch size
    3. Auto mode: Uses 85% of available GPU memory

    Args:
        requested_batch_size (Optional[int]): User-specified batch size
        max_gpu_memory_gb (Optional[float]): Maximum GPU memory budget in GB
        round_to_power_of_2 (bool): Whether to round batch size to power of 2
        gpu_profile (Optional[Dict[str, float]]): GPU profiling results
        test_image_path (Optional[str]): Path to test image for validation
        device: PyTorch device
        model: The neural network model

    Returns:
        int: Validated optimal batch size

    Raises:
        RuntimeError: If no working batch size can be found
        ValueError: If gpu_profile or test_image_path not provided
    """
    try:
        if gpu_profile is None:
            raise ValueError("gpu_profile must be provided")
        if test_image_path is None:
            raise ValueError("test_image_path must be provided for validation")

        # Step 1: Calculate initial batch size based on mode
        if max_gpu_memory_gb is not None:
            # Method 1: Calculate from memory budget
            safe_memory = max_gpu_memory_gb * 0.85  # 15% safety margin
            model_memory_gb = gpu_profile['model_memory'] / (1024**3)
            available = safe_memory - model_memory_gb
            per_frame_gb = gpu_profile['per_frame_memory'] / (1024**3)
            raw_batch = available / per_frame_gb

            if round_to_power_of_2:
                initial_batch_size = 2 ** int(math.log2(raw_batch))
            else:
                initial_batch_size = int(raw_batch)

        else:
            # Method 3: Auto mode - use 85% of available memory
            available_gb = gpu_profile['available_memory'] / (1024**3) * 0.85
            per_frame_gb = gpu_profile['per_frame_memory'] / (1024**3)
            raw_batch = available_gb / per_frame_gb

            if round_to_power_of_2:
                initial_batch_size = 2 ** int(math.log2(raw_batch))
            else:
                initial_batch_size = int(raw_batch)

        if requested_batch_size is not None:
            # Method 2: User specified batch size
            initial_batch_size = requested_batch_size

        # Ensure batch size is at least 1
        initial_batch_size = max(1, initial_batch_size)

        # Step 2: Create fallback sequence
        # Include common power-of-2 sizes and the calculated size
        fallback_candidates = [initial_batch_size, 16, 8, 4, 2, 1]
        # Remove duplicates, keep only sizes <= initial, sort descending
        fallback_sizes = sorted(
            set([s for s in fallback_candidates if s <= initial_batch_size]),
            reverse=True
        )

        print(f"Testing batch sizes: {fallback_sizes}")

        # Step 3: Validate with actual inference test
        for batch_size in fallback_sizes:
            try:
                print(f"  Testing batch_size={batch_size}...", end=" ")

                # Create test batch by duplicating test image
                test_paths = [test_image_path] * batch_size

                # Test by loading and running inference
                loaded_images = []
                for path in test_paths:
                    img = load_image(path)
                    loaded_images.append(img)

                # Preprocess batch
                test_tensors = []
                for img in loaded_images:
                    tensor = transforms.ToTensor()(img)
                    test_tensors.append(tensor)

                batch_tensor = torch.stack(test_tensors).to(device)
                batch_tensor = resize_inputs(batch_tensor, target_size=(540, 960))

                # Convert to FP16 if model is FP16
                if next(model.parameters()).dtype == torch.float16:
                    batch_tensor = batch_tensor.half()

                # Run test inference
                outputs = infer_output(model, batch_tensor, enable_amp=False)

                # Cleanup
                del batch_tensor, outputs, test_tensors, loaded_images
                torch.cuda.empty_cache()

                print(f"✓ Success!")
                print(f"\n  Final batch_size: {batch_size}")
                return batch_size

            except torch.cuda.OutOfMemoryError:
                print(f"✗ OOM")
                torch.cuda.empty_cache()
                continue
            except Exception as e:
                print(f"✗ Error: {e}")
                torch.cuda.empty_cache()
                continue

        # If all sizes failed
        raise RuntimeError("Could not find a working batch size - "
                         "all attempts resulted in OOM or errors")

    except Exception as e:
        print(f"Error determining batch size: {e}")
        raise


def load_images_batch(image_paths: List[str]) -> List[Tuple[Any, Tuple[int, int], str]]:
    """
    Load multiple images at once for batch processing.

    Args:
        image_paths (List[str]): List of image file paths to load

    Returns:
        List[Tuple[Image, Tuple[int, int], str]]: List of tuples containing:
            - PIL Image object
            - Original size (width, height)
            - Image path

    Raises:
        Exception: If image loading fails
    """
    try:
        loaded_images = []
        for path in image_paths:
            try:
                img = load_image(path)
                orig_size = img.size  # (width, height)
                loaded_images.append((img, orig_size, path))
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
                continue

        return loaded_images

    except Exception as e:
        print(f"Error in load_images_batch: {e}")
        raise


def process_frame_batch(image_paths: List[str], device, model,
                        min_confidence: float = 0.3) -> List[Tuple[OrderedDict, Tuple[int, int], Any]]:
    """
    Process multiple frames in one GPU call for maximum efficiency.

    This is the CORE optimization that provides 9-10× speedup by:
    1. Loading all images in the batch
    2. Stacking them into a single tensor
    3. Running ONE GPU inference call for the entire batch
    4. Extracting keypoints for all frames at once

    Args:
        image_paths (List[str]): List of image file paths to process
        device: PyTorch device
        model: The neural network model
        min_confidence (float): Minimum confidence threshold for keypoint detection

    Returns:
        List[Tuple[OrderedDict, Tuple[int, int], Image]]: List of tuples containing:
            - keypoints_dict: Detected keypoints for the frame
            - orig_size: Original image size (width, height)
            - original_img: Original PIL image

    Raises:
        Exception: If batch processing fails
    """
    try:
        _t0 = time.perf_counter()
        # Step 1: Load all images in the batch
        loaded_images = load_images_batch(image_paths)

        if not loaded_images:
            return []
        _t1 = time.perf_counter()

        # Step 2: Preprocess all images to tensors
        tensors = []
        original_imgs = []
        orig_sizes = []

        for img, orig_size, path in loaded_images:
            # Convert PIL image to tensor
            tensor = transforms.ToTensor()(img)
            tensors.append(tensor)
            original_imgs.append(img)
            orig_sizes.append(orig_size)

        # Step 3: Stack into batch tensor (N, 3, H, W)
        batch_tensor = torch.stack(tensors)
        _t2 = time.perf_counter()

        # Step 4: Move to device and resize
        batch_tensor = batch_tensor.to(device)
        batch_tensor = resize_inputs(batch_tensor, target_size=(540, 960))

        # Convert to FP16 if model is FP16
        if next(model.parameters()).dtype == torch.float16:
            batch_tensor = batch_tensor.half()
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        _t3 = time.perf_counter()

        # Step 5: Run inference ONCE for entire batch (KEY OPTIMIZATION!)
        outputs = infer_output(model, batch_tensor, enable_amp=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        _t4 = time.perf_counter()

        # Decode keypoints ON GPU (fp16) instead of moving the full heatmap to
        # CPU first: PyTorch's CPU fp16 kernels for max_pool2d/topk have no
        # native half-precision path and fall back to slow scalar loops, so
        # doing this on GPU (where fp16 is fast/tensor-core-accelerated) and
        # only pulling the tiny final keypoint arrays to CPU (which the
        # function already does internally) avoids that CPU-fp16 penalty.
        heatmaps_gpu = outputs.detach()
        keypoints_batch = get_keypoints_from_heatmap_batch_maxpool(
            heatmaps_gpu[:, :-1],  # Remove last channel
            return_scores=True,
            max_keypoints=3,
            min_keypoint_pixel_distance=1,
            scale=1
        )
        heatmaps = heatmaps_gpu  # keep downstream .shape usage working
        _t5 = time.perf_counter()

        # Step 7: Process results for each frame in the batch
        batch_results = []
        heatmap_size = (heatmaps.shape[2], heatmaps.shape[3])

        for idx in range(len(loaded_images)):
            # Scale keypoints to original image size
            frame_keypoints = keypoints_batch[idx]
            scaled_keypoints = scale_keypoints_to_original_image(
                [frame_keypoints], heatmap_size, orig_sizes[idx]
            )

            # Filter keypoints by confidence
            keypoints_dict = OrderedDict()
            for channel_idx, channel_keypoints in enumerate(scaled_keypoints[0]):
                if not channel_keypoints:
                    continue

                best_keypoint = max(channel_keypoints, key=lambda kp: kp[2])
                x, y, score = best_keypoint

                if score >= min_confidence:
                    keypoints_dict[channel_idx] = {
                        'coordinates': (x, y),
                        'score': score
                    }

            batch_results.append((keypoints_dict, orig_sizes[idx], original_imgs[idx]))
        _t6 = time.perf_counter()

        PROF_BREAKDOWN["image_load_decode_s"] += (_t1 - _t0)
        PROF_BREAKDOWN["to_tensor_stack_s"] += (_t2 - _t1)
        PROF_BREAKDOWN["to_device_resize_s"] += (_t3 - _t2)
        PROF_BREAKDOWN["gpu_inference_s"] += (_t4 - _t3)
        PROF_BREAKDOWN["keypoint_decode_s"] += (_t5 - _t4)
        PROF_BREAKDOWN["postprocess_python_s"] += (_t6 - _t5)
        PROF_BREAKDOWN["n_batches"] += 1

        return batch_results

    except Exception as e:
        print(f"Error in process_frame_batch: {e}")
        raise


def process_single_frame(image_path: str, device, model,
                        min_confidence: float = 0.3) -> Tuple[OrderedDict, Tuple, Any]:
    """
    Process a single frame to detect keypoints.

    NOTE: This method is kept for debugging and testing purposes.
    For production inference, use process_frame_batch() which provides 9-10× speedup.
    This will be removed once batch processing is fully validated.

    Args:
        image_path (str): Path to the image file
        device: PyTorch device
        model: The neural network model
        min_confidence (float): Minimum confidence threshold for keypoint detection

    Returns:
        Tuple[OrderedDict, Tuple, Image.Image]: Keypoints dictionary, original image size,
                                                 and original image

    Raises:
        Exception: If frame processing fails
    """
    try:
        # Load and preprocess image
        original_img = load_image(image_path)
        orig_size = original_img.size

        image_tensor = preprocess_image(image_path)
        image_tensor = image_tensor.unsqueeze(0).to(device)
        image_tensor = resize_inputs(image_tensor, target_size=(540, 960))

        # Convert to FP16 if model is FP16
        if next(model.parameters()).dtype == torch.float16:
            image_tensor = image_tensor.half()

        # Run inference
        _t_inf0 = time.perf_counter()
        outputs = infer_output(model, image_tensor, enable_amp=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        _t_inf1 = time.perf_counter()

        # Decode on GPU (fp16) instead of moving to CPU first — see
        # process_frame_batch for why: CPU fp16 max_pool2d/topk have no
        # native half-precision path and are dramatically slower than the
        # GPU fp16 equivalent.
        heatmaps = outputs.detach()
        keypoints = get_keypoints_from_heatmap_batch_maxpool(
            heatmaps[:, :-1],
            return_scores=True,
            max_keypoints=3,
            min_keypoint_pixel_distance=1,
            scale=1
        )
        _t_dec1 = time.perf_counter()
        PROF_BREAKDOWN["gpu_inference_s"] += (_t_inf1 - _t_inf0)
        PROF_BREAKDOWN["keypoint_decode_s"] += (_t_dec1 - _t_inf1)
        PROF_BREAKDOWN["n_batches"] += 1

        # Scale keypoints to original image size
        batch_keypoints = keypoints[0]
        heatmap_size = (heatmaps.shape[2], heatmaps.shape[3])
        scaled_keypoints = scale_keypoints_to_original_image(
            [batch_keypoints], heatmap_size, orig_size
        )

        # Filter keypoints by confidence
        keypoints_dict = OrderedDict()
        for channel_idx, channel_keypoints in enumerate(scaled_keypoints[0]):
            if not channel_keypoints:
                continue

            best_keypoint = max(channel_keypoints, key=lambda kp: kp[2])
            x, y, score = best_keypoint

            if score >= min_confidence:
                keypoints_dict[channel_idx] = {
                    'coordinates': (x, y),
                    'score': score
                }

        return keypoints_dict, orig_size, original_img

    except Exception as e:
        print(f"Error processing frame {image_path}: {e}")
        raise
