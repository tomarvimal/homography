#!/usr/bin/env python3
"""
GPU Memory Profiling and Management

This module provides utilities for profiling GPU memory usage and determining
optimal batch sizes for inference based on available GPU memory.

Author: Lashuk1729
Date: 2025
"""

import torch
from typing import Dict, Optional
from torchvision import transforms
from utils.preprocess import preprocess_image, resize_inputs, infer_output


def profile_gpu_memory(device, model, test_image_path: str) -> Dict[str, float]:
    """
    Profile GPU memory usage for batch size calculation.

    Args:
        device: PyTorch device (e.g., cuda:0)
        model: The neural network model
        test_image_path (str): Path to a test image

    Returns:
        Dict[str, float]: Dictionary containing:
            - total_vram: Total GPU memory in bytes
            - model_memory: Memory used by model in bytes
            - per_frame_memory: Memory per frame inference in bytes
            - available_memory: Available memory after model in bytes

    Raises:
        RuntimeError: If GPU profiling fails or CUDA is not available
        ValueError: If test_image_path is not provided
    """
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU profiling requires CUDA-enabled GPU")

        # Get total GPU memory
        total_vram = torch.cuda.get_device_properties(device).total_memory

        # Measure baseline (model memory)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
        baseline_memory = torch.cuda.memory_allocated(device)

        # Load a test image for memory profiling
        if test_image_path is None:
            raise ValueError("test_image_path must be provided for profiling")

        # Reset peak memory stats before test
        torch.cuda.reset_peak_memory_stats(device)

        # Measure memory before loading image
        mem_before_image = torch.cuda.memory_allocated(device)

        # Run test inference with single frame
        image_tensor = preprocess_image(test_image_path)
        image_tensor = image_tensor.unsqueeze(0).to(device)

        # Convert input to FP16 if model is FP16
        if next(model.parameters()).dtype == torch.float16:
            image_tensor = image_tensor.half()

        image_tensor = resize_inputs(image_tensor, target_size=(540, 960))

        # Run inference (keep on GPU to measure actual GPU memory)
        outputs = infer_output(model, image_tensor, enable_amp=False)
        torch.cuda.synchronize(device)  # Ensure operation completes

        # Measure peak memory (this includes intermediate activations)
        peak_memory_single = torch.cuda.max_memory_allocated(device)

        # Cleanup and test batch scaling
        del image_tensor, outputs
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        # Force PyTorch to release all cached memory
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

        # Reset memory stats to get clean measurement
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.reset_accumulated_memory_stats(device)

        # Test with batch size 2
        test_batch_size = 2
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.reset_accumulated_memory_stats(device)

        # Load and stack 2 copies of the same image
        test_tensors = []
        for _ in range(test_batch_size):
            img_tensor = preprocess_image(test_image_path)
            test_tensors.append(img_tensor)

        batch_tensor = torch.stack(test_tensors).to(device)
        batch_tensor = resize_inputs(batch_tensor, target_size=(540, 960))

        # Convert batch to FP16 if model is FP16
        if next(model.parameters()).dtype == torch.float16:
            batch_tensor = batch_tensor.half()

        # Run inference on batch
        batch_outputs = infer_output(model, batch_tensor, enable_amp=False)
        torch.cuda.synchronize(device)

        peak_memory_batch = torch.cuda.max_memory_allocated(device)

        # Calculate per-frame incremental memory
        incremental_memory = (peak_memory_batch - peak_memory_single) / (test_batch_size - 1)
        per_frame_memory = incremental_memory

        # Cleanup batch test
        del batch_tensor, batch_outputs, test_tensors
        torch.cuda.empty_cache()

        # Calculate available memory
        available_memory = total_vram - baseline_memory

        print(f"GPU Memory: {total_vram / (1024**3):.1f} GB total, "
              f"{available_memory / (1024**3):.1f} GB available")

        return {
            'total_vram': total_vram,
            'model_memory': baseline_memory,
            'per_frame_memory': per_frame_memory,
            'available_memory': available_memory
        }

    except Exception as e:
        print(f"Error profiling GPU memory: {e}")
        raise
