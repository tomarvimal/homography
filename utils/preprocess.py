import os
import yaml
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from typing import Tuple

from model.cls_hrnet import get_cls_net

def get_device() -> torch.device:
    """Returns available device ('cuda' or 'cpu')."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    return device

def load_model(checkpoint_path: str, model: nn.Module) -> nn.Module:
    """
    Loads the saved model weights from checkpoint.

    Args:
        checkpoint_path (str): Path to the model checkpoint.
        model (nn.Module): Model to load weights into.

    Returns:
        nn.Module: Model with loaded weights.
        
    Raises:
        FileNotFoundError: If checkpoint file doesn't exist.
        RuntimeError: If model state dict can't be loaded.
    """
    try:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
        device = get_device()
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"Model loaded successfully from {checkpoint_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def infer(model: nn.Module, image_tensor: torch.Tensor) -> torch.Tensor:
    """
    Runs inference on the input image tensor.

    Args:
        model (nn.Module): Model to run inference.
        image_tensor (torch.Tensor): Input image tensor.

    Returns:
        torch.Tensor: Model output.
        
    Raises:
        RuntimeError: If inference fails.
    """
    try:
        with torch.no_grad():
            output = model(image_tensor)
        return output
    except Exception as e:
        print(f"Error during inference: {e}")
        raise

def resize_inputs(inputs: torch.Tensor, target_size: Tuple[int, int] = (540, 960)) -> torch.Tensor:
    """
    Resize inputs if they don't match the target size using native PyTorch operations.

    Args:
        inputs (torch.Tensor): Input tensor of shape (B, C, H, W).
        target_size (tuple): Desired size (height, width).

    Returns:
        torch.Tensor: Resized tensor.
    """
    try:
        _, _, h, w = inputs.shape
        if (h, w) != target_size:
            # Use torch.nn.functional.interpolate for efficient GPU-based resizing
            # This keeps everything on GPU and processes the entire batch at once
            inputs = torch.nn.functional.interpolate(
                inputs,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        return inputs
    except Exception as e:
        print(f"Error resizing inputs: {e}")
        raise

def load_image(image_path: str) -> Image.Image:
    """
    Loads an image from disk and converts to RGB.

    Args:
        image_path (str): Path to the image.

    Returns:
        Image.Image: Loaded image.
        
    Raises:
        FileNotFoundError: If image file doesn't exist.
        IOError: If image can't be opened.
    """
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        return Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        raise

def preprocess_image(image_path: str) -> torch.Tensor:
    """
    Loads and preprocesses the image for model input.

    Args:
        image_path (str): Path to the image.

    Returns:
        torch.Tensor: Preprocessed image tensor.
        
    Raises:
        FileNotFoundError: If image file doesn't exist.
        RuntimeError: If preprocessing fails.
    """
    try:
        image = load_image(image_path)
        tensor = transforms.ToTensor()(image)
        return tensor
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        raise

def infer_output(model: nn.Module, image_tensor: torch.Tensor, enable_amp: bool = True) -> torch.Tensor:
    """
    Runs inference on the input image tensor with Automatic Mixed Precision (AMP).

    Args:
        model (nn.Module): Model to run inference.
        image_tensor (torch.Tensor): Input image tensor.
        enable_amp (bool): Whether to enable AMP (default: True).

    Returns:
        torch.Tensor: Model output.
    """
    try:
        # inference_mode is a strict superset of no_grad -- it also skips
        # autograd's version-counter bookkeeping, which no_grad still pays
        # for. Same computation, same output values, just less overhead.
        with torch.inference_mode():
            if enable_amp:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    output = model(image_tensor)
            else:
                output = model(image_tensor)
        return output

    except Exception as e:
        raise

def run_inference(image_path: str, model_config_path: str, checkpoint_path: str) -> torch.Tensor:
    """
    Complete inference pipeline for a single image.

    Args:
        image_path (str): Path to input image.
        model_config_path (str): Path to model config YAML.
        checkpoint_path (str): Path to model checkpoint.

    Returns:
        torch.Tensor: Model predictions.
    """
    try:
        # Initialize device
        device = get_device()
        
        # Load model config
        if not os.path.exists(model_config_path):
            raise FileNotFoundError(f"Config file not found: {model_config_path}")
            
        with open(model_config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        print(f"Loaded config from {model_config_path}")

        # Initialize and load model
        model = get_cls_net(cfg)
        model = load_model(checkpoint_path, model)
        model.to(device)

        # Preprocess image
        image_tensor = preprocess_image(image_path)
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
        image_tensor = resize_inputs(image_tensor)
        image_tensor = image_tensor.to(device)

        # Run inference
        print(f"Running inference on {image_path}")
        output = infer(model, image_tensor)
        
        return output
        
    except Exception as e:
        print(f"Error in inference pipeline: {e}")
        raise

if __name__ == "__main__":
    """Main execution block for running inference on an image."""
    
    # Configuration
    model_config_path = "hrnetv2_w48.yaml"
    checkpoint_path = "f1_model_epoch7_20250613_153902.pt"
    image_path = ""  # Replace with the image path
    
    try:
        # Run inference
        predictions = run_inference(image_path, model_config_path, checkpoint_path)
        print("Inference completed successfully!")
        
    except Exception as e:
        print(f"Failed to run inference: {e}")
        exit(1)
