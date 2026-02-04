"""
Image Utilities Module

Provides helper functions for loading, preprocessing, and saving
images and masks used in mask-conditional generative fill pipelines.

These utilities are designed to support Stable Diffusion /
ControlNet-style workflows.
"""

from typing import Tuple
import torch
import numpy as np
from PIL import Image


def load_image(
    image_path: str,
    target_size: Tuple[int, int] = (512, 512)
) -> torch.Tensor:
    """
    Loads an image from disk and converts it to a tensor.

    Args:
        image_path (str): Path to input image
        target_size (Tuple[int, int]): Resize dimensions

    Returns:
        torch.Tensor: Image tensor (1, 3, H, W), normalized to [0, 1]
    """

    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size)

    img_np = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)

    return img_tensor


def load_mask(
    mask_path: str,
    target_size: Tuple[int, int] = (512, 512)
) -> torch.Tensor:
    """
    Loads a binary mask from disk.

    White (255) indicates editable regions.
    Black (0) indicates preserved regions.

    Args:
        mask_path (str): Path to mask image
        target_size (Tuple[int, int]): Resize dimensions

    Returns:
        torch.Tensor: Binary mask tensor (H, W)
    """

    mask = Image.open(mask_path).convert("L")
    mask = mask.resize(target_size)

    mask_np = np.array(mask)
    mask_bin = (mask_np > 127).astype(np.float32)

    mask_tensor = torch.from_numpy(mask_bin)

    return mask_tensor


def save_image(
    image_tensor: torch.Tensor,
    output_path: str
) -> None:
    """
    Saves an image tensor to disk.

    Args:
        image_tensor (torch.Tensor): Image tensor (1, 3, H, W) or (3, H, W)
        output_path (str): Output file path
    """

    if image_tensor.dim() == 4:
        image_tensor = image_tensor.squeeze(0)

    image_tensor = image_tensor.clamp(0.0, 1.0)
    image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    image_np = (image_np * 255).astype(np.uint8)

    img = Image.fromarray(image_np)
    img.save(output_path)

    print(f"[Image Utils] Saved image to {output_path}")
