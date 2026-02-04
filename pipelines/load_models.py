
from typing import Tuple
import torch
import torch.nn as nn


class DummyUNet(nn.Module):
    """
    Minimal placeholder for Stable Diffusion U-Net.

    Mimics the forward interface used during diffusion inference.
    """

    def __init__(self, latent_channels: int = 4):
        super().__init__()
        self.latent_channels = latent_channels

        self.conv = nn.Conv2d(
            latent_channels,
            latent_channels,
            kernel_size=3,
            padding=1
        )

    def forward(
        self,
        latents: torch.Tensor,
        timestep: int,
        encoder_hidden_states: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Forward pass placeholder.

        Args:
            latents (torch.Tensor): Latent tensor (B, C, H, W)
            timestep (int): Diffusion timestep
            encoder_hidden_states (torch.Tensor): Text conditioning

        Returns:
            torch.Tensor: Updated latent tensor
        """
        return self.conv(latents)


class DummyControlNet(nn.Module):
    """
    Minimal placeholder for ControlNet.

    Encodes spatial conditioning (e.g., mask, edges) and
    injects control signals into the diffusion model.
    """

    def __init__(self):
        super().__init__()

    def forward(self, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Forward pass placeholder.

        Args:
            conditioning (torch.Tensor): Spatial conditioning input

        Returns:
            torch.Tensor: Control features
        """
        return conditioning


def load_models(
    device: str | None = None
) -> Tuple[nn.Module, nn.Module]:
    """
    Loads diffusion model components for generative fill.

    Args:
        device (str | None): Device identifier

    Returns:
        Tuple[nn.Module, nn.Module]:
            - U-Net model
            - ControlNet model
    """

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # Instantiate placeholder models
    unet = DummyUNet().to(device)
    controlnet = DummyControlNet().to(device)

    # Freeze parameters for inference-only usage
    for param in unet.parameters():
        param.requires_grad = False

    for param in controlnet.parameters():
        param.requires_grad = False

    unet.eval()
    controlnet.eval()

    print("[Models] Loaded Stable Diffusion U-Net (frozen)")
    print("[Models] Loaded ControlNet (frozen)")

    return unet, controlnet