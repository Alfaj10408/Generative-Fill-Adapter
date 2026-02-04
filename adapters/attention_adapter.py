"""
Attention Adapter Module

Implements a lightweight attention adapter that can be injected into
diffusion U-Net attention blocks to modulate style and conditioning
during inference.

This design mirrors adapter-based approaches used in Stable Diffusion
fine-tuning and ControlNet-style conditioning, without modifying
the base model weights.

NOTE:
This module focuses on architectural structure and conditioning logic.
"""

from typing import Optional
import torch
import torch.nn as nn


class AttentionAdapter(nn.Module):
    """
    Adapter module for attention feature modulation.

    Injected into cross-attention layers to condition generation
    on auxiliary signals (e.g., text, mask, style).
    """

    def __init__(
        self,
        hidden_dim: int,
        adapter_dim: int = 128,
        scale: float = 1.0
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.adapter_dim = adapter_dim
        self.scale = scale

        self.down_proj = nn.Linear(hidden_dim, adapter_dim, bias=False)
        self.non_linearity = nn.GELU()
        self.up_proj = nn.Linear(adapter_dim, hidden_dim, bias=False)

        # Initialize adapter weights to near-zero to preserve base behavior
        nn.init.zeros_(self.up_proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Applies adapter-based modulation to attention hidden states.

        Args:
            hidden_states (torch.Tensor): Attention activations (B, N, D)
            conditioning (Optional[torch.Tensor]): Conditioning embedding

        Returns:
            torch.Tensor: Modulated hidden states
        """

        residual = hidden_states

        x = self.down_proj(hidden_states)
        x = self.non_linearity(x)

        if conditioning is not None:
            # Broadcast conditioning to token dimension
            cond = conditioning.unsqueeze(1)
            x = x + cond

        x = self.up_proj(x)

        return residual + self.scale * x


class AttentionAdapterController:
    """
    Utility class to manage multiple attention adapters across a diffusion U-Net.
    """

    def __init__(self):
        self.adapters = []

    def register_adapter(self, adapter: AttentionAdapter):
        """
        Registers an attention adapter.

        Args:
            adapter (AttentionAdapter): Adapter module
        """
        self.adapters.append(adapter)

    def set_scale(self, scale: float):
        """
        Updates scaling factor for all adapters.

        Args:
            scale (float): Adapter strength
        """
        for adapter in self.adapters:
            adapter.scale = scale
