# -*- coding: utf-8 -*-
"""
Base Model Class for DeepProtein

This module provides the base class for all protein models in the DeepProtein toolkit.
"""

import logging
from typing import Any, Dict, Optional, Union

import torch
from pydantic import BaseModel as PydanticBaseModel
from torch import nn

# Set up logging
logger = logging.getLogger(__name__)


class ModelConfig(PydanticBaseModel):
    """Configuration for protein models using Pydantic for validation."""

    model_type: str = "base"
    hidden_size: int = 1024
    num_layers: int = 12
    num_attention_heads: int = 16
    dropout: float = 0.1
    max_seq_length: int = 512
    vocab_size: int = 30  # Standard protein vocabulary size

    class Config:
        extra = "allow"


class BaseModel(nn.Module):
    """
    Base class for all protein models in DeepProtein.

    This class provides common functionality for protein sequence models including:
    - Configuration management
    - Device management
    - Model saving/loading
    - Basic training utilities
    """

    def __init__(self, config: Optional[Union[Dict, ModelConfig]] = None):
        super().__init__()

        # Initialize configuration
        if config is None:
            config = {}
        elif isinstance(config, dict):
            config = ModelConfig(**config)

        self.config = config
        self._device = None

        logger.info(f"Initializing {self.__class__.__name__} with config: {config}")

    @property
    def device(self):
        """Get the current device of the model."""
        if self._device is None:
            return (
                next(self.parameters()).device
                if hasattr(self, "_parameters")
                else torch.device("cpu")
            )
        return self._device

    @device.setter
    def device(self, device: torch.device):
        """Set the device for the model."""
        self._device = device
        self.to(device)

    def forward(self, *args, **kwargs) -> Any:
        """Forward pass - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement forward method")

    def save(self, path: str, config_path: Optional[str] = None) -> None:
        """
        Save model and configuration.

        Args:
            path: Path to save the model weights
            config_path: Optional path to save configuration (defaults to path with .config extension)
        """
        # Save model weights
        torch.save(self.state_dict(), path)
        logger.info(f"Model weights saved to {path}")

        # Save configuration
        if config_path is None:
            config_path = f"{path}.config.json"

        with open(config_path, "w") as f:
            f.write(self.config.json())
        logger.info(f"Model configuration saved to {config_path}")

    def load(
        self, path: str, config_path: Optional[str] = None, strict: bool = True
    ) -> None:
        """
        Load model weights and configuration.

        Args:
            path: Path to load model weights from
            config_path: Optional path to load configuration from
            strict: Whether to enforce strict loading of model weights
        """
        # Load model weights
        state_dict = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict, strict=strict)
        logger.info(f"Model weights loaded from {path}")

        # Load configuration if provided
        if config_path:
            import json

            with open(config_path, "r") as f:
                config_dict = json.load(f)
            self.config = ModelConfig(**config_dict)
            logger.info(f"Model configuration loaded from {config_path}")

    def to_device(self, device: Optional[Union[str, torch.device]] = None) -> None:
        """Move model to specified device."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if isinstance(device, str):
            device = torch.device(device)

        self.device = device
        logger.info(f"Model moved to {device}")

    def get_device_info(self) -> str:
        """Get information about the current device."""
        device = self.device
        if device.type == "cuda":
            return f"CUDA device: {torch.cuda.get_device_name(device.index)} (Memory: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB)"
        else:
            return f"CPU device: {device}"

    def __str__(self) -> str:
        """String representation of the model."""
        return f"{self.__class__.__name__}(config={self.config}, device={self.get_device_info()})"

    def __repr__(self) -> str:
        """Detailed string representation of the model."""
        return self.__str__()
