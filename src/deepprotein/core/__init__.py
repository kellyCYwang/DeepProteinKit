# -*- coding: utf-8 -*-
"""
Core Module for DeepProtein

This module contains base classes and core utilities for the DeepProtein toolkit.
"""

from .base_dataset import BaseDataset, DatasetConfig
from .base_model import BaseModel, ModelConfig

__all__ = ["BaseModel", "ModelConfig", "BaseDataset", "DatasetConfig"]
