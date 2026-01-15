# -*- coding: utf-8 -*-
"""
Base Dataset Class for DeepProtein

This module provides the base class for all protein datasets in the DeepProtein toolkit.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from pydantic import BaseModel as PydanticBaseModel
from torch.utils.data import Dataset

# Set up logging
logger = logging.getLogger(__name__)


class DatasetConfig(PydanticBaseModel):
    """Configuration for protein datasets using Pydantic for validation."""

    data_path: str
    max_seq_length: int = 512
    batch_size: int = 32
    shuffle: bool = True
    num_workers: int = 4
    pin_memory: bool = True

    class Config:
        extra = "allow"


class BaseDataset(Dataset):
    """
    Base class for all protein datasets in DeepProtein.

    This class provides common functionality for protein sequence datasets including:
    - Data loading from various formats (FASTA, CSV, etc.)
    - Sequence preprocessing
    - Batching and shuffling
    - Basic data validation
    """

    def __init__(self, config: Optional[Union[Dict, DatasetConfig]] = None):
        super().__init__()

        # Initialize configuration
        if config is None:
            config = {}
        elif isinstance(config, dict):
            config = DatasetConfig(**config)

        self.config = config
        self.data = []
        self.sequences = []
        self.labels = []

        logger.info(f"Initializing {self.__class__.__name__} with config: {config}")

        # Load data if path is provided
        if hasattr(self.config, "data_path") and self.config.data_path:
            self.load_data(self.config.data_path)

    def load_data(self, data_path: str) -> None:
        """
        Load data from specified path.

        Args:
            data_path: Path to data file (FASTA, CSV, etc.)
        """
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        logger.info(f"Loading data from {data_path}")

        if data_path.suffix.lower() == ".fasta":
            self._load_fasta(data_path)
        elif data_path.suffix.lower() == ".csv":
            self._load_csv(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path.suffix}")

        logger.info(f"Loaded {len(self.data)} samples")

    def _load_fasta(self, fasta_path: Path) -> None:
        """Load data from FASTA file."""
        with open(fasta_path, "r") as f:
            for record in SeqIO.parse(f, "fasta"):
                sequence = str(record.seq)
                if len(sequence) > self.config.max_seq_length:
                    logger.warning(
                        f"Sequence {record.id} exceeds max length ({len(sequence)} > {self.config.max_seq_length}), truncating"
                    )
                    sequence = sequence[: self.config.max_seq_length]

                self.data.append(
                    {
                        "id": record.id,
                        "sequence": sequence,
                        "description": record.description,
                    }
                )
                self.sequences.append(sequence)

    def _load_csv(self, csv_path: Path) -> None:
        """Load data from CSV file."""
        df = pd.read_csv(csv_path)

        # Try to infer sequence and label columns
        sequence_col = None
        label_col = None

        for col in df.columns:
            if "sequence" in col.lower():
                sequence_col = col
            elif "label" in col.lower() or "target" in col.lower():
                label_col = col

        if sequence_col is None:
            raise ValueError("Could not find sequence column in CSV file")

        for _, row in df.iterrows():
            sequence = str(row[sequence_col])
            if len(sequence) > self.config.max_seq_length:
                logger.warning(
                    f"Sequence exceeds max length ({len(sequence)} > {self.config.max_seq_length}), truncating"
                )
                sequence = sequence[: self.config.max_seq_length]

            sample = {"sequence": sequence}

            if label_col:
                sample["label"] = row[label_col]
                self.labels.append(row[label_col])

            self.data.append(sample)
            self.sequences.append(sequence)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample by index."""
        return self.data[idx]

    def get_sequence(self, idx: int) -> str:
        """Get sequence by index."""
        return self.sequences[idx]

    def get_label(self, idx: int) -> Any:
        """Get label by index."""
        if len(self.labels) > 0:
            return self.labels[idx]
        return None

    def preprocess_sequence(self, sequence: str) -> str:
        """
        Preprocess protein sequence.

        Args:
            sequence: Raw protein sequence

        Returns:
            Preprocessed sequence
        """
        # Convert to uppercase
        sequence = sequence.upper()

        # Replace non-standard amino acids with 'X'
        import re

        sequence = re.sub(r"[^ARNDCEQGHILKMFPSTWYVX]", "X", sequence)

        return sequence

    def validate_sequence(self, sequence: str) -> bool:
        """
        Validate protein sequence.

        Args:
            sequence: Protein sequence to validate

        Returns:
            True if sequence is valid, False otherwise
        """
        if not sequence:
            return False

        # Check for invalid characters
        import re

        if re.search(r"[^ARNDCEQGHILKMFPSTWYVX]", sequence.upper()):
            return False

        return True

    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        seq_lengths = [len(seq) for seq in self.sequences]

        return {
            "num_samples": len(self),
            "min_length": min(seq_lengths) if seq_lengths else 0,
            "max_length": max(seq_lengths) if seq_lengths else 0,
            "avg_length": np.mean(seq_lengths) if seq_lengths else 0,
            "std_length": np.std(seq_lengths) if seq_lengths else 0,
            "has_labels": len(self.labels) > 0,
        }

    def __str__(self) -> str:
        """String representation of the dataset."""
        stats = self.get_stats()
        return f"{self.__class__.__name__}(samples={stats['num_samples']}, avg_length={stats['avg_length']:.1f})"

    def __repr__(self) -> str:
        """Detailed string representation of the dataset."""
        return self.__str__()
