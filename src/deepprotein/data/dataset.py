from typing import List, Optional, Union

import torch
from torch.utils.data import Dataset


class ProteinDataset(Dataset):
    """
    Dataset for protein sequences.
    """

    def __init__(
        self,
        sequences: List[str],
        labels: Optional[List[int]] = None,
        tokenizer=None,
        max_length: int = 512,
    ):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        sequence = sequence.strip()

        # Tokenize
        tokenized = self.tokenizer(
            sequence,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item


class NucleotideDataset(ProteinDataset):
    """
    Dataset for nucleotide sequences.
    """

    def __getitem__(self, idx):
        sequence = self.sequences[idx]
        sequence = sequence.strip()

        # translate to dna sequence
        from Bio.Seq import Seq

        sequence = str(Seq(sequence).translate())

        # Tokenize
        tokenized = self.tokenizer(
            sequence,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item
