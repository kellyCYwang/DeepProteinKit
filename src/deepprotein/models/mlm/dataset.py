import pickle
import random
import re
from typing import List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset


class MLMDataset(Dataset):
    """
    Dataset for Masked Language Modeling.
    Supports loading from list of sequences or legacy pickle files with task/mask info.
    """

    def __init__(
        self,
        data: Union[List[str], List[Tuple]],
        tokenizer,
        max_len: int = 512,
        mask_idxes: Optional[List[List[int]]] = None,
        mode: str = "train",
        random_mask: bool = True,
    ):
        """
        data: List of strings (sequences) OR List of tuples (sequence, dataset_id, task_id)
        """
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_idxes = mask_idxes
        self.mode = mode
        self.random_mask = random_mask

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Check if item is tuple (sequence, dataset_id, task_id) or just sequence
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            sequence, dataset_id, task_id = item[0], item[1], item[2]
            # Mapping from legacy code
            # DATASET_MAPPING = {"sp":1, "tr":0}
            # TASK_MAPPING = {"therm":1, "meso":0}
            # We assume inputs are already mapped or strings.
            # For safety, let's map strings if they match
            if task_id == "therm":
                task_id = 1
            elif task_id == "meso":
                task_id = 0

            if dataset_id == "sp":
                dataset_id = 1
            elif dataset_id == "tr":
                dataset_id = 0

        else:
            sequence = item
            dataset_id = 0  # default
            task_id = 0  # default

        # Preprocess
        sequence = re.sub(r"[UZOB]", "X", sequence)
        sequence = " ".join(list(sequence))

        tokenized = self.tokenizer(
            sequence, truncation=True, padding="max_length", max_length=self.max_len
        )
        input_ids = torch.tensor(tokenized["input_ids"], dtype=torch.long)
        labels = input_ids.clone()

        # Custom Masking Logic (from legacy code)
        if self.mask_idxes and idx < len(self.mask_idxes):
            masks = self.mask_idxes[idx]
            # 80% replace with [MASK], 10% random, 10% original
            for i in masks:
                if i >= self.max_len:
                    continue  # skip if out of bounds

                p = random.random()
                if p <= 0.8:
                    input_ids[i] = self.tokenizer.mask_token_id
                elif p <= 0.9 and self.mode == "train":
                    input_ids[i] = random.randint(5, len(self.tokenizer) - 1)

            # Set labels: only calculate loss on masked tokens
            # We create a mask for labels where unmasked tokens are -100
            mask_tensor = torch.zeros_like(labels, dtype=torch.bool)
            for i in masks:
                if i < self.max_len:
                    mask_tensor[i] = True
            labels[~mask_tensor] = -100

        elif not self.mask_idxes and self.random_mask:
            # If no pre-computed masks, let DataCollator handle it usually,
            # but if we want to do it here (as per legacy code option):
            # The legacy code actually used DataCollatorForLanguageModeling when random_mask=True
            # So we just return input_ids and let Collator handle masking if labels are not set.
            # However, if we return labels=input_ids, DataCollatorForLanguageModeling will overwrite them.
            pass

        return {
            "input_ids": input_ids,
            "attention_mask": torch.tensor(
                tokenized["attention_mask"], dtype=torch.long
            ),
            "labels": labels,
            "task_ids": torch.tensor(task_id, dtype=torch.long),
            "dataset_ids": torch.tensor(dataset_id, dtype=torch.long),
        }


def load_legacy_pickle(fpath: str) -> pd.DataFrame:
    with open(fpath, "rb") as f:
        df = pickle.load(f)
        # Filter None masks
        if "mask_idxes" in df.columns:
            df = df[df["mask_idxes"] != (None, None)]
    return df
