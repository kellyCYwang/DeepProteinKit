import random
import re

import pandas as pd
from torch.utils.data import Dataset

from .utils import preprocess


class Seq2SeqDataset(Dataset):
    def __init__(
        self,
        fpath: str,
        tokenizer,
        max_len: int = 512,
        input_col: str = "meso_sequence",
        target_col: str = "therm_sequence",
    ):
        super().__init__()
        self.fpath = fpath
        self.tokenizer = tokenizer
        self.max_len = max_len

        df = pd.read_csv(fpath)
        # Filter valid columns if provided, otherwise assume first two or specific names
        if input_col in df.columns and target_col in df.columns:
            self.data = [
                {"input_sequence": row[input_col], "target_sequence": row[target_col]}
                for _, row in df.iterrows()
            ]
        elif "input_sequence" in df.columns and "target_sequence" in df.columns:
            self.data = [
                {
                    "input_sequence": row["input_sequence"],
                    "target_sequence": row["target_sequence"],
                }
                for _, row in df.iterrows()
            ]
        else:
            # Fallback for legacy CSVs
            if "meso_sequence" in df.columns and "therm_sequence" in df.columns:
                self.data = [
                    {
                        "input_sequence": row["meso_sequence"],
                        "target_sequence": row["therm_sequence"],
                    }
                    for _, row in df.iterrows()
                ]
            else:
                raise ValueError(f"Could not find input/target columns in {fpath}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        input_seq = preprocess(self.data[idx]["input_sequence"])
        target_seq = preprocess(self.data[idx]["target_sequence"])

        tokenized_input = self.tokenizer.encode_plus(
            input_seq,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        tokenized_output = self.tokenizer.encode_plus(
            target_seq,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": tokenized_input["input_ids"].squeeze(),
            "attention_mask": tokenized_input["attention_mask"].squeeze(),
            "labels": tokenized_output["input_ids"].squeeze(),
        }


class MaskedSeq2SeqDataset(Dataset):
    def __init__(
        self,
        fpath: str,
        tokenizer,
        max_len: int = 512,
        col_name: str = "therm_sequence",
        mask_prob: float = 0.15,
    ):
        super().__init__()
        self.fpath = fpath
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_prob = mask_prob

        df = pd.read_csv(fpath)
        if col_name in df.columns:
            self.data = list(df[col_name].unique())
        else:
            # Fallback
            self.data = list(df.iloc[:, 0].unique())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Preprocess but keep as list for masking
        raw_seq = self.data[idx]
        # Replace UZOB first
        raw_seq = re.sub(r"[UZOB]", "X", raw_seq)
        input_sequence_list = list(raw_seq)

        masked_sequence = []
        for token in input_sequence_list:
            if random.random() < self.mask_prob:
                # T5 uses <extra_id_0> etc. but simple version uses single sentinel or 0
                # Ideally we should increment sentinels but for now sticking to the reference logic which used <extra_id_0>
                masked_sequence.append("<extra_id_0>")
            else:
                masked_sequence.append(token)

        masked_sequence_str = " ".join(masked_sequence)
        target_sequence_str = " ".join(input_sequence_list)

        tokenized_input = self.tokenizer.encode_plus(
            masked_sequence_str,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        tokenized_output = self.tokenizer.encode_plus(
            target_sequence_str,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": tokenized_input["input_ids"].squeeze(),
            "attention_mask": tokenized_input["attention_mask"].squeeze(),
            "labels": tokenized_output["input_ids"].squeeze(),
        }
