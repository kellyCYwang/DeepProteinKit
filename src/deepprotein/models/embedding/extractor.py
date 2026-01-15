import gc
import re
from typing import Dict, List, Optional, Union

import h5py
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, T5EncoderModel, T5Tokenizer


class ProteinEmbeddingExtractor:
    def __init__(self, model_name_or_path: str, device: str = None):
        self.model_name = model_name_or_path
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Loading model {model_name_or_path} on {self.device}...")
        self._load_model()
        print("Model loaded successfully.")

    def _load_model(self):
        """
        Load the model and tokenizer.
        Handles specific logic for T5 vs other models (ESM, ProtBERT).
        """
        if "t5" in self.model_name.lower():
            self.tokenizer = T5Tokenizer.from_pretrained(
                self.model_name, do_lower_case=False
            )
            self.model = T5EncoderModel.from_pretrained(self.model_name)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)

        self.model = self.model.to(self.device)
        self.model.eval()

    def extract(
        self, sequences: Dict[str, str], batch_size: int = 32, pooling: str = "mean"
    ) -> Dict[str, np.ndarray]:
        """
        Extract embeddings for a dictionary of sequences.

        Args:
            sequences: Dictionary mapping sequence IDs to protein sequences.
            batch_size: Batch size for inference.
            pooling: Pooling strategy ("mean", "cls", or None).
                     "mean" averages over the sequence length.
                     "cls" uses the [CLS] token embedding (if available).
                     None returns the full sequence embedding (caution: large size).

        Returns:
            Dictionary mapping sequence IDs to embeddings.
        """
        features = {}
        data_keys = sorted(sequences.keys(), key=lambda x: len(sequences[x]))

        for i in tqdm(
            range(0, len(data_keys), batch_size), desc="Extracting embeddings"
        ):
            batch_keys = data_keys[i : i + batch_size]
            batch_seqs = [sequences[key] for key in batch_keys]

            # Preprocessing
            batch_seqs = [" ".join(list(seq)) for seq in batch_seqs]
            batch_seqs = [re.sub(r"[UZOB]", "X", seq) for seq in batch_seqs]

            # Tokenization
            ids = self.tokenizer.batch_encode_plus(
                batch_seqs, add_special_tokens=True, padding=True, return_tensors="pt"
            )

            input_ids = ids["input_ids"].to(self.device)
            attention_mask = ids["attention_mask"].to(self.device)

            with torch.no_grad():
                try:
                    if "t5" in self.model_name.lower():
                        embedding = self.model(
                            input_ids=input_ids, attention_mask=attention_mask
                        )
                        last_hidden_state = embedding.last_hidden_state
                    else:
                        output = self.model(
                            input_ids=input_ids, attention_mask=attention_mask
                        )
                        last_hidden_state = output.last_hidden_state
                except RuntimeError as e:
                    if "OOM" in str(e):
                        print(
                            f"OOM error in batch starting at index {i}. Try reducing batch size."
                        )
                        torch.cuda.empty_cache()
                        continue
                    else:
                        raise e

            # Move to CPU to save memory
            last_hidden_state = last_hidden_state.cpu().numpy()
            attention_mask = attention_mask.cpu().numpy()

            for j, seq_key in enumerate(batch_keys):
                # Calculate valid sequence length (excluding padding)
                # Note: This assumes 0 is padding. Check tokenizer if unsure.
                # attention_mask has 1 for tokens and 0 for padding.
                seq_len = int(attention_mask[j].sum())

                # Slicing: [1:seq_len-1] typically removes [CLS] and [SEP] or equivalent special tokens
                # For T5, it might be different.
                # T5 usually adds </s> at the end.
                # ESM adds <cls> and <eos>.

                # Let's generalize: take valid tokens based on attention mask
                # If "mean", we average over valid tokens.

                seq_emb = last_hidden_state[j]

                if pooling == "mean":
                    # Average over non-padding tokens.
                    # Note: We might want to exclude special tokens (CLS/EOS) from the mean.
                    # Usually, index 0 is CLS/BOS and index seq_len-1 is EOS/SEP.

                    if "t5" in self.model_name.lower():
                        # T5 doesn't have CLS at start, but has </s> at end
                        valid_emb = seq_emb[: seq_len - 1]
                    else:
                        # ESM/BERT usually have CLS at start and EOS at end
                        valid_emb = seq_emb[1 : seq_len - 1]

                    if len(valid_emb) == 0:
                        # Fallback for single amino acid or empty
                        valid_emb = seq_emb[:seq_len]

                    final_emb = np.mean(valid_emb, axis=0)

                elif pooling == "cls":
                    # Use the first token
                    final_emb = seq_emb[0]
                else:
                    # Return full sequence embedding (truncated padding)
                    final_emb = seq_emb[:seq_len]

                features[seq_key] = final_emb

            # Clean up
            del input_ids, attention_mask, last_hidden_state
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return features

    def save(self, emb_dict: Dict[str, np.ndarray], out_path: str):
        """
        Save embeddings to an H5 file.
        """
        print(f"Saving embeddings to {out_path}...")
        with h5py.File(str(out_path), "w") as hf:
            for sequence_id, embedding in emb_dict.items():
                hf.create_dataset(str(sequence_id), data=embedding)
        print("Saved.")
