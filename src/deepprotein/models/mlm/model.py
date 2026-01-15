from typing import Any, Dict, List, Optional

import pytorch_lightning as pl
import torch
import torch.nn as nn
from transformers import (AdamW, AutoModelForMaskedLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)


class MLMLightningModule(pl.LightningModule):
    def __init__(
        self,
        model_name_or_path: str,
        lr: float = 1e-4,
        use_custom_heads: bool = False,
        reprog_config: Optional[Dict] = None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.use_custom_heads = use_custom_heads

        # Load Model
        if reprog_config:
            # Load Reprogramming Model
            from .reprogramming import BertConfigProtein, BertForMaskedLMProt

            base_model = AutoModelForMaskedLM.from_pretrained(
                model_name_or_path
            )  # English BERT usually
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

            config = BertConfigProtein.from_pretrained(model_name_or_path)
            config.vocab_size_protein = reprog_config.get(
                "vocab_size", 30
            )  # Approximate protein vocab
            config.pad_token_id_prot = reprog_config.get("pad_token_id", 0)

            self.model = BertForMaskedLMProt(config)
            # Load state dict strictly=False to skip size mismatches if any, though usually we load weights manually
            # For simplicity, assuming standard loading or user handles weights in reprog_config logic
            # In the original script, it loaded state_dict from base_model
            self.model.load_state_dict(base_model.state_dict(), strict=False)
            self.tokenizer = tokenizer

        else:
            self.model = AutoModelForMaskedLM.from_pretrained(model_name_or_path)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

        # Custom Heads for Thermo/Meso Task
        if self.use_custom_heads:
            hidden_dim = self.model.config.hidden_size
            self.model.shared_head = nn.Linear(hidden_dim, hidden_dim)
            self.model.thermo_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 30),  # Approx protein vocab size
            )
            self.model.meso_head = nn.Linear(hidden_dim, 30)
            self.relu = nn.ReLU()
            self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask, labels=None, task_ids=None):
        if self.use_custom_heads and task_ids is not None:
            # Custom logic
            out = self.model.bert(input_ids=input_ids, attention_mask=attention_mask)
            x = out.last_hidden_state

            # Vectorized head application? Hard with different heads for different batch items
            # Simplified: Mask based on task_id

            # Note: This is inefficient if batch has mixed tasks.
            # Original script did:
            # therm_logits = self.model.thermo_head(self.relu(self.model.shared_head(x[task_ids==1])))
            # But x[task_ids==1] flattens the batch structure if not careful.
            # Assuming task_ids is [Batch]

            batch_size, seq_len, _ = x.shape
            therm_mask = task_ids == 1
            meso_mask = task_ids == 0

            therm_logits = torch.zeros(batch_size, seq_len, 30, device=self.device)
            meso_logits = torch.zeros(batch_size, seq_len, 30, device=self.device)

            if therm_mask.any():
                therm_x = x[therm_mask]
                therm_out = self.model.thermo_head(
                    self.relu(self.model.shared_head(therm_x))
                )
                therm_logits[therm_mask] = therm_out

            if meso_mask.any():
                meso_x = x[meso_mask]
                meso_out = self.model.meso_head(
                    self.relu(self.model.shared_head(meso_x))
                )
                meso_logits[meso_mask] = meso_out

            return therm_logits, meso_logits

        else:
            return self.model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )

    def training_step(self, batch, batch_idx):
        if self.use_custom_heads:
            therm_logits, meso_logits = self(
                batch["input_ids"], batch["attention_mask"], task_ids=batch["task_ids"]
            )

            # Calculate loss
            # Only compute loss for the relevant task samples
            task_ids = batch["task_ids"]
            labels = batch["labels"]

            loss = 0.0
            count = 0

            if (task_ids == 1).any():
                # Thermo
                t_logits = therm_logits[task_ids == 1]
                t_labels = labels[task_ids == 1]
                t_loss = self.loss_fn(t_logits.permute(0, 2, 1), t_labels)
                if not t_loss.isnan():
                    loss += t_loss * t_logits.size(0)
                    count += t_logits.size(0)
                    self.log("therm_train_loss", t_loss, prog_bar=True)

            if (task_ids == 0).any():
                # Meso
                m_logits = meso_logits[task_ids == 0]
                m_labels = labels[task_ids == 0]
                m_loss = self.loss_fn(m_logits.permute(0, 2, 1), m_labels)
                if not m_loss.isnan():
                    loss += m_loss * m_logits.size(0)
                    count += m_logits.size(0)
                    self.log("meso_train_loss", m_loss, prog_bar=True)

            if count > 0:
                loss = loss / count
            else:
                loss = torch.tensor(0.0, device=self.device, requires_grad=True)

            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
            return loss

        else:
            outputs = self(
                batch["input_ids"], batch["attention_mask"], labels=batch["labels"]
            )
            loss = outputs.loss
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
            return loss

    def validation_step(self, batch, batch_idx):
        if self.use_custom_heads:
            # Reusing training logic but logging val_loss
            # For simplicity, calling training logic (minus backprop)
            # But self.training_step logs 'train_loss', so duplicate code slightly
            therm_logits, meso_logits = self(
                batch["input_ids"], batch["attention_mask"], task_ids=batch["task_ids"]
            )
            task_ids = batch["task_ids"]
            labels = batch["labels"]
            loss = 0.0
            count = 0
            if (task_ids == 1).any():
                t_loss = self.loss_fn(
                    therm_logits[task_ids == 1].permute(0, 2, 1), labels[task_ids == 1]
                )
                if not t_loss.isnan():
                    loss += t_loss * (task_ids == 1).sum()
                    count += (task_ids == 1).sum()
            if (task_ids == 0).any():
                m_loss = self.loss_fn(
                    meso_logits[task_ids == 0].permute(0, 2, 1), labels[task_ids == 0]
                )
                if not m_loss.isnan():
                    loss += m_loss * (task_ids == 0).sum()
                    count += (task_ids == 0).sum()

            if count > 0:
                loss /= count
            self.log("val_loss", loss, on_epoch=True, prog_bar=True)
            return loss
        else:
            outputs = self(
                batch["input_ids"], batch["attention_mask"], labels=batch["labels"]
            )
            loss = outputs.loss
            self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
            return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,
            num_training_steps=self.trainer.estimated_stepping_batches,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
