from typing import Any, Dict, Optional

import pytorch_lightning as pl
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, T5Tokenizer,
                          get_linear_schedule_with_warmup)


class ProtT5LightningModule(pl.LightningModule):
    def __init__(
        self,
        model_name_or_path: str,
        lr: float = 1e-4,
        use_lora: bool = False,
        lora_config: Optional[Dict[str, Any]] = None,
        max_len: int = 512,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model_name_or_path = model_name_or_path
        self.lr = lr
        self.max_len = max_len

        # Load Tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained(
            model_name_or_path, do_lower_case=False
        )

        # Load Model
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path, low_cpu_mem_usage=True
        )

        # Configure LoRA if requested
        if use_lora:
            if lora_config is None:
                # Default LoRA config
                peft_config = LoraConfig(
                    task_type=TaskType.SEQ_2_SEQ_LM,
                    inference_mode=False,
                    r=32,
                    lora_alpha=32,
                    lora_dropout=0.1,
                )
            else:
                peft_config = LoraConfig(**lora_config)

            self.model = get_peft_model(self.model, peft_config)
            self.model.print_trainable_parameters()

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )

    def training_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        self.log(
            "val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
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

    def generate(self, input_ids, attention_mask, **kwargs):
        return self.model.generate(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )
