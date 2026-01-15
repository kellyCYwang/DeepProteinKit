import os
import re
import sys

import hydra
import lightning as pl
import torch
from lightning.pytorch.callbacks import (EarlyStopping, LearningRateMonitor,
                                         ModelCheckpoint, RichProgressBar)
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, random_split
from transformers import (AdamW, AutoModelForMaskedLM,
                          AutoModelForSequenceClassification, AutoTokenizer,
                          BertTokenizerFast)

from deepprotein.utils.io import load_fasta_sequences

try:
    from peft import LoraConfig, TaskType, get_peft_model

    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class ProteinDataset(Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length=512):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]

        # Clean sequence
        sequence = re.sub(r"[UZOB]", "X", sequence)
        sequence = " ".join(list(sequence))

        tokenized = self.tokenizer(
            sequence, truncation=True, padding="max_length", max_length=self.max_length
        )

        item = {
            "input_ids": torch.tensor(tokenized["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(
                tokenized["attention_mask"], dtype=torch.long
            ),
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)

        return item


class Finetuner(pl.LightningModule):
    def __init__(
        self,
        model_name,
        num_labels,
        lr,
        finetune_method="full",
        lora_config=None,
        task_type="classification",
    ):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.task_type = task_type

        # Initialize Model
        if task_type == "mlm":
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_labels
            )

        # Apply LoRA if requested
        if finetune_method == "lora":
            if not PEFT_AVAILABLE:
                raise ImportError(
                    "PEFT library is required for LoRA. Install with `pip install peft`"
                )

            peft_task = TaskType.SEQ_CLS if task_type == "classification" else None

            peft_conf = LoraConfig(
                task_type=peft_task,
                inference_mode=False,
                r=lora_config.get("r", 8),
                lora_alpha=lora_config.get("alpha", 16),
                lora_dropout=lora_config.get("dropout", 0.1),
                target_modules=lora_config.get("target_modules"),
                bias=lora_config.get("bias", "none"),
            )
            self.model = get_peft_model(self.model, peft_conf)
            self.model.print_trainable_parameters()
        else:
            # Freeze non-classifier weights for full finetuning if desired (legacy behavior)
            for name, param in self.model.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False

    def forward(self, batch):
        return self.model(**batch)

    def training_step(self, batch, batch_idx):
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )
        loss = outputs.loss
        self.log("val_loss", loss, prog_bar=True)

        if self.task_type == "classification" and "labels" in batch:
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            acc = (preds == batch["labels"]).float().mean()
            self.log("val_acc", acc, prog_bar=True)

        return loss

    def configure_optimizers(self):
        return AdamW(self.parameters(), lr=self.lr)


def load_data(cfg):
    sequences = []
    labels = []

    # Option 1: Pos/Neg Fasta
    if cfg.dataset.pos_path and cfg.dataset.neg_path:
        pos_seqs = load_fasta_sequences(cfg.dataset.pos_path)
        neg_seqs = load_fasta_sequences(cfg.dataset.neg_path)

        sequences = pos_seqs + neg_seqs
        labels = [1] * len(pos_seqs) + [0] * len(neg_seqs)

        return sequences, labels

    # Option 2: Legacy Pickle (if needed, implemented based on previous file)
    if cfg.dataset.train_file and cfg.dataset.train_file.endswith(".pkl"):
        import pickle

        with open(cfg.dataset.train_file, "rb") as f:
            data = pickle.load(f)
        # Assuming legacy dict structure
        sequences = data[
            "train_names"
        ]  # Legacy used names to load files, this might need adjustment
        # If we want to support the "load by name from dir" logic, it's very specific.
        # Let's assume standard fasta for now as per config.
        pass

    # Option 3: Standard FASTA with labels?
    # Usually FASTA doesn't have labels unless encoded in header.
    # For now, let's support the Pos/Neg structure which covers the binary classification case from peft_finetune_bert.py

    raise ValueError(
        "No valid dataset configuration found. Please provide pos_path and neg_path."
    )


@hydra.main(
    version_base=None, config_path="../../../../configs", config_name="finetune"
)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    pl.seed_everything(cfg.seed)

    # Load Data
    try:
        sequences, labels = load_data(cfg)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Load Tokenizer
    if "esm" in cfg.model.name.lower():
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, do_lower_case=False)
    else:
        tokenizer = BertTokenizerFast.from_pretrained(
            cfg.model.name, do_lower_case=False
        )

    # Dataset
    full_dataset = ProteinDataset(
        sequences, labels, tokenizer, max_length=cfg.dataset.max_length
    )

    # Split
    train_size = int(cfg.dataset.train_ratio * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # Dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.dataset.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
    )

    # Model
    model = Finetuner(
        model_name=cfg.model.name,
        num_labels=cfg.model.num_labels,
        lr=cfg.training.lr,
        finetune_method=cfg.finetune.method,
        lora_config=(
            OmegaConf.to_container(cfg.finetune.lora)
            if cfg.finetune.method == "lora"
            else None
        ),
    )

    # Trainer
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.training.output_dir, monitor="val_loss", save_top_k=2, mode="min"
    )
    early_stop = EarlyStopping(
        monitor="val_loss", patience=cfg.training.patience, mode="min"
    )

    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        precision=cfg.training.precision,
        accelerator=cfg.training.accelerator,
        devices=cfg.training.devices,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor(),
            early_stop,
            RichProgressBar(),
        ],
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        gradient_clip_val=cfg.training.grad_clip,
    )

    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
