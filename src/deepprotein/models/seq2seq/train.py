import os
import sys

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader, random_split

from deepprotein.models.seq2seq.dataset import (MaskedSeq2SeqDataset,
                                                Seq2SeqDataset)
from deepprotein.models.seq2seq.model import ProtT5LightningModule


@hydra.main(version_base=None, config_path="../../../../configs", config_name="seq2seq")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    pl.seed_everything(cfg.seed)

    # Initialize Model
    model = ProtT5LightningModule(
        model_name_or_path=cfg.model.name,
        lr=cfg.training.lr,
        use_lora=cfg.model.use_lora,
        lora_config=(
            OmegaConf.to_container(cfg.model.lora_config, resolve=True)
            if cfg.model.use_lora
            else None
        ),
        max_len=cfg.data.max_len,
    )

    # Initialize Dataset
    if cfg.task == "mask_filling":
        dataset = MaskedSeq2SeqDataset(
            fpath=cfg.data.train_file,
            tokenizer=model.tokenizer,
            max_len=cfg.data.max_len,
            mask_prob=cfg.data.mask_prob,
        )
    else:  # translation/generation
        dataset = Seq2SeqDataset(
            fpath=cfg.data.train_file,
            tokenizer=model.tokenizer,
            max_len=cfg.data.max_len,
            input_col=cfg.data.input_col,
            target_col=cfg.data.target_col,
        )

    # Split
    train_size = int(cfg.data.train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        persistent_workers=True if cfg.data.num_workers > 0 else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        persistent_workers=True if cfg.data.num_workers > 0 else False,
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.training.output_dir,
        filename="{epoch}-{val_loss:.2f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.epochs,
        accelerator="auto",
        devices="auto",
        callbacks=[checkpoint_callback, lr_monitor],
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        precision="16-mixed" if cfg.training.fp16 else 32,
        strategy="auto",  # use "ddp" for multi-gpu
    )

    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
