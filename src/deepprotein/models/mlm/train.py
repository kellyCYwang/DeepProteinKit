import os
import sys

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import ConcatDataset, DataLoader, random_split

from deepprotein.models.mlm.dataset import MLMDataset, load_legacy_pickle
from deepprotein.models.mlm.model import MLMLightningModule


@hydra.main(version_base=None, config_path="../../../../configs", config_name="mlm")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    pl.seed_everything(cfg.seed)

    # Initialize Model
    model = MLMLightningModule(
        model_name_or_path=cfg.model.name,
        lr=cfg.training.lr,
        use_custom_heads=cfg.model.use_custom_heads,
        reprog_config=(
            OmegaConf.to_container(cfg.model.reprog_config, resolve=True)
            if cfg.model.get("reprog_config")
            else None
        ),
    )

    # Initialize Dataset
    if cfg.data.type == "legacy_pickle":
        # Load pickle files as per legacy logic
        train_df = load_legacy_pickle(cfg.data.train_file)
        # Assuming legacy structure with s1/s0 etc.
        # This is simplified; might need adjustment based on exact pickle structure
        # Legacy code split df into multiple datasets and concatenated

        # Simplified reconstruction for demo:
        datasets = []
        # Try to parse 'therm'/'meso' columns if they exist, or generic s1/s0
        if "therm_sequence" in train_df.columns:
            datasets.append(
                MLMDataset(
                    list(
                        map(
                            list,
                            zip(
                                train_df["therm_sequence"],
                                train_df["therm_dataset_id"],
                                [1] * len(train_df),
                            ),
                        )
                    ),
                    tokenizer=model.tokenizer,
                    mask_idxes=(
                        train_df["therm_mask_idx"].tolist()
                        if "therm_mask_idx" in train_df.columns
                        else None
                    ),
                )
            )
        if "meso_sequence" in train_df.columns:
            datasets.append(
                MLMDataset(
                    list(
                        map(
                            list,
                            zip(
                                train_df["meso_sequence"],
                                train_df["meso_dataset_id"],
                                [0] * len(train_df),
                            ),
                        )
                    ),
                    tokenizer=model.tokenizer,
                    mask_idxes=(
                        train_df["meso_mask_idx"].tolist()
                        if "meso_mask_idx" in train_df.columns
                        else None
                    ),
                )
            )

        train_dataset = ConcatDataset(datasets)

        # Validation
        if cfg.data.val_file:
            val_df = load_legacy_pickle(cfg.data.val_file)
            val_datasets = []
            if "therm_sequence" in val_df.columns:
                val_datasets.append(
                    MLMDataset(
                        list(
                            map(
                                list,
                                zip(
                                    val_df["therm_sequence"],
                                    val_df["therm_dataset_id"],
                                    [1] * len(val_df),
                                ),
                            )
                        ),
                        tokenizer=model.tokenizer,
                        mask_idxes=(
                            val_df["therm_mask_idx"].tolist()
                            if "therm_mask_idx" in val_df.columns
                            else None
                        ),
                        mode="val",
                    )
                )
            if "meso_sequence" in val_df.columns:
                val_datasets.append(
                    MLMDataset(
                        list(
                            map(
                                list,
                                zip(
                                    val_df["meso_sequence"],
                                    val_df["meso_dataset_id"],
                                    [0] * len(val_df),
                                ),
                            )
                        ),
                        tokenizer=model.tokenizer,
                        mask_idxes=(
                            val_df["meso_mask_idx"].tolist()
                            if "meso_mask_idx" in val_df.columns
                            else None
                        ),
                        mode="val",
                    )
                )
            val_dataset = ConcatDataset(val_datasets)
        else:
            val_dataset = None

    else:
        # Standard FASTA/Text loading
        from deepprotein.utils.io import load_sequences

        seqs = load_sequences(cfg.data.train_file)
        dataset = MLMDataset(
            seqs,
            tokenizer=model.tokenizer,
            max_len=cfg.data.max_len,
            random_mask=cfg.data.random_mask,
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
        collate_fn=None,  # Let Dataset return tensors, handled by default_collate or custom logic
    )

    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
        )
        if val_dataset
        else None
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.training.output_dir,
        filename="{epoch}-{val_loss:.2f}",
        save_top_k=2,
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
    )

    if cfg.training.val_only:
        trainer.validate(model, val_loader)
    else:
        trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
