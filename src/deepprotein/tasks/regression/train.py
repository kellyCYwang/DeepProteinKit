import os
import re

import hydra
import lightning as pl
import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class ProteinDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sequence = self.data[idx][0]
        label = self.data[idx][1]

        sequence = re.sub(r"[UZOB]", "X", sequence)
        sequence = " ".join(list(sequence))

        tokenized = self.tokenizer(
            sequence, truncation=True, padding="max_length", max_length=512
        )

        return {
            "input_ids": torch.tensor(tokenized["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(
                tokenized["attention_mask"], dtype=torch.long
            ),
            "labels": torch.tensor(label, dtype=torch.float),
        }


class ESM2Regression(pl.LightningModule):
    def __init__(self, model, cfg: DictConfig, train_data=None, val_data=None):
        super().__init__()
        print("Loading model...")
        self.model = model
        # freeze encoder grad
        for name, param in self.model.named_parameters():
            # if "classifier" not in name:
            param.requires_grad = False

        self.mlp = nn.Sequential(
            nn.Linear(1280, 512),  # ESM2 MSA model has 1280 hidden units
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )
        self.loss_fn = nn.MSELoss()

        self.cfg = cfg
        self.train_data = train_data
        self.val_data = val_data

        self.regression_outputs = []  # for validation use
        self.labels = []

    def forward(self, tokens, attention_mask):
        # Forward pass through ESM2
        output = self.model(tokens, attention_mask=attention_mask)
        out = self.mlp(output.pooler_output)
        return out

    def training_step(self, batch, batch_idx):
        tokens, attention_mask, labels = (
            batch["input_ids"],
            batch["attention_mask"],
            batch["labels"],
        )

        # Forward pass
        output = self(tokens, attention_mask)
        loss = self.loss_fn(output, labels)

        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        return loss

    def validation_step(self, batch, batch_idx):
        tokens, attention_mask, labels = (
            batch["input_ids"],
            batch["attention_mask"],
            batch["labels"],
        )

        output = self(tokens, attention_mask)
        loss = self.loss_fn(output, labels)

        self.log(
            "val_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )

        self.regression_outputs.append(output.cpu().float().flatten())
        self.labels.append(batch["labels"].cpu())
        return loss

    def on_validation_epoch_end(self):
        # calculate pearson correlation
        from scipy.stats import pearsonr, spearmanr

        if len(self.regression_outputs) == 0:
            return

        self.regression_outputs = torch.cat(self.regression_outputs)
        self.labels = torch.cat(self.labels)
        print(self.regression_outputs.shape, self.labels.shape)
        pearson_corr = pearsonr(self.regression_outputs, self.labels)
        spearman_corr = spearmanr(self.regression_outputs, self.labels)
        print("Overall pearson corr: ", pearson_corr)
        print("Overall spearman corr: ", spearman_corr)

        # bin temperature and calculate loss
        df = pd.DataFrame({"pred": self.regression_outputs, "label": self.labels})
        df["label_bin"] = df["label"].apply(lambda x: int(x / 20))

        print(
            "Overall rmse: ",
            np.sqrt(((np.array(df["pred"]) - np.array(df["label"])) ** 2).mean(axis=0)),
        )

        for bin_val, gp in df.groupby("label_bin"):
            print(
                bin_val,
                "rmse: ",
                np.sqrt(
                    ((np.array(gp["pred"]) - np.array(gp["label"])) ** 2).mean(axis=0)
                ),
            )

        # save predictions
        df.to_csv("val_prediction_labels.csv")
        self.regression_outputs = []
        self.labels = []

    def configure_optimizers(self):
        lr = self.cfg.training.lr
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=5e-2)
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, steps_per_epoch=1, epochs=self.cfg.training.max_epochs
        )
        return [optimizer], [lr_scheduler]

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.cfg.training.batch_size,
            shuffle=True,
            num_workers=self.cfg.dataset.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            num_workers=self.cfg.dataset.num_workers,
        )


def load_fasta(fpath):
    seqs = []
    with open(fpath) as handle:
        for record in SeqIO.parse(handle, "fasta"):
            label = record.description.split("|")[-1]
            if len(str(record.seq)) <= 512:
                seqs.append((str(record.seq), float(label)))
    return seqs


def load_csv(fpath):
    seqs = []
    df = pd.read_csv(fpath, sep=",")
    print(df.describe())
    for i, row in df.iterrows():
        seq, label = row.sequence, row.tm
        if len(seq) <= 512:
            seqs.append((seq, float(label)))
    return seqs


@hydra.main(
    version_base=None, config_path="../../../../configs", config_name="regression"
)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    pl.seed_everything(cfg.get("seed", 42))

    if cfg.dataset.name == "OGT":
        train_data = load_fasta(cfg.dataset.ogt.train_path)
        val_data = load_fasta(cfg.dataset.ogt.val_path)
    elif cfg.dataset.name == "Tm":
        train_data = load_csv(cfg.dataset.tm.train_path)
        val_data = load_csv(cfg.dataset.tm.val_path)
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset.name}")

    print("train_data: ", train_data[:5])
    print(
        "train data size: {}, val data size: {}".format(len(train_data), len(val_data))
    )

    print("Loading tokenizer...")
    esm_dir = cfg.esm_dir
    tokenizer = AutoTokenizer.from_pretrained(esm_dir, do_lower_case=False)
    train_dataset = ProteinDataset(train_data, tokenizer)
    val_dataset = ProteinDataset(val_data, tokenizer)

    pretrained_model = AutoModel.from_pretrained(esm_dir)

    model = ESM2Regression(
        pretrained_model, cfg, train_data=train_dataset, val_data=val_dataset
    )

    checkpoint_callback = ModelCheckpoint(save_top_k=3, monitor="val_loss")
    lr_monitor = LearningRateMonitor(logging_interval="step")

    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        precision=cfg.training.precision,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=torch.cuda.device_count() if torch.cuda.is_available() else 1,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        log_every_n_steps=cfg.training.accumulate_grad_batches,
        callbacks=[lr_monitor, checkpoint_callback],
        gradient_clip_val=cfg.training.gradient_clip_val,
    )

    if not cfg.training.val_only:
        trainer.fit(model, ckpt_path=cfg.training.load_from_checkpoint)
    else:
        trainer.validate(model, ckpt_path=cfg.training.load_from_checkpoint)


if __name__ == "__main__":
    main()
