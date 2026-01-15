"""
Script for Training MLP on Protein Embeddings
example config see configs/mlp.yaml
"""

import logging
import os
import sys

import h5py
import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Configure logging
logger = logging.getLogger(__name__)


class EmbeddingDataset(Dataset):
    """
    Dataset for loading embeddings from H5 files and labels from a CSV/JSON file.
    """

    def __init__(
        self,
        embedding_path: str,
        label_path: str,
        label_col: str = "label",
        id_col: str = "id",
    ):
        self.embedding_path = embedding_path
        self.label_path = label_path

        if not embedding_path or not os.path.exists(embedding_path):
            raise FileNotFoundError(f"Embedding file not found: {embedding_path}")

        if not label_path or not os.path.exists(label_path):
            raise FileNotFoundError(f"Label file not found: {label_path}")

        # Load labels
        if label_path.endswith(".csv"):
            self.df = pd.read_csv(label_path)
        elif label_path.endswith(".json"):
            self.df = pd.read_json(label_path)
        else:
            raise ValueError("Label file must be .csv or .json")

        if id_col not in self.df.columns or label_col not in self.df.columns:
            raise ValueError(
                f"Label file must contain columns '{id_col}' and '{label_col}'"
            )

        self.ids = self.df[id_col].values
        self.labels = self.df[label_col].values

        # Load embeddings
        self.embeddings = {}
        logger.info(f"Loading embeddings from {embedding_path}...")

        found_count = 0
        with h5py.File(embedding_path, "r") as f:
            for uid in tqdm(self.ids):
                uid_str = str(uid)
                if uid_str in f:
                    self.embeddings[uid_str] = f[uid_str][:]
                    found_count += 1

        logger.info(f"Loaded {found_count} embeddings out of {len(self.ids)} labels.")

        # Filter out missing IDs
        valid_indices = [
            i for i, uid in enumerate(self.ids) if str(uid) in self.embeddings
        ]
        self.ids = self.ids[valid_indices]
        self.labels = self.labels[valid_indices]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        uid = str(self.ids[idx])
        embedding = self.embeddings[uid]
        label = self.labels[idx]
        return torch.tensor(embedding, dtype=torch.float32), torch.tensor(
            label, dtype=torch.float32
        )


class MLP(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_layers=2,
        dropout=0.1,
        task_type="classification",
    ):
        super(MLP, self).__init__()
        layers = []

        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self.task_type = task_type
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.network(x)
        if self.task_type == "classification" and x.shape[-1] == 1:
            x = self.sigmoid(x)
        return x


@hydra.main(version_base=None, config_path="../../../../configs", config_name="mlp")
def main(cfg: DictConfig):
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create dataset
    try:
        dataset = EmbeddingDataset(
            cfg.embedding_file, cfg.label_file, cfg.label_col, cfg.id_col
        )
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return

    if len(dataset) == 0:
        logger.error("Dataset is empty. Exiting.")
        return

    # Split dataset
    train_size = int(cfg.train_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False)

    # Determine input dimension from first sample
    input_dim = dataset[0][0].shape[0]
    logger.info(f"Detected input dimension: {input_dim}")

    # Initialize model
    model = MLP(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        output_dim=cfg.output_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        task_type=cfg.task_type,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    if cfg.task_type == "classification":
        if cfg.output_dim == 1:
            criterion = nn.BCELoss()
        else:
            criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    best_val_loss = float("inf")

    for epoch in range(cfg.epochs):
        model.train()
        train_loss = 0.0

        for embeddings, labels in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{cfg.epochs}"
        ):
            embeddings = embeddings.to(device)
            labels = labels.to(device)

            if cfg.task_type == "classification" and cfg.output_dim == 1:
                labels = labels.unsqueeze(1)  # Match output shape [B, 1]
            elif cfg.task_type == "regression":
                labels = labels.unsqueeze(1)  # Usually regression targets are [B, 1]

            optimizer.zero_grad()
            outputs = model(embeddings)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * embeddings.size(0)

        train_loss /= len(train_dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for embeddings, labels in val_loader:
                embeddings = embeddings.to(device)
                labels = labels.to(device)

                if cfg.task_type == "classification" and cfg.output_dim == 1:
                    labels = labels.unsqueeze(1)
                elif cfg.task_type == "regression":
                    labels = labels.unsqueeze(1)

                outputs = model(embeddings)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * embeddings.size(0)

        val_loss /= len(val_dataset)

        logger.info(
            f"Epoch {epoch+1}/{cfg.epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if not os.path.exists(cfg.output_dir):
                os.makedirs(cfg.output_dir)
            torch.save(
                model.state_dict(), os.path.join(cfg.output_dir, "best_model.pt")
            )
            logger.info("Saved best model.")


if __name__ == "__main__":
    main()
