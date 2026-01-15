import math
import os
import re

import lightning as pl
import numpy as np
import torch
import torch.multiprocessing
import torch.nn.functional as F
from Bio import SeqIO
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizerFast

torch.multiprocessing.set_sharing_strategy("file_system")
import os

from deepprotein.data.dataset import ProteinDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("lightning version: {}".format(pl.__version__))

torch.set_float32_matmul_precision("medium")


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout_p=0.1, max_len=512):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout_p)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_parameter("pe", nn.Parameter(pe, requires_grad=False))

    def forward(self, x):
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class TransformerBasedEncoder(nn.Module):
    def __init__(self, dim_model, seq_len=512):
        super().__init__()

        vocab_size = 30

        self.positional_encoder = PositionalEncoding(
            d_model=dim_model, dropout_p=0.1, max_len=seq_len
        )
        self.embedding = nn.Embedding(vocab_size, dim_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=dim_model, nhead=8)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)
        # self.fc = nn.Linear(200, 1024)  # Adjust the output dimension as needed
        self.mu_fc = nn.Sequential(
            nn.Linear(dim_model * seq_len, 2048), nn.Linear(2048, dim_model)
        )
        self.var_fc = nn.Sequential(
            nn.Linear(dim_model * seq_len, 2048), nn.Linear(2048, dim_model)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = self.positional_encoder(x)  # batch_size, max_len, dim_model

        x = self.transformer(x)
        # out = x[:,0,:] # batch_size, dim_model
        # concat all tokens
        out = torch.flatten(x, start_dim=1)
        mu = self.mu_fc(out)
        var = self.var_fc(out)
        return mu, var


class Decoder(nn.Module):
    def __init__(self, latent_dim, sequence_length, num_channels, vocab_size):
        super(Decoder, self).__init__()

        # Expand latent vector into sequence
        self.fc = nn.Linear(latent_dim, sequence_length * num_channels)

        # Apply 1D convolutions
        self.conv1 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(num_channels, num_channels, kernel_size=3, padding=1)

        # Final layer to transform to vocab size
        self.final_layer = nn.Linear(num_channels, vocab_size)

        # Activation function
        self.relu = nn.ReLU()

    def forward(self, x):
        # Expand latent vector into sequence
        seq_len = 512
        x = self.fc(x)

        x = x.view(
            x.shape[0], -1, seq_len
        )  # Reshape to (batch_size, num_channels, sequence_length)

        # Apply 1D convolutions
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))

        # Transform to vocab size
        x = x.permute(0, 2, 1)  # Reshape to (batch_size, sequence_length, num_channels)
        x = self.final_layer(
            x
        )  # Now shape is (batch_size, sequence_length, vocab_size)

        return x


def initialize_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


# Define the Autoencoder model
class AutoEncoder(pl.LightningModule):
    def __init__(self, args, train_dataset, val_dataset, tokenizer):
        super(AutoEncoder, self).__init__()
        # input_size = 100 * 20  # max_length * number_of_amino_acids
        d_model = 512
        seq_len = 512
        num_channels = 64
        self.args = args

        self.encoder = TransformerBasedEncoder(d_model)
        print(self.encoder)
        self.decoder = Decoder(d_model, seq_len, num_channels, 30)
        self.recon_loss_fn = nn.CrossEntropyLoss()
        self.mlpregressor = MLPRegressor(input_embedding_dim=d_model, output_dim=1)

        self.train_data, self.val_data = train_dataset, val_dataset
        self.tokenizer = tokenizer

        self.validation_step_outputs = []

        # self.encoder.apply(initialize_weights)
        # self.decoder.apply(initialize_weights)
        # self.mlpregressor.apply(initialize_weights)

    def forward(self, x):
        mu, var = self.encoder(x)
        # reparametrization trick
        std = torch.exp(0.5 * var)
        eps = torch.randn_like(std)
        z = mu + eps * std

        out = self.decoder(z)
        return mu, var, z, out

    def train_dataloader(self):
        return DataLoader(
            self.train_data,
            batch_size=self.args["batch_size"],
            num_workers=self.args["num_workers"],
            pin_memory=True,
            shuffle=True,
            prefetch_factor=self.args["batch_size"],  # number of samples to prefetch
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_data,
            batch_size=self.args["batch_size"],
            num_workers=self.args["num_workers"],
            pin_memory=True,
            prefetch_factor=self.args["batch_size"],
        )

    def get_loss(self, x, x_hat, y, y_hat, mu, var):
        # regression loss
        regression_loss = F.mse_loss(y_hat, y)

        # kl divergence loss
        kl_loss = -0.5 * torch.sum(1 + var - mu.pow(2) - var.exp())

        # reconstruction loss
        x_hat = x_hat.permute(0, 2, 1)
        recon_loss = self.recon_loss_fn(x_hat, x)

        loss = recon_loss + regression_loss + kl_loss
        return loss, recon_loss, regression_loss, kl_loss

    def training_step(self, batch, batch_idx):
        x, label = batch
        mu, var, z, x_hat = self(x)  # Forward pass

        y_hat = self.mlpregressor(z)
        loss, recon_loss, regression_loss, kl_loss = self.get_loss(
            x, x_hat, label, y_hat, mu, var
        )
        # # regression loss
        # regression_loss = F.mse_loss(y_hat, label)

        # # kl divergence loss
        # kl_loss = -0.5 * torch.sum(1 + var - mu.pow(2) - var.exp())

        # x_hat = x_hat.permute(0, 2, 1)
        # recon_loss = self.loss_fn(x_hat, x)

        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )
        self.log(
            "train_recon_loss", recon_loss, on_step=True, on_epoch=True, logger=True
        )
        self.log(
            "train_regression_loss",
            regression_loss,
            on_step=True,
            on_epoch=True,
            logger=True,
        )
        self.log("train_kl_loss", kl_loss, on_step=True, on_epoch=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, label = batch
        mu, var, z, x_hat = self(x)
        y_hat = self.mlpregressor(z)

        # calculate loss
        loss, recon_loss, regression_loss, kl_loss = self.get_loss(
            x, x_hat, label, y_hat, mu, var
        )

        orig_seq = self.tokenizer.decode(x[0], skip_special_tokens=True)
        pred_seq_idx = torch.argmax(x_hat[0], dim=-1)
        pred_seq = self.tokenizer.decode(pred_seq_idx, skip_special_tokens=True)

        self.validation_step_outputs.append((orig_seq, pred_seq))
        self.log(
            "val_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        return loss

    def on_validation_epoch_end(self):
        # print samples from validation
        for i in range(min(5, len(self.validation_step_outputs))):
            print("original sequence: {}".format(self.validation_step_outputs[i][0]))
            print("predicted sequence: {}".format(self.validation_step_outputs[i][1]))

        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.args["lr"])

        lr_scheduler_init = {"T_0": 1, "T_mult": 2, "eta_min": 1e-07}
        scheduler = {
            "scheduler": CosineAnnealingWarmRestarts(optimizer, **lr_scheduler_init),
            "interval": "epoch",
        }
        return [optimizer], [scheduler]


class UNetModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.mlp = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.mlp(x)


class DiffusionWrapper(nn.Module):
    """
    *This is an empty wrapper class around the [U-Net](model/unet.html).
    We keep this to have the same model structure as
    [CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion)
    so that we do not have to map the checkpoint weights explicitly*.
    """

    def __init__(self, diffusion_model: UNetModel):
        super().__init__()
        self.diffusion_model = diffusion_model

    def forward(self, x: torch.Tensor, time_steps: torch.Tensor, context: torch.Tensor):
        return self.diffusion_model(x, time_steps, context)


class LatentDiffusion(nn.Module):
    """
    ## Latent diffusion model

    This contains following components:

    * [AutoEncoder](model/autoencoder.html)
    * [U-Net](model/unet.html) with [attention](model/unet_attention.html)
    """

    model: DiffusionWrapper
    first_stage_model: AutoEncoder
    # cond_stage_model: CLIPTextEmbedder

    def __init__(
        self,
        unet_model: UNetModel,
        autoencoder: AutoEncoder,
        #  clip_embedder: CLIPTextEmbedder,
        latent_scaling_factor: float,
        n_steps: int,
        linear_start: float,
        linear_end: float,
    ):
        """
        :param unet_model: is the [U-Net](model/unet.html) that predicts noise
         $\epsilon_\text{cond}(x_t, c)$, in latent space
        :param autoencoder: is the [AutoEncoder](model/autoencoder.html)
        :param clip_embedder: is the [CLIP embeddings generator](model/clip_embedder.html)
        :param latent_scaling_factor: is the scaling factor for the latent space. The encodings of
         the autoencoder are scaled by this before feeding into the U-Net.
        :param n_steps: is the number of diffusion steps $T$.
        :param linear_start: is the start of the $\beta$ schedule.
        :param linear_end: is the end of the $\beta$ schedule.
        """
        super().__init__()
        # Wrap the [U-Net](model/unet.html) to keep the same model structure as
        # [CompVis/stable-diffusion](https://github.com/CompVis/stable-diffusion).
        self.model = DiffusionWrapper(unet_model)
        # Auto-encoder and scaling factor
        self.first_stage_model = autoencoder
        self.latent_scaling_factor = latent_scaling_factor
        # [CLIP embeddings generator](model/clip_embedder.html)
        # self.cond_stage_model = clip_embedder

        # Number of steps $T$
        self.n_steps = n_steps

        # $\beta$ schedule
        beta = (
            torch.linspace(
                linear_start**0.5, linear_end**0.5, n_steps, dtype=torch.float64
            )
            ** 2
        )
        self.beta = nn.Parameter(beta.to(torch.float32), requires_grad=False)
        # $\alpha_t = 1 - \beta_t$
        alpha = 1.0 - beta
        # $\bar\alpha_t = \prod_{s=1}^t \alpha_s$
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.alpha_bar = nn.Parameter(alpha_bar.to(torch.float32), requires_grad=False)

    @property
    def device(self):
        """
        ### Get model device
        """
        return next(iter(self.model.parameters())).device

    def autoencoder_encode(self, input: torch.Tensor):
        """
        ### Get scaled latent space representation of the image

        The encoder output is a distribution.
        We sample from that and multiply by the scaling factor.
        """
        return self.latent_scaling_factor * self.first_stage_model.encode(
            input
        )  # .sample()

    def autoencoder_decode(self, z: torch.Tensor):
        """
        ### Get image from the latent representation

        We scale down by the scaling factor and then decode.
        """
        return self.first_stage_model.decode(z / self.latent_scaling_factor)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor):
        """
        ### Predict noise

        Predict noise given the latent representation $x_t$, time step $t$, and the
        conditioning context $c$.

        $$\epsilon_\text{cond}(x_t, c)$$
        """
        return self.model(x, t, context)

    def forward_diffusion_sample(self, x_0, t):
        """
        Takes an image and a timestep as input and
        returns the noisy version of it
        """
        noise = torch.randn_like(x_0)
        sqrt_alphas_cumprod_t = self.alpha_bar[t]
        sqrt_one_minus_alphas_cumprod_t = self.beta[t]
        # mean + variance
        return sqrt_alphas_cumprod_t.to(self.device) * x_0.to(
            self.device
        ) + sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise.to(
            self.device
        ), noise.to(
            self.device
        )


class MLPRegressor(nn.Module):
    # mlp regressor to predict the temperature
    def __init__(self, input_embedding_dim=128, output_dim=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(
                input_embedding_dim, 100
            ),  # Adjust the input and output dimensions as needed
            nn.Dropout(0.1),
            nn.Linear(100, output_dim),  # Adjust the output dimension as needed
        )

    def forward(self, x):
        return self.layers(x)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--num_workers", type=int, default=8, help="number of workers")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--max_len", type=int, default=512, help="max sequence length")
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="gradient accumulation steps",
    )
    parser.add_argument(
        "--load_from_checkpoint", type=str, default=None, help="load from checkpoint"
    )
    args = parser.parse_args()
    args = vars(args)  # convert into dictionary
    print(args)

    # torch.cuda.empty_cache()

    MODEL_BASE_DIR = "/export/kellywang/models/huggingface/hub"
    prot_bert_dir = os.path.join(
        MODEL_BASE_DIR,
        "models--Rostlab--prot_bert/snapshots/3d05bf06e79014892defacad82e0efd06e977ff6",
    )
    tokenizer = BertTokenizerFast.from_pretrained(
        prot_bert_dir, do_lower_case=False, cache_dir="./cache/"
    )

    # Load the data
    def load_fasta(fname):
        seqs = []
        with open(fname) as f:
            for record in SeqIO.parse(f, "fasta"):
                seqs.append(str(record.seq))
        return seqs

    reg_label = {
        "psychrophile": 2,
        "mesophile": 3,
        "thermophile": 4,
        "hyperthermophile": 5,
    }

    print("Loading psychrophilic sequences...")
    protein_sequences = (
        [
            (x, reg_label["psychrophile"])
            for x in load_fasta(
                "/export/kellywang/dataset/IMG/fasta/psychro/filtered_psychrophile_tr_sp.fasta"
            )
        ]
        + [
            (x, reg_label["psychrophile"])
            for x in load_fasta(
                "/export/kellywang/dataset/IMG/fasta/psychro/filtered_psychrotolerant_tr_sp.fasta"
            )
        ]
        + [
            (x, reg_label["psychrophile"])
            for x in load_fasta(
                "/export/kellywang/dataset/IMG/fasta/psychro/filtered_psychrotrophic_tr_sp.fasta"
            )
        ]
    )

    print("Loading mesophilic sequences...")
    protein_sequences += [
        (x, reg_label["mesophile"])
        for x in load_fasta(
            "/export/kellywang/dataset/IMG/fasta/mesophilic/filtered_mesophilic_sprot.fasta"
        )
    ] + [
        (x, reg_label["mesophile"])
        for x in load_fasta(
            "/export/kellywang/dataset/IMG/fasta/mesophilic/cluster_results/meso_tr_50_rep_seq.fasta"
        )
    ]
    print("Loading thermophilic sequences")
    protein_sequences += [
        (x, reg_label["thermophile"])
        for x in load_fasta(
            "/export/kellywang/dataset/IMG/fasta/thermophilic/filtered_combined_thermophilic.fasta"
        )
    ] + [
        (x, reg_label["hyperthermophile"])
        for x in load_fasta(
            "/export/kellywang/dataset/IMG/fasta/hyperthermophilic/filtered_hyperthermophilic_sp_tr.fasta"
        )
    ]
    print("number of sequences: {}".format(len(protein_sequences)))

    # Create the dataset and data loader
    protein_dataset = ProteinDataset(protein_sequences, tokenizer)
    # split into train and val
    train_dataset, val_dataset = torch.utils.data.random_split(
        protein_dataset,
        [
            int(0.85 * len(protein_dataset)),
            len(protein_dataset) - int(0.85 * len(protein_dataset)),
        ],
    )
    print("train data length: {}".format(len(train_dataset)))
    print("val data length: {}".format(len(val_dataset)))

    # Initialize our model pl lightning module
    autoencoder = AutoEncoder(args, train_dataset, val_dataset, tokenizer)
    # ldm = LatentDiffusion(unet_model=UNetModel(1, 1), autoencoder=autoencoder, latent_scaling_factor=1.0, n_steps=500, linear_start=1e-5, linear_end=0.1)
    # print("number of parameters: {}".format(sum(p.numel() for p in ldm.parameters() if p.requires_grad)))

    # customize callbacks
    from lightning.pytorch.callbacks import (LearningRateMonitor,
                                             ModelCheckpoint)

    checkpoint_callback = ModelCheckpoint(save_top_k=3, monitor="val_loss")
    lr_monitor = LearningRateMonitor()  # logging_interval='step')

    # Initialize a trainer
    trainer = pl.Trainer(
        max_epochs=args["num_epochs"],
        precision="bf16-true",
        accelerator="gpu",
        # devices=1,
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_false",
        callbacks=[checkpoint_callback, lr_monitor],
        accumulate_grad_batches=args["accumulate_grad_batches"],
        # log_every_n_steps=args["accumulate_grad_batches"],
        val_check_interval=0.5,
        gradient_clip_val=1.0,
    )

    # Train the model ⚡
    trainer.fit(autoencoder, ckpt_path=args["load_from_checkpoint"])
    # trainer.validate(autoencoder, ckpt_path=args["load_from_checkpoint"])  # , val_dataloader, ckpt_path=args["load_from_checkpoint"])
