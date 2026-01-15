"""
Script for Extracting Protein Embeddings
example config see configs/embedding.yaml
"""

import logging
import os
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

from deepprotein.models.embedding.extractor import ProteinEmbeddingExtractor
from deepprotein.utils.io import load_sequences

# Configure logging
# Hydra handles logging configuration, but we can set basic config if needed.
# For now, relying on Hydra's default or the existing logger usage.
logger = logging.getLogger(__name__)


@hydra.main(
    version_base=None, config_path="../../../../configs", config_name="feature_extraction"
)
def main(cfg: DictConfig):
    # Access config
    input_file = cfg.get("input")
    output_file = cfg.get("output")
    model_name = cfg.model
    batch_size = cfg.batch_size
    pooling = cfg.pooling
    device = cfg.device

    if not input_file or not output_file:
        logger.error(
            "Input file and output file must be specified via config or CLI (input=... output=...)."
        )
        return

    logger.info(f"Configuration Summary:\n{OmegaConf.to_yaml(cfg)}")

    # Load Data
    logger.info(f"Loading sequences from {input_file}...")
    try:
        sequences = load_sequences(input_file)
        logger.info(f"Loaded {len(sequences)} sequences.")
    except Exception as e:
        logger.error(f"Error loading sequences: {e}")
        return

    # Initialize Extractor
    try:
        extractor = ProteinEmbeddingExtractor(
            model_name_or_path=model_name, device=device
        )
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return

    # Extract Embeddings
    try:
        embeddings = extractor.extract(
            sequences, batch_size=batch_size, pooling=pooling
        )
    except Exception as e:
        logger.error(f"Error extracting embeddings: {e}")
        return

    # Save Embeddings
    try:
        extractor.save(embeddings, output_file)
    except Exception as e:
        logger.error(f"Error saving embeddings: {e}")
        return


if __name__ == "__main__":
    main()
