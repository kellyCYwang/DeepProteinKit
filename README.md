# DeepProtein - Deep Learning Toolkit for Protein Sequence Modeling

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

DeepProtein is a comprehensive deep learning toolkit for protein sequence modeling, designed to facilitate research and development in computational biology and protein engineering.

## Features

- **Multiple Model Architectures**: Support for T5, BERT, Autoencoders, and custom architectures
- **Protein-Specific Features**: Specialized layers and components for protein sequences
- **Configuration Management**: Flexible configuration system with environment variable support
- **Modern Python Packaging**: UV-compatible project structure
- **Comprehensive Utilities**: Logging, data loading, and preprocessing tools

## Workflow & Capabilities

DeepProteinKit provides a comprehensive suite of tools for protein sequence analysis, ranging from feature extraction to custom model finetuning.

![alt text](image.png)
### Supported Models

The toolkit supports a variety of state-of-the-art protein language models:

| Model Family | Examples | Use Cases |
|-------------|----------|-----------|
| **ESM** | `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t6_8M_UR50D` | Embedding Extraction, Zero-shot prediction, Structural prediction |
| **ProtBERT** | `Rostlab/prot_bert`, `Rostlab/prot_bert_bfd` | Sequence Classification, Feature Extraction |
| **ProtT5** | `Rostlab/prot_t5_xl_uniref50`, `Rostlab/prot_t5_xl_half_uniref50-enc` | Seq2Seq tasks, Translation, Generation |
| **Custom** | VAEs, CNNs, MLPs | Dimension reduction, Simple regression/classification |

## Installation

### Prerequisites

- Python 3.9 or higher
- UV package manager (recommended) or pip

### Install with UV (Recommended)

```bash
# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv .venv

# Activate environment
source .venv/bin/activate

# Install package in development mode
uv pip install -e .
```

### Install with pip

```bash
# Create virtual environment
python -m venv .venv

# Activate environment
source .venv/bin/activate

# Install package in development mode
pip install -e .
```

## Quick Start

```python
import hydra
from omegaconf import DictConfig

@hydra.main(config_path="configs", config_name="default", version_base=None)
def main(cfg: DictConfig):
    print(f"Model path: {cfg.t5_seq2seq}")
    print(f"Batch size: {cfg.training.batch_size}")

if __name__ == "__main__":
    main()
```

## Project Structure

```
DeepProtein/
├── src/
│   └── deepprotein/
│       ├── core/                  # Core utilities and base classes
│       ├── models/                # Model architectures
│       ├── data/                  # Data loading and processing
│       ├── tasks/                 # Specific ML tasks
│       ├── utils/                 # Utilities and helpers
│       └── config/                # Configuration management
├── docs/                         # Documentation
├── examples/                     # Example notebooks and scripts
├── configs/                      # Configuration files
├── data/                         # Sample data
├── notebooks/                    # Jupyter notebooks
├── pyproject.toml                # Project configuration
└── README.md
```

## Configuration
    
DeepProtein uses [Hydra](https://hydra.cc/) for configuration management. This allows for flexible configuration using YAML files and command-line overrides.

### Example Configuration File

Create a `configs/my_config.yaml` file:

```yaml
defaults:
  - default
  - _self_

training:
  batch_size: 64
  learning_rate: 1e-3
```

### Usage with Hydra

```python
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="configs", config_name="my_config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    print(f"Batch size: {cfg.training.batch_size}")

if __name__ == "__main__":
    main()
```

### Command Line Overrides

You can override configuration values from the command line. For example, to run feature extraction with specific parameters:

```bash
python src/deepprotein/tasks/embedding/extract.py input=data/my_sequences.fasta output=data/embeddings.h5 batch_size=32 model="facebook/esm2_t6_8M_UR50D"
```


## Development

### Install Development Dependencies

```bash
# With UV
uv pip install -e ".[dev]"

# With pip
pip install -e ".[dev]"
```


### Code Formatting

```bash
# Format code with black
black src/

# Sort imports with isort
isort src/

# Lint with ruff
ruff check src/
```

## Contributing

Contributions are welcome! Please see our [Contribution Guidelines](CONTRIBUTING.md) for more information.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by various protein modeling research papers
- Built on PyTorch, Transformers, and other great open-source libraries
- Special thanks to the computational biology community

## Contact

For questions or support, please open an issue on GitHub or contact the maintainers.

---