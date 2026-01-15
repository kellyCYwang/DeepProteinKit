# DeepProtein - Deep learning toolkit for protein sequence modeling
# Main package initialization

__version__ = "0.1.0"
__author__ = "Kelly Wang"
__email__ = "kellywang@example.com"
__license__ = "MIT"

# Import core modules
from .core import *
from .core.base_dataset import BaseDataset
# Package-level imports for easy access
from .core.base_model import BaseModel
from .data import *
from .models import *
from .tasks import *
from .utils import *
from .utils.logger import setup_logger

# Set up package-level logger
logger = setup_logger(__name__)

# Initialize package
logger.info(f"DeepProtein v{__version__} initialized")
