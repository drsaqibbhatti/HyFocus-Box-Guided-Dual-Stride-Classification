"""HyFocus: box-guided, dual-stride classification of images with a very small defect."""
from .api import HyFocus, Prediction
from .model import HyFocusNet, box_weighted_pool

__version__ = "0.1.0"
__all__ = ["HyFocus", "Prediction", "HyFocusNet", "box_weighted_pool"]
