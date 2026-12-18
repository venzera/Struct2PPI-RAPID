"""Binding scores used by the Struct2PPI-RAPID viewer."""

from rapid.inference import load_model, metadata, predict, predict_interfaces
from rapid.structure import RapidError

__version__ = "1.0.0"
__all__ = [
    "RapidError",
    "load_model",
    "metadata",
    "predict",
    "predict_interfaces",
    "__version__",
]
