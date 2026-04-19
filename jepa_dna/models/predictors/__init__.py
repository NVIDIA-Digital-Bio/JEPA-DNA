"""Predictor architectures for JEPA training."""

from .predictor import JEPAPredictor
from .mlp import PredictorMLP
from .transformer import TransformerPredictor

__all__ = [
    'JEPAPredictor',
    'PredictorMLP',
    'TransformerPredictor',
]
