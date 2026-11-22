"""MILT: Multiple Instance Learning Transformer for music genre classification.

Reference implementation of the paper. Each 30-s recording is a bag of ten
3-s log-Mel segments; a shared Transformer encoder embeds the segments, a
calibrated attention-pooling module aggregates the bag, and a bag-consistency
loss aligns segment-level predictions with a stop-gradient bag-level teacher.
"""

__version__ = "1.0.0"
__author__ = "Kamyar Taghizadeh"
__credits__ = ["Hossein Ebrahimnezhad", "Mohammad Hossein Sedaaghi"]

from .config import MILTConfig
from .model import MILTModel
from .losses import milt_loss

__all__ = ["MILTConfig", "MILTModel", "milt_loss"]
