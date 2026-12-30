"""Tintype: A parallel text-diffusion instrument for creative writing and bridging."""

from .api import Tintype, DevelopFrame
from .configuration_tintype import TintypeConfig
from .modeling_tintype import TintypeModel

__all__ = ["Tintype", "TintypeConfig", "TintypeModel", "DevelopFrame"]
__version__ = "1.0.0"
