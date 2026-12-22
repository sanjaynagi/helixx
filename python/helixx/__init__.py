"""Ultrafast population & statistical genetics in Rust with zero-copy NumPy bindings."""

from .helixx import *  # noqa: F403
from .helixx import __all__ as _native_all

__version__ = "0.1.0"
__all__ = ["__version__", *_native_all]
