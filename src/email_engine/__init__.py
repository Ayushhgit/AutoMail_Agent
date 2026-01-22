"""Email generation engine package."""

from .generator import EmailGenerator
from .context import ContextAssembler

__all__ = ["EmailGenerator", "ContextAssembler"]
