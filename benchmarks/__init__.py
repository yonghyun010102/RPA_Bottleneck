"""Benchmark implementations used by the RPA experiment pipeline.

The benchmark packages deliberately depend on callables instead of concrete
model clients.  This keeps local Hugging Face inference and hosted API access
behind the repository's shared backend layer.
"""

from .protocols import Message, TextGenerator

__all__ = ["Message", "TextGenerator"]
