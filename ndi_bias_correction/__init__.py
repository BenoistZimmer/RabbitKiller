"""
NDI Bias Correction package.

This package provides tools for correcting bias in NDI Vega Polaris position sensor
measurements using neural networks.
"""

# Import storage backends to trigger auto-registration
from ndi_bias_correction import storage_sqlite  # noqa: F401

__all__ = ["storage_sqlite"]
