"""crushml: One-command model compression, quantization, and edge benchmarker."""

from crushml.engine import CrushConfig, CrushResult, run_crush

__version__ = "0.1.0"
__all__ = ["CrushConfig", "CrushResult", "run_crush", "__version__"]
