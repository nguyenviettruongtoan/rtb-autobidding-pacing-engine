"""rtb-autobidding-pacing-engine: High-frequency RTB auto-bidding, primal-dual pacing & FPA shading."""

from .backend import CPP_AVAILABLE, active_backend

__version__ = "1.0.0"
__all__ = ["CPP_AVAILABLE", "active_backend", "__version__"]
