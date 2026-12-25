"""Comparison of control systems on a wet magnetic separation process."""

from importlib.metadata import version

from magsep.config import Config, Parameter, Status, load_config
from magsep.statics import StaticMap, recalibrate

__version__ = version("magsep-kernel-mpc")

__all__ = [
    "Config",
    "Parameter",
    "StaticMap",
    "Status",
    "__version__",
    "load_config",
    "recalibrate",
]
