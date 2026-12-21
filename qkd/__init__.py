"""QKD sandbox: a fully tunable, narrated QKD simulator with pluggable protocols and error correction."""
from . import registry
from .config import SimConfig, PRESETS, preset
from . import protocols, reconciliation          # registers the built-in plugins
from .pipeline import run, SimulationResult
from .plugins import load_plugin_file, load_plugins_from_env
from .registry import register_protocol, register_reconciler
from .steplog import StepLog

__all__ = ["SimConfig", "PRESETS", "preset", "run", "SimulationResult", "StepLog", "registry",
           "register_protocol", "register_reconciler", "load_plugin_file", "load_plugins_from_env"]
__version__ = "5.0.0"

load_plugins_from_env()       # picks up files listed in $QKD_PLUGINS
