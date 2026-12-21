"""
plugins.py
----------
Load plugin files from outside the package, without touching any core file.

    python -m qkd --plugin my_protocol.py --plugin my_ec.py run --set protocol=mine
    QKD_PLUGINS=my_ec.py:other.py python run_gui.py        (use ';' on Windows)
    import qkd; qkd.load_plugin_file("my_ec.py")

A plugin file is ordinary Python that defines a class decorated with ``@register_protocol`` or
``@register_reconciler`` (see EXTENDING.md).  Importing the file is what registers it.
"""

from __future__ import annotations

import importlib.util
import os
import sys

_loaded: dict[str, str] = {}


def load_plugin_file(path: str) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    if path in _loaded:
        return _loaded[path]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"plugin file not found: {path}")
    modname = "qkd_plugin_" + os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    _loaded[path] = modname
    return modname


def load_plugins_from_env(var: str = "QKD_PLUGINS") -> list[str]:
    out = []
    for p in filter(None, os.environ.get(var, "").split(os.pathsep)):
        out.append(load_plugin_file(p))
    return out
