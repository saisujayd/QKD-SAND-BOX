"""
registry.py
-----------
Name -> plugin registries.  A *plugin* is a small class that implements one of the two
extension points of the simulator:

    Protocol     (qkd/protocols/base.py)         BB84, B92, ... how bits are encoded, measured, sifted
    Reconciler   (qkd/reconciliation/base.py)    LDPC, Cascade, ... how Bob's errors get corrected

Register one with the decorator and it immediately appears in the config choices, the GUI,
the CLI (``--set protocol=...`` / ``--set reconciliation.method=...``), sweeps and the log.
This module has no dependencies so that every other module can import it safely.
"""

from __future__ import annotations


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, object] = {}

    def add(self, plugin, replace: bool = True):
        name = getattr(plugin, "name", "")
        if not name or not name.replace("_", "").isalnum() or name != name.lower():
            raise ValueError(f"{self.kind} plugin needs a lowercase alphanumeric `name` (got {name!r})")
        if not getattr(plugin, "description", ""):
            raise ValueError(f"{self.kind} plugin '{name}' needs a `description`")
        if name in self._items and not replace:
            raise ValueError(f"{self.kind} '{name}' is already registered")
        self._items[name] = plugin
        return plugin

    def get(self, name: str):
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {', '.join(self._items)}") from None

    def names(self) -> list[str]:
        return list(self._items)

    def __contains__(self, name):
        return name in self._items

    def items(self):
        return self._items.items()


protocols = Registry("protocol")
reconcilers = Registry("error-correction method")


def register_protocol(cls):
    """Class decorator: ``@register_protocol`` on a Protocol subclass."""
    protocols.add(cls())
    return cls


def register_reconciler(cls):
    """Class decorator: ``@register_reconciler`` on a Reconciler subclass."""
    reconcilers.add(cls())
    return cls
