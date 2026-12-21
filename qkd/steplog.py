"""
steplog.py
----------
A structured, replayable log of everything the simulator does.

Each pipeline stage opens a :class:`Step`, fills it with the parameters it used,
the formulas behind it, the numbers it produced and small previews of the data,
then closes it.  The log can be rendered as text (CLI), streamed live to a GUI
through listeners, or exported as JSON.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

LEVELS = {"summary": 0, "detailed": 1, "full": 2}


def bits_str(arr, limit: int = 48) -> str:
    """Render a bit array as a compact string with an ellipsis if it is long."""
    arr = np.asarray(arr)
    s = "".join("1" if int(b) else "0" for b in arr[:limit])
    if len(arr) > limit:
        s += f"… (+{len(arr) - limit} more)"
    return s or "(empty)"


def fmt_value(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        if v == 0:
            return "0"
        if abs(v) < 1e-3 or abs(v) >= 1e6:
            return f"{v:.4e}"
        return f"{v:.5g}"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v)


@dataclass
class Step:
    index: int
    key: str
    title: str
    what: str                       # plain-English explanation of the stage
    params: dict = field(default_factory=dict)
    formulas: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)       # name -> string preview
    tables: list = field(default_factory=list)     # (title, columns, rows, level)
    notes: list = field(default_factory=list)      # (level, text)
    warnings: list = field(default_factory=list)
    status: str = "ok"             # ok | warning | aborted | skipped
    seconds: float = 0.0
    _t0: float = field(default=0.0, repr=False)

    # --- filling API (returns self for chaining) ---------------------------
    def param(self, name, value):
        self.params[name] = value; return self

    def formula(self, text):
        self.formulas.append(text); return self

    def metric(self, name, value):
        self.metrics[name] = value; return self

    def show(self, name, arr, limit=48):
        self.data[name] = bits_str(arr, limit); return self

    def text(self, name, s):
        self.data[name] = s; return self

    def table(self, title, columns, rows, level="detailed"):
        self.tables.append((title, list(columns), [list(map(str, r)) for r in rows], level)); return self

    def note(self, text, level="summary"):
        self.notes.append((level, text)); return self

    def warn(self, text):
        self.warnings.append(text)
        if self.status == "ok":
            self.status = "warning"
        return self

    # --- output -----------------------------------------------------------
    def to_dict(self) -> dict:
        return dict(index=self.index, key=self.key, title=self.title, what=self.what,
                    params={k: _jsonable(v) for k, v in self.params.items()},
                    formulas=self.formulas,
                    metrics={k: _jsonable(v) for k, v in self.metrics.items()},
                    data=self.data, tables=[dict(title=t, columns=c, rows=r, level=l)
                                            for t, c, r, l in self.tables],
                    notes=[dict(level=l, text=t) for l, t in self.notes],
                    warnings=self.warnings, status=self.status, seconds=round(self.seconds, 4))

    def render(self, verbosity: str = "detailed") -> str:
        lv = LEVELS[verbosity]
        icon = {"ok": "✓", "warning": "⚠", "aborted": "✗", "skipped": "–"}[self.status]
        out = [f"━━ Step {self.index}: {self.title}  {icon}", ""]
        out.append(f"  {self.what}")
        if lv >= 1 and self.params:
            out += ["", "  Parameters used:"]
            out += [f"    • {k} = {fmt_value(v)}" for k, v in self.params.items()]
        if lv >= 1 and self.formulas:
            out += ["", "  Maths:"] + [f"    {f}" for f in self.formulas]
        for l, t in self.notes:
            if LEVELS[l] <= lv:
                out += ["", f"  ▸ {t}"]
        if self.metrics:
            out += ["", "  Results:"]
            w = max(len(k) for k in self.metrics)
            out += [f"    {k:<{w}} : {fmt_value(v)}" for k, v in self.metrics.items()]
        if lv >= 1 and self.data:
            out += ["", "  Data preview:"]
            w = max(len(k) for k in self.data)
            out += [f"    {k:<{w}} : {v}" for k, v in self.data.items()]
        for title, cols, rows, level in self.tables:
            if LEVELS[level] <= lv and rows:
                out += ["", f"  {title}"] + _render_table(cols, rows, "    ")
        for w_ in self.warnings:
            out += ["", f"  ⚠ {w_}"]
        out.append("")
        return "\n".join(out)


def _render_table(cols, rows, indent):
    widths = [max(len(str(c)), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    line = lambda cells: indent + "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))
    return [line(cols), indent + "  ".join("─" * w for w in widths)] + [line(r) for r in rows]


def _jsonable(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.bool_,)): return bool(v)
    if isinstance(v, np.ndarray): return v.tolist()
    return v


class StepLog:
    """Collects steps and notifies listeners the moment each step completes."""

    def __init__(self, verbosity: str = "detailed"):
        self.verbosity = verbosity
        self.steps: list[Step] = []
        self.listeners: list[Callable[[Step], None]] = []

    def on_step(self, fn: Callable[[Step], None]):
        self.listeners.append(fn)

    def begin(self, key: str, title: str, what: str) -> Step:
        st = Step(index=len(self.steps) + 1, key=key, title=title, what=what)
        st._t0 = time.perf_counter()
        self.steps.append(st)
        return st

    def end(self, step: Step) -> Step:
        step.seconds = time.perf_counter() - step._t0
        for fn in self.listeners:
            fn(step)
        return step

    def to_text(self, verbosity: str | None = None) -> str:
        v = verbosity or self.verbosity
        return "\n".join(s.render(v) for s in self.steps)

    def to_list(self) -> list[dict]:
        return [s.to_dict() for s in self.steps]
