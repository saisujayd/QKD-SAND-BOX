"""
sweep.py
--------
Parameter sweeps: vary one (or two) parameters, run the full protocol for each value,
and collect summary metrics. This is the sandbox's "what if?" engine.
"""

from __future__ import annotations

import csv
import io
from typing import Callable, Iterable, Sequence

import numpy as np

from .config import SimConfig
from .pipeline import run
from .steplog import StepLog

DEFAULT_METRICS = ["clicks", "sifted", "qber", "qber_upper", "qber_expected", "leak_bits",
                   "recon_efficiency", "final_key_length", "key_rate_per_pulse", "aborted"]


def parse_values(text: str, cast=float):
    """'0:100:10' -> range, 'a,b,c' -> list."""
    text = text.strip()
    if ":" in text and "," not in text:
        a, b, *st = text.split(":")
        step = float(st[0]) if st else 1.0
        vals = list(np.arange(float(a), float(b) + step * 1e-9, step))
    else:
        vals = [v.strip() for v in text.split(",") if v.strip()]
    out = []
    for v in vals:
        try:
            out.append(cast(v) if cast is not float else float(v))
        except (TypeError, ValueError):
            out.append(v)
    return out


def sweep(base: SimConfig, param: str, values: Sequence, repeats: int = 1,
          metrics: Iterable[str] = DEFAULT_METRICS, param2: str | None = None,
          values2: Sequence = (None,), progress: Callable[[int, int], None] | None = None):
    """Return a list of dict rows (one per value / value2), metrics averaged over ``repeats``."""
    metrics = list(metrics)
    rows = []
    total = len(values) * len(values2)
    done = 0
    for v2 in values2:
        for v in values:
            acc = {m: [] for m in metrics}
            for r_ in range(repeats):
                cfg = base.copy()
                cfg.set(param, v)
                if param2:
                    cfg.set(param2, v2)
                cfg.set("log.verbosity", "summary")
                if cfg.seed is not None:
                    cfg.seed = cfg.seed + r_ * 7919
                res = run(cfg, StepLog("summary"))
                for m in metrics:
                    acc[m].append(res.summary.get(m, float("nan")))
            row = {param: v}
            if param2:
                row[param2] = v2
            for m in metrics:
                vals = np.array([float(x) if x is not None else np.nan for x in acc[m]])
                row[m] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
                if repeats > 1:
                    row[m + "_std"] = float(np.nanstd(vals)) if not np.all(np.isnan(vals)) else float("nan")
            rows.append(row)
            done += 1
            if progress:
                progress(done, total)
    return rows


def to_csv(rows) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def format_table(rows, columns=None) -> str:
    if not rows:
        return "(no rows)"
    columns = columns or [k for k in rows[0] if not k.endswith("_std")]
    def f(v):
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)
    w = [max(len(c), *(len(f(r[c])) for r in rows)) for c in columns]
    lines = ["  ".join(c.ljust(x) for c, x in zip(columns, w)),
             "  ".join("─" * x for x in w)]
    lines += ["  ".join(f(r[c]).ljust(x) for c, x in zip(columns, w)) for r in rows]
    return "\n".join(lines)


def plot(rows, param: str, metrics: Sequence[str], path: str | None = None, ax_title: str = ""):
    """Plot metrics against the swept parameter (returns the matplotlib Figure)."""
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [r[param] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    for m in metrics:
        y = np.array([r[m] for r in rows], dtype=float)
        ax.plot(x, y, marker="o", label=m)
        if m + "_std" in rows[0]:
            s = np.array([r[m + "_std"] for r in rows], dtype=float)
            ax.fill_between(x, y - s, y + s, alpha=0.2)
    ax.set_xlabel(param); ax.grid(alpha=0.3); ax.legend()
    ax.set_title(ax_title or f"Sweep of {param}")
    if metrics and all(np.nanmax([r[m] for r in rows]) > 0 for m in metrics) and len(metrics) == 1 \
            and metrics[0] in ("final_key_length", "key_rate_per_pulse"):
        ax.set_yscale("symlog", linthresh=1e-6)
    fig.tight_layout()
    if path:
        fig.savefig(path)
    return fig
