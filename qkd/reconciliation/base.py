"""
base.py  -  the contract for an error-correction (reconciliation) method.

To add a method, subclass :class:`Reconciler`, implement :meth:`attempt`, and decorate it with
``@register_reconciler``.  The framework (reconcile.py) takes care of everything else:
cutting the key into blocks, verifying each block with a universal-hash tag, retrying, counting
every leaked bit, and the per-block log table.  See EXTENDING.md for a worked example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ReconContext:
    """Everything a method may need; ``state`` is scratch space private to the method."""
    cfg: Any                    # ReconciliationConfig (block_size, qber_margin, max_retries, ...)
    options: Any                # the method's own Options dataclass (or None)
    q_est: float                # QBER estimated in the previous step
    q_design: float             # q_est * (1 + margin): what the method should be designed for
    total_bits: int             # length of the whole key
    state: dict = field(default_factory=dict)


@dataclass
class AttemptResult:
    corrected: np.ndarray       # Bob's block after this attempt (uint8). Alice's block never changes.
    leaked_bits: int            # bits PUBLISHED in this attempt (syndrome / parities / ...). Be honest!
    info: dict = field(default_factory=dict)   # anything you want to keep (stored in the result)
    row: list = field(default_factory=list)    # cells for the log table, matching table_columns
    # the framework adds: .verified (hash tag matched)


class Reconciler:
    """Base class for error-correction methods."""

    name: str = ""              # lowercase id used in config:  reconciliation.method = <name>
    description: str = ""       # one line shown in the docs / GUI
    Options = None              # optional @dataclass of parameters built with qkd.config.P(...)
    table_columns: list = []    # extra columns of the per-block log table

    def prepare(self, ctx: ReconContext) -> None:
        """Called once per run, before the first block. Choose codes/parameters, fill ctx.state."""

    def max_attempts(self, ctx: ReconContext) -> int:
        """How many tries a block gets (first try + retries)."""
        return 1 + ctx.cfg.max_retries

    def attempt(self, alice: np.ndarray, bob: np.ndarray, attempt_no: int, prev: list,
                ctx: ReconContext, rng: np.random.Generator, block_index: int) -> AttemptResult:
        """
        Try to make ``bob`` equal to ``alice`` (one block).

        ``prev`` holds the AttemptResults already made for this block (so a retry can be
        stronger, or continue from ``prev[-1].corrected``). Do NOT peek at ``alice`` to decide
        what to correct: only use information that would really have been published, and
        report all of it in ``leaked_bits``.
        """
        raise NotImplementedError

    # ---- optional narration hooks (what makes the step log educational) -----------------
    def describe(self, ctx: ReconContext, step) -> None:
        """Add formulas / notes / parameters to the log Step before the blocks are processed."""

    def after(self, ctx: ReconContext, result, step) -> None:
        """Add method-specific tables or notes after all blocks are done."""
