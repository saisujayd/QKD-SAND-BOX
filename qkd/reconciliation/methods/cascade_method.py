"""Cascade reconciliation (interactive parities + binary search)."""

from __future__ import annotations

from dataclasses import dataclass

from ...config import P
from ...registry import register_reconciler
from ..base import AttemptResult, Reconciler
from ..cascade import cascade


@dataclass
class CascadeOptions:
    passes: int = P(4, "Number of Cascade passes (each pass doubles the block size). A failed block is "
                       "retried with 2 more passes.", min=1, max=12)
    k1_factor: float = P(0.73, "First block size = factor / QBER (0.73 is the original Cascade value).",
                         min=0.1, max=5.0)


@register_reconciler
class CascadeReconciler(Reconciler):
    name = "cascade"
    description = "Cascade: shuffle, compare block parities, binary-search errors, back-track through earlier passes."
    Options = CascadeOptions
    table_columns = ["config", "parities leaked", "corrections", "-"]

    def describe(self, ctx, step):
        step.note("Cascade: shuffle, split into blocks, compare parities, binary-search each odd block, "
                  "and back-track through earlier passes. Each announced parity is one leaked bit.", "detailed")

    def attempt(self, a, b, attempt_no, prev, ctx, rng, bi):
        o = ctx.options
        passes = o.passes + 2 * attempt_no
        start = prev[-1].corrected if prev else b            # a retry continues from the partial result
        work, leaked, info = cascade(a, start, ctx.q_est,
                                     passes, o.k1_factor, rng)
        return AttemptResult(work, leaked, info,
                             [f"{passes} passes, k1={info['k1']}", leaked, info["corrections"], "-"])

    def after(self, ctx, result, step):
        for blk in result.blocks[:2]:
            if blk.attempts:
                a0 = blk.attempts[0]
                step.table(f"Cascade passes, block {blk.index}",
                           ["pass", "block size", "blocks", "corrections"],
                           [[p["pass_no"], p["block_size"], p["blocks"], p["corrections"]]
                            for p in a0["info"]["passes"]], level="full")
