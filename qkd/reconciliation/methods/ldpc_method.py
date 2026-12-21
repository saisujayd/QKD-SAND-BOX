"""LDPC syndrome-decoding reconciliation (one-way, belief propagation)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...config import P
from ...quantum import binary_entropy
from ...registry import register_reconciler
from ..base import AttemptResult, Reconciler, ReconContext
from ..ldpc import LDPCCode, THRESHOLD, ladder


@dataclass
class LdpcOptions:
    auto_code: bool = P(True, "Pick the code rate from the QBER (and retry with lower rates). "
                              "If off, always use the manual degrees below.")
    efficiency_f: float = P(1.3, "Target efficiency f: leak about f*n*h(QBER) bits (1.0 = Shannon limit; the "
                                 "chosen code is also limited by its measured error tolerance).",
                            min=1.0, max=3.0)
    manual_dv: int = P(3, "Variable-node degree (manual mode).", min=2, max=6)
    manual_dc: int = P(8, "Check-node degree (manual mode). Rate = 1 - dv/dc.", min=3, max=64)
    max_iter: int = P(100, "Maximum belief-propagation iterations.", min=1, max=2000)
    normalization: float = P(0.8, "Normalised min-sum scaling factor.", min=0.1, max=1.0)
    code_seed: int = P(12345, "Seed of the public random LDPC graph.", min=0, max=2**31 - 1)


@register_reconciler
class LdpcReconciler(Reconciler):
    name = "ldpc"
    description = "One-way LDPC syndrome decoding with a rate ladder (normalised min-sum belief propagation)."
    Options = LdpcOptions
    table_columns = ["code", "syndrome bits", "BP iters", "converged"]

    def prepare(self, ctx):
        o = ctx.options
        if not o.auto_code:
            lad = [(o.manual_dv, o.manual_dc, 1 - o.manual_dv / o.manual_dc)]
            ctx.state.update(lad=lad, start=0, target=float("nan"))
            return
        q = ctx.q_design
        target = 1.0 - o.efficiency_f * float(binary_entropy(q)) if q > 0 else 1.0
        lad = ladder(3)
        start = 0
        for i, (_, dc, r) in enumerate(lad):
            if r <= target and THRESHOLD[dc] >= q:
                start = i
        ctx.state.update(lad=lad, start=start, target=target)

    def max_attempts(self, ctx):
        return 1 + (ctx.cfg.max_retries if ctx.options.auto_code else 0)

    def describe(self, ctx, step):
        o, st = ctx.options, ctx.state
        lad, i0 = st["lad"], st["start"]
        if o.auto_code:
            step.formula(f"design QBER = {ctx.q_est:.4f}·(1+{ctx.cfg.qber_margin}) = {ctx.q_design:.4f};  "
                         f"target rate ≤ 1 - f·h = {st['target']:.3f} (f={o.efficiency_f})")
        step.note(f"Starting code: ({lad[i0][0]},{lad[i0][1]})-regular LDPC, rate {lad[i0][2]:.3f}. "
                  "Alice sends the syndrome H·a; Bob runs belief propagation on H·(a⊕b) to locate "
                  "his errors. If verification fails, the next try uses a lower-rate (stronger) code.",
                  "detailed")

    def attempt(self, a, b, attempt_no, prev, ctx, rng, bi):
        o, lad = ctx.options, ctx.state["lad"]
        idx = ctx.state["start"] if not prev else max(0, prev[-1].info["idx"] - 1)
        d_v, d_c, rate = lad[idx]
        size = len(a)
        n_code = int(np.ceil(size / d_c) * d_c)              # pad up to a multiple of d_c
        pad = n_code - size
        known = np.zeros(n_code, dtype=bool); known[size:] = True
        a_p = np.concatenate([a, np.zeros(pad, np.uint8)])   # padding is known to both sides
        b_p = np.concatenate([b, np.zeros(pad, np.uint8)])
        code = LDPCCode(n_code, d_v, d_c, o.code_seed + bi * 101 + attempt_no)
        target_s = code.syndrome(a_p) ^ code.syndrome(b_p)   # syndrome of the error pattern
        e, iters, conv = code.decode(target_s, ctx.q_design, o.max_iter, o.normalization, known)
        return AttemptResult((b_p ^ e)[:size], code.m,
                             dict(idx=idx, d_v=d_v, d_c=d_c, rate=rate, n_code=n_code, pad=pad,
                                  m=code.m, iterations=iters, converged=conv),
                             [f"({d_v},{d_c}) r={rate:.2f}", code.m, iters, "yes" if conv else "no"])
