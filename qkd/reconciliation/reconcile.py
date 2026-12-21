"""
reconcile.py
------------
The method-independent driver for information reconciliation.

It cuts the key into blocks and, for each block, lets the chosen *method plugin* make attempts.
After every attempt the framework itself verifies the block with a universal-hash tag and counts
every published bit (method bits + tag) as leaked, whether or not the attempt succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import registry
from ..config import ReconciliationConfig
from ..privacy import toeplitz_hash
from ..quantum import binary_entropy
from .base import ReconContext


@dataclass
class BlockRecord:
    index: int
    start: int
    length: int
    attempts: list = field(default_factory=list)   # dicts: info, row, leaked, verified
    verified: bool = False
    errors_corrected: int = 0
    true_errors: int = 0
    leak: int = 0


@dataclass
class ReconciliationResult:
    alice_key: np.ndarray
    bob_key: np.ndarray
    blocks: list
    n_in: int
    n_out: int
    syndrome_bits: int          # bits leaked by the method itself
    verify_bits: int            # bits leaked by verification tags
    leaked_bits: int
    efficiency: float
    verified: bool
    discarded_bits: int
    q_design: float
    method: str = ""
    ctx: object = None


def _tag(bits, verify_bits, rng):
    seed = rng.integers(0, 2, len(bits) + verify_bits - 1, dtype=np.uint8)
    return toeplitz_hash(bits, verify_bits, seed), seed


def make_context(alice_len, qber_est, cfg: ReconciliationConfig, options=None):
    plugin = registry.reconcilers.get(cfg.method)
    if options is None and plugin.Options is not None:
        options = plugin.Options()
    q_design = min(0.49, qber_est * (1.0 + cfg.qber_margin))
    return plugin, ReconContext(cfg, options, qber_est, q_design, alice_len)


def reconcile(alice, bob, qber_est, cfg: ReconciliationConfig, rng: np.random.Generator,
              options=None, progress=None) -> ReconciliationResult:
    alice = np.asarray(alice, dtype=np.uint8)
    bob = np.asarray(bob, dtype=np.uint8)
    L = len(alice)
    plugin, ctx = make_context(L, qber_est, cfg, options)
    plugin.prepare(ctx)

    n_blocks = max(1, int(np.ceil(L / cfg.block_size)))
    sizes = [len(c) for c in np.array_split(np.arange(L), n_blocks)] if L else []
    out_a, out_b, blocks = [], [], []
    method_bits = ver_bits = discarded = 0
    pos = 0
    for bi, size in enumerate(sizes):
        a, b = alice[pos:pos + size], bob[pos:pos + size]
        rec = BlockRecord(bi, pos, size, true_errors=int((a != b).sum()))
        prev = []
        for attempt_no in range(plugin.max_attempts(ctx)):
            ar = plugin.attempt(a, b, attempt_no, prev, ctx, rng, bi)
            corrected = np.asarray(ar.corrected, dtype=np.uint8)
            tag_a, seed = _tag(a, cfg.verify_bits, rng)
            ok = bool(np.array_equal(tag_a, toeplitz_hash(corrected, cfg.verify_bits, seed)))
            ar.corrected = corrected
            method_bits += int(ar.leaked_bits); ver_bits += cfg.verify_bits
            rec.leak += int(ar.leaked_bits) + cfg.verify_bits
            rec.attempts.append(dict(info=ar.info, row=ar.row, leaked=int(ar.leaked_bits), verified=ok))
            prev.append(ar)
            if ok:
                rec.verified = True
                rec.errors_corrected = int((corrected != b).sum())
                out_a.append(a); out_b.append(corrected)
                break
        if not rec.verified:
            discarded += size
        blocks.append(rec)
        pos += size
        if progress:
            progress(bi + 1, len(sizes), rec)

    n_out = int(sum(len(x) for x in out_a))
    ka = np.concatenate(out_a) if out_a else np.zeros(0, np.uint8)
    kb = np.concatenate(out_b) if out_b else np.zeros(0, np.uint8)
    h = float(binary_entropy(qber_est)) if qber_est > 0 else 0.0
    eff = (method_bits / (L * h)) if (L and h > 0) else float("nan")
    return ReconciliationResult(ka, kb, blocks, L, n_out, method_bits, ver_bits, method_bits + ver_bits,
                                eff, bool(blocks) and all(r.verified for r in blocks), discarded,
                                ctx.q_design, cfg.method, ctx)
