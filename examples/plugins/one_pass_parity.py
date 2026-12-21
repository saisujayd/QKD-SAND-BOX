"""
EXAMPLE PLUGIN: a minimal error-correction method living outside the package.

    python -m qkd --plugin examples/plugins/one_pass_parity.py run \
        --set reconciliation.method=one_pass_parity --set reconciliation.max_retries=8 \
        --set channel.bit_error_prob=0.01

One pass of "compare the parity of each small block, binary-search one error in every odd block".
It is much weaker than Cascade (blocks with 2 errors slip through, so the hash check fails and the block is
retried with SMALLER blocks, so raise reconciliation.max_retries to ~8) but it shows everything a
method has to do. It can still fail on unlucky seeds: that is the point of the verification step.
"""

from dataclasses import dataclass

import numpy as np

from qkd.config import P
from qkd.reconciliation import AttemptResult, Reconciler
from qkd.reconciliation.cascade import cascade
from qkd.registry import register_reconciler


@dataclass
class Options:                                   # appears as ec.one_pass_parity.* in GUI / CLI / JSON
    block_factor: float = P(0.73, "First block length = factor / QBER.", min=0.05, max=5.0)
    shrink_on_retry: float = P(0.7, "A failed block is retried with blocks this much smaller.",
                               min=0.1, max=0.95)


@register_reconciler
class OnePassParity(Reconciler):
    name = "one_pass_parity"
    description = "One-pass parity + binary search (teaching example, weaker than Cascade)."
    Options = Options
    table_columns = ["block length k", "parities leaked", "corrections"]

    def describe(self, ctx, step):
        step.note("Each block's parity is compared (1 leaked bit). A differing parity means an odd number of "
                  "errors; a binary search (log2 k more leaked bits) finds and flips one. Blocks with an "
                  "even number of errors look fine and slip through: the hash check catches them.", "detailed")

    def attempt(self, alice, bob, attempt_no, prev, ctx, rng, block_index):
        o = ctx.options
        factor = o.block_factor * (o.shrink_on_retry ** attempt_no)
        start = prev[-1].corrected if prev else bob            # continue from the previous result
        fixed, leaked, info = cascade(alice, start, ctx.q_est, passes=1, k1_factor=factor, rng=rng)
        return AttemptResult(fixed, leaked, info, [info["k1"], leaked, info["corrections"]])
