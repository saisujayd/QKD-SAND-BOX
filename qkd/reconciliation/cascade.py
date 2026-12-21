"""
cascade.py
----------
The Cascade reconciliation protocol (Brassard & Salvail, 1993).

Each pass shuffles the key, cuts it into blocks, and Alice/Bob compare block parities.
A block with different parities contains an odd number of errors; a binary search
(one parity per step) pins one error down.  Fixing a bit in one pass changes the
parity of its blocks in all earlier passes, which "cascades" new corrections.
Every parity that is announced is counted as one leaked bit.
"""

from __future__ import annotations

import numpy as np


def cascade(alice: np.ndarray, bob: np.ndarray, qber: float, passes: int, k1_factor: float,
            rng: np.random.Generator):
    """Correct ``bob`` towards ``alice``. Returns (corrected_bob, leaked_parity_bits, info)."""
    n = len(alice)
    bob = bob.copy()
    q = max(qber, 1e-3)
    k = max(4, int(np.ceil(k1_factor / q)))
    leaked = 0
    perms, block_of, k_sizes = [], [], []
    diff = []                              # diff[j][block] = 1 if block parity currently differs
    pass_log = []

    def parity_leak(idx):
        """Alice and Bob exchange the parity of positions idx (1 leaked bit)."""
        nonlocal leaked
        leaked += 1
        return int(alice[idx].sum() & 1) ^ int(bob[idx].sum() & 1)

    def binary_search(idx):
        """Find and flip one error in a block known to have odd #errors."""
        nonlocal leaked
        lo = idx
        while len(lo) > 1:
            half = lo[: len(lo) // 2]
            if parity_leak(half):          # left half has the (odd) error
                lo = half
            else:
                lo = lo[len(lo) // 2:]
        return int(lo[0])

    fixed_total = 0
    for p in range(passes):
        perm = np.arange(n) if p == 0 else rng.permutation(n)
        ks = k if p == 0 else k * 2 ** p
        ks = min(ks, n)
        bo = np.empty(n, dtype=np.int64)
        nblocks = int(np.ceil(n / ks))
        bo[perm] = np.arange(n) // ks
        perms.append(perm); block_of.append(bo); k_sizes.append(ks)
        diff.append(np.zeros(nblocks, dtype=np.uint8))
        fixed_pass = 0

        for b in range(nblocks):
            idx = perm[b * ks:(b + 1) * ks]
            diff[p][b] = parity_leak(idx)
        # work-list of (pass, block) with differing parity, smallest block first
        def pending():
            cands = [(k_sizes[j], j, b) for j in range(p + 1) for b in np.nonzero(diff[j])[0]]
            return min(cands) if cands else None
        guard = 0
        while (item := pending()) is not None and guard < 10 * n:
            guard += 1
            _, j, b = item
            idx = perms[j][b * k_sizes[j]:(b + 1) * k_sizes[j]]
            x = binary_search(idx)
            bob[x] ^= 1
            fixed_pass += 1
            for jj in range(p + 1):                     # parity of x's block flips in every pass
                diff[jj][block_of[jj][x]] ^= 1
        fixed_total += fixed_pass
        pass_log.append(dict(pass_no=p + 1, block_size=ks, blocks=nblocks, corrections=fixed_pass))
    return bob, leaked, dict(passes=pass_log, corrections=fixed_total, k1=k)
