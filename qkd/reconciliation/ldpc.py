"""
ldpc.py
-------
Regular LDPC codes (Gallager construction) and a vectorised normalised
min-sum belief-propagation decoder for *syndrome decoding*.

Why syndrome decoding?  Alice publishes the syndrome  s = H a  of her key.
Bob computes  H b  and XORs it with s to get  H (a XOR b) = H e,  the syndrome of the
*error pattern* e.  Belief propagation then finds the most likely sparse e,
and Bob flips those bits.  The leaked information is exactly the m syndrome bits.
"""

from __future__ import annotations

import numpy as np

PAD_LLR = 25.0                       # padding bits are known to both parties


class LDPCCode:
    """(d_v, d_c)-regular code of length n (n must be a multiple of d_c)."""

    def __init__(self, n: int, d_v: int, d_c: int, seed: int):
        if n % d_c:
            raise ValueError("code length must be a multiple of d_c")
        self.n, self.d_v, self.d_c = n, d_v, d_c
        rng = np.random.default_rng(seed)
        rows = n // d_c
        layers = [np.arange(n)] + [rng.permutation(n) for _ in range(d_v - 1)]
        # check_vars[i] = the d_c variable nodes in parity check i
        self.check_vars = np.vstack([lay.reshape(rows, d_c) for lay in layers])
        self.m = self.check_vars.shape[0]
        self.rate = 1.0 - self.m / n

    def syndrome(self, bits: np.ndarray) -> np.ndarray:
        return np.bitwise_xor.reduce(bits[self.check_vars], axis=1).astype(np.uint8)

    def decode(self, target_syndrome: np.ndarray, qber: float, max_iter: int,
               normalization: float, known_mask: np.ndarray | None = None):
        """
        Find the error pattern e with H e = target_syndrome.
        Returns (e, iterations, converged).
        """
        n, m, V = self.n, self.m, self.check_vars
        qber = float(np.clip(qber, 1e-4, 0.5 - 1e-4))
        llr = np.full(n, np.log((1 - qber) / qber))
        if known_mask is not None:
            llr[known_mask] = PAD_LLR
        syn_sign = np.where(target_syndrome == 1, -1.0, 1.0)[:, None]
        v2c = llr[V]
        e = np.zeros(n, dtype=np.uint8)
        for it in range(1, max_iter + 1):
            sgn = np.where(v2c >= 0, 1.0, -1.0)
            mag = np.abs(v2c)
            row_sign = sgn.prod(axis=1, keepdims=True)
            two = np.partition(mag, 1, axis=1)[:, :2]
            argmin = mag.argmin(axis=1)
            ext_mag = np.broadcast_to(two[:, :1], mag.shape).copy()
            ext_mag[np.arange(m), argmin] = two[:, 1]
            c2v = normalization * syn_sign * row_sign * sgn * ext_mag
            total = llr + np.bincount(V.ravel(), weights=c2v.ravel(), minlength=n)
            e = (total < 0).astype(np.uint8)
            if np.array_equal(self.syndrome(e), target_syndrome):
                return e, it, True
            v2c = total[V] - c2v
        return e, max_iter, False


# Rate ladder: dv = 3, increasing dc  ->  rates 0.25 ... 0.95
DC_LADDER = [4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 60]


def ladder(d_v: int = 3):
    return [(d_v, dc, 1.0 - d_v / dc) for dc in DC_LADDER]


# Measured error tolerance of each ladder code (block ~4000 bits, 95% decoding success).
# Regular d_v=3 codes lose efficiency at high rate, so the high-rate rungs only work at tiny QBER.
THRESHOLD = {4: 0.150, 5: 0.104, 6: 0.076, 7: 0.056, 8: 0.044, 9: 0.040, 10: 0.030, 12: 0.024,
             14: 0.020, 16: 0.014, 20: 0.010, 25: 0.004, 30: 0.004, 40: 0.002, 60: 0.0005}
