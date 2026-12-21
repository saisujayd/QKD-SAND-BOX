"""
privacy.py
----------
Privacy amplification: Toeplitz (universal) hashing + secret-key-length formula.
Also provides the universal-hash tag used to verify reconciled blocks.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from .quantum import binary_entropy


def toeplitz_hash(key_bits, out_len: int, seed_bits) -> np.ndarray:
    """
    out = T . key  (mod 2)   with  T[i, j] = seed[i - j + n - 1]   (r x n Toeplitz matrix).

    A Toeplitz matrix is a 2-universal hash family needing only n + r - 1 seed bits.
    Evaluated as a convolution with an FFT, so million-bit keys are fast and the
    r x n matrix is never built.
    """
    key = np.asarray(key_bits, dtype=np.float64)
    seed = np.asarray(seed_bits, dtype=np.float64)
    n, r = len(key), int(out_len)
    if r <= 0 or n == 0:
        return np.zeros(0, dtype=np.uint8)
    if len(seed) < n + r - 1:
        raise ValueError("Toeplitz seed too short: need n + r - 1 bits.")
    conv = fftconvolve(seed[: n + r - 1], key)
    return (np.rint(conv[n - 1: n - 1 + r]).astype(np.int64) & 1).astype(np.uint8)


def toeplitz_hash_dense(key_bits, out_len, seed_bits):
    """Reference implementation (explicit matrix) used by the tests."""
    n, r = len(key_bits), out_len
    i = np.arange(r)[:, None]; j = np.arange(n)[None, :]
    T = np.asarray(seed_bits, dtype=np.int64)[i - j + n - 1]
    return ((T @ np.asarray(key_bits, dtype=np.int64)) % 2).astype(np.uint8)


def secret_key_length(n: int, e_phase: float, leak_bits: float, eps_sec: float, eps_cor: float,
                      multi_photon_fraction: float = 0.0, extra_margin: int = 0) -> dict:
    """
    Finite-key secret length (simplified, in the spirit of Tomamichel-Renner / GLLP):

        l = n(1-D) [1 - h(e/(1-D))]  -  leak_EC  -  log2(2/eps_cor)  -  2 log2(1/eps_sec)  -  margin

    n        : reconciled key length
    e        : upper bound on the phase-error rate (= QBER bound for BB84)
    D        : fraction of bits possibly known to an attacker through multi-photon
               pulses (0 for a single-photon source)
    leak_EC  : ALL bits published during reconciliation (syndromes + verification tags)

    Note the first term: Eve's information is limited by the error rate. The old
    version of this simulator left it out, which would have produced insecure keys.
    """
    D = min(max(multi_photon_fraction, 0.0), 1.0)
    if n <= 0 or D >= 1.0:
        e_single = 0.5
    else:
        e_single = min(0.5, e_phase / (1.0 - D))
    eve_info = n * (1 - D) * float(binary_entropy(e_single)) + n * D
    sec_term = 2 * np.log2(1.0 / eps_sec)
    cor_term = np.log2(2.0 / eps_cor)
    raw = n - eve_info - leak_bits - sec_term - cor_term - extra_margin
    return dict(length=max(0, int(np.floor(raw))), raw=float(raw), n=n, e_phase=e_phase,
                multi_photon_fraction=D, eve_info_bits=float(eve_info), leak_bits=float(leak_bits),
                security_term=float(sec_term), correctness_term=float(cor_term),
                extra_margin=extra_margin)


def amplify(alice_key, bob_key, length: int, rng: np.random.Generator) -> dict:
    """Both parties hash with the same public random Toeplitz seed."""
    n = len(alice_key)
    seed = rng.integers(0, 2, n + length - 1, dtype=np.uint8)
    a = toeplitz_hash(alice_key, length, seed)
    b = toeplitz_hash(bob_key, length, seed)
    return dict(alice=a, bob=b, seed=seed, equal=bool(np.array_equal(a, b)))
