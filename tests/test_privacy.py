import numpy as np
from qkd.privacy import toeplitz_hash, toeplitz_hash_dense, secret_key_length, amplify


def test_fft_toeplitz_matches_dense():
    rng = np.random.default_rng(1)
    for n, r in [(10, 4), (500, 200), (1000, 1)]:
        k = rng.integers(0, 2, n, dtype=np.uint8); s = rng.integers(0, 2, n + r - 1, dtype=np.uint8)
        assert np.array_equal(toeplitz_hash(k, r, s), toeplitz_hash_dense(k, r, s))


def test_hash_is_linear_over_gf2():
    rng = np.random.default_rng(2)
    a, b = rng.integers(0, 2, 300, dtype=np.uint8), rng.integers(0, 2, 300, dtype=np.uint8)
    s = rng.integers(0, 2, 300 + 100 - 1, dtype=np.uint8)
    assert np.array_equal(toeplitz_hash(a ^ b, 100, s), toeplitz_hash(a, 100, s) ^ toeplitz_hash(b, 100, s))


def test_key_length_monotonic_and_floored():
    from qkd.quantum import binary_entropy as h
    n = 10_000
    leak = lambda e: 1.1 * n * float(h(e)) + 64          # realistic EC leakage
    L = [secret_key_length(n, e, leak(e), 1e-9, 1e-12)["length"] for e in (0.0, 0.02, 0.05, 0.08)]
    assert L == sorted(L, reverse=True) and L[0] > 0
    assert secret_key_length(n, 0.12, leak(0.12), 1e-9, 1e-12)["length"] == 0   # beyond ~11%
    assert secret_key_length(100, 0.01, 5000, 1e-9, 1e-12)["length"] == 0
    assert secret_key_length(n, 0.02, 500, 1e-9, 1e-12, multi_photon_fraction=1.0)["length"] == 0


def test_amplify_same_seed_same_output():
    rng = np.random.default_rng(3)
    k = rng.integers(0, 2, 2000, dtype=np.uint8)
    out = amplify(k, k.copy(), 700, rng)
    assert out["equal"] and len(out["alice"]) == 700
    flipped = k.copy(); flipped[5] ^= 1
    assert not amplify(k, flipped, 700, np.random.default_rng(3))["equal"]   # avalanche
