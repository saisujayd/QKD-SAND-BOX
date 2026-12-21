import numpy as np
import pytest
from qkd.config import ReconciliationConfig
from qkd.reconciliation import reconcile
from qkd.reconciliation.ldpc import LDPCCode
from qkd.quantum import binary_entropy


def keys(n, q, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n).astype(np.uint8)
    return a, a ^ (rng.random(n) < q).astype(np.uint8), rng


@pytest.mark.parametrize("method", ["ldpc", "cascade"])
@pytest.mark.parametrize("q", [0.0, 0.01, 0.03, 0.06])
def test_methods_correct_errors(method, q):
    a, b, rng = keys(20_000, q)
    cfg = ReconciliationConfig(); cfg.method = method
    r = reconcile(a, b, max(q, 1e-3), cfg, rng)
    assert r.verified and np.array_equal(r.alice_key, r.bob_key) and r.n_out == len(a)


def test_cascade_is_close_to_shannon():
    a, b, rng = keys(40_000, 0.03)
    cfg = ReconciliationConfig(); cfg.method = "cascade"
    r = reconcile(a, b, 0.03, cfg, rng)
    assert r.syndrome_bits / (len(a) * binary_entropy(0.03)) < 1.3


def test_hopeless_noise_fails_safely_and_counts_leak():
    a, b, rng = keys(4000, 0.30)
    cfg = ReconciliationConfig()
    r = reconcile(a, b, 0.05, cfg, rng)        # decoder told the wrong QBER
    assert not r.verified and r.n_out == 0 and r.discarded_bits == len(a)
    assert r.leaked_bits >= cfg.verify_bits    # failed attempts still leak


def test_output_keys_always_equal_when_verified():
    for seed in range(5):
        a, b, rng = keys(6000, 0.04, seed)
        r = reconcile(a, b, 0.04, ReconciliationConfig(), rng)
        if r.n_out:
            assert np.array_equal(r.alice_key, r.bob_key)


def test_non_multiple_block_sizes_need_no_unknown_padding():
    a, b, rng = keys(1234, 0.02)
    cfg = ReconciliationConfig(); cfg.block_size = 500
    r = reconcile(a, b, 0.02, cfg, rng)
    assert r.verified and r.n_out == 1234


def test_ldpc_syndrome_of_error_pattern():
    code = LDPCCode(1200, 3, 6, seed=1)
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 1200).astype(np.uint8)
    e = (rng.random(1200) < 0.04).astype(np.uint8)
    assert np.array_equal(code.syndrome(a) ^ code.syndrome(a ^ e), code.syndrome(e))
    dec, it, ok = code.decode(code.syndrome(e), 0.04, 100, 0.8)
    assert ok and np.array_equal(dec, e)
