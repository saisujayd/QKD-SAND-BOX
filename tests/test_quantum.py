import numpy as np
from qkd import quantum as q

rng = np.random.default_rng(0)
N = 50_000
bits = rng.integers(0, 2, N).astype(np.uint8)
basis = rng.integers(0, 2, N).astype(np.uint8)
psi = q.prepare(bits, basis)


def test_states_are_normalised():
    assert np.allclose((np.abs(psi) ** 2).sum(axis=1), 1.0)


def test_same_basis_is_deterministic():
    assert np.array_equal(q.measure(psi, basis, rng), bits)


def test_wrong_basis_is_random():
    out = q.measure(psi, 1 - basis, rng)
    assert abs((out != bits).mean() - 0.5) < 0.01


def test_rotation_gives_sin_squared_error_in_both_bases():
    th = np.deg2rad(12)
    out = q.measure(q.rotate(psi, np.full(N, th)), basis, rng)
    err = (out != bits)
    for b in (0, 1):
        assert abs(err[basis == b].mean() - np.sin(th) ** 2) < 0.01


def test_pauli_errors_hit_the_right_basis():
    allm = np.ones(N, dtype=bool)
    ex = q.measure(q.apply_x(psi, allm), basis, rng) != bits
    ez = q.measure(q.apply_z(psi, allm), basis, rng) != bits
    ey = q.measure(q.apply_y(psi, allm), basis, rng) != bits
    assert ex[basis == 0].all() and not ex[basis == 1].any()      # X flips Z-basis bits only
    assert ez[basis == 1].all() and not ez[basis == 0].any()      # Z flips X-basis bits only
    assert ey.all()                                                # Y flips both
