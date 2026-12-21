"""
quantum.py
----------
A small, fully vectorised qubit model.

Every pulse carries a polarisation qubit  |psi> = a|0> + b|1>  stored as a row
of an ``(N, 2)`` complex array, so rotations, Pauli errors and Born-rule
measurements are real linear algebra rather than string look-ups.

Conventions
-----------
basis 0 = Z (rectilinear):  bit 0 -> |0>,  bit 1 -> |1>
basis 1 = X (diagonal)   :  bit 0 -> |+>,  bit 1 -> |->
"""

from __future__ import annotations

import numpy as np

SQRT2 = np.sqrt(2.0)
LABELS = {(0, 0): "|0⟩", (1, 0): "|1⟩", (0, 1): "|+⟩", (1, 1): "|−⟩"}


def prepare(bits: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Return the (N,2) state vectors for the given bits and bases."""
    bits = np.asarray(bits, dtype=np.uint8)
    basis = np.asarray(basis, dtype=np.uint8)
    psi = np.zeros((len(bits), 2), dtype=np.complex128)
    z = basis == 0
    psi[z & (bits == 0), 0] = 1.0
    psi[z & (bits == 1), 1] = 1.0
    x = ~z
    psi[x, 0] = 1.0 / SQRT2
    psi[x & (bits == 0), 1] = 1.0 / SQRT2
    psi[x & (bits == 1), 1] = -1.0 / SQRT2
    return psi


def label(bit: int, basis: int) -> str:
    return LABELS[(int(bit), int(basis))]


def prob_one(psi: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Born rule: probability of outcome 1 when measuring in ``basis``."""
    a, b = psi[:, 0], psi[:, 1]
    p_z = np.abs(b) ** 2
    p_x = np.abs(a - b) ** 2 / 2.0          # overlap with |->
    return np.where(np.asarray(basis) == 0, p_z, p_x)


def measure(psi: np.ndarray, basis: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Projective measurement; returns outcome bits (uint8)."""
    return (rng.random(len(psi)) < prob_one(psi, basis)).astype(np.uint8)


# ---- gates (act on a boolean mask of pulses, in place on a copy) -----------

def apply_x(psi, mask):
    out = psi.copy()
    out[mask] = out[mask][:, ::-1]
    return out


def apply_z(psi, mask):
    out = psi.copy()
    out[mask, 1] *= -1
    return out


def apply_y(psi, mask):
    """Y = iXZ (up to global phase this is X after Z)."""
    return apply_x(apply_z(psi, mask), mask)


def rotate(psi, angles_rad):
    """Rotate every polarisation by its own angle (real rotation matrix)."""
    c, s = np.cos(angles_rad), np.sin(angles_rad)
    out = np.empty_like(psi)
    out[:, 0] = c * psi[:, 0] - s * psi[:, 1]
    out[:, 1] = s * psi[:, 0] + c * psi[:, 1]
    return out


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)
