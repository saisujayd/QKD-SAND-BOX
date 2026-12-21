"""
optics.py
---------
Source, channel, eavesdropper and detector models.

Pulse flow:   Alice (source)  ->  Eve  ->  channel  ->  Bob (detector)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import quantum as q
from .config import ChannelConfig, DetectorConfig, EveConfig, SourceConfig


@dataclass
class Pulses:
    """A train of pulses in flight."""
    psi: np.ndarray            # (N,2) complex polarisation state
    photons: np.ndarray        # (N,) int, photons currently in each pulse
    tag: np.ndarray            # (N,) basis the state was last prepared in (for the
                               # basis-independent 'bit_error_prob' channel model)


# ----------------------------------------------------------------------------
# Alice
# ----------------------------------------------------------------------------

def emit(cfg: SourceConfig, psi, tag, rng: np.random.Generator) -> Pulses:
    """Put the protocol's qubit states into pulses with a photon number from the chosen source."""
    n = len(psi)
    if cfg.source_type == "single_photon":
        k = np.ones(n, dtype=np.int64)
    else:
        k = rng.poisson(cfg.mean_photon_number, size=n).astype(np.int64)
    return Pulses(psi, k, np.asarray(tag, dtype=np.uint8))


# ----------------------------------------------------------------------------
# Channel
# ----------------------------------------------------------------------------

def transmittance(cfg: ChannelConfig) -> float:
    d = cfg.distance_km
    if cfg.channel_type == "ideal":
        return 1.0
    if cfg.channel_type == "fiber":
        loss_db = cfg.attenuation_db_per_km * d + cfg.extra_loss_db
        return 10 ** (-loss_db / 10)
    # free space: geometric spreading (beam diameter grows with divergence) + atmosphere
    beam_cm = cfg.tx_aperture_cm + 2 * cfg.divergence_urad * 1e-6 * d * 1e3 * 100
    geometric = min(1.0, (cfg.rx_aperture_cm / beam_cm) ** 2)
    atmos_db = cfg.atmosphere_db_per_km * d + cfg.extra_loss_db
    return geometric * 10 ** (-atmos_db / 10)


def channel_transmit(cfg: ChannelConfig, p: Pulses, rng: np.random.Generator):
    """Apply loss and noise. Returns (new_pulses, info-dict of counts)."""
    n = len(p.psi)
    T = transmittance(cfg)
    survivors = rng.binomial(p.photons, T) if T < 1.0 else p.photons.copy()
    psi = p.psi
    info = {"transmittance": T}

    # --- polarisation rotation: fixed misalignment + random drift
    theta = np.full(n, np.deg2rad(cfg.misalignment_deg))
    if cfg.drift_sigma_deg > 0:
        theta = theta + rng.normal(0.0, np.deg2rad(cfg.drift_sigma_deg), n)
    if np.any(theta != 0):
        psi = q.rotate(psi, theta)

    # --- encoded-bit flip (binary symmetric): X on Z-tagged, Z on X-tagged
    if cfg.bit_error_prob > 0:
        hit = rng.random(n) < cfg.bit_error_prob
        psi = q.apply_x(psi, hit & (p.tag == 0))
        psi = q.apply_z(psi, hit & (p.tag == 1))
        info["bit_errors_applied"] = int(hit.sum())
    # --- Pauli errors
    if cfg.pauli_x_prob > 0:
        psi = q.apply_x(psi, rng.random(n) < cfg.pauli_x_prob)
    if cfg.pauli_z_prob > 0:
        psi = q.apply_z(psi, rng.random(n) < cfg.pauli_z_prob)
    if cfg.depolarizing_prob > 0:
        hit = rng.random(n) < cfg.depolarizing_prob
        which = rng.integers(0, 3, n)
        psi = q.apply_x(psi, hit & (which == 0))
        psi = q.apply_y(psi, hit & (which == 1))
        psi = q.apply_z(psi, hit & (which == 2))
    return Pulses(psi, survivors, p.tag), info


# ----------------------------------------------------------------------------
# Eve
# ----------------------------------------------------------------------------

@dataclass
class EveRecord:
    """What the eavesdropper did (for the log and security accounting)."""
    attacked: np.ndarray                                 # bool mask
    basis: np.ndarray = field(default=None)              # her measurement basis
    outcome: np.ndarray = field(default=None)            # her measured bit


def eve_attack(cfg: EveConfig, p: Pulses, rng: np.random.Generator):
    n = len(p.psi)
    if cfg.attack == "none":
        return p, EveRecord(np.zeros(n, dtype=bool))
    attacked = (rng.random(n) < cfg.interception_prob) & (p.photons >= 1)
    basis = (rng.random(n) >= cfg.p_z_eve).astype(np.uint8)
    outcome = q.measure(p.psi, basis, rng)
    resent = q.prepare(outcome, basis)
    psi = np.where(attacked[:, None], resent, p.psi)
    tag = np.where(attacked, basis, p.tag).astype(np.uint8)
    return Pulses(psi, p.photons, tag), EveRecord(attacked, basis, outcome)


# ----------------------------------------------------------------------------
# Bob
# ----------------------------------------------------------------------------

def detect(cfg: DetectorConfig, p: Pulses, bob_basis, rng: np.random.Generator):
    """Returns (bob_bits, click_mask, dark_mask)."""
    n = len(p.psi)
    p_click = 1.0 - (1.0 - cfg.efficiency) ** p.photons          # >=1 photon, each detected w.p. eta
    signal = (p.photons >= 1) & (rng.random(n) < p_click)
    dark = (~signal) & (rng.random(n) < cfg.dark_count_prob)
    bits = q.measure(p.psi, bob_basis, rng)
    bits = np.where(dark, rng.integers(0, 2, n, dtype=np.uint8), bits).astype(np.uint8)
    click = signal | dark
    return bits, click, dark
