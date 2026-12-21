"""
base.py  -  the contract for a QKD protocol.

A protocol decides (1) what Alice sends for each bit, (2) which measurement Bob makes, and
(3) which detection events are kept ("sifting") and what bit Bob infers from them.  Everything
else (source, Eve, channel, detectors, QBER estimation, error correction, privacy amplification)
is shared by all protocols.

Pulse-level data are plain numpy arrays of length N:
    bits      Alice's raw bit
    setting   Alice's per-pulse encoding choice (BB84: basis; B92: same as the bit; yours: anything int)
    bsetting  Bob's per-pulse measurement choice. 0 = measure in Z, 1 = measure in X.
    bob_raw   the raw outcome of Bob's Z/X measurement (0/1) for pulses that clicked
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import quantum as q


@dataclass
class SiftResult:
    idx: np.ndarray            # pulse indices that end up in the sifted key
    alice_key: np.ndarray      # Alice's sifted bits
    bob_key: np.ndarray        # the bits Bob infers (may differ from alice_key: those are the errors)


class Protocol:
    name: str = ""
    description: str = ""
    Options = None             # optional @dataclass of parameters built with qkd.config.P(...)

    # ---- texts shown in the step log ---------------------------------------------------
    alice_title = "Alice draws random bits"
    alice_what = "Alice draws her random raw bits."
    encode_what = "Each bit is encoded into a photon polarisation state."
    bob_what = "Bob measures each pulse in a basis he picks at random."
    sift_title = "Sifting"
    sift_what = "Bob and Alice publicly discard events that carry no usable key bit."
    sift_formula = "sifted length ≈ N · P(click) · P(event is conclusive)"

    # ---- the physics: override these ---------------------------------------------------
    def alice(self, cfg, opts, rng):
        """Draw (bits, setting)."""
        raise NotImplementedError

    def encode(self, cfg, opts, bits, setting):
        """Return (psi, tag): (N,2) complex qubit states and the 'prepared basis' (0=Z, 1=X) per pulse.
        ``tag`` is only used by the basis-independent ``channel.bit_error_prob`` noise model."""
        raise NotImplementedError

    def bob_setting(self, cfg, opts, n, rng):
        """Draw Bob's measurement basis per pulse (0 = Z, 1 = X)."""
        return (rng.random(n) >= cfg.detector.p_z_bob).astype(np.uint8)

    def sift(self, cfg, opts, bits, setting, bsetting, bob_raw, click) -> SiftResult:
        raise NotImplementedError

    # ---- optional ------------------------------------------------------------------------
    def theory(self, cfg, opts, base: dict) -> dict:
        """Closed-form predictions. ``base`` has transmittance, p_signal, p_click, p_multi_photon.
        Return at least p_sift (P(kept | click)), expected_sifted, qber (nan if unknown)."""
        return dict(p_sift=float("nan"), expected_sifted=float("nan"), qber=float("nan"))

    def phase_error_bound(self, cfg, opts, e_bit: float):
        """Upper bound on the phase error used in privacy amplification, given a bit-error bound.
        Return (e_phase, note-or-None). The default is the BB84 relation e_phase = e_bit."""
        return e_bit, None

    def eve_knowledge(self, cfg, opts, eve, idx, bits, setting):
        """[simulation only] dict with eve_known_fraction / eve_guess_accuracy, or None."""
        return None

    def describe_alice(self, step, cfg, opts, bits, setting) -> None:
        """Add protocol-specific parameters/metrics to the Alice log step."""
        step.metric("fraction of bits equal to 1", float(bits.mean()))

    def setting_letters(self, setting) -> str:
        return "".join("Z" if b == 0 else "X" for b in setting)

    def state_labels(self, bits, setting, k) -> list:
        """Human-readable label of the state sent for the first k pulses."""
        raise NotImplementedError

    def p_sift_label(self) -> str:
        return "sifting probability per detection"
