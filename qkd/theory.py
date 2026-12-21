"""
theory.py
---------
Closed-form (first-order) predictions for a configuration.  The generic part (loss, detection) is here;
the protocol-specific part (sifting probability, QBER) comes from the protocol plugin's ``theory`` hook.
The pipeline prints these next to the simulated numbers.
"""

from __future__ import annotations

import numpy as np

from . import registry
from .config import SimConfig
from .optics import transmittance


def xor_combine(*es):
    """Error probability of independent flips applied one after another."""
    r = 0.0
    for e in es:
        r = r * (1 - e) + e * (1 - r)
    return r


def expected(cfg: SimConfig) -> dict:
    s, c, d = cfg.source, cfg.channel, cfg.detector
    T = transmittance(c)
    if s.source_type == "single_photon":
        p_sig, p_multi = T * d.efficiency, 0.0
    else:
        mu = s.mean_photon_number
        p_sig = 1.0 - np.exp(-mu * T * d.efficiency)
        p_multi = 1.0 - np.exp(-mu) * (1.0 + mu)
    p_click = p_sig + (1 - p_sig) * d.dark_count_prob
    base = dict(transmittance=T, p_signal=p_sig, p_click=p_click, p_multi_photon=p_multi)
    proto = registry.protocols.get(cfg.protocol)
    base.update(proto.theory(cfg, cfg.plugin_options("proto", cfg.protocol), base))
    base["sifted_fraction"] = p_click * base["p_sift"]
    return base
