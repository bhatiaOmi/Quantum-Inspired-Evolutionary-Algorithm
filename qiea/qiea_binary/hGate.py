# hGate.py
"""
Hadamard gate for QIEA (minimal, QIEA-friendly).

Modes:
- "reset": set theta = pi/4 (50-50) — recommended for QIEA exploration reset.
- "transform": apply pseudo-quantum H-transform (keeps some dependence on theta).

Exports:
- NAME, DEFAULT_PARAMS
- Gate class with apply_single and batch_update
"""

import math
import numpy as np
from typing import Optional

NAME = "HadamardGate"
DEFAULT_PARAMS = {"mode": "reset", "epsilon": 1e-12}

class Gate:
    def __init__(self, params: Optional[dict] = None):
        p = DEFAULT_PARAMS.copy()
        if params:
            p.update(params)
        self.mode = str(p["mode"])
        self.epsilon = float(p["epsilon"])
        self.factor = 1.0 / math.sqrt(2.0)
        # constant theta for reset
        self.theta_reset = math.pi / 4.0

    def apply_single(self, theta: float) -> float:
        """
        Apply H-gate on a single theta.
        - 'reset' -> return pi/4
        - 'transform' -> apply H-like amplitude transform then convert back to theta
        """
        if self.mode == "reset":
            return float(self.theta_reset)

        # transform mode: your original quantum-like transform
        alpha = math.cos(theta)
        beta  = math.sin(theta)

        alpha_new = self.factor * (alpha + beta)
        beta_new  = self.factor * (alpha - beta)

        # normalize with epsilon safeguard
        norm = math.hypot(alpha_new, beta_new) + self.epsilon
        alpha_new /= norm
        beta_new  /= norm

        new_theta = math.atan2(beta_new, alpha_new)

        # Clip to [0, pi/2] for QIEA
        if new_theta < 0.0:
            new_theta = 0.0
        elif new_theta > math.pi / 2.0:
            new_theta = math.pi / 2.0

        return float(new_theta)

    def batch_update(self, thetas: np.ndarray) -> np.ndarray:
        """
        Apply gate to population thetas (shape: (pop_size, n_bits)).
        For 'reset' mode this is vectorized and cheap.
        """
        thetas = thetas.copy()
        if self.mode == "reset":
            # set all entries to pi/4
            thetas[:] = self.theta_reset
            return thetas

        # transform mode: vectorized
        alpha = np.cos(thetas)
        beta  = np.sin(thetas)

        alpha_new = self.factor * (alpha + beta)
        beta_new  = self.factor * (alpha - beta)

        # normalize with epsilon safeguard
        norm = np.hypot(alpha_new, beta_new) + self.epsilon
        alpha_new /= norm
        beta_new  /= norm

        new_thetas = np.arctan2(beta_new, alpha_new)
        return np.clip(new_thetas, 0.0, math.pi / 2.0)


    def __repr__(self):
        return f"{NAME}(mode={self.mode})"
