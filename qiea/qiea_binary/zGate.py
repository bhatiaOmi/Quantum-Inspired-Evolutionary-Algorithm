# zGate.py
"""
Pauli-Z (Phase Flip) gate for QIEA.

Behaviour:
- Does NOT change probabilities
- Acts as a stabilizing / identity operator in theta-space

Note:
- Phase is not represented in QIEA, so Z acts as identity.
"""

import math
import numpy as np
from typing import Optional

NAME = "PauliZGate"

class Gate:
    def __init__(self, params: Optional[dict] = None):
        pass
    def apply_single(self, theta: float) -> float:
        """
        Apply Pauli-Z on a single theta (identity in QIEA).
        """
        # Safety clip (consistency with other gates)
        if theta < 0.0:
            theta = 0.0
        elif theta > math.pi / 2.0:
            theta = math.pi / 2.0
        return float(theta)

    def batch_update(self, thetas: np.ndarray) -> np.ndarray:
        """
        Apply Pauli-Z to all thetas (no change).
        """
        thetas = thetas.copy()
        np.clip(thetas, 0.0, math.pi / 2.0, out=thetas)
        return thetas

    def __repr__(self):
        return NAME
