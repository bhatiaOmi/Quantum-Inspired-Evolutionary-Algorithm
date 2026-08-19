# xGate.py
"""
Pauli-X (Bit Flip) gate for QIEA.

Behaviour:
- Swaps probabilities of 0 and 1
- Acts as a strong mutation operator

Logic:
- theta -> (pi/2 - theta)

This gate ONLY operates on theta values.
"""

import math
import numpy as np
from typing import Optional

NAME = "PauliXGate"

class Gate:
    def __init__(self, params: Optional[dict] = None):
        pass


    def apply_single(self, theta: float) -> float:
        """
        Apply Pauli-X on a single theta.
        """
        new_theta = (math.pi / 2.0) - theta

        # Safety clip to valid QIEA range
        if new_theta < 0.0:
            new_theta = 0.0
        elif new_theta > math.pi / 2.0:
            new_theta = math.pi / 2.0

        return float(new_theta)

    def batch_update(self, thetas: np.ndarray) -> np.ndarray:
        """
        Apply Pauli-X to all thetas.
        Shape: (pop_size, n_bits)
        """
        thetas = thetas.copy()
        thetas[:] = (math.pi / 2.0) - thetas

        # Safety clipping
        np.clip(thetas, 0.0, math.pi / 2.0, out=thetas)
        return thetas

    def __repr__(self):
        return NAME
