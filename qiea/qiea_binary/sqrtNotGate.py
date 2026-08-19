# sqrtNotGate.py
"""
Square Root of NOT (√NOT) gate for QIEA.

Behaviour:
- Partial bit flip
- Gentle mutation operator
- Applying twice ≈ Pauli-X

Logic (theta-space):
- theta -> (theta + (pi/2 - theta)) / 2

Exports:
- NAME
- Gate class with apply_single and batch_update
"""

import math
import numpy as np
from typing import Optional

NAME = "SqrtNotGate"

class Gate:
    def __init__(self, params: Optional[dict] = None):
        pass
    def apply_single(self, theta: float) -> float:
        """
        Apply √NOT to a single theta.
        """
        new_theta = 0.5 * (theta + (math.pi / 2.0 - theta))

        # Safety clip
        if new_theta < 0.0:
            new_theta = 0.0
        elif new_theta > math.pi / 2.0:
            new_theta = math.pi / 2.0

        return float(new_theta)

    def batch_update(self, thetas: np.ndarray) -> np.ndarray:
        """
        Apply √NOT to all thetas.
        Shape: (pop_size, n_bits)
        """
        thetas = thetas.copy()
        thetas[:] = 0.5 * (thetas + (math.pi / 2.0 - thetas))
        np.clip(thetas, 0.0, math.pi / 2.0, out=thetas)
        return thetas

    def __repr__(self):
        return NAME
