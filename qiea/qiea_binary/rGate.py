# rGate.py
"""
Rotation gate for QIEA (minimal, towards global best bit).

Behaviour:
- rotate theta by +/- delta depending on target_bit vs current measured bit
- clip theta to [theta_min, theta_max]

Exports:
- NAME, DEFAULT_PARAMS
- Gate class with rotate_theta and batch_update
"""

import math
import numpy as np
from typing import Optional

NAME = "RotationGate"
DEFAULT_PARAMS = {"delta": 0.02 * math.pi, "theta_min": 0.0, "theta_max": math.pi / 2.0}

class Gate:
    def __init__(self, params: Optional[dict] = None):
        p = DEFAULT_PARAMS.copy()
        if params:
            p.update(params)
        self.delta = float(p["delta"])
        self.theta_min = float(p["theta_min"])
        self.theta_max = float(p["theta_max"])

    def rotate_theta(self, theta: float, target_bit: int, current_bit: int) -> float:
        """
        Rotate a single theta toward the target bit using fixed delta.
        """
        if int(target_bit) == 1 and int(current_bit) == 0:
            theta += self.delta
        elif int(target_bit) == 0 and int(current_bit) == 1:
            theta -= self.delta

        # Clip to valid range
        if theta < self.theta_min:
            theta = self.theta_min
        elif theta > self.theta_max:
            theta = self.theta_max
        return float(theta)

    def batch_update(self, thetas: np.ndarray, measured_pop: np.ndarray, gbest: np.ndarray) -> np.ndarray:
        """
        Update all thetas according to measured population and global best bits.
        Vectorized for speed.
        """
        # gbest is (nbits,), measured_pop is (pop_size, nbits)
        # target_bit == 1 and current_bit == 0  =>  +delta
        # target_bit == 0 and current_bit == 1  =>  -delta
        # This is exactly (target - current) * delta
        
        diff = gbest.astype(float) - measured_pop.astype(float)
        thetas = thetas + diff * self.delta
        
        return np.clip(thetas, self.theta_min, self.theta_max)


    def __repr__(self):
        return f"{NAME}(delta={self.delta:.6g})"
