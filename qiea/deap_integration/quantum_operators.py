# quantum_operators.py
"""
Bridge between QIEA quantum gates and DEAP's mutation operator interface.

Each wrapper:
  1. Looks up (or initialises) theta angles from a ThetaRegistry
  2. Applies the original quantum gate logic (imported from qiea.qiea_binary.*)
  3. Re-measures theta → binary via sin²(theta)
  4. Updates the DEAP individual in-place
  5. Returns (individual,) as DEAP requires

The theta_registry keeps the quantum probability state alive across
generations so that gates accumulate their effect properly.
"""

import math
import numpy as np

# ── Import existing gate modules ──────────────────────────────────────────
from qiea.qiea_binary import hGate, rGate, xGate, zGate, sqrtNotGate


# ══════════════════════════════════════════════════════════════════════════
#  ThetaRegistry  – stores per-individual theta arrays
# ══════════════════════════════════════════════════════════════════════════
class ThetaRegistry:
    """
    Maps individual id() → numpy theta array.

    When an individual is seen for the first time (e.g. created by
    crossover), its theta is derived from its current binary bits using
    the inverse of the QIEA measurement formula:

        measurement:  prob = sin²(theta)
        inverse:      theta = arcsin(√prob)

    For bit=1 we set prob=0.9 (high confidence the bit should stay 1).
    For bit=0 we set prob=0.1 (high confidence the bit should stay 0).
    """

    # Fixed angles derived from inverse-sin of sqrt(prob)
    THETA_HIGH = math.asin(math.sqrt(0.9))   # ≈ 1.2490 rad  (bit was 1)
    THETA_LOW  = math.asin(math.sqrt(0.1))   # ≈ 0.3217 rad  (bit was 0)

    def __init__(self):
        self._store: dict[int, np.ndarray] = {}

    # ── public API ────────────────────────────────────────────────────
    def get_or_create(self, individual) -> np.ndarray:
        """Return stored theta; create from binary if first encounter."""
        key = id(individual)
        if key not in self._store:
            self._store[key] = self._binary_to_theta(individual)
        return self._store[key]

    def update(self, individual, theta: np.ndarray):
        """Store updated theta after a gate has been applied."""
        self._store[id(individual)] = theta

    def remove(self, individual):
        """Drop entry (call when individual is discarded)."""
        self._store.pop(id(individual), None)

    def clear(self):
        """Wipe entire registry (e.g. between runs)."""
        self._store.clear()

    # ── internal ──────────────────────────────────────────────────────
    @classmethod
    def _binary_to_theta(cls, individual) -> np.ndarray:
        """
        Convert a binary list → theta array using the *inverse* of
        the QIEA measurement formula  prob = sin²(theta).

        This is NOT random — it is the mathematically correct inverse:
            bit=1  →  theta ≈ 1.25 rad  (sin²θ ≈ 0.9)
            bit=0  →  theta ≈ 0.32 rad  (sin²θ ≈ 0.1)
        """
        arr = np.array(individual, dtype=float)
        theta = np.where(arr == 1, cls.THETA_HIGH, cls.THETA_LOW)
        return theta


# ══════════════════════════════════════════════════════════════════════════
#  Helper: measure theta → binary
# ══════════════════════════════════════════════════════════════════════════
def _measure(theta: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Collapse theta to binary using sin²(theta) probabilities."""
    probs = np.sin(theta) ** 2
    return (rng.rand(len(probs)) < probs).astype(int)


# ══════════════════════════════════════════════════════════════════════════
#  Gate instances (created once, reused)
# ══════════════════════════════════════════════════════════════════════════
_gate_cache: dict[str, object] = {}


def _get_gate(name: str, params: dict | None = None):
    """Lazily create and cache a gate instance."""
    key = f"{name}_{params}"
    if key not in _gate_cache:
        module_map = {
            "H": hGate,
            "R": rGate,
            "X": xGate,
            "Z": zGate,
            "SQRT_NOT": sqrtNotGate,
        }
        mod = module_map[name]
        _gate_cache[key] = mod.Gate(params)
    return _gate_cache[key]


# ══════════════════════════════════════════════════════════════════════════
#  DEAP-compatible mutation wrappers
#  Signature: fn(individual, ...) → (individual,)
# ══════════════════════════════════════════════════════════════════════════

def hadamard_mutate(individual, theta_registry, rng, indpb=1.0):
    """Apply Hadamard gate (exploration reset) as DEAP mutation."""
    theta = theta_registry.get_or_create(individual)
    gate = _get_gate("H")

    # batch_update expects (pop_size, n_bits) → reshape to 1 row
    theta_2d = theta.reshape(1, -1)
    theta_2d = gate.batch_update(theta_2d)
    theta = theta_2d.flatten()

    # Measure back to binary
    new_bits = _measure(theta, rng)
    individual[:] = new_bits.tolist()
    theta_registry.update(individual, theta)
    return (individual,)


def rotation_mutate(individual, theta_registry, gbest, rng, delta=0.02 * math.pi):
    """Apply Rotation gate (learning toward global best) as DEAP mutation."""
    theta = theta_registry.get_or_create(individual)
    gate = _get_gate("R", {"delta": delta})

    theta_2d = theta.reshape(1, -1)
    measured_2d = np.array(individual, dtype=int).reshape(1, -1)
    gbest_arr = np.array(gbest, dtype=int)

    theta_2d = gate.batch_update(theta_2d, measured_2d, gbest_arr)
    theta = theta_2d.flatten()

    new_bits = _measure(theta, rng)
    individual[:] = new_bits.tolist()
    theta_registry.update(individual, theta)
    return (individual,)


def pauli_x_mutate(individual, theta_registry, rng, indpb=1.0):
    """Apply Pauli-X gate (bit-flip / strong mutation) as DEAP mutation."""
    theta = theta_registry.get_or_create(individual)
    gate = _get_gate("X")

    theta_2d = theta.reshape(1, -1)
    theta_2d = gate.batch_update(theta_2d)
    theta = theta_2d.flatten()

    new_bits = _measure(theta, rng)
    individual[:] = new_bits.tolist()
    theta_registry.update(individual, theta)
    return (individual,)


def pauli_z_mutate(individual, theta_registry, rng, indpb=1.0):
    """Apply Pauli-Z gate (identity / stabiliser) as DEAP mutation."""
    theta = theta_registry.get_or_create(individual)
    gate = _get_gate("Z")

    theta_2d = theta.reshape(1, -1)
    theta_2d = gate.batch_update(theta_2d)
    theta = theta_2d.flatten()

    new_bits = _measure(theta, rng)
    individual[:] = new_bits.tolist()
    theta_registry.update(individual, theta)
    return (individual,)


def sqrt_not_mutate(individual, theta_registry, rng, indpb=1.0):
    """Apply √NOT gate (gentle mutation) as DEAP mutation."""
    theta = theta_registry.get_or_create(individual)
    gate = _get_gate("SQRT_NOT")

    theta_2d = theta.reshape(1, -1)
    theta_2d = gate.batch_update(theta_2d)
    theta = theta_2d.flatten()

    new_bits = _measure(theta, rng)
    individual[:] = new_bits.tolist()
    theta_registry.update(individual, theta)
    return (individual,)


# ══════════════════════════════════════════════════════════════════════════
#  Lookup dict for easy access by gate key
# ══════════════════════════════════════════════════════════════════════════
GATE_MUTATE_MAP = {
    "H":        hadamard_mutate,
    "R":        rotation_mutate,
    "X":        pauli_x_mutate,
    "Z":        pauli_z_mutate,
    "SQRT_NOT": sqrt_not_mutate,
}
