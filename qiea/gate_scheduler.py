# gate_scheduler.py
"""
GateScheduler for QIEA Phase 2.
Dynamically selects gates based on generation and population state.

Stage schedule:
  0  -  10% : Hadamard   — maximum exploration, initialise diversity
  10 -  25% : SQRT_NOT   — gentle exploration, smooth probability shifts
  25 -  85% : Rotation   — main learning phase, converge toward best
  85 - 100% : Pauli-Z    — fine tuning, stability

Stagnation override (only AFTER progress >= 0.25 so exploration always runs):
  stagnation_count > 20  → Pauli-X fires for 15 gens per 40-gen cycle
  After those 15 gens    → returns to normal schedule (recovery window)

Fix vs original:
  - Progress guard (>= 0.25) prevents Pauli-X from hijacking early
    exploration stages when an unlucky seed stagnates in generation 5-20.
  - Cycle-based cooldown (15 of every 40 gens) stops X from permanently
    locking the scheduler and starving Rotation/Z of generations.
"""

import importlib


class GateScheduler:
    def __init__(self, config=None):
        self.config = config or {}
        self.strategy = self.config.get("strategy", "default")
        self.gates = {}          # cache so each Gate is instantiated once

        self.gate_module_map = {
            "H":        "qiea.qiea_binary.hGate",
            "R":        "qiea.qiea_binary.rGate",
            "X":        "qiea.qiea_binary.xGate",
            "Z":        "qiea.qiea_binary.zGate",
            "SQRT_NOT": "qiea.qiea_binary.sqrtNotGate",
        }

    # ── internal ──────────────────────────────────────────────────────────────
    def _get_gate(self, gate_key, params=None):
        """Lazy-load and cache gate instances."""
        if gate_key not in self.gates:
            mod_name = self.gate_module_map.get(gate_key)
            if not mod_name:
                raise ValueError(f"Unknown gate key: {gate_key}")
            mod = importlib.import_module(mod_name)
            GateClass = getattr(mod, "Gate")
            self.gates[gate_key] = GateClass(params)
        return self.gates[gate_key]

    # ── public API ────────────────────────────────────────────────────────────
    def get_gate_for_generation(self, gen, max_gen, pop_stats=None):
        """
        Return (gate_instance, label_string) for this generation.

        Parameters
        ----------
        gen       : int   current generation (0-indexed)
        max_gen   : int   total generations
        pop_stats : dict  keys: 'stagnation_count', 'best_fitness'
        """
        progress   = gen / max_gen
        stagnation = pop_stats.get("stagnation_count", 0) if pop_stats else 0

        # ── Stagnation override ───────────────────────────────────────────────
        # Guard 1: only after exploration phases are done (progress >= 0.25)
        #          so Hadamard + SQRT_NOT always get their intended stage.
        # Guard 2: cycle-based cooldown — X fires for 15 of every 40 stagnation
        #          gens, then releases so Rotation/Z can continue working.
        if stagnation > 20 and progress >= 0.25:
            if stagnation % 40 < 15:
                return self._get_gate("X"), "X (stagnation burst)"
            # else: fall through — recovery window back to normal schedule

        # ── Normal stage schedule ─────────────────────────────────────────────
        if progress < 0.10:
            return self._get_gate("H"),        "H (early exploration)"
        elif progress < 0.25:
            return self._get_gate("SQRT_NOT"), "SQRT_NOT (gentle exploration)"
        elif progress < 0.85:
            return self._get_gate("R"),        "R (learning)"
        else:
            return self._get_gate("Z"),        "Z (stability)"

    def __repr__(self):
        return f"GateScheduler(strategy={self.strategy})"
