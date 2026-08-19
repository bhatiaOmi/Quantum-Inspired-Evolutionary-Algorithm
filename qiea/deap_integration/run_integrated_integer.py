# run_integrated_integer.py
"""
Integrated QIEA for Integer (Bounded) Knapsack Problem.

Uses multi-qubit encoding: each item's quantity is encoded in binary using
ceil(log2(max_qty+1)) qubits. All 5 quantum gates and the gate scheduler
operate on the expanded qubit array unchanged.

Includes all 3 Patvardhan-inspired improvements:
  1. Weight-based θ initialization
  2. Greedy solution as initial best
  3. Size reduction (fix converged qubits)

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_integrated_integer
"""

import os
import copy
import json
import time
import math
import random
import argparse
import numpy as np

from deap import base, creator, tools

from qiea.qieaIntegerKnapsack import (
    load_integer_knapsack,
    encode_to_binary,
    decode_to_integer,
    fitness_integer,
    repair_integer,
    weight_based_theta_integer,
    compute_greedy_integer,
)
from qiea.gate_scheduler import GateScheduler


# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime

# ── Hyperparameters ────────────────────────────────────────────────────────────
STAGNATION_RESET_THRESHOLD = 20
RESET_FRACTION             = 0.30
SIZE_REDUCTION_START       = 200
SIZE_REDUCTION_INTERVAL    = 100
FIX_THRESHOLD_HIGH         = 0.98
FIX_THRESHOLD_LOW          = 0.02


# ── Individual factory ─────────────────────────────────────────────────────────
def make_individual(inst, IndClass, base_theta):
    """
    Create one DEAP individual for integer knapsack.
    theta operates on the expanded qubit array (total_qubits long).
    ind[:] stores the flat binary qubit vector.
    ind.quantities stores the decoded integer quantities.
    """
    total_qubits = inst["total_qubits"]
    perturbation = np.random.uniform(-0.15, 0.15, total_qubits)
    theta = np.clip(base_theta + perturbation, 0.05, np.pi/2 - 0.05)

    probs = np.sin(theta) ** 2
    bits  = (np.random.rand(total_qubits) < probs).astype(int)

    # Decode binary → integer quantities
    quantities = decode_to_integer(
        bits, inst["bits_per_item"], inst["qubit_ranges"], inst["max_qty"]
    )
    # Repair
    quantities = repair_integer(
        quantities, inst["values"], inst["weights"], inst["capacity"], inst["max_qty"]
    )
    # Re-encode repaired quantities back to binary
    bits = encode_to_binary(
        quantities, inst["bits_per_item"], inst["qubit_ranges"], inst["total_qubits"]
    )

    ind = IndClass(bits.tolist())
    ind.theta      = theta.copy()
    ind.quantities = quantities.copy()

    fit = fitness_integer(quantities, inst["values"], inst["weights"], inst["capacity"])
    ind.fitness.values = (fit,)
    return ind


# ── Helpers ────────────────────────────────────────────────────────────────────
def _collect_theta_matrix(population):
    return np.array([ind.theta for ind in population], dtype=float)

def _collect_bits_matrix(population):
    return np.array([list(ind) for ind in population], dtype=int)

def _scatter_theta_matrix(population, theta_matrix):
    for ind, row in zip(population, theta_matrix):
        ind.theta = row.copy()


# ══════════════════════════════════════════════════════════════════════════════
#  Single seed run
# ══════════════════════════════════════════════════════════════════════════════
def run_single_seed(seed, inst, pop_size=100, ngen=400, results_dir=None):
    """
    Run one Integrated QIEA experiment for integer knapsack.
    """
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)

    total_qubits = inst["total_qubits"]
    n_items      = inst["n"]

    # ── DEAP creator ─────────────────────────────────────────────────────────
    if "FitnessMax" not in dir(creator):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if "IntegerIndividual" not in dir(creator):
        creator.create("IntegerIndividual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, tournsize=3)
    scheduler = GateScheduler()

    # ── IMPROVEMENT 1: Weight-based theta ────────────────────────────────────
    base_theta = weight_based_theta_integer(
        inst["weights"], inst["bits_per_item"],
        inst["qubit_ranges"], total_qubits
    )

    # ── Initial population ───────────────────────────────────────────────────
    pop = [make_individual(inst, creator.IntegerIndividual, base_theta)
           for _ in range(pop_size)]

    # ── IMPROVEMENT 2: Greedy initial best ───────────────────────────────────
    greedy_qty = compute_greedy_integer(
        inst["values"], inst["weights"], inst["capacity"], inst["max_qty"]
    )
    greedy_fit = fitness_integer(
        greedy_qty, inst["values"], inst["weights"], inst["capacity"]
    )
    greedy_bits = encode_to_binary(
        greedy_qty, inst["bits_per_item"], inst["qubit_ranges"], total_qubits
    )

    pop_best     = max(pop, key=lambda ind: ind.fitness.values[0])
    pop_best_fit = pop_best.fitness.values[0]

    if greedy_fit >= pop_best_fit:
        best_fitness = int(greedy_fit)
        best_bits    = greedy_bits.copy()
        best_qty     = greedy_qty.copy()
    else:
        best_fitness = int(pop_best_fit)
        best_bits    = np.array(pop_best, dtype=int)
        best_qty     = pop_best.quantities.copy()

    # ── IMPROVEMENT 3: Size reduction tracking ───────────────────────────────
    fixed_mask   = np.zeros(total_qubits, dtype=bool)
    fixed_values = np.zeros(total_qubits, dtype=int)
    n_fixed      = 0

    stagnation_count = 0
    history  = []

    start = time.time()

    # ── Generational loop ────────────────────────────────────────────────────
    for gen in range(ngen):

        # STEP 1: Tournament selection
        selected  = toolbox.select(pop, pop_size)
        offspring = [copy.deepcopy(ind) for ind in selected]

        # STEP 2: Hadamard diversity reset on stagnation
        if (stagnation_count > 0
                and stagnation_count % STAGNATION_RESET_THRESHOLD == 0):
            fitnesses_now = [ind.fitness.values[0] for ind in offspring]
            sorted_idx = sorted(range(pop_size), key=lambda i: fitnesses_now[i])
            n_reset = int(pop_size * RESET_FRACTION)
            for idx in sorted_idx[:n_reset]:
                new_theta = base_theta.copy()
                new_theta[fixed_mask] = offspring[idx].theta[fixed_mask]
                offspring[idx].theta = new_theta

        # STEP 3: Gate scheduler
        pop_stats = {"stagnation_count": stagnation_count, "best_fitness": int(best_fitness)}
        gate, gate_info = scheduler.get_gate_for_generation(gen, ngen, pop_stats)

        # STEP 4: Build matrices
        theta_matrix = _collect_theta_matrix(offspring)
        bits_matrix  = _collect_bits_matrix(offspring)

        # STEP 5: Gate update
        try:
            updated_thetas = gate.batch_update(theta_matrix, bits_matrix, best_bits)
        except TypeError:
            updated_thetas = gate.batch_update(theta_matrix)

        # Preserve fixed qubits
        if n_fixed > 0:
            updated_thetas[:, fixed_mask] = theta_matrix[:, fixed_mask]

        _scatter_theta_matrix(offspring, updated_thetas)

        # STEP 6: Measure → Decode → Repair → Evaluate
        for ind in offspring:
            probs    = np.sin(ind.theta) ** 2
            new_bits = (np.random.rand(total_qubits) < probs).astype(int)

            if n_fixed > 0:
                new_bits[fixed_mask] = fixed_values[fixed_mask]

            quantities = decode_to_integer(
                new_bits, inst["bits_per_item"], inst["qubit_ranges"], inst["max_qty"]
            )
            quantities = repair_integer(
                quantities, inst["values"], inst["weights"], inst["capacity"], inst["max_qty"]
            )
            repaired_bits = encode_to_binary(
                quantities, inst["bits_per_item"], inst["qubit_ranges"], total_qubits
            )

            ind[:] = repaired_bits.tolist()
            ind.quantities = quantities.copy()
            fit = fitness_integer(quantities, inst["values"], inst["weights"], inst["capacity"])
            ind.fitness.values = (fit,)

        # STEP 7: Size reduction
        if (gen >= SIZE_REDUCTION_START
                and gen % SIZE_REDUCTION_INTERVAL == 0
                and n_fixed < total_qubits * 0.4):
            bits_mat = _collect_bits_matrix(offspring)
            freq = bits_mat.mean(axis=0)

            candidates_1 = np.where((freq >= FIX_THRESHOLD_HIGH) & (~fixed_mask))[0]
            candidates_0 = np.where((freq <= FIX_THRESHOLD_LOW) & (~fixed_mask))[0]

            for idx in candidates_1:
                fixed_mask[idx] = True
                fixed_values[idx] = 1
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.98))
            for idx in candidates_0:
                fixed_mask[idx] = True
                fixed_values[idx] = 0
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.02))

            n_fixed = int(fixed_mask.sum())

        # STEP 8: Elitism + tracking
        pop[:] = offspring

        gen_best     = max(pop, key=lambda ind: ind.fitness.values[0])
        gen_best_fit = int(gen_best.fitness.values[0])

        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_bits    = np.array(gen_best, dtype=int)
            best_qty     = gen_best.quantities.copy()
            stagnation_count = 0
        else:
            stagnation_count += 1
            worst = min(pop, key=lambda ind: ind.fitness.values[0])
            worst[:] = best_bits.tolist()
            worst.fitness.values = (best_fitness,)
            worst.quantities = best_qty.copy()
            worst.theta = np.where(
                best_bits == 1,
                math.asin(math.sqrt(0.9)),
                math.asin(math.sqrt(0.1))
            )

        history.append(int(best_fitness))

    elapsed = time.time() - start

    return {
        "method":         "Integrated_QIEA_Integer",
        "seed":           seed,
        "best_fitness":   best_fitness,
        "best_quantities": best_qty.tolist(),
        "history":        history,
        "time_s":         round(elapsed, 4),
        "pop_size":       pop_size,
        "generations":    ngen,
        "items_fixed":    int(n_fixed),
        "total_qubits":   total_qubits,
        "greedy_fitness": int(greedy_fit),
    }


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Integrated QIEA for Integer Knapsack")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to integer knapsack dataset directory")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--ngen",  type=int, default=400)
    parser.add_argument("--pop",   type=int, default=100)
    args = parser.parse_args()

    dataset_dir = os.path.join(ROOT, args.dataset)
    inst = load_integer_knapsack(dataset_dir)

    results_dir = os.path.join(ROOT, "result", "integer_knapsack")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("  Integrated QIEA — Integer Knapsack")
    print("  Items: %d  Capacity: %d  Total qubits: %d" % (inst["n"], inst["capacity"], inst["total_qubits"]))
    print("  Bits/item: %s" % inst["bits_per_item"][:10].tolist())
    print("  Pop=%d  Gen=%d  Seeds=%d" % (args.pop, args.ngen, args.seeds))
    if inst["optimal"]:
        print("  Optimal: %d" % inst["optimal"])
    print("=" * 70)

    all_results = []
    for seed in range(1, args.seeds + 1):
        res = run_single_seed(seed, inst, pop_size=args.pop, ngen=args.ngen,
                              results_dir=results_dir)
        all_results.append(res)
        print("  Seed %2d  Best: %6d  Greedy: %6d  Fixed: %3d/%d  Time: %.2fs" %
              (seed, res["best_fitness"], res["greedy_fitness"],
               res["items_fixed"], inst["total_qubits"], res["time_s"]))

    fitnesses = [r["best_fitness"] for r in all_results]
    print("\n  Mean: %.1f  Std: %.1f  Best: %d  Worst: %d" %
          (np.mean(fitnesses), np.std(fitnesses), max(fitnesses), min(fitnesses)))

    if inst["optimal"]:
        hit = sum(1 for f in fitnesses if f == inst["optimal"])
        gap = (inst["optimal"] - np.mean(fitnesses)) / inst["optimal"] * 100
        print("  Hit Rate: %d/%d (%.1f%%)  Gap: %.4f%%" %
              (hit, args.seeds, 100 * hit / args.seeds, gap))

    # Save summary
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(results_dir, "summary_%s.json" % now_str)
    with open(summary_path, "w") as f:
        json.dump({
            "mean": float(np.mean(fitnesses)),
            "std":  float(np.std(fitnesses)),
            "best": int(max(fitnesses)),
            "worst": int(min(fitnesses)),
            "seeds": args.seeds,
            "pop": args.pop,
            "ngen": args.ngen,
        }, f, indent=2)

    print("\n  Saved: %s" % summary_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
