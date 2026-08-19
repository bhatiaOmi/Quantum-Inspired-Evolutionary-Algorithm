# run_integrated_qiea.py
"""
Integrated QIEA — Patvardhan-inspired QIEA with Multi-Gate Scheduler.

This combines the best of Patvardhan's approach with our novel gate scheduler:

  FROM PATVARDHAN:
    1. Weight-based qubit initialization (heavy items → low θ, light → high θ)
    2. Greedy solution as initial global best (R gate has a good target from gen 0)
    3. Size reduction (fix consistently selected/excluded items to shrink search space)

  OUR INNOVATION:
    4. Multi-gate scheduler (H → √NOT → R → Z, with X on stagnation)
       Patvardhan only used Rotation — we use 5 gates in a structured schedule.
    5. Tournament selection (DEAP) for selection pressure
    6. Elitism injection + Hadamard diversity reset on deep stagnation

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_integrated_qiea
  python -m qiea.deap_integration.run_integrated_qiea --seeds 30 --ngen 500 --pop 100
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

from qiea.deap_integration.knapsack_problem import setup_knapsack
from qiea.qieaKnapsack import repair_solution, fitness_value
from qiea.qieaQuadraticKnapsack import quadratic_fitness, repair_solution_qkp
from qiea.gate_scheduler import GateScheduler


# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "qiea", "config.json")

def get_dataset_dir():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
            return os.path.join(ROOT, cfg.get("problem", {}).get("data_dir", "qiea/data/knapsack/knapPI_1_500_1000_1"))
    return os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")

DATASET_DIR = get_dataset_dir()
RESULTS_DIR = os.path.join(ROOT, "result", "deap_comparison", "integrated_qiea")
from datetime import datetime

# ── Hyperparameters ────────────────────────────────────────────────────────────
STAGNATION_RESET_THRESHOLD = 20     # every N stagnation gens → Hadamard reset
RESET_FRACTION             = 0.30   # reset worst 30% of population thetas
SIZE_REDUCTION_START       = 200    # start size reduction after gen 200
SIZE_REDUCTION_INTERVAL    = 100    # check for fixable items every 100 gens
FIX_THRESHOLD_HIGH         = 0.98   # fix item to 1 if selected in >98% of pop
FIX_THRESHOLD_LOW          = 0.02   # fix item to 0 if selected in <2% of pop


# ══════════════════════════════════════════════════════════════════════════════
#  IMPROVEMENT 1: Weight-based qubit initialization (Patvardhan-inspired)
# ══════════════════════════════════════════════════════════════════════════════
def weight_based_theta(weights):
    """
    Initialize qubit angles based on item weights.

    Heavy items → θ close to 0 → low selection probability (sin²(0) ≈ 0)
    Light items → θ close to π/2 → high selection probability (sin²(π/2) = 1)

    This encodes domain knowledge: in knapsack problems, lighter items are
    more likely to be in the optimal solution because they consume less capacity.

    Formula:  θ_i = (π/2) × (1 - w_i / w_max)
    Clamped to [0.1, 1.47] to avoid degenerate edge cases.
    """
    w_max = weights.max()
    # Normalize: 0 = lightest → θ ≈ π/2, 1 = heaviest → θ ≈ 0
    norm_w = weights / (w_max + 1e-9)
    theta = np.pi / 2.0 * (1.0 - norm_w)
    # Clamp: never fully 0 (would lock out item) or fully π/2 (would lock in)
    theta = np.clip(theta, 0.1, 1.47)
    return theta


# ══════════════════════════════════════════════════════════════════════════════
#  IMPROVEMENT 2: Greedy solution as initial best (Patvardhan-inspired)
# ══════════════════════════════════════════════════════════════════════════════
def compute_greedy_solution(weights, values, capacity, q_matrix=None):
    """
    Build a greedy solution by picking items in decreasing profit/weight ratio
    until the knapsack is full.

    This provides an excellent initial target for the Rotation gate — instead
    of starting from scratch, the R gate can push qubits toward a known good
    solution from generation 0.

    For QKP: uses linear p/w ratio (the quadratic bonuses are unknown until
    pairs are selected, so greedy on linear terms is the best heuristic).
    """
    n = len(weights)
    ratios = values / (weights.astype(float) + 1e-9)
    order = np.argsort(-ratios)   # best ratio first

    sol = np.zeros(n, dtype=int)
    total_w = 0
    for i in order:
        if total_w + weights[i] <= capacity:
            sol[i] = 1
            total_w += int(weights[i])

    return sol


# ── Individual factory (Patvardhan-enhanced) ───────────────────────────────────
def make_individual(n_items, weights, values, capacity, IndClass,
                    base_theta, q_matrix=None):
    """
    Create one DEAP individual with weight-based theta initialization.

    Unlike the old version which used uniform π/4 for all items, each
    individual starts with theta biased by item weight + small random
    perturbation for population diversity.
    """
    # Add small random perturbation to base theta for diversity
    perturbation = np.random.uniform(-0.15, 0.15, n_items)
    theta = np.clip(base_theta + perturbation, 0.05, np.pi/2 - 0.05)

    probs = np.sin(theta) ** 2
    bits  = (np.random.rand(n_items) < probs).astype(int)

    if q_matrix is not None:
        bits = np.asarray(repair_solution_qkp(bits, weights, values, capacity, q_matrix), dtype=int)
    else:
        bits = np.asarray(repair_solution(bits, weights, values, capacity), dtype=int)

    ind       = IndClass(bits.tolist())
    ind.theta = theta.copy()

    if q_matrix is not None:
        fit = quadratic_fitness(bits, values, q_matrix, weights, capacity)
    else:
        fit = fitness_value(bits, weights, values, capacity)
    ind.fitness.values = (fit,)
    return ind


# ── Helpers ────────────────────────────────────────────────────────────────────
def _collect_theta_matrix(population):
    """Stack ind.theta rows into a (pop_size, n_items) matrix."""
    return np.array([ind.theta for ind in population], dtype=float)


def _collect_bits_matrix(population):
    """Stack ind[:] rows into a (pop_size, n_items) int matrix."""
    return np.array([list(ind) for ind in population], dtype=int)


def _scatter_theta_matrix(population, theta_matrix):
    """Write updated theta rows back to each individual."""
    for ind, row in zip(population, theta_matrix):
        ind.theta = row.copy()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN: Single seed run
# ══════════════════════════════════════════════════════════════════════════════
def run_single_seed(seed, n_items, weights, values, capacity,
                    pop_size=40, ngen=300, results_dir=None, q_matrix=None):
    """
    Run one Integrated QIEA experiment with Patvardhan enhancements.

    Generation loop:
      1. Tournament selection → deepcopy offspring
      2. Hadamard diversity reset (on deep stagnation)
      3. Scheduler picks gate
      4. Build theta/bits matrices (ONLY for unfixed items)
      5. Gate updates theta matrix
      6. Scatter updated thetas back
      7. Measure → apply fixed items → repair → evaluate
      8. Size reduction (periodically fix converged items)
      9. Elitism + tracking
    """
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    actual_results_dir = results_dir or RESULTS_DIR
    random.seed(seed)
    np.random.seed(seed)

    # ── DEAP creator ─────────────────────────────────────────────────────────
    if "FitnessMax" not in dir(creator):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if "IntegratedIndividual" not in dir(creator):
        creator.create("IntegratedIndividual", list, fitness=creator.FitnessMax)

    # ── Toolbox ──────────────────────────────────────────────────────────────
    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, tournsize=3)

    # ── Scheduler ────────────────────────────────────────────────────────────
    scheduler = GateScheduler()

    # ══════════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 1: Weight-based theta initialization
    # ══════════════════════════════════════════════════════════════════════════
    base_theta = weight_based_theta(weights)

    # ── Initial population (with weight-based theta) ─────────────────────────
    pop = [
        make_individual(n_items, weights, values, capacity,
                        creator.IntegratedIndividual, base_theta, q_matrix=q_matrix)
        for _ in range(pop_size)
    ]

    # ══════════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 2: Greedy solution as initial global best
    # ══════════════════════════════════════════════════════════════════════════
    greedy_sol = compute_greedy_solution(weights, values, capacity, q_matrix)
    if q_matrix is not None:
        greedy_fit = quadratic_fitness(greedy_sol, values, q_matrix, weights, capacity)
    else:
        greedy_fit = fitness_value(greedy_sol, weights, values, capacity)

    # Compare greedy with best from initial population
    pop_best     = max(pop, key=lambda ind: ind.fitness.values[0])
    pop_best_fit = pop_best.fitness.values[0]

    if greedy_fit >= pop_best_fit:
        best_fitness = int(greedy_fit)
        best_bits    = greedy_sol.copy()
    else:
        best_fitness = int(pop_best_fit)
        best_bits    = np.array(pop_best, dtype=int)

    # ══════════════════════════════════════════════════════════════════════════
    #  IMPROVEMENT 3: Size reduction tracking
    # ══════════════════════════════════════════════════════════════════════════
    fixed_mask   = np.zeros(n_items, dtype=bool)   # True = item is fixed
    fixed_values = np.zeros(n_items, dtype=int)     # 0 or 1 for fixed items
    n_fixed      = 0

    stagnation_count = 0
    history  = []
    gate_log = []

    start = time.time()

    # ── Generational loop ──────────────────────────────────────────────────────
    for gen in range(ngen):

        # ── STEP 1: TOURNAMENT SELECTION ─────────────────────────────────────
        selected  = toolbox.select(pop, pop_size)
        offspring = [copy.deepcopy(ind) for ind in selected]

        # ── STEP 2: HADAMARD DIVERSITY RESET (on deep stagnation) ────────────
        if (stagnation_count > 0
                and stagnation_count % STAGNATION_RESET_THRESHOLD == 0):

            fitnesses_now = [ind.fitness.values[0] for ind in offspring]
            sorted_by_fitness = sorted(range(pop_size), key=lambda i: fitnesses_now[i])
            n_reset = int(pop_size * RESET_FRACTION)

            for idx in sorted_by_fitness[:n_reset]:
                # Reset ONLY unfixed items' thetas to weight-based init
                new_theta = base_theta.copy()
                new_theta[fixed_mask] = offspring[idx].theta[fixed_mask]  # keep fixed
                offspring[idx].theta = new_theta

        # ── STEP 3: SCHEDULER PICKS GATE ─────────────────────────────────────
        pop_stats = {
            "stagnation_count": stagnation_count,
            "best_fitness":     int(best_fitness),
        }
        gate, gate_info = scheduler.get_gate_for_generation(gen, ngen, pop_stats)
        gate_log.append(gate_info)

        # ── STEP 4: BUILD FULL MATRICES ──────────────────────────────────────
        theta_matrix = _collect_theta_matrix(offspring)
        bits_matrix  = _collect_bits_matrix(offspring)

        # ── STEP 5: GATE UPDATES THETA MATRIX ───────────────────────────────
        try:
            updated_thetas = gate.batch_update(theta_matrix, bits_matrix, best_bits)
        except TypeError:
            updated_thetas = gate.batch_update(theta_matrix)

        # Preserve fixed items' thetas (don't let gates modify them)
        if n_fixed > 0:
            updated_thetas[:, fixed_mask] = theta_matrix[:, fixed_mask]

        # ── STEP 6: SCATTER THETAS BACK ──────────────────────────────────────
        _scatter_theta_matrix(offspring, updated_thetas)

        # ── STEP 7: MEASURE → APPLY FIXED → REPAIR → EVALUATE ───────────────
        for ind in offspring:
            probs    = np.sin(ind.theta) ** 2
            new_bits = (np.random.rand(n_items) < probs).astype(int)

            # Apply fixed items — override measurement with known values
            if n_fixed > 0:
                new_bits[fixed_mask] = fixed_values[fixed_mask]

            if q_matrix is not None:
                repaired = np.asarray(
                    repair_solution_qkp(new_bits, weights, values, capacity, q_matrix), dtype=int
                )
            else:
                repaired = np.asarray(
                    repair_solution(new_bits, weights, values, capacity), dtype=int
                )
            ind[:]             = repaired.tolist()
            if q_matrix is not None:
                fit = quadratic_fitness(repaired, values, q_matrix, weights, capacity)
            else:
                fit = fitness_value(repaired, weights, values, capacity)
            ind.fitness.values = (fit,)

        # ══════════════════════════════════════════════════════════════════════
        #  IMPROVEMENT 3: SIZE REDUCTION — fix converged items
        # ══════════════════════════════════════════════════════════════════════
        if (gen >= SIZE_REDUCTION_START
                and gen % SIZE_REDUCTION_INTERVAL == 0
                and n_fixed < n_items * 0.4):   # never fix more than 40%
            bits_mat = _collect_bits_matrix(offspring)
            freq = bits_mat.mean(axis=0)   # selection frequency per item

            # Items consistently selected across entire population → fix to 1
            candidates_1 = np.where((freq >= FIX_THRESHOLD_HIGH) & (~fixed_mask))[0]
            # Items consistently excluded → fix to 0
            candidates_0 = np.where((freq <= FIX_THRESHOLD_LOW) & (~fixed_mask))[0]

            for idx in candidates_1:
                fixed_mask[idx] = True
                fixed_values[idx] = 1
                # Lock theta to high probability
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.98))

            for idx in candidates_0:
                fixed_mask[idx] = True
                fixed_values[idx] = 0
                # Lock theta to low probability
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.02))

            new_fixed = len(candidates_1) + len(candidates_0)
            n_fixed = int(fixed_mask.sum())

        # ── STEP 8: ELITISM + TRACKING ───────────────────────────────────────
        pop[:] = offspring

        gen_best     = max(pop, key=lambda ind: ind.fitness.values[0])
        gen_best_fit = int(gen_best.fitness.values[0])

        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_ind     = copy.deepcopy(gen_best)
            best_bits    = np.array(best_ind, dtype=int)
            stagnation_count = 0
        else:
            stagnation_count += 1

            # Inject global best into worst slot
            worst = min(pop, key=lambda ind: ind.fitness.values[0])
            worst[:]             = best_bits.tolist()
            worst.fitness.values = (best_fitness,)
            worst.theta = np.where(
                best_bits == 1,
                math.asin(math.sqrt(0.9)),
                math.asin(math.sqrt(0.1))
            )

        history.append(int(best_fitness))

    elapsed = time.time() - start

    res = {
        "method": "Integrated_QIEA",
        "seed": seed,
        "best_fitness": best_fitness,
        "best_solution": best_bits.tolist(),
        "history": history,
        "time_s": round(elapsed, 4),
        "pop_size": pop_size,
        "generations": ngen,
        "items_fixed": int(n_fixed),
        "greedy_fitness": int(greedy_fit),
    }

    # Save individual run
    with open(os.path.join(actual_results_dir, f"run_seed_{seed:02d}.json"), "w") as f:
        json.dump(res, f, indent=2)

    return res


# ── Main ───────────────────────────────────────────────────────────────────────
def main(results_dir=None):
    config = {}
    config_path = os.path.join(ROOT, "qiea", "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)

    def_pop = config.get("qiea", {}).get("pop_size", 100)
    def_gen = config.get("qiea", {}).get("generations", 400)

    parser = argparse.ArgumentParser(description="Integrated QIEA (Patvardhan + Gate Scheduler)")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--ngen",  type=int, default=def_gen)
    parser.add_argument("--pop",   type=int, default=def_pop)
    args = parser.parse_args()

    inst = setup_knapsack(DATASET_DIR)
    weights, values, capacity, n_items = (
        inst["weights"], inst["values"], inst["capacity"], inst["n"]
    )

    actual_results_dir = results_dir or RESULTS_DIR
    os.makedirs(actual_results_dir, exist_ok=True)

    all_results = []
    print(f"\n{'='*60}")
    print(f"  Integrated QIEA  |  pop={args.pop}  gen={args.ngen}  seeds={args.seeds}")
    print(f"{'='*60}")

    for seed in range(1, args.seeds + 1):
        res = run_single_seed(
            seed, n_items, weights, values, capacity,
            pop_size=args.pop, ngen=args.ngen, results_dir=actual_results_dir
        )
        all_results.append(res)
        print(
            f"  Seed {seed:3d}  |  "
            f"Best: {res['best_fitness']:>8d}  |  "
            f"Fixed: {res['items_fixed']:>3d}  |  "
            f"Time: {res['time_s']:.2f}s"
        )

    fitnesses = [r["best_fitness"] for r in all_results]
    print(
        f"\n  Mean:   {np.mean(fitnesses):.1f}"
        f"  Median: {np.median(fitnesses):.1f}"
        f"  Std:    {np.std(fitnesses):.1f}"
        f"  Best:   {np.max(fitnesses)}"
        f"  Worst:  {np.min(fitnesses)}"
    )

    summary = {
        "method":         "Integrated_QIEA",
        "pop_size":       args.pop,
        "generations":    args.ngen,
        "num_seeds":      args.seeds,
        "mean_fitness":   float(np.mean(fitnesses)),
        "median_fitness": float(np.median(fitnesses)),
        "std_fitness":    float(np.std(fitnesses)),
        "best_fitness":   int(np.max(fitnesses)),
        "worst_fitness":  int(np.min(fitnesses)),
        "mean_time_s":    float(np.mean([r["time_s"] for r in all_results])),
        "mean_items_fixed": float(np.mean([r["items_fixed"] for r in all_results])),
    }
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = os.path.basename(DATASET_DIR)
    summary_filename = f"result_{dataset_name}_{now_str}_integrated_summary.json"

    with open(os.path.join(actual_results_dir, summary_filename), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results saved -> {actual_results_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
