# run_hybrid_ga.py
"""
Hybrid GA + Quantum Gate runner.  ← FINAL VERSION

All fixes applied:
  FIX 1 — theta attached directly to each individual (ind.theta).
           deepcopy ensures theta travels WITH its individual through
           tournament selection. No more separate theta matrix → no more
           theta/binary desync across generations.

  FIX 2 — gate.batch_update called on the FULL population matrix at once.
           rGate.batch_update(thetas, measured_pop, gbest) expects
             thetas       : (pop_size, n_bits)
             measured_pop : (pop_size, n_bits)
             gbest        : (n_bits,)
           hGate / xGate / zGate / sqrtNotGate only take thetas.
           Both cases handled correctly here.

  FIX 3 — Hadamard diversity reset on deep stagnation (stagnation_count
           hits multiples of STAGNATION_RESET_THRESHOLD).
           Resets worst RESET_FRACTION of the population thetas back to
           pi/4 (maximum uncertainty) BEFORE the gate update.
           Best individual is never touched (elitism preserved).

  FIX 4 — gate_scheduler.py progress guard (>= 0.25) stops Pauli-X from
           hijacking early exploration stages on unlucky seeds.

Design:
  - Tournament selection (DEAP) provides selection pressure each generation.
  - No crossover — crossover breaks theta continuity.
  - Quantum gates update theta (probability layer) — mathematically correct.
  - Measurement collapses theta → binary for DEAP fitness evaluation.
  - Elitism: global best always re-injected into worst slot when stagnating.

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_hybrid_ga
  python -m qiea.deap_integration.run_hybrid_ga --seeds 30 --ngen 300 --pop 40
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
RESULTS_DIR = os.path.join(ROOT, "result", "deap_comparison", "hybrid_ga")
from datetime import datetime

INIT_THETA              = math.pi / 4.0   # sin²(π/4) = 0.5 → fair coin toss
STAGNATION_RESET_THRESHOLD = 20           # every N stagnation gens → Hadamard reset
RESET_FRACTION             = 0.30         # reset worst 30 % of population thetas


# ── Individual factory ─────────────────────────────────────────────────────────
def make_individual(n_items, weights, values, capacity, IndClass, q_matrix=None):
    """
    Create one DEAP individual where theta is attached as an attribute.

    ind[:]     → binary solution  (DEAP uses this for selection / fitness)
    ind.theta  → probability array (quantum gates operate on this)

    Born together → always in sync.
    """
    theta = np.full(n_items, INIT_THETA, dtype=float)
    probs = np.sin(theta) ** 2
    bits  = (np.random.rand(n_items) < probs).astype(int)
    if q_matrix is not None:
        bits  = np.asarray(repair_solution_qkp(bits, weights, values, capacity, q_matrix), dtype=int)
    else:
        bits  = np.asarray(repair_solution(bits, weights, values, capacity), dtype=int)

    ind           = IndClass(bits.tolist())
    ind.theta     = theta.copy()           # ← quantum state attached at birth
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


# ── Single seed run ────────────────────────────────────────────────────────────
def run_single_seed(seed, n_items, weights, values, capacity,
                    pop_size=40, ngen=300, results_dir=None, q_matrix=None):
    """
    Run one Hybrid GA + Quantum Gate experiment.

    Generation loop:
      1. Tournament selection  → deepcopy offspring (theta travels with ind)
      2. Hadamard diversity reset  (if deep stagnation)
      3. Scheduler picks gate
      4. Build full theta matrix + bits matrix from offspring
      5. Gate updates full theta matrix  (correct batch signature)
      6. Scatter updated thetas back to individuals
      7. Measure theta → binary, repair, evaluate
      8. Elitism + tracking
    """
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    actual_results_dir = results_dir or RESULTS_DIR
    random.seed(seed)
    np.random.seed(seed)

    # ── DEAP creator (safe — skip if already registered) ─────────────────────
    if "FitnessMax" not in dir(creator):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if "HybridIndividual" not in dir(creator):
        creator.create("HybridIndividual", list, fitness=creator.FitnessMax)

    # ── Toolbox ───────────────────────────────────────────────────────────────
    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, tournsize=3)

    # ── Scheduler ─────────────────────────────────────────────────────────────
    scheduler = GateScheduler()

    # ── Initial population ────────────────────────────────────────────────────
    pop = [
        make_individual(n_items, weights, values, capacity, creator.HybridIndividual, q_matrix=q_matrix)
        for _ in range(pop_size)
    ]

    # ── Tracking ──────────────────────────────────────────────────────────────
    best_ind     = copy.deepcopy(max(pop, key=lambda ind: ind.fitness.values[0]))
    best_fitness = best_ind.fitness.values[0]
    best_bits    = np.array(best_ind, dtype=int)   # shape (n_items,)

    stagnation_count = 0
    history  = []
    gate_log = []

    start = time.time()

    # ── Generational loop ──────────────────────────────────────────────────────
    for gen in range(ngen):

        # ── STEP 1: TOURNAMENT SELECTION ─────────────────────────────────────
        # deepcopy: each offspring gets its own theta — no aliasing possible
        selected  = toolbox.select(pop, pop_size)
        offspring = [copy.deepcopy(ind) for ind in selected]

        # ── STEP 2: HADAMARD DIVERSITY RESET (on deep stagnation) ────────────
        # Fires every STAGNATION_RESET_THRESHOLD stagnation gens.
        # Resets worst RESET_FRACTION individuals' thetas to pi/4.
        # This is the ONLY operation that can rescue a collapsed quantum state.
        if (stagnation_count > 0
                and stagnation_count % STAGNATION_RESET_THRESHOLD == 0):

            fitnesses_now = [ind.fitness.values[0] for ind in offspring]
            sorted_by_fitness = sorted(range(pop_size), key=lambda i: fitnesses_now[i])
            n_reset = int(pop_size * RESET_FRACTION)

            for idx in sorted_by_fitness[:n_reset]:   # worst n_reset individuals
                offspring[idx].theta = np.full(n_items, INIT_THETA, dtype=float)
                # binary bits left as-is → measurement next step will update them

        # ── STEP 3: SCHEDULER PICKS GATE ─────────────────────────────────────
        pop_stats = {
            "stagnation_count": stagnation_count,
            "best_fitness":     int(best_fitness),
        }
        gate, gate_info = scheduler.get_gate_for_generation(gen, ngen, pop_stats)
        gate_log.append(gate_info)

        # ── STEP 4: BUILD FULL MATRICES ───────────────────────────────────────
        # Gates expect (pop_size, n_items) matrices — build once, use once.
        theta_matrix = _collect_theta_matrix(offspring)   # (pop_size, n_items)
        bits_matrix  = _collect_bits_matrix(offspring)    # (pop_size, n_items)

        # ── STEP 5: GATE UPDATES FULL THETA MATRIX ───────────────────────────
        # rGate  : batch_update(thetas, measured_pop, gbest)
        # hGate/xGate/zGate/sqrtNotGate : batch_update(thetas)
        try:
            updated_thetas = gate.batch_update(theta_matrix, bits_matrix, best_bits)
        except TypeError:
            updated_thetas = gate.batch_update(theta_matrix)

        # ── STEP 6: SCATTER THETAS BACK ──────────────────────────────────────
        _scatter_theta_matrix(offspring, updated_thetas)

        # ── STEP 7: MEASURE → BINARY → REPAIR → EVALUATE ─────────────────────
        for ind in offspring:
            probs    = np.sin(ind.theta) ** 2
            new_bits = (np.random.rand(n_items) < probs).astype(int)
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

        # ── STEP 8: ELITISM + TRACKING ────────────────────────────────────────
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

            # Inject global best into worst slot — never lose best solution
            worst = min(pop, key=lambda ind: ind.fitness.values[0])
            worst[:]             = best_bits.tolist()
            worst.fitness.values = (best_fitness,)
            # Bias worst's theta strongly toward best bits
            worst.theta = np.where(
                best_bits == 1,
                math.asin(math.sqrt(0.9)),   # high prob → select this item
                math.asin(math.sqrt(0.1))    # low  prob → skip this item
            )

        history.append(int(best_fitness))

    elapsed = time.time() - start

    res = {
        "method": "Hybrid_GA",
        "seed": seed,
        "best_fitness": best_fitness,
        "best_solution": best_bits.tolist(),
        "history": history,
        "time_s": round(elapsed, 4),
        "pop_size": pop_size,
        "generations": ngen,
    }

    # Save individual run
    with open(os.path.join(actual_results_dir, f"run_seed_{seed:02d}.json"), "w") as f:
        json.dump(res, f, indent=2)

    return res


# ── Main ───────────────────────────────────────────────────────────────────────
def main(results_dir=None):
    # ── Load Config ──────────────────────────────────────────────────
    config = {}
    config_path = os.path.join(ROOT, "qiea", "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)

    # Defaults from config
    def_pop = config.get("qiea", {}).get("pop_size", 100)
    def_gen = config.get("qiea", {}).get("generations", 400)

    parser = argparse.ArgumentParser(description="Hybrid GA + Quantum Gate (FINAL)")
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
    print(f"  Hybrid GA FINAL  |  pop={args.pop}  gen={args.ngen}  seeds={args.seeds}")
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
            f"Time: {res['time_s']:.2f}s"
        )
        # No need to save here, already saved in run_single_seed

    fitnesses = [r["best_fitness"] for r in all_results]
    print(
        f"\n  Mean:   {np.mean(fitnesses):.1f}"
        f"  Median: {np.median(fitnesses):.1f}"
        f"  Std:    {np.std(fitnesses):.1f}"
        f"  Best:   {np.max(fitnesses)}"
        f"  Worst:  {np.min(fitnesses)}"
    )

    summary = {
        "method":         "Hybrid_GA",
        "pop_size":       args.pop,
        "generations":    args.ngen,
        "num_seeds":      args.seeds,
        "mean_fitness":   float(np.mean(fitnesses)),
        "median_fitness": float(np.median(fitnesses)),
        "std_fitness":    float(np.std(fitnesses)),
        "best_fitness":   int(np.max(fitnesses)),
        "worst_fitness":  int(np.min(fitnesses)),
        "mean_time_s":    float(np.mean([r["time_s"] for r in all_results])),
    }
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = os.path.basename(DATASET_DIR)
    summary_filename = f"result_{dataset_name}_{now_str}_hybrid_summary.json"
    
    with open(os.path.join(actual_results_dir, summary_filename), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n  Results saved → {actual_results_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
