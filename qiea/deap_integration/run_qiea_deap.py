# run_qiea_deap.py
"""
Pure QIEA (Quantum-Inspired Evolutionary Algorithm) using DEAP infrastructure.

This faithfully implements your original QIEA loop from qieaKnapsack.py
but uses DEAP's creator, HallOfFame, and Statistics.

The quantum gate IS the evolution mechanism — no crossover, no tournament.
Theta angles are the individuals. Measurement → evaluation → gate update.

This proves your quantum gates work INSIDE DEAP while preserving their
intended behaviour.

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_qiea_deap
  python -m qiea.deap_integration.run_qiea_deap --seeds 5 --ngen 50
"""

import os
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


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "qiea", "config.json")

def get_dataset_dir():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
            return os.path.join(ROOT, cfg.get("problem", {}).get("data_dir", "qiea/data/knapsack/knapPI_1_500_1000_1"))
    return os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")

DATASET_DIR = get_dataset_dir()
RESULTS_DIR = os.path.join(ROOT, "result", "deap_comparison", "qiea_in_deap")
from datetime import datetime


def run_single_seed(seed, n_items, weights, values, capacity,
                    pop_size=40, ngen=300, init_theta=math.pi / 4, results_dir=None, q_matrix=None):
    """
    Run one QIEA experiment using DEAP infrastructure.
    """
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    actual_results_dir = results_dir or RESULTS_DIR
    random.seed(seed)
    np.random.seed(seed)

    # ── DEAP creator ─────────────────────────────────────────────────
    if "FitnessMax" in dir(creator):
        del creator.FitnessMax
    if "ThetaIndividual" in dir(creator):
        del creator.ThetaIndividual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("ThetaIndividual", list, fitness=creator.FitnessMax)

    # ── Toolbox ──────────────────────────────────────────────────────
    toolbox = base.Toolbox()

    # Each individual is a list of theta angles, all initialised to pi/4
    toolbox.register("attr_theta", lambda: init_theta)
    toolbox.register("individual", tools.initRepeat, creator.ThetaIndividual,
                     toolbox.attr_theta, n=n_items)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # ── Scheduler ────────────────────────────────────────────────────
    scheduler = GateScheduler()

    # ── Initial population (theta arrays) ────────────────────────────
    pop = toolbox.population(n=pop_size)

    # Convert population to numpy for efficient gate operations
    # Shape: (pop_size, n_items) — each row is one individual's thetas
    thetas = np.array([list(ind) for ind in pop], dtype=float)

    # ── HallOfFame for tracking best binary solution ─────────────────
    # We need a separate HoF that stores binary solutions (not thetas)
    best_fitness = -1
    best_solution = None
    stagnation_count = 0

    # Stats tracking
    history = []
    gate_log = []

    # ── DEAP Statistics ──────────────────────────────────────────────
    # We'll collect stats manually since our individuals are thetas,
    # but fitness comes from measured binary

    start = time.time()

    for gen in range(ngen):
        # ── Step 1: MEASURE — collapse thetas to binary ──────────────
        probs = np.sin(thetas) ** 2
        measured_pop = (np.random.rand(pop_size, n_items) < probs).astype(int)

        # ── Step 2: REPAIR & EVALUATE ────────────────────────────────
        fits = np.zeros(pop_size)
        for i in range(pop_size):
            if q_matrix is not None:
                repaired = repair_solution_qkp(measured_pop[i], weights, values, capacity, q_matrix)
            else:
                repaired = repair_solution(measured_pop[i], weights, values, capacity)
            measured_pop[i] = repaired
            if q_matrix is not None:
                fits[i] = quadratic_fitness(repaired, values, q_matrix, weights, capacity)
            else:
                fits[i] = fitness_value(repaired, weights, values, capacity)

        # ── Step 3: UPDATE BEST (HallOfFame equivalent) ──────────────
        idx_best = np.argmax(fits)
        if fits[idx_best] > best_fitness:
            best_fitness = int(fits[idx_best])
            best_solution = measured_pop[idx_best].copy()
            stagnation_count = 0
        else:
            stagnation_count += 1

        history.append(best_fitness)

        # ── Step 4: GATE UPDATE — quantum gate updates ALL thetas ────
        pop_stats = {
            "stagnation_count": stagnation_count,
            "best_fitness": best_fitness,
        }
        gate, gate_info = scheduler.get_gate_for_generation(gen, ngen, pop_stats)
        gate_log.append(gate_info)

        # Apply gate to entire population (all thetas at once)
        try:
            thetas = gate.batch_update(thetas, measured_pop, best_solution)
        except TypeError:
            thetas = gate.batch_update(thetas)

    elapsed = time.time() - start

    res = {
        "method": "QIEA_in_DEAP",
        "seed": seed,
        "best_fitness": best_fitness,
        "best_solution": best_solution.tolist() if best_solution is not None else None,
        "history": [int(v) for v in history],
        "time_s": round(elapsed, 4),
        "pop_size": pop_size,
        "generations": ngen,
    }

    # Save individual run
    with open(os.path.join(actual_results_dir, f"run_seed_{seed:02d}.json"), "w") as f:
        json.dump(res, f, indent=2)

    return res


def main(results_dir=None):
    # ── Load Config ──────────────────────────────────────────────────
    config = {}
    config_path = os.path.join(ROOT, "qiea", "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)

    # Defaults from config
    def_pop = config.get("qiea", {}).get("pop_size", 40)
    def_gen = config.get("qiea", {}).get("generations", 300)

    parser = argparse.ArgumentParser(description="Pure QIEA in DEAP")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--ngen",  type=int, default=def_gen)
    parser.add_argument("--pop",   type=int, default=def_pop)
    args = parser.parse_args()

    inst = setup_knapsack(DATASET_DIR)
    weights, values, capacity, n_items = inst["weights"], inst["values"], inst["capacity"], inst["n"]

    actual_results_dir = results_dir or RESULTS_DIR
    os.makedirs(actual_results_dir, exist_ok=True)

    all_results = []
    print(f"\n{'='*60}")
    print(f"  QIEA in DEAP  |  pop={args.pop}  gen={args.ngen}  seeds={args.seeds}")
    print(f"{'='*60}")

    for seed in range(1, args.seeds + 1):
        res = run_single_seed(seed, n_items, weights, values, capacity,
                              pop_size=args.pop, ngen=args.ngen, results_dir=actual_results_dir)
        all_results.append(res)
        print(f"  Seed {seed:3d}  |  Best: {res['best_fitness']:>8d}  |  Time: {res['time_s']:.2f}s")

        # No need to save here, already saved in run_single_seed

    fitnesses = [r["best_fitness"] for r in all_results]
    print(f"\n  Mean: {np.mean(fitnesses):.1f}  Median: {np.median(fitnesses):.1f}"
          f"  Std: {np.std(fitnesses):.1f}  Best: {np.max(fitnesses)}")

    summary = {
        "method": "QIEA_in_DEAP",
        "pop_size": args.pop,
        "generations": args.ngen,
        "num_seeds": args.seeds,
        "mean_fitness": float(np.mean(fitnesses)),
        "median_fitness": float(np.median(fitnesses)),
        "std_fitness": float(np.std(fitnesses)),
        "best_fitness": int(np.max(fitnesses)),
        "worst_fitness": int(np.min(fitnesses)),
        "mean_time_s": float(np.mean([r["time_s"] for r in all_results])),
    }
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = os.path.basename(DATASET_DIR)
    summary_filename = f"result_{dataset_name}_{now_str}_qiea_summary.json"
    
    with open(os.path.join(actual_results_dir, summary_filename), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved to {actual_results_dir}")


if __name__ == "__main__":
    main()
