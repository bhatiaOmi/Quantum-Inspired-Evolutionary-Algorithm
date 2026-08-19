# run_standard_ga.py
"""
Baseline: DEAP standard GA on 0/1 Knapsack.

Uses only DEAP's built-in operators (no quantum gates):
  - Selection:  Tournament (size 3)
  - Crossover:  One-Point
  - Mutation:   Flip-Bit (indpb = 0.02)

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_standard_ga
  python -m qiea.deap_integration.run_standard_ga --seeds 5 --ngen 50
"""

import os
import sys
import json
import time
import random
import argparse
import numpy as np

from deap import base, creator, tools, algorithms

from qiea.deap_integration.knapsack_problem import setup_knapsack, evaluate_knapsack
from qiea.qieaKnapsack import repair_solution
from qiea.qieaQuadraticKnapsack import quadratic_fitness, repair_solution_qkp


# ── Paths ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(ROOT, "qiea", "config.json")

def get_dataset_dir():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
            return os.path.join(ROOT, cfg.get("problem", {}).get("data_dir", "qiea/data/knapsack/knapPI_1_500_1000_1"))
    return os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")

DATASET_DIR = get_dataset_dir()
RESULTS_DIR = os.path.join(ROOT, "result", "deap_comparison", "standard_ga")
from datetime import datetime


def run_single_seed(seed, n_items, weights, values, capacity,
                    pop_size=40, ngen=300, cx_prob=0.8, mut_prob=0.2, results_dir=None, q_matrix=None):
    """Run one standard GA experiment and return a result dict."""
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    actual_results_dir = results_dir or RESULTS_DIR
    random.seed(seed)
    np.random.seed(seed)

    # ── DEAP creator (safe re-creation guard) ────────────────────────
    if "FitnessMax" in dir(creator):
        del creator.FitnessMax
    if "Individual" in dir(creator):
        del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    # ── Toolbox ──────────────────────────────────────────────────────
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_bool, n=n_items)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Standard GA operators
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate",   tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.02)
    def evaluate_universal(individual):
        if q_matrix is not None:
            repaired = repair_solution_qkp(individual, weights, values, capacity, q_matrix)
        else:
            repaired = repair_solution(individual, weights, values, capacity)
        individual[:] = repaired
        if q_matrix is not None:
            f = quadratic_fitness(repaired, values, q_matrix, weights, capacity)
        else:
            f = sum(v for i, v in enumerate(values) if repaired[i])
        return (float(f),)

    toolbox.register("evaluate", evaluate_universal)

    # ── Initial population ───────────────────────────────────────────
    pop = toolbox.population(n=pop_size)

    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)

    # ── Stats / HallOfFame ───────────────────────────────────────────
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    # ── Run ──────────────────────────────────────────────────────────
    start = time.time()
    pop, logbook = algorithms.eaSimple(
        pop, toolbox,
        cxpb=cx_prob, mutpb=mut_prob, ngen=ngen,
        stats=stats, halloffame=hof, verbose=False
    )
    elapsed = time.time() - start

    # ── Extract result ───────────────────────────────────────────────
    best = hof[0]
    best_fitness = int(best.fitness.values[0])
    history = [record["max"] for record in logbook]

    res = {
        "method": "StandardGA",
        "seed": seed,
        "best_fitness": best_fitness,
        "best_solution": list(best),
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

    parser = argparse.ArgumentParser(description="Baseline Standard GA on Knapsack")
    parser.add_argument("--seeds", type=int, default=30, help="Number of seeds to run")
    parser.add_argument("--ngen",  type=int, default=def_gen, help="Generations per run")
    parser.add_argument("--pop",   type=int, default=def_pop,  help="Population size")
    args = parser.parse_args()

    # Load dataset
    inst = setup_knapsack(DATASET_DIR)
    weights, values, capacity, n_items = inst["weights"], inst["values"], inst["capacity"], inst["n"]

    actual_results_dir = results_dir or RESULTS_DIR
    os.makedirs(actual_results_dir, exist_ok=True)

    all_results = []
    print(f"\n{'='*60}")
    print(f"  Standard GA  |  pop={args.pop}  gen={args.ngen}  seeds={args.seeds}")
    print(f"{'='*60}")

    for seed in range(1, args.seeds + 1):
        res = run_single_seed(seed, n_items, weights, values, capacity,
                              pop_size=args.pop, ngen=args.ngen, results_dir=actual_results_dir)
        all_results.append(res)
        print(f"  Seed {seed:3d}  |  Best: {res['best_fitness']:>8d}  |  Time: {res['time_s']:.2f}s")

        # No need to save here, already saved in run_single_seed

    # Summary
    fitnesses = [r["best_fitness"] for r in all_results]
    print(f"\n  Mean: {np.mean(fitnesses):.1f}  Median: {np.median(fitnesses):.1f}"
          f"  Std: {np.std(fitnesses):.1f}  Best: {np.max(fitnesses)}")

    # Save summary
    summary = {
        "method": "StandardGA",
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
    summary_filename = f"result_{dataset_name}_{now_str}_std_summary.json"
    
    with open(os.path.join(actual_results_dir, summary_filename), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved to {actual_results_dir}")


if __name__ == "__main__":
    main()
