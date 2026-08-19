"""
gaQuadraticKnapsack.py

DEAP-based GA runner for the Quadratic Knapsack Problem (QKP).
Mirrors gaKnapsack.py but uses quadratic fitness.
"""

import json
import os
import time
import random
import argparse
import numpy as np
from deap import base, creator, tools, algorithms
from datetime import datetime

from qiea.qieaKnapsack import load_knapsack_from_excel, repair_solution
from qiea.qieaQuadraticKnapsack import load_qkp_data, quadratic_fitness

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config.json")


def run_ga_qkp(config_path=DEFAULT_CONFIG, dataset_dir=None, seed_override=None):
    """
    Run a standard GA on a Quadratic Knapsack instance.
    """
    # Load config
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    ga_cfg = cfg.get("ga", {})
    pcfg   = cfg.get("problem", {})
    outdir = cfg.get("output", {}).get("results_dir", "result")
    os.makedirs(outdir, exist_ok=True)

    # Load QKP instance
    effective_data_dir = dataset_dir or pcfg.get("data_dir")
    if not effective_data_dir:
        raise ValueError("No dataset directory provided.")

    inst = load_qkp_data(effective_data_dir)
    weights  = inst["weights"]
    profits  = inst["values"]
    capacity = inst["capacity"]
    n        = inst["n"]
    q_matrix = inst["q_matrix"]

    # Seed
    seed = seed_override if seed_override is not None else ga_cfg.get("seed", 1)
    random.seed(seed)
    np.random.seed(seed)

    # DEAP types
    try:
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
    except Exception:
        pass

    # Toolbox
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_bool, n=n)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit,
                     indpb=ga_cfg.get("mut_prob", 0.02))

    def eval_qkp(ind):
        repaired = repair_solution(ind, weights, profits, capacity)
        ind[:] = repaired
        f = quadratic_fitness(repaired, profits, q_matrix, weights, capacity)
        return (f,)

    toolbox.register("evaluate", eval_qkp)

    # Initial population
    pop_size = ga_cfg.get("pop_size", 100)
    pop = toolbox.population(n=pop_size)
    for ind in pop:
        repaired = repair_solution(ind, weights, profits, capacity)
        ind[:] = repaired

    ngen = ga_cfg.get("generations", 300)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    # Run GA
    start = time.time()
    pop, log = algorithms.eaSimple(
        pop, toolbox,
        cxpb=ga_cfg.get("cx_prob", 0.8),
        mutpb=ga_cfg.get("mut_prob", 0.02),
        ngen=ngen, stats=stats, halloffame=hof, verbose=False
    )
    elapsed = time.time() - start

    # Best solution
    best = hof[0]
    best_arr = np.array(repair_solution(best, weights, profits, capacity), dtype=int)
    best_value = quadratic_fitness(best_arr, profits, q_matrix, weights, capacity)

    result = {
        "best_fitness": int(best_value),
        "best_solution": best_arr.tolist(),
        "time_s": elapsed,
        "problem_type": "qkp",
        "seed": seed,
    }

    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(outdir, f"result_ga_qkp_{now_str}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[GA-QKP] Best fitness: {result['best_fitness']}, "
          f"Time: {elapsed:.2f}s, Saved: {out_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GA for Quadratic Knapsack Problem")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--data", default=None, help="Path to QKP dataset directory")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_ga_qkp(
        config_path=args.config,
        dataset_dir=args.data,
        seed_override=args.seed,
    )
