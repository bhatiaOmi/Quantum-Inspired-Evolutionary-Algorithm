# ga_knapsack_deap.py  (place in qiea_project/ga/)
"""
DEAP-based GA runner for 0/1 Knapsack that automatically loads config.json
from the project root (one level above this ga/ folder).
"""

import json
import os
import time
import math
import random
import numpy as np
from deap import base, creator, tools, algorithms

# -------------------- Locate project config.json robustly --------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config.json")
# -----------------------------------------------------------------------------

def generate_knapsack_from_config(cfg):
    n = cfg["problem"]["n_items"]
    seed = cfg["problem"].get("seed", 1)
    capacity_frac = cfg["problem"].get("capacity_frac", 0.5)
    rnd = np.random.RandomState(seed)
    values = cfg["problem"].get("values")
    weights = cfg["problem"].get("weights")
    if values is None:
        values = rnd.randint(1, 101, size=n).tolist()
    if weights is None:
        weights = rnd.randint(1, 101, size=n).tolist()
    weights = np.array(weights, dtype=int)
    values = np.array(values, dtype=int)
    capacity = int(capacity_frac * weights.sum())
    return {"weights": weights, "values": values, "capacity": capacity, "n": n, "seed": seed}

def repair_solution(sol, weights, values, capacity):
    sol = np.array(sol, dtype=int).copy()
    total_w = int((sol * weights).sum())
    if total_w <= capacity:
        return sol.tolist()
    present_idx = np.where(sol == 1)[0]
    if present_idx.size == 0:
        return sol.tolist()
    ratios = values[present_idx].astype(float) / weights[present_idx].astype(float)
    order = present_idx[np.argsort(ratios)]
    for i in order:
        sol[i] = 0
        total_w -= int(weights[i])
        if total_w <= capacity:
            break
    return sol.tolist()

def fitness_value(individual, weights, values, capacity):
    arr = np.array(individual, dtype=int)
    total_w = int((arr * weights).sum())
    total_v = int((arr * values).sum())
    if total_w <= capacity:
        return (total_v,)
    # penalize infeasible solutions
    return (total_v - 10 * (total_w - capacity),)

def run_ga(config_path=DEFAULT_CONFIG):
    # Load config
    with open(config_path, "r") as f:
        cfg = json.load(f)
    ga_cfg = cfg["ga"]
    outdir = cfg.get("output", {}).get("results_dir", "result")
    os.makedirs(outdir, exist_ok=True)
    from datetime import datetime

    # Build instance
    inst = generate_knapsack_from_config(cfg)
    weights = inst["weights"]; values = inst["values"]; capacity = inst["capacity"]; n = inst["n"]

    # Seeds
    random.seed(ga_cfg.get("seed", 1))
    np.random.seed(ga_cfg.get("seed", 1))

    # Create DEAP types (safe guard)
    try:
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
    except Exception:
        # If creator already has these types in this session, ignore
        pass

    # Toolbox
    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_bool, n=n)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=ga_cfg.get("mut_prob", 0.02))

    # Evaluation wrapper
    def eval_knapsack(ind):
        return fitness_value(ind, weights, values, capacity)
    toolbox.register("evaluate", eval_knapsack)

    # Initial population and repair
    pop = toolbox.population(n=ga_cfg.get("pop_size", 100))
    for i in range(len(pop)):
        repaired = repair_solution(pop[i], weights, values, capacity)
        pop[i][:] = repaired

    # Stats / Hall of Fame
    ngen = ga_cfg.get("generations", 300)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    # Run GA
    start = time.time()
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=ga_cfg.get("cx_prob", 0.8),
                                   mutpb=ga_cfg.get("mut_prob", 0.02),
                                   ngen=ngen, stats=stats, halloffame=hof, verbose=False)
    end = time.time()

    # Extract best and save
    best = hof[0]
    best_arr = np.array(best, dtype=int)
    best_arr = np.array(repair_solution(best_arr, weights, values, capacity), dtype=int)
    best_value = int((best_arr * values).sum())
    result = {
        "best_fitness": int(best_value),
        "best_solution": best_arr.tolist(),
        "time_s": end - start
    }
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(outdir, f"result_ga_{now_str}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print("GA finished. Best fitness:", result["best_fitness"], "saved to", out_path)
    return result

# If executed directly, run using the project-root config.json (works from any cwd)
if __name__ == "__main__":
    run_ga()
