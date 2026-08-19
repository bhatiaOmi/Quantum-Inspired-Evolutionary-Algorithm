"""
qieaQuadraticKnapsack.py

Quantum-Inspired Evolutionary Algorithm (QIEA) runner for the
Quadratic Knapsack Problem (QKP).

Reuses the same QIEA engine (angles, gates, scheduler) as
qieaKnapsack.py but with a quadratic fitness function:

    f(x) = Σ p_i·x_i  +  Σ_{i<j} q_{ij}·x_i·x_j

Data is loaded from the project's standard format:
  items.xlsx  (columns: p, w)
  info.xlsx   (rows: n, c)
  q_matrix.npy
"""

import os
import json
import time
import math
import random
import importlib
import argparse
import numpy as np
import pandas as pd

from qiea.qieaKnapsack import load_knapsack_from_excel, repair_solution


# ---------------- QKP-aware repair ----------------
def repair_solution_qkp(sol, weights, profits, capacity, q_matrix):
    """
    Repair an infeasible QKP solution by removing items with the
    lowest *marginal contribution / weight* ratio.

    Unlike repair_solution() which uses the linear p/w ratio,
    this considers each item's actual contribution including its
    quadratic interactions with the other selected items.

    Marginal contribution of item i (given current selection S):
        mc(i) = p_i  +  Σ_{j ∈ S, j≠i}  q_{ij}

    Items with lowest mc(i) / w(i) are removed first.
    """
    sol = np.array(sol, dtype=int).copy()
    total_w = int((sol * weights).sum())

    if total_w <= capacity:
        return sol.tolist()

    while total_w > capacity:
        present_idx = np.where(sol == 1)[0]
        if present_idx.size == 0:
            break

        # Compute marginal contribution for each selected item
        # mc(i) = linear profit + sum of quadratic profits with other selected items
        mc = np.zeros(len(present_idx), dtype=float)
        for k, i in enumerate(present_idx):
            linear_part = profits[i]
            # Quadratic part: sum of q[i,j] for all other selected items j
            quad_part = 0.0
            for j in present_idx:
                if j != i:
                    quad_part += q_matrix[i, j]
            mc[k] = linear_part + quad_part

        # Ratio: marginal contribution per unit weight
        ratios = mc / (weights[present_idx].astype(float) + 1e-9)

        # Remove the item with the worst (lowest) ratio
        worst_k = np.argmin(ratios)
        worst_i = present_idx[worst_k]
        sol[worst_i] = 0
        total_w -= int(weights[worst_i])

    return sol.tolist()


# ---------------- QKP data loader ----------------
def load_qkp_data(data_dir):
    """
    Load QKP dataset.  Re-uses load_knapsack_from_excel for items/info,
    then loads the quadratic profit matrix.

    Returns
    -------
    dict with keys: weights, values (profits), capacity, n, q_matrix
    """
    inst = load_knapsack_from_excel(data_dir)

    q_path = os.path.join(data_dir, "q_matrix.npy")
    if not os.path.exists(q_path):
        raise FileNotFoundError(
            f"q_matrix.npy not found in {data_dir}. "
            "Run convert_qkp.py first to generate it."
        )
    q_matrix = np.load(q_path)
    inst["q_matrix"] = q_matrix
    return inst


# ---------------- QKP fitness ----------------
def quadratic_fitness(arr, profits, q_matrix, weights, capacity):
    """
    Evaluate a binary solution for the Quadratic Knapsack Problem.

    f(x) = x^T · p  +  x^T · Q · x

    Parameters
    ----------
    arr      : np.ndarray (n,)  binary solution
    profits  : np.ndarray (n,)  linear profit coefficients
    q_matrix : np.ndarray (n,n) quadratic profit matrix (symmetric)
    weights  : np.ndarray (n,)  item weights
    capacity : int

    Returns
    -------
    int : fitness value (penalised if infeasible)
    """
    arr = np.array(arr, dtype=int)
    total_w = int((arr * weights).sum())
    linear  = int((arr * profits).sum())
    # x^T Q x  — since Q is symmetric with zero diagonal,
    # this equals sum of q_ij for all selected pairs (i,j)
    quadratic = int(arr @ q_matrix @ arr)
    total_v = linear + quadratic

    if total_w <= capacity:
        return total_v
    # Heavy penalty for exceeding capacity
    return total_v - 100 * (total_w - capacity)


# ---------------- QIEA runner ----------------
def run_qiea_qkp(config_path=None, gate_module_name=None, seed_override=None,
                  use_scheduler=False, dataset_dir=None):
    """
    Run QIEA on a Quadratic Knapsack instance.

    Parameters are identical to qieaKnapsack.run_qiea(); the only
    difference is the fitness evaluation.
    """
    # Load config
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    qcfg = cfg.get("qiea", {})
    pcfg = cfg.get("problem", {})
    outdir = cfg.get("output", {}).get("results_dir", "results")

    # Setup seed
    seed = seed_override if seed_override is not None else qcfg.get("seed", 1)
    random.seed(seed)
    np.random.seed(seed)

    # Load QKP instance
    effective_data_dir = dataset_dir or pcfg.get("data_dir")
    if not effective_data_dir:
        raise ValueError("No dataset directory provided. "
                         "Use --data or set problem.data_dir in config.")

    inst = load_qkp_data(effective_data_dir)
    weights  = inst["weights"]
    profits  = inst["values"]       # column 'p' from items.xlsx
    capacity = inst["capacity"]
    n        = inst["n"]
    q_matrix = inst["q_matrix"]

    pop_size   = int(qcfg.get("pop_size", 40))
    max_gen    = int(qcfg.get("generations", 300))
    delta_rad  = float(qcfg.get("rotation_delta", 0.02)) * math.pi
    init_theta = float(qcfg.get("init_theta", math.pi / 4))

    # Initialize Scheduler or Fixed Gate (identical to qieaKnapsack)
    scheduler = None
    fixed_gate = None
    if use_scheduler:
        from qiea.gate_scheduler import GateScheduler
        scheduler = GateScheduler(config=cfg.get("scheduler", {}))
        print(f"Using GateScheduler for QKP")
    else:
        if not gate_module_name:
            gate_module_name = "qiea.qiea_binary.rGate"
        if gate_module_name.endswith(".py"):
            gate_module_name = gate_module_name[:-3].replace("/", ".").replace("\\", ".")
        try:
            gate_mod = importlib.import_module(gate_module_name)
            GateClass = getattr(gate_mod, "Gate")
            fixed_gate = GateClass({"delta": delta_rad})
            print(f"Using Fixed Gate: {gate_module_name}")
        except Exception as e:
            print(f"Error loading gate {gate_module_name}: {e}")
            raise

    # Initialize angles
    thetas = np.full((pop_size, n), init_theta, dtype=float)

    best_fitness = -1e12
    best_solution = None
    history = []

    stagnation_count = 0

    start_time = time.time()
    for gen in range(max_gen):
        # Measure
        probs = np.sin(thetas) ** 2
        pop = (np.random.rand(pop_size, n) < probs).astype(int)

        # Repair and evaluate (using QKP-aware repair)
        fits = []
        for i in range(pop_size):
            repaired = repair_solution_qkp(pop[i], weights, profits, capacity, q_matrix)
            pop[i] = repaired
            f = quadratic_fitness(repaired, profits, q_matrix, weights, capacity)
            fits.append(f)

        fits = np.array(fits)
        idx_best = np.argmax(fits)

        if fits[idx_best] > best_fitness:
            best_fitness = int(fits[idx_best])
            best_solution = pop[idx_best].copy()
            stagnation_count = 0
        else:
            stagnation_count += 1

        history.append(best_fitness)

        # Gate application
        if use_scheduler:
            pop_stats = {"stagnation_count": stagnation_count, "best_fitness": best_fitness}
            gate, gate_info = scheduler.get_gate_for_generation(gen, max_gen, pop_stats)
        else:
            gate = fixed_gate

        # Update angles
        try:
            thetas = gate.batch_update(thetas, pop, best_solution)
        except TypeError:
            thetas = gate.batch_update(thetas)

    total_time = time.time() - start_time

    result = {
        "best_fitness": int(best_fitness),
        "best_solution": best_solution.tolist() if best_solution is not None else None,
        "history": history,
        "time_s": total_time,
        "generations": max_gen,
        "pop_size": pop_size,
        "seed": seed,
        "problem_type": "qkp",
        "n_items": n,
        "capacity": capacity,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QIEA for Quadratic Knapsack Problem")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--gate", default="qiea.qiea_binary.rGate")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--data", default=None, help="Path to QKP dataset directory")
    args = parser.parse_args()

    res = run_qiea_qkp(
        config_path=args.config,
        gate_module_name=args.gate,
        seed_override=args.seed,
        use_scheduler=args.scheduler,
        dataset_dir=args.data,
    )
    print(f"[QKP] Finished. Best Fitness: {res['best_fitness']}, "
          f"Time: {res['time_s']:.2f}s, Items: {res['n_items']}")
