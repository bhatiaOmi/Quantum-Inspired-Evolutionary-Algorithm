"""
qieaKnapsack.py

Quantum-Inspired Evolutionary Algorithm (QIEA) runner for 0/1 Knapsack.
- Loads data from Excel (Phase 1/2 standard dataset).
- Optional GateScheduler for Phase 2.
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

# ---------------- Problem loader ----------------
def load_knapsack_from_excel(data_dir):
    """
    Loads items.xlsx and info.xlsx from the specified directory.
    """
    items_path = os.path.join(data_dir, "items.xlsx")
    info_path = os.path.join(data_dir, "info.xlsx")
    
    if not os.path.exists(items_path) or not os.path.exists(info_path):
        raise FileNotFoundError(f"Missing dataset files in {data_dir}")
        
    df_items = pd.read_excel(items_path)
    df_info = pd.read_excel(info_path, index_col=0)
    
    # Check if df_info has 'value' column or just values
    if 'value' in df_info.columns:
        n = int(df_info.loc['n', 'value'])
        capacity = int(df_info.loc['c', 'value'])
    else:
        # Assuming the first column is the value
        n = int(df_info.iloc[0, 0])
        capacity = int(df_info.iloc[1, 0])
        
    weights = df_items['w'].values
    values = df_items['p'].values
    
    return {"weights": weights, "values": values, "capacity": capacity, "n": n}

# ---------------- Repair and fitness ----------------
def repair_solution(sol, weights, values, capacity):
    sol = np.array(sol, dtype=int).copy()
    total_w = int((sol * weights).sum())
    if total_w <= capacity:
        return sol.tolist()
    
    # Greedy repair: remove items with lowest profit/weight ratio
    present_idx = np.where(sol == 1)[0]
    if present_idx.size == 0:
        return sol.tolist()
        
    ratios = values[present_idx].astype(float) / (weights[present_idx].astype(float) + 1e-9)
    # Sort indices by ratio ascending (lowest ratio first)
    order = present_idx[np.argsort(ratios)]
    
    for i in order:
        sol[i] = 0
        total_w -= int(weights[i])
        if total_w <= capacity:
            break
    return sol.tolist()

def fitness_value(arr, weights, values, capacity):
    arr = np.array(arr, dtype=int)
    total_w = int((arr * weights).sum())
    total_v = int((arr * values).sum())
    if total_w <= capacity:
        return int(total_v)
    # Heavy penalty for exceeding capacity
    return int(total_v - 100 * (total_w - capacity))

# ---------------- QIEA runner ----------------
def run_qiea(config_path=None, gate_module_name=None, seed_override=None, use_scheduler=False, dataset_dir=None):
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

    # Problem instance
    effective_data_dir = dataset_dir or pcfg.get("data_dir")
    if effective_data_dir:
        inst = load_knapsack_from_excel(effective_data_dir)
    else:
        # Fallback to random if no dataset provided (for Phase 1 testing)
        n = pcfg.get("n_items", 50)
        weights = np.random.randint(1, 100, size=n)
        values = np.random.randint(1, 100, size=n)
        capacity = int(0.5 * weights.sum())
        inst = {"weights": weights, "values": values, "capacity": capacity, "n": n}

    weights, values, capacity, n = inst["weights"], inst["values"], inst["capacity"], inst["n"]

    pop_size = int(qcfg.get("pop_size", 40))
    max_gen = int(qcfg.get("generations", 300))
    delta_rad = float(qcfg.get("rotation_delta", 0.02)) * math.pi
    init_theta = float(qcfg.get("init_theta", math.pi / 4))

    # Initialize Scheduler or Fixed Gate
    scheduler = None
    fixed_gate = None
    if use_scheduler:
        from qiea.gate_scheduler import GateScheduler
        scheduler = GateScheduler(config=cfg.get("scheduler", {}))
        print(f"Using GateScheduler for Phase 2")
    else:
        # Load fixed gate
        if not gate_module_name:
            gate_module_name = "qiea.qiea_binary.rGate"
        
        # Robust import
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
    last_best = -1e12

    start_time = time.time()
    for gen in range(max_gen):
        # Measure
        probs = np.sin(thetas)**2
        pop = (np.random.rand(pop_size, n) < probs).astype(int)

        # Repair and evaluate
        fits = []
        for i in range(pop_size):
            repaired = repair_solution(pop[i], weights, values, capacity)
            pop[i] = repaired
            fits.append(fitness_value(repaired, weights, values, capacity))
        
        fits = np.array(fits)
        idx_best = np.argmax(fits)
        
        if fits[idx_best] > best_fitness:
            best_fitness = int(fits[idx_best])
            best_solution = pop[idx_best].copy()
            stagnation_count = 0
        else:
            stagnation_count += 1
            
        history.append(best_fitness)

        # Gate Application
        if use_scheduler:
            pop_stats = {'stagnation_count': stagnation_count, 'best_fitness': best_fitness}
            gate, gate_info = scheduler.get_gate_for_generation(gen, max_gen, pop_stats)
        else:
            gate = fixed_gate

        # Update angles
        try:
            # Most gates (R) need pop and gbest
            thetas = gate.batch_update(thetas, pop, best_solution)
        except TypeError:
            # Others (H, X, Z, SqrtNot) might only need thetas
            thetas = gate.batch_update(thetas)

    total_time = time.time() - start_time

    result = {
        "best_fitness": int(best_fitness),
        "best_solution": best_solution.tolist() if best_solution is not None else None,
        "history": history,
        "time_s": total_time,
        "generations": max_gen,
        "pop_size": pop_size,
        "seed": seed
    }
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--gate", default="qiea.qiea_binary.rGate")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scheduler", action="store_true")
    parser.add_argument("--data", default=None)
    args = parser.parse_args()
    
    res = run_qiea(
        config_path=args.config, 
        gate_module_name=args.gate, 
        seed_override=args.seed,
        use_scheduler=args.scheduler,
        dataset_dir=args.data
    )
    print(f"Finished. Best Fitness: {res['best_fitness']}, Time: {res['time_s']:.2f}s")

