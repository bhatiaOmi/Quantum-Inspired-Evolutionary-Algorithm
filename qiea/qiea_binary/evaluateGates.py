"""
evaluateGates.py

Phase 1: Isolated Gate Comparison
Phase 2: Gate Scheduling Library Evaluation

Mandatory Folder Structure:
results/phase1/<GATE>/run_seed_<SEED>.json
results/phase2/scheduler/run_seed_<SEED>.json
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from qiea.qieaKnapsack import run_qiea

# Configuration
GATES = {
    "H": "qiea.qiea_binary.hGate",
    "R": "qiea.qiea_binary.rGate",
    "X": "qiea.qiea_binary.xGate",
    "Z": "qiea.qiea_binary.zGate",
    "SQRT_NOT": "qiea.qiea_binary.sqrtNotGate"
}
NUM_RUNS = 30
CONFIG_PATH = "config.json"
DATASET_DIR = "qiea/data/knapsack/knapPI_1_500_1000_1"

def run_phase1(args):
    print("\n--- PHASE 1: Isolated Gate Comparison ---")
    phase1_dir = os.path.join("results", "phase1")
    os.makedirs(phase1_dir, exist_ok=True)
    
    all_records = []
    
    for gate_key, module_path in GATES.items():
        gate_folder = os.path.join(phase1_dir, gate_key)
        os.makedirs(gate_folder, exist_ok=True)
        
        print(f"\nEvaluating Gate: {gate_key}")
        for seed in range(1, NUM_RUNS + 1):
            print(f"  Run {seed}/{NUM_RUNS} ...", end="", flush=True)
            res = run_qiea(
                config_path=args.config,
                gate_module_name=module_path,
                seed_override=seed,
                dataset_dir=DATASET_DIR
            )
            
            # Save individual run result
            run_filename = f"run_{seed:02d}_seed_{seed}.json"
            with open(os.path.join(gate_folder, run_filename), "w") as f:
                json.dump(res, f, indent=2)
            
            all_records.append({
                "phase": "phase1",
                "gate": gate_key,
                "seed": seed,
                "best_fitness": res["best_fitness"],
                "time_s": res["time_s"]
            })
            print(f" Best: {res['best_fitness']}, Time: {res['time_s']:.2f}s")
    
    return all_records

def run_phase2(args):
    print("\n--- PHASE 2: Gate Scheduling ---")
    phase2_dir = os.path.join("results", "phase2")
    scheduler_folder = os.path.join(phase2_dir, "scheduler")
    os.makedirs(scheduler_folder, exist_ok=True)
    
    records = []
    for seed in range(1, NUM_RUNS + 1):
        print(f"  Run {seed}/{NUM_RUNS} ...", end="", flush=True)
        res = run_qiea(
            config_path=args.config,
            use_scheduler=True,
            seed_override=seed,
            dataset_dir=DATASET_DIR
        )
        
        # Save individual run result
        run_filename = f"run_{seed:02d}_seed_{seed}.json"
        with open(os.path.join(scheduler_folder, run_filename), "w") as f:
            json.dump(res, f, indent=2)
            
        records.append({
            "phase": "phase2",
            "gate": "Scheduler",
            "seed": seed,
            "best_fitness": res["best_fitness"],
            "time_s": res["time_s"]
        })
        print(f" Best: {res['best_fitness']}, Time: {res['time_s']:.2f}s")
    return records

def save_summary(records, output_path, optimal_z=None):
    df = pd.DataFrame(records)
    
    if optimal_z:
        df["gap"] = optimal_z - df["best_fitness"]
        df["error_pct"] = (df["gap"] / optimal_z) * 100
    
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="PerRunResults")
        
        # Summary statistics
        agg_dict = {
            "best_fitness": ["mean", "median", "std", "min", "max"],
            "time_s": ["mean"]
        }
        if optimal_z:
            agg_dict["gap"] = ["mean"]
            agg_dict["error_pct"] = ["mean"]
            
        summary = df.groupby(["phase", "gate"]).agg(agg_dict)
        summary.columns = [f"{c[0]}_{c[1]}" for c in summary.columns]
        summary = summary.reset_index()
        
        summary.to_excel(writer, index=False, sheet_name="Summary")
    print(f"\n[OK] Summary saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG_PATH)
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], default=1)
    args = parser.parse_args()

    # Load optimal solution if possible
    optimal_z = None
    try:
        info_path = os.path.join(DATASET_DIR, "info.xlsx")
        df_info = pd.read_excel(info_path, index_col=0)
        if 'value' in df_info.columns:
            optimal_z = float(df_info.loc['z', 'value'])
        else:
            optimal_z = float(df_info.iloc[2, 0])
        print(f"Loaded Optimal Value (z): {optimal_z}")
    except Exception as e:
        print(f"Could not load optimal value: {e}")

    all_records = []
    
    if args.phase in [1, 3]:
        p1_records = run_phase1(args)
        all_records.extend(p1_records)
        save_summary(p1_records, "results/phase1/phase1_summary.xlsx", optimal_z)
        
    if args.phase in [2, 3]:
        p2_records = run_phase2(args)
        all_records.extend(p2_records)
        save_summary(p2_records, "results/phase2/phase2_summary.xlsx", optimal_z)

    if args.phase == 3:
        save_summary(all_records, "results/full_comparison_summary.xlsx", optimal_z)


if __name__ == "__main__":
    main()

