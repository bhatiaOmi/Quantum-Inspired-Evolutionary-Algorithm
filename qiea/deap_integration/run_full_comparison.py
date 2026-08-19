# run_full_comparison.py
"""
Master comparison script — runs 3 approaches and produces summary Excel.

Experiments:
  1. Standard GA     — Pure DEAP (tournament + crossover + FlipBit)
  2. QIEA in DEAP    — Faithful QIEA (theta individuals, gate updates all, no crossover)
  3. Hybrid GA       — GA selection + crossover + quantum gate on ALL individuals

All use the same dataset, pop_size, generations, and seeds.

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_full_comparison
  python -m qiea.deap_integration.run_full_comparison --seeds 5 --ngen 50
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

from qiea.deap_integration.knapsack_problem import setup_knapsack
from qiea.deap_integration.qkp_problem import setup_qkp_problem
from qiea.deap_integration.run_standard_ga import run_single_seed as run_std
from qiea.deap_integration.run_qiea_deap import run_single_seed as run_qiea
from qiea.deap_integration.run_hybrid_ga import run_single_seed as run_hybrid


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# User requested 'result' (singular) folder
RESULTS_DIR = os.path.join(ROOT, "result")

def get_dataset_dir():
    config_path = os.path.join(ROOT, "qiea", "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
            return os.path.join(ROOT, cfg.get("problem", {}).get("data_dir", "qiea/data/knapsack/knapPI_1_500_1000_1"))
    return os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")

DATASET_DIR = get_dataset_dir()


def main():
    # ── Load Config ──────────────────────────────────────────────────
    config = {}
    config_path = os.path.join(ROOT, "qiea", "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)

    # Defaults from config
    def_pop = config.get("qiea", {}).get("pop_size", 40)
    def_gen = config.get("qiea", {}).get("generations", 300)

    parser = argparse.ArgumentParser(description="Full DEAP Comparison")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--ngen",  type=int, default=def_gen)
    parser.add_argument("--pop",   type=int, default=def_pop)
    args = parser.parse_args()

    # Check for QKP matrix
    q_matrix_path = os.path.join(DATASET_DIR, "q_matrix.npy")
    q_matrix = None
    if os.path.exists(q_matrix_path):
        print(f"  Detected QKP problem. Loading matrix: {q_matrix_path}")
        q_matrix = np.load(q_matrix_path)
        inst = setup_qkp_problem(config)[1]
    else:
        print(f"  Detected standard Knapsack problem.")
        inst = setup_knapsack(DATASET_DIR)

    w, v, c, n = inst["weights"], inst["values"], inst["capacity"], inst["n"]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # Create a unique directory for this specific run's detailed data
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = os.path.basename(DATASET_DIR)
    run_id = f"{dataset_name}_{now_str}"
    current_run_dir = os.path.join(RESULTS_DIR, "runs", run_id)
    os.makedirs(current_run_dir, exist_ok=True)

    # Try loading optimal value
    optimal_z = None
    try:
        info_path = os.path.join(DATASET_DIR, "info.xlsx")
        df_info = pd.read_excel(info_path, index_col=0)
        if 'value' in df_info.columns:
            optimal_z = float(df_info.loc['z', 'value'])
        else:
            optimal_z = float(df_info.iloc[2, 0])
        print(f"  Optimal value (z): {optimal_z}")
    except Exception:
        pass

    all_records = []

    # ── Experiment configs ───────────────────────────────────────────
    experiments = [
        ("Standard GA",   "StandardGA",    lambda seed: run_std(seed, n, w, v, c, pop_size=args.pop, ngen=args.ngen, 
                                                               results_dir=os.path.join(current_run_dir, "standard_ga"),
                                                               q_matrix=q_matrix)),
        ("QIEA in DEAP",  "QIEA_in_DEAP",  lambda seed: run_qiea(seed, n, w, v, c, pop_size=args.pop, ngen=args.ngen, 
                                                                results_dir=os.path.join(current_run_dir, "qiea_in_deap"),
                                                                q_matrix=q_matrix)),
        ("Hybrid GA",     "Hybrid_GA",     lambda seed: run_hybrid(seed, n, w, v, c, pop_size=args.pop, ngen=args.ngen, 
                                                                 results_dir=os.path.join(current_run_dir, "hybrid_ga"),
                                                                 q_matrix=q_matrix)),
    ]

    for idx, (label, method_key, run_fn) in enumerate(experiments, start=1):
        print(f"\n{'='*65}")
        print(f"  [{idx}/3]  {label}  |  pop={args.pop}  gen={args.ngen}")
        print(f"{'='*65}")

        for seed in range(1, args.seeds + 1):
            res = run_fn(seed)
            all_records.append({
                "method": method_key,
                "seed": seed,
                "best_fitness": res["best_fitness"],
                "time_s": res["time_s"],
            })
            if seed % max(1, args.seeds // 10) == 0 or seed == args.seeds:
                print(f"    Seed {seed:3d}/{args.seeds}  Best: {res['best_fitness']:>8d}")

    # ── Build DataFrames ─────────────────────────────────────────────
    df = pd.DataFrame(all_records)

    if optimal_z:
        df["gap"] = optimal_z - df["best_fitness"]
        df["error_pct"] = (df["gap"] / optimal_z) * 100

    # Summary table (matching user's preferred format)
    summary_rows = []
    for method in ["StandardGA", "QIEA_in_DEAP", "Hybrid_GA"]:
        sub = df[df["method"] == method]
        row = {
            "method": method,
            "n_runs": len(sub),
            "best_fitness_mean": round(sub["best_fitness"].mean(), 2),
            "best_fitness_median": round(sub["best_fitness"].median(), 2),
            "best_fitness_std": round(sub["best_fitness"].std(), 2),
            "best_fitness_min": int(sub["best_fitness"].min()),
            "best_fitness_max": int(sub["best_fitness"].max()),
            "time_mean_s": round(sub["time_s"].mean(), 4),
        }
        if optimal_z:
            row["gap_mean"] = round(optimal_z - sub["best_fitness"].mean(), 2)
            row["error_pct_mean"] = round(((optimal_z - sub["best_fitness"].mean()) / optimal_z) * 100, 2)
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)


    # ── Final File Naming (User Requested Pattern) ───────────────────
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_name = os.path.basename(DATASET_DIR)
    
    # Save Excel with timestamped name
    xlsx_filename = f"result_{dataset_name}_{now_str}.xlsx"
    xlsx_path = os.path.join(RESULTS_DIR, xlsx_filename)
    
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="PerRunResults")
        df_summary.to_excel(writer, index=False, sheet_name="Summary")

    # Save summary Text file (requested format)
    txt_filename = f"result_{dataset_name}_{now_str}.txt"
    txt_path = os.path.join(RESULTS_DIR, txt_filename)
    
    with open(txt_path, "w") as f:
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Run Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Seeds: {args.seeds}, Generations: {args.ngen}, Pop: {args.pop}\n")
        if optimal_z:
            f.write(f"Optimal Value (z): {optimal_z}\n")
        f.write("-" * 100 + "\n")
        # Format the summary dataframe as a clean string table
        f.write(df_summary.to_string(index=False))
        f.write("\n" + "-" * 100 + "\n")

    # ── Print final table ────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  FINAL COMPARISON  ({args.seeds} seeds × {args.ngen} generations)")
    print(f"{'='*80}")
    print(f"  {'Method':<18s} {'n':>4s} {'Mean':>10s} {'Median':>10s} "
          f"{'Std':>8s} {'Min':>8s} {'Max':>8s} {'Time':>7s}", end="")
    if optimal_z:
        print(f" {'Err%':>6s}", end="")
    print()
    print(f"{'─'*80}")

    for _, row in df_summary.iterrows():
        print(f"  {row['method']:<18s} {int(row['n_runs']):>4d} "
              f"{row['best_fitness_mean']:>10.2f} {row['best_fitness_median']:>10.2f} "
              f"{row['best_fitness_std']:>8.2f} {int(row['best_fitness_min']):>8d} "
              f"{int(row['best_fitness_max']):>8d} {row['time_mean_s']:>7.2f}", end="")
        if optimal_z:
            print(f" {row['error_pct_mean']:>6.2f}", end="")
        print()

    print(f"{'─'*80}")
    if optimal_z:
        print(f"  Optimal (z): {int(optimal_z)}")
    print(f"\n  [OK] Excel saved to: {xlsx_path}")
    print(f"  [OK] Summary saved to: {txt_path}")
    print(f"  [OK] Detailed run data saved to: {current_run_dir}")


if __name__ == "__main__":
    main()
