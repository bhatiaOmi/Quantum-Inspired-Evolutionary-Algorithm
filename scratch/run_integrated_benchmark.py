"""
Full 30-seed benchmark: StandardGA vs QIEA vs NEW Integrated QIEA
Dataset: knapPI_1_500_1000_1 (optimal=28857), Pop=100, Gen=400
"""
import os, sys, time
import numpy as np
import pandas as pd
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qiea.deap_integration.knapsack_problem import setup_knapsack
from qiea.deap_integration.run_standard_ga import run_single_seed as run_std
from qiea.deap_integration.run_qiea_deap import run_single_seed as run_qiea
from qiea.deap_integration.run_integrated_qiea import run_single_seed as run_integrated

RESULTS_DIR = os.path.join(ROOT, "result")
DATASET_DIR = os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")
OPTIMAL = 28857
SEEDS = 30
POP = 100
NGEN = 400

inst = setup_knapsack(DATASET_DIR)
w, v, c, n = inst["weights"], inst["values"], inst["capacity"], inst["n"]

now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = os.path.join(RESULTS_DIR, "runs", "integrated_test_%s" % now_str)

print("=" * 80)
print("  BENCHMARK: knapPI_1_500 | Optimal=%d | Pop=%d Gen=%d Seeds=%d" % (OPTIMAL, POP, NGEN, SEEDS))
print("=" * 80)

all_records = []
experiments = [
    ("StandardGA",      lambda seed: run_std(seed, n, w, v, c, pop_size=POP, ngen=NGEN,
                                              results_dir=os.path.join(run_dir, "std"), q_matrix=None)),
    ("QIEA_Scheduler",  lambda seed: run_qiea(seed, n, w, v, c, pop_size=POP, ngen=NGEN,
                                               results_dir=os.path.join(run_dir, "qiea"), q_matrix=None)),
    ("Integrated_QIEA", lambda seed: run_integrated(seed, n, w, v, c, pop_size=POP, ngen=NGEN,
                                                     results_dir=os.path.join(run_dir, "integrated"), q_matrix=None)),
]

for idx, (method, run_fn) in enumerate(experiments, 1):
    print("\n[%d/3] %s" % (idx, method))
    for seed in range(1, SEEDS + 1):
        res = run_fn(seed)
        rec = {"method": method, "seed": seed, "best_fitness": res["best_fitness"], "time_s": res["time_s"]}
        if "items_fixed" in res:
            rec["fixed"] = res["items_fixed"]
        all_records.append(rec)
        if seed % 10 == 0 or seed == SEEDS:
            extra = "  Fixed: %d" % res.get("items_fixed", 0) if "items_fixed" in res else ""
            print("  Seed %2d/%d  Best: %d  Time: %.2fs%s" % (seed, SEEDS, res["best_fitness"], res["time_s"], extra))

df = pd.DataFrame(all_records)
rows = []
for method in ["StandardGA", "QIEA_Scheduler", "Integrated_QIEA"]:
    s = df[df["method"] == method]["best_fitness"].values
    best = int(s.max()); mean = round(s.mean(), 2); std = round(s.std(), 2)
    hit = int((s == OPTIMAL).sum()); gap = round((OPTIMAL - s.mean()) / OPTIMAL * 100, 4)
    t = round(df[df["method"] == method]["time_s"].mean(), 2)
    rows.append({"Method": method, "Best": best, "Mean": mean, "Std": std,
                 "Hit Rate": "%d/%d (%.1f%%)" % (hit, SEEDS, 100*hit/SEEDS), "Gap%%": gap, "Time(s)": t})

summary = pd.DataFrame(rows)
print("\n" + "=" * 80)
print("  RESULTS: knapPI_1_500  |  Optimal: %d" % OPTIMAL)
print("=" * 80)
print(summary.to_string(index=False))

xlsx = os.path.join(RESULTS_DIR, "result_integrated_test_%s.xlsx" % now_str)
with pd.ExcelWriter(xlsx, engine="openpyxl") as wr:
    df.to_excel(wr, index=False, sheet_name="PerRun")
    summary.to_excel(wr, index=False, sheet_name="Summary")

txt = os.path.join(RESULTS_DIR, "result_integrated_test_%s.txt" % now_str)
with open(txt, "w") as f:
    f.write("Benchmark: knapPI_1_500 (Optimal=%d)\n" % OPTIMAL)
    f.write("Pop=%d, Gen=%d, Seeds=%d\n" % (POP, NGEN, SEEDS))
    f.write("Date: %s\n" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    f.write("-" * 80 + "\n")
    f.write(summary.to_string(index=False))
    f.write("\n" + "-" * 80 + "\n")

print("\nSaved: %s" % xlsx)
print("Saved: %s" % txt)
