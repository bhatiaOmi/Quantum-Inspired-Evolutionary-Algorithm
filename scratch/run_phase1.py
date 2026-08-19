"""
Phase 1: Individual gate performance on knapPI_1_500_1000_1(dataset)
  Pop=100, Gen=300, Seeds=30, each gate separately + scheduler
"""
import os, sys, time
import numpy as np
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from qiea.qieaKnapsack import run_qiea

DATASET_DIR = os.path.join(ROOT, "qiea", "data", "knapsack", "knapPI_1_500_1000_1")
CONFIG_PATH = os.path.join(ROOT, "qiea", "config.json")
OPTIMAL = 28857
SEEDS = 30
POP = 100
NGEN = 300

# Override config for this run
import json
with open(CONFIG_PATH, "r") as f:
    cfg = json.load(f)
cfg["qiea"]["pop_size"] = POP
cfg["qiea"]["generations"] = NGEN
cfg["problem"]["data_dir"] = "qiea/data/knapsack/knapPI_1_500_1000_1"

# Write temp config
tmp_cfg = os.path.join(ROOT, "scratch", "phase1_config.json")
with open(tmp_cfg, "w") as f:
    json.dump(cfg, f, indent=2)

gates = [
    ("Hadamard (H)",   "qiea.qiea_binary.hGate",      False),
    ("Rotation (R)",   "qiea.qiea_binary.rGate",       False),
    ("Pauli-X (NOT)",  "qiea.qiea_binary.xGate",       False),
    ("Pauli-Z",        "qiea.qiea_binary.zGate",       False),
    ("SqrtNOT",        "qiea.qiea_binary.sqrtNotGate",  False),
    ("Gate Scheduler",  None,                            True),
]

results = []

for gate_name, gate_module, use_sched in gates:
    print(f"\n{'='*70}")
    print(f"  {gate_name}  |  Pop={POP} Gen={NGEN} Seeds={SEEDS}")
    print(f"{'='*70}")
    
    fitnesses = []
    times = []
    
    for seed in range(1, SEEDS + 1):
        res = run_qiea(
            config_path=tmp_cfg,
            gate_module_name=gate_module,
            seed_override=seed,
            use_scheduler=use_sched,
            dataset_dir=DATASET_DIR,
        )
        fitnesses.append(res["best_fitness"])
        times.append(res["time_s"])
        if seed % 10 == 0 or seed == SEEDS:
            print(f"  Seed {seed:3d}/{SEEDS}  Best: {res['best_fitness']:>8d}  Time: {res['time_s']:.2f}s")
    
    f = np.array(fitnesses)
    best = int(f.max())
    mean = round(f.mean(), 2)
    std = round(f.std(), 2)
    gap = round((OPTIMAL - f.mean()) / OPTIMAL * 100, 4)
    hit = int((f == OPTIMAL).sum())
    t_mean = round(np.mean(times), 2)
    
    results.append({
        "Gate": gate_name, "Best": best, "Mean": mean, "Std": std,
        "Gap%": gap, "Hit": f"{hit}/{SEEDS} ({round(100*hit/SEEDS,1)}%)", "Time": t_mean
    })
    
    print(f"  >> Best={best} Mean={mean} Std={std} Gap={gap}% Hit={hit}/{SEEDS}")

print(f"\n{'='*70}")
print(f"  PHASE 1 RESULTS — knapPI_1_500_1000_1 (Optimal={OPTIMAL})")
print(f"{'='*70}")
print(f"  {'Gate':<20s} {'Best':>6s} {'Mean':>10s} {'Std':>7s} {'Gap%':>7s} {'Hit Rate':>15s} {'Time(s)':>8s}")
print(f"  {'-'*70}")
for r in results:
    print(f"  {r['Gate']:<20s} {r['Best']:>6d} {r['Mean']:>10.2f} {r['Std']:>7.2f} {r['Gap%']:>7.4f} {r['Hit']:>15s} {r['Time']:>8.2f}")

# Save to file
out_path = os.path.join(ROOT, "result", f"phase1_gate_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
with open(out_path, "w") as f:
    f.write(f"Phase 1: Individual Gate Performance\n")
    f.write(f"Dataset: knapPI_1_500_1000_1 (Optimal={OPTIMAL})\n")
    f.write(f"Pop={POP}, Gen={NGEN}, Seeds={SEEDS}\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("-" * 90 + "\n")
    f.write(f"  {'Gate':<20s} {'Best':>6s} {'Mean':>10s} {'Std':>7s} {'Gap%':>7s} {'Hit Rate':>15s} {'Time(s)':>8s}\n")
    for r in results:
        f.write(f"  {r['Gate']:<20s} {r['Best']:>6d} {r['Mean']:>10.2f} {r['Std']:>7.2f} {r['Gap%']:>7.4f} {r['Hit']:>15s} {r['Time']:>8.2f}\n")
    f.write("-" * 90 + "\n")

print(f"\nSaved: {out_path}")
