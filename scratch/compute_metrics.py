"""
Compute full metrics table for all 3 datasets:
  Best fitness, Mean fitness, Hit rate, Std, Gap%
"""
import pandas as pd
import numpy as np
import os

RESULT_DIR = "result"

datasets = [
    {
        "label": "knapPI_1_500_1000_1 (500 items, Standard KP)",
        "xlsx": os.path.join(RESULT_DIR, "result_knapPI_1_500_1000_1_20260326_123714.xlsx"),
        "optimal": 28857,
    },
    {
        "label": "knapPI_1_1000_1000_1 (1000 items, Standard KP)",
        "xlsx": os.path.join(RESULT_DIR, "result_knapPI_1_1000_1000_1_20260327_185825.xlsx"),
        "optimal": 220081,
    },
    {
        "label": "500_R_G_DR_25 (500 items, Quadratic KP)",
        "xlsx": os.path.join(RESULT_DIR, "result_500_R_G_DR_25_20260406_185212.xlsx"),
        "optimal": None,  # unknown — will use best achieved across all methods
    },
]

all_tables = []

for ds in datasets:
    print("=" * 110)
    print(f"  DATASET: {ds['label']}")
    
    df = pd.read_excel(ds["xlsx"], sheet_name="PerRunResults")
    methods = df["method"].unique()
    
    # If no known optimal, use the best fitness seen across ALL methods
    optimal = ds["optimal"]
    if optimal is None:
        optimal = int(df["best_fitness"].max())
        print(f"  Optimal (Unknown — using best achieved): {optimal}")
    else:
        print(f"  Known Optimal: {optimal}")
    
    print("=" * 110)
    
    rows = []
    for method in methods:
        mdf = df[df["method"] == method]
        seeds = mdf["best_fitness"].values
        
        best = int(seeds.max())
        mean = round(seeds.mean(), 2)
        std = round(seeds.std(), 2)
        hit_count = int((seeds == optimal).sum())
        hit_rate = f"{hit_count}/{len(seeds)} ({round(100 * hit_count / len(seeds), 1)}%)"
        gap_pct = round((optimal - mean) / optimal * 100, 4)
        
        rows.append({
            "Method": method,
            "Best Fitness": best,
            "Mean Fitness": mean,
            "Std Dev": std,
            "Hit Rate": hit_rate,
            "Gap%": gap_pct,
        })
    
    table = pd.DataFrame(rows)
    all_tables.append((ds["label"], optimal, table))
    
    print(table.to_string(index=False))
    print()

# Also save to Excel
output_xlsx = os.path.join(RESULT_DIR, "full_metrics_all_datasets.xlsx")
with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
    for label, opt, table in all_tables:
        # Clean sheet name (max 31 chars)
        sheet = label[:31].replace("/", "_").replace("\\", "_")
        table.to_excel(writer, sheet_name=sheet, index=False)

print(f"\nSaved to: {output_xlsx}")
