"""
Convert CSV-based knapsack dataset to Excel format expected by the project.
"""
import pandas as pd
import os

SRC_DIR = "qiea/data/knapsack/knapP1_2_500_1000_1"
DST_DIR = "qiea/data/knapsack/knapPI_2_500_1000_1"

os.makedirs(DST_DIR, exist_ok=True)

# Read items CSV
df_items = pd.read_csv(os.path.join(SRC_DIR, "knapPI_2_500_1000_1_items.csv"), skipinitialspace=True)
# Rename columns to match project convention
df_items.columns = [c.strip() for c in df_items.columns]
df_items = df_items.rename(columns={"price": "p", "weight": "w"})
print("Items columns:", list(df_items.columns))
print(df_items.head())

# Save items.xlsx
df_items.to_excel(os.path.join(DST_DIR, "items.xlsx"), index=False)

# Read info CSV
df_info_raw = pd.read_csv(os.path.join(SRC_DIR, "knapPI_2_500_1000_1_info.csv"), 
                           header=None, skipinitialspace=True)
# Build info.xlsx in expected format
info_data = {}
for _, row in df_info_raw.iterrows():
    info_data[row[0].strip()] = row[1]

df_info = pd.DataFrame({'value': [info_data['n'], info_data['c'], info_data['z'], info_data.get('time', 0)]},
                        index=['n', 'c', 'z', 'time'])
print("\nInfo:")
print(df_info)

df_info.to_excel(os.path.join(DST_DIR, "info.xlsx"))

print(f"\nConverted to: {DST_DIR}")
print(f"  items.xlsx: {len(df_items)} items")
print(f"  info.xlsx: n={info_data['n']}, c={info_data['c']}, z={info_data['z']}")
