# qieaIntegerKnapsack.py
"""
Integer (Bounded) Knapsack Problem support for QIEA.

Multi-Qubit Encoding:
  Each item i has max_qty[i] copies allowed.
  We use ceil(log2(max_qty[i] + 1)) qubits per item to encode the quantity
  in binary. All 5 quantum gates operate on the expanded qubit array unchanged.

Example:
  Item 1: max_qty=5 → 3 qubits → can encode 0..7 (clamped to 0..5)
  Item 2: max_qty=3 → 2 qubits → can encode 0..3
  Total qubits = 3 + 2 = 5 (instead of 2 for binary KP)

Functions:
  - load_integer_knapsack()   — load dataset with max_qty per item
  - encode_to_binary()        — qty vector → qubit binary vector
  - decode_to_integer()       — qubit binary → qty vector (with clamping)
  - repair_integer()          — reduce quantities until feasible
  - fitness_integer()         — Σ vᵢ × qtyᵢ
"""

import os
import math
import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
#  Dataset Loading
# ══════════════════════════════════════════════════════════════════════════════
def load_integer_knapsack(dataset_dir):
    """
    Load an integer (bounded) knapsack dataset.

    Expected files:
      items.xlsx — columns: item, p (profit), w (weight), max_qty
      info.xlsx  — rows indexed by: n, c, z (optional)

    Returns:
      dict with keys: n, capacity, optimal, values, weights, max_qty,
                      bits_per_item, qubit_ranges, total_qubits
    """
    items_path = os.path.join(dataset_dir, "items.xlsx")
    info_path  = os.path.join(dataset_dir, "info.xlsx")

    items_df = pd.read_excel(items_path)
    items_df.columns = [c.strip() for c in items_df.columns]

    info_df = pd.read_excel(info_path, index_col=0)
    info_df.index = [str(i).strip() for i in info_df.index]

    n        = int(info_df.loc["n"].values[0])
    capacity = int(info_df.loc["c"].values[0])
    optimal  = int(info_df.loc["z"].values[0]) if "z" in info_df.index else None

    values  = items_df["p"].values.astype(int)
    weights = items_df["w"].values.astype(int)

    # max_qty: if column exists, use it; otherwise default to 1 (binary)
    if "max_qty" in items_df.columns:
        max_qty = items_df["max_qty"].values.astype(int)
    else:
        max_qty = np.ones(n, dtype=int)

    # Compute bits per item and qubit ranges
    bits_per_item = np.array([
        max(1, math.ceil(math.log2(mq + 1))) for mq in max_qty
    ], dtype=int)

    total_qubits = int(bits_per_item.sum())

    # qubit_ranges[i] = (start_idx, end_idx) in the flat qubit array
    qubit_ranges = []
    idx = 0
    for bpi in bits_per_item:
        qubit_ranges.append((idx, idx + bpi))
        idx += bpi

    return {
        "n":              n,
        "capacity":       capacity,
        "optimal":        optimal,
        "values":         values,
        "weights":        weights,
        "max_qty":        max_qty,
        "bits_per_item":  bits_per_item,
        "qubit_ranges":   qubit_ranges,
        "total_qubits":   total_qubits,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Encoding: Quantities → Binary Qubit Vector
# ══════════════════════════════════════════════════════════════════════════════
def encode_to_binary(quantities, bits_per_item, qubit_ranges, total_qubits):
    """
    Convert an integer quantity vector to a flat binary qubit vector.

    quantities[i] = number of copies of item i (0 .. max_qty[i])
    Returns: binary array of length total_qubits

    Example:
      quantities = [5, 2]       (items with 3 bits, 2 bits)
      binary     = [1,0,1, 1,0] (5 = 101, 2 = 10)
    """
    binary = np.zeros(total_qubits, dtype=int)
    for i, qty in enumerate(quantities):
        start, end = qubit_ranges[i]
        nbits = bits_per_item[i]
        # Convert integer to binary (MSB first)
        for b in range(nbits):
            binary[end - 1 - b] = (int(qty) >> b) & 1
    return binary


# ══════════════════════════════════════════════════════════════════════════════
#  Decoding: Binary Qubit Vector → Quantities (with clamping)
# ══════════════════════════════════════════════════════════════════════════════
def decode_to_integer(binary_vector, bits_per_item, qubit_ranges, max_qty):
    """
    Convert a flat binary qubit vector back to integer quantities.
    Clamps each quantity to [0, max_qty[i]].

    binary_vector: array of 0/1 of length total_qubits
    Returns: integer array of length n (one quantity per item)

    Example:
      binary = [1,1,0, 1,0]    (item1: 110=6, item2: 10=2)
      max_qty = [5, 3]
      result  = [5, 2]          (item1 clamped from 6 to 5)
    """
    n = len(bits_per_item)
    quantities = np.zeros(n, dtype=int)
    for i in range(n):
        start, end = qubit_ranges[i]
        nbits = bits_per_item[i]
        val = 0
        for b in range(nbits):
            val += int(binary_vector[end - 1 - b]) << b
        quantities[i] = min(val, max_qty[i])
    return quantities


# ══════════════════════════════════════════════════════════════════════════════
#  Fitness Function
# ══════════════════════════════════════════════════════════════════════════════
def fitness_integer(quantities, values, weights, capacity):
    """
    Compute fitness for an integer knapsack solution.

    fitness = Σ values[i] × quantities[i]
    Returns 0 if solution is infeasible (total weight > capacity).
    """
    total_weight = int(np.dot(quantities, weights))
    if total_weight > capacity:
        return 0
    return int(np.dot(quantities, values))


# ══════════════════════════════════════════════════════════════════════════════
#  Repair Function (Integer Greedy)
# ══════════════════════════════════════════════════════════════════════════════
def repair_integer(quantities, values, weights, capacity, max_qty):
    """
    Repair an infeasible integer knapsack solution.

    Phase 1 (Remove): While overweight, find the item with the lowest
    value/weight ratio among those with qty > 0, and reduce its quantity by 1.

    Phase 2 (Add): While there's remaining capacity, find the item with the
    highest value/weight ratio that can accept one more copy, and increase by 1.

    Returns: repaired quantity vector (always feasible).
    """
    qty = quantities.copy().astype(int)
    n = len(qty)

    # Phase 1: Remove excess
    total_w = int(np.dot(qty, weights))
    if total_w > capacity:
        # Sort items by value/weight ratio (ascending — worst first)
        ratios = values / (weights.astype(float) + 1e-9)
        order = np.argsort(ratios)  # worst ratio first

        for i in order:
            while total_w > capacity and qty[i] > 0:
                qty[i] -= 1
                total_w -= int(weights[i])

    # Phase 2: Add items greedily
    ratios = values / (weights.astype(float) + 1e-9)
    order = np.argsort(-ratios)  # best ratio first

    for i in order:
        while qty[i] < max_qty[i] and total_w + int(weights[i]) <= capacity:
            qty[i] += 1
            total_w += int(weights[i])

    return qty


# ══════════════════════════════════════════════════════════════════════════════
#  Weight-Based Theta for Integer Encoding
# ══════════════════════════════════════════════════════════════════════════════
def weight_based_theta_integer(weights, bits_per_item, qubit_ranges, total_qubits):
    """
    Initialize qubit angles based on item weights for integer encoding.

    For each item, all its qubits get the same weight-based angle.
    Heavy items → low θ (low quantity expected)
    Light items → high θ (high quantity expected)
    """
    w_max = weights.max()
    norm_w = weights / (w_max + 1e-9)

    theta = np.full(total_qubits, np.pi / 4, dtype=float)
    for i, (start, end) in enumerate(qubit_ranges):
        item_theta = np.pi / 2.0 * (1.0 - norm_w[i])
        item_theta = np.clip(item_theta, 0.1, 1.47)
        theta[start:end] = item_theta

    return theta


# ══════════════════════════════════════════════════════════════════════════════
#  Greedy Solution for Integer Knapsack
# ══════════════════════════════════════════════════════════════════════════════
def compute_greedy_integer(values, weights, capacity, max_qty):
    """
    Build a greedy solution for the integer knapsack.
    Pick items in order of best value/weight ratio, filling up to max_qty.
    """
    n = len(values)
    ratios = values / (weights.astype(float) + 1e-9)
    order = np.argsort(-ratios)  # best first

    qty = np.zeros(n, dtype=int)
    total_w = 0
    for i in order:
        while qty[i] < max_qty[i] and total_w + int(weights[i]) <= capacity:
            qty[i] += 1
            total_w += int(weights[i])

    return qty
