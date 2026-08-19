# knapsack_problem.py
"""
DEAP-compatible knapsack problem setup.

Reuses the data loader and repair logic from qiea.qieaKnapsack so that
both frameworks (custom QIEA and DEAP) use the *exact same* problem
instance and repair strategy — guaranteeing a fair comparison.
"""

import os
import numpy as np
from qiea.qieaKnapsack import load_knapsack_from_excel, repair_solution


def setup_knapsack(data_dir: str) -> dict:
    """
    Load the knapsack dataset and return a dict with
    weights, values, capacity, and n_items.

    Parameters
    ----------
    data_dir : str
        Path to the folder containing items.xlsx and info.xlsx

    Returns
    -------
    dict with keys: weights, values, capacity, n
    """
    inst = load_knapsack_from_excel(data_dir)
    return {
        "weights":  inst["weights"],
        "values":   inst["values"],
        "capacity": inst["capacity"],
        "n":        inst["n"],
    }


def evaluate_knapsack(individual, weights, values, capacity):
    """
    Evaluate a binary individual for the 0/1 knapsack problem.

    Steps:
      1. Repair infeasible solutions (greedy drop of lowest p/w items)
      2. Return total value as a *tuple* (DEAP requirement)

    Parameters
    ----------
    individual : list[int]
        Binary list, 1 = item selected
    weights, values : np.ndarray
    capacity : int

    Returns
    -------
    (fitness,) : tuple[int]
    """
    repaired = repair_solution(individual, weights, values, capacity)
    # Update individual in-place so DEAP stores the feasible version
    individual[:] = repaired

    arr = np.array(repaired, dtype=int)
    total_v = int((arr * values).sum())
    return (total_v,)
