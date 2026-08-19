"""
qkp_problem.py

DEAP integration module for the Quadratic Knapsack Problem (QKP).
Mirrors knapsack_problem.py but handles quadratic profit evaluation.
"""

import os
import numpy as np
from deap import base, creator, tools

from qiea.qieaKnapsack import load_knapsack_from_excel, repair_solution
from qiea.qieaQuadraticKnapsack import load_qkp_data, quadratic_fitness


def setup_qkp_problem(config):
    """
    Create a DEAP toolbox for the QKP.

    Parameters
    ----------
    config : dict
        Must contain problem.data_dir pointing to a directory with
        items.xlsx, info.xlsx, and q_matrix.npy.

    Returns
    -------
    toolbox : deap.base.Toolbox
    inst    : dict  (weights, values, capacity, n, q_matrix)
    """
    pcfg = config.get("problem", {})
    data_dir = pcfg.get("data_dir")
    if not data_dir:
        raise ValueError("config['problem']['data_dir'] is required")

    inst = load_qkp_data(data_dir)
    weights  = inst["weights"]
    profits  = inst["values"]
    capacity = inst["capacity"]
    n        = inst["n"]
    q_matrix = inst["q_matrix"]

    # DEAP types
    try:
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
    except Exception:
        pass

    toolbox = base.Toolbox()
    import random
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat,
                     creator.Individual, toolbox.attr_bool, n=n)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def eval_qkp(individual):
        repaired = repair_solution(individual, weights, profits, capacity)
        individual[:] = repaired
        f = quadratic_fitness(repaired, profits, q_matrix, weights, capacity)
        return (f,)

    toolbox.register("evaluate", eval_qkp)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit,
                     indpb=pcfg.get("mut_prob", 0.02))

    return toolbox, inst
