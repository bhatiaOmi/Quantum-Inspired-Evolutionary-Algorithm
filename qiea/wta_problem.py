# wta_problem.py
"""
Weapon-Target Assignment (WTA) Problem support for QIEA.

Problem:
  n weapons, m targets.
  Each weapon i assigned to exactly one target j.
  Kill probability p_ij for weapon i against target j.
  Target j has value v_j.

  Survival probability of target j:
    q_j = Product(1 - p_ij) for all weapons i assigned to j

  Objective: MINIMIZE total surviving threat = Sum(v_j * q_j)
  Equivalently: MAXIMIZE destroyed threat = Sum(v_j) - Sum(v_j * q_j)
                                           = Sum(v_j * (1 - q_j))

Multi-Qubit Encoding:
  Each weapon uses ceil(log2(m)) qubits to encode its target assignment.
  Total qubits = n * bits_per_weapon
  Decoded value >= m is wrapped via modulo.

Dataset: Jullstrom (2007) WTA benchmark — 15 instances.
"""

import os
import re
import math
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Parse instances.txt (Jullstrom format)
# ══════════════════════════════════════════════════════════════════════════════
def parse_instances_file(filepath):
    """
    Parse a WTA instances file containing multiple instances.

    Expected format for each instance:
      INSTANCE K: n=X, m=Y
      V_j Values: [v1, v2, ...]
      P_ij Matrix:
      [[p11, p12, ...],
       [p21, p22, ...],
       ...]

    Returns: list of dicts, each with keys:
      'instance_id', 'n' (weapons), 'm' (targets),
      'values' (1D array of length m), 'prob_matrix' (2D array n x m)
    """
    with open(filepath, 'r') as f:
        content = f.read()

    instances = []
    # Split by instance headers
    parts = re.split(r'INSTANCE\s+(\d+):', content)
    # parts[0] is before first instance, then alternating: id, data, id, data...

    for i in range(1, len(parts), 2):
        inst_id = int(parts[i])
        data = parts[i + 1]

        # Extract n, m
        nm_match = re.search(r'n\s*=\s*(\d+)\s*,\s*m\s*=\s*(\d+)', data)
        n = int(nm_match.group(1))
        m = int(nm_match.group(2))

        # Extract V_j values
        vj_match = re.search(r'V_j\s+Values:\s*\[([\d\s.,]+)\]', data)
        values_str = vj_match.group(1)
        values = np.array([float(x.strip()) for x in values_str.split(',')
                           if x.strip()])

        # Extract P_ij matrix — find all numbers after "P_ij Matrix:"
        pij_start = data.index('P_ij Matrix:') + len('P_ij Matrix:')
        pij_data = data[pij_start:]

        # Extract all floating point numbers
        all_nums = re.findall(r'[\d]+\.[\d]+', pij_data)
        prob_values = [float(x) for x in all_nums]

        # Reshape into n x m
        expected = n * m
        prob_matrix = np.array(prob_values[:expected]).reshape(n, m)

        instances.append({
            'instance_id': inst_id,
            'n': n,
            'm': m,
            'values': values,
            'prob_matrix': prob_matrix,
        })

    return instances


def load_optimal_values():
    """Known Jullstrom optimal values for all 15 instances."""
    return {
        1: 11.3873,
        2: 146.6438,
        3: 1076.29,
        4: 17.0252,
        5: 278.1069,
        6: 2165.557,
        7: 28.2826,
        8: 531.9459,
        9: 4279.379,
        10: 31.8486,
        11: 628.8812,
        12: 5073.815,
        13: 68.4782,
        14: 1222.197,
        15: 9883.5,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Fitness Function
# ══════════════════════════════════════════════════════════════════════════════
def wta_surviving_threat(assignment, values, prob_matrix):
    """
    Compute the total SURVIVING threat given a weapon-target assignment.

    assignment: array of length n, assignment[i] = target index for weapon i
    values:     array of length m, target values
    prob_matrix: n x m array, kill probabilities

    Returns: float, total surviving threat (lower is better)
    """
    n = len(assignment)
    m = len(values)

    # For each target, compute survival probability
    survival = np.ones(m, dtype=float)
    for i in range(n):
        j = int(assignment[i])
        if 0 <= j < m:
            survival[j] *= (1.0 - prob_matrix[i, j])

    # Total surviving threat
    return float(np.dot(values, survival))


def wta_fitness(assignment, values, prob_matrix):
    """
    Compute fitness for maximization: destroyed threat.

    fitness = total_value - surviving_threat
            = Sum(v_j * (1 - q_j))

    Higher is better (more threat destroyed).
    """
    total_value = float(values.sum())
    surviving = wta_surviving_threat(assignment, values, prob_matrix)
    return total_value - surviving


# ══════════════════════════════════════════════════════════════════════════════
#  Encoding / Decoding (Multi-Qubit for target assignment)
# ══════════════════════════════════════════════════════════════════════════════
def compute_wta_encoding(n, m):
    """
    Compute encoding parameters for WTA.

    Each weapon needs ceil(log2(m)) bits to encode its target.
    Returns: bits_per_weapon, total_qubits, qubit_ranges
    """
    bits_per_weapon = max(1, math.ceil(math.log2(m))) if m > 1 else 1
    total_qubits = n * bits_per_weapon
    qubit_ranges = []
    for i in range(n):
        start = i * bits_per_weapon
        end = start + bits_per_weapon
        qubit_ranges.append((start, end))
    return bits_per_weapon, total_qubits, qubit_ranges


def encode_assignment(assignment, bits_per_weapon, qubit_ranges, total_qubits):
    """
    Encode a target assignment vector into a flat binary qubit vector.

    assignment[i] = target index for weapon i (0 to m-1)
    Returns: binary array of length total_qubits
    """
    binary = np.zeros(total_qubits, dtype=int)
    for i, target in enumerate(assignment):
        start, end = qubit_ranges[i]
        val = int(target)
        for b in range(bits_per_weapon):
            binary[end - 1 - b] = (val >> b) & 1
    return binary


def decode_assignment(binary_vector, bits_per_weapon, qubit_ranges, m):
    """
    Decode a flat binary qubit vector into target assignments.
    Values >= m are wrapped via modulo.

    Returns: assignment array of length n
    """
    n = len(qubit_ranges)
    assignment = np.zeros(n, dtype=int)
    for i in range(n):
        start, end = qubit_ranges[i]
        val = 0
        for b in range(bits_per_weapon):
            val += int(binary_vector[end - 1 - b]) << b
        assignment[i] = val % m  # wrap invalid values
    return assignment


# ══════════════════════════════════════════════════════════════════════════════
#  Greedy Solution for WTA
# ══════════════════════════════════════════════════════════════════════════════
def greedy_wta(values, prob_matrix):
    """
    Build a greedy WTA solution.

    Strategy: For each weapon (in order), assign it to the target where it
    causes the maximum REDUCTION in surviving threat, considering current
    survival probabilities.
    """
    n, m = prob_matrix.shape
    assignment = np.zeros(n, dtype=int)
    survival = np.ones(m, dtype=float)  # current survival probability per target

    for i in range(n):
        best_target = 0
        best_reduction = -1.0

        for j in range(m):
            # Reduction in surviving threat if weapon i assigned to target j
            current_surv_j = survival[j]
            new_surv_j = current_surv_j * (1.0 - prob_matrix[i, j])
            reduction = values[j] * (current_surv_j - new_surv_j)

            if reduction > best_reduction:
                best_reduction = reduction
                best_target = j

        assignment[i] = best_target
        survival[best_target] *= (1.0 - prob_matrix[i, best_target])

    return assignment


# ══════════════════════════════════════════════════════════════════════════════
#  Local Search for WTA (Memetic improvement)
# ══════════════════════════════════════════════════════════════════════════════
def local_search_wta(assignment, values, prob_matrix, max_passes=2):
    """
    Improve a WTA solution via single-weapon reassignment local search.

    For each weapon, try reassigning it to every other target.
    Keep the reassignment that gives the largest reduction in surviving threat.
    Repeat for max_passes or until no improvement found.

    This is the memetic component that bridges the Hamming cliff gap
    in multi-qubit binary encoding (Rothlauf, 2006).

    Parameters:
        assignment:  array of length n, current weapon-target assignments
        values:      array of length m, target values
        prob_matrix: n x m, kill probabilities
        max_passes:  max number of full sweeps over all weapons

    Returns:
        improved assignment (copy)
    """
    n, m = prob_matrix.shape
    assignment = assignment.copy()

    # Precompute survival probabilities per target
    survival = np.ones(m, dtype=float)
    for i in range(n):
        j = int(assignment[i])
        survival[j] *= (1.0 - prob_matrix[i, j])

    current_threat = float(np.dot(values, survival))

    for _pass in range(max_passes):
        improved = False

        for i in range(n):
            old_target = int(assignment[i])

            # Remove weapon i from its current target
            if prob_matrix[i, old_target] < 1.0:
                survival[old_target] /= (1.0 - prob_matrix[i, old_target])
            else:
                survival[old_target] = 1.0  # edge case

            # Try assigning weapon i to each target, pick the best
            best_target = old_target
            best_new_threat = current_threat

            for j in range(m):
                test_survival = survival.copy()
                test_survival[j] *= (1.0 - prob_matrix[i, j])
                new_threat = float(np.dot(values, test_survival))

                if new_threat < best_new_threat:
                    best_new_threat = new_threat
                    best_target = j

            # Assign weapon i to best target
            assignment[i] = best_target
            survival[best_target] *= (1.0 - prob_matrix[i, best_target])
            current_threat = best_new_threat

            if best_target != old_target:
                improved = True

        if not improved:
            break

    return assignment


# ══════════════════════════════════════════════════════════════════════════════
#  Weight-based theta initialization for WTA
# ══════════════════════════════════════════════════════════════════════════════
def weight_based_theta_wta(prob_matrix, bits_per_weapon, qubit_ranges, total_qubits):
    """
    Initialize qubit angles for WTA based on average kill probabilities.

    Weapons with high average kill probability → more likely to be useful →
    bias qubits slightly toward the greedy assignment.
    Start with uniform π/4 (since we don't have weight-based heuristic like KP).
    """
    # For WTA, there's no simple weight-based init like knapsack.
    # We use π/4 (uniform) with slight randomization.
    theta = np.full(total_qubits, np.pi / 4, dtype=float)
    return theta
