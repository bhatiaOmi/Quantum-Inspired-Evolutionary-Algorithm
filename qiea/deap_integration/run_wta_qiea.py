# run_wta_qiea.py
"""
Integrated QIEA for the Weapon-Target Assignment (WTA) Problem.

Multi-qubit encoding: each weapon uses ceil(log2(m)) qubits to encode
its target assignment. All 5 quantum gates operate on the expanded
qubit array unchanged.

Includes Patvardhan-inspired improvements:
  1. Greedy solution as initial best
  2. Size reduction (fix converged qubits)
  3. Gate scheduler (H→√NOT→R→Z + X on stagnation)

Run:
  cd qieaProject
  set PYTHONPATH=.
  python -m qiea.deap_integration.run_wta_qiea --data qiea/data/wta/instances.txt
"""

import os
import copy
import json
import time
import math
import random
import argparse
import numpy as np

from deap import base, creator, tools

from qiea.wta_problem import (
    parse_instances_file,
    load_optimal_values,
    wta_fitness,
    wta_surviving_threat,
    compute_wta_encoding,
    encode_assignment,
    decode_assignment,
    greedy_wta,
    weight_based_theta_wta,
    local_search_wta,
)
from qiea.gate_scheduler import GateScheduler


# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime

# ── Hyperparameters ────────────────────────────────────────────────────────────
STAGNATION_RESET_THRESHOLD = 20
RESET_FRACTION             = 0.30
SIZE_REDUCTION_START       = 200
SIZE_REDUCTION_INTERVAL    = 100
FIX_THRESHOLD_HIGH         = 0.98
FIX_THRESHOLD_LOW          = 0.02
LOCAL_SEARCH_INTERVAL      = 50    # apply local search every N generations
LOCAL_SEARCH_TOP_K         = 5     # improve top K individuals


# ── Individual factory ─────────────────────────────────────────────────────────
def make_individual(inst_data, IndClass, base_theta):
    """Create one DEAP individual for WTA."""
    total_qubits = inst_data['total_qubits']
    perturbation = np.random.uniform(-0.15, 0.15, total_qubits)
    theta = np.clip(base_theta + perturbation, 0.05, np.pi/2 - 0.05)

    probs = np.sin(theta) ** 2
    bits = (np.random.rand(total_qubits) < probs).astype(int)

    # Decode to assignment
    assignment = decode_assignment(
        bits, inst_data['bits_per_weapon'],
        inst_data['qubit_ranges'], inst_data['m']
    )
    # Re-encode (to ensure consistency after modulo wrap)
    bits = encode_assignment(
        assignment, inst_data['bits_per_weapon'],
        inst_data['qubit_ranges'], total_qubits
    )

    ind = IndClass(bits.tolist())
    ind.theta = theta.copy()
    ind.assignment = assignment.copy()

    fit = wta_fitness(assignment, inst_data['values'], inst_data['prob_matrix'])
    ind.fitness.values = (fit,)
    return ind


# ── Helpers ────────────────────────────────────────────────────────────────────
def _collect_theta_matrix(population):
    return np.array([ind.theta for ind in population], dtype=float)

def _collect_bits_matrix(population):
    return np.array([list(ind) for ind in population], dtype=int)

def _scatter_theta_matrix(population, theta_matrix):
    for ind, row in zip(population, theta_matrix):
        ind.theta = row.copy()


# ══════════════════════════════════════════════════════════════════════════════
#  Single seed run
# ══════════════════════════════════════════════════════════════════════════════
def run_single_seed(seed, inst_data, pop_size=100, ngen=400, results_dir=None):
    """Run one Integrated QIEA experiment for WTA."""
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)

    total_qubits = inst_data['total_qubits']
    n_weapons = inst_data['n']
    m_targets = inst_data['m']

    # ── DEAP creator ─────────────────────────────────────────────────────
    if "FitnessMax" not in dir(creator):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if "WTAIndividual" not in dir(creator):
        creator.create("WTAIndividual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, tournsize=3)
    scheduler = GateScheduler()

    # ── Init theta ───────────────────────────────────────────────────────
    base_theta = weight_based_theta_wta(
        inst_data['prob_matrix'], inst_data['bits_per_weapon'],
        inst_data['qubit_ranges'], total_qubits
    )

    # ── Population ───────────────────────────────────────────────────────
    pop = [make_individual(inst_data, creator.WTAIndividual, base_theta)
           for _ in range(pop_size)]

    # ── Greedy initial best + local search improvement ────────────────
    greedy_assign = greedy_wta(inst_data['values'], inst_data['prob_matrix'])
    # Apply local search to greedy solution (memetic improvement)
    greedy_assign = local_search_wta(
        greedy_assign, inst_data['values'], inst_data['prob_matrix']
    )
    greedy_fit = wta_fitness(greedy_assign, inst_data['values'], inst_data['prob_matrix'])
    greedy_bits = encode_assignment(
        greedy_assign, inst_data['bits_per_weapon'],
        inst_data['qubit_ranges'], total_qubits
    )
    greedy_surv = wta_surviving_threat(
        greedy_assign, inst_data['values'], inst_data['prob_matrix']
    )

    pop_best = max(pop, key=lambda ind: ind.fitness.values[0])
    pop_best_fit = pop_best.fitness.values[0]

    if greedy_fit >= pop_best_fit:
        best_fitness = greedy_fit
        best_bits = greedy_bits.copy()
        best_assignment = greedy_assign.copy()
    else:
        best_fitness = pop_best_fit
        best_bits = np.array(pop_best, dtype=int)
        best_assignment = pop_best.assignment.copy()

    # ── Size reduction tracking ──────────────────────────────────────────
    fixed_mask = np.zeros(total_qubits, dtype=bool)
    fixed_values = np.zeros(total_qubits, dtype=int)
    n_fixed = 0

    stagnation_count = 0
    history = []

    start = time.time()

    # ── Generational loop ────────────────────────────────────────────────
    for gen in range(ngen):

        # STEP 1: Tournament selection
        selected = toolbox.select(pop, pop_size)
        offspring = [copy.deepcopy(ind) for ind in selected]

        # STEP 2: Hadamard diversity reset
        if (stagnation_count > 0
                and stagnation_count % STAGNATION_RESET_THRESHOLD == 0):
            fitnesses_now = [ind.fitness.values[0] for ind in offspring]
            sorted_idx = sorted(range(pop_size), key=lambda i: fitnesses_now[i])
            n_reset = int(pop_size * RESET_FRACTION)
            for idx in sorted_idx[:n_reset]:
                new_theta = base_theta.copy()
                new_theta[fixed_mask] = offspring[idx].theta[fixed_mask]
                offspring[idx].theta = new_theta

        # STEP 3: Gate scheduler
        pop_stats = {"stagnation_count": stagnation_count,
                     "best_fitness": int(best_fitness)}
        gate, gate_info = scheduler.get_gate_for_generation(gen, ngen, pop_stats)

        # STEP 4: Build matrices
        theta_matrix = _collect_theta_matrix(offspring)
        bits_matrix = _collect_bits_matrix(offspring)

        # STEP 5: Gate update
        try:
            updated_thetas = gate.batch_update(theta_matrix, bits_matrix, best_bits)
        except TypeError:
            updated_thetas = gate.batch_update(theta_matrix)

        if n_fixed > 0:
            updated_thetas[:, fixed_mask] = theta_matrix[:, fixed_mask]

        _scatter_theta_matrix(offspring, updated_thetas)

        # STEP 6: Measure → Decode → Evaluate
        for ind in offspring:
            probs = np.sin(ind.theta) ** 2
            new_bits = (np.random.rand(total_qubits) < probs).astype(int)

            if n_fixed > 0:
                new_bits[fixed_mask] = fixed_values[fixed_mask]

            assignment = decode_assignment(
                new_bits, inst_data['bits_per_weapon'],
                inst_data['qubit_ranges'], m_targets
            )
            repaired_bits = encode_assignment(
                assignment, inst_data['bits_per_weapon'],
                inst_data['qubit_ranges'], total_qubits
            )

            ind[:] = repaired_bits.tolist()
            ind.assignment = assignment.copy()
            fit = wta_fitness(assignment, inst_data['values'], inst_data['prob_matrix'])
            ind.fitness.values = (fit,)

        # STEP 7: Size reduction
        if (gen >= SIZE_REDUCTION_START
                and gen % SIZE_REDUCTION_INTERVAL == 0
                and n_fixed < total_qubits * 0.4):
            bits_mat = _collect_bits_matrix(offspring)
            freq = bits_mat.mean(axis=0)
            candidates_1 = np.where((freq >= FIX_THRESHOLD_HIGH) & (~fixed_mask))[0]
            candidates_0 = np.where((freq <= FIX_THRESHOLD_LOW) & (~fixed_mask))[0]
            for idx in candidates_1:
                fixed_mask[idx] = True
                fixed_values[idx] = 1
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.98))
            for idx in candidates_0:
                fixed_mask[idx] = True
                fixed_values[idx] = 0
                for ind in offspring:
                    ind.theta[idx] = math.asin(math.sqrt(0.02))
            n_fixed = int(fixed_mask.sum())

        # STEP 8: Local search on top individuals (memetic step)
        if gen > 0 and gen % LOCAL_SEARCH_INTERVAL == 0:
            sorted_pop = sorted(offspring, key=lambda ind: ind.fitness.values[0], reverse=True)
            for k in range(min(LOCAL_SEARCH_TOP_K, len(sorted_pop))):
                ind = sorted_pop[k]
                improved_assign = local_search_wta(
                    ind.assignment, inst_data['values'], inst_data['prob_matrix'],
                    max_passes=1
                )
                improved_fit = wta_fitness(improved_assign, inst_data['values'], inst_data['prob_matrix'])
                if improved_fit > ind.fitness.values[0]:
                    improved_bits = encode_assignment(
                        improved_assign, inst_data['bits_per_weapon'],
                        inst_data['qubit_ranges'], total_qubits
                    )
                    ind[:] = improved_bits.tolist()
                    ind.assignment = improved_assign.copy()
                    ind.fitness.values = (improved_fit,)

        # STEP 9: Elitism + tracking
        pop[:] = offspring
        gen_best = max(pop, key=lambda ind: ind.fitness.values[0])
        gen_best_fit = gen_best.fitness.values[0]

        if gen_best_fit > best_fitness:
            best_fitness = gen_best_fit
            best_bits = np.array(gen_best, dtype=int)
            best_assignment = gen_best.assignment.copy()
            stagnation_count = 0
        else:
            stagnation_count += 1
            worst = min(pop, key=lambda ind: ind.fitness.values[0])
            worst[:] = best_bits.tolist()
            worst.fitness.values = (best_fitness,)
            worst.assignment = best_assignment.copy()
            worst.theta = np.where(
                best_bits == 1,
                math.asin(math.sqrt(0.9)),
                math.asin(math.sqrt(0.1))
            )

        history.append(float(best_fitness))

    elapsed = time.time() - start

    # Compute surviving threat for the best solution
    best_surviving = wta_surviving_threat(
        best_assignment, inst_data['values'], inst_data['prob_matrix']
    )

    return {
        "method": "Integrated_QIEA_WTA",
        "seed": seed,
        "best_destroyed": round(best_fitness, 4),
        "surviving_threat": round(best_surviving, 4),
        "best_assignment": best_assignment.tolist(),
        "history": [round(h, 4) for h in history],
        "time_s": round(elapsed, 4),
        "pop_size": pop_size,
        "generations": ngen,
        "items_fixed": int(n_fixed),
        "total_qubits": total_qubits,
        "greedy_surviving": round(greedy_surv, 4),
    }


# ── Standard GA for WTA ───────────────────────────────────────────────────────
def run_standard_ga_wta(seed, inst_data, pop_size=100, ngen=400, results_dir=None):
    """
    Standard GA (no quantum gates) for WTA comparison.
    Uses integer encoding: each gene = target index.
    Mutation: uniform random target reassignment.
    Crossover: uniform crossover.
    """
    random.seed(seed)
    np.random.seed(seed)

    n = inst_data['n']
    m = inst_data['m']

    # Population: each individual = list of target indices
    pop = []
    for _ in range(pop_size):
        assignment = np.random.randint(0, m, n)
        fit = wta_fitness(assignment, inst_data['values'], inst_data['prob_matrix'])
        pop.append({'assignment': assignment, 'fitness': fit})

    # Greedy seed + local search
    greedy_assign = greedy_wta(inst_data['values'], inst_data['prob_matrix'])
    greedy_assign = local_search_wta(greedy_assign, inst_data['values'], inst_data['prob_matrix'])
    greedy_fit = wta_fitness(greedy_assign, inst_data['values'], inst_data['prob_matrix'])
    pop[0] = {'assignment': greedy_assign.copy(), 'fitness': greedy_fit}

    best = max(pop, key=lambda x: x['fitness'])
    best_fitness = best['fitness']
    best_assignment = best['assignment'].copy()

    history = []
    start = time.time()

    for gen in range(ngen):
        # Tournament selection
        new_pop = []
        for _ in range(pop_size):
            candidates = random.sample(pop, 3)
            winner = max(candidates, key=lambda x: x['fitness'])
            new_pop.append({'assignment': winner['assignment'].copy(),
                            'fitness': winner['fitness']})

        # Mutation (10% of genes) + local search on best
        for idx_ind, ind in enumerate(new_pop):
            mutated = False
            for i in range(n):
                if random.random() < 0.1:
                    ind['assignment'][i] = random.randint(0, m - 1)
                    mutated = True
            if mutated:
                ind['fitness'] = wta_fitness(
                    ind['assignment'], inst_data['values'], inst_data['prob_matrix']
                )

        # Local search on top 3 individuals every 50 gens
        if gen > 0 and gen % 50 == 0:
            sorted_pop = sorted(new_pop, key=lambda x: x['fitness'], reverse=True)
            for k in range(min(3, len(sorted_pop))):
                improved = local_search_wta(
                    sorted_pop[k]['assignment'], inst_data['values'],
                    inst_data['prob_matrix'], max_passes=1
                )
                sorted_pop[k]['assignment'] = improved
                sorted_pop[k]['fitness'] = wta_fitness(
                    improved, inst_data['values'], inst_data['prob_matrix']
                )

        # Elitism
        gen_best = max(new_pop, key=lambda x: x['fitness'])
        if gen_best['fitness'] > best_fitness:
            best_fitness = gen_best['fitness']
            best_assignment = gen_best['assignment'].copy()

        # Inject best
        worst_idx = min(range(pop_size), key=lambda i: new_pop[i]['fitness'])
        new_pop[worst_idx] = {'assignment': best_assignment.copy(),
                              'fitness': best_fitness}
        pop = new_pop
        history.append(float(best_fitness))

    elapsed = time.time() - start
    best_surviving = wta_surviving_threat(
        best_assignment, inst_data['values'], inst_data['prob_matrix']
    )

    return {
        "method": "StandardGA_WTA",
        "seed": seed,
        "best_destroyed": round(best_fitness, 4),
        "surviving_threat": round(best_surviving, 4),
        "best_assignment": best_assignment.tolist(),
        "time_s": round(elapsed, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Main — run all instances
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="WTA QIEA Comparison")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to instances.txt")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--ngen", type=int, default=400)
    parser.add_argument("--pop", type=int, default=100)
    parser.add_argument("--instances", type=str, default="all",
                        help="Comma-separated instance IDs or 'all'")
    args = parser.parse_args()

    data_path = os.path.join(ROOT, args.data)
    instances = parse_instances_file(data_path)
    optimals = load_optimal_values()

    results_dir = os.path.join(ROOT, "result", "wta")
    os.makedirs(results_dir, exist_ok=True)

    # Filter instances
    if args.instances != "all":
        selected_ids = [int(x) for x in args.instances.split(",")]
        instances = [inst for inst in instances if inst['instance_id'] in selected_ids]

    print("=" * 90)
    print("  WTA Benchmark — Integrated QIEA vs Standard GA")
    print("  Pop=%d  Gen=%d  Seeds=%d" % (args.pop, args.ngen, args.seeds))
    print("=" * 90)

    all_summary = []

    for inst in instances:
        inst_id = inst['instance_id']
        n, m = inst['n'], inst['m']
        optimal_surv = optimals.get(inst_id, None)

        # Compute encoding
        bpw, total_q, q_ranges = compute_wta_encoding(n, m)
        inst_data = {
            'n': n, 'm': m,
            'values': inst['values'],
            'prob_matrix': inst['prob_matrix'],
            'bits_per_weapon': bpw,
            'total_qubits': total_q,
            'qubit_ranges': q_ranges,
        }

        print("\n  Instance %d: n=%d weapons, m=%d targets, %d qubits" %
              (inst_id, n, m, total_q))
        if optimal_surv:
            print("  Jullstrom optimal surviving threat: %.4f" % optimal_surv)

        # Run both methods
        for method_name, run_fn in [
            ("StandardGA", lambda s: run_standard_ga_wta(s, inst_data, args.pop, args.ngen)),
            ("IntegratedQIEA", lambda s: run_single_seed(s, inst_data, args.pop, args.ngen)),
        ]:
            survivals = []
            times = []
            for seed in range(1, args.seeds + 1):
                res = run_fn(seed)
                survivals.append(res['surviving_threat'])
                times.append(res['time_s'])

            mean_surv = np.mean(survivals)
            best_surv = min(survivals)  # lower is better
            std_surv = np.std(survivals)
            mean_t = np.mean(times)

            gap = ""
            if optimal_surv:
                gap_pct = (best_surv - optimal_surv) / optimal_surv * 100
                gap = "%.2f%%" % gap_pct

            print("    %-18s  Best: %10.4f  Mean: %10.4f  Std: %8.4f  Gap: %s  Time: %.2fs" %
                  (method_name, best_surv, mean_surv, std_surv, gap or "N/A", mean_t))

            all_summary.append({
                'instance': inst_id, 'n': n, 'm': m,
                'method': method_name,
                'best_surviving': round(best_surv, 4),
                'mean_surviving': round(mean_surv, 4),
                'std_surviving': round(std_surv, 4),
                'gap_pct': gap,
                'optimal': optimal_surv,
                'mean_time': round(mean_t, 2),
            })

    # Save summary
    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(results_dir, "wta_summary_%s.json" % now_str)
    with open(summary_path, "w") as f:
        json.dump(all_summary, f, indent=2)

    print("\n" + "=" * 90)
    print("  Results saved: %s" % summary_path)
    print("=" * 90)


if __name__ == "__main__":
    main()
