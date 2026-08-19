# DEAP Integration for Quantum-Inspired Evolutionary Algorithm (QIEA)

This folder contains the integration of modular quantum gates into the DEAP framework for the 0/1 Knapsack problem.

## 🛠 Installation

Run the following commands in your terminal to install the necessary libraries:

```bash
pip install -r requirements.txt
```

## 📂 File Explanations

1. **`run_standard_ga.py`**: 
   - **Logic**: Baseline DEAP Genetic Algorithm. Uses Tournament Selection, Crossover, and Bit-Flip Mutation. 
   - **Role**: Scientific control for comparison.

2. **`run_qiea_deap.py`**:
   - **Logic**: Pure QIEA using DEAP data structures. Uses your **Quantum Gates** to update the population. 
   - **Role**: Shows how your original QIEA performs inside an industry-standard framework. **No Crossover.**

3. **`run_hybrid_ga.py`**:
   - **Logic**: GA Selection (Tournament) + Quantum Discovery. Clones the best individuals but uses **Quantum Gates** instead of Mutation to evolve them.
   - **Role**: Best of both worlds—uses GA pressure with Quantum exploration.

4. **`run_full_comparison.py`**:
   - **Logic**: Automates running all three methods for multiple seeds.
   - **Role**: Generates the final `deap_comparison_summary.xlsx` report.

## 🚀 How to Run Manually

From the `qProject` root directory, set your Python path and run:

### Run Comparison (recommended)
```bash
set PYTHONPATH=.
python -m qiea.deap_integration.run_full_comparison --seeds 30 --ngen 300
```

### Run Individual Scripts
```bash
# Standard GA
python -m qiea.deap_integration.run_standard_ga --seeds 30

# Pure QIEA in DEAP
python -m qiea.deap_integration.run_qiea_deap --seeds 30

# Hybrid GA
python -m qiea.deap_integration.run_hybrid_ga --seeds 30
```

*Note: Use `--pop 100` if you want to test larger population sizes.*
