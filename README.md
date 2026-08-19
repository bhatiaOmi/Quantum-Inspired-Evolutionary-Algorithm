# Quantum-Inspired Evolutionary Algorithm (QIEA) Benchmarking Framework

This repository implements a high-performance, vectorized **Quantum-Inspired Evolutionary Algorithm (QIEA)** framework for solving combinatorial optimization problems. It is designed to evaluate individual quantum gate dynamics, test adaptive scheduling policies, and compare performance against classical Genetic Algorithms (GAs) using the DEAP library.

---

##  Key Features

*   **Diverse Optimization Problems**:
    *   **0/1 Knapsack Problem (KP)**: Classic binary knapsack solved using single-qubit representation and greedy repair.
    *   **Quadratic Knapsack Problem (QKP)**: Evaluates quadratic profit matrices representing item-pair interactions.
    *   **Integer (Bounded) Knapsack Problem (BKP)**: Implements multi-qubit binary encoding to represent discrete quantities per item.
    *   **Weapon-Target Assignment (WTA) Problem**: Solves multi-choice allocations (matching $n$ weapons to $m$ targets) with modulo decoding and a **Memetic Local Search** heuristic to mitigate Hamming Cliffs.
*   **Vectorized Quantum Gates**: Features 5 quantum operators built using NumPy for execution speed:
    *   *Rotation Gate ($R$)*: Exploitation; drives convergence toward the best-known solution.
    *   *Hadamard Gate ($H$)*: Exploration; resets qubits to a 50/50 superposition.
    *   *Pauli-X Gate ($X$)*: Mutation; flips probability angles to escape local stagnation.
    *   *Pauli-Z Gate ($Z$)*: Preservation; stabilizes probability vectors.
    *   *Square-Root NOT Gate ($\sqrt{\text{NOT}}$)*: Partial mutation; shifts states gently.
*   **Adaptive Gate Scheduling**: A multi-stage scheduler that transitions from exploration to exploitation and stability based on stagnation feedback.
*   **DEAP Integration**: Provides clean, side-by-side scientific comparisons between:
    1.  *Standard Genetic Algorithm (GA)* (Tournament selection + crossover + bit-flip mutation).
    2.  *Pure QIEA* (Quantum gate updates, no crossover).
    3.  *Hybrid QIEA-GA* (Combines GA selection/crossover pressure with Quantum gate search).

---

## Repository Structure

```text
MajorProject2026/
├── ga/                        # Classical Genetic Algorithm implementations
│   ├── gaKnapsack.py
│   └── gaQuadraticKnapsack.py
├── qiea/                      # Core Quantum-Inspired Evolutionary Algorithm engine
│   ├── data/                  # Input datasets (.xlsx, .txt, .npy matrices)
│   ├── deap_integration/      # Comparative tests inside the DEAP framework
│   │   ├── knapsack_problem.py
│   │   ├── qkp_problem.py
│   │   ├── quantum_operators.py
│   │   ├── run_full_comparison.py
│   │   ├── run_hybrid_ga.py
│   │   ├── run_integrated_integer.py
│   │   ├── run_integrated_qiea.py
│   │   ├── run_qiea_deap.py
│   │   ├── run_standard_ga.py
│   │   └── run_wta_qiea.py
│   ├── qiea_binary/           # Quantum gates and Phase 1/2 orchestrator
│   │   ├── evaluateGates.py
│   │   ├── hGate.py
│   │   ├── rGate.py
│   │   ├── sqrtNotGate.py
│   │   ├── xGate.py
│   │   └── zGate.py
│   ├── config.json            # Problem and algorithm hyperparameters
│   ├── convert_qkp.py         # Utility to process QKP matrix data
│   ├── gate_scheduler.py      # Adaptive Gate Scheduling controller
│   ├── qieaIntegerKnapsack.py # Multi-qubit integer knapsack solver
│   ├── qieaKnapsack.py        # Core 0/1 binary knapsack QIEA
│   ├── qieaQuadraticKnapsack.py
│   └── wta_problem.py         # Weapon-Target Assignment logic and local search
├── result/                    # Location where benchmark reports are generated
├── scratch/                   # Auxiliary metrics and validation scripts
│   ├── compute_metrics.py
│   └── run_integrated_benchmark.py
├── .gitignore                 # GitHub ignore rules (ignores dynamic results)
├── README.md                  # Project documentation (this file)
└── requirements.txt           # Python library dependencies
```

---

## 🛠 Setup & Installation

### Prerequisite
Make sure you have **Python 3.8+** installed.

### 1. Set Up a Virtual Environment (Recommended)
Create and activate a virtual environment to isolate project dependencies:

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## How to Run Benchmarks

Ensure your command line working directory is the **repository root folder (`MajorProject2026/`)**.

### Running Phase 1 & Phase 2 Benchmarks (Core QIEA)

*   **Run Everything (Phase 1 & Phase 2)**:
    Runs all 5 gates in Phase 1 and the GateScheduler in Phase 2 on the 500-item standard dataset across 30 random seeds:
    ```bash
    python -m qiea.qiea_binary.evaluateGates --phase 3
    ```
*   **Run Phase 1 Only** (Isolated Gates comparison):
    ```bash
    python -m qiea.qiea_binary.evaluateGates --phase 1
    ```
*   **Run Phase 2 Only** (Adaptive Gate Scheduler):
    ```bash
    python -m qiea.qiea_binary.evaluateGates --phase 2
    ```

*Note: You can override the configuration by passing `--config qiea/config.json`.*

### Running the DEAP Framework Comparisons

To run comparative benchmarks between **Standard GA**, **Pure QIEA in DEAP**, and **Hybrid GA-QIEA**:

*   **Run Full Multi-Seed Comparison**:
    ```bash
    python -m qiea.deap_integration.run_full_comparison --seeds 30 --ngen 300
    ```
*   **Run Standard GA Control Only**:
    ```bash
    python -m qiea.deap_integration.run_standard_ga --seeds 30
    ```
*   **Run Pure QIEA inside DEAP Only**:
    ```bash
    python -m qiea.deap_integration.run_qiea_deap --seeds 30
    ```
*   **Run Hybrid GA-QIEA Only**:
    ```bash
    python -m qiea.deap_integration.run_hybrid_ga --seeds 30
    ```

Outputs will be saved dynamically to the `result/` folder as summary `.xlsx` spreadsheets and formatted `.txt` reports, keeping the repository clean of intermediate logs.
