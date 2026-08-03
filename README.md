# Genetic Algorithm Optimization — Employee-to-Department Allocation

A custom, from-scratch **Genetic Algorithm (GA)** implementation for solving a multi-objective staff allocation problem: assigning 80 employees across 50 service departments to jointly minimise average client waiting time and worst-case (maximum) waiting time.

Built for a Soft Computing assessment at the University of Canberra. Two independent multi-objective strategies are implemented and compared.

## Problem Statement

> A company has 80 employees and 50 departments. Each department receives job requests from clients. We need to find the optimal assignment of employees to departments that:
> 1. Minimises the **average** time a client waits before their job is finished (system-wide efficiency), and
> 2. Minimises the **maximum** time any client might wait (worst-case client experience / fairness).

Because these two objectives conflict — concentrating staff to shrink the average can starve smaller departments and blow out the worst case — this is a genuine **multi-objective optimisation** problem, evaluated against a stochastic queueing simulator (`service_simulator`).

## Methods

Two GA variants were implemented, each combining the objectives differently:

| Notebook | Strategy | How it scalarises the objectives |
|---|---|---|
| `Soft Computing A3 - GA1.ipynb` | **Weighted-Sum** | `F = w_mean · mean_wait + w_max · max_wait + penalty`, with weights (0.35–0.4 mean, 0.6–0.65 max) tuned to prioritise fairness over raw throughput |
| `Soft Computing A3 - GA2.ipynb` | **ε-Constraint** | Minimises average wait time subject to a hard constraint `max_wait ≤ ε`, with a scaled penalty for violations; swept across multiple ε values to trace an approximate Pareto front |

Both share a common GA skeleton:

- **Representation:** integer chromosome of length 50 (employees per department), constrained to sum to 80 with a minimum of 1 per department
- **Selection:** binary tournament selection
- **Crossover:** uniform crossover (per-gene swap, p=0.9) in GA2; GA1 alternates uniform and blend (arithmetic) crossover across generations
- **Mutation:** adaptive "shift mutation" — moves 1–3 employees between departments, with mutation probability annealed up when the population stagnates and down when it's improving
- **Repair:** an explicit repair operator restores feasibility (sum = 80, min = 1 per department) after crossover/mutation
- **Elitism:** top-k individuals carried forward unchanged each generation
- **Evaluation:** each chromosome is run through `service_simulator` multiple times (10–15 runs) and averaged, since the simulator is stochastic

## Repository Structure

```
.
├── Soft Computing A3 - GA1.ipynb   # Weighted-sum GA
├── Soft Computing A3 - GA2.ipynb   # ε-constraint GA + Pareto sweep
└── service_simulator.pyc           # Provided (compiled) queueing simulator
```

## Getting Started

Both notebooks were originally developed in Google Colab (they include a Colab file-upload cell for `service_simulator.pyc`). To run locally:

1. Place `service_simulator.pyc` in the same directory as the notebooks (or comment out the Colab upload cell).
2. Install dependencies: `numpy`, `pandas`, `matplotlib`.
3. Run all cells top to bottom.

> **Note:** `service_simulator.pyc` is a compiled, undocumented binary provided as part of the original assessment — its internal logic isn't visible from this repo as-is. See Future Improvements below.

## Results

Each notebook prints the best employee assignment found, along with mean and max waiting times, and plots:
- Fitness convergence over generations (GA1: dual-axis mean/max plot + smoothed fitness curve; GA2: best-fitness convergence)
- GA2 additionally sweeps ε across several values and plots the resulting (average, max) pairs as an approximate Pareto front

## Known Limitations (current state)

- Relies on a compiled `.pyc` simulator with no visible source — not reproducible or auditable by others
- Logic lives entirely in notebooks rather than a reusable Python package
- No automated tests, dependency pinning, or CI
- Both methods are scalarization approaches (reduce 2 objectives → 1); neither computes a true Pareto-optimal set directly
- Single-seed runs — no variance/statistical analysis across multiple random seeds

## Future Improvements

- [ ] Replace `service_simulator.pyc` with an open, documented simulator implementation (or ship its source if permitted) so the project is fully reproducible
- [ ] Refactor shared GA logic (chromosome, crossover, mutation, repair) out of the notebooks into a proper `src/` package, with notebooks as thin experiment runners
- [ ] Add a true Pareto-based multi-objective method (e.g. **NSGA-II** via `pymoo` or a hand-rolled implementation) and plot all three methods' fronts together for direct comparison
- [ ] Run each method across multiple seeds and report variance (box plots / hypervolume) rather than single-run results
- [ ] Add unit tests for `repair_chromosome`, crossover, and mutation invariants (feasibility: sum = 80, min ≥ 1), plus a CI workflow
- [ ] Add `requirements.txt` / `pyproject.toml` and a `LICENSE`
- [ ] Extend the framework to a second problem domain (e.g. multi-objective path/task planning) to demonstrate the GA machinery generalises beyond this specific assignment
- [ ] Write up a short technical report comparing weighted-sum vs ε-constraint vs NSGA-II tradeoffs

## Author

**Ruhan Shafi** (u3284342) — GA1 primary author; GA2 built on initial code by Devarshi, with modifications and extensions by Ruhan.

Developed as part of the Soft Computing unit, University of Canberra.
