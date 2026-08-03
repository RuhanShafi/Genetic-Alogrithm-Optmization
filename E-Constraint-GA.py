import numpy as np
import random
import matplotlib.pyplot as plt
import service_simulator

NUM_DEPTS = 50
NUM_EMPLOYEES = 80
MIN_PER_DEPT = 1


def random_feasible_chromosome():
    """Generate one feasible chromosome: length=50, sum=80, each >= 1."""
    x = np.ones(NUM_DEPTS, dtype=int)
    remaining = NUM_EMPLOYEES - NUM_DEPTS
    for _ in range(remaining):
        x[random.randrange(NUM_DEPTS)] += 1
    return x


def repair_chromosome(x):
    """Project chromosome back into feasible space (ints, ≥1, sum==80)."""
    x = np.maximum(np.round(x).astype(int), MIN_PER_DEPT)
    diff = np.sum(x) - NUM_EMPLOYEES
    while diff != 0:
        if diff > 0:
            idxs = np.where(x > MIN_PER_DEPT)[0]
            if len(idxs) == 0:
                break
            j = random.choice(idxs)
            x[j] -= 1
            diff -= 1
        else:
            j = random.randrange(NUM_DEPTS)
            x[j] += 1
            diff += 1
    return x


def init_population(pop_size=50):
    """Initialise a population of feasible chromosomes."""
    return [random_feasible_chromosome() for _ in range(pop_size)]


def evaluate_individual(employee_setting, n_runs=10):
    """Simulate and return average & maximum waiting time."""
    means, maxs = [], []
    for _ in range(n_runs):
        _, wait_times_per_service = service_simulator.init_and_simulate(
            employee_setting
        )
        sums = [np.sum(w) for w in wait_times_per_service]
        counts = [len(w) for w in wait_times_per_service]
        maximums = [np.max(w) for w in wait_times_per_service]
        total_count = max(np.sum(counts), 1)
        means.append(np.sum(sums) / total_count)
        maxs.append(np.max(maximums))
    return float(np.mean(means)), float(np.mean(maxs))


def evaluate_population(pop, n_runs=10):
    """Evaluate population and return arrays for AVG & MAX waiting times."""
    avg_vals, max_vals = [], []
    for chrom in pop:
        a, m = evaluate_individual(chrom.tolist(), n_runs=n_runs)
        avg_vals.append(a)
        max_vals.append(m)
    return np.array(avg_vals), np.array(max_vals)


def uniform_crossover(p1, p2, prob=0.9, swap_prob=0.5):
    """Uniform crossover with per-gene swapping."""
    if random.random() > prob:
        return p1.copy(), p2.copy()
    mask = np.random.rand(len(p1)) < swap_prob
    c1, c2 = p1.copy(), p2.copy()
    c1[mask], c2[mask] = p2[mask], p1[mask]
    return repair_chromosome(c1), repair_chromosome(c2)


def shift_mutation(chrom, pm=0.3):
    """Shift employees between departments while keeping feasibility."""
    child = chrom.copy()
    if random.random() > pm:
        return child
    n_moves = random.randint(1, 3)
    for _ in range(n_moves):
        donors = np.where(child > MIN_PER_DEPT)[0]
        if len(donors) == 0:
            break
        d = random.choice(donors)
        r = random.randrange(NUM_DEPTS)
        qty = random.randint(1, min(3, child[d] - MIN_PER_DEPT))
        child[d] -= qty
        child[r] += qty
    return repair_chromosome(child)


def tournament_selection(pop, fitness, k=2):
    """Binary tournament selection (minimisation)."""
    new_pop = []
    for _ in range(len(pop)):
        i1, i2 = random.randrange(len(pop)), random.randrange(len(pop))
        winner = pop[i1] if fitness[i1] < fitness[i2] else pop[i2]
        new_pop.append(winner.copy())
    return new_pop


def e_constraint_fitness(avg_vals, max_vals, eps, penalty_weight=1.0, scale=None):
    """AVG wait + penalty for MAX > ε."""
    if scale is None:
        scale = np.median(avg_vals) + 1.0
    violation = np.maximum(0.0, max_vals - eps)
    penalty = penalty_weight * scale * (violation / (eps + 1e-9))
    return avg_vals + penalty


def run_e_constraint_ga(
    eps,
    pop_size=60,
    n_gen=40,
    pc=0.9,
    pm=0.3,
    elite_size=2,
    n_runs_eval=10,
    penalty_weight=1.0,
    adaptive_mut=True,
    seed=42,
):
    """Run ε-Constraint GA."""
    random.seed(seed)
    np.random.seed(seed)

    pop = init_population(pop_size)
    avg_vals, max_vals = evaluate_population(pop, n_runs=n_runs_eval)
    fitness = e_constraint_fitness(
        avg_vals, max_vals, eps, penalty_weight=penalty_weight
    )

    best_hist = []
    best_fit = float(np.min(fitness))
    last_improvement_gen = 0

    for gen in range(n_gen):
        # --- Elitism ---
        elite_idx = np.argsort(fitness)[:elite_size]
        elites = [pop[i].copy() for i in elite_idx]

        # --- Parent selection ---
        parents = tournament_selection(pop, fitness)

        # --- Crossover + Mutation ---
        children = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[(i + 1) % pop_size]
            c1, c2 = uniform_crossover(p1, p2, prob=pc)
            c1 = shift_mutation(c1, pm=pm)
            c2 = shift_mutation(c2, pm=pm)
            children.extend([c1, c2])
        children = children[: pop_size - elite_size]

        # --- New population ---
        pop = elites + children
        avg_vals, max_vals = evaluate_population(pop, n_runs=n_runs_eval)
        fitness = e_constraint_fitness(
            avg_vals, max_vals, eps, penalty_weight=penalty_weight
        )

        # --- Adaptive mutation ---
        gen_best = float(np.min(fitness))
        if gen_best < best_fit:
            best_fit = gen_best
            last_improvement_gen = gen
            pm = max(0.3, pm * 0.9)
        else:
            if adaptive_mut and (gen - last_improvement_gen > 3):
                pm = min(0.8, pm + 0.1)

        best_hist.append(best_fit)
        best_idx = int(np.argmin(fitness))
        print(
            f"ε={eps:.1f} | Gen {gen + 1}/{n_gen} | "
            f"Best Fitness: {fitness[best_idx]:.3f} | "
            f"AVG: {avg_vals[best_idx]:.2f} | MAX: {max_vals[best_idx]:.2f} | pm={pm:.2f}"
        )

    best_idx = int(np.argmin(fitness))
    return (
        pop[best_idx],
        float(avg_vals[best_idx]),
        float(max_vals[best_idx]),
        best_hist,
    )


# -------------------------------
# 6) Run ε-Constraint GA Once
# -------------------------------
EPSILON = 600.0  # relaxed constraint for realism
best_x, best_avg, best_max, hist = run_e_constraint_ga(
    eps=EPSILON,
    pop_size=60,
    n_gen=40,
    pc=0.9,
    pm=0.3,
    elite_size=2,
    n_runs_eval=10,
    penalty_weight=1.0,
    adaptive_mut=True,
    seed=42,
)

print("\nBest Employee Assignment (ε-Constraint):")
print(best_x.tolist())
print(f"AVG waiting time: {best_avg:.3f}")
print(f"MAX waiting time: {best_max:.3f} (constraint ε={EPSILON})")


# -------------------------------
# 7) Convergence Plot
# -------------------------------
plt.figure(figsize=(7, 4))
plt.plot(hist, marker="o")
plt.title(f"ε-Constraint GA Convergence (ε={EPSILON:.0f})")
plt.xlabel("Generation")
plt.ylabel("Best (Penalised) Fitness — Lower is Better")
plt.grid(True)
plt.show()


def sweep_epsilons(eps_list, **ga_kwargs):
    """Run GA for multiple ε to visualise Pareto trade-offs."""
    results = []
    for eps in eps_list:
        bx, ba, bm, _ = run_e_constraint_ga(eps=eps, **ga_kwargs)
        results.append((eps, bx, ba, bm))
        print(f"[ε={eps:.0f}] best AVG={ba:.2f}, MAX={bm:.2f}")
    return results


def plot_sweep(results):
    """Plot Pareto front of best (AVG, MAX) per ε."""
    xs = [a for _, _, a, _ in results]
    ys = [m for _, _, _, m in results]
    plt.figure(figsize=(6, 5))
    plt.scatter(xs, ys, marker="o")
    for eps, _, a, m in results:
        plt.annotate(f"ε={eps:.0f}", (a, m), fontsize=8)
    plt.xlabel("Average Waiting Time (minimise)")
    plt.ylabel("Maximum Waiting Time (≤ ε)")
    plt.title("ε-Constraint Pareto Front")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Example ε sweep:
EPS_VALUES = [500, 600, 700, 800]
results = sweep_epsilons(
    EPS_VALUES, pop_size=40, n_gen=25, n_runs_eval=8, penalty_weight=1.0
)
plot_sweep(results)
