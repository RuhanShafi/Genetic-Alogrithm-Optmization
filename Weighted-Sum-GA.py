import numpy as np
import random
import matplotlib.pyplot as plt
import pandas as pd
import service_simulator


NUM_DEPTS = 50
NUM_EMPLOYEES = 80
MIN_PER_DEPT = 1


def random_feasible_chromosome():
    """Generate a feasible chromosome (sum=80, each>=1)."""
    x = np.ones(NUM_DEPTS, dtype=int)
    remaining = NUM_EMPLOYEES - NUM_DEPTS
    for _ in range(remaining):
        x[random.randrange(NUM_DEPTS)] += 1
    return x


def init_population(pop_size=40):
    return [random_feasible_chromosome() for _ in range(pop_size)]


def evaluate_individual(employee_setting, n_runs=15):
    """Evaluate one individual using the simulator (average over runs)."""
    means, maxs = [], []
    for _ in range(n_runs):
        _x, wait_times_per_service = service_simulator.init_and_simulate(
            employee_setting
        )
        sums = [np.sum(w) for w in wait_times_per_service]
        counts = [len(w) for w in wait_times_per_service]
        maximums = [np.max(w) for w in wait_times_per_service]
        means.append(np.sum(sums) / np.sum(counts))
        maxs.append(np.max(maximums))
    return np.mean(means), np.mean(maxs)


def evaluate_population(pop):
    mean_vals, max_vals = [], []
    for chrom in pop:
        mean_w, max_w = evaluate_individual(chrom.tolist())
        mean_vals.append(mean_w)
        max_vals.append(max_w)
    return np.array(mean_vals), np.array(max_vals)


def weighted_sum_fitness(mean_vals, max_vals, w_mean=0.4, w_max=0.6):
    """Global normalization with soft penalty for large max values."""
    mean_min, mean_max = 40, 130
    max_min, max_max = 500, 1000  # widened range

    norm_mean = np.clip((mean_vals - mean_min) / (mean_max - mean_min), 0, 1)
    norm_max = np.clip((max_vals - max_min) / (max_max - max_min), 0, 1)

    fitness = w_mean * norm_mean + w_max * norm_max

    # Soft penalty if max waiting time exceeds 850
    penalty = np.where(max_vals > 850, (max_vals - 850) / 200, 0)
    fitness += penalty
    return fitness


def tournament_selection(pop, fitness, k=2):
    new_pop = []
    for _ in range(len(pop)):
        i1, i2 = random.randrange(len(pop)), random.randrange(len(pop))
        winner = pop[i1] if fitness[i1] < fitness[i2] else pop[i2]
        new_pop.append(winner.copy())
    return new_pop


def repair_chromosome(x):
    """Ensure sum == 80 and all >= 1."""
    x = np.maximum(np.round(x).astype(int), MIN_PER_DEPT)
    diff = np.sum(x) - NUM_EMPLOYEES
    while diff != 0:
        if diff > 0:
            idxs = np.where(x > MIN_PER_DEPT)[0]
            if len(idxs) == 0:
                break
            x[random.choice(idxs)] -= 1
            diff -= 1
        else:
            j = random.randrange(NUM_DEPTS)
            x[j] += 1
            diff += 1
    return x


def uniform_crossover(p1, p2, prob=0.9, swap_prob=0.5):
    """Uniform crossover with per-gene swap."""
    if random.random() > prob:
        return p1.copy(), p2.copy()
    mask = np.random.rand(len(p1)) < swap_prob
    c1, c2 = p1.copy(), p2.copy()
    c1[mask], c2[mask] = p2[mask], p1[mask]
    return repair_chromosome(c1), repair_chromosome(c2)


def blend_crossover(p1, p2, alpha=0.5):
    """Blend (arithmetic) crossover."""
    c1 = np.round(alpha * p1 + (1 - alpha) * p2).astype(int)
    c2 = np.round((1 - alpha) * p1 + alpha * p2).astype(int)
    return repair_chromosome(c1), repair_chromosome(c2)


def shift_mutation(chrom, gen, n_gen, pm=0.3):
    """Shift random employees between departments with annealed intensity."""
    child = chrom.copy()
    if random.random() > pm:
        return child
    base_moves = max(1, int(3 * (1 - 0.5 * gen / n_gen)))  # slower annealing
    for _ in range(random.randint(1, base_moves)):
        donors = np.where(child > MIN_PER_DEPT)[0]
        if len(donors) == 0:
            break
        d = random.choice(donors)
        r = random.randrange(NUM_DEPTS)
        qty = random.randint(1, min(3, child[d] - MIN_PER_DEPT))
        child[d] -= qty
        child[r] += qty
    return repair_chromosome(child)


def run_weighted_sum_ga(
    pop_size=30,
    n_gen=40,
    w_mean=0.4,
    w_max=0.6,
    pc=0.9,
    pm=0.3,
    elite_size=4,
    adaptive_mut=True,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)
    pop = init_population(pop_size)
    mean_vals, max_vals = evaluate_population(pop)
    fitness = weighted_sum_fitness(mean_vals, max_vals, w_mean, w_max)
    best_hist, mean_hist, max_hist = [], [], []
    best_fit = np.min(fitness)
    last_improvement_gen = 0
    prev_fitness = fitness.copy()

    for gen in range(n_gen):
        elite_idx = np.argsort(fitness)[:elite_size]
        elites = [pop[i].copy() for i in elite_idx]
        parents = tournament_selection(pop, fitness)

        children = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[(i + 1) % pop_size]
            if gen % 2 == 0:
                c1, c2 = blend_crossover(p1, p2)
            else:
                c1, c2 = uniform_crossover(p1, p2, prob=pc)
            c1 = shift_mutation(c1, gen, n_gen, pm=pm)
            c2 = shift_mutation(c2, gen, n_gen, pm=pm)
            children.extend([c1, c2])
        children = children[: pop_size - elite_size]

        pop = elites + children
        mean_vals, max_vals = evaluate_population(pop)
        fitness = weighted_sum_fitness(mean_vals, max_vals, w_mean, w_max)

        if gen > 0:
            fitness = 0.7 * prev_fitness + 0.3 * fitness
        prev_fitness = fitness.copy()

        gen_best = np.min(fitness)
        if gen_best < best_fit:
            best_fit = gen_best
            last_improvement_gen = gen
            pm = 0.3  # reset mutation on improvement
        else:
            if adaptive_mut and (gen - last_improvement_gen > 3):
                pm = min(0.8, pm + 0.1)

        if gen % 4 == 0:
            for _ in range(pop_size // 8):
                pop[random.randrange(pop_size)] = random_feasible_chromosome()

        best_hist.append(best_fit)
        mean_hist.append(np.min(mean_vals))
        max_hist.append(np.min(max_vals))

        best_idx = np.argmin(fitness)
        print(
            f"Gen {gen + 1}/{n_gen} | Best Fitness: {fitness[best_idx]:.3f} | "
            f"Mean: {mean_vals[best_idx]:.2f} | Max: {max_vals[best_idx]:.2f} | pm={pm:.2f}"
        )

    best_idx = np.argmin(fitness)
    return (
        pop[best_idx],
        mean_vals[best_idx],
        max_vals[best_idx],
        best_hist,
        mean_hist,
        max_hist,
        mean_vals,
        max_vals,
    )


best, mean_wait, max_wait, hist, mean_hist, max_hist, mean_vals, max_vals = (
    run_weighted_sum_ga(pop_size=30, n_gen=40, w_mean=0.4, w_max=0.6)
)

print("\nBest Employee Assignment:\n", best.tolist())
print("Mean waiting time:", mean_wait)
print("Max waiting time:", max_wait)

# --- Dual-axis Mean vs Max plot ---
fig, ax1 = plt.subplots(figsize=(7, 5))
ax1.plot(mean_hist, color="blue", label="Mean Wait")
ax1.set_xlabel("Generation")
ax1.set_ylabel("Mean Waiting Time", color="blue")
ax2 = ax1.twinx()
ax2.plot(max_hist, color="red", label="Max Wait")
ax2.set_ylabel("Max Waiting Time", color="red")
plt.title("Mean vs Max Waiting Time (Dual-Axis)")
plt.show()

# --- Smoothed Fitness convergence plot ---
plt.figure(figsize=(6, 4))
plt.plot(pd.Series(hist).rolling(3).mean(), color="green", label="Smoothed Fitness")
plt.plot(hist, color="purple", alpha=0.4, label="Raw Fitness")
plt.title("Weighted Sum GA Fitness Convergence (Smoothed)")
plt.xlabel("Generation")
plt.ylabel("Best Normalized Fitness (Lower = Better)")
plt.legend()
plt.grid(True)
plt.show()

print("\n=== Evaluation Metrics (Single GA Run) ===")
print("Best average waiting time:", np.min(mean_vals))
print("Best maximum waiting time:", np.min(max_vals))
combined_score = 0.5 * (np.min(mean_vals) / 100) + 0.5 * (np.min(max_vals) / 1000)
print("Combined weighted score:", combined_score)
