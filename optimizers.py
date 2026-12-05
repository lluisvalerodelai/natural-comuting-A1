"""
Optimizers and variant registries for the report (RS, RSHC, DE, PSO)
"""

import numpy as np
from config import parameters

# All Optimizers for the report


## RS
def random_search(evaluate, dimension, budget, rng):
    """
    Independent Random Sampling

    Args:
        evaluate: the evaluation function
        dimension: state_size [12 features, 5/12/25/100 lidar] * n_outputs [idle, flap]
        budget: total candidate evaluations = controllers * (1 + epochs)
        rng: the random number generator
    """

    # Spend one evaluation on each uniform draw in [-1, 1]^d
    for i in range(budget):
        weights = rng.uniform(-1, 1, dimension)
        evaluate(weights)  # play with the random controller


## RSHC
def random_hill_climb(
    evaluate,
    dimension,
    budget,
    rng,
    initial_samples=parameters["controllers"],
    step_length=parameters["hill_step_length"],
):
    """
    RSHC = Combination of random sampling and Stochastic Hill Climbing

    Args:
        evaluate: Returns one controllers mean training reward
        dimension: The Number of weights per controller
        budget: total candidate evaluations
        rng: Random number generator
        initial_samples: Initial random draws used to pick a starting best
        step_length: Fixed Euclidean step size around current best before clipping
    """

    if (
        dimension < 1
        or initial_samples < 1
        or not np.isfinite(step_length)
        or step_length <= 0
    ):
        raise ValueError("Invalid hyperparams")

    best_score = -np.inf

    for i in range(budget):
        if i < initial_samples:
            # Warmup start with uniform draws to choose initial value
            candidate = rng.uniform(-1, 1, dimension)
        else:
            # Take a random step across the "unit-sphere"  of radius step_length
            direction = rng.standard_normal(dimension)
            length = np.linalg.norm(direction)
            while length == 0:
                direction = rng.standard_normal(dimension)
                length = np.linalg.norm(direction)
            step = step_length * (direction / length)
            candidate = np.clip(best + step, -1, 1)

        score = evaluate(candidate)
        if score > best_score:
            best, best_score = candidate, score


def differential_evolution(
    evaluate,
    dimension,
    budget,
    rng,
    controllers=parameters["controllers"],
    differential_weight=parameters["de"]["differential_weight"],
    crossover=parameters["de"]["crossover"],
    mutation_base=parameters["de"]["mutation_base"],
):
    """
    Differential Evolution algorithms that follow DE/rand/1/bin and DE/best/1/bin

    Args:
        evaluate: Returns one controller's mean training reward.
        dimension: Number of weights per controller, varies per method (features / lidar)
        budget: Total candidate evaluations
        rng: Seeded numpy random generator
        controllers: Number of (parents) controllers in each gen (at least 4 required)
        differential_weight: Mutation scale of F
        crossover: Probability that crossover reaches a specific weight
        mutation_base: select a parent in a donor formula ("rand / best")
    """

    if mutation_base not in ("rand", "best"):
        raise ValueError("Base not supported")

    if not 4 <= controllers <= budget:
        raise ValueError("Correct DE requires at least 4 controllers with enough evals")

    positions = rng.uniform(-1, 1, (controllers, dimension))
    scores = np.array([evaluate(x) for x in positions], dtype=float)

    for start in range(controllers, budget, controllers):
        # Snapshot the parents so every trial in epoch mutates from same generation
        parents = positions.copy()
        best_index = int(np.argmax(scores))

        for target in range(min(controllers, budget - start)):
            pool = np.delete(np.arange(controllers), target)

            if mutation_base == "best":
                a = best_index
                b, c = rng.choice(pool[pool != a], size=2, replace=False)
            else:
                a, b, c = rng.choice(pool, size=3, replace=False)

            # Differential mutation and binomial crossover (force at least one donor weight)
            donor = parents[a] + differential_weight * (parents[b] - parents[c])
            mask = rng.random(dimension) < crossover
            mask[rng.integers(dimension)] = True

            trial = np.clip(np.where(mask, donor, parents[target]), -1, 1)
            score = evaluate(trial)
            # Replace the target on equal or higher rewards
            if score >= scores[target]:
                positions[target] = trial
                scores[target] = score


# Particle Swarm Optimization
def particle_swarm(
    evaluate,
    dimension,
    budget,
    rng,
    controllers=parameters["controllers"],
    inertia=parameters["pso"]["inertia"],
    cognitive=parameters["pso"]["cognitive"],
    social=parameters["pso"]["social"],
    speed_limit=parameters["pso"]["speed_limit"],
    topology=parameters["pso"]["topology"],
):
    """
    Synchronous, inertia weighted PSO

    Args:
        evaluate: Returns one controller's mean training reward
        dimension: Number of weights per controller, varies per method (features / lidar)
        budget: Total candidate evaluations,
        rng: Seeded numpy random generator
        controllers: Number of particles (controllers) in the swarm
        inertia: Weight w on previous velocity, default used is 0.7
        cognitive: Strength of pull towards particle's personal best 
        social: Strength of pull towards leader selected by topology
        speed_limit: Maximum absolute velocity per weight per update
        topology: Spatial positioning of swarm ("global" or "ring")
    """

    if topology not in ("global", "ring"):
        raise ValueError("Invalid Topology")

    if not 1 <= controllers <= budget:
        raise ValueError("PSO needs a positive swarm in the budget")

    positions = rng.uniform(-1, 1, (controllers, dimension))
    velocities = rng.uniform(-speed_limit, speed_limit, positions.shape)

    personal_best = positions.copy()
    scores = np.array([evaluate(x) for x in positions], dtype=float) 
    global_best = personal_best[np.argmax(scores)].copy() 
    global_score = max(scores) 

    # Precompute neighborhoods of 3 particles (self, left, right) for ring topology
    if topology == "ring":
        particles = np.arange(controllers)
        neighbours = np.column_stack(
            (particles, np.roll(particles, 1), np.roll(particles, -1))
        )

    for start in range(controllers, budget, controllers):
        cognitive_pull = (
            cognitive * rng.random(positions.shape) * (personal_best - positions)
        )
        leader = global_best

        if topology == "ring":
            winners = np.argmax(scores[neighbours], axis=1)
            leader = personal_best[neighbours[particles, winners]]

        social_pull = social * rng.random(positions.shape) * (leader - positions)
        velocities = np.clip(
            inertia * velocities + cognitive_pull + social_pull,
            -speed_limit,
            speed_limit,
        )

        positions = np.clip(positions + velocities, -1, 1)
        for i in range(min(controllers, budget - start)):
            score = evaluate(positions[i])

            if score > scores[i]:
                scores[i] = score
                personal_best[i] = positions[i]

            if score > global_score:
                global_score = score
                global_best = positions[i].copy()


# Baseline methods and paired experiment variants
methods = {"RS": random_search, "DE": differential_evolution, "PSO": particle_swarm}

experiments = {
    "operators": {
        "RS-HC": (
            "RS",
            random_hill_climb,
            {"step_length": parameters["hill_step_length"]},
        ),
        "PSO-ring": ("PSO", particle_swarm, {"topology": "ring"}),
        "DE-best1": ("DE", differential_evolution, {"mutation_base": "best"}),
    },
    "parameters": {
        "DE-F0.3": ("DE", differential_evolution, {"differential_weight": 0.3}),
        "DE-F0.9": ("DE", differential_evolution, {"differential_weight": 0.9}),
        "PSO-w0.4": ("PSO", particle_swarm, {"inertia": 0.4}),
        "PSO-w0.9": ("PSO", particle_swarm, {"inertia": 0.9}),
    },
}


# Unified lookup label -> (baseline_family, optimizer_function, argument_overrides)
algorithms = {name: (name, function, {}) for name, function in methods.items()}
algorithms.update(
    {label: spec for group in experiments.values() for label, spec in group.items()}
)
