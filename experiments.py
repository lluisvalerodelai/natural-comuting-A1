"""
    Experiment runner for the Flappy Bird baseline grid and paired focal sweep

"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack 
import csv 
from functools import partial 
from importlib.metadata import version 
from inspect import Parameter, signature 
from itertools import product 
import json 
from pathlib import Path 
from types import SimpleNamespace 
import numpy as np 

from config import parameters 
from optimizers import (
    algorithms, 
    experiments as experiment_sets, 
    methods as baseline_methods, 
    random_hill_climb
)
from problem import for_study 

def ioh_problem_id(observation, gap):
    # Encodes an (observation, gap) which makes it a unique ID (0 for features, N for lidarN)
    ray_count = ( 0 if observation == "features" else int(observation.removeprefix("lidar"))
    )
    return 1000 * ray_count + gap 

def ioh_attributes(seed, budget, layouts, frames):
    protocol = dict(
        base_seed=seed,
        candidate_budget=budget, 
        training_layouts=layouts, 
        frame_cap=frames
    )
    return {key: str(value) for key, value in protocol.items() if value is not None} 


def run_trial(method, observation, gap, run=1, options=None, *, budget=parameters["budget"], layouts=parameters["layouts"], held_out_layouts=parameters["held_out_layouts"], frames=parameters["frames"], seed=parameters["seed"], ioh_root=None, epoch_size=parameters["controllers"]):
    """
        Train an optimizer on one task, evaluate the winner on unseen layouts 
    """

    if min(run, budget, layouts, held_out_layouts, frames, gap, epoch_size) < 1: 
        raise ValueError("Invalid settings")

    baseline, search, overrides = algorithms[method] 
    options = {**overrides, **(options or {})} 

    # split paired RNG streams to all algorithms on run r and share identical pipe layouts 
    optimizer, layout_stream = np.random.SeedSequence([seed, run]).spawn(2) 
    rng = np.random.default_rng(optimizer) 
    layout_rng = np.random.default_rng(layout_stream) 

    seeds = layout_rng.choice( 2 ** 31 - 1, layouts + held_out_layouts, replace=False).tolist() 
    train = seeds[:layouts] 
    test = seeds[layouts:]

    problem = for_study(observation, gap, frames) 
    rewards = [] 
    candidates = [] 
    progress = SimpleNamespace(epoch=0) 

    def evaluate(weights):
        progress.epoch = len(rewards) // epoch_size 
        score = float(np.mean([problem.play_episode(weights, seed=layout) for layout in train]))
        rewards.append(score) 
        candidates.append(weights.tolist())
        return score 

    try: 
        import ioh 

        task_name = f"{observation}-gap{gap}"
        objective = ioh.wrap_problem(
            evaluate, 
            name=task_name,
            dimension=problem.n_variables, 
            instance=run, 
            optimization_type=ioh.OptimizationType.MAX,
            lb=-1.0,
            ub=1.0
        )
        objective.set_id(ioh_problem_id(observation, gap)) 

        with ExitStack() as cleanup: 
            if ioh_root is not None: 
                parent = Path(ioh_root) / task_name / method 
                parent.mkdir(parents=True, exist_ok=True)
                logger = ioh.logger.Analyzer(
                    root=str(parent),
                    folder_name=f"run-{run:03d}",
                    algorithm_name=method,
                    algorithm_info=f"Mean reward over {len(train)} training layouts",
                    triggers=[ioh.logger.trigger.ALWAYS],
                    additional_properties=[ioh.logger.property.RAWYBEST],
                    store_positions=True
                )
                cleanup.callback(logger.close) 
                logger.set_experiment_attributes(ioh_attributes(seed, budget, len(train), frames))
                logger.watch(progress, "epoch")
                objective.attach_logger(logger) 
                cleanup.callback(objective.detach_logger)

            search(objective, problem.n_variables, budget, rng, **options)
            if objective.state.evaluations != budget: 
                raise RuntimeError(
                    f"{method} used {objective.state.evaluations} of {budget} evaluations"
                )
            best_weights = objective.state.current_best.x.copy() 

        # Re-test the best training controller on unseen held-out layouts 
        held_out = [
            problem.play_episode(best_weights, seed=layout, return_details=True)
            for layout in test 
        ]
    finally: 
        problem.env.close() 

    return dict(
        method=baseline, 
        algorithm=method,
        parameters=options,
        observation=observation,
        gap=gap,
        run=run,
        dimension=problem.n_variables,
        train_seeds=train,
        scores=rewards,
        candidates=candidates, 
        weights=best_weights.tolist(),
        held_out=held_out
    )

def write_held_out_csv(directory):
    """
        Export per-episode held-out metrics from trials.jsonl into held-out.csv
    """
    with (
        (directory / "trials.jsonl").open(encoding="utf-8") as source, 
        (directory / "held-out.csv").open("w", newline="", encoding="utf-8") as out
    ):
        writer = csv.writer(out)
        writer.writerow(
            ("problem", "dimension", "algorithm", "run", "seed", "reward", "pipes", "steps", "capped")
        )
        for line in source: 
            trial = json.loads(line) 
            key = (
                f"{trial['observation']}-gap{trial['gap']}",
                trial["dimension"],
                trial["algorithm"],
                trial["run"]
            )
            for ep in trial["held_out"]:
                writer.writerow(
                    (*key, ep["seed"], ep["reward"], ep["pipes"], ep["steps"], ep["capped"])
                )

def run_study(args):
    """
        Runs all selected algorithms across parameter grid and optional focal sweep
    """

    budget = (
        args.budget if args.budget is not None else args.controllers * (1 + args.epochs)
    )
    if (
        min(
            budget, 
            args.controllers,
            args.runs,
            args.layouts,
            args.held_out_layouts,
            args.frames,
            args.workers
        )
        < 1 
        or args.seed < 0
    ):
        raise ValueError("counts must be positive and seeds >= 0")

    if "DE" in args.method and args.controllers < 4: 
        raise ValueError("DE requires 4 controllers at minimum")

    if any(method != "RS" for method in args.method) and budget < args.controllers: 
        raise ValueError("The budget must cover all initial controllers") 

    for values in (args.method, args.observation, args.gap, args.experiments):
        if len(set(values)) != len(values):
            raise ValueError(
                "each method, observation, gap and experiment set must be selected once"
            )

    protocol = dict(
        budget=budget, 
        layouts=args.layouts, 
        held_out_layouts=args.held_out_layouts,
        frames=args.frames,
        seed=args.seed
    )
    conditions = list(product(args.observation, args.gap, args.method))
    focal_observation, focal_gap = parameters["focal_setting"]

    # Append paired focal setting variants when --experiments are selected 
    selected_variants = {} 
    for experiment in args.experiments: 
        if focal_observation not in args.observation or focal_gap not in args.gap: 
            raise ValueError(f"The paired experiments require --observation {focal_observation} and --gap {focal_gap} in the grid")

        matching = {
            label: spec 
            for label, spec in experiment_sets[experiment].items() 
            if spec[0] in args.method 
        }

        if not matching: 
            raise ValueError(f"No {experiment} variants apply to selected method") 

        for label, (baseline, search, overrides) in matching.items(): 
            conditions.append((*parameters["focal_setting"], label))
            selected_variants[label] = dict( 
                baseline=baseline, update=search.__name__, overrides=overrides
            )

    tasks = []
    for observation, gap, label in conditions: 
        baseline, search, _ = algorithms[label] 
        options = {} 
        if baseline != "RS": 
            options["controllers"] = args.controllers 
        elif search is random_hill_climb: 
            options["initial_samples"] = args.controllers 

        tasks.extend(
            (label, observation, gap, run, options) for run in range(1, args.runs + 1)
        )

    output = args.output 
    if output.exists():
        raise ValueError(f"{output} already exists. Choose new --output directory")

    output.mkdir(parents=True) 

    packages = ("flappy-bird-gymnasium", "gymnasium", "numpy", "ioh")
    defaults = {
        method: {
            name: param.default 
            for name, param in signature(baseline_methods[method]).parameters.items()
            if param.default is not Parameter.empty
        }
        for method in args.method 
    }

    settings = dict(
        **protocol, 
        runs=args.runs,
        methods=args.method,
        observations=args.observation,
        gaps=args.gap,
        controllers=args.controllers,
        last_epoch=(budget - 1) // args.controllers, 
        experiments=args.experiments,
        focal_setting=parameters["focal_setting"],
        variants=selected_variants,
        optimizer_defaults=defaults,
        de_selection="replace target on equal or higher reward",
        versions={name: version(name) for name in packages}
    )
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    partial_path = output / "trials.partial"

    print(
        f"{len(tasks)} trials x {budget} candidates x {args.layouts} training layouts {args.held_out_layouts} held-out layouts per final controller", flush=True
    )

    with (
        partial_path.open("x", encoding="utf-8") as stream, 
        ProcessPoolExecutor(args.workers) as pool,
    ):

        worker = partial(
            run_trial,
            ioh_root=output / "ioh-live",
            epoch_size=args.controllers,
            **protocol
        )
        methods, observations, gaps, run_numbers, options = zip(*tasks) 
        results = pool.map(worker, methods, observations, gaps, run_numbers, options)
        for i, trial in enumerate(results, start=1):
            record = dict(epoch_size=args.controllers, **trial) 
            print(json.dumps(record, allow_nan=False), file=stream, flush=True) 

            if i % args.runs == 0: 
                print(f"{i}/{len(tasks)} {trial['algorithm']} {trial['observation']} gap {trial['gap']}", flush=True)


    partial_path.rename(output / "trials.jsonl")
    write_held_out_csv(output) 
    print(f"Saved trials.jsonl, held-out.csv, and ioh-live/ in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", nargs="+", choices=baseline_methods, default=list(baseline_methods))
    parser.add_argument("--experiments", nargs="+", choices=experiment_sets, default=[]) 
    parser.add_argument("--observation", nargs="+", choices=parameters["observations"], default=parameters["observations"]) 
    parser.add_argument("--gap", type=int, nargs="+", choices=parameters["gaps"], default=parameters["gaps"]) 
    parser.add_argument("--controllers", type=int, default=parameters["controllers"]) 
    duration = parser.add_mutually_exclusive_group() 
    duration.add_argument("--epochs", type=int, default=parameters["epochs"]) 
    duration.add_argument("--budget", type=int) 
    parser.add_argument("--runs", type=int, default=parameters["runs"]) 
    parser.add_argument("--layouts", type=int, default=parameters["layouts"]) 
    parser.add_argument("--held-out-layouts", type=int, default=parameters["held_out_layouts"])
    parser.add_argument("--frames", type=int, default=parameters["frames"]) 
    parser.add_argument("--seed", type=int, default=parameters["seed"]) 
    parser.add_argument("--workers", type=int, default=parameters["workers"])
    parser.add_argument("--output", type=Path, default=Path("runs/epochs32"))

    args = parser.parse_args() 
    try: 
        run_study(args)
    except ValueError as error: 
        parser.error(str(error)) 
    except KeyboardInterrupt:
        raise SystemExit(130) 

if __name__ == "__main__":
    main() 
