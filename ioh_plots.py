"""
Generate IOHInspector figures and fixed target tables
from a saved study's files.
Acts as a helper to avoid going to IOHAnalyzer every time
"""

import argparse

from pathlib import Path
import matplotlib

from itertools import combinations
from math import isfinite

import json

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import polars as pl
import iohinspector as ii
from iohinspector.figures import Axis, Data, FigureSpec, Panel, panel_frames, render


def figure(folder, name, data, kind, formats, *, frame=None, **settings):
    """
    Compute an IOHinspector figure once and save it in each format
    """

    panel = Panel(kind, Data(maximization=True, targets="linear", **settings))
    if kind == "ecdf":
        panel.x = Axis(label="Candidate evaluations", scale="linear")

    spec = FigureSpec(panels=[panel], title=folder.name, width=19, height=12)
    frames = [frame] if frame is not None else panel_frames(spec, data)

    if kind == "violin":
        frames[0] = frames[0].filter(pl.col("density").list.max() > 0)
        if frames[0].is_empty():
            print(f"Skipping {name}: no group has a nonzero density estimate")
            return

    if kind == "eaf_difference":
        grid = frames[0]
        if grid["raw_y"].n_unique() < 2 or grid["evaluations"].n_unique() < 2:
            print(f"Skipping {name}: the attainment grid has one row or column")
            return

    for ext in formats:
        path = folder / f"{name}.{ext}"
        path.write_bytes(render(spec, frames=frames, fmt=ext))


def save_axes(ax, folder, name, formats):
    """
    Save plots returned as Matplotlib axes by IOHInspector, to allow reuse
    """
    for ext in formats:
        ax.figure.savefig(folder / f"{name}.{ext}", bbox_inches="tight")
    plt.close(ax.figure)


def parameter_plots(folder, data, settings, formats):
    """
    Compare DE and PSO parameters actually varied in this study
    """

    variants = settings.get("variants", {})
    defaults = settings.get(
        "optimizer_defaults", settings.get("optimiser_defaults", {})
    )
    parameters = {
        "DE": ["differential_weight", "mutation_base"],
        "PSO": ["inertia", "topology"],
    }

    for family, keys in parameters.items():
        rows = []
        for label in data["algorithm_name"].unique():
            variant = variants.get(label, {})
            if variant.get("baseline", label) == family and family in defaults:
                options = defaults[family] | variant.get("overrides", {})
                rows.append(
                    {
                        "algorithm_name": label,
                        **{key: options[key] for key in keys},
                    }
                )
        if len(rows) < 2:
            continue

        joined = data.join(pl.DataFrame(rows), on="algorithm_name")
        varying = [key for key in keys if joined[key].n_unique() > 1]
        if not varying:
            continue

        for kind in (
            "parallel_coordinates",
            "marginals",
            "sensitivity",
            "parameter_map",
        ):
            if kind == "parameter_map" and len(varying) != 2:
                continue
            figure(folder, f"{family}-{kind}", joined, kind, formats, by=varying)


def study_task(manager, task, args, settings):
    selected = manager.select(function_name=[task], algorithms=args.methods)
    if selected.overview.is_empty():
        raise ValueError(f"No selected runs for {task}")

    raw = selected.load(monotonic=False, include_meta_data=True).sort(
        "run_id", "evaluations"
    )
    folder = (args.output or args.study / "figures" / "iohinspector") / task
    folder.mkdir(parents=True, exist_ok=True)

    # Keeping raw candidates for weight plots.
    # Perf. plots use best rewards by each individual run at each eval
    columns = [
        "run_id",
        "algorithm_name",
        "function_id",
        "dimension",
        "evaluations",
        "evals_used",
        "raw_y",
    ]
    data = raw.select(columns).with_columns(pl.col("raw_y").cum_max().over("run_id"))
    methods = sorted(data["algorithm_name"].unique())
    budget = int(data["evals_used"].min())
    targets = sorted(set(args.targets))
    target_table = (
        data.select("function_id", "dimension")
        .unique()
        .join(pl.DataFrame({"target": targets}), how="cross")
    )

    # ECDF at every budget level, with equal weight for every run-target pair
    ecdf = ii.get_ecdf(
        data,
        target_table,
        maximization=True,
        stopped="carry_forward",
        x_values=range(1, budget + 1),
    )

    ecdf.write_csv(folder / "ecdf.csv")
    (folder / "ecdf-targets.json").write_text(json.dumps(targets))

    figure(folder, "ecdf", data, "ecdf", args.formats, frame=ecdf)

    # Fixed target statistics, retain misses and track when no run reaches a target
    runtime = ii.aggregate_running_time(data, targets=targets, maximization=True)
    runtime.write_csv(folder / "fixed-target.csv")

    for kind in (
        "convergence",
        "fixed_budget",
        "fixed_budget_ecdf",
        "box",
        "violin",
        "histogram",
        "eaf",
    ):
        figure(folder, kind, data, kind, args.formats)

    for target in targets:
        finite = runtime.filter((pl.col("raw_y") == target) & pl.col("ERT").is_finite())
        if finite.height:
            figure(folder, f"ert-{target:g}", data, "ert", args.formats, at=target)

    # IOH Inspector uses positive, geometrically spaced reward levels for this map
    if data.filter(pl.col("raw_y") > 0)["raw_y"].n_unique() >= 2:
        figure(folder, "target_budget", data, "target_budget", args.formats)

    if len(methods) > 1:
        for kind in ("pairwise_tests", "win_fractions", "shapley"):
            figure(folder, kind, data, kind, args.formats)

        for first, second in combinations(methods, 2):
            pair = data.filter(pl.col("algorithm_name").is_in([first, second]))
            for kind in ("eaf_difference", "cumulative_difference"):
                options = {"scale_f_log": False} if kind == "eaf_difference" else {}
                figure(
                    folder,
                    f"{kind}-{first}-{second}",
                    pair,
                    kind,
                    args.formats,
                    options=options,
                )
        ranking = ii.get_tournament_ranking(
            data, target_table, seed=settings.get("seed", 3), maximization=True
        )

        ranking.write_csv(folder / "tournament.csv")
        _, ax = plt.subplots()
        ax.barh(ranking["algorithm_name"].to_list(), ranking["rating"].to_list())
        ax.set(xlabel="Glicko-2 rating", title=f"{task}: fixed-target tournament")
        save_axes(ax, folder, "tournament", args.formats)

    parameter_plots(folder, data, settings, args.formats)

    # One weight heatmap per method, always using first archived instance.
    # Attractor network, uses all its run swith recorded controller weights.

    for method in methods:
        logs = raw.filter(pl.col("algorithm_name") == method)
        first_run = logs.sort("instance", "run_id")["run_id"][0]
        sample = logs.filter(pl.col("run_id") == first_run)
        coords = [f"x{i}" for i in range(int(sample["dimension"][0]))]

        if not all(c in sample.columns and sample[c].null_count() == 0 for c in coords):
            continue

        ax, _ = ii.plot_heatmap_single_run(
            sample, coords, var_mins=[-1] * len(coords), var_maxs=[1] * len(coords)
        )

        save_axes(ax, folder, f"weights-{method}", args.formats)

        if all(logs[c].null_count() == 0 for c in coords):
            nodes, _ = ii.get_attractor_network(
                logs, coord_vars=coords, maximization=True
            )
            if nodes.height >= 2:
                ax, _, _ = ii.plot_attractor_network(
                    logs, coord_vars=coords, maximization=True
                )
                save_axes(ax, folder, f"attractors-{method}", args.formats)

    print(f"Saved {task} ({selected.overview.height} runs) to {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("tasks", nargs="*", help="Default: Every Archived Task")
    parser.add_argument(
        "--methods", nargs="*", help="Default: All available algorithms"
    )
    parser.add_argument(
        "--targets", nargs="+", type=float, default=[5.0, 10.0, 20.0, 50.0]
    )
    parser.add_argument(
        "--formats", nargs="+", choices=["pdf", "png", "svg"], default=["pdf", "png"]
    )
    parser.add_argument("--output", type=Path)

    args = parser.parse_args()

    if not all(isfinite(target) for target in args.targets):
        parser.error("Reward targets must be finite")

    source = args.study / "ioh.zip"
    if not source.is_file():
        source = args.study / "ioh-live"
    if not source.exists():
        parser.error(f"Missing ioh.zip or ioh-live")

    manager = ii.DataManager()
    manager.add_folder(source.resolve())

    settings = json.loads((args.study / "settings.json").read_text())
    available = manager.select(algorithms=args.methods).overview
    if available.is_empty():
        parser.error("No runs match --methods")

    for task in args.tasks or sorted(available["function_name"].unique()):
        study_task(manager, task, args, settings)
