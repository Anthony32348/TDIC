"""Run TDIC experiments and generate the associated tables and figures.

Example (Python 3.12):
    python -m pip install -r requirements.txt
    python reproduce.py --dataset lastfm --task degrees --workers 2

Input paths below are relative to --data-dir (default: data/).
  hept/hept_giant.txt
  lastFM/user_friends.dat and lastFM/real_lastFM_artist_degree.dat
  yelp/friends_giant.dat and yelp/real_yelp_item_degree.dat

Graphs use whitespace-separated node pairs. Real degree files contain one
integer per line without a header. Table 2 also needs the original user-item
file, lastFM/user_artists.dat or yelp/links.dat. It is optional for task all.
Full simulation counts are expensive. Use --items, --simulations, --points,
--seed-count and --betas for smaller runs. Use a fresh --output for each run.
"""

import argparse
from contextlib import chdir
from pathlib import Path

from analysis import degree_metrics, plots
from analysis.bipartite_graph import INPUTS, get_bip_graph_attribute
from experiments import degree_distribution, influence_maximization
from experiments.cascades import positive_int
from experiments.graphs import DATA, GRAPHS, REAL_DEGREES
from graph_attribute import graph_statistics

# Uniform and varying-seed runs used different simulation counts.
# Columns: label, selected beta, item count, uniform trials, varying-seed trials.
PRESETS = {
    "hept": ("HEPT", 0.1, None, 200, 500),
    "lastfm": ("LastFM", 0.1, 18000, 500, 500),
    "yelp": ("Yelp", 0.3, 41000, 200, 500),
}
BETA_GRID = {
    "lastfm": [i / 100 for i in range(1, 11)] + [0.12, 0.14, 0.16, 0.18, 0.2, 0.5, 1.0],
    "yelp": [0.01, 0.02, 0.05, 0.1] + [i / 100 for i in range(20, 51, 2)] + [1.0],
}


def run(args):
    ds = args.dataset
    label, beta, items, uniform_trials, varying_trials = PRESETS[ds]
    items = args.items or items
    common = [
        "--ds",
        ds,
        "--data-dir",
        str(args.data_dir),
        "--workers",
        str(args.workers),
        "--seed",
        str(args.seed),
    ]
    tasks = {args.task}
    if args.task == "all":
        tasks = {"stats", "uniform", "decay"}
        if ds in REAL_DEGREES:
            tasks.update(["degrees", "correlation"])

    if "stats" in tasks:
        graph_statistics(ds, args.data_dir)
        if ds in INPUTS:
            directory = (args.data_dir / GRAPHS[ds]).parent
            source = directory / INPUTS[ds][0]
            if source.is_file():
                get_bip_graph_attribute(ds, directory)
            else:
                print(f"Skipping Table 2. Optional input missing: {source}")

    for task, trials in (("uniform", uniform_trials), ("decay", varying_trials)):
        if task not in tasks:
            continue
        decay = task == "decay"
        options = [
            "--f",
            str(int(decay)),
            "--wt",
            "weighted" if decay else "uniform",
            "--b",
            str([beta if decay else 0]),
            "--sn",
            str(args.seed_count + int(decay)),
            "--s",
            str(args.simulations or trials),
        ]
        if args.points and not decay:
            options.extend(["--points", str(args.points)])
        paths = [
            influence_maximization.main(common + options + ["--st", method])
            for method in ("random", "degree_discount")
        ]
        plots.spread(label, *paths, seed_count=args.seed_count, decay=decay)
        if decay:
            plots.spread(label, *paths, seed_count=args.seed_count, decay=True, wide=True)

    if not tasks.intersection({"degrees", "correlation"}):
        return

    real_path = args.data_dir / REAL_DEGREES[ds]
    generated = {}

    def degree_file(weight, p=1, rate=None):
        key = (weight, p, rate)
        if key not in generated:
            options = [
                "--wt",
                weight,
                "--f",
                str(int(rate is not None)),
                "--p",
                str([p]),
                "--n",
                str(items),
            ]
            if rate is not None:
                options.extend(["--b", str([rate])])
            generated[key] = degree_distribution.main(common + options)
        return generated[key]

    if "degrees" in tasks:
        plots.degrees(
            label,
            real_path,
            degree_file("weighted", rate=beta),
            degree_file("weighted"),
            [degree_file("uniform", p) for p in (0.01, 0.05, 0.1)],
        )

    if "correlation" in tasks:
        real = degree_metrics.read_degree(real_path)
        summary = Path(f"Beta_spearman_{label}.dat")
        with summary.open("w") as output:
            for rate in args.betas or BETA_GRID[ds]:
                artificial = degree_metrics.read_degree(degree_file("weighted", rate=rate))
                score = degree_metrics.spearman_correlation(real, artificial).statistic
                print(rate, score, file=output, flush=True)
        plots.correlation(label, summary)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=PRESETS)
    parser.add_argument(
        "--task",
        choices=["all", "stats", "uniform", "decay", "degrees", "correlation"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--items", type=positive_int)
    parser.add_argument("--simulations", type=positive_int)
    parser.add_argument("--seed-count", type=positive_int, default=50)
    parser.add_argument(
        "--points", nargs="+", type=float, help="uniform probabilities (default 0 to 1 by 0.01)"
    )
    parser.add_argument(
        "--betas", nargs="+", type=float, help="decay rates for the correlation curve"
    )
    args = parser.parse_args()
    ds = args.dataset
    args.data_dir = args.data_dir.resolve()
    required = [GRAPHS[ds]]
    if args.task in {"degrees", "correlation"} or (args.task == "all" and ds in REAL_DEGREES):
        if ds not in REAL_DEGREES:
            parser.error("Item degree experiments require Yelp or LastFM.")
        required.append(REAL_DEGREES[ds])
    for path in required:
        if not (args.data_dir / path).is_file():
            parser.error(f"Missing input {args.data_dir / path}")
    if args.points and len(set(args.points)) != len(args.points):
        parser.error("Specify each probability once.")
    if args.points and not all(0 <= p <= 1 for p in args.points):
        parser.error("Probabilities must be between 0 and 1.")
    if args.betas and not all(0 < b < float("inf") for b in args.betas):
        parser.error("Beta values must be positive and finite.")
    directory = args.output.resolve() / ds
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {directory}", flush=True)
    with chdir(directory):
        run(args)


if __name__ == "__main__":
    main()
