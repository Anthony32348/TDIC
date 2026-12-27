"""Generate item degrees for uniform, weighted and time-decay cascades."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cascades import experiment_parser, get_weights, numbers, positive_int, run_jobs
from .graphs import load_graph


def item_degrees(graph, parameters, cascades):
    """Keep the historical file order by first user, then parameter and item."""
    node_index = {node: i for i, node in enumerate(graph)}
    grouped = defaultdict(list)
    for parameter, (_, users) in zip(parameters, cascades, strict=True):
        if users:
            grouped[parameter].append((min(map(node_index.get, users)), len(users)))
    # The old user-item matrix assigned item IDs one parameter group at a time.
    items = [item for p in set(parameters) for item in grouped[p]]
    items.sort(key=lambda item: item[0])
    return [degree for _, degree in items]


def main(argv=None):
    parser = experiment_parser(__doc__, "0 for IC, 1 for time decay")
    parser.add_argument(
        "--sr",
        choices=["fixed", "range"],
        default="fixed",
        help="one seed or a random count from 1 to 3",
    )
    parser.add_argument("--p", type=numbers, required=True, help="list of probability multipliers")
    parser.add_argument("--n", type=positive_int, required=True, help="items per multiplier")
    parser.add_argument(
        "--legacy-header",
        action="store_true",
        help="use the original Uniform-IC-1_seed file name and header",
    )
    args = parser.parse_args(argv)
    random.seed(args.seed)
    if args.f and not args.b:
        parser.error("--b is required for time decay")
    if args.f and args.legacy_header:
        parser.error("--legacy-header is only available with --f 0")

    graph = load_graph(args.ds, args.data_dir)
    rng = np.random.RandomState(args.seed)
    parameters = args.p * args.n
    seeds = rng.randint(0, 999999, size=len(parameters))
    weights = get_weights(graph, args.wt, rng)
    jobs = [
        (
            p,
            random.choice(args.b) if args.f else None,
            seed,
            1 if args.sr == "fixed" else int(rng.randint(1, 4)),
        )
        for p, seed in zip(parameters, seeds)
    ]
    results = run_jobs(graph, weights, jobs, args.workers)
    degrees = item_degrees(graph, parameters, results)
    if args.f:
        filename = f"beta_{args.b[0]}_1seed_{args.ds}_{args.wt}_{args.n}_artificial_degree.dat"
    elif args.legacy_header:
        filename = f"{args.wt}_P_{args.p[0]}_{args.ds}_artificial_item_degree.dat"
    else:
        filename = f"{args.wt}_P_{args.p[0]}_{args.ds}_{args.n}_artificial_degree.dat"
    with Path(filename).open("w") as output:
        if args.legacy_header:
            print(*args.p, end=" \n", file=output)
        output.writelines(f"{degree}\n" for degree in degrees)
    print(filename, flush=True)
    return Path(filename)


if __name__ == "__main__":
    main()
