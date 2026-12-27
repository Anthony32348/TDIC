"""Measure influence spread across probabilities or increasing seed counts."""

import random
from collections import Counter
from pathlib import Path

import numpy as np

from .cascades import experiment_parser, get_weights, numbers, positive_int, run_jobs
from .graphs import load_graph


def degree_discount(graph, weights, count, p):
    degree = dict.fromkeys(graph, 0)
    for (u, v), weight in weights.items():
        degree[u] += weight
        degree[v] += weight
    discounted = degree.copy()
    adjacent = Counter()
    selected = []
    for _ in range(count):
        u = max(discounted, key=discounted.get)
        del discounted[u]
        selected.append(u)
        for v in graph[u]:
            if v in discounted:
                adjacent[v] += weights[u, v] if (u, v) in weights else weights[v, u]
                t = adjacent[v]
                discounted[v] = degree[v] - 2 * t - (degree[v] - t) * t * p
    return selected


def get_seeds(graph, weights, method, count, p=0.5):
    if method == "degree_discount":
        return degree_discount(graph, weights, count, p)
    nodes = list(graph)
    return [nodes.pop(random.randrange(len(nodes))) for _ in range(count)]


def main(argv=None):
    parser = experiment_parser(__doc__, "0 to sweep p, 1 to vary the seed count")
    parser.add_argument("--st", choices=["random", "degree_discount"], required=True)
    parser.add_argument(
        "--sn", type=positive_int, required=True, help="seed count, exclusive upper bound in mode 1"
    )
    parser.add_argument("--s", type=positive_int, required=True, help="simulations per point")
    parser.add_argument("--points", type=numbers, help="optional probability grid for mode 0")
    args = parser.parse_args(argv)
    random.seed(args.seed)
    beta = (args.b or [0])[0]
    graph = load_graph(args.ds, args.data_dir)
    if args.sn - args.f > len(graph):
        parser.error("--sn exceeds the number of nodes")
    rng = np.random.RandomState(args.seed)
    weights = get_weights(graph, args.wt, rng)
    if args.f:
        # Choose one ranking, then compare prefixes of that same ranking.
        ranked = get_seeds(graph, weights, args.st, args.sn - 1)
        points = range(args.sn)
        filename = f"{args.ds}_TD_beta_{beta}_{args.wt}_{args.sn - 1}_{args.st}_{args.s}_sim.dat"
    else:
        points = args.points or [i / 100 for i in range(101)]
        filename = f"{args.ds}_beta_{beta}_weighted_{args.wt}_seedtype_{args.st}_{args.s}_sim.dat"

    # Degree discount is deterministic for a given probability.
    rankings = {}
    if not args.f and args.st == "degree_discount":
        rankings = {p: degree_discount(graph, weights, args.sn, p) for p in points}
    jobs = []
    for _ in range(args.s):
        for point in points:
            if args.f:
                initial = ranked[:point]
            elif rankings:
                initial = rankings[point]
            else:
                initial = get_seeds(graph, weights, args.st, args.sn, point)
            jobs.append((1 if args.f else point, beta, rng.randint(0, 999999), initial))

    results = run_jobs(graph, weights, jobs, args.workers)
    totals = Counter()
    for point, (spread, _) in zip(list(points) * args.s, results, strict=True):
        totals[point] += spread
    with Path(filename).open("w") as output:
        for point in points:
            print(point, totals[point] / args.s, file=output)
    print(filename, flush=True)
    return Path(filename)


if __name__ == "__main__":
    main()
