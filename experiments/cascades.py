"""Shared IC simulation, including optional exponential decay after each step."""

import argparse
import ast
import math
import multiprocessing
from functools import partial
from pathlib import Path

from ndlib.models.epidemics import IndependentCascadesModel
from ndlib.models.ModelConfig import Configuration

from .graphs import DATA, GRAPHS


def get_weights(graph, weight_type, rng):
    if weight_type == "uniform":
        return dict.fromkeys(graph.edges(), 1)
    if weight_type == "weighted":
        # Match the original undirected edge orientation.
        return {edge: 1 / graph.degree(edge[1]) for edge in graph.edges()}
    if weight_type == "random":
        return {edge: rng.random() for edge in graph.edges()}
    raise ValueError(f"Unknown weight type {weight_type}")


def simulate(graph, weights, job):
    """Run one cascade. Return the final spread and, for degree runs, activated nodes."""
    parameter, beta, seed, initial = job
    config = Configuration()
    random_start = isinstance(initial, int)
    if random_start:
        config.add_model_parameter("fraction_infected", initial / len(graph))
    else:
        config.add_model_initial_configuration("Infected", initial)
    for edge, weight in weights.items():
        config.add_edge_configuration("threshold", edge, parameter * weight)

    model = IndependentCascadesModel(graph, seed=seed)
    model.set_initial_status(config)
    activated = set()
    decay = math.exp(-beta) if beta is not None else None
    while True:
        step = model.iteration(node_status=random_start)
        if random_start:
            activated.update(u for u, status in step["status"].items() if status == 1)
        if step["node_count"][1] == 0:
            return step["node_count"][2], activated
        if decay is not None:
            thresholds = model.params["edges"]["threshold"]
            for edge in weights:
                thresholds[edge] = min(thresholds[edge] * decay, 1)


def run_jobs(graph, weights, jobs, workers):
    worker = partial(simulate, graph, weights)
    count = min(workers, len(jobs))
    if count == 1:
        return list(map(worker, jobs))
    with multiprocessing.Pool(count) as pool:
        return pool.map(worker, jobs)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def numbers(value):
    try:
        values = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        values = None
    if (
        not isinstance(values, (tuple, list))
        or not values
        or not all(type(x) in (int, float) and math.isfinite(x) for x in values)
    ):
        raise argparse.ArgumentTypeError("expected a nonempty list such as [0.1, 0.3]")
    return values


def experiment_parser(description, modes):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--f", type=int, choices=[0, 1], required=True, help=modes)
    parser.add_argument("--ds", choices=GRAPHS, required=True, help="dataset")
    parser.add_argument(
        "--wt", choices=["uniform", "weighted", "random"], required=True, help="edge weights"
    )
    parser.add_argument("--b", type=numbers, help="list of decay rates")
    parser.add_argument(
        "--workers", type=positive_int, default=max(1, multiprocessing.cpu_count() - 2)
    )
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=4, help="random seed for this experiment")
    return parser
