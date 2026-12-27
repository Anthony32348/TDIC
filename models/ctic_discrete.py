import math
import random
from typing import Dict, List, Optional, Set, Tuple

Node = int
Graph = Dict[Node, List[Tuple[Node, float]]]
# graph[u] = [(v, pp0_uv), ...]


def decay(t: int, alpha: float) -> float:
    return math.exp(-alpha * t)


def activation_probability(pp0: float, age: int, alpha: float) -> float:
    """
        pp_age(u, v) = pp0(u, v) * exp(-alpha_u * age)
    age = current_time - activation_time[u]
    """
    return pp0 * decay(age, alpha)


def simulate_ctic(
    graph: Graph, seeds: Set[Node], T: int, alpha: float = 0.1, rng: Optional[random.Random] = None
) -> Dict[Node, int]:
    """
    Simulate one CT-IC diffusion process.
    1. Every active node repeatedly tries to activate inactive neighbors.
    2. The process stops at deadline T.
    3. Activation probability decays with time after activation.

    Parameters
    ----------
    graph:
        Directed graph. graph[u] = [(v, pp0_uv), ...]
    seeds:
        Initial active nodes at time 0.
    T:
        Time restriction or deadline.
    alpha:
        Decay parameter.
    rng:
        Optional random generator.

    Returns
    -------
    activation_time:
        node -> time when node becomes active.
    """
    if rng is None:
        rng = random.Random()

    activation_time = {s: 0 for s in seeds}
    active = set(seeds)

    for t in range(T):
        # newly_active stores seeds activated in each round
        newly_active = set()

        for u in list(active):
            # For every nodes that has been activated
            t_u = activation_time[u]  # retrieve time

            for v, pp0_uv in graph.get(u, []):
                # for every neighbor of u
                if v in active or v in newly_active:
                    # if v has been active, whether in fore round or this round
                    continue

                age = t - t_u
                if age < 0:
                    # when age will be smaller than 0?
                    continue

                prob = activation_probability(pp0_uv, age, alpha)

                if rng.random() <= prob:
                    newly_active.add(v)

        # form the active seed set
        for v in newly_active:
            # for every node, set the activation time
            activation_time[v] = t + 1

        # activation_time is used to calculate the propability of propagation
        # can I just return active, if we only need the number of active nodes later?
        active.update(newly_active)

    return activation_time


# ============================================================
# 3. Influence spread estimation
# ============================================================


def estimate_influence(
    graph: Graph,
    seeds: Set[Node],
    T: int,
    alpha: float = 0.1,
    num_simulations: int = 1000,
    seed: int = 42,
) -> float:
    """
    Estimate influence spread:

        sigma(S, T) = E[number of active nodes by time T]

    using Monte Carlo simulation.
    """
    rng = random.Random(seed)
    total = 0

    for _ in range(num_simulations):
        activation_time = simulate_ctic(graph=graph, seeds=seeds, T=T, alpha=alpha, rng=rng)
        total += len(activation_time)

    return total / num_simulations


# ============================================================
# 4. Greedy influence maximization under CT-IC
# ============================================================


def get_all_nodes(graph: Graph) -> Set[Node]:
    nodes = set(graph.keys())
    for u in graph:
        # now we can use graph[u], which is a list of tupples
        # [(v, pp0), (v, pp0),...]
        for v, _ in graph[u]:
            #  do not want _
            nodes.add(v)
    return nodes


def greedy_ctic(
    graph: Graph, k: int, T: int, alpha: float = 0.1, num_simulations: int = 500, seed: int = 42
) -> Set[Node]:
    """
    Greedy influence maximization under CT-IC.

    At each step, choose the node with the largest marginal gain:

        sigma(S ∪ {v}, T) - sigma(S, T)

    Because CT-IC is monotone and submodular, this greedy method
    has a (1 - 1/e)-approximation guarantee.
    """
    nodes = get_all_nodes(graph)
    # initially, there is no node selected
    selected = set()
    current_score = 0.0

    for i in range(k):
        # what does k stand for
        # choose k best nodes
        best_node = None
        best_score = -1.0
        best_gain = -1.0

        for v in nodes - selected:
            # nodes - selected is all nodes that has not been activated
            trial = selected | {v}

            score = estimate_influence(
                graph=graph,
                seeds=trial,
                T=T,
                alpha=alpha,
                num_simulations=num_simulations,
                seed=seed,
            )

            gain = score - current_score

            if gain > best_gain:
                best_node = v
                best_score = score
                best_gain = gain

        selected.add(best_node)
        current_score = best_score

        print(
            f"Step {i + 1}: select node {best_node}, "
            f"influence = {current_score:.3f}, "
            f"marginal gain = {best_gain:.3f}"
        )

    return selected


# ============================================================
# 5. Weighted Cascade probability assignment
# ============================================================


def assign_weighted_cascade_probabilities(edges: List[Tuple[Node, Node]]) -> Graph:
    """
    pp0(u, v) = 1 / indegree(v)
    """
    indegree = {}

    for u, v in edges:
        indegree[v] = indegree.get(v, 0) + 1
        # handles when u has no source node
        indegree.setdefault(u, indegree.get(u, 0))

    graph: Graph = {}

    for u, v in edges:
        pp0_uv = 1.0 / indegree[v]
        graph.setdefault(u, []).append((v, pp0_uv))
        graph.setdefault(v, [])

    return graph


# ============================================================
# 6. Example usage
# ============================================================

if __name__ == "__main__":
    # Example directed network.
    edges = [
        (0, 1),
        (0, 2),
        (1, 3),
        (1, 4),
        (2, 4),
        (2, 5),
        (3, 6),
        (4, 6),
        (4, 7),
        (5, 7),
    ]

    graph = assign_weighted_cascade_probabilities(edges)

    T = 5
    alpha = 0.1
    k = 2

    # Estimate influence of a fixed seed set.
    seeds = {0}
    influence = estimate_influence(
        graph=graph, seeds=seeds, T=T, alpha=alpha, num_simulations=1000, seed=1
    )

    print(f"Seed set: {seeds}")
    print(f"Estimated CT-IC influence: {influence:.3f}")

    # Greedy seed selection.
    selected = greedy_ctic(graph=graph, k=k, T=T, alpha=alpha, num_simulations=500, seed=2)

    print(f"Selected seeds: {selected}")
