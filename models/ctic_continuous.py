import heapq
import math
import random
from typing import Callable, Dict, List, Set, Tuple

Node = int
Graph = Dict[Node, List[Tuple[Node, float]]]
# graph[u] = [(v, rate_or_param), ...]


# ============================================================
# 1. Transmission-time samplers
# ============================================================


def sample_exponential(rate: float) -> float:
    """
    Sample transmission time from exponential distribution.
    f(tau) = rate * exp(-rate * tau)
    Larger rate means faster transmission.
    """
    if rate <= 0:
        return math.inf
    return random.expovariate(rate)


def sample_weibull(scale: float, shape: float = 1.5) -> float:
    """
    Sample transmission time from Weibull distribution.
    This is optional. The CTIC framework allows arbitrary
    edge-level transmission-time distributions.
    """
    if scale <= 0 or shape <= 0:
        return math.inf
    u = random.random()
    return scale * (-math.log(1 - u)) ** (1 / shape)


# ============================================================
# 2. One continuous-time diffusion simulation
# ============================================================


def simulate_ctic(
    graph: Graph,
    sources: Set[Node],
    T: float,
    transmission_sampler: Callable[[float], float] = sample_exponential,
) -> Dict[Node, float]:
    """
    Simulate one Continuous-Time Independent Cascade process.

    Parameters
    ----------
    graph:
        Directed graph. graph[u] = [(v, param), ...]
    sources:
        Initial infected nodes.
    T:
        Time window.
    transmission_sampler:
        Function used to sample transmission delay on each edge.

    Returns
    -------
    infection_time:
        Dictionary mapping infected node -> infection time.
    """

    infection_time = {s: 0.0 for s in sources}
    pq = []

    for s in sources:
        heapq.heappush(pq, (0.0, s))

    while pq:
        current_time, u = heapq.heappop(pq)

        if current_time > T:
            break

        if current_time > infection_time[u]:
            continue

        for v, param in graph.get(u, []):
            delay = transmission_sampler(param)
            new_time = current_time + delay

            if new_time <= T and new_time < infection_time.get(v, math.inf):
                infection_time[v] = new_time
                heapq.heappush(pq, (new_time, v))

    return infection_time


# ============================================================
# 3. Monte Carlo influence estimation
# ============================================================


def estimate_influence(
    graph: Graph,
    sources: Set[Node],
    T: float,
    num_simulations: int = 1000,
    transmission_sampler: Callable[[float], float] = sample_exponential,
) -> float:
    """
    Estimate influence:

        sigma(A; T) = E[N(A; T)]

    where N(A; T) is the number of nodes infected before time T.
    """

    total_spread = 0

    for _ in range(num_simulations):
        infected = simulate_ctic(
            graph=graph, sources=sources, T=T, transmission_sampler=transmission_sampler
        )
        total_spread += len(infected)

    return total_spread / num_simulations


# ============================================================
# 4. Greedy influence maximization
# ============================================================


def greedy_influence_maximization(
    graph: Graph,
    budget: int,
    T: float,
    num_simulations: int = 500,
    transmission_sampler: Callable[[float], float] = sample_exponential,
) -> Tuple[Set[Node], float]:
    """
    Greedy algorithm for influence maximization.

    Selects source set A with |A| <= budget to approximately maximize:

        sigma(A; T)

    This follows the standard submodular greedy idea.
    """

    all_nodes = set(graph.keys())
    for u in graph:
        for v, _ in graph[u]:
            all_nodes.add(v)

    selected = set()
    current_influence = 0.0

    for step in range(budget):
        best_node = None
        best_gain = -1.0
        best_influence = current_influence

        for candidate in all_nodes - selected:
            trial_sources = selected | {candidate}

            influence = estimate_influence(
                graph=graph,
                sources=trial_sources,
                T=T,
                num_simulations=num_simulations,
                transmission_sampler=transmission_sampler,
            )

            marginal_gain = influence - current_influence

            if marginal_gain > best_gain:
                best_gain = marginal_gain
                best_node = candidate
                best_influence = influence

        selected.add(best_node)
        current_influence = best_influence

        print(
            f"Step {step + 1}: selected node {best_node}, "
            f"influence = {current_influence:.4f}, "
            f"gain = {best_gain:.4f}"
        )

    return selected, current_influence


# ============================================================
# 5. Example usage
# ============================================================

if __name__ == "__main__":
    # Directed graph:
    # u -> v with exponential transmission rate alpha_uv
    graph = {
        0: [(1, 0.8), (2, 0.5)],
        1: [(3, 0.6), (4, 0.3)],
        2: [(4, 0.9)],
        3: [(5, 0.7)],
        4: [(5, 0.4)],
        5: [],
    }

    T = 5.0
    sources = {0}

    influence = estimate_influence(graph=graph, sources=sources, T=T, num_simulations=1000)

    print(f"Estimated influence of {sources}: {influence:.4f}")

    selected, spread = greedy_influence_maximization(
        graph=graph, budget=2, T=T, num_simulations=500
    )

    print(f"Selected seed set: {selected}")
    print(f"Estimated influence: {spread:.4f}")
