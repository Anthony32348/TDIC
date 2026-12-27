import math
import random
from typing import Dict, List, Optional, Set, Tuple

Node = int
Graph = Dict[Node, List[Tuple[Node, float]]]
# graph[u] = [(v, p_uv), ...]

# ============================================================
# 1. Dynamic Independent Cascade Model: DIC
# ============================================================


def decay(t: int, c: float) -> float:
    return math.exp(-c * t)


def simulate_dic(
    graph: Graph, seeds: Set[Node], deadline: int, c: float, rng: Optional[random.Random] = None
) -> Dict[Node, int]:
    """
    Simulate one run of the Dynamic Independent Cascade model.

    In traditional IC, only newly activated nodes get one chance to
    activate neighbors. In DIC, every active node can repeatedly try
    to activate inactive neighbors until the deadline, with decaying
    probability.

    Parameters
    ----------
    graph:
        Directed graph with edge probability p_uv.
    seeds:
        Initial active nodes.
    deadline:
        Maximum diffusion time.
    c:
        Decay parameter in f(t)=exp(-ct).
    rng:
        Optional random generator.

    Returns
    -------
    activation_time:
        Dictionary mapping each activated node to its activation time.
    """
    if rng is None:
        rng = random.Random()

    activation_time = {s: 0 for s in seeds}
    active = set(seeds)

    for t in range(deadline + 1):
        newly_active = set()

        # In DIC, all active nodes can keep trying.
        for u in list(active):
            t_u = activation_time[u]

            for v, p_uv in graph.get(u, []):
                if v in active or v in newly_active:
                    continue

                age = t - t_u
                if age < 0:
                    continue

                prob = p_uv * decay(age, c)

                if rng.random() <= prob:
                    newly_active.add(v)

        for v in newly_active:
            activation_time[v] = t + 1

        active.update(newly_active)

    return activation_time


# ============================================================
# 2. Competitive DIC Model: CDIC
# ============================================================


def simulate_cdic(
    graph: Graph,
    rumor_seeds: Set[Node],
    truth_seeds: Set[Node],
    deadline: int,
    c: float,
    rng: Optional[random.Random] = None,
) -> Tuple[Dict[Node, int], Dict[Node, int]]:
    """
    Simulate one run of Competitive DIC.

    States:
        R-active: activated by rumor
        T-active: activated by truth
        inactive

    Rule:
        - If rumor arrives earlier, node becomes R-active.
        - If truth arrives earlier, node becomes T-active.
        - If both arrive at the same time, truth dominates.

    Returns
    -------
    rumor_time:
        node -> rumor activation time
    truth_time:
        node -> truth activation time
    """
    if rng is None:
        rng = random.Random()

    rumor_time = {s: 0 for s in rumor_seeds}
    truth_time = {s: 0 for s in truth_seeds}

    rumor_active = set(rumor_seeds)
    truth_active = set(truth_seeds)

    # Seeds should not overlap.
    for s in rumor_seeds & truth_seeds:
        raise ValueError(f"Node {s} appears in both rumor and truth seeds.")

    for t in range(deadline + 1):
        rumor_candidates = set()
        truth_candidates = set()

        # Rumor trials
        for u in list(rumor_active):
            t_u = rumor_time[u]

            for v, p_uv in graph.get(u, []):
                if v in rumor_active or v in truth_active:
                    continue

                age = t - t_u
                if age < 0:
                    continue

                prob = p_uv * decay(age, c)

                if rng.random() <= prob:
                    rumor_candidates.add(v)

        # Truth trials
        for u in list(truth_active):
            t_u = truth_time[u]

            for v, p_uv in graph.get(u, []):
                if v in rumor_active or v in truth_active:
                    continue

                age = t - t_u
                if age < 0:
                    continue

                prob = p_uv * decay(age, c)

                if rng.random() <= prob:
                    truth_candidates.add(v)

        # Truth dominates if both arrive at the same time.
        for v in truth_candidates:
            truth_time[v] = t + 1
            truth_active.add(v)

        for v in rumor_candidates:
            if v not in truth_active:
                rumor_time[v] = t + 1
                rumor_active.add(v)

    return rumor_time, truth_time


# ============================================================
# 3. Saved nodes / protection objective
# ============================================================


def saved_nodes_once(
    graph: Graph,
    rumor_seeds: Set[Node],
    truth_seeds: Set[Node],
    deadline: int,
    c: float,
    rng: Optional[random.Random] = None,
) -> Set[Node]:
    """
    Compute saved nodes in one Monte Carlo simulation.

    A node is saved if:
    1. It would be rumor-active before deadline without truth.
    2. It becomes truth-active before deadline when truth competes.
    """
    if rng is None:
        rng = random.Random()

    # Use separate random streams for fair comparison.
    seed_state = rng.getstate()

    rng.setstate(seed_state)
    rumor_only = simulate_dic(graph=graph, seeds=rumor_seeds, deadline=deadline, c=c, rng=rng)

    rng.setstate(seed_state)
    rumor_time, truth_time = simulate_cdic(
        graph=graph,
        rumor_seeds=rumor_seeds,
        truth_seeds=truth_seeds,
        deadline=deadline,
        c=c,
        rng=rng,
    )

    saved = set()

    for v, t_rumor_only in rumor_only.items():
        if t_rumor_only <= deadline:
            if v in truth_time and truth_time[v] <= deadline:
                saved.add(v)

    return saved


def estimate_saved_nodes(
    graph: Graph,
    rumor_seeds: Set[Node],
    truth_seeds: Set[Node],
    deadline: int,
    c: float,
    num_simulations: int = 1000,
    seed: int = 42,
) -> float:
    """
    Estimate sigma(S+, d), the expected number of saved nodes.
    """
    rng = random.Random(seed)
    total_saved = 0

    for _ in range(num_simulations):
        saved = saved_nodes_once(
            graph=graph,
            rumor_seeds=rumor_seeds,
            truth_seeds=truth_seeds,
            deadline=deadline,
            c=c,
            rng=rng,
        )
        total_saved += len(saved)

    return total_saved / num_simulations


# ============================================================
# 4. Greedy deadline-aware misinformation prevention
# ============================================================


def all_nodes(graph: Graph) -> Set[Node]:
    nodes = set(graph.keys())
    for u in graph:
        for v, _ in graph[u]:
            nodes.add(v)
    return nodes


def greedy_truth_selection(
    graph: Graph,
    rumor_seeds: Set[Node],
    k: int,
    deadline: int,
    c: float,
    num_simulations: int = 500,
    seed: int = 42,
) -> Set[Node]:
    """
    Greedy algorithm for the DMP problem.

    Select k truth seeds S+ to maximize the expected number of saved nodes.

    This corresponds to the paper's greedy baseline:
        choose the node with largest marginal gain at each step.
    """
    nodes = all_nodes(graph)
    candidates = nodes - rumor_seeds

    truth_seeds = set()
    current_score = 0.0

    for i in range(k):
        best_node = None
        best_score = -1.0
        best_gain = -1.0

        for v in candidates - truth_seeds:
            trial_truth = truth_seeds | {v}

            score = estimate_saved_nodes(
                graph=graph,
                rumor_seeds=rumor_seeds,
                truth_seeds=trial_truth,
                deadline=deadline,
                c=c,
                num_simulations=num_simulations,
                seed=seed,
            )

            gain = score - current_score

            if gain > best_gain:
                best_node = v
                best_score = score
                best_gain = gain

        truth_seeds.add(best_node)
        current_score = best_score

        print(
            f"Step {i + 1}: selected truth seed {best_node}, "
            f"estimated saved nodes = {current_score:.3f}, "
            f"marginal gain = {best_gain:.3f}"
        )

    return truth_seeds


# ============================================================
# 5. Example
# ============================================================

if __name__ == "__main__":
    # Example directed network:
    # edge u -> v has initial influence probability p_uv.
    graph = {
        0: [(1, 0.5), (2, 0.4)],
        1: [(3, 0.5), (4, 0.3)],
        2: [(4, 0.6), (5, 0.2)],
        3: [(6, 0.5)],
        4: [(6, 0.4), (7, 0.3)],
        5: [(7, 0.5)],
        6: [],
        7: [],
    }

    rumor_seeds = {0}
    deadline = 4
    c = 0.4
    k = 2

    # Estimate saved nodes for a given truth seed set.
    truth_seeds = {2}

    saved_estimate = estimate_saved_nodes(
        graph=graph,
        rumor_seeds=rumor_seeds,
        truth_seeds=truth_seeds,
        deadline=deadline,
        c=c,
        num_simulations=1000,
        seed=1,
    )

    print(f"Truth seeds: {truth_seeds}")
    print(f"Estimated saved nodes: {saved_estimate:.3f}")

    # Greedy truth-seed selection.
    selected_truth = greedy_truth_selection(
        graph=graph,
        rumor_seeds=rumor_seeds,
        k=k,
        deadline=deadline,
        c=c,
        num_simulations=500,
        seed=2,
    )

    print(f"Selected truth seeds: {selected_truth}")
