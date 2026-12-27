"""
CT-IC: Continuously activated and Time-restricted Independent Cascade model.

Model summary
-------------
Given a directed graph G = (V, E) with base edge probabilities pp0(u, v) and
a time horizon T:
  * Every seed is activated at time 0.
  * At each step t = 1, ..., T, every currently-active node u tries to
    activate each of its still-inactive out-neighbors v with probability
        pp_{t - t_u - 1}(u, v) = pp0(u, v) * f_uv(t - t_u - 1)
    where t_u is u's activation time. We use f_uv(x) = exp(-alpha_u * x).
  * IC is recovered with alpha_u -> infinity and T = |V|.

This module provides:
    wc_probabilities(graph)            Weighted-Cascade base probabilities.
    simulate(...)                       One Monte Carlo cascade.
    estimate_spread(...)                Mean spread over MC simulations.
    exact_path_spread(...)              Exact spread along one simple directed
                                        path (matrix-product formula, Eq. 1
                                        from the paper).

    random_seeds(...)                   Uniform-random seed selection.
    max_degree_seeds(...)               Highest out-degree seed selection.
    celf_greedy(...)                    Greedy with CELF lazy-forward.
    ct_ipa(...)                         Path-enumeration heuristic in the
                                        spirit of CT-IPA (simplified).
"""

from __future__ import annotations

import heapq
import math
import multiprocessing
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Propagation probabilities
# ---------------------------------------------------------------------------
def wc_probabilities(graph: nx.DiGraph) -> Dict[Tuple, float]:
    """Weighted Cascade: pp0(u, v) = 1 / in_degree(v) for each directed edge.

    This is the assignment used in the CT-IC paper's experiments (also
    standard in Kempe-Kleinberg-Tardos 2003 for the IC family).
    """
    if not graph.is_directed():
        raise ValueError("CT-IC expects a directed graph (use graph.to_directed()).")
    pp0: Dict[Tuple, float] = {}
    for u, v in graph.edges():
        d = graph.in_degree(v)
        pp0[(u, v)] = 1.0 / d if d > 0 else 0.0
    return pp0


def _alpha_lookup(alpha: Union[float, Dict]):
    """Resolve `alpha` (scalar or dict-by-node) into a function of node u."""
    if isinstance(alpha, (int, float)):
        a = float(alpha)
        return lambda _u: a
    return lambda u: float(alpha.get(u, 0.0))


# ---------------------------------------------------------------------------
# Monte Carlo simulator
# ---------------------------------------------------------------------------
def simulate(
    graph: nx.DiGraph,
    seeds: Iterable,
    alpha: Union[float, Dict],
    T: int,
    pp0: Dict[Tuple, float],
    rng: Optional[np.random.Generator] = None,
) -> Dict:
    """Run one CT-IC cascade and return {node: activation_time}.

    Per-step semantics:
      For each (active u, inactive v), the probability that *this step's*
      try succeeds is
          p(u, v, step) = pp0(u, v) * exp(-alpha_u * (step - t_u - 1)).
      Multiple u's may try the same v in the same step; v is activated if at
      least one try succeeds. We aggregate as 1 - prod(1 - p) and roll once
      per inactive v per step — distributionally equivalent and faster.

    Parameters
    ----------
    graph
        Directed networkx graph.
    seeds
        Iterable of seed node IDs (initial actives at time 0).
    alpha
        Per-source decay rate. Either a scalar (applied to all nodes) or a
        dict mapping node -> alpha_u. alpha = 0 means no decay; alpha -> inf
        approaches IC behavior.
    T
        Time horizon (number of steps to simulate). The cascade runs for
        exactly T steps; we don't early-exit even when no activations occur
        in a given step, because future steps still have non-zero probability
        unless alpha is very large.
    pp0
        Base probabilities: dict (u, v) -> pp0(u, v). Missing edges are 0.
    rng
        numpy Generator for reproducibility. Defaults to a fresh one.

    Returns
    -------
    activation_time : dict
        Maps each activated node to the time step it was activated. Seeds
        have time 0.
    """
    if rng is None:
        rng = np.random.default_rng()
    alpha_of = _alpha_lookup(alpha)

    activation_time: Dict = {s: 0 for s in seeds}
    active = set(activation_time)

    for t in range(1, T + 1):
        # Aggregate (1 - p) products per inactive target across all sources.
        survives: Dict = {}
        for u in active:
            t_u = activation_time[u]
            offset = t - t_u - 1  # = s - 1 in paper notation, >= 0
            au = alpha_of(u)
            decay = math.exp(-au * offset) if au > 0 else 1.0
            if decay == 0.0:
                continue  # this source has died out
            for v in graph.successors(u):
                if v in active:
                    continue
                p = pp0.get((u, v), 0.0) * decay
                if p <= 0.0:
                    continue
                survives[v] = survives.get(v, 1.0) * (1.0 - p)

        if not survives:
            continue

        # One Bernoulli per inactive target.
        targets = list(survives.keys())
        rolls = rng.random(len(targets))
        for v, roll in zip(targets, rolls):
            if roll < 1.0 - survives[v]:
                activation_time[v] = t
                active.add(v)

    return activation_time


def estimate_spread(
    graph: nx.DiGraph,
    seeds: Sequence,
    alpha: Union[float, Dict],
    T: int,
    pp0: Dict[Tuple, float],
    num_simulations: int = 1000,
    seed: Optional[int] = None,
    n_jobs: int = 1,
) -> float:
    """Mean number of activated nodes (including seeds) across MC simulations.

    For multiprocessing, set n_jobs > 1. The work is partitioned by MC run.
    `seed` controls reproducibility of the whole experiment.
    """
    seeds = list(seeds)  # tuples are easier to pickle for workers
    base_ss = np.random.SeedSequence(seed)
    child = base_ss.spawn(num_simulations)
    child_seeds = [int(c.generate_state(1)[0]) for c in child]

    if n_jobs == 1:
        sizes = [
            len(simulate(graph, seeds, alpha, T, pp0, rng=np.random.default_rng(s)))
            for s in child_seeds
        ]
        return sum(sizes) / num_simulations

    work = [(graph, seeds, alpha, T, pp0, s) for s in child_seeds]
    with multiprocessing.Pool(n_jobs) as pool:
        sizes = pool.starmap(_sim_size, work, chunksize=max(1, num_simulations // (4 * n_jobs)))
    return sum(sizes) / num_simulations


def _sim_size(graph, seeds, alpha, T, pp0, rng_seed):
    return len(simulate(graph, seeds, alpha, T, pp0, rng=np.random.default_rng(rng_seed)))


# ---------------------------------------------------------------------------
# Exact spread along a simple directed path (Lee/Kim/Yu Eq. 1)
# ---------------------------------------------------------------------------
def _edge_matrix(pp0_uv: float, alpha_u: float, T: int) -> np.ndarray:
    """Build the upper-triangular C_{uv} matrix from the paper.

    C[i, j] = c_uv^{(j - i)} for j > i, else 0.
    c_uv^{(s)} = pp_{s-1}(u, v) * prod_{j=0}^{s-2} (1 - pp_j(u, v)).
    Shape is (T+1) x (T+1), with axis i indexing arrival time at u and
    axis j arrival time at v (both in 0..T).
    """
    C = np.zeros((T + 1, T + 1), dtype=float)
    if pp0_uv <= 0.0:
        return C
    # Pre-compute pp_k(u,v) = pp0 * exp(-alpha_u * k) for k = 0..T-1
    # The largest offset we ever use is T-1 (when i=0, j=T -> s=T -> uses pp_{T-1}).
    pp = np.array([pp0_uv * math.exp(-alpha_u * k) for k in range(T)])
    pp = np.clip(pp, 0.0, 1.0)
    # c_uv^{(s)} for s = 1..T
    # c_uv^{(s)} = pp_{s-1} * prod_{j=0}^{s-2} (1 - pp_j)
    one_minus = 1.0 - pp
    cum = np.concatenate([[1.0], np.cumprod(one_minus[:-1])])  # cum[s-1] = prod_{j=0}^{s-2}(1-pp_j)
    c = pp * cum  # c[s-1] = c_uv^{(s)} for s = 1..T
    # Fill upper triangle: C[i, j] = c[j - i - 1] for j > i, with j - i <= T
    for offset in range(1, T + 1):
        # diagonal at distance `offset`: positions (0, offset), (1, offset+1), ...
        idx = np.arange(T + 1 - offset)
        C[idx, idx + offset] = c[offset - 1]
    return C


def exact_path_spread(
    path: Sequence,
    pp0: Dict[Tuple, float],
    alpha: Union[float, Dict],
    T: int,
) -> float:
    """Exact probability that the *first* node of `path` activates the last
    one within T steps, assuming activation can flow only along this path.

    This is Equation (1) in the paper: inf_p(u, v) = [1, 0, ..., 0] *
    prod_i C_{u_i u_{i+1}} * [1, 1, ..., 1]^T.

    Useful as a building block for path-enumeration heuristics like CT-IPA,
    and as a sanity oracle on toy graphs.
    """
    if len(path) < 2:
        return 1.0 if len(path) == 1 else 0.0
    alpha_of = _alpha_lookup(alpha)
    M = np.eye(T + 1)
    for u, v in zip(path[:-1], path[1:]):
        p = pp0.get((u, v), 0.0)
        if p <= 0.0:
            return 0.0
        M = M @ _edge_matrix(p, alpha_of(u), T)
    # Initial: u activated at time 0 (i.e. ap(u)=[1, 0, ..., 0])
    # Output: sum of ap(v, 0..T) = row * ones
    ones = np.ones(T + 1)
    e0 = np.zeros(T + 1)
    e0[0] = 1.0
    return float(e0 @ M @ ones)


# ---------------------------------------------------------------------------
# Seed selection — baselines
# ---------------------------------------------------------------------------
def random_seeds(graph: nx.DiGraph, k: int, rng: Optional[np.random.Generator] = None) -> List:
    """Pick k distinct nodes uniformly at random."""
    if rng is None:
        rng = np.random.default_rng()
    nodes = list(graph.nodes())
    if k > len(nodes):
        raise ValueError(f"k={k} exceeds |V|={len(nodes)}")
    idx = rng.choice(len(nodes), size=k, replace=False)
    return [nodes[i] for i in idx]


def max_degree_seeds(graph: nx.DiGraph, k: int) -> List:
    """Pick k nodes with highest out-degree (ties broken by node id)."""
    deg = sorted(graph.out_degree(), key=lambda kv: (-kv[1], kv[0]))
    return [u for u, _ in deg[:k]]


# ---------------------------------------------------------------------------
# Seed selection — CELF greedy
# ---------------------------------------------------------------------------
def celf_greedy(
    graph: nx.DiGraph,
    k: int,
    T: int,
    alpha: Union[float, Dict],
    pp0: Dict[Tuple, float],
    num_simulations: int = 1000,
    seed: Optional[int] = None,
    n_jobs: int = 1,
    verbose: bool = False,
) -> List:
    """Greedy seed selection with Leskovec et al.'s CELF lazy-forward.

    Exploits submodularity (proved for CT-IC in the paper): a candidate's
    marginal gain can only decrease as more seeds are added. We keep a
    max-heap of (cached_gain, node), and re-evaluate a candidate only when
    it bubbles to the top with a stale cache. Worst case still O(k|V|) MC
    evaluations, but in practice closer to O(|V| + k log |V|) re-evals.
    """
    nodes = list(graph.nodes())
    seeds: List = []
    base_spread = 0.0  # spread of empty seed set is 0

    # First pass: marginal of each singleton.
    heap: List[Tuple[float, int, object]] = []
    for i, v in enumerate(nodes):
        spread = estimate_spread(
            graph, [v], alpha, T, pp0, num_simulations=num_simulations, seed=seed, n_jobs=n_jobs
        )
        # Push negative so heapq (min-heap) acts as max-heap on gain.
        heapq.heappush(heap, (-(spread - base_spread), i, v))
    if verbose:
        print(f"[CELF] first-pass done, |heap|={len(heap)}")

    while heap and len(seeds) < k:
        _, i, v = heapq.heappop(heap)
        # Re-evaluate against the current seed set.
        new_spread = estimate_spread(
            graph,
            seeds + [v],
            alpha,
            T,
            pp0,
            num_simulations=num_simulations,
            seed=seed,
            n_jobs=n_jobs,
        )
        true_gain = new_spread - base_spread
        if not heap or true_gain >= -heap[0][0]:
            # Optimal at this iteration.
            seeds.append(v)
            base_spread = new_spread
            if verbose:
                print(f"[CELF] picked {v!r}, gain={true_gain:.3f}, |S|={len(seeds)}")
        else:
            heapq.heappush(heap, (-true_gain, i, v))

    return seeds


# ---------------------------------------------------------------------------
# Seed selection — CT-IPA (simplified, in the spirit of Kim et al. 2012)
# ---------------------------------------------------------------------------
def _enumerate_critical_paths(
    graph: nx.DiGraph,
    source,
    pp0: Dict[Tuple, float],
    alpha_of,
    T: int,
    theta: float,
) -> Dict:
    """BFS-style enumeration of simple paths from `source` whose path-spread
    exceeds `theta`. Returns a dict target -> list of path-spread values.

    We carry the running matrix product M along each path prefix. Whenever
    extending by an edge drops the path-spread below theta, we prune. Since
    spread can only decrease (each C is sub-stochastic in row-sum), pruning
    is sound.
    """
    one = np.ones(T + 1)
    e0 = np.zeros(T + 1)
    e0[0] = 1.0

    # Per-target list of independent path-spreads.
    contributions: Dict = {}
    # Matrices cached per edge — they only depend on (pp0(u,v), alpha_u, T).
    edge_M_cache: Dict[Tuple, np.ndarray] = {}

    def get_edge_M(u, v):
        key = (u, v)
        M = edge_M_cache.get(key)
        if M is None:
            M = _edge_matrix(pp0.get(key, 0.0), alpha_of(u), T)
            edge_M_cache[key] = M
        return M

    # Each frontier item: (current_node, vector ap(current), set_of_visited)
    # We carry the actual probability vector (1 x T+1) rather than the full
    # matrix, since at the start ap(source) = e0 and we just right-multiply.
    stack = [(source, e0.copy(), frozenset({source}))]
    while stack:
        u, ap_u, visited = stack.pop()
        for v in graph.successors(u):
            if v in visited:
                continue
            ap_v = ap_u @ get_edge_M(u, v)
            spread = float(ap_v @ one)
            if spread < theta:
                continue
            contributions.setdefault(v, []).append(spread)
            stack.append((v, ap_v, visited | {v}))
    return contributions


def ct_ipa(
    graph: nx.DiGraph,
    k: int,
    T: int,
    alpha: Union[float, Dict],
    pp0: Dict[Tuple, float],
    theta: float = 1.0 / 32,
    verbose: bool = False,
) -> List:
    """Path-enumeration heuristic for CT-IC, in the spirit of CT-IPA.

    Selects seeds one at a time, greedily maximizing the deterministic
    estimate of influence spread computed by summing per-target
    *independent-path* contributions: assuming independence among the
    critical paths from a source to a target,
        Pr[target activated by source] = 1 - prod_p (1 - inf_p(source, target))
    and the total influence of the source is the sum of these across targets.

    Two simplifications relative to the paper:
      * We do path enumeration directly with threshold pruning (BFS-style),
        rather than reusing IPA's internal data structures. This is correct
        but slower than the published implementation on huge graphs.
      * Marginal-gain accounting for already-seeded nodes is approximate: we
        subtract the contribution of paths whose target is already a seed,
        but we do not re-run path enumeration with seeds excluded. This is a
        common shortcut in IPA-family algorithms.

    Reference for the simplification: J. Kim, S.-K. Kim, H. Yu,
    "Scalable and parallelizable processing of influence maximization for
    large-scale social networks" (POSTECH TR, 2012).
    """
    if theta <= 0:
        raise ValueError("theta must be > 0")
    alpha_of = _alpha_lookup(alpha)

    # Pre-compute per-source contributions to every target.
    if verbose:
        print(f"[CT-IPA] enumerating critical paths (theta={theta}) ...")
    src_contrib: Dict = {}  # u -> dict(target -> list of path-spreads)
    for u in graph.nodes():
        src_contrib[u] = _enumerate_critical_paths(graph, u, pp0, alpha_of, T, theta)
    if verbose:
        total_paths = sum(len(v) for d in src_contrib.values() for v in d.values())
        print(f"[CT-IPA]   {total_paths} surviving paths across all sources")

    # IPA-style: source's total spread is itself + sum_{target} (1 - prod(1 - inf_p))
    def source_total(u, exclude_targets: set) -> float:
        total = 1.0  # u itself
        for tgt, spreads in src_contrib[u].items():
            if tgt in exclude_targets:
                continue
            prod = 1.0
            for s in spreads:
                prod *= 1.0 - s
            total += 1.0 - prod
        return total

    seeds: List = []
    chosen_targets: set = set()
    for step in range(k):
        # Score each remaining candidate by its marginal source_total.
        best_u, best_score = None, -1.0
        for u in graph.nodes():
            if u in seeds:
                continue
            score = source_total(u, exclude_targets=chosen_targets | set(seeds))
            if score > best_score:
                best_score = score
                best_u = u
        seeds.append(best_u)
        chosen_targets.update(src_contrib[best_u].keys())
        if verbose:
            print(f"[CT-IPA] pick #{step + 1}: {best_u!r} (estimated +{best_score:.3f})")

    return seeds
