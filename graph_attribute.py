"""Write the social graph statistics for Table 1."""

import argparse

import networkx as nx

from experiments.graphs import DATA, GRAPHS, load_graph


def graph_statistics(dataset="yelp", data_dir=DATA):
    graph = load_graph(dataset, data_dir)
    stats = {
        "dataset": dataset,
        "number of nodes": len(graph),
        "number of edges": graph.number_of_edges(),
        "avg degree of nodes": 2 * graph.number_of_edges() / len(graph),
        "max degree": max(d for _, d in graph.degree()),
        "density": nx.density(graph),
    }
    with open(f"socialnetwork_{dataset}.dat", "w") as output:
        for key, value in stats.items():
            print(f"{key}: {value}", file=output)
            print(f"{key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=", ".join(GRAPHS))
    for name in parser.parse_args().datasets or ["yelp", "lastfm", "hept"]:
        if name not in GRAPHS:
            parser.error(f"unknown dataset {name}")
        graph_statistics(name)
