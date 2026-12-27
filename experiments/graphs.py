"""Whitespace-separated social edge lists, with one edge per line."""

from pathlib import Path

import networkx as nx

DATA = Path(__file__).resolve().parents[1] / "data"
GRAPHS = {
    "yelp": Path("yelp/friends_giant.dat"),
    "lastfm": Path("lastFM/user_friends.dat"),
    "hept": Path("hept/hept_giant.txt"),
}
REAL_DEGREES = {
    "yelp": Path("yelp/real_yelp_item_degree.dat"),
    "lastfm": Path("lastFM/real_lastFM_artist_degree.dat"),
}


def load_graph(dataset, data_dir=DATA):
    return nx.read_edgelist(data_dir / GRAPHS[dataset], data=False)
