"""Write user and item statistics for Table 2."""

import argparse
from pathlib import Path

INPUTS = {"lastfm": ("user_artists.dat", "\t"), "yelp": ("links.dat", " ")}


def get_bip_graph_attribute(dataset="lastfm", directory=Path.cwd()):
    filename, separator = INPUTS[dataset]
    users, items = set(), set()
    links = 0
    with open(directory / filename) as source:
        for line in source:
            user, item, *_ = line.rstrip("\n").split(separator)
            users.add(user)
            items.add(item)
            links += 1

    stats = {
        "dataset": dataset,
        "user num": len(users),
        "item num": len(items),
        "avg item degree": links / len(items),
        "link num": links,
    }
    with open(f"bipgraph_{dataset}.dat", "w") as output:
        for key, value in stats.items():
            print(f"{key}: {value}", file=output)
            print(f"{key}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=INPUTS)
    get_bip_graph_attribute(parser.parse_args().dataset)
