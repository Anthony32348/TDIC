"""Compare headerless degree files using the original histogram boundaries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy, spearmanr


def read_degree(input_file):
    return np.loadtxt(input_file, ndmin=1)


def histograms(first, second, *, smaller_max=False):
    low = min(first.min(), second.min())
    high = max(first.max(), second.max())
    count = min(first.max(), second.max()) if smaller_max else high
    bins = np.linspace(low - 1e-4, high - 1e-4, num=int(count))
    return tuple(pd.cut(arr, bins).value_counts().values / len(arr) for arr in (first, second))


def JS_div(first, second):
    p, q = histograms(first, second, smaller_max=True)
    midpoint = (p + q) / 2
    return (entropy(p, midpoint) + entropy(q, midpoint)) / 2


def KL_div(first, second):
    return entropy(*histograms(first, second))


def spearman_correlation(first, second):
    return spearmanr(*histograms(first, second))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("real", type=Path)
    parser.add_argument("artificial", type=Path, nargs="+")
    args = parser.parse_args()
    real = read_degree(args.real)
    for path in args.artificial:
        print(path.name, spearman_correlation(real, read_degree(path)))
