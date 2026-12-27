"""Generate the figures directly from the current experiment outputs."""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def finish(fig, filename):
    fig.savefig(filename, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(filename)


def spread(dataset, random_file, optimized_file, *, decay, seed_count, wide=False):
    random_xy = np.loadtxt(random_file, unpack=True, ndmin=2)
    optimized_xy = np.loadtxt(optimized_file, unpack=True, ndmin=2)
    fig, ax = plt.subplots(figsize=(5, 5) if decay and not wide else (8, 6))
    ax.plot(*random_xy, color="b", label="Random")
    ax.plot(*optimized_xy, color="r", label="Optimized")
    ax.set_xlabel("#seeds" if decay else "$p$", fontsize=None if wide else 16)
    ax.set_ylabel("Influence Spread", fontsize=None if wide else 16)
    ax.set_title(dataset, fontsize=None if wide else 20)
    if not wide:
        ax.tick_params(axis="x", labelsize=12)
        ax.tick_params(axis="y", labelsize=12, colors="#0d47a1")
    ax.legend(fontsize=None if wide else 14)
    suffix = (
        "IM" if wide else (f"TDIC_{seed_count}_seeds" if decay else f"Uniform_{seed_count}_seeds")
    )
    finish(fig, f"{dataset}_{suffix}.pdf")


def frequencies(name):
    with name.open() as source:
        counts = Counter(int(line) for line in source)
    total = counts.total()
    return list(counts), [n / total for n in counts.values()]


def degrees(dataset, real_file, tdic_file, weighted_file, uniform_files):
    real = frequencies(real_file)
    plots = {
        "TDIC": ("TDIC", [tdic_file]),
        "INDEGREE": ("IC (in-degree)", [weighted_file]),
        "UNIFORM": ("IC (uniform)", uniform_files),
    }
    for suffix, (title, files) in plots.items():
        uniform = suffix == "UNIFORM"
        series = [frequencies(path) for path in files]
        fig, ax = plt.subplots(figsize=(5, 6))
        ax.scatter(*real, color="red", marker="s", label="Real")
        for i, xy in enumerate(series):
            label = ("$p=0.01$", "$p=0.05$", "$p=0.10$")[i] if uniform else "Artificial"
            ax.scatter(*xy, color=("blue", "green", "yellow")[i], marker=">v^"[i], label=label)
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Degree",
            ylabel="Relative Frequency",
            title=f"{dataset} - {title}",
        )
        ax.set_xticks([1, 10, 100, 1000, 10000] + ([100000] if uniform else []))
        ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.legend()
        finish(fig, f"{dataset}_{suffix}.pdf")


def correlation(dataset, path):
    xy = np.loadtxt(path, unpack=True, ndmin=2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(*xy, marker=">", color="b", label=dataset)
    ax.set_xlabel("beta", fontsize=16)
    ax.set_ylabel("SC", fontsize=16)
    ax.set_title(dataset, fontsize=20)
    ax.set(xscale="log", xlim=(0.01, 1), ylim=(-0.1, 0.9))
    ax.tick_params(axis="x", labelsize=14)
    ax.tick_params(axis="y", labelsize=14, colors="#0d47a1")
    finish(fig, f"Beta_spearman_{dataset}.pdf")
