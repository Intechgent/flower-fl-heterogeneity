"""Poster figures: TORSO accuracy per round, the CIFAR-10 skew panel, and what each robot saw.

Reads the run results from ~/fl-heterogeneity-results and the crops from
~/.cache/fl-heterogeneity, and saves three PNGs to results/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

RESULTS = Path.home() / "fl-heterogeneity-results"
CACHE = Path.home() / ".cache" / "fl-heterogeneity"
OUT = Path("results")

# Colours: text greys plus the first three slots of a colourblind-checked palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 13, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load_runs():
    """Group finished 30-round runs by setup -> array of accuracy curves, one row per seed."""
    groups = {}
    for f in RESULTS.glob("*.json"):
        run = json.loads(f.read_text())
        if len(run["rounds"]) != 31:   # skip short test runs
            continue
        cfg = run["config"]
        key = (cfg.get("dataset", "cifar10"), cfg["partitioner"], str(cfg["alpha"]), run["num_clients"])
        groups.setdefault(key, []).append([r["accuracy"] for r in run["rounds"]])
    return {key: np.array(curves) for key, curves in groups.items()}


def last5(curves):
    """Mean of the last 5 rounds for each seed -> (mean, lowest seed, highest seed)."""
    per_seed = curves[:, -5:].mean(axis=1)
    return per_seed.mean(), per_seed.min(), per_seed.max()


def plot_torso(runs):
    setups = [  # (setup key, label, colour)
        (("torso", "iid", "0.1", 1), "Centralised (all data pooled)", AQUA),
        (("torso", "iid", "0.1", 10), "Federated, data mixed", ORANGE),
        (("torso", "natural", "0.1", 10), "Federated, one client per robot", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = []
    for key, name, colour in setups:
        curves = runs[key]
        x = np.arange(curves.shape[1])
        ax.fill_between(x, curves.min(0), curves.max(0), color=colour, alpha=0.18, linewidth=0)
        ax.plot(x, curves.mean(0), color=colour, linewidth=2)
        labels.append([curves.mean(0)[-1], f"{name}  {last5(curves)[0]:.1%}", colour])

    # Name each line at its right end, nudged apart so the labels never overlap
    labels.sort(key=lambda lab: lab[0])
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 0.05)
    x_end = curves.shape[1] - 1
    for y, text, colour in labels:
        ax.plot([x_end + 0.8, x_end + 2.3], [y, y], color=colour, linewidth=3, clip_on=False)
        ax.text(x_end + 2.8, y, text, va="center", fontsize=12)

    ax.set_xlim(0, x_end)
    ax.set_ylim(0.2, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Training round")
    ax.set_ylabel("Accuracy on test crops")
    ax.set_title("TORSO-21: ball, robot, goalpost or background?", loc="left", fontsize=14)
    fig.text(0.01, -0.04, "Line = mean of 3 seeds, band = range across seeds. "
             "Numbers = mean of the last 5 rounds.", fontsize=10, color=MUTED)
    save(fig, "poster_torso.png")


def plot_cifar(runs):
    setups = [
        (("cifar10", "iid", "0.1", 10), "IID (no skew)"),
        (("cifar10", "dirichlet", "10", 10), "Dirichlet α = 10"),
        (("cifar10", "dirichlet", "0.5", 10), "Dirichlet α = 0.5"),
        (("cifar10", "dirichlet", "0.1", 10), "Dirichlet α = 0.1"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, (key, _) in enumerate(setups):
        mean, lo, hi = last5(runs[key])
        ax.plot([lo, hi], [i, i], color=MUTED, linewidth=2, solid_capstyle="round")
        ax.plot(mean, i, "o", color=TEXT, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi + 0.007, i, f"{mean:.1%}", va="center", fontsize=12)
    ax.set_yticks(range(len(setups)), [name for _, name in setups])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.spines["left"].set_visible(False)
    ax.invert_yaxis()
    ax.set_xlim(0.40, 0.66)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Accuracy (mean of last 5 rounds, 3 seeds; line = range)")
    ax.set_title("CIFAR-10: more label skew, lower accuracy", loc="left", fontsize=14)
    save(fig, "poster_cifar.png")


def plot_robot_data():
    data = torch.load(CACHE / "torso_train.pt")
    y, client = torch.as_tensor(data["y"]), torch.as_tensor(data["client"])
    n_classes = len(data["classes"])
    counts = np.stack([np.bincount(y[client == c].numpy(), minlength=n_classes)
                       for c in range(len(data["recordings"]))])

    fig, ax = plt.subplots(figsize=(5.6, 6))
    ax.imshow(counts, cmap=LinearSegmentedColormap.from_list("blues", BLUES), aspect="auto")
    for (r, c), n in np.ndenumerate(counts):
        dark = n > 0.55 * counts.max()
        ax.text(c, r, f"{n:,}", ha="center", va="center", fontsize=11,
                color="white" if dark else TEXT)
    ax.set_xticks(range(n_classes), [name.capitalize() for name in data["classes"]])
    ax.set_yticks(range(len(data["recordings"])),
                  [f"Client {i + 1}  (rec. {rec})" for i, rec in enumerate(data["recordings"])])
    ax.tick_params(length=0, labelcolor=TEXT)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("What each robot's camera saw (training crops)", loc="left", fontsize=14, pad=30)
    save(fig, "poster_robot_data.png")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT / name}")


if __name__ == "__main__":
    runs = load_runs()
    plot_torso(runs)
    plot_cifar(runs)
    plot_robot_data()