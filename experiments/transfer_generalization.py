"""Test whether damage recovery transfers to a different pattern seed.

The earlier experiments evaluate recovery on the same dataset split used
throughout the run. This experiment is stricter: it also evaluates on a second
synthetic pattern world generated from a different seed.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def run_condition(seed: int, mycelium: bool) -> dict:
    x, y, prototypes = make_pattern_dataset(n=900, dim=10, classes=4, noise=0.16, seed=7)
    x_train, y_train = x[:650], y[:650]
    x_test, y_test = x[650:], y[650:]

    x_fresh, y_fresh, _ = make_pattern_dataset(
        n=250, noise=0.16, seed=70 + seed, prototypes=prototypes
    )
    x_new_world, y_new_world, _ = make_pattern_dataset(
        n=250, dim=10, classes=4, noise=0.16, seed=70 + seed
    )

    kwargs = dict(rows=10, cols=10, input_dim=10, classes=4, lr=0.09, seed=seed)
    if mycelium:
        kwargs.update(diversity_pressure=0.015, exploration_rate=0.03, reserve_fraction=0.12)
    else:
        kwargs.update(diversity_pressure=0.0, exploration_rate=0.0, reserve_fraction=0.0)

    grid = HyphaeFabricGrid(**kwargs)

    for _ in range(18):
        grid.train_epoch(x_train, y_train)

    same_before = grid.accuracy(x_test, y_test)
    fresh_before = grid.accuracy(x_fresh, y_fresh)
    new_world_before = grid.accuracy(x_new_world, y_new_world)

    damage_mask = grid.damage_most_active(grid.route_heatmap(x_test), fraction=0.20)
    if mycelium:
        grid.activate_reserve_near_damage(damage_mask, radius=1)

    same_damaged = grid.accuracy(x_test, y_test)
    fresh_damaged = grid.accuracy(x_fresh, y_fresh)
    new_world_damaged = grid.accuracy(x_new_world, y_new_world)

    for _ in range(12):
        grid.train_epoch(x_train, y_train)

    same_recovered = grid.accuracy(x_test, y_test)
    fresh_recovered = grid.accuracy(x_fresh, y_fresh)
    new_world_recovered = grid.accuracy(x_new_world, y_new_world)

    return {
        "seed": seed,
        "condition": "mycelium" if mycelium else "baseline",
        "same_before": same_before,
        "same_damaged": same_damaged,
        "same_recovered": same_recovered,
        "fresh_before": fresh_before,
        "fresh_damaged": fresh_damaged,
        "fresh_recovered": fresh_recovered,
        "new_world_before": new_world_before,
        "new_world_damaged": new_world_damaged,
        "new_world_recovered": new_world_recovered,
    }


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for condition in ["baseline", "mycelium"]:
        group = [r for r in rows if r["condition"] == condition]
        out = {"condition": condition}
        for metric in [
            "same_before",
            "same_damaged",
            "same_recovered",
            "fresh_before",
            "fresh_damaged",
            "fresh_recovered",
            "new_world_before",
            "new_world_damaged",
            "new_world_recovered",
        ]:
            values = np.array([r[metric] for r in group], dtype=float)
            out[f"{metric}_mean"] = float(values.mean())
            out[f"{metric}_std"] = float(values.std(ddof=1))
        summary.append(out)
    return summary


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary: list[dict], path: Path) -> None:
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    labels = ["same split", "fresh samples", "new world"]
    x = np.arange(len(labels))
    width = 0.34
    colors = {"baseline": "#7A7974", "mycelium": "#20808D"}

    for offset, condition in [(-width / 2, "baseline"), (width / 2, "mycelium")]:
        row = next(r for r in summary if r["condition"] == condition)
        means = [
            row["same_recovered_mean"],
            row["fresh_recovered_mean"],
            row["new_world_recovered_mean"],
        ]
        stds = [
            row["same_recovered_std"],
            row["fresh_recovered_std"],
            row["new_world_recovered_std"],
        ]
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, color=colors[condition], label=condition)

    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("recovered accuracy")
    ax.set_title(
        "Recovery generalizes to fresh samples, not a new label world\nMean ± std across 3 simulator seeds",
        loc="left",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    rows = []
    for seed in [1, 2, 3]:
        rows.append(run_condition(seed, mycelium=False))
        rows.append(run_condition(seed, mycelium=True))

    summary = summarize(rows)
    write_csv(rows, results_dir / "transfer_generalization.csv")
    plot_summary(summary, results_dir / "transfer_generalization.png")

    print("Transfer generalization experiment")
    for row in summary:
        print(
            f"{row['condition']:8s} "
            f"same_recovered={row['same_recovered_mean']:.3f}±{row['same_recovered_std']:.3f} "
            f"fresh_recovered={row['fresh_recovered_mean']:.3f}±{row['fresh_recovered_std']:.3f} "
            f"new_world_recovered={row['new_world_recovered_mean']:.3f}±{row['new_world_recovered_std']:.3f}"
        )


if __name__ == "__main__":
    main()
