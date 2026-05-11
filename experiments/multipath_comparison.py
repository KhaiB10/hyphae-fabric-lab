"""Compare greedy top-1 routing with top-2 multi-path routing."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def run_condition(seed: int, top_k: int) -> dict:
    x, y, _ = make_pattern_dataset(n=900, dim=10, classes=4, noise=0.16, seed=7)
    x_train, y_train = x[:650], y[:650]
    x_test, y_test = x[650:], y[650:]

    grid = HyphaeFabricGrid(
        rows=10,
        cols=10,
        input_dim=10,
        classes=4,
        lr=0.09,
        diversity_pressure=0.015,
        exploration_rate=0.03,
        reserve_fraction=0.12,
        routing_top_k=top_k,
        seed=seed,
    )

    for _ in range(18):
        grid.train_epoch(x_train, y_train)

    before = grid.accuracy(x_test, y_test)
    heatmap = grid.route_heatmap(x_test)
    diversity = float((heatmap > 0.08).sum())
    energy_before = grid.mean_energy(x_test)

    damage_mask = grid.damage_most_active(heatmap, fraction=0.20)
    activated = grid.activate_reserve_near_damage(damage_mask, radius=1)
    damaged = grid.accuracy(x_test, y_test)

    for _ in range(12):
        grid.train_epoch(x_train, y_train)

    recovered = grid.accuracy(x_test, y_test)
    energy_after = grid.mean_energy(x_test)

    return {
        "seed": seed,
        "condition": f"top_{top_k}",
        "top_k": top_k,
        "before": before,
        "damaged": damaged,
        "recovered": recovered,
        "diversity": diversity,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "reserve_activated": activated,
    }


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for condition in ["top_1", "top_2"]:
        group = [r for r in rows if r["condition"] == condition]
        out = {"condition": condition}
        for metric in ["before", "damaged", "recovered", "diversity", "energy_after"]:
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
    labels = ["before", "damaged", "recovered"]
    x = np.arange(len(labels))
    width = 0.34
    colors = {"top_1": "#7A7974", "top_2": "#20808D"}

    for offset, condition in [(-width / 2, "top_1"), (width / 2, "top_2")]:
        row = next(r for r in summary if r["condition"] == condition)
        means = [row[f"{metric}_mean"] for metric in labels]
        stds = [row[f"{metric}_std"] for metric in labels]
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, color=colors[condition], label=condition)

    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("accuracy")
    ax.set_title(
        "Top-2 routing trains backup paths\nMean ± std across 3 simulator seeds",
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
        rows.append(run_condition(seed, top_k=1))
        rows.append(run_condition(seed, top_k=2))

    summary = summarize(rows)
    write_csv(rows, results_dir / "multipath_comparison.csv")
    plot_summary(summary, results_dir / "multipath_comparison.png")

    print("Multi-path routing comparison")
    for row in summary:
        print(
            f"{row['condition']:5s} "
            f"before={row['before_mean']:.3f}±{row['before_std']:.3f} "
            f"damaged={row['damaged_mean']:.3f}±{row['damaged_std']:.3f} "
            f"recovered={row['recovered_mean']:.3f}±{row['recovered_std']:.3f} "
            f"diversity={row['diversity_mean']:.1f} "
            f"energy={row['energy_after_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
