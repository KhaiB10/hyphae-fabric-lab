"""Compare mycelium routing with and without conductance homeostasis."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def run_condition(seed: int, homeostasis: float) -> dict:
    x, y, prototypes = make_pattern_dataset(n=900, dim=10, classes=4, noise=0.16, seed=7)
    x_train, y_train = x[:650], y[:650]
    x_test, y_test = x[650:], y[650:]
    x_fresh, y_fresh, _ = make_pattern_dataset(n=250, noise=0.16, seed=90 + seed, prototypes=prototypes)

    grid = HyphaeFabricGrid(
        rows=10,
        cols=10,
        input_dim=10,
        classes=4,
        lr=0.09,
        diversity_pressure=0.015,
        exploration_rate=0.03,
        reserve_fraction=0.12,
        routing_top_k=1,
        seed=seed,
    )

    for _ in range(18):
        grid.train_epoch(x_train, y_train)
        grid.sleep(strength=0.025, homeostasis=homeostasis)

    before = grid.accuracy(x_test, y_test)
    fresh_before = grid.accuracy(x_fresh, y_fresh)
    heatmap = grid.route_heatmap(x_test)
    diversity = float((heatmap > 0.08).sum())
    conductance_spread = float(grid.conductance.max() - grid.conductance.mean())

    damage_mask = grid.damage_most_active(heatmap, fraction=0.20)
    grid.activate_reserve_near_damage(damage_mask, radius=1)
    damaged = grid.accuracy(x_test, y_test)

    for _ in range(12):
        grid.train_epoch(x_train, y_train)
        grid.sleep(strength=0.015, homeostasis=homeostasis)

    recovered = grid.accuracy(x_test, y_test)
    fresh_recovered = grid.accuracy(x_fresh, y_fresh)

    return {
        "seed": seed,
        "condition": "homeostasis" if homeostasis > 0 else "plain",
        "homeostasis": homeostasis,
        "before": before,
        "fresh_before": fresh_before,
        "damaged": damaged,
        "recovered": recovered,
        "fresh_recovered": fresh_recovered,
        "diversity": diversity,
        "conductance_spread": conductance_spread,
        "energy_after": grid.mean_energy(x_test),
    }


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for condition in ["plain", "homeostasis"]:
        group = [r for r in rows if r["condition"] == condition]
        out = {"condition": condition}
        for metric in [
            "before",
            "fresh_before",
            "damaged",
            "recovered",
            "fresh_recovered",
            "diversity",
            "conductance_spread",
            "energy_after",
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
    labels = ["same recovered", "fresh recovered", "conductance spread"]
    x = np.arange(len(labels))
    width = 0.34
    colors = {"plain": "#7A7974", "homeostasis": "#20808D"}

    for offset, condition in [(-width / 2, "plain"), (width / 2, "homeostasis")]:
        row = next(r for r in summary if r["condition"] == condition)
        means = [
            row["recovered_mean"],
            row["fresh_recovered_mean"],
            row["conductance_spread_mean"],
        ]
        ax.bar(x + offset, means, width, color=colors[condition], label=condition)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(
        "Homeostasis flattens route dominance\nBut must be checked against recovery accuracy",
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
        rows.append(run_condition(seed, homeostasis=0.0))
        rows.append(run_condition(seed, homeostasis=0.08))

    summary = summarize(rows)
    write_csv(rows, results_dir / "homeostasis_comparison.csv")
    plot_summary(summary, results_dir / "homeostasis_comparison.png")

    print("Homeostasis comparison")
    for row in summary:
        print(
            f"{row['condition']:11s} "
            f"recovered={row['recovered_mean']:.3f}±{row['recovered_std']:.3f} "
            f"fresh={row['fresh_recovered_mean']:.3f}±{row['fresh_recovered_std']:.3f} "
            f"spread={row['conductance_spread_mean']:.3f} "
            f"energy={row['energy_after_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
