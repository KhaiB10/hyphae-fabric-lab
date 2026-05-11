"""Random vs targeted damage sweep for Hyphae Fabric."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def train_base(seed: int = 2, mycelium: bool = True, epochs: int = 14):
    x, y, _ = make_pattern_dataset(n=900, dim=10, classes=4, noise=0.16, seed=7)
    x_train, y_train = x[:650], y[:650]
    x_test, y_test = x[650:], y[650:]
    grid = HyphaeFabricGrid(
        rows=10,
        cols=10,
        input_dim=10,
        classes=4,
        lr=0.09,
        diversity_pressure=0.015 if mycelium else 0.0,
        exploration_rate=0.03 if mycelium else 0.0,
        reserve_fraction=0.12 if mycelium else 0.0,
        seed=seed,
    )
    for epoch in range(epochs):
        grid.train_epoch(x_train, y_train)
        if epoch in {5, 10}:
            grid.sleep()
    return grid, x_train, y_train, x_test, y_test


def run_one(
    fraction: float,
    mode: str,
    seed: int,
    mycelium: bool = True,
    train_epochs: int = 14,
    recovery_epochs: int = 8,
):
    grid, x_train, y_train, x_test, y_test = train_base(
        seed=seed, mycelium=mycelium, epochs=train_epochs
    )
    before = grid.accuracy(x_test, y_test)
    energy_before = grid.mean_energy(x_test)
    if mode == "targeted":
        mask = grid.damage_most_active(grid.route_heatmap(x_test), fraction=fraction)
    else:
        mask = grid.damage(fraction=fraction, seed=seed + 100)
    activated = grid.activate_reserve_near_damage(mask, radius=1) if mycelium else 0
    damaged = grid.accuracy(x_test, y_test)
    for _ in range(recovery_epochs):
        grid.train_epoch(x_train, y_train)
        grid.sleep(strength=0.01)
    recovered = grid.accuracy(x_test, y_test)
    energy_after = grid.mean_energy(x_test)
    return {
        "mode": mode,
        "seed": seed,
        "fraction": fraction,
        "before": before,
        "damaged": damaged,
        "recovered": recovered,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "damaged_cells": int(mask.sum()),
        "activated_reserve": activated,
        "mycelium": int(mycelium),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.20, 0.40, 0.50])
    parser.add_argument("--train-epochs", type=int, default=14)
    parser.add_argument("--recovery-epochs", type=int, default=8)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    fractions = args.fractions
    rows = []
    for mode in ["random", "targeted"]:
        for fraction in fractions:
            for seed in range(args.seeds):
                rows.append(
                    run_one(
                        fraction,
                        mode,
                        seed,
                        mycelium=True,
                        train_epochs=args.train_epochs,
                        recovery_epochs=args.recovery_epochs,
                    )
                )

    csv_path = results_dir / "damage_sweep.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Damage sweep summary")
    for mode in ["random", "targeted"]:
        print(f"\n{mode}")
        for fraction in fractions:
            subset = [r for r in rows if r["mode"] == mode and r["fraction"] == fraction]
            damaged = np.mean([r["damaged"] for r in subset])
            recovered = np.mean([r["recovered"] for r in subset])
            print(f"damage={fraction:.0%} damaged_acc={damaged:.3f} recovered_acc={recovered:.3f}")

    plot(rows, fractions, results_dir / "damage_sweep.png")


def plot(rows, fractions, path: Path) -> None:
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    colors = {"random": "#20808D", "targeted": "#A84B2F"}
    for mode in ["random", "targeted"]:
        means = []
        rec = []
        for fraction in fractions:
            subset = [r for r in rows if r["mode"] == mode and r["fraction"] == fraction]
            means.append(np.mean([r["damaged"] for r in subset]))
            rec.append(np.mean([r["recovered"] for r in subset]))
        ax.plot(fractions, means, marker="o", linestyle="--", color=colors[mode], label=f"{mode} immediate")
        ax.plot(fractions, rec, marker="o", color=colors[mode], label=f"{mode} recovered")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("fraction of cells damaged")
    ax.set_ylabel("test accuracy")
    ax.set_title("Hyphae Fabric damage sweep\nRecovery after random vs targeted cell loss", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
