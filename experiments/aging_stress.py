"""Slow aging stress test for Hyphae Fabric."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    x, y, _ = make_pattern_dataset(n=900, dim=10, classes=4, noise=0.16, seed=9)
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
        seed=4,
    )
    acc = []
    alive = []
    energy = []
    for epoch in range(35):
        grid.train_epoch(x_train, y_train)
        if epoch > 8:
            grid.age(probability=0.01, seed=epoch)
        if epoch % 5 == 0:
            grid.sleep(strength=0.02)
        acc.append(grid.accuracy(x_test, y_test))
        alive.append(grid.active_fraction)
        energy.append(grid.mean_energy(x_test))

    print("Aging stress experiment")
    print(f"final accuracy: {acc[-1]:.3f}")
    print(f"alive cells:    {alive[-1]:.3f}")
    print(f"mean energy:    {energy[-1]:.3f}")
    plot(acc, alive, energy, results_dir / "aging_stress.png")


def plot(acc, alive, energy, path: Path) -> None:
    plt.rcdefaults()
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), dpi=160, sharex=True)
    axes[0].plot(acc, color="#20808D", linewidth=2.4)
    axes[0].set_ylabel("accuracy")
    axes[0].set_ylim(0, 1.02)
    axes[1].plot(alive, color="#437A22", linewidth=2.4)
    axes[1].set_ylabel("alive cells")
    axes[1].set_ylim(0, 1.02)
    axes[2].plot(energy, color="#DA7101", linewidth=2.4)
    axes[2].set_ylabel("mean energy")
    axes[2].set_xlabel("epoch")
    axes[0].set_title("Hyphae Fabric aging stress test\nAccuracy, survival, and routed signal energy", loc="left")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
