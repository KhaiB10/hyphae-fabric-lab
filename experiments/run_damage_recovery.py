"""Run the first Hyphae Fabric damage-recovery experiment."""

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
        seed=2,
    )

    train_acc = []
    test_acc = []
    for _ in range(18):
        train_acc.append(grid.train_epoch(x_train, y_train))
        test_acc.append(grid.accuracy(x_test, y_test))

    before_damage = grid.accuracy(x_test, y_test)
    pre_damage_heatmap = grid.route_heatmap(x_test)
    damage_mask = grid.damage_most_active(pre_damage_heatmap, fraction=0.20)
    activated = grid.activate_reserve_near_damage(damage_mask, radius=1)
    after_damage = grid.accuracy(x_test, y_test)

    recovery = []
    for _ in range(12):
        grid.train_epoch(x_train, y_train)
        recovery.append(grid.accuracy(x_test, y_test))

    print("Hyphae Fabric damage-recovery experiment")
    print(f"accuracy before damage:      {before_damage:.3f}")
    print(f"accuracy immediately damaged:{after_damage:.3f}")
    print(f"accuracy after recovery:     {recovery[-1]:.3f}")
    print(f"targeted damaged cells:      {int(damage_mask.sum())}/{damage_mask.size}")
    print(f"reserve cells activated:     {activated}")

    plot_results(test_acc, recovery, after_damage, results_dir / "damage_recovery.png")
    plot_heatmap(grid.route_heatmap(x_test), damage_mask, results_dir / "route_heatmap.png")


def plot_results(test_acc, recovery, after_damage, path: Path) -> None:
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    pre_x = np.arange(len(test_acc))
    rec_x = np.arange(len(test_acc), len(test_acc) + len(recovery))
    ax.plot(pre_x, test_acc, color="#20808D", linewidth=2.5, label="learning")
    ax.scatter([len(test_acc)], [after_damage], color="#A13544", s=50, label="damage event", zorder=4)
    ax.plot(rec_x, recovery, color="#DA7101", linewidth=2.5, label="recovery")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy")
    ax.set_title("Hyphae Fabric recovers after cell damage\nToy adaptive routing-grid simulation", loc="left")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(heatmap: np.ndarray, damage_mask: np.ndarray, path: Path) -> None:
    plt.rcdefaults()
    fig, ax = plt.subplots(figsize=(6, 5), dpi=160)
    im = ax.imshow(heatmap, cmap="viridis")
    damaged = np.argwhere(damage_mask)
    if len(damaged):
        ax.scatter(damaged[:, 1], damaged[:, 0], marker="x", color="#A13544", label="damaged")
    ax.set_title("Active routing paths after recovery\nX marks damaged cells", loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="relative activity")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
