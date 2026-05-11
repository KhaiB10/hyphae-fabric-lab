"""Compare baseline routing against mycelium-inspired routing."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def run_variant(seed: int, mycelium: bool):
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
    for epoch in range(18):
        grid.train_epoch(x_train, y_train)
        if mycelium and epoch in {6, 12}:
            grid.sleep(strength=0.025)
    before = grid.accuracy(x_test, y_test)
    energy_before = grid.mean_energy(x_test)
    heatmap = grid.route_heatmap(x_test)
    diversity = route_diversity_score(heatmap)
    mask = grid.damage_most_active(heatmap, fraction=0.20)
    activated = grid.activate_reserve_near_damage(mask, radius=1) if mycelium else 0
    damaged = grid.accuracy(x_test, y_test)
    for _ in range(12):
        grid.train_epoch(x_train, y_train)
        if mycelium:
            grid.sleep(strength=0.015)
    recovered = grid.accuracy(x_test, y_test)
    energy_after = grid.mean_energy(x_test)
    return {
        "variant": "mycelium" if mycelium else "baseline",
        "seed": seed,
        "before": before,
        "damaged": damaged,
        "recovered": recovered,
        "energy_before": energy_before,
        "energy_after": energy_after,
        "diversity": diversity,
        "activated_reserve": activated,
    }


def route_diversity_score(heatmap: np.ndarray) -> float:
    """Effective number of active cells from normalized activity."""

    p = heatmap.reshape(-1).astype(float)
    p = p / (p.sum() + 1e-12)
    entropy = -(p * np.log(p + 1e-12)).sum()
    return float(np.exp(entropy))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    rows = []
    for seed in range(8):
        rows.append(run_variant(seed, mycelium=False))
        rows.append(run_variant(seed, mycelium=True))

    csv_path = results_dir / "route_diversity.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Route diversity comparison")
    for variant in ["baseline", "mycelium"]:
        subset = [r for r in rows if r["variant"] == variant]
        print(
            f"{variant:9s} "
            f"before={np.mean([r['before'] for r in subset]):.3f} "
            f"damaged={np.mean([r['damaged'] for r in subset]):.3f} "
            f"recovered={np.mean([r['recovered'] for r in subset]):.3f} "
            f"diversity={np.mean([r['diversity'] for r in subset]):.1f} "
            f"energy={np.mean([r['energy_after'] for r in subset]):.2f}"
        )

    plot(rows, results_dir / "route_diversity.png")


def plot(rows, path: Path) -> None:
    plt.rcdefaults()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=160)
    variants = ["baseline", "mycelium"]
    colors = {"baseline": "#7A7974", "mycelium": "#20808D"}

    for variant in variants:
        subset = [r for r in rows if r["variant"] == variant]
        x = [0, 1, 2]
        y = [
            np.mean([r["before"] for r in subset]),
            np.mean([r["damaged"] for r in subset]),
            np.mean([r["recovered"] for r in subset]),
        ]
        axes[0].plot(x, y, marker="o", linewidth=2.5, color=colors[variant], label=variant)
    axes[0].set_xticks([0, 1, 2], ["before", "damaged", "recovered"])
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Damage recovery", loc="left")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    diversity = [np.mean([r["diversity"] for r in rows if r["variant"] == v]) for v in variants]
    axes[1].bar(variants, diversity, color=[colors[v] for v in variants])
    axes[1].set_ylabel("effective active cells")
    axes[1].set_title("Route diversity", loc="left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Hyphae Fabric: mycelium-inspired routing vs baseline", x=0.03, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
