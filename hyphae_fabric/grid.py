"""Adaptive cell-grid simulator for Hyphae Fabric experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


Direction = Tuple[int, int]


@dataclass
class ExperimentResult:
    train_accuracy: List[float]
    damaged_accuracy: float
    recovery_accuracy: List[float]
    damage_mask: np.ndarray


def make_pattern_dataset(
    n: int = 600,
    dim: int = 8,
    classes: int = 3,
    noise: float = 0.18,
    seed: int = 0,
    prototypes: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create clustered toy patterns.

    This represents repeated sensor patterns. Each class has a prototype, and
    samples are noisy versions of that prototype.
    """

    rng = np.random.default_rng(seed)
    if prototypes is None:
        prototypes = rng.normal(size=(classes, dim))
        prototypes = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)
    else:
        prototypes = np.asarray(prototypes, dtype=np.float32)
        classes, dim = prototypes.shape
    labels = rng.integers(0, classes, size=n)
    x = prototypes[labels] + rng.normal(scale=noise, size=(n, dim))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), labels.astype(np.int64), prototypes.astype(np.float32)


class HyphaeFabricGrid:
    """A tiny adaptive routing fabric.

    The grid receives an input vector at the top row. At each row, active cells
    route signal down-left, down, or down-right. Route weights are local to each
    cell and class/logit evidence accumulates at the bottom.
    """

    directions: Tuple[Direction, ...] = ((1, -1), (1, 0), (1, 1))

    def __init__(
        self,
        rows: int = 8,
        cols: int = 8,
        input_dim: int = 8,
        classes: int = 3,
        lr: float = 0.08,
        decay: float = 0.0005,
        diversity_pressure: float = 0.0,
        exploration_rate: float = 0.02,
        reserve_fraction: float = 0.0,
        routing_top_k: int = 1,
        seed: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.input_dim = input_dim
        self.classes = classes
        self.lr = lr
        self.decay = decay
        self.diversity_pressure = diversity_pressure
        self.exploration_rate = exploration_rate
        self.reserve_fraction = reserve_fraction
        self.routing_top_k = max(1, int(routing_top_k))
        self.rng = np.random.default_rng(seed)

        self.receptors = self.rng.normal(scale=0.3, size=(rows, cols, input_dim))
        self.route_weights = self.rng.normal(scale=0.02, size=(rows, cols, classes, 3))
        self.output_weights = self.rng.normal(scale=0.02, size=(cols, classes))
        self.alive = np.ones((rows, cols), dtype=bool)
        self.reserve = self.rng.random((rows, cols)) < reserve_fraction
        self.reserve[0, :] = False
        self.reserve[-1, :] = False
        self._initial_reserve = self.reserve.copy()
        self.usage = np.zeros((rows, cols), dtype=np.float32)
        self.conductance = np.ones((rows, cols), dtype=np.float32)

    def reset_damage(self) -> None:
        self.alive[:] = True
        self.reserve[:] = self._initial_reserve

    def damage(self, fraction: float = 0.25, seed: int = 1) -> np.ndarray:
        """Disable a fraction of cells."""

        rng = np.random.default_rng(seed)
        mask = (rng.random((self.rows, self.cols)) < fraction) & self.alive
        self.alive[mask] = False
        self.reserve[mask] = False
        return mask

    def damage_most_active(self, activity: np.ndarray, fraction: float = 0.20) -> np.ndarray:
        """Disable the most active cells according to a heatmap."""

        if activity.shape != (self.rows, self.cols):
            raise ValueError("activity heatmap has wrong shape")
        n = max(1, int(round(fraction * self.rows * self.cols)))
        flat_order = np.argsort(activity.reshape(-1))[::-1]
        mask = np.zeros((self.rows, self.cols), dtype=bool)
        for flat_idx in flat_order[:n]:
            r, c = divmod(int(flat_idx), self.cols)
            mask[r, c] = True
        self.alive[mask] = False
        self.reserve[mask] = False
        return mask

    def age(self, probability: float = 0.01, seed: int | None = None) -> np.ndarray:
        """Randomly disable cells to simulate slow device aging."""

        rng = np.random.default_rng(seed)
        mask = (rng.random((self.rows, self.cols)) < probability) & self.alive
        self.alive[mask] = False
        self.reserve[mask] = False
        return mask

    def activate_reserve_near_damage(self, damage_mask: np.ndarray, radius: int = 1) -> int:
        """Wake dormant reserve cells near damage.

        Mycelium does not rebuild the whole network when a route is injured; it
        locally branches around the disrupted area. This is a toy equivalent:
        dormant reserve cells near damage become available for routing.
        """

        if damage_mask.shape != (self.rows, self.cols):
            raise ValueError("damage mask has wrong shape")
        activated = 0
        damaged = np.argwhere(damage_mask)
        for r, c in damaged:
            for rr in range(max(0, r - radius), min(self.rows, r + radius + 1)):
                for cc in range(max(0, c - radius), min(self.cols, c + radius + 1)):
                    if self.alive[rr, cc] and self.reserve[rr, cc]:
                        self.reserve[rr, cc] = False
                        self.conductance[rr, cc] *= 1.10
                        activated += 1
        return activated

    def _cell_response(self, x: np.ndarray) -> np.ndarray:
        response = np.tensordot(self.receptors, x, axes=([2], [0]))
        response = np.maximum(response, 0.0)
        active = self.alive & (~self.reserve)
        response *= active
        response *= self.conductance
        return response

    def forward(self, x: np.ndarray, trace: bool = False):
        """Route one pattern through the fabric."""

        response = self._cell_response(x)
        activity = np.zeros((self.rows, self.cols), dtype=np.float32)
        activity[0] = response[0]
        transitions: List[Tuple[int, int, int, float]] = []

        for r in range(self.rows - 1):
            next_activity = np.zeros(self.cols, dtype=np.float32)
            for c in range(self.cols):
                signal = activity[r, c]
                if signal <= 0 or not self.alive[r, c]:
                    continue
                class_hint = int(np.argmax(self.route_weights[r, c].mean(axis=1)))
                dir_scores = self.route_weights[r, c, class_hint].copy()
                if self.diversity_pressure > 0:
                    for d_idx, (_, dc) in enumerate(self.directions):
                        nc_tmp = c + dc
                        if 0 <= nc_tmp < self.cols:
                            dir_scores[d_idx] -= self.diversity_pressure * self.usage[r + 1, nc_tmp]
                if self.exploration_rate > 0 and self.rng.random() < self.exploration_rate:
                    dir_scores += self.rng.normal(scale=0.05, size=dir_scores.shape)
                order = np.argsort(dir_scores)[::-1]
                candidates = []
                for d_idx in order:
                    nr = r + self.directions[d_idx][0]
                    nc = c + self.directions[d_idx][1]
                    if (
                        0 <= nr < self.rows
                        and 0 <= nc < self.cols
                        and self.alive[nr, nc]
                        and not self.reserve[nr, nc]
                    ):
                        candidates.append(d_idx)
                        if len(candidates) >= self.routing_top_k:
                            break
                if not candidates:
                    continue
                candidate_scores = np.array([dir_scores[d_idx] for d_idx in candidates])
                if len(candidates) == 1:
                    route_share = np.array([1.0], dtype=np.float32)
                else:
                    route_share = _softmax(candidate_scores)
                for d_idx, share in zip(candidates, route_share):
                    nc = c + self.directions[d_idx][1]
                    routed = signal * float(share) * (0.65 + 0.35 * response[r + 1, nc])
                    next_activity[nc] += routed
                    if trace:
                        transitions.append((r, c, d_idx, float(routed)))
                self.usage[r, c] += float(abs(signal)) * 0.001
            if next_activity.max() > 0:
                next_activity = next_activity / (next_activity.max() + 1e-8)
            activity[r + 1] = next_activity

        logits = activity[-1] @ self.output_weights
        if trace:
            return logits, activity, transitions
        return logits

    def predict(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))

    def train_one(self, x: np.ndarray, y: int) -> bool:
        logits, activity, transitions = self.forward(x, trace=True)
        pred = int(np.argmax(logits))
        correct = pred == int(y)

        target = np.zeros(self.classes, dtype=np.float32)
        target[y] = 1.0
        probs = _softmax(logits)
        error = target - probs

        self.output_weights += self.lr * np.outer(activity[-1], error)
        self.output_weights *= 1.0 - self.decay

        reward = 1.0 if correct else -0.35
        for r, c, d_idx, signal in transitions:
            if not self.alive[r, c]:
                continue
            self.route_weights[r, c, y, d_idx] += self.lr * reward * signal
            self.conductance[r, c] += 0.002 * reward * abs(signal)
            self.conductance[r, c] = float(np.clip(self.conductance[r, c], 0.25, 3.0))
            self.route_weights[r, c] *= 1.0 - self.decay

        return correct

    def train_epoch(self, x: np.ndarray, y: np.ndarray) -> float:
        order = self.rng.permutation(len(x))
        correct = 0
        for idx in order:
            correct += int(self.train_one(x[idx], int(y[idx])))
        return correct / len(x)

    def sleep(
        self,
        strength: float = 0.02,
        prune: float = 0.002,
        homeostasis: float = 0.0,
    ) -> None:
        """Idle-time consolidation.

        Frequently used cells get slightly stronger route preferences. Weak,
        unused route weights decay. This is intentionally simple: a toy version
        of biological consolidation, synaptic pruning, and optional homeostasis.
        """

        if self.usage.max() <= 0:
            return
        normalized_usage = self.usage / (self.usage.max() + 1e-8)
        for r in range(self.rows):
            for c in range(self.cols):
                if not self.alive[r, c]:
                    continue
                boost = strength * normalized_usage[r, c]
                if boost > 0:
                    best = np.argmax(self.route_weights[r, c], axis=1)
                    for cls, d_idx in enumerate(best):
                        self.route_weights[r, c, cls, d_idx] += boost
                    self.conductance[r, c] += boost * 0.05
                self.route_weights[r, c] *= 1.0 - prune
                if normalized_usage[r, c] < 0.05:
                    self.conductance[r, c] *= 1.0 - prune
                self.conductance[r, c] = float(np.clip(self.conductance[r, c], 0.2, 3.0))
        if homeostasis > 0:
            active = self.alive & (~self.reserve)
            mean_conductance = float(self.conductance[active].mean())
            self.conductance[active] = (
                (1.0 - homeostasis) * self.conductance[active]
                + homeostasis * mean_conductance
            )
        self.usage *= 0.25

    @property
    def active_fraction(self) -> float:
        return float((self.alive & (~self.reserve)).mean())

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        preds = np.array([self.predict(row) for row in x])
        return float((preds == y).mean())

    def mean_energy(self, x: np.ndarray) -> float:
        """Average routed signal magnitude per sample.

        This is a routing-activity proxy, not a physical power measurement.
        """

        energies = []
        for row in x:
            _, _, transitions = self.forward(row, trace=True)
            energies.append(sum(abs(signal) for _, _, _, signal in transitions))
        return float(np.mean(energies)) if energies else 0.0

    def route_heatmap(self, x: np.ndarray) -> np.ndarray:
        total = np.zeros((self.rows, self.cols), dtype=np.float32)
        for row in x:
            _, activity, _ = self.forward(row, trace=True)
            total += activity
        if total.max() > 0:
            total /= total.max()
        return total


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / (e.sum() + 1e-8)
