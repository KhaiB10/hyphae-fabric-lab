import numpy as np

from hyphae_fabric import HyphaeFabricGrid, make_pattern_dataset


def test_dataset_shapes():
    x, y, p = make_pattern_dataset(n=20, dim=6, classes=3)
    assert x.shape == (20, 6)
    assert y.shape == (20,)
    assert p.shape == (3, 6)


def test_dataset_can_reuse_prototypes_with_new_samples():
    _, _, prototypes = make_pattern_dataset(n=20, dim=6, classes=3, seed=1)
    x, y, reused = make_pattern_dataset(n=30, seed=99, prototypes=prototypes)
    assert x.shape == (30, 6)
    assert y.shape == (30,)
    assert np.allclose(reused, prototypes)


def test_forward_shape():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=6, classes=3)
    x, y, _ = make_pattern_dataset(n=5, dim=6, classes=3)
    logits = grid.forward(x[0])
    assert logits.shape == (3,)


def test_training_improves_accuracy_on_toy_data():
    x, y, _ = make_pattern_dataset(n=180, dim=6, classes=3, noise=0.12, seed=3)
    grid = HyphaeFabricGrid(rows=7, cols=7, input_dim=6, classes=3, lr=0.1, seed=1)
    before = grid.accuracy(x, y)
    for _ in range(10):
        grid.train_epoch(x, y)
    after = grid.accuracy(x, y)
    assert after >= before


def test_damage_disables_cells():
    grid = HyphaeFabricGrid(rows=6, cols=6, input_dim=4, classes=2)
    mask = grid.damage(fraction=0.3, seed=0)
    assert mask.shape == (6, 6)
    assert np.count_nonzero(~grid.alive) > 0


def test_targeted_damage_disables_high_activity_cells():
    grid = HyphaeFabricGrid(rows=4, cols=4, input_dim=4, classes=2)
    heatmap = np.zeros((4, 4))
    heatmap[1, 1] = 10
    mask = grid.damage_most_active(heatmap, fraction=1 / 16)
    assert mask[1, 1]
    assert not grid.alive[1, 1]


def test_energy_is_non_negative():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=6, classes=3)
    x, y, _ = make_pattern_dataset(n=5, dim=6, classes=3)
    assert grid.mean_energy(x) >= 0


def test_sleep_reduces_usage():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=6, classes=3)
    x, y, _ = make_pattern_dataset(n=20, dim=6, classes=3)
    grid.train_epoch(x, y)
    before = grid.usage.sum()
    grid.sleep()
    after = grid.usage.sum()
    assert after <= before


def test_sleep_strengthens_used_routes():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=4, classes=2)
    grid.route_weights[2, 2] = 0.0
    grid.route_weights[2, 2, :, 1] = 1.0
    grid.usage[2, 2] = 10.0
    before = grid.route_weights[2, 2, :, 1].copy()
    grid.sleep(strength=0.05, prune=0.0)
    after = grid.route_weights[2, 2, :, 1]
    assert np.all(after >= before)


def test_sleep_homeostasis_flattens_conductance_extremes():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=4, classes=2)
    grid.conductance[:] = 1.0
    grid.conductance[2, 2] = 3.0
    grid.usage[2, 2] = 1.0
    before_gap = grid.conductance.max() - grid.conductance.mean()
    grid.sleep(strength=0.0, prune=0.0, homeostasis=0.5)
    after_gap = grid.conductance.max() - grid.conductance.mean()
    assert after_gap < before_gap


def test_aging_disables_alive_cells():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=4, classes=2)
    mask = grid.age(probability=0.5, seed=4)
    assert mask.shape == (5, 5)
    assert grid.alive.mean() < 1.0


def test_reserve_cells_start_inactive_and_can_activate():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=4, classes=2, reserve_fraction=1.0)
    assert grid.active_fraction < 1.0
    damage_mask = np.zeros((5, 5), dtype=bool)
    damage_mask[2, 2] = True
    activated = grid.activate_reserve_near_damage(damage_mask, radius=1)
    assert activated > 0


def test_reset_damage_restores_initial_reserves():
    grid = HyphaeFabricGrid(rows=5, cols=5, input_dim=4, classes=2, reserve_fraction=1.0)
    initial_reserve = grid.reserve.copy()
    damage_mask = np.zeros((5, 5), dtype=bool)
    damage_mask[2, 2] = True
    grid.activate_reserve_near_damage(damage_mask, radius=1)
    assert not np.array_equal(grid.reserve, initial_reserve)
    grid.reset_damage()
    assert np.array_equal(grid.reserve, initial_reserve)


def test_mycelium_parameters_are_set():
    grid = HyphaeFabricGrid(
        rows=5,
        cols=5,
        input_dim=4,
        classes=2,
        diversity_pressure=0.1,
        exploration_rate=0.2,
        reserve_fraction=0.1,
        routing_top_k=2,
    )
    assert grid.diversity_pressure == 0.1
    assert grid.exploration_rate == 0.2
    assert grid.reserve_fraction == 0.1
    assert grid.routing_top_k == 2


def test_top_k_routing_uses_multiple_paths():
    grid = HyphaeFabricGrid(
        rows=4,
        cols=5,
        input_dim=4,
        classes=2,
        routing_top_k=2,
        exploration_rate=0.0,
    )
    x = np.ones(4)
    _, _, transitions = grid.forward(x, trace=True)
    transition_cells = {}
    for r, c, d_idx, _ in transitions:
        transition_cells.setdefault((r, c), set()).add(d_idx)
    assert any(len(directions) > 1 for directions in transition_cells.values())


def test_mycelium_mode_recovers_at_least_as_well_as_baseline_on_toy_damage():
    x, y, _ = make_pattern_dataset(n=240, dim=8, classes=3, noise=0.15, seed=11)
    x_train, y_train = x[:180], y[:180]
    x_test, y_test = x[180:], y[180:]

    def run(mycelium: bool) -> float:
        kwargs = dict(rows=7, cols=7, input_dim=8, classes=3, lr=0.09, seed=4)
        if mycelium:
            kwargs.update(diversity_pressure=0.015, exploration_rate=0.03, reserve_fraction=0.10)
        else:
            kwargs.update(diversity_pressure=0.0, exploration_rate=0.0, reserve_fraction=0.0)
        grid = HyphaeFabricGrid(**kwargs)
        for _ in range(8):
            grid.train_epoch(x_train, y_train)
        damage_mask = grid.damage_most_active(grid.route_heatmap(x_test), fraction=0.20)
        if mycelium:
            grid.activate_reserve_near_damage(damage_mask, radius=1)
        for _ in range(6):
            grid.train_epoch(x_train, y_train)
        return grid.accuracy(x_test, y_test)

    baseline_recovered = run(mycelium=False)
    mycelium_recovered = run(mycelium=True)
    assert mycelium_recovered >= baseline_recovered - 0.05
