# Iteration two: damage sweeps, energy, sleep, and aging

The first Hyphae Fabric result showed that a small adaptive routing grid could recover after its most active cells were damaged.

Iteration two asked harder questions:

1. What happens across different damage levels?
2. Is targeted damage worse than random damage?
3. Can the grid keep functioning while cells slowly age out?
4. Can we track energy as routed signal magnitude?

## New mechanics

### Energy

Energy is currently approximated as the total routed signal magnitude per sample. This is not physical energy yet, but it gives us a proxy for how much internal activity the fabric uses.

### Sleep

Sleep is an idle-time consolidation step. Frequently used routes are slightly strengthened and weak weights decay. It is a toy version of synaptic consolidation and pruning.

### Aging

Aging randomly disables a small number of still-living cells over time. This simulates slow device degradation.

## Results

### Targeted recovery

```text
accuracy before damage:       0.748
accuracy immediately damaged: 0.232
accuracy after recovery:      0.768
targeted damaged cells:       20/100
```

This remains the strongest “seed” result. When the most-used cells are removed, the system breaks sharply, then recovers after local adaptation.

### Damage sweep

```text
random
damage=5%  damaged_acc=0.536 recovered_acc=0.601
damage=10% damaged_acc=0.231 recovered_acc=0.672
damage=20% damaged_acc=0.290 recovered_acc=0.555
damage=30% damaged_acc=0.282 recovered_acc=0.527
damage=40% damaged_acc=0.215 recovered_acc=0.344
damage=50% damaged_acc=0.264 recovered_acc=0.255

targeted
damage=5%  damaged_acc=0.227 recovered_acc=0.685
damage=10% damaged_acc=0.214 recovered_acc=0.670
damage=20% damaged_acc=0.217 recovered_acc=0.584
damage=30% damaged_acc=0.286 recovered_acc=0.670
damage=40% damaged_acc=0.322 recovered_acc=0.519
damage=50% damaged_acc=0.206 recovered_acc=0.241
```

Interpretation: the fabric can often recover from moderate damage, but 50% cell loss is near a collapse boundary for this version.

### Aging stress

```text
final accuracy: 0.488
alive cells:    0.780
mean energy:    13.467
```

Interpretation: slow aging is survivable for a while, but the grid needs better redundancy, repair, or route discovery to preserve accuracy as cells die.

## Design implications

The next version should not just learn routes. It should maintain a survival reserve.

Possible mechanisms:

- reserve cells that stay quiet until damage
- route diversity penalties so all traffic does not concentrate on one path
- active repair, where dead regions trigger neighbor rerouting
- periodic sleep replay using stored prototypes
- energy-aware routing, where expensive routes decay unless they improve accuracy

## Theory upgrade

The original theory was:

> Can hardware recover after damage?

The better theory is:

> Can hardware maintain enough route diversity during normal operation that damage recovery becomes cheap?

That is closer to biology. Nature does not wait for injury to start being redundant.

## Iteration three preview

The project has now moved toward mycelium-inspired routing:

- conductance thickening
- underused-path pruning
- route diversity pressure
- dormant reserve cells
- reserve activation near damage

See `docs/MYCELIUM_MODEL.md`.
