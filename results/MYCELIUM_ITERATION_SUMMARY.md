# Mycelium iteration summary

## Rename

The lab is now named:

```text
Hyphae Fabric Lab
```

This better matches the direction: mycelium-inspired adaptive semiconductor fabrics.

## Added mechanics

- Conductance thickening
- Underused-route pruning
- Diversity pressure against overused downstream cells
- Exploration noise
- Dormant reserve cells
- Reserve activation near damaged regions

## Route diversity comparison

```text
baseline  before=0.653 damaged=0.303 recovered=0.549 diversity=40.8 energy=13.01
mycelium  before=0.663 damaged=0.254 recovered=0.606 diversity=36.8 energy=12.93
```

## Damage sweep

```text
random
damage=10% damaged_acc=0.320 recovered_acc=0.644
damage=20% damaged_acc=0.321 recovered_acc=0.592
damage=40% damaged_acc=0.236 recovered_acc=0.444
damage=50% damaged_acc=0.299 recovered_acc=0.265

targeted
damage=10% damaged_acc=0.235 recovered_acc=0.635
damage=20% damaged_acc=0.253 recovered_acc=0.593
damage=40% damaged_acc=0.165 recovered_acc=0.320
damage=50% damaged_acc=0.208 recovered_acc=0.208
```

At 50% targeted cell loss, recovery is not observed in this configuration. This is treated as a known boundary condition, not as a hidden failure.

## Interpretation

The mycelium-inspired version is not simply “better everywhere.” It introduces a tradeoff:

- better average recovery in the route-diversity comparison
- improved aging stress behavior
- weaker single-run targeted recovery under one configuration
- clear collapse boundary near 50% cell loss

That is useful. Living systems are tradeoff machines, not perfect machines.

## Next tuning target

Increase route diversity without lowering initial learning too much.

Candidate changes:

- adaptive diversity pressure instead of fixed pressure
- reserve cells only around high-traffic trunks
- sleep replay from stored prototypes
- immune-like exploration after damage
