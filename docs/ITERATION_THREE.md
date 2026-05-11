# Iteration Three: Generalization, Multi-Path Routing, and Homeostasis

This iteration asked a harder question:

> Is the fabric recovering a useful structure, or just refitting one familiar toy world?

## Transfer generalization

The first transfer test accidentally asked the wrong question. A new dataset seed creates new class prototypes, which means the labels describe a different random world. No classifier should be expected to know that world without training.

The corrected experiment now measures three levels:

1. Same held-out split from the training world.
2. Fresh samples from the same class prototypes.
3. A new prototype world with unseen class centers.

Current result:

```text
baseline same_recovered=0.716±0.103 fresh_recovered=0.736±0.081 new_world_recovered=0.167±0.180
mycelium same_recovered=0.673±0.146 fresh_recovered=0.664±0.160 new_world_recovered=0.272±0.203
```

Interpretation:

Recovery does generalize to fresh samples from the same learned world. It does not reliably transfer to a new random label world, which is expected. Future transfer tests should use structured shifts, not arbitrary relabeling by new random prototypes.

## Top-K multi-path routing

The simulator now supports `routing_top_k`.

Top-1 routing is greedy. Each cell chooses one downstream path.

Top-2 routing splits signal across two downstream paths. The hope was that secondary routes would become trained backup trunks before damage happens.

Current result:

```text
top_1 before=0.424±0.159 damaged=0.225±0.033 recovered=0.560±0.030 diversity=35.7 energy=10.31
top_2 before=0.735±0.175 damaged=0.228±0.052 recovered=0.521±0.133 diversity=41.3 energy=9.92
```

Interpretation:

Top-2 routing improved pre-damage accuracy and route diversity, but it did not improve recovery in this setup. More paths are not automatically better. Backup paths need useful training pressure, not just shared traffic.

## Conductance homeostasis

The simulator now supports `sleep(homeostasis=...)`.

Homeostasis pulls conductance toward the grid average during idle consolidation. The goal is to prevent a few dominant routes from becoming brittle bottlenecks.

Current result:

```text
plain       recovered=0.581±0.134 fresh=0.559±0.141 spread=1.587 energy=10.63
homeostasis recovered=0.559±0.108 fresh=0.565±0.079 spread=1.342 energy=10.97
```

Interpretation:

Homeostasis reduced route dominance and slightly stabilized fresh-sample recovery, but it did not increase same-split recovery. This looks less like a magic fix and more like a regularizer.

## What this suggests

The next likely solution is not "more routes" by itself. The fabric needs:

- multi-path routing with a better learning rule for secondary paths
- sleep replay using class prototypes or generated memories
- asymmetric reward clipping so rare backup routes are not punished before they mature
- structured transfer tests instead of random new label worlds

The lab is getting more honest. That is progress.
