# Experiment summary: targeted damage recovery

## Question

Can a grid of simple adaptive routing cells recover after its most-used cells are damaged?

## Setup

- Grid: 10 x 10 cells
- Input dimension: 10
- Classes: 4
- Training samples: 650
- Test samples: 250
- Damage: top 20% most active cells disabled

## Result

```text
accuracy before damage:       0.748
accuracy immediately damaged: 0.232
accuracy after recovery:      0.768
targeted damaged cells:       20/100
```

## Three-seed check after mycelium mechanics

The current mycelium configuration is noisier than the original seed result, so the headline should be read as a seed result, not a stable benchmark. A small three-seed check gives:

```text
seed  before  damaged  recovered
1     0.760   0.256    0.760
2     0.588   0.256    0.656
3     0.384   0.228    0.464

mean  0.577   0.247    0.627
std   0.188   0.016    0.150
```

This suggests recovery is real enough to keep studying, but variance is high enough that the project needs better baselines and more seeds before making strong claims.

Recovery is currently evaluated on the same dataset split used throughout the run. A transfer set from a different seed would be a stricter test of generalization.

## Interpretation

The first result supports the basic simulation idea: when the most-used cells are disabled, the system breaks sharply, then recovers after additional local adaptation.

This does not prove the chip concept works. It proves the first toy model is worth iterating on.

## Next experiment

- Compare random damage vs targeted damage.
- Measure recovery speed across damage fractions.
- Add energy cost per route.
- Add cell aging and repair.
- Port the grid to FPGA-style fixed-point arithmetic.
