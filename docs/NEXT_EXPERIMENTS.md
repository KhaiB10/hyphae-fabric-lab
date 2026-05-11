# Next experiments

## Route diversity

Problem: useful routes can become too concentrated. Damage then destroys too much capability at once.

Experiment:

- Penalize overused cells.
- Reward secondary routes.
- Compare recovery after targeted damage.

Hypothesis:

Route diversity lowers peak accuracy slightly but improves survival after damage.

## True multi-path routing

Problem: the current router chooses one direction per cell. Real networks often spread flow across more than one path.

Experiment:

- Split signal across top-K directions instead of greedy top-1 routing.
- Compare recovery, routed activity, and failure boundaries.

Status:

Initial top-2 routing has been implemented and tested. It improved pre-damage accuracy and route diversity, but did not improve recovery in the first comparison.

Updated hypothesis:

Multi-path routing needs a better learning rule for secondary paths. Simply splitting signal is not enough.

Next version:

- Train secondary paths with gentler negative rewards.
- Compare top-2 with asymmetric reward clipping.
- Test whether secondary routes survive targeted trunk damage.

## Reserve cells

Problem: every cell participates too early, leaving no fresh capacity for recovery.

Experiment:

- Keep 10-30% of cells dormant.
- Wake reserve cells after damage.

Hypothesis:

Reserve cells improve recovery after high damage fractions.

## Energy-aware routing

Problem: the current grid only cares about accuracy.

Experiment:

- Add a cost to long, high-signal, or congested routes.
- Optimize accuracy per unit energy.

Hypothesis:

Energy pressure creates cleaner, more efficient pathways.

## Asymmetric reward clipping

Problem: rarely used backup routes may be punished before they have enough evidence to become useful.

Experiment:

- Apply full negative reward to heavily used routes.
- Apply reduced negative reward to rarely used routes.
- Compare recovery after targeted damage and fresh-sample generalization.

Hypothesis:

Backup routes need protection while they mature.

## Fixed-point FPGA mode, longer-term

Problem: floating-point simulation is too generous.

Experiment:

- Quantize receptors and route weights to int8 or int16.
- Replace softmax-like logic with hardware-friendly approximations.

Hypothesis:

If the idea survives quantization, it becomes FPGA-prototype worthy.

## Cell immune response

Problem: damage is currently passive.

Experiment:

- When a cell dies, neighbors boost exploration and lower routing thresholds.
- Track recovery speed.

Hypothesis:

Local immune-like response shortens recovery time.
