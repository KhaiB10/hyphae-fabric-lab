# Mycelium-inspired model

Hyphae Fabric takes inspiration from fungal networks, especially how they balance transport efficiency, construction cost, and damage robustness.

## Biological inspiration

Fungal networks have been shown to achieve high transport capacity and robustness through selective reinforcement and recycling of transport pathways. The inspiration for Hyphae Fabric is not that chips are mushrooms. The inspiration is that useful pathways can thicken, weak pathways can be recycled, and robustness can matter as much as shortest-path efficiency.

[Fricker et al. describe how fungal transport networks balance capacity, reinforcement, and robustness](https://pmc.ncbi.nlm.nih.gov/articles/PMC2288531/).

Mycelial network traits are also studied in terms of transport efficiency, construction cost, and robustness to damage.

[Recent mycelial network research frames networks through efficiency, cost, and damage robustness](https://www.nature.com/articles/s43705-021-00085-1).

The lab does not claim to simulate actual fungi. It borrows design principles:

- reinforce useful routes
- prune weak routes
- preserve sparse cross-links
- branch locally after damage
- trade efficiency against robustness

## What this borrows, and what it does not

This simulator borrows a few high-level principles: reinforcement of useful paths, pruning of weak paths, route diversity, and reserve activation after damage. It does **not** model real fungal growth, nutrient flow, vesicle transport, fluid dynamics, hyphal tip extension, or anastomosis loops. That boundary matters. Hyphae Fabric is a computing metaphor turned into a testable toy model, not a biological simulator.

## What "local" means here

The current learning rule is local in the engineering sense that it avoids backpropagation through a deep network and updates only small route weights attached to cells. It is not fully local in the biological sense, because training still uses a global correctness signal from the label. A future version should test label-free or self-supervised local rules.

## Current software translation

### Conductance

Each cell has a `conductance` value. When a route helps, conductance increases slightly. During sleep, frequently used cells are reinforced, while weak cells decay.

Hardware analogy:

> Repeated useful current paths become easier to traverse.

### Diversity pressure

The router penalizes heavily used downstream cells. This discourages every signal from using the same path.

Hardware analogy:

> Do not send all traffic through the same bridge just because it is currently fastest.

### Exploration

The router sometimes adds small noise to route scores. This allows discovery of secondary paths.

Hardware analogy:

> Keep trying side streets occasionally so you know they exist before the highway collapses.

### Reserve cells

Some cells begin dormant. When nearby damage occurs, reserve cells wake up.

Hardware analogy:

> Keep spare tissue around important routes, then activate it when the main path is injured.

## Current result

Route diversity comparison:

```text
baseline  before=0.653 damaged=0.303 recovered=0.549 diversity=40.8 energy=13.01
mycelium  before=0.663 damaged=0.254 recovered=0.606 diversity=36.8 energy=12.93
```

Interpretation:

The mycelium-inspired version recovered better on average in this comparison, while using similar energy. The diversity score was lower, which means the current mechanism may be creating stronger alternate trunks rather than simply spreading activity everywhere.

## Design question

The new question is:

> Should an adaptive semiconductor fabric optimize for maximum immediate accuracy, or maintain spare routing capacity so it survives injury?

Biology usually answers with a compromise. Hyphae Fabric is exploring what that compromise might look like in hardware.
