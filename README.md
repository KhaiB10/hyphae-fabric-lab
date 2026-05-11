# Hyphae Fabric Lab

An early simulation lab for mycelium-inspired adaptive routing ideas.

## What is this?

Hyphae Fabric Lab is a small Python sandbox for asking one strange but useful question:

> What if future compute fabrics could route around damage the way living networks route around injury?

Today, this is not a chip. It is a toy routing-grid simulation. The long-term dream is a fabric that behaves less like one rigid machine and more like living tissue:

- local learning
- sparse activation
- adaptive routing
- redundancy
- damage recovery
- idle-time consolidation
- mycelium-like route thickening, pruning, branching, and reserve activation

This repo does **not** claim to be a real semiconductor design yet. It is an early software sandbox for testing ideas that could later become FPGA, ASIC, or neuromorphic hardware experiments.

## First experiment

The first experiment is an **adaptive routing organism**.

```text
input pattern
   |
   v
cell grid  -> cells route signal toward output classes
   |
   v
prediction
```

Each cell has small local route weights. When an input is classified correctly, useful route decisions are reinforced. When the chip is damaged, some cells are disabled and the grid must route around them.

## Quickstart

```bash
python -m pip install -e ".[dev]"
python experiments/run_damage_recovery.py
```

Expected outputs:

- learning accuracy before damage
- accuracy immediately after damage
- recovery accuracy after adaptation
- a chart in `results/damage_recovery.png`

## Expanded experiments

```bash
python experiments/damage_sweep.py
python experiments/aging_stress.py
python experiments/route_diversity.py
```

## What we have learned so far

The first targeted-damage run showed the basic behavior we wanted to see: train a routing grid, damage the most-used cells, then let the grid adapt again. The result did not prove a hardware concept, but it did show that the toy model can break and recover in a measurable way.

A 3-seed check made the story more honest. The current mycelium setup averaged `0.577 ± 0.188` accuracy before damage, `0.247 ± 0.016` immediately after targeted damage, and `0.627 ± 0.150` after recovery. That is promising, but noisy.

The damage sweep found a boundary. At 10-20% damage, recovery is usually visible. At 40% damage it weakens. At 50% targeted cell loss, recovery is not observed in this configuration. That failure case is part of the project, not an embarrassment.

The most useful comparison so far is route diversity:

```text
baseline  before=0.653 damaged=0.303 recovered=0.549 diversity=40.8 energy=13.01
mycelium  before=0.663 damaged=0.254 recovered=0.606 diversity=36.8 energy=12.93
```

In this run, the mycelium-inspired version recovered better than the baseline while using similar routed activity. That does not mean it is better everywhere. It means the idea is worth testing harder.

![Route diversity comparison](results/route_diversity.png)

The newest experiments sharpened the story. Recovery generalizes to fresh samples from the same learned prototype world, but not to an unrelated random label world. Top-2 multi-path routing improves route diversity and pre-damage accuracy, but does not automatically improve recovery. Homeostasis reduces route dominance and slightly steadies fresh-sample recovery, but behaves more like a regularizer than a miracle.

Current high-level findings:

- targeted damage can collapse accuracy from about 75% to about 23% in the original setup
- local adaptation recovered accuracy back to about 77% in that original seed result
- damage sweeps suggest recovery remains possible up to moderate damage, but 50% cell loss is near a failure boundary
- aging stress shows the grid can keep functioning while cells slowly die, but accuracy degrades when too much structure is lost
- mycelium-inspired routing improved average recovery in the route-diversity comparison, but shows a tradeoff between raw performance and resilience

## How this differs from standard approaches

Fault-tolerant computing, FPGAs, triple modular redundancy, and neuromorphic chips already exist. Hyphae Fabric is not pretending those fields started yesterday in a garage with a cup of coffee.

This project explores a narrower idea: can simple local routing rules, sparse activity, reserve cells, and idle-time consolidation give us useful intuitions for adaptive hardware? In the current simulator, "local" means no deep-network backpropagation through the whole system. It still uses a global label signal during training, which is a known limitation.

## Mycelium-inspired mechanics

The simulator now includes four simple ideas borrowed from fungal network behavior:

- **Conductance thickening**: useful paths become easier to reuse, like a trail in the woods that becomes obvious because everyone keeps taking it.
- **Pruning**: underused paths slowly decay, because not every side quest deserves a highway.
- **Diversity pressure**: overused routes become less attractive, encouraging backup paths before the main road becomes a single point of failure.
- **Reserve activation**: dormant cells near damaged areas wake up and help route around injury.

## Why this matters

Nature does not assume perfect parts. Living systems adapt around damage, noise, heat, and scarcity. A future semiconductor fabric could borrow that philosophy by using many small cells that locally learn, reroute, and recover.

## How to read this repo

### The idea

- `docs/MANIFESTO.md`: the bigger vision, with the important warning that this is software today and hardware only as long-term intent.
- `docs/MYCELIUM_MODEL.md`: what the simulator borrows from fungal networks, and what it does not attempt to model.
- `docs/ITERATION_THREE.md`: stricter generalization tests, top-K routing, and conductance homeostasis.
- `docs/GLOSSARY.md`: plain-English definitions for the strange words.

### The experiments

- `experiments/run_damage_recovery.py`: targeted damage and recovery.
- `experiments/damage_sweep.py`: random vs targeted damage at different fractions.
- `experiments/aging_stress.py`: slow random cell aging.
- `experiments/route_diversity.py`: baseline vs mycelium-inspired routing.
- `experiments/transfer_generalization.py`: same-world fresh samples vs unrelated new prototype worlds.
- `experiments/multipath_comparison.py`: greedy top-1 routing vs top-2 multi-path routing.
- `experiments/homeostasis_comparison.py`: conductance homeostasis during sleep.
- `results/`: charts and lab notes from the current runs.

### The engine

- `hyphae_fabric/grid.py`: adaptive cell-grid simulator.
- `tests/test_grid.py`: behavior tests for learning, damage, reserves, and mycelium-mode recovery.
- `pyproject.toml`: install metadata.

## Status

Day-zero prototype. Treat it like a lab notebook, not a finished product.

Next up: better learning pressure for secondary paths, sleep replay, asymmetric reward clipping, structured transfer shifts, and longer-term fixed-point FPGA-style simulation if the idea survives more software stress first. See `docs/NEXT_EXPERIMENTS.md`.
