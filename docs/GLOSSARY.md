# Glossary

Plain-English translations for the weird words.

## Cell

A tiny processing point in the grid. It receives signal, responds to the input, and routes activity to the next row.

## Route

A possible path from one cell to another. In this toy model, each cell can send signal down-left, down, or down-right.

## Conductance

A made-up simulation value for how easy a route is to reuse. It is inspired by the idea of a path becoming easier after repeated use. It is not electrical conductance in a real chip.

## Diversity pressure

A rule that says: "Stop sending everything through the same crowded hallway." If one downstream cell is used too much, the router becomes more willing to try alternatives.

## Reserve cell

A dormant backup cell. It stays inactive at first, then can wake up near damage.

## Damage

A simulated cell failure. The cell is turned off and the grid has to route around it.

## Recovery

The grid trains again after damage and tries to regain accuracy.

## Sleep

Idle-time consolidation. Frequently used routes get slightly stronger and weak routes decay.

## Logits

Raw class scores before choosing the final prediction. The biggest score wins.

## FPGA

A reconfigurable chip that can be programmed after manufacturing. In this project, FPGA-style work is a longer-term bridge between Python simulation and hardware thinking.

## Local learning

In this project, local means the grid updates small nearby route weights instead of using full deep-network backpropagation. It does not yet mean fully label-free biological learning.
