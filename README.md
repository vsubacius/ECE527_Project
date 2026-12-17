# UAV relay swarm under jamming

Six simulated drones relay radio traffic from squads and shelters to a command post while a jammer tries to
stop them. This repo has the radio simulator, the multi-agent reinforcement learning that flies the swarm, and
a game-theoretic study of the same problem. Solo work for ECE 527/627 at UMass Amherst, Fall 2026.

[![3D replay of one run: six drones linked to a command post, with the jammer's sensing range in red](docs/replay.jpg)](https://vsubacius.github.io/uav-swarm/replay/)

**[Watch the runs in 3D](https://vsubacius.github.io/uav-swarm/replay/)**, learned policy next to a fixed rule.

## Results

Share of priority-weighted traffic delivered on time by the final policies, mean over 10 seeds:

| Condition | Fixed rule | Learned policy |
| --- | --- | --- |
| No threat (T0) | 0.95 | 0.95 |
| Static jammer on two channels (T1) | **0.87** | 0.81 |
| One UAV lost (T2) | 0.85 | 0.83 |
| Reactive jammer that chases the busiest channels (T3) | 0.51 | **0.60** |
| Reactive jammer and a lost UAV, never trained on (T4) | 0.42 | **0.50** |

The learned policy helps most when the jammer adapts. Against a static jammer the fixed rule still came out ahead.
Confidence intervals, ablations and paired tests are in [`project2/figs/tables.md`](project2/figs/tables.md).

## What is here

| Folder | Contents |
| --- | --- |
| [`project2/`](project2/) | Simulator, continual MAPPO training, baselines, analysis and the 3D viewer. Its [README](project2/README.md) explains how to reproduce every figure |
| [`hw4/`](hw4/) | The swarm against a jammer as a non-cooperative and a Bayesian game, with every pure Nash equilibrium found by enumeration |
