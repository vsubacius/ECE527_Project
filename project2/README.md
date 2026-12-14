# Continual learning for a tactical UAV relay swarm (ECE 627/527 Project 2)

Code for the final report. A NumPy simulator of the Task 1 model (6 UAVs relaying soldier and shelter traffic to a
command post under jamming and UAV loss) and a PyTorch implementation of price-guided continual MAPPO, with the
baselines and ablations required by the assignment.

## Contents

| Path | What it does |
|---|---|
| `swarm/config.py` | Parameters (Task 1, Section 14) |
| `swarm/env.py` | Simulator: A2G/A2A channel with Rayleigh fading, TDD frame, depth-ordered relay sub-slots, price-based airtime split, queues with deadlines, energy, risk, utility U(t), conditions T0–T4, packet log |
| `swarm/baseline.py` | Static/reactive rule (formation + tracking, min-depth routing, reactive channel switch, max power) |
| `swarm/agent.py` | MAPPO actor/critic, factorized layer θ = L s with task codes, task detector with merging, zero-shot codes, replay distillation, online EWC, jamming predictor |
| `swarm/run.py` | One run: T0 → T1 → T2 → T1 → T3 with learning on, frozen snapshots after T0/T1/T2, final evaluation on T0–T4 (incl. 50% message loss and hover-only) |
| `swarm/run_all.py` | Runs the whole grid in parallel, skips finished runs |
| `swarm/analyze.py`, `swarm/report.py` | Metrics M1–M6, paired tests over seeds, all report figures and tables |
| `swarm/trace.py` | Records sorties of the final policies for the 3D replay |
| `viewer/` | Interactive 3D replay (`index.html` + `trace.json` + `three.min.js`), works on GitHub Pages |
| `reproduce_colab.ipynb` | Same pipeline in Google Colab |

## Conditions

| Task | Condition | Used for |
|---|---|---|
| T0 | No threat | training block 1 |
| T1 | 40 dBm jammer on 2 fixed channels | blocks 2 and 4 (return) |
| T2 | One UAV lost at a random epoch (60–180) | block 3 |
| T3 | Reactive jammer: jams the 2 busiest channels near it, chases the swarm | block 5 (unseen before it appears) |
| T4 | T3 jammer **and** a UAV loss at the same time | evaluation only, never trained (held out) |

## Methods

| Name | Memory (codes + detector + EWC + replay) | Predictor | Price split | Reset at each switch |
|---|---|---|---|---|
| `static` | – | – | – | – (no learning) |
| `scratch` | no | no | no | yes, back to the warm start |
| `finetune` | no | no | no | no |
| `cl` (ours) | yes | yes | yes | no |
| `cl_nomem`, `cl_nopred`, `cl_noprice` | ablations of `cl` | | | |
| `oracle3` | trained on T3 only for 300 episodes (reference for G3) | | | |

## Use the saved results (no re-running)

The raw logs of all 80 runs (8 methods × 10 seeds) are in `results.tar.xz` (one `.pkl` per run, about 26 MB
compressed). The final trained policies of every run are in `final_policies.tar.xz` (`*_final.pt`, only needed for
`swarm.trace`). To make every figure and table of the report from them:

```bash
pip install numpy scipy torch matplotlib
cd <this folder>
tar -xJf results.tar.xz                              # creates results/*.pkl
tar -xJf final_policies.tar.xz                       # optional, adds results/*_final.pt
python -m swarm.report results figs                  # figures, metrics.json, summary.json, tables.md (about 10 seconds)
python -m swarm.latex_tables figs report             # LaTeX tables of the report
```

## Reproduce from scratch

```bash
pip install numpy scipy torch matplotlib
cd <this folder>
python -m swarm.run_all results --seeds 0-9          # about 25 CPU-hours; one job per core
python -m swarm.report results figs                  # figures, metrics.json, summary.json, tables.md
python -m swarm.latex_tables figs report            # LaTeX tables of the report
python -m swarm.trace results viewer/trace.json 0    # 3D replay data
python -m http.server -d viewer                      # open http://localhost:8000
```

`BUDGET=full` (default) uses blocks of 150/150/150/75/150 episodes and 10 evaluation episodes;
`BUDGET=progress` reproduces the Nov 17 budget (50/60/60/30/50, 3 evaluations). `QUICK=1` is a 1-minute smoke test.
A GPU does not help: the networks are small and the simulator steps one epoch at a time, so the work is CPU-bound.

Seeds: seed `s` fixes the shelter and jammer positions and jammed channels (`make_seed_cfg`), the training
randomness (`1000 + s`) and the evaluation episodes (`7000 + s`), so every method sees the same evaluation sorties.

## Libraries

NumPy, SciPy, PyTorch, Matplotlib. The 3D viewer uses three.js r128 (MIT licence, bundled as `viewer/three.min.js`).
The model follows N. Wang et al., "Deep Lifelong Learning for Adaptive Semantic-Aware Content Reuse in UAV-Assisted
Metaverse," IEEE TMC 2026 (A2G channel, lifelong learning across tasks, factorized policy θ = L s); all code here is my own.
