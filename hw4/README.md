# ECE 527 Homework 4: Game-Theoretic Formulation of a Tactical UAV Relay Swarm

Code for Homework 4 (Fall 2026). It builds on my Project 2 swarm: 6 UAVs relay traffic to a command post over 4 channels while a ground jammer is active.

The script solves two games over one snapshot of the swarm. In both games each UAV picks a channel and a power level (10/17/23 dBm).

- **Game 1, non-cooperative, complete information:** the jammer type (static T1 or reactive T3) is known. All 12^6 ≈ 3M action profiles are enumerated to find every pure Nash equilibrium, the team optimum and the price of anarchy. Best-response dynamics are also tested from 300 random starts.
- **Game 2, Bayesian:** the jammer type is unknown and each UAV gets a private detector signal (accuracy η). Pure Bayes–Nash equilibria are found by iterated interim best response, then η and the prior μ are swept.

Radio and energy parameters (path loss, noise, γ_th, jammer power, exposure model) are the Project 2 values.

## Run

```
pip install numpy matplotlib
cd hw4
python3 hw4_games.py
```

It takes about 4 minutes. It writes `results.json` and the figures in `fig/`. `run_log.txt` is the console output of the run used in the report.

## Files

| File | What it is |
|---|---|
| `HW4_Subacius.pdf` | The homework write-up |
| `hw4_games.py` | Model, Game 1 enumeration, Game 2 BNE search, sweeps, figures |
| `results.json` | All numbers used in the report |
| `run_log.txt` | Console output of that run |
| `fig/` | Snapshot geometry and BNE sweep figures |
