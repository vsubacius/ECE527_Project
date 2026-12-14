"""Run the whole experiment grid in parallel (local machine or Colab).

usage: python -m swarm.run_all <results_dir> [--seeds 0-9] [--methods all] [--jobs N]
Skips any (method, seed) whose result file already exists, so it can be stopped and restarted.
Budget is set by the BUDGET environment variable (full | progress); QUICK=1 is a smoke test.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ALL = ["cl", "finetune", "scratch", "static", "oracle3", "cl_nomem", "cl_nopred", "cl_noprice"]


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def run(cmd, log):
    with open(log, "a") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    methods = ALL if a.methods == "all" else a.methods.split(",")
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    py = [sys.executable, "-W", "ignore", "-m", "swarm.run"]
    with ThreadPoolExecutor(a.jobs) as ex:                          # imitation warm starts first
        list(ex.map(lambda s: run(py + ["pretrain", str(s), a.out], f"{a.out}/logs/pretrain.log"), seeds))
    jobs = [(m, s) for m in methods for s in seeds if not os.path.exists(f"{a.out}/{m}_s{s}.pkl")]
    print(f"{len(jobs)} runs to do on {a.jobs} workers", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for (m, s), rc in zip(jobs, ex.map(lambda j: run(py + [j[0], str(j[1]), a.out], f"{a.out}/logs/{j[0]}_s{j[1]}.log"), jobs)):
            print(f"{m} seed {s}: {'ok' if rc == 0 else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
