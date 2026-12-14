"""Record full sorties of the final policies for the interactive 3D replay (viewer/index.html).

usage: python -m swarm.trace <results_dir> <out.json> [seed]
Records one greedy sortie per condition for the static/reactive rule and the final continual policy
of the same seed, from the same random start, so the two can be compared side by side.
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn
from .env import SwarmEnv, make_seed_cfg, HOLD, CP
from .agent import Agent
from .baseline import ReactivePolicy
from . import config as C

CONDS = [(0, "T0 no threat"), (1, "T1 static jammer"), (2, "T2 UAV loss"), (3, "T3 reactive jammer"),
         (4, "T4 held-out: reactive jammer + UAV loss")]


def load_final(path, sdim):
    ck = torch.load(path, weights_only=False)
    ag = Agent(sdim, ck["cfg"], seed=0)
    ag.actor.load_state_dict(ck["actor"])
    ag.codes = nn.ParameterList([nn.Parameter(c.clone()) for c in ck["codes"]])
    ag.det.store = [np.array(s) for s in ck["store"]]
    ag.det.alias = {int(k): int(v) for k, v in ck["alias"].items()}
    ag.det.n = [200] * len(ag.det.store)
    ag.det.learn = False
    ag.pred.w = np.array(ck["pred_w"])
    return ag


def record(env, pol, task, ep_seed, greedy=True):
    env.rng = np.random.default_rng(ep_seed)
    torch.manual_seed(ep_seed)
    o = env.reset(task)
    if hasattr(pol, "begin_episode"):
        pol.begin_episode()
    fr = []
    ok_c, gen_c = 0.0, 0.0
    while True:
        if isinstance(pol, ReactivePolicy):
            A, tid, jh = pol.act(o), -1, None
        else:
            A, rec = pol.act(o, greedy=greedy, learn_pred=True, allow_new_task=False)
            tid = int(rec["tid"])
            jh = None
        o2, U, d, info = env.step(A)
        par = env.par.copy()
        fr.append(dict(
            u=np.round(env.q, 0).astype(int).tolist(),
            z=env.z.astype(int).tolist(),
            p=[int(x) if x >= 0 else -1 for x in par],          # parent: 0..5 UAV, 6 = CP, -1 = hold
            h=[int(x) if x < 99 else -1 for x in env.h],
            ch=env.ch.astype(int).tolist(), pw=env.pw.astype(int).tolist(),
            j=np.round(env.jam_pos, 0).astype(int).tolist() if env.jam_on else None,
            jc=[int(x) for x in env.jam_ch] if env.jam_on else [],
            g=np.round(env.tgu, 0).astype(int).tolist(),
            a=[int(x) for x in env.attach],
            q=np.round(env.Q.sum((1, 2)), 0).astype(int).tolist(),
            U=round(float(U), 3), dv=round(float(info["deliv"]), 3), cov=round(float(info["cov"]), 2),
            tid=tid))
        o = o2
        if d:
            break
        # running weighted on-time ratio over the last 20 resolved cohorts
    okw, genw = env.wdr_series()
    s = env.summary()
    return dict(frames=fr, wdr_series=[round(float(a / max(b, 1e-9)), 3) for a, b in zip(okw, genw)],
                summary={k: (round(float(v), 4) if v == v else None) for k, v in s.items()})


def main(rdir, out, seed=0, greedy=False):
    """greedy=False records the policy as it is flown (actions sampled from its distribution, as in the live
    training blocks); a randomized channel choice is part of what makes it hard for the reactive jammer to follow."""
    cfg = make_seed_cfg(seed)
    env = SwarmEnv(cfg, np.random.default_rng(0), use_price=True)
    sdim = len(env.reset(0)["state"])
    ours = load_final(f"{rdir}/cl_s{seed}_final.pt", sdim)
    static = ReactivePolicy()
    data = dict(meta=dict(area=C.AREA, cp=C.CP_POS.tolist(), H=C.H, cgu=cfg["cgu"].round(0).tolist(),
                          n_uav=C.N_UAV, k_ch=C.K_CH, rs_t3=C.RS_T3, tau=C.TAU, seed=seed,
                          note="Recorded from the simulator (final policies, same random start for both).", greedy=greedy),
                runs={})
    for task, name in CONDS:
        r = {}
        for mname, pol, price in (("static", static, False), ("ours", ours, True)):
            env.use_price = price
            r[mname] = record(env, pol, task, 90_000 + 17 * task + seed, greedy=greedy)
        data["runs"][str(task)] = dict(name=name, **r)
        print(name, {m: r[m]["summary"]["wdr"] for m in ("static", "ours")}, flush=True)
    with open(out, "w") as f:
        json.dump(data, f, separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0,
         greedy=len(sys.argv) > 4 and sys.argv[4] == "greedy")
