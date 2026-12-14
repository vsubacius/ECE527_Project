"""Experiment protocol: T0 -> T1 -> T2 -> T1 -> T3 with learning on, frozen snapshot evaluations.

usage: python -m swarm.run <method> <seed> [outdir]
methods: static, scratch, finetune, cl, cl_nomem, cl_nopred, cl_noprice, oracle3, pretrain
"""
import copy
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
from .env import SwarmEnv, make_seed_cfg
from .agent import Agent
from .baseline import ReactivePolicy

METHODS = {
    "scratch":    dict(cl=False, pred=False, price=False, reset_each_block=True),
    "finetune":   dict(cl=False, pred=False, price=False),
    "cl":         dict(cl=True, pred=True, price=True, mem=True),
    "cl_nomem":   dict(cl=False, pred=True, price=True),
    "cl_nopred":  dict(cl=True, pred=False, price=True, mem=True),
    "cl_noprice": dict(cl=True, pred=True, price=False, mem=True),
    "oracle3":    dict(cl=False, pred=False, price=False),
}
BUDGET = os.environ.get("BUDGET", "full")
if BUDGET == "progress":      # Nov 17 progress-presentation budget
    BLOCKS, N_EV, N_ORACLE = [(0, 50), (1, 60), (2, 60), (1, 30), (3, 50)], 3, 100
else:                         # final-report budget
    BLOCKS, N_EV, N_ORACLE = [(0, 150), (1, 150), (2, 150), (1, 75), (3, 150)], 10, 300
if os.environ.get("QUICK"):
    BLOCKS, N_EV, N_ORACLE = [(0, 2), (1, 2), (2, 2), (1, 1), (3, 2)], 1, 2
EVAL_TASKS = (0, 1, 2, 3, 4)  # 4 = held-out compound condition (reactive jammer + UAV loss), never trained
MSG_LOSS_METHODS = ("static", "scratch", "finetune", "cl", "cl_nomem")
OUT = "results"


def run_episode(env, agent, task, learn=True, greedy=False, allow_new=True, freeze_move=False, trace=None):
    o = env.reset(task)
    if hasattr(agent, "begin_episode"):
        agent.begin_episode()
    traj, rew, tids = [], [], []
    while True:
        if isinstance(agent, ReactivePolicy):
            A = agent.act(o)
            rec = None
        else:
            A, rec = agent.act(o, greedy=greedy, allow_new_task=allow_new)
            tids.append(rec["tid"])
        if freeze_move:
            A[:, 0] = 0
        o, U, d, info = env.step(A)
        if trace is not None:
            trace.append(dict(env=env, info=info, tid=(rec["tid"] if rec is not None else -1)))
        if rec is not None:
            traj.append(rec)
        rew.append(U)
        if d:
            break
    if learn and traj:
        agent.update(traj, rew)
    s = env.summary()
    s["tids"] = tids
    ok, gen = env.wdr_series()
    return s, ok, gen


def evaluate(agent, seed_cfg, task, n, seed, msg_loss=0.0, use_price=True, freeze_move=False):
    ag = copy.deepcopy(agent) if not isinstance(agent, ReactivePolicy) else agent
    env = SwarmEnv(seed_cfg, np.random.default_rng(seed), msg_loss=msg_loss, use_price=use_price)
    res = []
    for _ in range(n):
        s, _, _ = run_episode(env, ag, task, learn=False, greedy=not isinstance(ag, ReactivePolicy), freeze_move=freeze_move)
        res.append(s)
    keys = [k for k in res[0] if k != "tids"]
    return {k: float(np.nanmean([r[k] for r in res])) for k in keys}


# ------------------------------------------------------------------ imitation warm start (T0 only)
def pretrain(seed, outdir):
    path = f"{outdir}/pretrain_s{seed}.pt"
    if os.path.exists(path):
        return path
    cfg = make_seed_cfg(seed)
    env = SwarmEnv(cfg, np.random.default_rng(500 + seed))
    pol = ReactivePolicy()
    ag = Agent(len(env.reset(0)["state"]), dict(cl=False, pred=False), seed=seed)
    data, states, rets = [], [], []
    for ep in range(16):
        o = env.reset(0)
        us, ss = [], []
        while True:
            A = pol.act(o)
            idx = np.where(o["alive"])[0]
            x = ag._prep(o, idx)
            data.append((x, torch.as_tensor(A[idx])))
            ss.append(o["state"])
            o, U, d, _ = env.step(A)
            us.append(U)
            if d:
                break
        g, rr = 0, []
        for u in reversed(us):
            g = u / 2.0 + 0.95 * g
            rr.append(g)
        rets += rr[::-1]
        states += ss
    keys = ["obs", "mf", "rf", "cf", "pf", "mm", "rm", "chb"]
    X = {k: torch.cat([d[0][k] for d in data]) for k in keys}
    Y = torch.cat([d[1] for d in data])
    n = len(Y)
    opt = torch.optim.Adam(ag.actor.parameters(), lr=1e-3)
    for e in range(25):
        perm = torch.randperm(n)
        for s in range(0, n, 512):
            b = perm[s:s + 512]
            code = ag.codes[0].detach()[None].expand(len(b), -1)
            lg = ag.actor(X["obs"][b], code, X["mf"][b], X["rf"][b], X["cf"][b], X["pf"][b], X["mm"][b], X["rm"][b], X["chb"][b])
            loss = sum(F.cross_entropy(lg[h], Y[b, h]) for h in range(4))
            opt.zero_grad()
            loss.backward()
            opt.step()
    # value pre-training on the same rollouts
    S = torch.as_tensor(np.stack(states))
    R = torch.as_tensor(np.array(rets, np.float32))
    vopt = torch.optim.Adam(ag.critic.parameters(), lr=1e-3)
    for e in range(40):
        perm = torch.randperm(len(R))
        for s in range(0, len(R), 256):
            b = perm[s:s + 256]
            vl = F.mse_loss(ag.critic(S[b]), R[b])
            vopt.zero_grad()
            vl.backward()
            vopt.step()
    acc = []
    with torch.no_grad():
        code = ag.codes[0].detach()[None].expand(n, -1)
        lg = ag.actor(X["obs"], code, X["mf"], X["rf"], X["cf"], X["pf"], X["mm"], X["rm"], X["chb"])
        acc = [float((lg[h].argmax(-1) == Y[:, h]).float().mean()) for h in range(4)]
    torch.save(dict(actor=ag.actor.state_dict(), critic=ag.critic.state_dict(), bc_acc=acc, bc_loss=float(loss), v_loss=float(vl)), path)
    print(f"pretrain seed {seed}: BC accuracy move/relay/ch/pw = {np.round(acc, 3)}  value mse {float(vl):.3f}", flush=True)
    return path


def load_init(agent, path):
    ck = torch.load(path)
    agent.actor.load_state_dict(ck["actor"])
    agent.critic.load_state_dict(ck["critic"])
    agent._make_opt()


# ------------------------------------------------------------------ main protocol
def main(method, seed, outdir=OUT):
    os.makedirs(outdir, exist_ok=True)
    cfg = make_seed_cfg(seed)
    t0 = time.time()
    out = dict(method=method, seed=seed, blocks=BLOCKS, live=[], ok=[], gen=[], snap_eval={}, final_eval={})
    if method == "pretrain":
        pretrain(seed, outdir)
        return
    if method == "static":
        pol = ReactivePolicy()
        env = SwarmEnv(cfg, np.random.default_rng(1000 + seed), use_price=False)
        for task, nep in BLOCKS:
            for ep in range(nep):
                s, ok, gen = run_episode(env, pol, task, learn=False)
                s["task"] = task
                out["live"].append(s)
                out["ok"].append(ok)
                out["gen"].append(gen)
        for task in EVAL_TASKS:
            out["final_eval"][(0.0, task)] = evaluate(pol, cfg, task, N_EV, 7000 + seed)
            out["final_eval"][(0.5, task)] = evaluate(pol, cfg, task, N_EV, 7000 + seed, msg_loss=0.5)
            out["final_eval"][("hover", task)] = evaluate(pol, cfg, task, N_EV, 7000 + seed, freeze_move=True)
        for j in range(3):
            for task in range(4):
                out["snap_eval"][(j, task)] = out["final_eval"][(0.0, task)]
    else:
        mc = METHODS[method]
        init = pretrain(seed, outdir)
        env = SwarmEnv(cfg, np.random.default_rng(1000 + seed), use_price=mc["price"])
        ag = Agent(len(env.reset(0)["state"]), mc, seed=seed)
        load_init(ag, init)
        blocks = [(3, N_ORACLE)] if method == "oracle3" else BLOCKS
        for bi, (task, nep) in enumerate(blocks):
            if mc.get("reset_each_block") and bi > 0:
                ag = Agent(len(env.reset(0)["state"]), mc, seed=seed + 100 * bi)
                load_init(ag, init)
            for ep in range(nep):
                s, ok, gen = run_episode(env, ag, task, learn=True)
                s["task"] = task
                s["n_codes"] = ag.n_active()
                out["live"].append(s)
                out["ok"].append(ok)
                out["gen"].append(gen)
            if method != "oracle3" and bi <= 2:
                for et in range(4):
                    out["snap_eval"][(bi, et)] = evaluate(ag, cfg, et, N_EV, 7000 + seed, use_price=mc["price"])
            print(f"[{method} s{seed}] block {bi} task T{task} done  live wdr(last10)={np.mean([x['wdr'] for x in out['live'][-10:]]):.3f}  "
                  f"codes={ag.n_active()}  {time.time() - t0:.0f}s", flush=True)
        for et in EVAL_TASKS:
            out["final_eval"][(0.0, et)] = evaluate(ag, cfg, et, N_EV, 7000 + seed, use_price=mc["price"])
            if method in MSG_LOSS_METHODS:
                out["final_eval"][(0.5, et)] = evaluate(ag, cfg, et, N_EV, 7000 + seed, msg_loss=0.5, use_price=mc["price"])
            if method == "cl":
                out["final_eval"][("hover", et)] = evaluate(ag, cfg, et, N_EV, 7000 + seed, use_price=mc["price"], freeze_move=True)
        if mc["cl"]:
            out["det_store"] = [s.tolist() for s in ag.det.store]
            out["det_alias"] = dict(ag.det.alias)
            out["merges"] = list(ag.merges)
        torch.save(dict(actor=ag.actor.state_dict(), codes=[c.detach().clone() for c in ag.codes],
                        store=[x.copy() for x in ag.det.store], alias=dict(ag.det.alias), det_n=list(ag.det.n),
                        pred_w=ag.pred.w.copy(), cfg=mc), f"{outdir}/{method}_s{seed}_final.pt")
        if mc["pred"]:
            out["pred_w"] = ag.pred.w.tolist()
    out["time"] = time.time() - t0
    with open(f"{outdir}/{method}_s{seed}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"[{method} s{seed}] finished in {out['time']:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else OUT)
