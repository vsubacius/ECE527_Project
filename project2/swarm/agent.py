"""Price-guided continual MAPPO (HW3 Q1b) and the learning baselines.

Components (switchable for baselines/ablations):
  * MAPPO, parameter sharing, centralized critic, factorized masked heads
    (move, relay, channel, power) that score each option from its features
  * factorized last layer theta = L s with a task code s (DC-ELLA-style)
  * task descriptor + change detector that picks a stored code or infers a new one
  * online EWC on shared weights and per-task replay (policy distillation)
  * online jamming predictor (logistic) whose forecast is an input and a channel-logit penalty
  * price-based airtime split (lives in the environment: use_price)
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import SwarmEnv

OBS, FM, FR, FC, FP = SwarmEnv.OBS_DIM, SwarmEnv.F_MOVE, SwarmEnv.F_RELAY, SwarmEnv.F_CH, SwarmEnv.F_PW
KB = 4          # number of basis matrices / code size
HID = 64


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(OBS, 128), nn.Tanh(), nn.Linear(128, HID), nn.Tanh())
        L = torch.zeros(KB, HID, HID)
        for k in range(KB):
            nn.init.orthogonal_(L[k], gain=1.0 if k == 0 else 0.3)
        self.L = nn.Parameter(L)
        self.b = nn.Parameter(torch.zeros(HID))
        self.h_move, self.h_relay = mlp(HID + FM, 64, 1), mlp(HID + FR, 64, 1)
        self.h_ch, self.h_pw = mlp(HID + FC, 64, 1), mlp(HID + FP, 64, 1)

    def shared_params(self):
        return [p for n, p in self.named_parameters()]

    def forward(self, obs, code, mf, rf, cf, pf, mm, rm, chb):
        h = self.trunk(obs)
        W = torch.einsum("bk,kij->bij", code, self.L)
        z = torch.tanh(torch.einsum("bij,bj->bi", W, h) + self.b)

        def score(head, f):
            zz = z[:, None, :].expand(-1, f.shape[1], -1)
            return head(torch.cat([zz, f], -1))[..., 0]

        lm = score(self.h_move, mf).masked_fill(~mm, -1e9)
        lr = score(self.h_relay, rf).masked_fill(~rm, -1e9)
        lc = score(self.h_ch, cf) + chb
        lp = score(self.h_pw, pf)
        return [lm, lr, lc, lp]


class Critic(nn.Module):
    def __init__(self, sdim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(sdim, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, s):
        return self.net(s)[..., 0]


# ------------------------------------------------------------------ predictor
class JamPredictor:
    """Online logistic model: P(channel k jammed at t | local features at t-1)."""

    def __init__(self, lr=0.1):
        self.w = np.zeros(9)
        self.lr = lr
        self.prev_feat = None
        self.hist = []

    def features(self, o):
        jam = (o["jam_db"] > 3.0).astype(float)                   # (N,K) sensed in last epoch
        prev = self.hist[-1] if self.hist else np.zeros_like(jam)
        tr = o["traffic"]                                          # (N,K) own traffic last epoch
        rx = o["rx"]
        local = rx.astype(float) @ tr                              # self + heard neighbours
        share = local / np.maximum(local.sum(1, keepdims=True), 1)
        near = (o["jam_db"].max(1) >= 25.0).astype(float)         # UAVs that report strong jamming
        loc_n = (rx * near[None]).astype(float) @ tr
        share_n = loc_n / np.maximum(loc_n.sum(1, keepdims=True), 1)
        own = np.eye(tr.shape[1])[o["ch_last"]]
        nj = jam.sum(1, keepdims=True) / 2 * np.ones_like(jam)
        lvl = o["jam_db"] / 40
        f = np.stack([np.ones_like(jam), jam, prev, share, own, nj, lvl, jam * share, share_n], -1)
        self.hist.append(jam)
        if len(self.hist) > 3:
            self.hist.pop(0)
        return f, jam

    def step(self, o, learn=True):
        f, jam_now = self.features(o)
        alive = o["alive"]
        if learn and self.prev_feat is not None:
            pf = self.prev_feat[alive]
            y = jam_now[alive]
            p = 1 / (1 + np.exp(-(pf @ self.w)))
            g = ((p - y)[..., None] * pf).reshape(-1, len(self.w)).mean(0)
            self.w -= self.lr * g * 10
        self.prev_feat = f
        return 1 / (1 + np.exp(-(f @ self.w)))

    def reset_episode(self):
        self.prev_feat = None
        self.hist = []


# ------------------------------------------------------------------ task detector
class TaskDetector:
    """Swarm-level descriptor (UAVs broadcast an 8-number summary) + nearest-match / new-task rule."""
    W = np.array([1.0, 1.0, 2.0, 10.0, 1.0, 2.0])

    def __init__(self, thr=0.4, persist=30, merge=0.9):
        self.thr, self.persist, self.merge_frac = thr, persist, merge
        self.alias = {}            # merged task id -> surviving task id
        self.learn = True
        self.n = []
        self.store = []            # descriptors of known tasks
        self.cur = None
        self.m = None
        self.cnt_new = 0
        self.prev_jam = None
        self.prev_share = None

    def descriptor(self, o):
        a = o["alive"]
        jam = (o["jam_db"] > 3.0)
        tr = o["traffic"]
        local = o["rx"].astype(float) @ tr
        share = local / np.maximum(local.sum(1, keepdims=True), 1)
        flip = 0.0 if self.prev_jam is None else (jam != self.prev_jam)[a].mean()
        reac = 0.0 if self.prev_share is None else (jam * self.prev_share)[a].sum(1).mean()
        self.prev_jam, self.prev_share = jam, share
        heard = o["rx"][a].sum(1).mean() / len(a)
        return np.array([jam[a].sum(1).mean() / 2, o["jam_db"][a].max(1).mean() / 40, flip,
                         a.sum() / len(a), o["ack"][a].mean(), reac])

    def reset_episode(self):
        self.prev_jam = self.prev_share = None
        self.m = None

    def update(self, o, allow_new=True):
        d = self.descriptor(o)
        self.m = d if self.m is None else 0.9 * self.m + 0.1 * d
        if not self.store:
            self.store.append(self.m.copy())
            self.n.append(1)
            self.cur = 0
            return self.cur, False
        dist = np.array([np.sqrt((self.W * (self.m - s) ** 2).sum()) if i not in self.alias else np.inf
                         for i, s in enumerate(self.store)])
        j = int(np.argmin(dist))
        created = False
        if dist[j] < self.thr:
            self.cnt_new = 0
            self.cur = j
            if self.learn and (dist[j] < 0.5 * self.thr or self.n[j] < 40):      # refine the stored descriptor of the matched task (running mean)
                self.n[j] += 1
                self.store[j] += (self.m - self.store[j]) / min(self.n[j], 200)
        else:
            self.cnt_new += 1
            if self.cnt_new >= self.persist:
                self.store.append(self.m.copy())
                self.n.append(1)
                self.cur = len(self.store) - 1
                self.cnt_new = 0
                created = True
        return self.cur, created

    def active(self):
        return [i for i in range(len(self.store)) if i not in self.alias]

    def merge_close(self):
        """Fix over-splitting: merge a stored task into an older one when their descriptors have
        converged to within merge_frac * thr. Returns the list of (merged, kept) pairs."""
        out = []
        act = self.active()
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                i, j = act[a], act[b]
                if i in self.alias or j in self.alias:
                    continue
                d = np.sqrt((self.W * (self.store[i] - self.store[j]) ** 2).sum())
                if d < self.merge_frac * self.thr:
                    ni, nj = self.n[i], self.n[j]
                    self.store[i] = (ni * self.store[i] + nj * self.store[j]) / (ni + nj)
                    self.n[i] = ni + nj
                    self.alias[j] = i
                    out.append((j, i))
        return out


# ------------------------------------------------------------------ agent
class Agent:
    def __init__(self, sdim, method_cfg, seed=0, lr=1e-4):
        torch.manual_seed(seed)
        self.cfg = method_cfg
        self.cl = method_cfg.get("cl", False)
        self.pred_on = method_cfg.get("pred", False)
        self.sdim = sdim
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        self._build()
        self.pred = JamPredictor()
        self.det = TaskDetector()
        self.cur_tid = 0
        self.replay = {}
        self.ewc_F = None
        self.ewc_star = None
        self.ep_count = 0
        self.desc_codes = {}
        self.merges = []

    def _build(self):
        self.actor = Actor()
        self.critic = Critic(self.sdim)
        self.codes = nn.ParameterList([nn.Parameter(torch.tensor([1.0, 0, 0, 0]))])
        self._make_opt()

    def _make_opt(self):
        self.opt = torch.optim.Adam([
            {"params": self.actor.parameters(), "lr": self.lr},
            {"params": self.critic.parameters(), "lr": 1e-3},
            {"params": self.codes.parameters(), "lr": 3e-3}])

    def reset_weights(self, seed):
        torch.manual_seed(seed)
        self._build()

    # ---------------------------------------------------------- acting
    def begin_episode(self):
        self.pred.reset_episode()
        self.det.reset_episode()
        if self.cl and self.cfg.get("merge", True):
            for j, i in self.det.merge_close():
                self.merges.append((self.ep_count, j, i))
                if j in self.replay:
                    items = self.replay.pop(j)
                    for it in items:
                        it["tid"] = torch.full_like(it["tid"], i)
                    buf = self.replay.setdefault(i, [])
                    buf.extend(items)
                    while sum(len(b["tid"]) for b in buf) > 4000:
                        buf.pop(0)

    def n_active(self):
        return len(self.det.active()) if self.cl else 1

    def _prep(self, o, idx):
        N = o["obs"].shape[0]
        obs = o["obs"].copy()
        cf = o["ch_f"].copy()
        chb = np.zeros((N, 4), np.float32)
        if self.pred_on:
            jh = self.pred.step(o, learn=self.pred_learn)
            obs[:, SwarmEnv.JHAT_OBS] = jh
            cf[:, :, SwarmEnv.JHAT_CH] = jh
            chb = -3.0 * (jh > 0.5)
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x)[idx], dtype=dt)
        return dict(obs=t(obs), mf=t(o["move_f"]), rf=t(o["relay_f"]), cf=t(cf), pf=t(o["pw_f"]),
                    mm=t(o["move_m"], torch.bool), rm=t(o["relay_m"], torch.bool), chb=t(chb))

    def act(self, o, greedy=False, learn_pred=True, allow_new_task=True):
        self.pred_learn = learn_pred
        if self.cl:
            tid, created = self.det.update(o, allow_new=allow_new_task)
            while tid >= len(self.codes):
                self._new_code()
            self.cur_tid = tid
        else:
            self.cur_tid = 0
        idx = np.where(o["alive"])[0]
        x = self._prep(o, idx)
        code = self.codes[self.cur_tid].detach()[None].expand(len(idx), -1)
        with torch.no_grad():
            logits = self.actor(x["obs"], code, x["mf"], x["rf"], x["cf"], x["pf"], x["mm"], x["rm"], x["chb"])
        acts, logp, probs = [], 0, []
        for lg in logits:
            d = torch.distributions.Categorical(logits=lg)
            a = lg.argmax(-1) if greedy else d.sample()
            acts.append(a)
            logp = logp + d.log_prob(a)
            probs.append(d.probs)
        A = np.zeros((o["obs"].shape[0], 4), int)
        A[:, 1] = 6
        A[idx] = torch.stack(acts, -1).numpy()
        rec = dict(x=x, a=torch.stack(acts, -1), logp=logp, tid=self.cur_tid, probs=probs, state=o["state"])
        return A, rec

    def _new_code(self):
        """Zero-shot code for a new task: ridge map descriptor -> code over stored tasks (dictionary D)."""
        known = [i for i in range(len(self.codes))]
        S = torch.stack([self.codes[i].detach() for i in known]).numpy()
        M = np.array([self.det.store[i] for i in known])
        m_new = self.det.store[len(self.codes)]
        if len(known) >= 2:
            Mb = np.hstack([M, np.ones((len(M), 1))])
            D = np.linalg.solve(Mb.T @ Mb + 0.1 * np.eye(Mb.shape[1]), Mb.T @ S)
            s = np.append(m_new, 1) @ D
        else:
            s = S[0]
        self.codes.append(nn.Parameter(torch.tensor(s, dtype=torch.float32)))
        self._make_opt()

    # ---------------------------------------------------------- learning
    def update(self, traj, rewards, epochs=4, mb=384, gamma=0.95, lam=0.95, clip=0.15, ent=0.003):
        T = len(traj)
        S = torch.as_tensor(np.stack([r["state"] for r in traj]))
        R = torch.as_tensor(np.array(rewards, np.float32)) / 2.0
        with torch.no_grad():
            V = self.critic(S)
        adv = torch.zeros(T)
        g = 0
        for t in reversed(range(T)):
            nv = V[t + 1] if t + 1 < T else 0.0
            delta = R[t] + gamma * nv - V[t]
            g = delta + gamma * lam * g
            adv[t] = g
        ret = adv + V
        # flatten agent-steps
        keys = ["obs", "mf", "rf", "cf", "pf", "mm", "rm", "chb"]
        X = {k: torch.cat([r["x"][k] for r in traj]) for k in keys}
        Aall = torch.cat([r["a"] for r in traj])
        LP = torch.cat([r["logp"] for r in traj])
        tix = torch.cat([torch.full((len(r["a"]),), r["tid"], dtype=torch.long) for r in traj])
        tstep = torch.cat([torch.full((len(r["a"]),), t, dtype=torch.long) for t, r in enumerate(traj)])
        ADV = adv[tstep]
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n = len(Aall)
        # replay memory (store this episode's agent-steps with their action probabilities)
        if self.cl and self.cfg.get("mem", True):
            P = [torch.cat([r["probs"][h] for r in traj]) for h in range(4)]
            for tid in tix.unique().tolist():
                m = (tix == tid).nonzero()[:, 0]
                m = m[torch.randperm(len(m))[:600]]
                item = {k: X[k][m] for k in keys}
                item["P"] = [p[m] for p in P]
                item["tid"] = tix[m]
                buf = self.replay.setdefault(tid, [])
                buf.append(item)
                while sum(len(b["tid"]) for b in buf) > 4000:
                    buf.pop(0)
        dom = int(tix.mode().values) if n else 0
        old_tasks = [k for k in self.replay if k != dom and self.replay[k]]
        stats = dict(pl=0, vl=0, kd=0, ewc=0)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for s in range(0, n, mb):
                b = perm[s:s + mb]
                code = torch.stack([self.codes[i] for i in range(len(self.codes))])[tix[b]]
                lg = self.actor(X["obs"][b], code, X["mf"][b], X["rf"][b], X["cf"][b], X["pf"][b], X["mm"][b], X["rm"][b], X["chb"][b])
                lp, en = 0, 0
                for h in range(4):
                    d = torch.distributions.Categorical(logits=lg[h])
                    lp = lp + d.log_prob(Aall[b, h])
                    en = en + d.entropy()
                ratio = torch.exp(lp - LP[b])
                a_ = ADV[b]
                pl = -torch.min(ratio * a_, torch.clamp(ratio, 1 - clip, 1 + clip) * a_).mean() - ent * en.mean()
                sb = tstep[b].unique()
                vl = F.mse_loss(self.critic(S[sb]), ret[sb])
                loss = pl + 0.5 * vl
                if self.cl and self.cfg.get("mem", True):
                    if old_tasks:
                        kd = self._distill(old_tasks)
                        loss = loss + 1.0 * kd
                        stats["kd"] += float(kd)
                    if self.ewc_F is not None:
                        ew = self._ewc()
                        loss = loss + ew
                        stats["ewc"] += float(ew)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()) + list(self.codes.parameters()), 0.5)
                self.opt.step()
                stats["pl"] += float(pl.detach())
                stats["vl"] += float(vl.detach())
        self.ep_count += 1
        if self.cl and self.cfg.get("mem", True) and self.ep_count % 20 == 0 and self.replay:
            self._consolidate()
        return stats

    def _sample_replay(self, tasks, k=192):
        items = [b for t in tasks for b in self.replay[t]]
        it = items[self.rng.integers(len(items))]
        m = torch.randint(len(it["tid"]), (min(k, len(it["tid"])),))
        return {kk: (v[m] if not isinstance(v, list) else [p[m] for p in v]) for kk, v in it.items()}

    def _distill(self, tasks):
        r = self._sample_replay(tasks)
        code = torch.stack([self.codes[i] for i in range(len(self.codes))])[r["tid"]].detach()
        lg = self.actor(r["obs"], code, r["mf"], r["rf"], r["cf"], r["pf"], r["mm"], r["rm"], r["chb"])
        kd = 0
        for h in range(4):
            p_old = r["P"][h]
            logq = F.log_softmax(lg[h], -1)
            kd = kd + (p_old * (torch.log(p_old + 1e-8) - logq)).sum(-1).mean()
        return kd

    def _consolidate(self, nb=12):
        """Online EWC: Fisher diag on replay samples of all tasks, theta* = current."""
        params = list(self.actor.parameters())
        Fi = [torch.zeros_like(p) for p in params]
        for _ in range(nb):
            r = self._sample_replay(list(self.replay.keys()), k=64)
            code = torch.stack([self.codes[i] for i in range(len(self.codes))])[r["tid"]].detach()
            lg = self.actor(r["obs"], code, r["mf"], r["rf"], r["cf"], r["pf"], r["mm"], r["rm"], r["chb"])
            ll = 0
            for h in range(4):
                d = torch.distributions.Categorical(logits=lg[h])
                ll = ll + d.log_prob(d.sample()).mean()
            self.actor.zero_grad()
            ll.backward()
            for f, p in zip(Fi, params):
                if p.grad is not None:
                    f += p.grad.detach() ** 2 / nb
        mean = torch.cat([f.flatten() for f in Fi]).mean() + 1e-12
        Fi = [f / mean for f in Fi]
        if self.ewc_F is None:
            self.ewc_F = Fi
        else:
            self.ewc_F = [0.5 * a + b for a, b in zip(self.ewc_F, Fi)]
        self.ewc_star = [p.detach().clone() for p in params]

    def _ewc(self, lam=200.0):
        tot, cnt = 0, 0
        for f, p, s in zip(self.ewc_F, self.actor.parameters(), self.ewc_star):
            tot = tot + (f * (p - s) ** 2).sum()
            cnt += p.numel()
        return lam * tot / cnt

    # ---------------------------------------------------------- snapshots
    def snapshot(self):
        return dict(actor=copy.deepcopy(self.actor.state_dict()), codes=[c.detach().clone() for c in self.codes],
                    pred_w=self.pred.w.copy(), store=[s.copy() for s in self.det.store])

    def load_snapshot(self, snap):
        self.actor.load_state_dict(snap["actor"])
        self.codes = nn.ParameterList([nn.Parameter(c.clone()) for c in snap["codes"]])
        self.pred.w = snap["pred_w"].copy()
        self.det.store = [s.copy() for s in snap["store"]]
        self.det.n = [100] * len(self.det.store)
        self._make_opt()
