"""Metrics (Project 2, Task 2: M1-M6) and figures from results/*.pkl.

usage: python -m swarm.analyze results figs
"""
import glob
import json
import os
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C

COL = {"cl": "#2a78d6", "finetune": "#eb6834", "scratch": "#1baf7a", "static": "#8a8984",
       "cl_nomem": "#6250d6", "cl_nopred": "#e87ba4", "cl_noprice": "#008300", "oracle3": "#52514e"}
NAME = {"cl": "Continual (ours)", "finetune": "Naive fine-tune", "scratch": "Retrain from scratch",
        "static": "Static/reactive", "cl_nomem": "Ours w/o memory", "cl_nopred": "Ours w/o predictor",
        "cl_noprice": "Ours w/o price", "oracle3": "T3 oracle"}
TASKN = ["T0 baseline", "T1 static jam", "T2 attrition", "T3 reactive jam"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load(d):
    R = {}
    for f in glob.glob(f"{d}/*.pkl"):
        o = pickle.load(open(f, "rb"))
        R.setdefault(o["method"], {})[o["seed"]] = o
    return R


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b2")
    ax.tick_params(colors=INK2, labelsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def live_wdr(o):
    return np.array([s["wdr"] for s in o["live"]])


def block_starts(blocks):
    st, e = [], 0
    for t, n in blocks:
        st.append(e)
        e += n
    return st, e


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    m = x.mean()
    ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, ci


# ------------------------------------------------------------------ metrics
def compute(R):
    M = {}
    seeds = sorted(R.get("cl", {}).keys())
    blocks = R["cl"][seeds[0]]["blocks"]
    st, tot = block_starts(blocks)
    # common references S*_s: scratch snapshot on its own task (T0..T2), oracle on T3
    Sstar = {}
    for s in seeds:
        sc = R["scratch"][s]["snap_eval"]
        Sstar[s] = {k: sc[(k, k)]["wdr"] for k in range(3)}
        Sstar[s][3] = R["oracle3"][s]["final_eval"][(0.0, 3)]["wdr"] if "oracle3" in R and s in R["oracle3"] else np.nan
    M["Sstar"] = {k: mean_ci([Sstar[s][k] for s in seeds]) for k in range(4)}
    for m, runs in R.items():
        if m == "oracle3":
            continue
        out = {}
        ss = [s for s in seeds if s in runs]
        S = np.array([[[runs[s]["snap_eval"][(j, k)]["wdr"] for k in range(4)] for j in range(3)] for s in ss if s in runs])
        out["S"] = S.mean(0).tolist()
        Fs = [np.max(S[:, k:2, k], axis=1) - S[:, 2, k] for k in (0, 1)]
        out["forget"] = mean_ci((Fs[0] + Fs[1]) / 2)
        out["forget_T1"] = mean_ci(Fs[1])
        out["bwt"] = mean_ci(((S[:, 2, 0] - S[:, 0, 0]) + (S[:, 2, 1] - S[:, 1, 1])) / 2)
        st_ref = np.array([[R["static"][s]["final_eval"][(0.0, k)]["wdr"] for k in range(4)] for s in ss])
        out["fwt"] = mean_ci(((S[:, 0, 1] - st_ref[:, 1]) + (S[:, 1, 2] - st_ref[:, 2])) / 2)
        out["G3"] = mean_ci([S[i, 2, 3] / Sstar[s][3] for i, s in enumerate(ss)])
        out["zs_T3"] = mean_ci(S[:, 2, 3])
        # live adaptation per transition (episode resolution)
        W = np.array([live_wdr(runs[s]) for s in ss if s in runs])
        trans = {}
        for bi in range(1, len(blocks)):
            task = blocks[bi][0]
            a = st[bi]
            pre = W[:, a - 5:a].mean(1)
            post = W[:, a:a + 5]
            first = W[:, a]
            ref = np.array([Sstar[s][task] for s in ss])
            rec = []
            reg = []
            nb = blocks[bi][1]
            for i in range(len(W)):
                ma = np.convolve(W[i, a:a + nb], np.ones(3) / 3, mode="valid")
                hit = np.where(ma >= 0.9 * ref[i])[0]
                r = int(hit[0]) if len(hit) else nb
                rec.append(r)
                pk = (C.OMEGA_C * C.LAMBDA_C).sum() * (C.L_EP - 12)
                reg.append(np.clip(ref[i] - W[i, a:a + r], 0, None).sum() * pk)
            settled = W[:, a + nb - 10:a + nb].mean(1)
            trans[f"{bi}:T{task}"] = dict(pre=mean_ci(pre), drop=mean_ci(pre - post.min(1)), first=mean_ci(first),
                                         first5=mean_ci(post.mean(1)), rec=mean_ci(rec), regret=mean_ci(reg),
                                         settled=mean_ci(settled))
        out["trans"] = trans
        out["T0_settled"] = mean_ci(W[:, st[1] - 10:st[1]].mean(1))
        # per-task settled operating metrics from live episodes (last 10 of each block)
        ops = {}
        for bi, (task, nb) in enumerate(blocks):
            a = st[bi] + nb - 10
            keys = ["wdr", "pdr_crit", "d_crit", "d_civ", "d_rout", "E_per_epoch", "e_pkt", "phi_mov", "rho", "cov",
                    "overhead_bits", "loss_acc", "loss_out", "loss_exp", "loss_ovf", "loss_car"]
            ops[f"{bi}:T{task}"] = {k: mean_ci([np.nanmean([runs[s]["live"][e][k] for e in range(a, a + 10)]) for s in ss if s in runs]) for k in keys}
        out["ops"] = ops
        # communication-constrained final evaluation
        fe = runs[ss[0]]["final_eval"]
        if (0.5, 0) in fe:
            out["comm"] = {k: (mean_ci([runs[s]["final_eval"][(0.0, k)]["wdr"] for s in ss]),
                               mean_ci([runs[s]["final_eval"][(0.5, k)]["wdr"] for s in ss])) for k in range(4)}
        out["final"] = {k: mean_ci([runs[s]["final_eval"][(0.0, k)]["wdr"] for s in ss]) for k in range(4)}
        out["live_T3_last20"] = mean_ci(W[:, -20:].mean(1))
        out["live_T1r_first5"] = trans["3:T1"]["first5"]
        if "n_codes" in runs[ss[0]]["live"][-1]:
            out["n_codes"] = mean_ci([runs[s]["live"][-1]["n_codes"] for s in ss])
        M[m] = out
    M["seeds"] = seeds
    M["blocks"] = blocks
    return M


# ------------------------------------------------------------------ figures
def fig_live(R, path, methods=("static", "scratch", "finetune", "cl"), smooth=5, title=None):
    seeds = sorted(R["cl"].keys())
    blocks = R["cl"][seeds[0]]["blocks"]
    st, tot = block_starts(blocks)
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for bi, (t, n) in enumerate(blocks):
        if bi % 2 == 1:
            ax.axvspan(st[bi], st[bi] + n, color="#f1f0ec", zorder=0)
        ax.text(st[bi] + n / 2, 1.035, ["T0", "T1", "T2", "T1 again", "T3 (unseen)"][bi], ha="center", va="bottom",
                fontsize=12, color=INK2, transform=ax.get_xaxis_transform())
    for m in methods:
        if m not in R:
            continue
        W = np.array([live_wdr(R[m][s]) for s in seeds if s in R[m]])
        mu = W.mean(0)
        k = np.ones(smooth) / smooth
        seg = []
        for bi, (t, n) in enumerate(blocks):
            x = mu[st[bi]:st[bi] + n]
            xs = np.array([x[max(0, i - smooth + 1):i + 1].mean() for i in range(n)])   # causal, block-local
            seg.append(xs)
        y = np.concatenate(seg)
        ls = "--" if m == "static" else "-"
        ax.plot(np.arange(tot), y, color=COL[m], lw=2.2, ls=ls, label=NAME[m])
    ax.set_xlim(0, tot)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Training episode (each = one 20-min sortie)", fontsize=12, color=INK2)
    ax.set_ylabel("Weighted on-time delivery (WDR)", fontsize=12, color=INK2)
    ax.legend(loc="lower left", frameon=False, fontsize=11, ncol=len(methods))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_switch_epochs(R, path, block_idx, methods=("static", "finetune", "cl"), W=20, label=""):
    """Epoch-level WDR_W(t) in the first episode after a switch (cohort-indexed)."""
    seeds = sorted(R["cl"].keys())
    blocks = R["cl"][seeds[0]]["blocks"]
    st, _ = block_starts(blocks)
    e0 = st[block_idx]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for m in methods:
        curves = []
        for s in seeds:
            if s not in R[m]:
                continue
            ok = np.concatenate([R[m][s]["ok"][e0 + i] for i in range(2)])
            gen = np.concatenate([R[m][s]["gen"][e0 + i] for i in range(2)])
            c = np.convolve(ok, np.ones(W), "valid") / np.maximum(np.convolve(gen, np.ones(W), "valid"), 1)
            curves.append(c)
        y = np.mean(curves, 0)
        ax.plot(np.arange(len(y)) + W, y, color=COL[m], lw=2.2, ls="--" if m == "static" else "-", label=NAME[m])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Epoch after the switch (5 s each), first 2 episodes", fontsize=11, color=INK2)
    ax.set_ylabel("WDR, 20-epoch window", fontsize=11, color=INK2)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_snapshot(M, path, methods=("finetune", "cl")):
    fig, axes = plt.subplots(1, len(methods), figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    for ax, m in zip(axes, methods):
        S = np.array(M[m]["S"])
        im = ax.imshow(S, vmin=0.3, vmax=1.0, cmap="Blues")
        for j in range(3):
            for k in range(4):
                ax.text(k, j, f"{S[j, k]:.2f}", ha="center", va="center", fontsize=13,
                        color="white" if S[j, k] > 0.75 else INK)
        ax.set_xticks(range(4), ["T0", "T1", "T2", "T3*"], fontsize=11)
        ax.set_yticks(range(3), ["after T0", "after T1", "after T2"], fontsize=11)
        ax.set_title(NAME[m], fontsize=13, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_bars(M, path, key_fn, methods, ylabel, title="", ylim=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    vals = [key_fn(M[m]) for m in methods]
    mu = [v[0] for v in vals]
    ci = [v[1] for v in vals]
    x = np.arange(len(methods))
    ax.bar(x, mu, color=[COL[m] for m in methods], width=0.6, yerr=ci, capsize=4, ecolor="#52514e", edgecolor=SURF, lw=2)
    for i, v in enumerate(mu):
        ax.text(i, v + (ci[i] if not np.isnan(ci[i]) else 0) + 0.01 * (ylim[1] if ylim else 1), f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=INK)
    short = {"static": "Static", "scratch": "Scratch", "finetune": "Fine-tune", "cl": "Ours", "cl_nomem": "Ours\n− memory",
             "cl_nopred": "Ours\n− predictor", "cl_noprice": "Ours\n− price"}
    ax.set_xticks(x, [short[m] for m in methods], fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11, color=INK2)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_switch_pair(R, path, methods=("static", "finetune", "cl"), W=20):
    seeds = sorted(R["cl"].keys())
    blocks = R["cl"][seeds[0]]["blocks"]
    st, _ = block_starts(blocks)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, bi, ttl in zip(axes, (3, 4), ("Return to T1 (after T2)", "First contact with T3")):
        style(ax)
        for m in methods:
            curves = []
            for s in seeds:
                ok, gen = R[m][s]["ok"][st[bi]], R[m][s]["gen"][st[bi]]
                curves.append(np.convolve(ok, np.ones(W), "valid") / np.maximum(np.convolve(gen, np.ones(W), "valid"), 1))
            y = np.mean(curves, 0)
            ax.plot(np.arange(len(y)) + W, y, color=COL[m], lw=2.2, ls="--" if m == "static" else "-", label=NAME[m])
        ax.set_title(ttl, fontsize=13, color=INK, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Epoch after the switch (5 s each)", fontsize=11, color=INK2)
    axes[0].set_ylabel("WDR, 20-epoch window", fontsize=11, color=INK2)
    axes[1].legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def main(rdir, fdir):
    os.makedirs(fdir, exist_ok=True)
    R = load(rdir)
    M = compute(R)
    fig_live(R, f"{fdir}/live_wdr.png")
    if all(m in R for m in ("cl_nomem", "cl_nopred", "cl_noprice")):
        fig_live(R, f"{fdir}/live_ablation.png", methods=("cl", "cl_nomem", "cl_nopred", "cl_noprice"))
    fig_switch_pair(R, f"{fdir}/switch_pair.png")
    fig_switch_epochs(R, f"{fdir}/switch_T1return.png", 3)
    fig_switch_epochs(R, f"{fdir}/switch_T3.png", 4)
    fig_snapshot(M, f"{fdir}/snapshot.png")
    main_m = [m for m in ("static", "scratch", "finetune", "cl") if m in M]
    abl = [m for m in ("cl", "cl_nomem", "cl_nopred", "cl_noprice") if m in M]
    fig_bars(M, f"{fdir}/t3_live.png", lambda o: o["live_T3_last20"], main_m + [m for m in abl if m != "cl"], "WDR, last 20 T3 episodes", ylim=(0, 1))
    fig_bars(M, f"{fdir}/forgetting.png", lambda o: o["forget"], [m for m in main_m if m != "static"] + [m for m in abl if m != "cl"], "Forgetting F (lower is better)")
    json.dump(M, open(f"{fdir}/metrics.json", "w"), indent=1, default=float)
    return M


if __name__ == "__main__":
    M = main(sys.argv[1], sys.argv[2])
