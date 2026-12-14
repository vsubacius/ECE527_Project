"""Final-report tables, statistics and extra figures (on top of analyze.py).

usage: python -m swarm.report <results_dir> <fig_dir>
Writes <fig_dir>/*.png, metrics.json (from analyze) and summary.json + tables.md.
"""
import json
import sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import analyze as A
from .analyze import COL, NAME, style, mean_ci, live_wdr, block_starts, INK, INK2, SURF

MAIN = ("static", "scratch", "finetune", "cl")
ABL = ("cl", "cl_nomem", "cl_nopred", "cl_noprice")
SHORT = {"static": "Static", "scratch": "Scratch", "finetune": "Fine-tune", "cl": "Ours", "cl_nomem": "Ours − memory",
         "cl_nopred": "Ours − predictor", "cl_noprice": "Ours − price", "oracle3": "T3 oracle"}
TN = ["T0", "T1", "T2", "T3", "T4*"]
plt.rcParams["font.family"] = "DejaVu Sans"


def per_seed(R, m, fn):
    return np.array([fn(R[m][s]) for s in sorted(R[m])])


def seeds_common(R, ms):
    return sorted(set.intersection(*[set(R[m]) for m in ms if m in R]))


def paired(R, a, b, fn):
    ss = seeds_common(R, (a, b))
    x = np.array([fn(R[a][s]) for s in ss])
    y = np.array([fn(R[b][s]) for s in ss])
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return dict(n=len(x), diff=np.nan, p=np.nan)
    t = stats.ttest_rel(x, y)
    try:
        w = stats.wilcoxon(x, y).pvalue
    except ValueError:
        w = np.nan
    return dict(n=int(len(x)), diff=float((x - y).mean()), p=float(t.pvalue), p_wilcoxon=float(w),
                wins=int((x > y).sum()), lower=int((x < y).sum()))


# --------------------------------------------------------------- per-run scalar extractors
def f_live_last(k=20):
    return lambda o: float(np.mean([s["wdr"] for s in o["live"][-k:]]))


def f_block_first(bi, k=5):
    def f(o):
        st, _ = block_starts(o["blocks"])
        return float(np.mean([s["wdr"] for s in o["live"][st[bi]:st[bi] + k]]))
    return f


def f_block_settled(bi, k=10):
    def f(o):
        st, _ = block_starts(o["blocks"])
        n = o["blocks"][bi][1]
        return float(np.mean([s["wdr"] for s in o["live"][st[bi] + n - k:st[bi] + n]]))
    return f


def f_final(task, key=0.0, metric="wdr"):
    return lambda o: float(o["final_eval"][(key, task)][metric]) if (key, task) in o["final_eval"] else np.nan


def f_forget(o):
    if not o["snap_eval"]:
        return np.nan
    S = np.array([[o["snap_eval"][(j, k)]["wdr"] for k in range(4)] for j in range(3)])
    return float(((S[:2, 0].max() - S[2, 0]) + (S[1:2, 1].max() - S[2, 1])) / 2)


def f_rec(bi, ref_fn):
    """Episodes until the 3-episode moving average reaches 90% of the reference."""
    def f(o):
        st, _ = block_starts(o["blocks"])
        n = o["blocks"][bi][1]
        w = np.array([s["wdr"] for s in o["live"][st[bi]:st[bi] + n]])
        ma = np.convolve(w, np.ones(3) / 3, "valid")
        ref = ref_fn(o)
        hit = np.where(ma >= 0.9 * ref)[0]
        return float(hit[0]) if len(hit) else float(n)
    return f


def f_ops(bi, key, k=10):
    def f(o):
        st, _ = block_starts(o["blocks"])
        n = o["blocks"][bi][1]
        return float(np.nanmean([o["live"][e][key] for e in range(st[bi] + n - k, st[bi] + n)]))
    return f


# --------------------------------------------------------------- figures
def fig_heldout(R, path):
    ms = [m for m in ("static", "scratch", "finetune", "cl_nomem", "cl") if m in R]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    x = np.arange(len(ms))
    for j, (key, lab, alpha) in enumerate(((0.0, "full messaging", 1.0), (0.5, "50% state messages lost", 0.5))):
        mu, ci = zip(*[mean_ci(per_seed(R, m, f_final(4, key))) for m in ms])
        ax.bar(x + (j - 0.5) * 0.38, mu, 0.36, yerr=ci, capsize=3, color=[COL[m] for m in ms], alpha=alpha,
               edgecolor=SURF, ecolor=INK2, label=lab)
        for i, v in enumerate(mu):
            ax.text(x[i] + (j - 0.5) * 0.38, v + ci[i] + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [SHORT[m] for m in ms], fontsize=10)
    ax.set_ylabel("WDR on held-out T4 (never trained)", fontsize=11, color=INK2)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_ops(R, path):
    ms = [m for m in ("static", "finetune", "cl") if m in R]
    blocks = R["cl"][sorted(R["cl"])[0]]["blocks"]
    labels = ["T0", "T1", "T2", "T1 again", "T3"]
    panels = (("pdr_crit", "Critical packets delivered on time"), ("d_rout", "Routine delay (s)"),
              ("E_per_epoch", "Energy per UAV per epoch (kJ)"), ("loss_exp", "Share of packets expired in queues"))
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), dpi=150)
    fig.patch.set_facecolor(SURF)
    x = np.arange(len(blocks))
    for ax, (key, ttl) in zip(axes, panels):
        style(ax)
        for i, m in enumerate(ms):
            vals = [mean_ci(per_seed(R, m, f_ops(bi, key))) for bi in range(len(blocks))]
            mu = np.array([v[0] for v in vals])
            ci = np.array([v[1] for v in vals])
            if key == "E_per_epoch":
                mu, ci = mu / 1000, ci / 1000
            ax.errorbar(x + (i - 1) * 0.12, mu, yerr=ci, color=COL[m], marker="o", lw=2, capsize=3, label=NAME[m],
                        ls="--" if m == "static" else "-")
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(ttl, fontsize=11, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_mobility(R, path):
    """Mobility vs communication: the same final policy with and without its physical action."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), dpi=150)
    fig.patch.set_facecolor(SURF)
    x = np.arange(5)
    for ax, m in zip(axes, ("static", "cl")):
        style(ax)
        mv = [mean_ci(per_seed(R, m, f_final(k, 0.0))) for k in range(5)]
        hv = [mean_ci(per_seed(R, m, f_final(k, "hover"))) for k in range(5)]
        ax.bar(x - 0.19, [v[0] for v in mv], 0.36, yerr=[v[1] for v in mv], color=COL[m], capsize=3, label="moves + relays")
        ax.bar(x + 0.19, [v[0] for v in hv], 0.36, yerr=[v[1] for v in hv], color=COL[m], alpha=0.4, capsize=3, label="hover only (comm. actions only)")
        for i in range(5):
            ax.text(x[i] - 0.19, mv[i][0] + mv[i][1] + 0.02, f"{mv[i][0]:.2f}", ha="center", fontsize=8)
            ax.text(x[i] + 0.19, hv[i][0] + hv[i][1] + 0.02, f"{hv[i][0]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, TN)
        ax.set_ylim(0, 1.25)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(NAME[m], fontsize=12, color=INK, loc="left")
        ax.set_ylabel("Final-policy WDR", fontsize=11, color=INK2)
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_codes(R, path):
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    for m in ("cl", "cl_nopred", "cl_noprice"):
        if m not in R:
            continue
        C = np.array([[s.get("n_codes", 1) for s in R[m][sd]["live"]] for sd in sorted(R[m])])
        mu = C.mean(0)
        ax.plot(mu, color=COL[m], lw=2, label=NAME[m])
        if m == "cl":
            ax.fill_between(np.arange(len(mu)), C.min(0), C.max(0), color=COL[m], alpha=0.15, lw=0)
    blocks = R["cl"][sorted(R["cl"])[0]]["blocks"]
    st, tot = block_starts(blocks)
    for b in st[1:]:
        ax.axvline(b, color="#b9b8b2", lw=1)
    ax.axhline(4, color=INK2, lw=1, ls=":")
    ax.text(tot * 0.01, 4.1, "4 distinct trained conditions", fontsize=9, color=INK2)
    ax.set_xlim(0, tot)
    ax.set_xlabel("Training episode", fontsize=11, color=INK2)
    ax.set_ylabel("Active task codes", fontsize=11, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


def fig_recovery(R, path, Sref):
    ms = [m for m in ("scratch", "finetune", "cl", "cl_nomem", "cl_nopred", "cl_noprice") if m in R]
    blocks = R["cl"][sorted(R["cl"])[0]]["blocks"]
    trans = [(1, "→ T1"), (2, "→ T2"), (3, "→ T1 again"), (4, "→ T3")]
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor(SURF)
    style(ax)
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        vals = [mean_ci(per_seed(R, m, f_rec(bi, lambda o, t=blocks[bi][0]: Sref[o["seed"]][t]))) for bi, _ in trans]
        ax.bar(np.arange(len(trans)) + (i - len(ms) / 2 + 0.5) * w, [v[0] for v in vals], w * 0.95, yerr=[v[1] for v in vals],
               color=COL[m], capsize=2, label=SHORT[m])
    ax.set_xticks(np.arange(len(trans)), [t[1] for t in trans])
    ax.set_ylabel("Episodes to reach 90% of reference", fontsize=11, color=INK2)
    ax.legend(frameon=False, fontsize=9, ncol=3)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------- main
def main(rdir, fdir):
    M = A.main(rdir, fdir)                     # metrics.json + base figures
    R = A.load(rdir)
    seeds = seeds_common(R, MAIN)
    # per-seed reference S*_k: scratch snapshot on its own task (T0..T2), oracle on T3
    Sref = {}
    for s in R["cl"]:
        Sref[s] = {k: R["scratch"][s]["snap_eval"][(k, k)]["wdr"] for k in range(3)} if s in R.get("scratch", {}) else {k: np.nan for k in range(3)}
        Sref[s][3] = R["oracle3"][s]["final_eval"][(0.0, 3)]["wdr"] if s in R.get("oracle3", {}) else np.nan
    rows = {
        "T0 settled WDR": f_block_settled(0),
        "T1 first 5 eps": f_block_first(1),
        "T1 settled": f_block_settled(1),
        "T2 settled": f_block_settled(2),
        "T1 again, first 5 eps": f_block_first(3),
        "T3 first 5 eps": f_block_first(4),
        "T3 last 20 eps": f_live_last(20),
        "Forgetting F (snapshots)": f_forget,
        "Final T0": f_final(0), "Final T1": f_final(1), "Final T2": f_final(2), "Final T3": f_final(3),
        "Held-out T4": f_final(4),
        "Held-out T4, 50% msg loss": f_final(4, 0.5),
        "Final T1, 50% msg loss": f_final(1, 0.5),
        "Final T3, 50% msg loss": f_final(3, 0.5),
        "Crit. delay T3 (s)": f_ops(4, "d_crit"),
        "Routine delay T0 (s)": f_ops(0, "d_rout"),
        "Energy kJ/UAV-epoch T3": lambda o: f_ops(4, "E_per_epoch")(o) / 1000,
        "Move-energy share T3": f_ops(4, "phi_mov"),
        "Overhead bit/UAV-epoch": f_ops(4, "overhead_bits"),
        "Recovery eps → T1": f_rec(1, lambda o: Sref[o["seed"]][1]),
        "Recovery eps → T1 again": f_rec(3, lambda o: Sref[o["seed"]][1]),
        "Recovery eps → T3": f_rec(4, lambda o: Sref[o["seed"]][3]),
    }
    allm = [m for m in ("static", "scratch", "finetune", "cl", "cl_nomem", "cl_nopred", "cl_noprice") if m in R]
    T = {r: {m: mean_ci(per_seed(R, m, fn)) for m in allm} for r, fn in rows.items()}
    tests = {}
    for r in ("T3 last 20 eps", "T1 again, first 5 eps", "Forgetting F (snapshots)", "Held-out T4", "Held-out T4, 50% msg loss",
              "Final T1", "Final T3", "Recovery eps → T1 again", "Recovery eps → T3", "T3 first 5 eps"):
        tests[r] = {f"cl vs {b}": paired(R, "cl", b, rows[r]) for b in allm if b != "cl"}
    G3 = mean_ci([R["cl"][s]["snap_eval"][(2, 3)]["wdr"] / Sref[s][3] for s in R["cl"] if not np.isnan(Sref[s][3])])
    out = dict(seeds={m: sorted(R[m]) for m in R}, table=T, tests=tests, Sref={k: mean_ci([Sref[s][k] for s in Sref]) for k in range(4)},
               G3_cl=G3, merges={s: R["cl"][s].get("merges", []) for s in R["cl"]})
    json.dump(out, open(f"{fdir}/summary.json", "w"), indent=1, default=float)
    # markdown table
    with open(f"{fdir}/tables.md", "w") as f:
        f.write("| Metric | " + " | ".join(SHORT[m] for m in allm) + " |\n|---|" + "---|" * len(allm) + "\n")
        for r in rows:
            f.write(f"| {r} | " + " | ".join(f"{T[r][m][0]:.2f} ± {T[r][m][1]:.2f}" if not np.isnan(T[r][m][0]) else "–" for m in allm) + " |\n")
        f.write("\nPaired tests over seeds (diff = ours − other, p = paired t-test, wins = seeds where ours is higher)\n\n")
        for r, d in tests.items():
            f.write(f"- **{r}**: " + "; ".join(f"{k.split(' vs ')[1]}: Δ={v['diff']:+.3f}, p={v['p']:.3g}, wins {v.get('wins', 0)}/{v['n']}" for k, v in d.items()) + "\n")
        f.write(f"\nS* references: {out['Sref']}\nG3 (ours zero-shot T3 / oracle): {G3}\n")
    fig_heldout(R, f"{fdir}/heldout_T4.png")
    fig_ops(R, f"{fdir}/ops_by_block.png")
    if "hover" in str(list(R["cl"][sorted(R["cl"])[0]]["final_eval"].keys())):
        fig_mobility(R, f"{fdir}/mobility.png")
    fig_codes(R, f"{fdir}/detector_codes.png")
    fig_recovery(R, f"{fdir}/recovery.png", Sref)
    print(open(f"{fdir}/tables.md").read())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
