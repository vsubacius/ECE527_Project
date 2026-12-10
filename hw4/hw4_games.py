"""
ECE 627/527 Homework 4 - game-theoretic versions of my Project 2 swarm
(tactical UAV relay swarm, 6 UAVs, 4 channels, command post (CP) as sink, jamming).

One-epoch "channel + power" game among the six transmitting UAVs.
  Game 1: non-cooperative static game, complete information (jammer type known).
  Game 2: Bayesian game, the jammer type (static T1 / reactive T3) is unknown,
          and every UAV only has a private, noisy detector signal about it.

Radio numbers (noise, path loss, gamma_th, P_J, power levels, exposure model) are the
Project 2 values from uav_swarm_params.py.

Run:  python3 hw4_games.py        (about 1 min, writes results.json and figures to ../fig)
"""
import itertools, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig"); os.makedirs(FIG, exist_ok=True)

# ---------------- Project 2 parameters ----------------
C0, FC, B, H = 299_792_458.0, 2.4e9, 1e6, 120.0
NF_DB, N0_DBM_HZ, GAMMA_TH_DB = 7.0, -174.0, 3.0
P_LEVELS_DBM = np.array([10.0, 17.0, 23.0])
PJ_DBM = 40.0
A_LOS, B_LOS, ETA_LOS, ETA_NLOS = 4.88, 0.43, 0.1, 21.0
KAPPA, THETA_EXP = 0.5, 1.0
K_CH, N = 4, 6
OMEGA_C = dict(crit=1.0, civ=0.6, rout=0.2)
LOAD = dict(crit=12, civ=15, rout=16)            # packets/epoch, whole swarm (Project 2 T0 load)

dbm2w = lambda x: 10 ** ((np.asarray(x) - 30) / 10)
lin = lambda x: 10 ** (x / 10)
SIG2 = dbm2w(N0_DBM_HZ + 10 * np.log10(B) + NF_DB)
G_TH = lin(GAMMA_TH_DB)
P_W = dbm2w(P_LEVELS_DBM); PMAX = P_W.max()

def fspl(d): return 20 * np.log10(4 * np.pi * FC * d / C0)
def p_los(dh):
    th = np.degrees(np.arctan2(H, dh)); return 1 / (1 + A_LOS * np.exp(-B_LOS * (th - A_LOS)))
def pl_a2g(dh):
    p = p_los(dh); return fspl(np.hypot(dh, H)) + p * ETA_LOS + (1 - p) * ETA_NLOS
def gain_db(a, b, a_air, b_air):
    """path gain (negative dB) between nodes a and b; air-air uses free space, air-ground Al-Hourani"""
    d = np.hypot(*(np.array(a) - np.array(b)))
    if a_air and b_air: return -fspl(d)
    return -pl_a2g(d)

# ---------------- snapshot geometry (one epoch of T1/T3) ----------------
CP = (2500.0, 500.0)
UAV = {1: (2500, 900), 2: (1600, 1300), 3: (2900, 1800), 4: (1200, 2200), 5: (3300, 2700), 6: (1600, 3100)}
RX = {1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4}         # next hop r_i (0 = CP); two branches of depth 3
JAM = (4400.0, 3400.0)                            # ground jammer
STATIC_SET = (0, 1)                               # T1 jams channels 1 and 2
def pos(v): return CP if v == 0 else UAV[v]

# per-link weight w_i = class-weighted traffic carried (own cell + subtree)
w_cell = sum(OMEGA_C[c] * LOAD[c] for c in LOAD) / N
sub = {i: 1 for i in UAV}
for i in sorted(UAV, reverse=True):
    if RX[i] != 0: sub[RX[i]] += sub[i]
W = np.array([w_cell * sub[i] for i in range(1, N + 1)])
W_TOT = w_cell * N
WN = W / W_TOT                                     # normalized weights, sum over gateways = 1

# gain matrix G[j, i] = gain from transmitter j to the receiver of link i (linear)
G = np.zeros((N, N))
for j in range(1, N + 1):
    for i in range(1, N + 1):
        if pos(j) != pos(RX[i]):
            G[j - 1, i - 1] = lin(gain_db(pos(j), pos(RX[i]), True, RX[i] != 0))
# hop depth: links of depth d use relay sub-slot d (Project 2 frame has H_max = 4 sub-slots), so only
# links of the same depth can interfere; siblings share a receiver and take turns (TDMA, Project 2 Eq. 8)
DEPTH = {}
for i in sorted(UAV):
    DEPTH[i] = 1 if RX[i] == 0 else DEPTH[RX[i]] + 1
COUP = np.array([[1.0 if (j != i and DEPTH[j + 1] == DEPTH[i + 1] and RX[j + 1] != RX[i + 1]) else 0.0
                  for i in range(N)] for j in range(N)])
GJ_RX = np.array([0.0 if RX[i] == 0 else lin(gain_db(JAM, pos(RX[i]), False, True)) for i in range(1, N + 1)])  # CP not jammed (J_k0 = 0)
GJ_TX = np.array([lin(gain_db(UAV[j], JAM, True, False)) for j in range(1, N + 1)])  # what the jammer hears from UAV j
PJ = dbm2w(PJ_DBM)

# actions: a = 3*k + l  (channel k = 0..3, power level l = 0..2)
NA = K_CH * len(P_W)
ACTS = [(k, l) for k in range(K_CH) for l in range(len(P_W))]
def act_name(a): k, l = ACTS[a]; return f"ch{k+1}/{int(P_LEVELS_DBM[l])}"

def exposure(pw):  # Project 2 exposure with JNR term off: rho = 1 - exp(-kappa p / pmax)
    return 1 - np.exp(-KAPPA * pw / PMAX)

def payoffs(prof, theta):
    """prof: (M, N) int actions; theta 'S' (static, T1) or 'R' (reactive, T3). returns (M, N) payoffs and q"""
    k = prof // 3; p = P_W[prof % 3]
    same = (k[:, :, None] == k[:, None, :])                  # [m, j, i]
    I = np.einsum('mji,ji,mj->mi', same, COUP * G, p)
    if theta == 'S':
        jammed = np.isin(k, STATIC_SET)
    else:  # reactive: jams the 2 channels with the most received energy at the jammer (sensed last epoch)
        E = np.zeros((prof.shape[0], K_CH))
        for j in range(N):
            np.add.at(E, (np.arange(prof.shape[0]), k[:, j]), p[:, j] * GJ_TX[j])
        E = E + 1e-30 * np.arange(K_CH)[None, ::-1]             # tie-break: lower channel index first
        top = np.argsort(-E, axis=1)[:, :2]
        jammed = (k[:, :, None] == top[:, None, :]).any(-1)
    J = jammed * PJ * GJ_RX[None, :]
    S = p * np.diag(G)[None, :]
    q = np.exp(-G_TH * (SIG2 + I + J) / S)                  # Rayleigh success prob = 1 - P_out
    u = WN[None, :] * q - THETA_EXP / N * exposure(p)
    return u, q

def all_profiles():
    idx = np.indices((NA,) * N).reshape(N, -1).T
    return idx.astype(np.int16)

def flat(prof):  # profile -> row index in the full table
    return np.ravel_multi_index(prof.T, (NA,) * N)

def full_table(theta, chunk=400_000):
    P = all_profiles(); U = np.empty((P.shape[0], N), np.float32); Q = np.empty_like(U)
    for s in range(0, P.shape[0], chunk):
        U[s:s + chunk], Q[s:s + chunk] = payoffs(P[s:s + chunk].astype(np.int64), theta)
    return U, Q

def pure_nash(U, tol=1e-9):
    """mask of profiles where no player gains by a unilateral deviation"""
    T = U.reshape((NA,) * N + (N,))
    ok = np.ones((NA,) * N, bool)
    for i in range(N):
        best = T[..., i].max(axis=i, keepdims=True)
        ok &= T[..., i] >= best - tol
    return ok.reshape(-1)

def describe(prof, U, Q, theta):
    r = flat(prof[None])[0]
    return dict(profile=[act_name(a) for a in prof], payoff=[round(float(x), 4) for x in U[r]],
                q=[round(float(x), 3) for x in Q[r]], welfare=round(float(U[r].sum()), 4),
                delivered=round(float((WN * Q[r]).sum()), 4))

# ---------------- Bayesian game ----------------
def bayes_setup(mu, eta):
    """common prior: P(R)=mu, each UAV's detector says the right type with prob eta, independent given theta"""
    types = list(itertools.product((0, 1), repeat=N))      # 0 = signal 's', 1 = signal 'r'
    pr = {}
    for th, pth in ((0, 1 - mu), (1, mu)):
        for t in types:
            pr[(th, t)] = pth * np.prod([eta if ti == th else 1 - eta for ti in t])
    return types, pr

def interim(i, ti, a, sigma, Ut, types, pr):
    """expected payoff of player i with signal ti playing a, others follow sigma (N x 2 actions)"""
    num = den = 0.0
    for (th, t), p in pr.items():
        if t[i] != ti or p == 0: continue
        prof = np.array([a if j == i else sigma[j, t[j]] for j in range(N)])
        num += p * Ut[th][flat(prof[None])[0], i]; den += p
    return num / den

def interim_all(i, ti, sigma, Ut, types, pr):
    vals = np.zeros(NA); den = 0.0
    for (th, t), p in pr.items():
        if t[i] != ti or p == 0: continue
        prof = np.array([sigma[j, t[j]] for j in range(N)])
        profs = np.repeat(prof[None], NA, 0); profs[:, i] = np.arange(NA)
        vals += p * Ut[th][flat(profs), i]; den += p
    return vals / den

def bne_search(Ut, mu, eta, starts, rng, max_iter=200):
    types, pr = bayes_setup(mu, eta)
    found = {}
    for s0 in starts:
        sigma = s0.copy()
        for _ in range(max_iter):
            changed = False
            for i in rng.permutation(N):
                for ti in (0, 1):
                    v = interim_all(i, ti, sigma, Ut, types, pr)
                    if v.max() > v[sigma[i, ti]] + 1e-9:
                        sigma[i, ti] = int(v.argmax()); changed = True
            if not changed: break
        if changed: continue
        key = tuple(sigma.reshape(-1))
        if key in found: continue
        found[key] = sigma.copy()
    out = []
    for key, sg in found.items():
        exante = 0.0; deliv = 0.0
        for (th, t), p in pr.items():
            prof = np.array([sg[j, t[j]] for j in range(N)]); r = flat(prof[None])[0]
            exante += p * Ut[th][r].sum(); deliv += p * (WN * Qt[th][r]).sum()
        out.append(dict(sigma=sg, welfare=exante, delivered=deliv))
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(627)
    res = {}
    print("weights w_i/W:", np.round(WN, 3))
    print("link SNR @23 dBm (dB):", np.round(10 * np.log10(PMAX * np.diag(G) / SIG2), 1))
    print("jammer-to-noise at receivers (dB):", np.round(10 * np.log10(PJ * GJ_RX / SIG2 + 1e-30), 1))
    for l, pw in enumerate(P_W):
        qj = np.exp(-G_TH * (SIG2 + PJ * GJ_RX) / (pw * np.diag(G)))
        print(f"q on a jammed channel, no interference, {P_LEVELS_DBM[l]:.0f} dBm:", np.round(qj, 3))
    res["geometry"] = dict(w=WN.round(4).tolist(),
                           snr_db=np.round(10 * np.log10(PMAX * np.diag(G) / SIG2), 2).tolist(),
                           jnr_db=[round(float(x), 1) if x > -200 else None for x in 10 * np.log10(PJ * GJ_RX / SIG2 + 1e-30)],
                           dist_link=[round(float(np.hypot(*np.subtract(UAV[i], pos(RX[i]))))) for i in UAV],
                           dist_jam_rx=[None if RX[i] == 0 else round(float(np.hypot(*np.subtract(JAM, pos(RX[i]))))) for i in UAV])

    Ut, Qt = {}, {}
    for th, name in ((0, 'S'), (1, 'R')):
        U, Q = full_table(name); Ut[th], Qt[th] = U, Q
        P = all_profiles()
        ne = np.flatnonzero(pure_nash(U))
        welf = U.sum(1)
        opt = int(welf.argmax())
        print(f"\n=== Game 1, theta={name}: {len(ne)} pure NE ===")
        nes = sorted([describe(P[r], U, Q, name) for r in ne], key=lambda d: -d['welfare'])
        for d in nes[:6]: print(d)
        o = describe(P[opt], U, Q, name)
        print("team optimum:", o)
        # best-response dynamics from random starts: how often / how fast it converges
        conv, steps = 0, []
        for _ in range(300):
            a = rng.integers(0, NA, N)
            for it in range(100):
                ch = False
                for i in rng.permutation(N):
                    profs = np.repeat(a[None], NA, 0); profs[:, i] = np.arange(NA)
                    v = U[flat(profs), i]
                    if v.max() > v[a[i]] + 1e-9: a[i] = int(v.argmax()); ch = True
                if not ch: break
            if not ch: conv += 1; steps.append(it)
        res[f"game1_{name}"] = dict(n_ne=int(len(ne)), ne=nes, opt=o,
                                   poa=o['welfare'] / min(d['welfare'] for d in nes) if nes else None,
                                   pos=o['welfare'] / max(d['welfare'] for d in nes) if nes else None,
                                   br_converged=conv, br_rounds_mean=float(np.mean(steps)) if steps else None)
        print("PoA, PoS, BR conv/300, rounds:", res[f"game1_{name}"]['poa'], res[f"game1_{name}"]['pos'], conv,
              res[f"game1_{name}"]['br_rounds_mean'])

    # ---------------- Game 2: Bayesian ----------------
    P = all_profiles()
    def ne_list(th):
        return [P[r] for r in np.flatnonzero(pure_nash(Ut[th]))]
    neS, neR = ne_list(0), ne_list(1)
    def starts(k):
        st = [rng.integers(0, NA, (N, 2)) for _ in range(k)]
        for a in neS[:5]:
            for b in neR[:5]: st.append(np.stack([a, b], 1).astype(int))
        return st
    # complete-information benchmark: expected welfare when the type is known (best / worst NE)
    def ci_welfare(mu, which):
        f = (lambda it: max(it, default=np.nan)) if which == 'best' else (lambda it: min(it, default=np.nan))
        wS = f(Ut[0][flat(a[None])[0]].sum() for a in neS); wR = f(Ut[1][flat(a[None])[0]].sum() for a in neR)
        return (1 - mu) * wS + mu * wR
    optS, optR = Ut[0].sum(1).max(), Ut[1].sum(1).max()

    mu0, eta0 = 0.5, 0.8
    b = bne_search(Ut, mu0, eta0, starts(60), rng)
    b.sort(key=lambda d: -d['welfare'])
    print(f"\n=== Game 2 (mu={mu0}, eta={eta0}): {len(b)} pure BNE found ===")
    for d in b[:6]:
        print(round(d['welfare'], 4), round(d['delivered'], 4),
              "s:", [act_name(x) for x in d['sigma'][:, 0]], "r:", [act_name(x) for x in d['sigma'][:, 1]])
    types, pr = bayes_setup(mu0, eta0)
    post = mu0 * eta0 / (mu0 * eta0 + (1 - mu0) * (1 - eta0))
    res["game2_base"] = dict(mu=mu0, eta=eta0, posterior_R_given_r=post, n_bne=len(b),
                             bne=[dict(welfare=d['welfare'], delivered=d['delivered'],
                                       s=[act_name(x) for x in d['sigma'][:, 0]],
                                       r=[act_name(x) for x in d['sigma'][:, 1]]) for d in b],
                             ci_best=ci_welfare(mu0, 'best'), ci_worst=ci_welfare(mu0, 'worst'),
                             opt_known=(1 - mu0) * optS + mu0 * optR)
    print("CI best/worst:", ci_welfare(mu0, 'best'), ci_welfare(mu0, 'worst'))

    # sweep detector accuracy eta
    sweep = []
    for eta in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
        bb = bne_search(Ut, mu0, eta, starts(25), rng)
        ws = [d['welfare'] for d in bb]
        sweep.append(dict(eta=eta, n=len(bb), best=max(ws), worst=min(ws),
                          deliv_best=max(d['delivered'] for d in bb)))
        print("eta", eta, sweep[-1])
    res["sweep_eta"] = sweep
    res["ci_best"], res["ci_worst"] = ci_welfare(mu0, 'best'), ci_welfare(mu0, 'worst')
    res["opt_known"] = (1 - mu0) * optS + mu0 * optR

    # cost of assuming the wrong type: play the best complete-info NE of one type while the other type is true
    bestS = max(neS, key=lambda a: Ut[0][flat(a[None])[0]].sum())
    bestR = max(neR, key=lambda a: Ut[1][flat(a[None])[0]].sum())
    mism = dict(S_ne_vs_R=float(Ut[1][flat(bestS[None])[0]].sum()), R_ne_vs_S=float(Ut[0][flat(bestR[None])[0]].sum()),
                S_ne_vs_S=float(Ut[0][flat(bestS[None])[0]].sum()), R_ne_vs_R=float(Ut[1][flat(bestR[None])[0]].sum()),
                q_S_ne_vs_R=Qt[1][flat(bestS[None])[0]].round(3).tolist(), q_R_ne_vs_S=Qt[0][flat(bestR[None])[0]].round(3).tolist(),
                bestS=[act_name(a) for a in bestS], bestR=[act_name(a) for a in bestR])
    print("mismatch:", mism)
    res["mismatch"] = mism
    # sweep the prior mu at eta = 0.8
    sweep_mu = []
    for mu in [0.1, 0.3, 0.5, 0.7, 0.9]:
        bb = bne_search(Ut, mu, eta0, starts(20), rng)
        ws = [d['welfare'] for d in bb]
        sweep_mu.append(dict(mu=mu, n=len(bb), best=max(ws), worst=min(ws), ci=ci_welfare(mu, 'best'),
                             opt=(1 - mu) * optS + mu * optR))
        print("mu", mu, sweep_mu[-1])
    res["sweep_mu"] = sweep_mu

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    e = [d['eta'] for d in sweep]
    ax[0].fill_between(e, [d['worst'] for d in sweep], [d['best'] for d in sweep], color="#4C78A8", alpha=.25, label="BNE range (best-worst found)")
    ax[0].plot(e, [d['best'] for d in sweep], "o-", color="#4C78A8", label="best BNE")
    ax[0].axhline(res["ci_best"], ls="--", color="#E45756", label="complete info NE (Game 1)")
    ax[0].axhline(res["opt_known"], ls=":", color="k", label="team optimum, type known")
    ax[0].set_xlabel(r"detector accuracy $\eta$"); ax[0].set_ylabel("expected swarm welfare E[W]")
    ax[0].set_title(r"Game 2 vs. signal quality ($\mu=0.5$)"); ax[0].legend(fontsize=7.5, loc="lower right")
    m = [d['mu'] for d in sweep_mu]
    ax[1].plot(m, [d['best'] for d in sweep_mu], "o-", color="#4C78A8", label="best BNE ($\\eta=0.8$)")
    ax[1].plot(m, [d['worst'] for d in sweep_mu], "s--", color="#4C78A8", alpha=.6, label="worst BNE found")
    ax[1].plot(m, [d['ci'] for d in sweep_mu], "^-", color="#E45756", label="complete info NE")
    ax[1].plot(m, [d['opt'] for d in sweep_mu], "k:", label="team optimum")
    ax[1].set_xlabel(r"prior $\mu = P(\theta = R)$"); ax[1].set_title("Game 2 vs. prior"); ax[1].legend(fontsize=7.5)
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "bne_sweep.pdf")); fig.savefig(os.path.join(FIG, "bne_sweep.png"), dpi=150)

    # geometry figure
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot(*CP, "ks", ms=9); ax.annotate("CP", CP, xytext=(8, -4), textcoords="offset points")
    ax.plot(*JAM, "r*", ms=14); ax.annotate("jammer", JAM, xytext=(-20, 8), textcoords="offset points", color="r")
    for i, p_ in UAV.items():
        r_ = pos(RX[i]); ax.annotate("", r_, p_, arrowprops=dict(arrowstyle="->", color="#4C78A8"))
        ax.plot(*p_, "o", color="#4C78A8", ms=8); ax.annotate(f"U{i} (d={DEPTH[i]})", p_, xytext=(6, 4), textcoords="offset points", fontsize=8)
    for rr in (3200,):
        ax.add_patch(plt.Circle(JAM, rr, fill=False, ls="--", color="r", alpha=.4)); ax.annotate("3.2 km: 1 km hop at 23 dBm\njammed inside", (2300, 4550), color="r", fontsize=7, alpha=.8)
    ax.set_xlim(0, 5000); ax.set_ylim(0, 5000); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Snapshot used in both games", fontsize=10); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "geometry.pdf")); fig.savefig(os.path.join(FIG, "geometry.png"), dpi=150)

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print("saved results.json")
