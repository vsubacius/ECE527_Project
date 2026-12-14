"""Tactical UAV relay swarm simulator (Project 2, Tasks 1-2 system model).

One step = one decision epoch (TDD frame): control slot -> access phase ->
depth-ordered relay sub-slots -> (unscored) downlink. Tasks:
  0 baseline, 1 static jamming, 2 relay attrition, 3 reactive jammer (unseen),
  4 compound held-out condition: reactive jammer + relay attrition (evaluation only, never trained).
"""
import numpy as np
from . import config as C

MOVES = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])   # hover, N, S, E, W
CP = C.N_UAV          # node index of the command post in parent arrays
HOLD = -1
INF = 99


# ---------------------------------------------------------------- channel
def pl_a2g(dh):
    dh = np.maximum(dh, 1.0)
    th = np.degrees(np.arctan2(C.H, dh))
    plos = 1.0 / (1.0 + C.A_LOS * np.exp(-C.B_LOS * (th - C.A_LOS)))
    d = np.sqrt(dh ** 2 + C.H ** 2)
    return 20 * np.log10(4 * np.pi * C.FC * d / C.C0) + plos * C.ETA_LOS + (1 - plos) * C.ETA_NLOS


def pl_a2a(d):
    return 20 * np.log10(4 * np.pi * C.FC * np.maximum(d, 1.0) / C.C0)


def gain(pl):
    return 10 ** (-pl / 10)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def water_fill(w, q, X, cap):
    """Price-based split of a receiver's sub-slot (HW3 Part a). Returns (x, lambda)."""
    X = np.asarray(X, float)
    if X.sum() <= cap:
        return np.floor(X), 0.0
    w = np.maximum(w, 1e-9)
    lo, hi = 1e-9, float(np.max(w * q)) + 1e-9
    for _ in range(50):
        lam = 0.5 * (lo + hi)
        x = np.clip(w / lam - 1.0 / q, 0, X)
        if x.sum() > cap:
            lo = lam
        else:
            hi = lam
    lam = hi
    x = np.floor(np.clip(w / lam - 1.0 / q, 0, X))
    return x, lam


# ---------------------------------------------------------------- environment
class SwarmEnv:
    """seed_cfg fixes the scenario of one seed (CGU positions, jammer site, jammed channels)."""

    OBS_DIM = 122
    F_MOVE, F_RELAY, F_CH, F_PW = 8, 10, 6, 3
    JHAT_OBS = slice(17, 21)     # where the agent writes its jamming forecast in obs
    JHAT_CH = 2                  # and in the channel option features

    def __init__(self, seed_cfg, rng, msg_loss=0.0, use_price=True):
        self.cfg = seed_cfg
        self.rng = rng
        self.msg_loss = msg_loss
        self.use_price = use_price
        self.other = np.array([[j for j in range(C.N_UAV) if j != i] for i in range(C.N_UAV)])

    # ------------------------------------------------------------ reset
    def reset(self, task):
        r = self.rng
        self.task = task
        self.t = 0
        N = C.N_UAV
        base = np.array([[550, 2500], [1700, 1500], [1700, 3500], [3000, 1300], [3000, 2500], [3000, 3700]], float)
        cells = np.floor((base + r.uniform(-200, 200, base.shape)) / C.CELL).astype(int)
        cells = np.clip(cells, 0, C.NGRID - 1)
        self.cell = cells
        self.z = np.ones(N, bool)
        self.E = np.full(N, C.E0_J)
        # ground units
        self.tgu = self._sample_tgu_pos(C.N_TGU)
        self.tgu_wp = self._sample_tgu_pos(C.N_TGU)
        self.cgu = self.cfg["cgu"].copy()
        # jammer
        self.jam_pos = self.cfg["jam_pos"].copy()
        self.jam_ch = np.array(self.cfg["jam_ch"]) if task in (1, 3, 4) else np.array([], int)
        self.jam_on = task in (1, 3, 4)
        # attrition
        self.t_attr = int(r.integers(C.L_EP // 4, 3 * C.L_EP // 4 + 1)) if task in (2, 4) else -1
        self.i_attr = int(r.integers(N)) if task in (2, 4) else -1
        # queues: (N, class, age 0..13)
        self.Q = np.zeros((N, 3, 14))
        # routing state from last epoch
        self.par = np.full(N, HOLD)
        self.h = np.full(N, INF)
        self.h[0] = 1   # gateway starts attached
        self.par[0] = CP
        self.ch = np.arange(N) % C.K_CH
        self.pw = np.full(N, 2)
        self.ack = np.ones(N)
        self.lam = np.zeros(N + 1)      # last price per receiver (UAVs + CP)
        self.psi = np.full((N, C.K_CH), C.SIG2)
        self.traffic_ch = np.zeros((N, C.K_CH))
        self.gu_feas = np.zeros(C.N_TGU + C.N_CGU, bool)
        self.attach = np.full(C.N_TGU + C.N_CGU, -1)
        # arrivals generated in the previous epoch (uploaded this epoch)
        self.A = self._arrivals()
        # logs
        L = C.L_EP
        self.gen = np.zeros((3, L + 1))
        self.ok = np.zeros((3, L + 1))
        self.gen[:, 0] = self._class_totals(self.A)
        self.loss = dict(acc=np.zeros(3), ovf=np.zeros(3), exp=np.zeros(3), out=np.zeros(3), car=np.zeros(3))
        self.delays = [[] for _ in range(3)]
        self._ok_now = np.zeros(3)
        self.ep = dict(E=0.0, Emov=0.0, live_ep=0, rho=0.0, cov=0.0, msgs=0, msg_int=0, msg_rx=0, U=0.0)
        self._compute_gains()
        self._sense()
        return self._observe()

    def _sample_tgu_pos(self, n):
        out = []
        while len(out) < n:
            p = self.rng.uniform([0, 0], [C.AREA, C.AREA])
            d = np.linalg.norm(p - C.CP_POS)
            if 3000 <= d <= 4800:
                out.append(p)
        return np.array(out)

    def _arrivals(self):
        r = self.rng
        A = np.zeros((C.N_TGU + C.N_CGU, 3))
        A[:C.N_TGU, 0] = r.poisson(C.LAM_CRIT_TGU, C.N_TGU)
        A[:C.N_TGU, 2] = r.poisson(C.LAM_ROUT_TGU, C.N_TGU)
        A[C.N_TGU:, 1] = r.poisson(C.LAM_CIV_CGU, C.N_CGU)
        return A

    @staticmethod
    def _class_totals(A):
        return A.sum(0)

    # ------------------------------------------------------------ geometry
    @property
    def q(self):
        return (self.cell + 0.5) * C.CELL

    @property
    def gpos(self):
        return np.vstack([self.tgu, self.cgu])

    def _compute_gains(self):
        q = self.q
        d_uu = np.linalg.norm(q[:, None] - q[None], axis=-1)
        self.G = gain(pl_a2a(d_uu))
        np.fill_diagonal(self.G, 0)
        self.g0 = gain(pl_a2g(np.linalg.norm(q - C.CP_POS, axis=1)))
        self.g_gu = gain(pl_a2g(np.linalg.norm(self.gpos[:, None] - q[None], axis=-1)))   # (7, N)
        self.J = np.zeros((C.N_UAV, C.K_CH))
        if self.jam_on and len(self.jam_ch):
            gj = gain(pl_a2g(np.linalg.norm(q - self.jam_pos, axis=1)))
            self.J[:, self.jam_ch] = C.PJ_W * gj[:, None]

    def g_to(self, u, v):
        return self.g0[u] if v == CP else self.G[u, v]

    # ------------------------------------------------------------ step
    def step(self, act):
        """act: int array (N, 4) = move, relay option (0-4 other UAVs, 5 CP, 6 hold), channel, power."""
        N, K = C.N_UAV, C.K_CH
        z = self.z.copy()
        t = self.t
        # ---- decode actions
        mv = act[:, 0].copy()
        new_par = np.full(N, HOLD)
        for i in range(N):
            o = act[i, 1]
            new_par[i] = self.other[i, o] if o < 5 else (CP if o == 5 else HOLD)
        self.ch = act[:, 2].copy()
        self.pw = act[:, 3].copy()
        mv[~z] = 0
        new_par[~z] = HOLD
        # ---- mobility with collision resolution
        tgt = self.cell + MOVES[mv]
        bad = (tgt < 0).any(1) | (tgt >= C.NGRID).any(1)
        tgt[bad] = self.cell[bad]
        for _ in range(3):
            keys = tgt[:, 0] * 1000 + tgt[:, 1]
            keys = np.where(z, keys, -1 - np.arange(N))
            u, cnt = np.unique(keys, return_counts=True)
            dup = np.isin(keys, u[cnt > 1])
            if not dup.any():
                break
            tgt[dup] = self.cell[dup]
        moved = (tgt != self.cell).any(1) & z
        self.cell = tgt
        # ---- ground mobility
        for n in range(C.N_TGU):
            d = self.tgu_wp[n] - self.tgu[n]
            dist = np.linalg.norm(d)
            if dist <= C.TGU_SPEED:
                self.tgu[n] = self.tgu_wp[n]
                self.tgu_wp[n] = self._sample_tgu_pos(1)[0]
            else:
                self.tgu[n] += d / dist * C.TGU_SPEED
        # ---- reactive jammer (T3): jams busiest channels near it last epoch, chases the swarm
        if self.task in (3, 4):
            near = (np.linalg.norm(self.q - self.jam_pos, axis=1) <= C.RS_T3) & z
            load = self.traffic_ch[near].sum(0) if near.any() else np.zeros(K)
            if load.sum() > 0:
                order = np.argsort(-(load + 1e-6 * self.rng.random(K)))
                self.jam_ch = np.sort(order[:C.N_JAM_CH])
            tgt_p = self.q[near].mean(0) if near.any() else self.q[z].mean(0)
            dv = tgt_p - self.jam_pos
            dn = np.linalg.norm(dv)
            if dn > 1:
                self.jam_pos = self.jam_pos + dv / dn * min(C.JAM_SPEED, dn)
            dcp = self.jam_pos - C.CP_POS
            if np.linalg.norm(dcp) < C.JAM_MIN_CP:
                self.jam_pos = C.CP_POS + dcp / np.linalg.norm(dcp) * C.JAM_MIN_CP
            self.jam_pos = np.clip(self.jam_pos, 0, C.AREA)
        self._compute_gains()
        p_w = C.P_LEVELS_W[self.pw]
        # ---- expiry (age +1, drop beyond deadline)
        self.Q[:, :, 1:] = self.Q[:, :, :-1]
        self.Q[:, :, 0] = 0
        for c in range(3):
            exp = self.Q[:, c, C.DMAX_C[c] + 1:].sum()
            self.loss["exp"][c] += exp
            self.Q[:, c, C.DMAX_C[c] + 1:] = 0
        # ---- access phase
        G7 = self.g_gu   # (7, N)
        snr_att = np.where(z[None], C.PG_W * G7 / (C.SIG2 + self.J[np.arange(N), self.ch][None]), -1)
        attach = np.argmax(snr_att, axis=1)
        attach[snr_att.max(1) <= 0] = -1
        nacc = np.bincount(attach[attach >= 0], minlength=N)
        Iacc = np.zeros(N)
        gbar = np.zeros((N, N))   # mean gain from cell i' ground units to UAV i
        for ip in range(N):
            m = attach == ip
            if m.any():
                gbar[ip] = G7[m].mean(0)
        for i in range(N):
            for ip in range(N):
                if ip != i and z[ip] and nacc[ip] > 0 and self.ch[ip] == self.ch[i]:
                    Iacc[i] += C.PG_W * gbar[ip, i]
        traffic = np.zeros((N, K))
        sinr_acc = np.zeros(C.N_TGU + C.N_CGU)
        for n in range(C.N_TGU + C.N_CGU):
            i = attach[n]
            if i < 0:
                self.loss["acc"] += self.A[n]
                continue
            s = C.PG_W * G7[n, i] / (C.SIG2 + Iacc[i] + self.J[i, self.ch[i]])
            sinr_acc[n] = s
            feas = s >= C.GAMMA_FEAS
            ok = feas and (s * self.rng.exponential() >= C.GAMMA_TH)
            if not ok:
                self.loss["acc"] += self.A[n]
                continue
            cap = np.floor(C.MU_ACC / nacc[i])
            adm = np.zeros(3)
            for c in range(3):
                take = min(self.A[n, c], cap)
                adm[c] = take
                cap -= take
            self.loss["acc"] += self.A[n] - adm
            self.Q[i, :, 1] += adm
            traffic[i, self.ch[i]] += adm.sum()
        self.attach = attach
        self.gu_feas = sinr_acc >= C.GAMMA_FEAS
        cov = self.gu_feas[:C.N_TGU].mean()
        # ---- routing tree and depths
        h = np.full(N, INF)
        for _ in range(N + 1):
            for i in range(N):
                if not z[i] or new_par[i] == HOLD:
                    h[i] = INF
                elif new_par[i] == CP:
                    h[i] = 1
                else:
                    v = new_par[i]
                    h[i] = h[v] + 1 if (z[v] and h[v] < INF) else INF
            h[h > C.H_MAX + N] = INF
        self.par = new_par
        self.h = h
        # ---- relay phase, deepest first; disconnected senders go first
        tx = z & (new_par != HOLD)
        groups = [INF] + list(range(C.H_MAX + N, 0, -1))
        hop_ok = np.full(N, np.nan)
        hop_sinr = np.zeros(N)
        lam_new = np.zeros(N + 1)
        nch = np.bincount(new_par[tx], minlength=N + 1)
        for gdep in groups:
            T = np.where(tx & (h == gdep))[0]
            if len(T) == 0:
                continue
            sinr = np.zeros(len(T))
            for a, i in enumerate(T):
                v = new_par[i]
                I = 0.0
                for u in T:
                    if u != i and self.ch[u] == self.ch[i] and new_par[u] != v:
                        I += p_w[u] * self.g_to(u, v) / max(nch[new_par[u]], 1)
                Jv = 0.0 if v == CP else self.J[v, self.ch[i]]
                sinr[a] = p_w[i] * self.g_to(i, v) / (C.SIG2 + I + Jv)
            hop_sinr[T] = sinr
            for v in np.unique(new_par[T]):
                S = T[new_par[T] == v]
                sS = sinr[np.isin(T, S)]
                X = self.Q[S].sum(axis=(1, 2))
                if self.use_price:
                    w = (self.Q[S].sum(2) * C.OMEGA_C).sum(1)
                    qv = np.exp(-C.GAMMA_TH / np.maximum(sS, 1e-9))
                    x, lam = water_fill(w, qv, X, C.MU_REL)
                else:
                    x = np.minimum(X, np.floor(C.MU_REL / nch[v]))
                    lam = 0.0
                lam_new[v] = lam
                for a, i in enumerate(S):
                    sent = self._take(i, x[a])
                    feas = sS[a] >= C.GAMMA_FEAS
                    ok = feas and (sS[a] * self.rng.exponential() >= C.GAMMA_TH)
                    hop_ok[i] = float(ok)
                    traffic[i, self.ch[i]] += sent.sum()
                    if not ok:
                        self.loss["out"] += sent.sum(1)
                        continue
                    if v == CP:
                        self._deliver(sent)
                    else:
                        self.Q[v] += sent
                        for c in range(3):
                            over = self.Q[v, c].sum() - C.Q_MAX
                            if over > 0:
                                self._drop_youngest(v, c, over)
                                self.loss["ovf"][c] += over
        self.lam = lam_new
        self.traffic_ch = traffic
        m = ~np.isnan(hop_ok)
        self.ack[m] = 0.7 * self.ack[m] + 0.3 * hop_ok[m]
        # ---- energy
        dE_x = C.E_MOV * C.CELL * moved + p_w * C.TAU_TX
        dE = (C.P_HOV + C.PC_W) * C.TAU + dE_x
        self.E -= dE * z
        # ---- risk
        jnr = db(1 + self.J.max(1) / C.SIG2)
        rho_exp = 1 - np.exp(-np.maximum(jnr - C.JNR0_DB, 0) / C.JNRREF_DB - C.KAPPA * p_w / C.PMAX_W)
        hasq = self.Q.sum(axis=(1, 2)) > 0
        rho_out = np.where(new_par != HOLD, 1 - np.exp(-C.GAMMA_TH / np.maximum(hop_sinr, 1e-12)), hasq.astype(float))
        rho_i = 1 - (1 - rho_out) * (1 - rho_exp)
        nl = max(z.sum(), 1)
        rho = rho_i[z].mean() if z.any() else 1.0
        # ---- utility U(t), Eq. (16)
        ok_now = self._ok_now
        deliv = (C.OMEGA_C * ok_now / C.LAMBDA_C).sum()
        dq = np.zeros(3)
        for c in range(3):
            tot = self.Q[z, c].sum()
            if tot > 0:
                dq[c] = (self.Q[z, c] * np.arange(14)).sum() / tot / C.DMAX_C[c]
        delay = (C.OMEGA_C * dq).sum()
        energy = (dE_x[z] / C.EX_MAX).mean() if z.any() else 0
        zeta = max(C.COV_MIN - cov, 0)
        expo = np.maximum(rho_exp[z] - C.RHO_MAX, 0).mean() if z.any() else 0
        th = C.THETA
        U = th[0] * deliv - th[1] * delay - th[2] * energy - th[3] * rho - th[4] * zeta - th[5] * expo
        self._ok_now = np.zeros(3)
        # ---- logs
        ep = self.ep
        ep["E"] += dE[z].sum()
        ep["Emov"] += (C.E_MOV * C.CELL * moved)[z].sum()
        ep["live_ep"] += nl
        ep["rho"] += rho
        ep["cov"] += cov
        ep["U"] += U
        info = dict(U=U, cov=cov, rho=rho, deliv=deliv, moved=moved.sum(), lam0=lam_new[CP])
        # ---- next epoch
        self.t += 1
        done = self.t >= C.L_EP
        self.A = self._arrivals()
        if self.t <= C.L_EP:
            self.gen[:, self.t] = self._class_totals(self.A)
        if self.task in (2, 4) and self.t == self.t_attr and self.z[self.i_attr]:
            i = self.i_attr
            self.z[i] = False
            self.loss["car"] += self.Q[i].sum(1)
            self.Q[i] = 0
            self.h[i] = INF
        self._sense()
        obs = None if done else self._observe()
        return obs, U, done, info

    _ok_now = np.zeros(3)

    def _deliver(self, sent):
        t = self.t
        for c in range(3):
            ages = np.nonzero(sent[c])[0]
            for a in ages:
                n = sent[c, a]
                # generated in epoch t - a (cohort index: arrivals of epoch t-a are logged at gen[:, t-a+1])
                self.ok[c, t - a + 1] += n
                self.delays[c].append((a, n))
        self._ok_now = self._ok_now + sent.sum(1)

    def _take(self, i, budget):
        out = np.zeros((3, 14))
        b = budget
        for c in range(3):
            for a in range(13, 0, -1):
                if b <= 0:
                    return out
                n = min(self.Q[i, c, a], b)
                if n > 0:
                    out[c, a] = n
                    self.Q[i, c, a] -= n
                    b -= n
        return out

    def _drop_youngest(self, v, c, n):
        for a in range(1, 14):
            d = min(self.Q[v, c, a], n)
            self.Q[v, c, a] -= d
            n -= d
            if n <= 0:
                return

    # ------------------------------------------------------------ sensing / observation
    def _sense(self):
        N, K = C.N_UAV, C.K_CH
        z = self.z
        p_w = C.P_LEVELS_W[self.pw]
        psi = np.full((N, K), C.SIG2) + self.J
        for k in range(K):
            on = z & (self.ch == k) & (self.par != HOLD)
            contrib = p_w[:, None] * self.G * on[:, None]          # (tx, rx)
            contrib[self.par[:, None] == np.arange(N)[None]] = 0  # own children time-share: not interference
            psi[:, k] += contrib.sum(0) / C.H_MAX
        self.psi = psi

    def _observe(self):
        N, K = C.N_UAV, C.K_CH
        z = self.z
        r = self.rng
        q = self.q
        A = C.AREA
        FE = db(C.GAMMA_FEAS)
        rx = (r.random((N, N)) >= self.msg_loss) & z[None] & z[:, None]
        np.fill_diagonal(rx, True)
        nl = int(z.sum())
        self.ep["msgs"] += nl
        self.ep["msg_int"] += nl * (nl - 1)
        self.ep["msg_rx"] += int(rx.sum() - N)
        self.rx = rx
        hrep = self.h.copy()
        psi_db = db(self.psi / C.SIG2)
        jnr = db(1 + self.J.max(1) / C.SIG2)
        oth = self.other                                  # (N,5)
        ar = np.arange(N)
        rxo = rx[ar[:, None], oth]                        # (N,5)
        Qtot = self.Q.sum(axis=(1, 2))
        gp = self.gpos
        NG = gp.shape[0]
        cov_any = self.gu_feas
        unc = np.where(~cov_any[:C.N_TGU])[0]
        attm = (self.attach[None, :] == ar[:, None])      # (N,7)
        obs = np.zeros((N, self.OBS_DIM), np.float32)
        obs[:, 0:2] = q / A
        dcp = np.linalg.norm(q - C.CP_POS, axis=1)
        obs[:, 2] = dcp / A
        hidx = np.where(hrep < INF, 3 + np.minimum(hrep, 5) - 1, 7)
        obs[ar, hidx] = 1
        obs[:, 8:11] = self.Q.sum(2) / 50
        ages = np.arange(14)
        for c in range(3):
            has = self.Q[:, c] > 0
            obs[:, 11 + c] = (has * ages).max(1) / C.DMAX_C[c]
        obs[:, 13:17] = psi_db / 40
        obs[ar, 21 + self.ch] = 1
        obs[ar, 25 + self.pw] = 1
        obs[:, 28] = self.ack
        obs[:, 29] = attm.sum(1) / 4
        obs[:, 30] = self.E / C.E0_J
        obs[:, 31] = self.t / C.L_EP
        obs[:, 32] = self.lam[CP] if self.use_price else 0
        obs[:, 33] = jnr / 40
        obs[:, 34] = nl / N
        Jown = self.J[ar, self.ch]                       # (N,)
        sgu = C.PG_W * self.g_gu.T / (C.SIG2 + Jown[:, None])     # (N,7)
        gu = np.zeros((N, NG, 5))
        gu[:, :, 0:2] = (gp[None] - q[:, None]) / A
        gu[:, :, 2] = sgu >= C.GAMMA_FEAS
        gu[:, :, 3] = attm
        gu[:, :, 4] = cov_any[None]
        obs[:, 35:70] = gu.reshape(N, -1)
        nb = np.zeros((N, 5, 9))
        nb[:, :, 0] = rxo
        nb[:, :, 1:3] = (q[oth] - q[:, None]) / A
        nb[:, :, 3] = np.minimum(hrep[oth], 6) / 5
        nb[:, :, 4] = Qtot[oth] / 100
        nb[np.arange(N)[:, None], np.arange(5)[None], 5 + self.ch[oth]] = 1
        nb *= rxo[:, :, None]
        obs[:, 70:115] = nb.reshape(N, -1)
        obs[ar, 115 + ar] = 1
        # ---- relay options: 5 other UAVs, CP, hold
        gv = np.concatenate([self.G[ar[:, None], oth], self.g0[:, None]], 1)                 # (N,6)
        psiv = np.concatenate([self.psi[oth], np.full((N, 1, K), C.SIG2)], 1)              # (N,6,K)
        hv = np.concatenate([hrep[oth], np.zeros((N, 1), int)], 1)
        Qv = np.concatenate([Qtot[oth], np.zeros((N, 1))], 1)
        lamv = np.concatenate([self.lam[oth], np.full((N, 1), self.lam[CP])], 1) if self.use_price else np.zeros((N, 6))
        dist = np.concatenate([np.linalg.norm(q[oth] - q[:, None], axis=-1), dcp[:, None]], 1)
        marg = (db(C.PMAX_W * gv[:, :, None] / psiv) - FE).max(-1)
        pcur = C.P_LEVELS_W[self.pw]
        mcur = db(pcur[:, None] * gv / psiv[ar, :, self.ch].reshape(N, 6) if False else pcur[:, None] * gv / np.take_along_axis(psiv, self.ch[:, None, None].repeat(6, 1), 2)[..., 0]) - FE
        heard = np.concatenate([rxo, np.ones((N, 1), bool)], 1)
        hi = hrep[:, None]
        rank = ((hv < hi) | ((hi >= INF) & (hv < INF))) & (hv <= C.H_MAX - 1)
        rmk = np.zeros((N, 7), bool)
        rmk[:, :6] = heard & rank & (marg >= 0)
        rmk[:, 6] = True
        rf = np.zeros((N, 7, self.F_RELAY), np.float32)
        rf[:, :5, 0] = 1
        rf[:, 5, 1] = 1
        rf[:, 6, 2] = 1
        rf[:, :6, 3] = np.minimum(hv, 6) / 5
        rf[:, :6, 4] = dist / A
        rf[:, :6, 5] = np.clip(marg / 30, -1, 1.5)
        rf[:, :6, 6] = np.clip(mcur / 30, -1, 1.5)
        rf[:, :6, 7] = Qv / 100
        rf[:, :6, 8] = lamv
        pidx = np.where(self.par == HOLD, 6, np.where(self.par == CP, 5, 0))
        for i in range(N):
            if 0 <= self.par[i] < N:
                pidx[i] = int(np.where(oth[i] == self.par[i])[0][0])
        rf[ar, pidx, 9] = 1
        rf[:, :6, :] *= heard[:, :, None]
        # ---- channel options
        cf = np.zeros((N, K, self.F_CH), np.float32)
        cf[:, :, 0] = psi_db / 40
        pv = self.par
        par_ok = (pv >= 0) & (pv < N)
        pvc = np.where(par_ok, pv, 0)
        par_heard = par_ok & rx[ar, pvc]
        cf[:, :, 1] = np.where(par_heard[:, None], psi_db[pvc] / 40, 0)
        onehot = np.eye(K)[self.ch[oth]] * rxo[:, :, None]          # (N,5,K)
        cf[:, :, 3] = onehot.sum(1) / np.maximum(rxo.sum(1, keepdims=True), 1)
        cf[ar, self.ch, 4] = 1
        sk = C.PG_W * self.g_gu.T[:, :, None] / (C.SIG2 + self.J[:, None, :])               # (N,7,K)
        na = attm.sum(1)
        cf[:, :, 5] = ((sk >= C.GAMMA_FEAS) * attm[:, :, None]).sum(1) / np.maximum(na, 1)[:, None]
        # ---- move options
        cen_att = (attm[:, :, None] * gp[None]).sum(1) / np.maximum(na, 1)[:, None]
        cen_unc = gp[unc].mean(0) if len(unc) else None
        tgt = np.where(na[:, None] > 0, cen_att, cen_unc if cen_unc is not None else q)
        ncell = self.cell[:, None] + MOVES[None]                    # (N,5,2)
        inb = ((ncell >= 0) & (ncell < C.NGRID)).all(-1)
        occ = ((ncell[:, :, None, :] == self.cell[oth][:, None, :, :]).all(-1) & rxo[:, None, :]).any(-1)
        valid = inb & ~occ
        mm = valid.copy()
        mm[:, 0] = True
        npos = (ncell + 0.5) * C.CELL
        mf = np.zeros((N, 5, self.F_MOVE), np.float32)
        mf[:, 0, 0] = 1
        mf[:, :, 1] = valid
        mf[:, :, 2] = (np.linalg.norm(npos - tgt[:, None], axis=-1) - np.linalg.norm(q - tgt, axis=-1)[:, None]) / C.CELL
        mf[:, :, 3] = (np.linalg.norm(npos - C.CP_POS, axis=-1) - dcp[:, None]) / C.CELL
        g_cp_new = gain(pl_a2g(np.linalg.norm(npos - C.CP_POS, axis=-1)))
        g_par_new = gain(pl_a2a(np.linalg.norm(npos - q[pvc][:, None], axis=-1)))
        psi_par = self.psi[pvc, self.ch]
        m_cp = (db(C.PMAX_W * g_cp_new / C.SIG2) - FE) / 30
        m_uav = (db(C.PMAX_W * g_par_new / psi_par[:, None]) - FE) / 30
        f4 = np.where((pv == CP)[:, None], m_cp, np.where(par_heard[:, None], m_uav, -1))
        mf[:, :, 4] = np.clip(f4, -1, 1.5)
        dn = np.linalg.norm(npos[:, :, None, :] - q[oth][:, None, :, :], axis=-1)     # (N,5,5)
        dn = np.where(rxo[:, None, :], dn, 3000)
        mf[:, :, 5] = dn.min(-1) / 1000
        if len(unc):
            du_new = np.linalg.norm(npos[:, :, None, :] - gp[unc][None, None], axis=-1).min(-1)
            du_old = np.linalg.norm(q[:, None, :] - gp[unc][None], axis=-1).min(-1)
            mf[:, :, 6] = (du_new - du_old[:, None]) / C.CELL
        g_att = gain(pl_a2g(np.linalg.norm(npos[:, :, None, :] - gp[None, None], axis=-1)))   # (N,5,7)
        s_att = C.PG_W * g_att / (C.SIG2 + Jown[:, None, None])
        smin = np.where(attm[:, None, :], s_att, np.inf).min(-1)
        mf[:, :, 7] = np.where(na[:, None] > 0, np.clip((db(np.where(np.isinf(smin), 1, smin)) - FE) / 30, -1, 1.5), 0)
        # ---- power options
        pf = np.zeros((N, 3, self.F_PW), np.float32)
        pf[:, :, 0] = C.P_LEVELS_DBM / 23
        gpar = np.where(pv == CP, self.g0, self.G[ar, pvc])
        psp = np.where(pv == CP, C.SIG2, psi_par)
        mp = (db(C.P_LEVELS_W[None] * gpar[:, None] / psp[:, None]) - FE) / 30
        okp = (pv == CP) | par_heard
        pf[:, :, 1] = np.where(okp[:, None], np.clip(mp, -1, 1.5), -1)
        pf[:, :, 2] = C.KAPPA * C.P_LEVELS_W / C.PMAX_W
        # dead UAVs: zero everything
        dead = ~z
        for arr in (obs, rf, cf, mf, pf):
            arr[dead] = 0
        tone = np.zeros(4, np.float32)
        if self.task == 4:
            tone[2] = tone[3] = 1
        else:
            tone[self.task] = 1
        state = np.concatenate([obs.ravel(), self.jam_pos / A * self.jam_on, tone, [self.t / C.L_EP]]).astype(np.float32)
        return dict(obs=obs, move_f=mf, move_m=mm, relay_f=rf, relay_m=rmk, ch_f=cf, pw_f=pf,
                    alive=z.copy(), state=state, psi_db=psi_db.copy(), ch_last=self.ch.copy(),
                    traffic=self.traffic_ch.copy(), jam_db=db(1 + self.J / C.SIG2), ack=self.ack.copy(), rx=rx.copy(),
                    task=self.task)

    # ------------------------------------------------------------ episode summary
    def summary(self):
        L = C.L_EP
        lo, hi = 1, L - int(C.DMAX_C.max())     # fully resolved cohorts
        gen = self.gen[:, lo:hi + 1].sum(1)
        ok = self.ok[:, lo:hi + 1].sum(1)
        wdr = (C.OMEGA_C * ok).sum() / max((C.OMEGA_C * gen).sum(), 1)
        pdr = ok / np.maximum(gen, 1)
        ep = self.ep
        okt = self.ok.sum()
        d_mean = []
        for c in range(3):
            if self.delays[c]:
                a = np.array(self.delays[c])
                d_mean.append((a[:, 0] * a[:, 1]).sum() / a[:, 1].sum() * C.TAU)
            else:
                d_mean.append(np.nan)
        gen_all = self.gen.sum(1)
        return dict(wdr=wdr, pdr_crit=pdr[0], pdr_civ=pdr[1], pdr_rout=pdr[2],
                    d_crit=d_mean[0], d_civ=d_mean[1], d_rout=d_mean[2],
                    E_per_epoch=ep["E"] / max(ep["live_ep"], 1), e_pkt=ep["E"] / max(okt, 1),
                    phi_mov=ep["Emov"] / max(ep["E"], 1), rho=ep["rho"] / L, cov=ep["cov"] / L, U=ep["U"] / L,
                    overhead_bits=ep["msgs"] * C.S_MSG / max(ep["live_ep"], 1),
                    mlr=1 - ep["msg_rx"] / max(ep["msg_int"], 1),
                    **{f"loss_{k}": v.sum() / max(gen_all.sum(), 1) for k, v in self.loss.items()})

    def wdr_series(self):
        """Per-epoch weighted on-time ratio by generation cohort (index = generation epoch)."""
        g = (C.OMEGA_C[:, None] * self.gen).sum(0)
        o = (C.OMEGA_C[:, None] * self.ok).sum(0)
        return o[1:C.L_EP - 11], g[1:C.L_EP - 11]


def make_seed_cfg(seed):
    r = np.random.default_rng(10_000 + seed)
    cgu = []
    while len(cgu) < C.N_CGU:
        p = r.uniform([0, 0], [C.AREA, C.AREA])
        if 2000 <= np.linalg.norm(p - C.CP_POS) <= 4500:
            cgu.append(p)
    while True:
        jp = r.uniform([0, 0], [C.AREA, C.AREA])
        if np.linalg.norm(jp - C.CP_POS) >= C.JAM_MIN_CP:
            break
    jc = np.sort(r.choice(C.K_CH, C.N_JAM_CH, replace=False))
    return dict(cgu=np.array(cgu), jam_pos=jp, jam_ch=jc)
