"""Static/reactive baseline (no learning).

Formation flight with reactive tracking of attached ground units, shortest-depth
routing over the Eq. (13) mask, reactive channel switching when the sensed
interference on the current channel rises, and maximum power.
"""
import numpy as np


class ReactivePolicy:
    name = "static"

    def __init__(self, track=True, psi_thr_db=25.0):
        self.track = track
        self.thr = psi_thr_db / 40

    def act(self, o):
        N = o["obs"].shape[0]
        act = np.zeros((N, 4), int)
        for i in range(N):
            if not o["alive"][i]:
                act[i] = [0, 6, 0, 2]
                continue
            # move: track attached ground units if parent link stays feasible
            mf, mm = o["move_f"][i], o["move_m"][i]
            mv = 0
            if self.track and i != 0 and o["obs"][i, 29] > 0:
                cand = [a for a in range(1, 5) if mm[a] and mf[a, 4] >= 0.05 and mf[a, 2] < -0.5]
                if cand:
                    mv = min(cand, key=lambda a: mf[a, 2])
            # relay: CP if allowed, else smallest reported depth, then largest margin
            rm, rf = o["relay_m"][i], o["relay_f"][i]
            opts = [a for a in range(6) if rm[a]]
            if not opts:
                rl = 6
            elif rm[5]:
                rl = 5
            else:
                rl = min(opts, key=lambda a: (rf[a, 3], -rf[a, 5]))
            # channel: switch only when the current one is degraded (ACK loss or access links lost)
            cf = o["ch_f"][i]
            cur = int(np.argmax(cf[:, 4]))
            n_att = o["obs"][i, 29]
            bad = o["ack"][i] < 0.6 or (n_att > 0 and cf[cur, 5] < 0.5) or cf[cur, 0] > self.thr
            if bad:
                pref = (np.arange(4) - i) % 4          # per-UAV preference order breaks herding
                ch = int(np.lexsort((pref, cf[:, 0], -cf[:, 5]))[0])
            else:
                ch = cur
            act[i] = [mv, rl, ch, 2]
        return act
