"""Parameters of the Tactical UAV Relay Swarm (Project 2, Section 14).

Values match claude/uav_swarm_params.py; derived values are recomputed here.
"""
import numpy as np

# geometry / time
AREA = 5000.0
CELL = 100.0
NGRID = int(AREA / CELL)
TAU = 5.0
T_CTRL, T_ACC, T_REL, T_DL = 0.25, 1.5, 0.5, 1.25
H_MAX = 4
L_EP = 240
H = 120.0

# entities
N_UAV, N_TGU, N_CGU = 6, 4, 3
CP_POS = np.array([250.0, 2500.0])

# radio
C0 = 299_792_458.0
FC = 2.4e9
B = 1e6
K_CH = 4
P_LEVELS_DBM = np.array([10.0, 17.0, 23.0])
PG_DBM = 23.0
SIG2_DBM = -174.0 + 10 * np.log10(B) + 7.0
GAMMA_TH = 10 ** 0.3
POUT_MAX = 0.1
GAMMA_FEAS = GAMMA_TH / (-np.log(1 - POUT_MAX))
S_PKT = 8000
Q_MAX = 1000
S_MSG = 256
R0 = B * np.log2(1 + GAMMA_TH)
MU_REL = int(np.floor(R0 * T_REL / S_PKT))   # 98
MU_ACC = int(np.floor(R0 * T_ACC / S_PKT))   # 296

# Al-Hourani suburban
A_LOS, B_LOS, ETA_LOS, ETA_NLOS = 4.88, 0.43, 0.1, 21.0

# adversary
PJ_DBM = 40.0
RS_T3 = 2000.0
JAM_SPEED = 10.0 * TAU      # m per epoch
JAM_MIN_CP = 3000.0
N_JAM_CH = 2

# energy (Zeng et al. TWC 2019 Table I airframe)
P_HOV = 168.49
E_MOV = 0.4919              # J/m
PC_W = 10.0
TAU_TX = T_CTRL + T_REL + T_DL
E0_J, EMIN_J = 300e3, 60e3

# traffic: classes crit, civ, rout
CLASSES = ("crit", "civ", "rout")
OMEGA_C = np.array([1.0, 0.6, 0.2])
DMAX_C = np.array([2, 6, 12])
# packets per epoch per source (crit, rout from each TGU; civ from each CGU)
LAM_CRIT_TGU = 3.0
LAM_ROUT_TGU = 4.0
LAM_CIV_CGU = 5.0
LAMBDA_C = np.array([LAM_CRIT_TGU * N_TGU, LAM_CIV_CGU * N_CGU, LAM_ROUT_TGU * N_TGU])  # 12, 15, 16 = 43 (44% of 98)

# objective
THETA = np.array([1.0, 0.3, 0.2, 0.5, 1.0, 1.0])
JNR0_DB, JNRREF_DB, KAPPA, RHO_MAX = 10.0, 20.0, 0.5, 0.75
COV_MIN = 0.75
GAMMA_RL = 0.95

# ground mobility
TGU_SPEED = 2.0 * TAU       # m per epoch (walking/vehicle mix)


def dbm2w(x):
    return 10 ** ((np.asarray(x) - 30) / 10)


SIG2 = float(dbm2w(SIG2_DBM))
P_LEVELS_W = dbm2w(P_LEVELS_DBM)
PMAX_W = float(P_LEVELS_W[-1])
PG_W = float(dbm2w(PG_DBM))
PJ_W = float(dbm2w(PJ_DBM))
EX_MAX = E_MOV * CELL + PMAX_W * TAU_TX
