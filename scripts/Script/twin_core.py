"""twin_core.py – vectorised grey-box digital twin of the pilot parabolic solar banana dryer (Nakhon Pathom).

State per batch: chamber temperature Tin (C), two moisture pools X = (Xf, Xs) above equilibrium (kg/kg db),
last evaporation rate E (kg/h). Total moisture Xt = Xe + Xf + Xs.
Two-pool kinetics (fast surface pool, slow internal pool):
    dXf/dt = -k1 f Xf ,  dXs/dt = -k2 f Xs ,
    f = kap * exp[-Ea/R (1/T - 1/Tref)] * (fan + (1 - fan) phi) * (1 - gam RH_in/100)
Under constant chamber conditions this reduces exactly to the two-term thin-layer model
MR = a exp(-k1' t) + b exp(-k2' t) reported for the reference runs.

Fan-ON behaviour is calibrated to the published run-level summaries (all reference runs used continuous forced
ventilation). Fan-OFF behaviour is not identifiable from those runs and is described by three scenario parameters
sampled in the calibration-constrained ensemble:
  phi  – drying-rate ratio fan-OFF / fan-ON at equal chamber state (-)
  dTo  – extra chamber temperature rise with the fan OFF at G = 600 W m-2 (K)
  hOff – relative increase of the chamber humidity-ratio rise with the fan OFF (-)
kap is a batch rate multiplier (1 for the population twin; estimated on line by the adaptive twin).
"""
import numpy as np

DT_H = 1 / 6.0           # 10-min step (h)
TREF = 318.15            # 45 C reference temperature (K)
R_GAS = 8.314

def psat(T):             # kPa, Magnus / Alduchov-Eskridge form
    return 0.61094 * np.exp(17.625 * T / (T + 243.04))

def hum_ratio(T, RH, P=101.325):
    pv = RH / 100. * psat(T)
    return 0.622 * pv / (P - pv)

def rh_from_w(T, w, P=101.325):
    pv = w * P / (0.622 + w)
    return np.clip(100 * pv / psat(T), 1, 100)

# prior-centre parameter vector (calibrated values are written to results/params.json)
P0 = dict(A=10.0, B=0.012, tau=0.25,                  # fan-ON chamber: T_ss = Ta + A + B G ; first-order lag tau (h)
          c0=0.003, c1=0.10,                          # fan-ON humidity-ratio rise: dw = c0 + c1 E
          k1=0.70, k2=0.10, a=0.55, Ea=20000., gam=0.3,   # two-pool kinetics at 45 C, fan ON
          Xe_wb=8.0,                                  # equilibrium moisture (%wb)
          phi=0.6, dTo=3.0, hOff=1.5, kap=1.0)        # fan-OFF scenario parameters and batch multiplier

def xe(p):
    return p['Xe_wb'] / (100 - p['Xe_wb'])

# ---- structural plant variants with an equivalent-time state (revision 2026-12, used only as mismatched plants) ----
# 'page': MR = exp(-k_pg th^n_pg), d th/dt = f            (Page form; the Weibull form exp(-(t/beta)^alpha) is the same
#                                                           function with k = beta^-alpha, so one plant covers both)
# 'fick': infinite-slab Fick series MR = sum_n w_n exp(-(2n+1)^2 th), d th/dt = f cF g(MR),
#         g(MR) = exp(bD (MR - 1)) / (1 - s_shr (1 - MR))^2  (moisture-dependent diffusivity and thickness shrinkage)
THETA = ('page', 'fick')
_NF = np.arange(6); _WF = 8 / ((2 * _NF + 1) ** 2 * np.pi ** 2); _WF = _WF / _WF.sum(); _LF = (2 * _NF + 1) ** 2.0

def mr_theta(th, p):
    th = np.maximum(np.asarray(th, float), 0.0)
    if p['struct'] == 'page':
        return np.exp(-p['k_pg'] * np.power(th, p['n_pg']))
    return (_WF * np.exp(-_LF * th[..., None])).sum(-1)

def init_state(shape, p, X0):
    """pools at the start of drying, shape (*shape, 2). Structural plant variant 'onepool' keeps all water in pool 0;
    equivalent-time variants ('page', 'fick') store the equivalent time in slot 0 (zero at the start)."""
    if p.get('struct') in THETA:
        return np.zeros(tuple(np.atleast_1d(shape)) + (2,))
    d = X0 - xe(p); a = 1.0 if p.get('struct') == 'onepool' else p['a']
    return np.broadcast_to(np.array([a * d, (1 - a) * d]), tuple(np.atleast_1d(shape)) + (2,)).copy()

def total(X, p):
    if p.get('struct') in THETA:
        return xe(p) + (p['X0'] - xe(p)) * mr_theta(X[..., 0], p)
    return xe(p) + X[..., 0] + X[..., 1]

def chamber_T_ss(Ta, G, fan, p):
    return Ta + p['A'] + p['B'] * G + (1 - fan) * p['dTo'] * G / 600.

def d_omega(E, fan, p):
    if p.get('hsat'):   # structural plant variant: fan-OFF humidity build-up grows with the evaporation rate
        return (p['c0'] + p['c1'] * E) * (1 + (1 - fan) * p['hOff'] * (1 + E / p['hsat']))
    return (p['c0'] + p['c1'] * E) * (1 + (1 - fan) * p['hOff'])

def rate_factor(Tin, RHin, fan, p, kap=None):
    kap = p['kap'] if kap is None else kap
    return kap * np.exp(-p['Ea'] / R_GAS * (1 / (Tin + 273.15) - 1 / TREF)) * (fan + (1 - fan) * p['phi']) \
        * np.clip(1 - p['gam'] * RHin / 100., 0.05, None)

def step(Tin, X, E, Ta, RHa, G, fan, p, md, kap=None):
    """Advance one 10-min step. X: pools (..., 2); md = dry-solids mass (kg). Returns Tin, X, E, RHin, f."""
    a = 1 - np.exp(-DT_H / max(p['tau'], 1e-3))
    Tin = Tin + a * (chamber_T_ss(Ta, G, fan, p) - Tin)
    RHin = rh_from_w(Tin, hum_ratio(Ta, RHa) + d_omega(E, fan, p))
    f = rate_factor(Tin, RHin, fan, p, kap)
    fe = np.asarray(f)[..., None]
    if p.get('struct') == 'onepool':   # structural plant variant: single-pool kinetics k (X/X0)^n (X - Xe)
        Xt = xe(p) + X[..., 0]
        k = p['k_op'] * np.asarray(f) * np.power(np.clip(Xt / p['X0'], 1e-3, None), p['n_op'])
        Xn = np.stack([X[..., 0] * np.exp(-k * DT_H), np.zeros_like(X[..., 1])], -1)
    elif p.get('struct') in THETA:
        th = X[..., 0]
        if p['struct'] == 'page':
            dth = np.asarray(f) * DT_H
        else:
            mr = mr_theta(th, p)
            g = p['cF'] * np.exp(p.get('bD', 0.0) * (mr - 1)) / (1 - p.get('s_shr', 0.0) * (1 - mr)) ** 2
            dth = np.asarray(f) * g * DT_H
        Xn = np.stack([th + dth, np.zeros_like(th)], -1)
        E = (total(X, p) - total(Xn, p)) * md / DT_H
        return Tin, Xn, E, RHin, f
    else:
        Xn = X * np.exp(-np.array([p['k1'], p['k2']]) * fe * DT_H)
    E = (X - Xn).sum(-1) * md / DT_H
    return Tin, Xn, E, RHin, f

def pools_from_total(Xt, p, X0, iters=40):
    """state estimation: progress variable PHI (h) such that the model pools reproduce the observed total moisture
    Xt; returns (pools, PHI). Pools(PHI) = d*(a exp(-k1 PHI), (1-a) exp(-k2 PHI))."""
    d = X0 - xe(p); target = np.clip(np.asarray(Xt, float) - xe(p), 1e-9, d)
    lo = np.zeros_like(target); hi = np.full_like(target, 400.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        val = d * (p['a'] * np.exp(-p['k1'] * mid) + (1 - p['a']) * np.exp(-p['k2'] * mid))
        lo = np.where(val > target, mid, lo); hi = np.where(val > target, hi, mid)
    phi_ = 0.5 * (lo + hi)
    pools = np.stack([d * p['a'] * np.exp(-p['k1'] * phi_), d * (1 - p['a']) * np.exp(-p['k2'] * phi_)], -1)
    return pools, phi_

def wb(X):
    return 100 * X / (1 + X)

def db(M):
    return M / (100 - M)
