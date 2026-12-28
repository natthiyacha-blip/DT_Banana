"""07_waiting.py - POST HOC (added after 06): the cost of waiting until the last day before switching the fan off.
Optimal saving when fan-OFF blocks are allowed only on the last CON day, or on the last two days, against the last-day limit
  S_last = min{ slack law, (tL / Tc)(1 - phi*/psi) },  tL = hours CON runs on its last day,
which follows from the law because at most the last day's own drying can be done with the fan off."""
import json, numpy as np, pandas as pd
from numba import njit, prange
import core as c
from sites import Site, National
q = c.load(); P = c.pack(q); PHS = 12 / 42.; rows = []


@njit(parallel=True, cache=True)
def restricted(TA, WA, GG, p, SD, back):
    """optimal electricity (kWh) with the fan ON until `back` days before the end of the CON day"""
    N, S = GG.shape; o = np.full(N, np.nan); al = 1 - np.exp(-c.DT / p[c.itau])
    for i in prange(N):
        s = c.con(TA[i], WA[i], GG[i], p, 1.0, SD)
        if s >= S:
            continue
        s0 = max(s // SD - back + 1, 0) * SD; z = c.z0(p); T = 0.0; E = 0.0
        for k in range(s0):
            if k % SD == 0:
                T = c.tss(TA[i, k], GG[i, k], 1, p); E = 0.0
            z, T, E, _ = c.step(z, T, E, TA[i, k], WA[i, k], GG[i, k], 1, p, 1.0, al)
        b, _ = c.optimal(TA[i], WA[i], GG[i], p, 1.0, SD, 2, s0, z, np.nan, 0.0, 1, (s // SD + 1) * SD, False)
        o[i] = (b.min() + (p[c.iPf] + p[c.iPc]) * c.DT * s0) / 1000.
    return o


def go(S):
    N = len(S.starts); Ec, Tc, d, Eo, psi, pre, post = c.batch_oracle(S.Ta, S.wa, S.G, np.tile(P, (N, 1)), np.ones(N), 54, 2, 0)
    tl = Tc - 9 * d; s = 9 - tl; a = c.law_pot(Tc, s, psi, PHS, pre, post); lim = np.minimum(a, tl / Tc * (1 - PHS / psi))
    return pd.DataFrame(dict(Ec=Ec, E0=Eo[:, 0], E1d=restricted(S.Ta, S.wa, S.G, P, 54, 1), E2d=restricted(S.Ta, S.wa, S.G, P, 54, 2), lim=lim, pot=a, tl=tl, slack=s))


r2 = lambda y, f: float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))
Z = National(); nat = pd.concat([go(Z.cell(int(k))) for k in np.random.default_rng(4).choice(Z.confirm, 100, replace=False)])
for nm, D in [('KPS', go(Site('KamphaengSaen'))), ('CR', go(Site('ChiangRai_CRRU'))), ('100 national cells', nat)]:
    y = 1 - D.E1d / D.Ec; sv = lambda k: 100 * (1 - D[k].sum() / D.Ec.sum())
    rows.append(dict(domain=nm, n=len(D), all_days=sv('E0'), last_two=sv('E2d'), last_day=sv('E1d'), limit=100 * (D.lim * D.Ec).sum() / D.Ec.sum(), limit_mae=100 * abs(y - D.lim).mean(), limit_r2=r2(y, D.lim), t_last=D.tl.mean(), slack=D.slack.mean()))
    if nm == 'KPS':
        D.to_csv(f'{c.RES}/07_kps.csv', index=False, float_format='%.5g')
T = pd.DataFrame(rows); T.to_csv(f'{c.RES}/07_waiting.csv', index=False); print(T.round(3).T.to_string())
