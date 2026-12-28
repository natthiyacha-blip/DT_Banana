"""05_decision_accuracy.py - which model accuracy predicts wrong fan decisions?
Pairs (plant i, controller model j): set A, 30 ordered pairs of six kinetic structures fitted to the same published curves;
set B, 74 accepted ensemble members as plants for the central twin (fan-OFF parameters kept nominal, so only fan-ON kinetics differ).
Metrics: KPS 2021-2024 along the CON trajectory of the plant. Outcomes: KPS 2025 and CR.
Open-loop outcome: at every block of the plant's CON trajectory, is one fan-OFF block followed by fan ON judged to finish today by the
model while the plant would not (false-safe)? Weather and moisture are known exactly, so only the model is at fault.
Closed-loop outcome: TE-MPC (Er = 0.8) with model j on plant i, exact weather and moisture."""
import json, numpy as np, pandas as pd
from numba import njit, prange
from scipy.stats import spearmanr
import core as c
from common import loop, cc_design
from sites import Site
ST = {'two-pool': 'params', 'one-pool': 'params_onepool', 'Page': 'params_page', 'Fick, constant D': 'params_fick_constD', 'Fick, D(MR)': 'params_fick_varD', 'Fick, D(MR) + shrinkage': 'params_fick_varD_shrink'}


@njit(parallel=True, cache=True)
def metrics(TA, WA, GG, pi, pj, SD, late):
    """per batch: sums for global MR RMSE, late moisture RMSE (%wb), late relative rate error, endpoint error (h), remaining-time error"""
    N, S = GG.shape; o = np.full((N, 8), np.nan); ai = 1 - np.exp(-c.DT / pi[c.itau]); aj = 1 - np.exp(-c.DT / pj[c.itau])
    for b in prange(N):
        zi = c.z0(pi); zj = c.z0(pj); Ti = 0.0; Tj = 0.0; Ei = 0.0; Ej = 0.0; a = np.zeros(8); sj = -1; si = -1
        for s in range(S):
            if s % SD == 0:
                Ti = c.tss(TA[b, s], GG[b, s], 1, pi); Tj = c.tss(TA[b, s], GG[b, s], 1, pj); Ei = 0.0; Ej = 0.0
            if si < 0:
                Xi = c.total(zi, pi); w = 100 * Xi / (1 + Xi)
                if w <= late:
                    zz = c.z_of_total(Xi, pj)               # model started from the true moisture
                    z2, _, _, _ = c.step(zz, Ti, Ei, TA[b, s], WA[b, s], GG[b, s], 1, pj, 1.0, aj); z1, _, _, _ = c.step(zi, Ti, Ei, TA[b, s], WA[b, s], GG[b, s], 1, pi, 1.0, ai)
                    r = (Xi - c.total(z2, pj)) / max(Xi - c.total(z1, pi), 1e-12) - 1; a[4] += r * r; a[5] += r
                    if s % 3 == 0:
                        ei = c.con(TA[b], WA[b], GG[b], pi, 1.0, SD, s, zi, Ti, Ei); ej = c.con(TA[b], WA[b], GG[b], pj, 1.0, SD, s, zz, Ti, Ei)
                        # remaining drying time in operating hours (nights do not count)
                        a[6] += (ej - ei) * c.DT; a[7] += 1
                zi, Ti, Ei, _ = c.step(zi, Ti, Ei, TA[b, s], WA[b, s], GG[b, s], 1, pi, 1.0, ai)
            zj, Tj, Ej, _ = c.step(zj, Tj, Ej, TA[b, s], WA[b, s], GG[b, s], 1, pj, 1.0, aj)
            Xi = c.total(zi, pi); Xj = c.total(zj, pj)
            if si < 0:
                a[0] += ((Xj - Xi) / pi[c.iX0]) ** 2; a[1] += 1
                wi = 100 * Xi / (1 + Xi)
                if wi <= late:
                    a[2] += (100 * Xj / (1 + Xj) - wi) ** 2; a[3] += 1
                if Xi <= pi[c.iXend]:
                    si = s
            if sj < 0 and Xj <= pj[c.iXend]:
                sj = s
            if si >= 0 and sj >= 0:
                break
        if si < 0:
            continue
        if sj < 0:
            sj = S
        o[b, 0] = a[0] / a[1]; o[b, 1] = a[2] / max(a[3], 1); o[b, 2] = a[4] / max(a[3], 1); o[b, 3] = a[5] / max(a[3], 1); o[b, 4] = (sj - si) * c.DT; o[b, 5] = a[6] / max(a[7], 1)
    return o


@njit(parallel=True, cache=True)
def decisions(TA, WA, GG, pi, pj, SD):
    """counts over blocks of the plant's CON trajectory: model safe, model safe & plant not, plant safe, plant safe & model not"""
    N, S = GG.shape; o = np.zeros((N, 4)); ai = 1 - np.exp(-c.DT / pi[c.itau]); sq = np.zeros(1, dtype=np.int64)
    for b in prange(N):
        z = c.z0(pi); T = 0.0; E = 0.0
        for s in range(S):
            if s % SD == 0:
                T = c.tss(TA[b, s], GG[b, s], 1, pi); E = 0.0
            if s % 3 == 0:
                de = (s // SD + 1) * SD
                fi, _ = c.run_seq(TA[b, :de], WA[b, :de], GG[b, :de], pi, 1.0, SD, sq, s, z, T, E, 1)
                fj, _ = c.run_seq(TA[b, :de], WA[b, :de], GG[b, :de], pj, 1.0, SD, sq, s, c.z_of_total(c.total(z, pi), pj), T, E, 1)
                si = fi < de; sj = fj < de
                o[b, 0] += sj; o[b, 1] += sj and not si; o[b, 2] += si; o[b, 3] += si and not sj
            z, T, E, _ = c.step(z, T, E, TA[b, s], WA[b, s], GG[b, s], 1, pi, 1.0, ai)
            if c.total(z, pi) <= pi[c.iXend]:
                break
    return o


def sub(S, ix):
    Q = object.__new__(Site); Q.__dict__.update(S.__dict__)
    for k in ['Ta', 'wa', 'G', 'Tp', 'wp', 'Gp', 'starts', 'yr', 'mon']:
        setattr(Q, k, getattr(S, k)[ix])
    return Q


K, R = Site('KamphaengSaen'), Site('ChiangRai_CRRU'); dev = sub(K, np.where(K.yr <= 2024)[0][::7]); TEST = {'KPS 2025': sub(K, np.where(K.yr == 2025)[0]), 'CR': sub(R, np.arange(0, len(R.starts), 5))}
D = cc_design('KamphaengSaen', 0.05); pars = {k: c.load(f) for k, f in ST.items()}; pairs = [('A', i, j, pars[i], pars[j]) for i in ST for j in ST if i != j]
e = pd.read_csv(f'{c.RES}/Result/ensemble_params.csv'); e = e[e.accepted.astype(str) == 'True']; cen = pars['two-pool']; print('members', len(e))
for _, r in e.iterrows():
    v = dict(cen); v.update({k: float(r[k]) for k in ['A', 'B', 'tau', 'c0', 'c1', 'k1', 'k2', 'a', 'Ea', 'gam', 'Xe_wb']}); pairs.append(('B', f'member {int(r.draw)}', 'two-pool', v, cen))
ref = {}
def net(o, Er=0.8):
    return o['kwh'] + Er * (o['day'])
rows = []
for n, (st, i, j, a, b) in enumerate(pairs):
    pi, pj = c.pack(a), c.pack(b); m = metrics(dev.Ta, dev.wa, dev.G, pi, pj, 54, 30.0); m = m[np.isfinite(m[:, 0])]
    r = dict(set=st, plant=i, model=j, mr_rmse=np.sqrt(m[:, 0].mean()), late_rmse=np.sqrt(m[:, 1].mean()), late_rate=np.sqrt(m[:, 2].mean()), late_rate_signed=m[:, 3].mean(), end_err=abs(m[:, 4]).mean(), end_signed=m[:, 4].mean(), rem_err=abs(m[:, 5]).mean(), rem_signed=m[:, 5].mean())
    for nm, S in TEST.items():
        d = decisions(S.Ta, S.wa, S.G, pi, pj, 54).sum(0); N = len(S.starts); Pi = np.tile(pi, (N, 1)); Pj = np.tile(pj, (N, 1)); one = np.ones(N)
        if (i, nm) not in ref:
            ref[(i, nm)] = (loop(S, 'CON', Pi, Pi, one, D), loop(S, 'TE', Pi, Pi, one, D, info_w=True, info_k=True, Er=0.8))
        oc, oo = ref[(i, nm)]; o = loop(S, 'TE', Pi, Pj, one, D, info_w=True, info_k=True, Er=0.8); oa = loop(S, 'TE', Pi, Pj, one, D, info_w=True, info_k=False, Er=0.8)
        r.update({f'{nm}|false_safe': 100 * d[1] / max(d[0], 1), f'{nm}|missed': 100 * d[3] / max(d[2], 1), f'{nm}|n_safe': d[0], f'{nm}|extra': 100 * np.mean(o['day'] > oc['day']), f'{nm}|regret': 100 * (net(o).mean() - net(oo).mean()) / net(oc).mean(),
                  f'{nm}|extra_adapt': 100 * np.mean(oa['day'] > oc['day']), f'{nm}|regret_adapt': 100 * (net(oa).mean() - net(oo).mean()) / net(oc).mean(), f'{nm}|oracle_net_saving': 100 * (1 - net(oo).mean() / net(oc).mean())})
    rows.append(r)
    if n % 10 == 0:
        print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
T = pd.DataFrame(rows); T.to_csv(f'{c.RES}/05_pairs.csv', index=False, float_format='%.6g')
U = ['mr_rmse', 'late_rmse', 'late_rate', 'end_err', 'rem_err']; SG = ['late_rate_signed', 'end_signed', 'rem_signed']; out = []; rng = np.random.default_rng(3)
for st in ['A', 'B']:
    Q = T[T.set == st]
    for nm in TEST:
        for y in ['false_safe', 'extra', 'regret', 'extra_adapt', 'regret_adapt']:
            Y = Q[f'{nm}|{y}'].values
            for m in U + SG:
                rho = lambda q: abs(spearmanr(q[m], q[f'{nm}|{y}'])[0]) if m in SG else spearmanr(q[m], q[f'{nm}|{y}'])[0]
                g = list(Q.plant.unique()); gr = {k: v for k, v in Q.groupby('plant')}; bs = []
                for _ in range(1000):
                    b = pd.concat([gr[k] for k in rng.choice(g, len(g))]) if st == 'A' else Q.iloc[rng.integers(0, len(Q), len(Q))]
                    x0 = spearmanr(b['mr_rmse'], b[f'{nm}|{y}'])[0]; bs.append([rho(b), rho(b) - x0])
                bs = np.array(bs); ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
                out.append(dict(set=st, test=nm, outcome=y, metric=m, rho=rho(Q), lo=ci[0, 0], hi=ci[1, 0], diff=rho(Q) - spearmanr(Q.mr_rmse, Y)[0], dlo=ci[0, 1], dhi=ci[1, 1]))
O = pd.DataFrame(out); O.to_csv(f'{c.RES}/05_rank.csv', index=False, float_format='%.4g')
print(T[T.set == 'A'].round(2).to_string()); print(O[O.outcome.isin(['false_safe', 'regret'])].round(2).to_string())
