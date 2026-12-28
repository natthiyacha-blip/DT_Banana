"""06_information.py - where is the achievable saving lost?
Plant population: kappa ~ LN(0, 0.138), phi ~ U(0.3, 0.9), dToff ~ U(0, 6) K, hoff ~ U(0.5, 3); sensor errors as published; completion at a
true moisture of 18 %wb for every controller, so that sensing affects decisions only.
(1) 2^3 factorial (weather, kinetic parameters, moisture) for TE-MPC (Er = 0.8) and the CC rule (eps = 0.05), Shapley shares;
(2) 2^4 factorial with the kinetic structure on five mismatched plants;
(3) refrigeration-aware MPC and the CC rule at several settings: matched-risk comparison, setting chosen on KPS 2021-2024."""
import itertools, json, math, sys, numpy as np, pandas as pd
import core as c
from common import PHI, DTO, HOF, cc_design, loop, sensor_noise
from sites import Site
q = c.load(); ER = 0.8; F3 = ['W', 'K', 'M']; OUT = {}


class Pop:
    def __init__(self, site, seed=2026, step=1):
        S = self.S = Site(site, step=step); N = len(S.starts); rng = np.random.default_rng(seed); self.D = cc_design(site, 0.05); self.site = site
        self.kap = np.exp(rng.normal(0, self.D['sig'], N)); self.fo = np.c_[rng.uniform(*PHI, N), rng.uniform(*DTO, N), rng.uniform(*HOF, N)]
        self.nz, self.bs = sensor_noise(self.D, N, S.G.shape[1], seed + 1); self.nom = self.mat(q, False)

    def mat(self, par, true):
        P = np.tile(c.pack(par), (len(self.S.starts), 1))
        if true:
            P[:, [c.iphi, c.idTo, c.ihOff]] = self.fo
        return P

    def run(self, ctrl, PL, know=(), model=None, Er=ER, D=None, marg=0.0):
        PM = (model if model is not None else self.nom).copy()
        if 'K' in know:
            PM[:, [c.iphi, c.idTo, c.ihOff]] = self.fo
        M = 'M' in know
        return loop(self.S, ctrl, PL, PM, self.kap, D or self.D, None if M else self.nz, None if M else self.bs, 'W' in know, 'K' in know, Er, marg)


def met(o, oc, m=None):
    m = np.ones(len(o['kwh']), bool) if m is None else m; n = lambda x: (x['kwh'] + ER * x['day'])[m]
    return dict(dryer_save=100 * (1 - o['kwh'][m].sum() / oc['kwh'][m].sum()), extra_pct=100 * np.mean(o['day'][m] > oc['day'][m]), d_nights=np.mean(o['day'][m] - oc['day'][m]),
                net_save_wh=1000 * np.mean(n(oc) - n(o)), net_save=100 * (1 - n(o).sum() / n(oc).sum()), done=100 * o['done'][m].mean())


def shapley(v, F):
    """v: frozenset -> value"""
    s = {}; n = len(F)
    for f in F:
        t = 0
        for r in range(n):
            for A in itertools.combinations([g for g in F if g != f], r):
                t += math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n) * (v[frozenset(A + (f,))] - v[frozenset(A)])
        s[f] = t
    return s


ALL = lambda F: [frozenset(x) for r in range(len(F) + 1) for x in itertools.combinations(F, r)]
rows, sh = [], []
for site in ['KamphaengSaen', 'ChiangRai_CRRU']:
    Q = Pop(site); PL = Q.mat(q, True); oc = Q.run('CON', PL)
    Ec, Tc, d, Eo, *_ = c.batch_oracle(Q.S.Ta, Q.S.wa, Q.S.G, PL, Q.kap, 54, 2, 3); i = np.arange(len(d)); E = c.per_day(Q.S.Ta, Q.S.wa, Q.S.G, PL, Q.kap, d, Q.S.nd) / 1000; k = np.argmin(E + ER * np.arange(Q.S.nd), 1)   # every completion day, also earlier than CON
    orc = dict(kwh=E[i, k], day=k, done=np.ones(len(k), bool)); orc0 = dict(kwh=Eo[:, 0], day=d, done=orc['done'])
    rows += [dict(site=site, ctrl='optimum, net electricity', know='all', **met(orc, oc)), dict(site=site, ctrl='optimum, no extra day', know='all', **met(orc0, oc))]
    for ctrl in ['TE', 'CC']:
        V, per = {}, {}
        for A in ALL(F3):
            o = Q.run(ctrl, PL, A); r = met(o, oc); V[A] = r['net_save_wh']; per[A] = 1000 * ((oc['kwh'] + ER * oc['day']) - (o['kwh'] + ER * o['day'])); rows.append(dict(site=site, ctrl=ctrl, know=''.join(sorted(A)) or '-', **r)); print(rows[-1], flush=True)
        S_ = shapley(V, F3); top = rows[-1 - 8 - (8 if ctrl == 'CC' else 0)]
        opt = met(orc, oc)['net_save_wh']; pf = frozenset(F3); rng = np.random.default_rng(1); n = len(k); bs = []
        po = 1000 * ((oc['kwh'] + ER * oc['day']) - (orc['kwh'] + ER * orc['day']))
        for _ in range(1000):
            ix = (rng.integers(0, n - 13, n // 14 + 1)[:, None] + np.arange(14)).ravel()[:n]; vb = {A: per[A][ix].mean() for A in per}; s_ = shapley(vb, F3); bs.append([s_[f] for f in F3] + [po[ix].mean() - vb[pf], po[ix].mean() - vb[frozenset()]])
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        for z, (nm, v) in enumerate([(f, S_[f]) for f in F3] + [('rule', opt - V[pf]), ('total gap', opt - V[frozenset()])]):
            sh.append(dict(site=site, ctrl=ctrl, plant='two-pool', source=nm, wh=v, lo=ci[0, z], hi=ci[1, z], optimum=opt))
pd.DataFrame(rows).to_csv(f'{c.RES}/06_factorial.csv', index=False, float_format='%.5g'); print(pd.DataFrame(sh).round(1).to_string(), flush=True)
# (2) structure as a fourth factor
ST = {'one-pool': 'params_onepool', 'Page': 'params_page', 'Fick, constant D': 'params_fick_constD', 'Fick, D(MR)': 'params_fick_varD', 'Fick, D(MR) + shrinkage': 'params_fick_varD_shrink'}
F4 = F3 + ['S']; r4 = []
for site in ['KamphaengSaen', 'ChiangRai_CRRU']:
    Q = Pop(site, step=3)
    for nm, f in ST.items():
        par = c.load(f); PL = Q.mat(par, True); oc = Q.run('CON', PL); V = {}
        for A in ALL(F4):
            r = met(Q.run('TE', PL, A, model=Q.mat(par, False) if 'S' in A else None), oc); V[A] = r['net_save_wh']; r4.append(dict(site=site, plant=nm, ctrl='TE', know=''.join(sorted(A)) or '-', **r))
        for A in [(), ('S',)]:
            if 'S' in A:
                continue
            r4.append(dict(site=site, plant=nm, ctrl='CC', know='-', **met(Q.run('CC', PL, A), oc)))
        S_ = shapley(V, F4); sh += [dict(site=site, ctrl='TE', plant=nm, source=g, wh=S_[g], optimum=V[frozenset(F4)]) for g in F4]; print(site, nm, {k_: round(v, 1) for k_, v in S_.items()}, 'none', round(V[frozenset()], 1), 'all', round(V[frozenset(F4)], 1), flush=True)
pd.DataFrame(r4).to_csv(f'{c.RES}/06_factorial_structure.csv', index=False, float_format='%.5g'); pd.DataFrame(sh).to_csv(f'{c.RES}/06_shapley.csv', index=False, float_format='%.5g')
# (3) controllers at several settings
r5 = []; import common
EPS = [e for e in common._P['sites']['KamphaengSaen']['qD_tail']]
for site in ['KamphaengSaen', 'ChiangRai_CRRU']:
    Q = Pop(site); yr = Q.S.yr; per = {'2021-2024': yr <= 2024, '2025': yr == 2025, '2021-2025': yr > 0}
    for plant, f in [('two-pool', 'params'), ('one-pool', 'params_onepool')]:
        PL = Q.mat(c.load(f), True); oc = Q.run('CON', PL)
        C = [('CC-DBA-D', float(e), dict(ctrl='CC', D=cc_design(site, float(e) if e not in ('1',) else e))) for e in EPS]
        C += [(f'TE-MPC, Er = {er}', g, dict(ctrl='TE', Er=er, marg=g)) for er in (0.0, 0.8) for g in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)] + [(f'TE-MPC, Er = {er}', 0.0, dict(ctrl='TE', Er=er)) for er in (0.2, 0.4, 1.5)]
        for nm, g, kw in C:
            kw = dict(kw); o = Q.run(kw.pop('ctrl'), PL, (), **kw)
            for pn, m in per.items():
                r5.append(dict(site=site, plant=plant, controller=nm, setting=g, period=pn, **met(o, oc, m)))
            print({k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in r5[-1].items()}, flush=True)
pd.DataFrame(r5).to_csv(f'{c.RES}/06_controllers.csv', index=False, float_format='%.5g')
