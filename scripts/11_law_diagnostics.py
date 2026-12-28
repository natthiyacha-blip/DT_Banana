"""11_law_diagnostics.py - POST HOC checks from the stored batches (added after review of the draft).
(a) clock-hour slack against potential-weighted slack, and the bias of Eqs. (7) and (8);  (b) domain of validity (psi >= 1, negative Eq. (8));
(c) the two break-even energies: marginal (against the optimum without an extra day) and relative to CON;  (d) regimes under both references;
(e) classifiers that receive the same inputs as the law;  (f) leave-one-structure-out for the accuracy measures, and missed-safe decisions."""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score as BA
import core as c
from sites import Site
R = c.RES; PHS = 2 / 7; out = {}
A = pd.read_csv(f'{R}/02_national_batches.csv.gz'); B = pd.read_csv(f'{R}/02_site_batches.csv.gz'); B = B[B.structure == 'two-pool']
dom = [('KPS', B[B.site == 'KamphaengSaen']), ('CR', B[B.site == 'ChiangRai_CRRU']), ('National', A)]
# (a) ------------------------------------------------------------------------------------------------
rows = []
for nm, D in dom:
    D = D[np.isfinite(D.E0) & np.isfinite(D.E1)]; fb = (D.pre + D.post) / (D.Tc + D.slack); sp = D.post / fb; y = 1 - D.E0 / D.Ec; sat = y > 0; cap = 1 - PHS / D.psi; s0, s1 = D.law0 >= cap - 1e-4, D.pot0 >= cap - 1e-4; ns = ~(s0 | s1)
    rows.append(dict(domain=nm, n=len(D), slack=D.slack.mean(), slack_pot=sp.mean(), diff=(sp - D.slack).mean(), share_higher=100 * (sp > D.slack).mean(), fbar=fb.mean(), f_after=(D.post.sum() / D.slack.sum()), f_before=(D.pre.sum() / D.Tc.sum()),
                     bias7=100 * (D.law0 - y).mean(), bias8=100 * (D.pot0 - y).mean(), sat7=100 * s0.mean(), sat8=100 * s1.mean(), bias7_unsat=100 * (D.law0 - y)[ns].mean(), bias8_unsat=100 * (D.pot0 - y)[ns].mean(), bias8_sat=100 * (D.pot0 - y)[~ns].mean() if (~ns).any() else np.nan))
T = pd.DataFrame(rows); T.to_csv(f'{R}/11_slack.csv', index=False, float_format='%.5g'); print(T.round(3).T.to_string())
# why is the drying potential after completion higher? fan-ON rate factor on the last day, with and without the evaporation feedback
S = Site('KamphaengSaen'); p = c.pack(c.load()); al = 1 - np.exp(-c.DT / p[c.itau]); acc = {k: [] for k in ('before', 'after')}; tod = np.zeros((2, 54));
for i in range(0, len(S.starts), 5):
    z, Tn, E = 0.0, 0.0, 0.0; e = c.con(S.Ta[i], S.wa[i], S.G[i], p, 1.0, 54); last = (e // 54 + 1) * 54
    for s in range(last):
        if s % 54 == 0:
            Tn = c.tss(S.Ta[i, s], S.G[i, s], 1, p); E = 0.0
        E0 = E; z, Tn, E, f = c.step(z, Tn, E, S.Ta[i, s], S.wa[i, s], S.G[i, s], 1, p, 1.0, al); Ts = c.tss(S.Ta[i, s], S.G[i, s], 1, p); w = S.wa[i, s] + p[c.ic0] + p[c.ic1] * E0
        arr = np.exp(-p[c.iEa] / c.RG * (1 / (Ts + 273.15) - 1 / c.TREF)); acc['before' if s <= e else 'after'].append((Ts, E0, arr, c.rate(Ts, S.wa[i, s], E0, 1, p) / arr));
out['potential'] = {k: dict(zip(('T_ss', 'evaporation_kg_h', 'temperature_factor', 'humidity_factor'), map(float, np.mean(v, 0)))) for k, v in acc.items()}; print(json.dumps(out['potential'], indent=1))
# (b), (d) -------------------------------------------------------------------------------------------
C = pd.read_csv(f'{R}/03_confirm.csv.gz'); V = pd.read_csv(f'{R}/03_dev.csv.gz')
out['domain'] = dict(psi_max_reference=float(A.psi.max()), psi_min_reference=float(A.psi.min()), share_psi_ge1=float((C.psi >= 1).mean()), share_psi_le_phs=float((C.psi <= C.phs).mean()), share_psi_09_1=float(((C.psi > .9) & (C.psi < 1)).mean()), share_eq8_zero_above_phs=float(((C.pot_sav0 <= 0) & (C.psi > C.phs)).mean()))
def err(m):
    return dict(n=int(m.sum()), mae7=float(100 * abs(C.sav0 - C.law_sav0)[m].mean()), mae8=float(100 * abs(C.sav0 - C.pot_sav0)[m].mean()), bias8=float(100 * (C.pot_sav0 - C.sav0)[m].mean()))
for lab, m in (('psi <= phi*', C.psi <= C.phs), ('phi* < psi < 0.9', (C.psi > C.phs) & (C.psi < .9)), ('0.9 <= psi < 1', (C.psi >= .9) & (C.psi < 1)), ('psi >= 1', C.psi >= 1)):
    out['domain'][lab] = err(m)
# marginal reference: is the extra night worth its refrigeration compared with the optimum without an extra day?
def marg(D, k=''):
    sv, s0, n = (D.sav, D.sav0, D.nx) if not k else (D[f'{k}_sav'], D[f'{k}_sav0'], D[f'{k}_n']); net = sv * D.Ec - D.Er * n; m = (sv - s0) * D.Ec - D.Er * n
    return np.where(sv <= .01, 4, np.where(n == 0, 1, np.where(m > 0, 21, np.where(net > 0, 22, 3))))
t = marg(C); out['regimes5'] = dict(shares={str(k): float((t == k).mean()) for k in (1, 21, 22, 3, 4)}, consistent=bool(np.all(np.where((t == 21) | (t == 22), 2, t) == C.reg)))
g = {k: v for k, v in pd.DataFrame(dict(cond=C.cond, t=t, p8=marg(C, 'pot'), p7=marg(C, 'law'))).groupby('cond')}; cd = list(g); rng = np.random.default_rng(6); bs = []
for _ in range(300):
    b = pd.concat([g[k] for k in rng.choice(cd, len(cd))]); bs.append(BA(b.t, b.p8))
for k in ('law', 'pot'):
    out['regimes5'][k] = float(BA(t, marg(C, k)))
out['regimes5']['pot_ci'] = np.percentile(bs, [2.5, 97.5]).tolist()
q = C[(C.reg.isin([2, 3])) & (C.nx > 0)]; out['regimes5']['extra_nights_mean'] = float(q.nx.mean()); out['regimes5']['share_more_than_one'] = float((q.nx > 1).mean())
# (c) ------------------------------------------------------------------------------------------------
rows = []
for nm, D in dom:
    D = D[np.isfinite(D.E2)]; r = dict(domain=nm, con=1000 * D.Ec.mean(), E0=1000 * D.E0.mean(), E1=1000 * D.E1.mean(), E2=1000 * D.E2.mean(), marg1=1000 * (D.E0 - D.E1).mean(), con1=1000 * (D.Ec - D.E1).mean(), marg2=1000 * (D.E1 - D.E2).mean(), con2=500 * (D.Ec - D.E2).mean())
    if nm == 'National':
        G = D.groupby('cell'); a = 1000 * (G.E0.mean() - G.E1.mean()); b = 1000 * (G.Ec.mean() - G.E1.mean()); r.update(marg1_min=a.min(), marg1_max=a.max(), con1_min=b.min(), con1_max=b.max())
    r.update(law_con1=1000 * (D.pot1 * D.Ec).mean(), law_marg1=1000 * ((D.pot1 - D.pot0) * D.Ec).mean(), eq10=1000 * (.042 * 9 * (D.psi - PHS) / (1 - D.psi)).mean()); rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f'{R}/11_break_even.csv', index=False, float_format='%.6g'); print(T.round(1).T.to_string())
# (e) ------------------------------------------------------------------------------------------------
def X(D, f):
    Z = D.copy(); Z['fp'] = np.nan
    return Z[f]
raw = ['phi', 'Er', 'H', 'Pf', 'Pc', 'M0', 'Mf', 'dTo', 'hOff']; law_in = ['psi', 'phs', 'Tc', 'slack', 'H', 'Ec', 'Er']; ml = {}
for nm, f in (('law inputs', law_in), ('law inputs + system inputs', law_in + [k for k in raw if k not in law_in])):
    m = HistGradientBoostingClassifier(random_state=0).fit(V[f], V.reg); pr = m.predict(C[f]); ml[nm] = float(BA(C.reg, pr))
    cdv = V.cond.unique(); rng = np.random.default_rng(8)
    for n in (50, 200):
        ml[f'{nm}, {n} configurations'] = float(np.mean([BA(C.reg, HistGradientBoostingClassifier(random_state=0).fit(V[V.cond.isin(k)][f], V[V.cond.isin(k)].reg).predict(C[f])) for k in [rng.choice(cdv, n, replace=False) for _ in range(5)]]))
g = {k: v for k, v in pd.DataFrame(dict(cond=C.cond, reg=C.reg, law=C.law_reg, ml=HistGradientBoostingClassifier(random_state=0).fit(V[law_in], V.reg).predict(C[law_in]))).groupby('cond')}; rng = np.random.default_rng(9); bs = []
for _ in range(300):
    b = pd.concat([g[k] for k in rng.choice(cd, len(cd))]); bs.append(BA(b.reg, b.law) - BA(b.reg, b.ml))
ml['Eq. (7) minus trees, same inputs, 95 %'] = np.percentile(bs, [2.5, 97.5]).tolist(); out['ml'] = ml
# (f) ------------------------------------------------------------------------------------------------
P = pd.read_csv(f'{R}/05_pairs.csv'); P = P[P.set == 'A']; ms = ['mr_rmse', 'late_rmse', 'late_rate', 'end_err', 'rem_err', 'late_rate_signed', 'end_signed', 'rem_signed']; rows = []
for tst in ('KPS 2025', 'CR'):
    for o in ('false_safe', 'missed'):
        for d in ['none'] + list(P.plant.unique()):
            Q = P[(P.plant != d) & (P.model != d)]
            rows.append(dict(test=tst, outcome=o, dropped=d, n=len(Q), **{m: (abs if 'signed' in m else float)(spearmanr(Q[m], Q[f'{tst}|{o}'])[0]) for m in ms}))
T = pd.DataFrame(rows); T.to_csv(f'{R}/11_leave_one_structure_out.csv', index=False, float_format='%.4g'); print(T.round(2).to_string())
json.dump(out, open(f'{R}/11_law_diagnostics.json', 'w'), indent=1); print(json.dumps({k: out[k] for k in ('domain', 'regimes5', 'ml')}, indent=1))
