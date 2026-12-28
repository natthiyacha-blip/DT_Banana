"""04_weather_timing.py - does the timing of irradiance matter beyond its daily total?
(a) counterfactual: irradiance mirrored in time within each day (identical daily totals, temperature and humidity unchanged), and
    each day replaced by its mean profile shape (identical totals); (b) out-of-sample regressions of the optimal saving."""
import copy, json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import core as c
from sites import Site, National
q = c.load(); P = c.pack(q); out = {}; PHS = 12 / 42.
r2 = lambda y, f: float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))


def run(S, G):
    N = len(S.starts); r = c.batch_oracle(S.Ta, S.wa, G, np.tile(P, (N, 1)), np.ones(N), 54, 2, 0); s = (r[2] + 1) * 9 - r[1]
    return dict(Ec=r[0], Tc=r[1], d=r[2], E=r[3][:, 0], pot=c.law_pot(r[1], s, r[4], PHS, r[5], r[6]), s=s)


rows = []
for site in ['KamphaengSaen', 'ChiangRai_CRRU']:
    S = Site(site); N = len(S.starts); g = S.G.reshape(N, 8, 54); base = run(S, S.G); shape = g.mean((0, 1)); shape /= shape.mean()
    for nm, G in [('mirrored', g[:, :, ::-1]), ('mean shape', g.mean(2, keepdims=True) * shape)]:
        o = run(S, G.reshape(N, -1)); ok = np.isfinite(base['E']) & np.isfinite(o['E']); dS = 100 * ((1 - o['E'] / o['Ec']) - (1 - base['E'] / base['Ec']))[ok]; lo, hi = c.mbb(dS)
        dl = 100 * (o['pot'] - base['pot'])[ok]
        rows.append(dict(site=site, case=nm, dsave_pp=dS.mean(), lo=lo, hi=hi, abs_dsave_pp=abs(dS).mean(), p95_abs=np.percentile(abs(dS), 95), day_changed_pct=100 * np.mean(o['d'][ok] != base['d'][ok]), dTc_h=np.mean(o['Tc'][ok] - base['Tc'][ok]), law_r2_of_change=r2(dS, dl)))
T = pd.DataFrame(rows); T.to_csv(f'{c.RES}/04_counterfactual.csv', index=False); print(T.round(3).to_string())


def feats(S):
    N = len(S.starts); g = S.G.reshape(N, 8, 54)[:, :3]; t = S.Ta.reshape(N, 8, 54)[:, :3]; w = S.wa.reshape(N, 8, 54)[:, :3]
    f = {f'G{d}': g[:, d].mean(1) for d in range(3)}; f.update({f'T{d}': t[:, d].mean(1) for d in range(3)}); f.update({f'w{d}': w[:, d].mean(1) for d in range(3)})
    tm = {f'aft{d}': g[:, d, 24:].sum(1) / np.maximum(g[:, d].sum(1), 1e-6) for d in range(3)}; tm.update({f'cv{d}': np.abs(np.diff(g[:, d], axis=1)).mean(1) / np.maximum(g[:, d].mean(1), 1e-6) for d in range(3)})
    return pd.DataFrame(f), pd.DataFrame(tm)


S = Site('KamphaengSaen'); b = run(S, S.G); F, M = feats(S); tr = S.yr <= 2024; y = (1 - b['E'] / b['Ec'])
Z = National(); cs = np.random.default_rng(4).choice(Z.confirm, 100, replace=False); FF, MM, YY, LL = [], [], [], []
for k in cs:
    Q = Z.cell(int(k)); r = run(Q, Q.G); f, m = feats(Q); ok = np.isfinite(r['E']); FF.append(f[ok]); MM.append(m[ok]); YY.append((1 - r['E'] / r['Ec'])[ok]); LL.append(r['pot'][ok])
Fx, Mx, yx, lx = pd.concat(FF), pd.concat(MM), np.concatenate(YY), np.concatenate(LL)
for nm, mk in [('linear', LinearRegression), ('boosting', lambda: HistGradientBoostingRegressor(random_state=0))]:
    a = mk().fit(F[tr], y[tr]); e = mk().fit(pd.concat([F, M], axis=1)[tr], y[tr]); out[f'{nm}_daily_means_r2'] = r2(yx, a.predict(Fx)); out[f'{nm}_plus_timing_r2'] = r2(yx, e.predict(pd.concat([Fx, Mx], axis=1)))
out['law_pot_r2_same_cells'] = r2(yx, lx); out['n'] = len(yx)
json.dump(out, open(f'{c.RES}/04_timing.json', 'w'), indent=1); print(json.dumps(out, indent=1))
