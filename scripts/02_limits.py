"""02_limits.py - optimal electricity saving without (n = 0) and with n = 1, 2 extra days, against the slack law.
Sites: KPS 2021-2024 (development), KPS 2025, CR (daily starts); 686 national cells (weekly starts), development cell excluded."""
import json, sys, numpy as np, pandas as pd
import core as c
from sites import Site, National
q = c.load(); PF, PC = 30., 12.; PHS = PC / (PF + PC); rows, summ = [], []


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def evaluate(S, P, kap=None):
    N = len(S.starts); P = np.tile(P, (N, 1)) if P.ndim == 1 else P
    Ec, Tc, d, Eo, psi, pre, post = c.batch_oracle(S.Ta, S.wa, S.G, P, np.ones(N) if kap is None else kap, S.SD, 2, 2)
    H = S.SD * c.DT; s = (d + 1) * H - Tc; o = dict(start=S.starts, year=S.yr, month=S.mon, Ec=Ec, Tc=Tc, days=d + 1, slack=s, psi=psi, pre=pre, post=post)
    for n in range(3):
        o[f'E{n}'] = Eo[:, n]; o[f'law{n}'] = c.law(Tc, s, psi, PHS, H, n); o[f'pot{n}'] = c.law_pot(Tc, s, psi, PHS, pre, post, H, n)
    return pd.DataFrame(o)


def summary(D, **lab):
    D = D[np.isfinite(D.E0) & np.isfinite(D.E1) & np.isfinite(D.E2)]; r = dict(lab, n=len(D), con_kwh=D.Ec.mean(), con_days=D.days.mean(), Tc=D.Tc.mean(), slack=D.slack.mean(), psi=D.psi.mean())
    for n in range(3):
        y = 1 - D[f'E{n}'] / D.Ec; r[f'opt{n}'] = 100 * (1 - D[f'E{n}'].sum() / D.Ec.sum())
        for k in ['law', 'pot']:
            f = D[f'{k}{n}']; r[f'{k}{n}'] = 100 * np.sum(f * D.Ec) / D.Ec.sum(); r[f'{k}{n}_mae'] = 100 * np.mean(abs(y - f)); r[f'{k}{n}_r2'] = r2(y.values, f.values)
    r['night_wh'] = 1000 * (D.E0 - D.E1).mean()
    return r


ST = {'two-pool': 'params', 'one-pool': 'params_onepool', 'Page': 'params_page', 'Fick, constant D': 'params_fick_constD', 'Fick, D(MR)': 'params_fick_varD', 'Fick, D(MR) + shrinkage': 'params_fick_varD_shrink'}
for site in ['KamphaengSaen', 'ChiangRai_CRRU']:
    S = Site(site)
    for nm, f in ST.items():
        D = evaluate(S, c.pack(c.load(f))); D['site'] = site; D['structure'] = nm; rows.append(D)
        for per, mk in [('2021-2024', D.year <= 2024), ('2025', D.year == 2025), ('2021-2025', D.year > 0)]:
            r = summary(D[mk], site=site, structure=nm, period=per); lo, hi = c.mbb((D.Ec - D.E0)[mk].values, y=D.Ec[mk].values); r.update(opt0_lo=100 * lo, opt0_hi=100 * hi); summ.append(r)
B = pd.concat(rows); B.to_csv(f'{c.RES}/02_site_batches.csv.gz', index=False, float_format='%.6g')
T = pd.DataFrame(summ); T.to_csv(f'{c.RES}/02_site_summary.csv', index=False)
print(T[T.structure == 'two-pool'].round(3).T.to_string()); print(T[T.period == '2021-2025'][['site', 'structure', 'con_days', 'slack', 'opt0', 'law0', 'law0_mae', 'law0_r2', 'pot0', 'pot0_mae', 'pot0_r2']].round(3).to_string())
if '--sites' in sys.argv:
    sys.exit()
Z = National(); cells, pool = [], []
for k in range(Z.n):
    D = evaluate(Z.cell(k), c.pack(q)); D['cell'] = k; cells.append(summary(D, cell=k, lat=Z.lat[k], lon=Z.lon[k], confirm=bool(k in Z.confirm)))
    pool.append(D[['cell', 'start', 'year', 'month', 'Ec', 'Tc', 'days', 'slack', 'psi', 'pre', 'post', 'E0', 'E1', 'E2', 'law0', 'pot0', 'law1', 'pot1']])
    if k % 100 == 0:
        print(k, flush=True)
N = pd.DataFrame(cells); N.to_csv(f'{c.RES}/02_national_cells.csv', index=False, float_format='%.6g')
A = pd.concat(pool); A = A[A.cell.isin(Z.confirm)]; A.to_csv(f'{c.RES}/02_national_batches.csv.gz', index=False, float_format='%.5g')
C = N[N.confirm]; y = 1 - A.E0 / A.Ec; out = dict(cells=len(C), batches=len(A), not_finished=int(A.E0.isna().sum()))
ok = np.isfinite(y) & np.isfinite(A.E1)
for k in ['law', 'pot']:
    f = A[f'{k}0']; out.update({f'{k}_batch_r2': r2(y[ok].values, f[ok].values), f'{k}_batch_mae': 100 * abs(y - f)[ok].mean(), f'{k}_batch_bias': 100 * (f - y)[ok].mean(),
                                f'{k}_cell_mae': float(abs(C.opt0 - C[f'{k}0']).mean()), f'{k}_cell_r2': r2(C.opt0.values, C[f'{k}0'].values)})
    v = 1000 * (A.E0 - A.E1)[ok]; w = 1000 * ((A[f'{k}1'] - A[f'{k}0']) * A.Ec)[ok]; out.update({f'{k}_night_mae_wh': abs(v - w).mean(), f'{k}_night_wh': w.mean()})
out.update(opt_mean=C.opt0.mean(), opt_min=C.opt0.min(), opt_max=C.opt0.max(), slack_mean=C.slack.mean(), night_wh=C.night_wh.mean(), night_min=C.night_wh.min(), night_max=C.night_wh.max())
json.dump({k: float(v) for k, v in out.items()}, open(f'{c.RES}/02_national_summary.json', 'w'), indent=1); print(json.dumps({k: round(float(v), 4) for k, v in out.items()}, indent=1))
