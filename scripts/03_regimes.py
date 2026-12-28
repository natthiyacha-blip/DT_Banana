"""03_regimes.py - operating regimes of the policy that minimises dryer electricity only, over a Latin hypercube of nine system
parameters, against the fit-free law. Development: KPS 2021-2024; confirmation: random national cells (development cell excluded).
Regimes: I saving, no extra night; II extra nights, net saving; III extra nights, net loss (reversal); IV dryer saving <= 1 % of CON."""
import json, numpy as np, pandas as pd
from scipy.stats import qmc
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
import core as c
from sites import Site, National
RNG = dict(phi=(0.1, 1.0), Er=(0, 1.5), H=(6, 12), Pf=(10, 100), Pc=(2, 20), M0=(65, 80), Mf=(16, 20), dTo=(0, 6), hOff=(0.5, 3)); NX = 4; TOL = 0.01
q = c.load(); Z = National(); NB = 40


def regime(sav, n, net):
    return np.where(sav <= TOL, 4, np.where(n == 0, 1, np.where(net > 0, 2, 3)))


def study(n, seed, dev):
    U = qmc.scale(qmc.LatinHypercube(9, seed=seed).random(n), *np.array(list(RNG.values())).T); rng = np.random.default_rng(seed); rows = []; cache = {}
    for j in range(n):
        v = dict(zip(RNG, U[j])); H = round(v['H'] * 2) / 2; v['H'] = H; SD = int(round(H * 6))
        if dev:
            if H not in cache:
                cache[H] = Site('KamphaengSaen', nd=14, SD=SD, H0=12.5 - H / 2)
            S = cache[H]; ix = rng.choice(np.where(S.yr <= 2024)[0], NB, replace=False); cell = -1
        else:
            cell = int(rng.choice(Z.confirm)); S = Z.cell(cell, nd=14, SD=SD, H0=12.5 - H / 2); ix = rng.choice(len(S.starts), NB, replace=False)
        p = c.pack(q, M0=v['M0'], Mf=v['Mf'], Pf=v['Pf'], Pc=v['Pc'], phi=v['phi'], dTo=v['dTo'], hOff=v['hOff'])
        Ec, Tc, d, Eo, psi, pre, post = c.batch_oracle(S.Ta[ix], S.wa[ix], S.G[ix], np.tile(p, (NB, 1)), np.ones(NB), SD, 2, NX)
        ok = np.isfinite(Ec) & (d + 1 + NX <= 14); s = (d + 1) * H - Tc; phs = v['Pc'] / (v['Pc'] + v['Pf'])
        sv = 1 - Eo / Ec[:, None]; nb = np.array([int(np.argmax(a >= np.max(a) - 1e-9)) for a in np.nan_to_num(sv, nan=-9)])
        o = dict(sav=sv[np.arange(NB), nb], n=nb)
        rec = dict(cond=j, cell=cell, ok=ok, Ec=Ec, Tc=Tc, days=d + 1, slack=s, psi=psi, phs=phs, sav=o['sav'], nx=nb, sav0=sv[:, 0], sav1=sv[:, 1], net=o['sav'] * Ec - v['Er'] * nb, **{k: np.full(NB, x) for k, x in v.items()})
        rec['reg'] = regime(rec['sav'], nb, rec['net'])
        for k, L in [('law', np.stack([c.law(Tc, s, psi, phs, H, m) for m in range(NX + 1)], 1)), ('pot', np.stack([c.law_pot(Tc, s, psi, phs, pre, post, H, m) for m in range(NX + 1)], 1))]:
            L = np.nan_to_num(L); m = np.array([int(np.argmax(a >= np.max(a) - 1e-9)) for a in L]); g = L[np.arange(NB), m]
            rec.update({f'{k}_sav0': L[:, 0], f'{k}_sav1': L[:, 1], f'{k}_sav': g, f'{k}_n': m, f'{k}_reg': regime(g, m, g * Ec - v['Er'] * m)})
        rows.append(pd.DataFrame(rec))
    D = pd.concat(rows); return D[D.ok].drop(columns='ok')


dev = study(600, 1, True); con = study(2400, 2, False); dev.to_csv(f'{c.RES}/03_dev.csv.gz', index=False, float_format='%.5g'); con.to_csv(f'{c.RES}/03_confirm.csv.gz', index=False, float_format='%.5g')
r2 = lambda y, f: 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)
BA = balanced_accuracy_score; out = dict(n_dev=len(dev), n_confirm=len(con), cond_confirm=int(con.cond.nunique()), cells_confirm=int(con.cell.nunique()), shares={str(k): float((con.reg == k).mean()) for k in (1, 2, 3, 4)})
for k in ['law', 'pot']:
    out[f'{k}_bal_acc'] = BA(con.reg, con[f'{k}_reg']); out[f'{k}_acc'] = float((con.reg == con[f'{k}_reg']).mean()); out[f'{k}_confusion'] = confusion_matrix(con.reg, con[f'{k}_reg'], labels=[1, 2, 3, 4]).tolist()
    for n in (0, 1):
        out[f'{k}_sav{n}_r2'] = r2(con[f'sav{n}'], con[f'{k}_sav{n}']); out[f'{k}_sav{n}_mae_pp'] = 100 * abs(con[f'sav{n}'] - con[f'{k}_sav{n}']).mean()
thr = max(np.arange(0.02, 1.5, 0.02), key=lambda t: BA(dev.reg, np.where(dev.phi <= dev.phs, 4, np.where(dev.Er > t, 3, 2)))); out['er_threshold_dev'] = float(thr)
out['rule_phi_er_bal_acc'] = BA(con.reg, np.where(con.phi <= con.phs, 4, np.where(con.Er > thr, 3, 2))); out['rule_phi_bal_acc'] = BA(con.reg, np.where(con.phi <= con.phs, 4, 3))
X = ['phi', 'Er', 'H', 'Pf', 'Pc', 'M0', 'Mf', 'dTo', 'hOff']; m = HistGradientBoostingClassifier(random_state=0).fit(dev[X], dev.reg); out['ml_raw_parameters_bal_acc'] = BA(con.reg, m.predict(con[X]))
X2 = X + ['Tc', 'slack']; m = HistGradientBoostingClassifier(random_state=0).fit(dev[X2], dev.reg); out['ml_with_con_run_bal_acc'] = BA(con.reg, m.predict(con[X2]))
rng = np.random.default_rng(5); cd = con.cond.unique(); g = {k: v for k, v in con.groupby('cond')}; bs = []
for _ in range(300):
    b = pd.concat([g[k] for k in rng.choice(cd, len(cd))]); bs.append([BA(b.reg, b.law_reg), BA(b.reg, b.pot_reg)])
out['law_bal_acc_ci'] = np.percentile(np.array(bs)[:, 0], [2.5, 97.5]).tolist(); out['pot_bal_acc_ci'] = np.percentile(np.array(bs)[:, 1], [2.5, 97.5]).tolist()
json.dump(out, open(f'{c.RES}/03_regimes.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
