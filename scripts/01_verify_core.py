"""01_verify_core.py - the compiled model against the archived v9 simulator, and evidence that the dynamic programme is optimal.
KPS batch starts 2021-2024 (development) unless stated."""
import json, sys, os, time, numpy as np, pandas as pd
import core as c
from sites import Site
sys.path.insert(0, os.path.join(c.HERE, 'Script')); import sim_core as sc, twin_core as tc
S = Site('KamphaengSaen'); out = {}; dev = S.yr <= 2024
# (1) CON against the archived simulator, all structures
G, T, RH = S.raw(); one = np.ones(len(S.starts))
for nm in ['params', 'params_onepool', 'params_page', 'params_fick_constD', 'params_fick_varD', 'params_fick_varD_shrink']:
    q = c.load(nm); o = sc.simulate(G, T, RH, 'CON', p=c.load(), plant=q)
    P = np.tile(c.pack(q), (len(one), 1)); Ec, tcn, *_ = c.batch_oracle(S.Ta, S.wa, S.G, P, one, 54, 1, 0)
    d = np.nanmax(np.abs(Ec - o['kwh'])); out[f'con_maxdiff_kwh_{nm}'] = float(d); print(nm, 'max |dE| kWh', d, 'mean', np.nanmean(Ec))
p = c.pack(c.load()); ix = np.where(dev)[0]; P = np.tile(p, (len(ix), 1)); k1 = np.ones(len(ix))
# (2) memory of the dynamic programme
E = {}
for m in [1, 2, 3, 4, 5]:
    t = time.time(); r = c.batch_oracle(S.Ta[ix], S.wa[ix], S.G[ix], P, k1, 54, m, 0); E[m] = r[3][:, 0]
    out[f'dp_mean_saving_m{m}'] = float(100 * (1 - E[m].sum() / r[0].sum())); print('m', m, out[f'dp_mean_saving_m{m}'], round(time.time() - t, 1), 's')
for m in [1, 2, 3, 4]:
    out[f'dp_max_diff_m{m}_vs_5_wh'] = float(1000 * np.max(np.abs(E[m] - E[5]))); out[f'dp_share_differs_m{m}'] = float(np.mean(np.abs(E[m] - E[5]) > 1e-9))
# (3) exhaustive enumeration: one-day problems from partly dried product (30 %wb), all 2^18 schedules
pb = c.pack(c.load(), M0=30.0, fresh=3.6 * 27 / 70); j = ix[::7][:200]
for m in [2, 3]:
    b = c.brute(S.Ta[j], S.wa[j], S.G[j], pb, np.ones(len(j)), 54, 18, m); ok = np.isfinite(b[:, 0])
    out[f'brute_n_m{m}'] = int(ok.sum()); out[f'brute_max_excess_wh_m{m}'] = float(np.max(b[ok, 1] - b[ok, 0])); out[f'brute_exact_share_m{m}'] = float(np.mean(b[ok, 1] - b[ok, 0] < 1e-6))
# (4) numerical lower bound: labels are pruned by progress; with m = 5 the chamber states of pruned and kept trajectories differ by
# less than 6 K * exp(-5 * 0.5 / 0.25) = 3e-4 K, i.e. less than 2e-4 h of drying dose in total. Lowering the required dose by 1e-3 h
# therefore gives an electricity that no schedule can undercut.
Pr = P.copy(); zend = c.z_of_total(p[c.iXend], p); Pr[:, c.iXend] = c.total(zend - 1e-3, p)
LB = c.batch_oracle(S.Ta[ix], S.wa[ix], S.G[ix], Pr, k1, 54, 5, 0)[3][:, 0]
out['required_dose_h'] = float(zend); out['gap_pp_of_con'] = float(100 * (E[2].sum() - LB.sum()) / r[0].sum()); out['gap_max_wh'] = float(1000 * np.max(E[2] - LB))
# (5) closed-loop CC rule against the archived CC-DBA-D results (realistic plant, sensor endpoint)
from common import cc_design, sensor_noise, loop
D = cc_design('KamphaengSaen', 0.05); kp = np.exp(np.random.default_rng(2025).normal(0, D['sig'], len(S.starts))); nz, bs = sensor_noise(D, len(kp), S.Ta.shape[1], 77)
PA = np.tile(p, (len(kp), 1)); a = dict(S=S, PL=PA, PM=PA, KAP=kp, noise=nz, bias=bs, D=D, sensor_end=True)
c0 = loop(ctrl='CON', **a); c1 = loop(ctrl='CC', **a); out['cc_d_saving_pct'] = float(100 * (1 - c1['kwh'].mean() / c0['kwh'].mean())); out['cc_d_extra_pct'] = float(100 * np.mean(c1['day'] > c0['day']))
T14 = pd.read_csv(f'{c.RES}/Result/T14_trajectory_cc.csv'); print(T14.columns.tolist()); print(T14.head(8).to_string())
json.dump(out, open(f'{c.RES}/01_verify_core.json', 'w'), indent=1); print(json.dumps(out, indent=1))
