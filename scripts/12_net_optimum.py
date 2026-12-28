"""12_net_optimum.py - POST HOC check of the net-electricity optimum of 06_information.py (Er = 0.8 kWh per night, same random plants).
(1) A schedule that finishes one day EARLIER than CON must be credited with the refrigeration it avoids. The first version of 06 recorded the
CON day instead (one batch in 1,816 at KPS); 06 is corrected. (2) Batches in which the MPC with perfect information is cheaper than the
optimum with memory m = 2, and the difference between m = 2 and m = 5 for these plants."""
import json, os, numpy as np
import core as c
src = open(os.path.join(c.HERE, '06_information.py'), encoding='utf-8').read(); ns = {'__name__': 'info'}; exec(src[:src.index("ALL = lambda F")], ns)   # Pop, met
ER = 0.8


out = {}
for s in ('KamphaengSaen', 'ChiangRai_CRRU'):
    Q = ns['Pop'](s); PL = Q.mat(c.load(), True); oc = Q.run('CON', PL); d = oc['day'].astype(np.int64); D = c.per_day(Q.S.Ta, Q.S.wa, Q.S.G, PL, Q.kap, d, 8) / 1000
    J = D + ER * np.arange(8); k = J.argmin(1); i = np.arange(len(k)); full = dict(kwh=D[i, k], day=k, done=np.ones(len(k), bool)); r = ns['met'](full, oc); mpc = Q.run('TE', PL, ('W', 'K', 'M')); m = ns['met'](mpc, oc)
    diff = (mpc['kwh'] + ER * mpc['day']) - J.min(1)
    out[s] = dict(net_save_wh=r['net_save_wh'], net_save=r['net_save'], dryer_save=r['dryer_save'], earlier=int((k < d).sum()), later=int((k > d).sum()), n=len(k), mpc_net_save_wh=m['net_save_wh'], mpc_minus_opt_mean_wh=float(1000 * diff.mean()), mpc_below_opt=int((diff < -1e-9).sum()), mpc_day_differs=int((mpc['day'] != k).sum()))
    e = 1000 * (c.batch_oracle(Q.S.Ta, Q.S.wa, Q.S.G, PL, Q.kap, 54, 2, 0)[3][:, 0] - c.batch_oracle(Q.S.Ta, Q.S.wa, Q.S.G, PL, Q.kap, 54, 5, 0)[3][:, 0]); out[s].update(m2_worse_than_m5=int((e > 1e-6).sum()), m2_minus_m5_max_wh=float(e.max()))
json.dump(out, open(f'{c.RES}/12_net_optimum.json', 'w'), indent=1); print(json.dumps(out, indent=1))
