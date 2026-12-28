"""13_claim_limits.py - post hoc checks of three statements in the paper, from the stored batch results (a few seconds, no simulation).
(a) saving where psi <= phi*, (b) order of the break-even energies and of successive marginal values, (c) their range over single batches."""
import json, os
import pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + os.sep
c = pd.read_csv(R + '03_confirm.csv.gz'); q = c[c.psi <= c.phs]
out = {'psi_below_phs': dict(n=len(q), mean_sav0_pp=100 * q.sav0.mean(), n_above_1pct=int((q.sav0 > .01).sum()), share_above_1pct=100 * (q.sav0 > .01).mean())}
d = pd.read_csv(R + '02_national_batches.csv.gz'); W = 1000
m1, m2, c1, c2 = (W * (d.E0 - d.E1)).round(3), (W * (d.E1 - d.E2)).round(3), (W * (d.Ec - d.E1)).round(3), (W * (d.Ec - d.E2) / 2).round(3)
# stored energies are rounded to 1 Wh, so a second difference below 2 Wh can be a rounding effect
out['order'] = dict(n=len(d), second_above_first=int((m2 > m1).sum()), second_above_first_beyond_rounding=int((m2 > m1 + 2).sum()), largest_excess_wh=float((m2 - m1).max()), marginal_above_con_relative=int((m1 > c1).sum()))
out['batch_range_wh'] = {k: [float(x.min()), float(x.max())] for k, x in (('marg1', m1), ('marg2', m2), ('con1', c1), ('con2', c2))}
s = pd.read_csv(R + '02_site_batches.csv.gz'); s = s[s.structure == 'two-pool']
out['sites_max_wh'] = {k: float((W * (g.Ec - g.E1)).max().round(3)) for k, g in s.groupby('site')}
json.dump(out, open(R + '13_claim_limits.json', 'w'), indent=1); print(json.dumps(out, indent=1))
