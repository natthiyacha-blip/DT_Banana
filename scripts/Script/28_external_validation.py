"""28_external_validation.py - revision R2 (December 2026): component-level checks with open data (partial support only).
No experiment of the proposed controller exists in these data; the checks concern model components only.

E1  Drying kinetics and drying-potential coordinate (Zenodo 10.5281/zenodo.22987157, CC BY 4.0; tunnel-type solar
    dryer, banana, 2 Oct 2024, three trays, 5-min mass, tray air T and RH, fan always running (PWM 77-150, never 0)).
    The two-pool model of Eq. (5)-(6) is driven by the measured tray air T and RH through the rate factor
    Phi(t) = sum kap f(T, RH) dt (Eq. 6, fan ON). MR = X/X0 as in the reference study (X from the published w0 = 76.48 %wb).
    Tests: (a) zero shot, all parameters as calibrated (kap = 1); (b) limited adaptation, kap estimated from the
    first 3 h of each tray and the rest predicted; (c) full recalibration of k1, k2, a, Ea on two trays and test on
    the third (leave-one-tray-out; all trays from one drying day, so a cross-tray, not a cross-batch check); baselines: the same two-pool model and a Page model in clock time instead of Phi.
    The evening hours of the record, when the air cooled from about 60 to 18 C with the fan running, test whether the
    drying-potential coordinate tracks the slowing of drying that clock time cannot.
E2  Chamber-temperature sub-model, Eq. (3) (Dryad 10.5061/dryad.931zcrjpz, CC0; direct solar dryer, three days of
    15-min ambient, chamber and irradiance data; fan state not labelled, no RH). Zero shot with the calibrated A, B, and
    refitted A, B (tau fixed) with leave-one-day-out testing; structure check only.
E3  Fan-OFF drying-rate ratio (Elangovan and Natarajan 2021, Food Technol. Biotechnol. 59:137-146, CC BY 4.0, red banana
    5 mm, single-slope direct dryer, natural versus forced convection at 1.5 m/s). Only the time-to-target statement is
    tabulated in the article: 'forced convection drying was 28.5% faster than natural convection drying' to the same
    moisture, at drying-air temperatures of 53 (natural) and 64 C (forced). The effective ratio and the ratio at equal
    chamber temperature (Arrhenius, Ea = 17.6-45.2 kJ/mol) are compared with the prior range 0.3-0.9 and with phi*.
Archived from the earlier controller study (equation numbers refer to it); figure code removed.
Outputs: results/Result/T30_external_kinetics.csv, T31_external_chamber.csv, T32_external_phi.csv, external_traces.csv"""
import os, sys, json, numpy as np, pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(__file__))
import twin_core as tc
R_ = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'Result'); X_ = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'external')
p = json.load(open(f'{R_}/params.json'))['params']
W0 = 76.48; X0 = W0 / (100 - W0); XE = tc.xe(p); XEND = tc.db(18.0)
H_ADAPT = 3.0

# ---------------------------------------------------------------- E1 kinetics
d = pd.read_csv(f'{X_}/zenodo22987157_banana.csv')
trays = sorted(d.series_id.unique()); S = {}
for s in trays:
    g = d[d.series_id == s].sort_values('elapsed_min')
    X = g.moisture_content_dry_basis.values; t = g.elapsed_h.values
    S[s] = dict(t=t, MR=X / X0, T=g.T_tray_C.values, RH=g.RH_tray_pct.values, inc=g.mass_increase_flag.mean(),
                hour=pd.to_datetime(g.server_timestamp).dt.hour.values)

def phi_coord(s, q, kap=1.0):
    f = tc.rate_factor(S[s]['T'], S[s]['RH'], 1.0, q, kap)
    dt = np.diff(S[s]['t'], prepend=S[s]['t'][0])
    return np.cumsum(f * dt)          # left-rectangle on the 5-min grid (first increment zero)

def mr_twopool(PHI, q):
    dd = X0 - XE
    return (XE + dd * (q['a'] * np.exp(-q['k1'] * PHI) + (1 - q['a']) * np.exp(-q['k2'] * PHI))) / X0

def metrics(obs, pred, t=None):
    e = pred - obs; out = dict(MR_RMSE=float(np.sqrt(np.mean(e ** 2))), MR_MBE=float(np.mean(e)),
                               MR_R2=float(1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2)),
                               MC_MAE_wb=float(np.mean(np.abs(tc.wb(pred * X0) - tc.wb(obs * X0)))))
    return out

def t_cross(t, mr, level):
    """first time the (5-point running-median) MR falls to level; NaN if never"""
    m = pd.Series(mr).rolling(5, center=True, min_periods=1).median().values
    i = np.where(m <= level)[0]
    return float(t[i[0]]) if len(i) else np.nan

LEV_END = XEND / X0
rows, traces = [], []
for s in trays:
    t, mr = S[s]['t'], S[s]['MR']; tr = dict(series=s, t=t, MR_obs=mr)
    # (a) zero shot
    pa = mr_twopool(phi_coord(s, p), p)
    # (b) kap from the first H_ADAPT hours
    m3 = t <= H_ADAPT
    fk = lambda k: mr_twopool(phi_coord(s, p, k[0]), p)[m3] - mr[m3]
    kap = least_squares(fk, [1.0], bounds=([0.1], [10.0])).x[0]
    pb = mr_twopool(phi_coord(s, p, kap), p)
    # baselines in clock time with the kap-equivalent first-3-h fit
    fkt = lambda k: mr_twopool(k[0] * t, p)[m3] - mr[m3]
    kt = least_squares(fkt, [1.0], bounds=([0.01], [10.0])).x[0]
    pbt = mr_twopool(kt * t, p)
    tr.update(MR_zero_shot=pa, MR_kap_adapted=pb, MR_clock_time=pbt)
    for lab, pr, tst in [('zero shot (calibrated parameters)', pa, np.ones(len(t), bool)),
                         ('kap adapted on first 3 h, Phi coordinate', pb, ~m3),
                         ('kap adapted on first 3 h, clock time', pbt, ~m3)]:
        r = dict(test=lab, series=s, n=int(tst.sum()), kap=kap if 'Phi' in lab else (kt if 'clock' in lab else 1.0), **metrics(mr[tst], pr[tst]))
        r['t_end_obs_h'] = t_cross(t, mr, LEV_END); r['t_end_pred_h'] = t_cross(t, pr, LEV_END)
        rows.append(r)
    traces.append(pd.DataFrame(tr))
# (c) leave-one-tray-out recalibration (k1, k2, a, Ea; kap = 1) - Phi coordinate versus clock time and Page(t)
def fit_pars(train, coord):
    def res(z):
        q = dict(p); q.update(k1=z[0], k2=z[1], a=z[2], Ea=z[3])
        return np.concatenate([mr_twopool(phi_coord(s, q) if coord == 'phi' else z[4] * S[s]['t'], q) - S[s]['MR'] for s in train])
    z0 = [p['k1'], p['k2'], p['a'], p['Ea']] + ([1.0] if coord == 'time' else [])
    lb = [0.01, 0.001, 0.05, 5e3] + ([0.01] if coord == 'time' else []); ub = [5, 1, 0.95, 9e4] + ([10] if coord == 'time' else [])
    return least_squares(res, z0, bounds=(lb, ub)).x
def page_fit(train):
    res = lambda z: np.concatenate([(XE + (X0 - XE) * np.exp(-z[0] * S[s]['t'] ** z[1])) / X0 - S[s]['MR'] for s in train])
    return least_squares(res, [0.2, 1.0], bounds=([1e-4, 0.2], [5, 3])).x
REC = {}
for s in trays:
    train = [x for x in trays if x != s]; t, mr = S[s]['t'], S[s]['MR']
    z = fit_pars(train, 'phi'); q = dict(p); q.update(k1=z[0], k2=z[1], a=z[2], Ea=z[3]); pc = mr_twopool(phi_coord(s, q), q)
    zt = fit_pars(train, 'time'); qt = dict(p); qt.update(k1=zt[0], k2=zt[1], a=zt[2]); pct = mr_twopool(zt[4] * t, qt)
    zp = page_fit(train); pp = (XE + (X0 - XE) * np.exp(-zp[0] * t ** zp[1])) / X0
    REC[s] = (pc, pct)
    for lab, pr, extra in [('recalibrated on other trays, Phi coordinate', pc, dict(k1=z[0], k2=z[1], a=z[2], Ea=z[3])),
                           ('recalibrated on other trays, clock time', pct, dict(k1=zt[0], k2=zt[1], a=zt[2])),
                           ('Page in clock time, other trays', pp, dict(k_page=zp[0], n_page=zp[1]))]:
        r = dict(test=lab, series=s, n=len(t), **metrics(mr, pr), **extra)
        r['t_end_obs_h'] = t_cross(t, mr, LEV_END); r['t_end_pred_h'] = t_cross(t, pr, LEV_END); rows.append(r)
# evening segment (air cooling with the fan running): drying rate versus rate factor
ev = []
for s in trays:
    t, mr, T = S[s]['t'], S[s]['MR'], S[s]['T']; PHI = phi_coord(s, p)
    for lab, m in [('air >= 45 C', T >= 45), ('air < 30 C', T < 30)]:
        if m.sum() > 6:
            ev.append(dict(series=s, segment=lab, n=int(m.sum()), mean_T=float(T[m].mean()), dPhi_dt=float(np.polyfit(t[m], PHI[m], 1)[0]),
                           dMR_dt=float(np.polyfit(t[m], mr[m], 1)[0])))
E1 = pd.DataFrame(rows); EV = pd.DataFrame(ev)
E1.to_csv(f'{R_}/T30_external_kinetics.csv', index=False); EV.to_csv(f'{R_}/T30b_external_evening.csv', index=False)
pd.concat(traces).to_csv(f'{R_}/external_traces.csv', index=False)
print(E1.round(4).to_string()); print(EV.round(4).to_string())

# ---------------------------------------------------------------- E2 chamber temperature
days = {}
for f in ['Fig_3', 'Fig_5', 'Fig_8']:
    c = pd.read_csv(f'{X_}/dryad931zcrjpz_{f}.csv'); c.columns = [x.strip() for x in c.columns]
    ch = [x for x in c.columns if x.lower().startswith('ch')]
    ta = c[[x for x in c.columns if x.lower().startswith('ambient')][0]].values.astype(float)
    G = c[[x for x in c.columns if x.lower().startswith('solar')][0]].values.astype(float)
    days[f] = dict(Ta=ta, G=G, Tch=c[ch].astype(float).mean(1).values)
def chamber(dd, A, B, tau=p['tau'], dt=0.25):
    Tss = dd['Ta'] + A + B * dd['G']; T = np.empty_like(Tss); T[0] = Tss[0]; a = 1 - np.exp(-dt / tau)
    for j in range(1, len(T)):
        T[j] = T[j - 1] + a * (Tss[j] - T[j - 1])
    return T
cr = []
for k, dd in days.items():
    z0 = chamber(dd, p['A'], p['B']); e0 = z0 - dd['Tch']
    tr_ = [x for x in days if x != k]
    zz = least_squares(lambda z: np.concatenate([chamber(days[x], z[0], z[1]) - days[x]['Tch'] for x in tr_]), [p['A'], p['B']]).x
    z1 = chamber(dd, *zz); e1 = z1 - dd['Tch']
    cr.append(dict(day=k, n=len(e0), Tch_mean=float(dd['Tch'].mean()), G_mean=float(dd['G'].mean()),
                   zero_shot_RMSE=float(np.sqrt(np.mean(e0 ** 2))), zero_shot_MBE=float(e0.mean()),
                   lodo_A=zz[0], lodo_B=zz[1], lodo_RMSE=float(np.sqrt(np.mean(e1 ** 2))), lodo_MBE=float(e1.mean()),
                   lodo_R2=float(1 - np.sum(e1 ** 2) / np.sum((dd['Tch'] - dd['Tch'].mean()) ** 2))))
E2 = pd.DataFrame(cr); E2.to_csv(f'{R_}/T31_external_chamber.csv', index=False); print(E2.round(3).to_string())

# ---------------------------------------------------------------- E3 natural/forced-convection rate ratio (proxy for phi)
T_NC, T_FC = 53.0, 64.0; arr = lambda Ea: np.exp(-Ea / tc.R_GAS * (1 / (T_NC + 273.15) - 1 / (T_FC + 273.15)))
ph = []
for interp, phi_eff in [('time to target: t_FC = (1 - 0.285) t_NC', 1 - 0.285), ('rate: r_FC = 1.285 r_NC', 1 / 1.285)]:
    for Ea in [p['Ea'], 22.56e3, 45.20e3]:
        ph.append(dict(interpretation=interp, phi_effective=phi_eff, Ea_kJ_mol=Ea / 1e3, arrhenius_NC_over_FC=float(arr(Ea)),
                       phi_equal_temperature=float(phi_eff / arr(Ea)), prior_lo=0.3, prior_hi=0.9, phi_star=0.286))
E3 = pd.DataFrame(ph); E3.to_csv(f'{R_}/T32_external_phi.csv', index=False); print(E3.round(3).to_string())

