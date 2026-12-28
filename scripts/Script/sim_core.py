"""sim_core.py – vectorised closed-loop simulator (twin as plant) for multi-day intermittent solar drying batches.
Drivers are supplied per batch as arrays of shape (N, S) with S = n_days * 54 daytime 10-min steps (08:00-16:50
local). The product is held refrigerated overnight (no drying; the chamber restarts near its quasi-steady state).

Controllers
  'CON'  continuous fan with real-time endpoint (the published RTC baseline)
  'MPC'  economic receding-horizon MPC, J = sum P_fan u dt - lam * m_d * dX + s * switches (1-h horizon, 2^6 sequences)
  simulate_dba()  day-boundary-aware MPC: fixed-margin variants (DBA-U, DBA-M), the chance-constrained CC-DBA
                  (single pessimistic projection with Bonferroni risk allocation) and a scenario-based stochastic MPC
                  benchmark (SMPC) at the same risk level.
Measurement model (optional, `meas`): per-batch bias b ~ N(0, bias_sd) plus independent reading noise N(0, noise_sd) on
the moisture estimate (%wb); controllers use the moving average of the last `smooth` readings. Endpoint rule (optional,
`end`): the batch stops when lower <= reading <= limit and reading + U_end <= limit for `consec` consecutive readings (simplified single-tray form of the published criterion, Eqs. 17-18 of the reference study);
otherwise it stops when the true moisture reaches 18 %wb. The controller model p and the plant may differ.
"""
import itertools, numpy as np
import twin_core as tc

STEPS_DAY = 54
P_FAN, P_CTRL = 30.0, 12.0                  # W (published auxiliary components)
M_FRESH, MC0, MC_END = 3.6, 73.0, 18.0       # published batch: 3.6 kg fresh, 73 %wb, 18 +- 1 %wb endpoint
MD = M_FRESH * (1 - MC0 / 100)               # dry solids (kg)
X0, XEND = tc.db(MC0), tc.db(MC_END)
WATER = MD * (X0 - XEND)                     # kg water removed to endpoint
SEQ6 = np.array(list(itertools.product([0, 1], repeat=6)), dtype=np.float32)          # exhaustive 2^6
EA_BROWN = (50e3, 80e3, 110e3)   # J/mol, span of reported non-enzymatic browning activation energies (sensitivity only)

def _expo(Tin):
    return np.stack([np.exp(-e / tc.R_GAS * (1 / (Tin + 273.15) - 1 / tc.TREF)) for e in EA_BROWN], 1) * tc.DT_H

class Meas:
    """moisture estimate seen by the controller (%wb)"""
    def __init__(self, N, meas=None, bias_wb=0.0):
        self.on = meas is not None; self.bias_wb = bias_wb; self.buf = []
        self.mdep = 0.0
        if self.on:
            self.rng = np.random.default_rng(meas.get('seed', 0)); self.noise_sd = meas['noise_sd']; self.smooth = meas.get('smooth', 6)
            self.b = self.rng.normal(0, meas['bias_sd'], N)
            self.mdep = meas.get('mdep', 0.0)   # revision: error grows linearly above 25 %wb (scale 1 + mdep at 73 %wb)
        else:
            self.smooth = 1; self.b = np.zeros(N)
    def scale(self, true_wb):
        return 1.0 + self.mdep * np.clip((true_wb - 25.0) / (MC0 - 25.0), 0.0, 1.0) if self.mdep else 1.0
    def read(self, true_wb):
        sf = self.scale(true_wb)
        r = true_wb + sf * self.b + self.bias_wb
        if self.on:
            r = r + sf * self.rng.normal(0, self.noise_sd, len(true_wb))
        self.buf.append(r); self.buf = self.buf[-self.smooth:]; return r
    def est(self):
        return np.mean(self.buf, 0)

def _pools(est_wb, p):
    return tc.pools_from_total(tc.db(np.clip(est_wb, 1, 99)), p, X0)

def _observe(Xp, plant, p, bias_wb=0.0):
    """noise-free measured total moisture (optionally biased, in %wb) -> model pools and progress variable"""
    xt = tc.total(Xp, plant)
    if bias_wb:
        xt = tc.db(np.clip(tc.wb(xt) + bias_wb, 1, 99))
    return tc.pools_from_total(xt, p, X0)

def _first_finish(X, Tin, E, FG, FT, FR, p, s0, s1, off_until=-1, kap=None):
    """project (model p) from step s0 to s1 on forecast drivers; fan OFF for j < off_until, ON afterwards.
    X: model pools (N, 2). Returns first step index at which the endpoint is reached (s1 if not reached)."""
    N = X.shape[0]; f = np.full(N, s1)
    X, Tin, E = X.copy(), Tin.copy(), E.copy()
    for j in range(s0, s1):
        u = 0.0 if j < off_until else 1.0
        if j % STEPS_DAY == 0 and j != s0:
            Tin = tc.chamber_T_ss(FT[:, j], FG[:, j], u, p); E = np.zeros(N)
        Tin, X, E, _, _ = tc.step(Tin, X, E, FT[:, j], FR[:, j], FG[:, j], u, p, MD, kap)
        hit = (tc.total(X, p) <= XEND) & (f == s1); f[hit] = j
        if (f < s1).all():
            break
    return f

def _cum_rate(X, Tin, E, FG, FT, FR, p, s0, s1, off_until=-1, kap=None):
    """revision R2: cumulative rate factor sum f dt from s0 to s1 along the candidate path (fan OFF for j < off_until,
    ON afterwards), with the chamber humidity coupled to the evaporation of the product (Eq. 4) - i.e. the drying
    potential of the candidate trajectory itself rather than of the fan-ON, product-free reference of A4'."""
    N = X.shape[0]; F = np.zeros(N)
    X, Tin, E = X.copy(), Tin.copy(), E.copy()
    for j in range(s0, s1):
        u = 0.0 if j < off_until else 1.0
        Tin, X, E, _, f = tc.step(Tin, X, E, FT[:, j], FR[:, j], FG[:, j], u, p, MD, kap)
        F = F + np.asarray(f) * tc.DT_H
    return F

def _outputs(done, steps, fan_on, switches, t_end, expo, p_ctrl):
    act_h = steps * tc.DT_H
    kwh = (P_FAN * fan_on * tc.DT_H + p_ctrl * act_h) / 1000.
    cal_days = np.where(done, np.floor(t_end / STEPS_DAY) + 1, np.nan)
    return dict(done=done, active_h=np.where(done, act_h, np.nan), cal_days=cal_days,
                kwh=np.where(done, kwh, np.nan), kwh_per_kg=np.where(done, kwh / WATER, np.nan),
                fan_frac=fan_on / np.maximum(steps, 1), switches=switches, expo=expo)

def _plant_kap(plant, kap_plant, N):
    return np.full(N, plant['kap']) if kap_plant is None else np.asarray(kap_plant, float)

def _finished(Xp, plant, reading, cnt, end):
    if end is None:
        return tc.total(Xp, plant) <= XEND, cnt
    ok = (reading + end['U_end'] <= end['limit']) & (reading >= end.get('lower', -np.inf)) & (reading <= end['limit'])
    cnt = np.where(ok, cnt + 1, 0)
    return cnt >= end['consec'], cnt

def _night(Xp, plant, act):
    """revision: overnight plant effects (mismatch tests only; the controllers never model them).
    night_redis r: moisture redistribution, the fast-pool share relaxes a fraction r towards its initial share a."""
    r = plant.get('night_redis', 0.0)
    if r and plant.get('struct') not in ('onepool',) + tc.THETA:
        tot = Xp.sum(-1); xf = Xp[:, 0] + r * (plant['a'] * tot - Xp[:, 0])
        Xn = np.stack([xf, tot - xf], -1); Xp = np.where(act[:, None], Xn, Xp)
    return Xp

def _kap_t(kp, plant, s):
    """revision: cold start after refrigerated holding - the drying rate ramps linearly from 0 to 1 over the first
    cold_start_h hours of every day after the first (plant only)."""
    cs = plant.get('cold_start_h', 0.0)
    if not cs or s < STEPS_DAY:
        return kp
    return kp * min(1.0, ((s % STEPS_DAY) + 0.5) * tc.DT_H / cs)

def _tstats(tmax, hot, Tin, act):
    tmax = np.maximum(tmax, np.where(act, Tin, -np.inf))
    hot += act[:, None] * (Tin[:, None] > np.array(T_HOT)[None, :]) * tc.DT_H
    return tmax, hot

T_HOT = (55.0, 60.0, 65.0)
DTO_HI = 6.0                 # upper prior bound of the fan-OFF temperature excess (K)   # chamber-temperature thresholds for the thermal-stress indicators (degC)

def simulate_dba(G, Ta, RHa, prev=None, p=None, plant=None, forecast='persistence', block=3, margin=12, p_ctrl=P_CTRL,
                 return_trace=False, delay_budget=None, kap_plant=None, adapt=False, meas_bias_wb=0.0, last_day_only=False,
                 cc=None, meas=None, end=None, never_off=False, diag=False):
    """Day-boundary-aware MPC family.
    Fixed-margin rule (cc=None): each morning the twin projects, with the fan ON, the step f at which the endpoint would be
    reached; the deadline is `margin` steps before 17:00 of that day. At the start of every 30-min block the fan is
    switched OFF if the twin, run with the fan OFF for the block and ON afterwards, still reaches the endpoint by the
    deadline (last_day_only: and only on the projected last day).
    cc (mode 'bound', CC-DBA): a block is switched OFF only if ONE pessimistic projection - batch multiplier
        kap_hat*exp(-qk[n]) (qk[n]: upper eps_k quantile of ln(kap_hat/kap) after n observed days), irradiance forecast x gq
        (eps_G quantile of the day-ahead persistence ratio), fan-OFF parameters at the unfavourable ends of their ranges and
        moisture estimate + U (eps_M bound) - still reaches the endpoint before 17:00 today. Bonferroni: risk <= eps_k+eps_G+eps_M.
    cc (mode 'scenario', SMPC benchmark): the block is switched OFF if at least (1 - eps) of K sampled scenarios
        (estimator error, irradiance ratio, fan-OFF parameters from their prior, moisture error) finish today.
    never_off: fan always ON (used to calibrate the estimator error of kap_hat)."""
    p = p or tc.P0; plant = plant or p
    N, S = G.shape; ND_ = S // STEPS_DAY
    if forecast == 'oracle':
        FG, FT, FR = G, Ta, RHa
    else:
        pg, pt, pr = prev
        FG = np.concatenate([pg, G[:, :-STEPS_DAY]], 1); FT = np.concatenate([pt, Ta[:, :-STEPS_DAY]], 1); FR = np.concatenate([pr, RHa[:, :-STEPS_DAY]], 1)
    kp = _plant_kap(plant, kap_plant, N); kh = np.full(N, p['kap'])
    Xp = tc.init_state(N, plant, X0); Tin = np.zeros(N); E = np.zeros(N); fan = np.ones(N); Fcum = np.zeros(N)
    done = np.zeros(N, bool); steps = np.zeros(N, int); fan_on = np.zeros(N); switches = np.zeros(N, int)
    t_end = np.full(N, np.nan); deadline = np.full(N, S - 1); trace = []; expo = np.zeros((N, len(EA_BROWN))); used = np.zeros(N)
    f = np.full(N, S); cnt = np.zeros(N, int); tmax = np.full(N, -np.inf); hot = np.zeros((N, len(T_HOT))); n_tcap = np.zeros(N)
    k0d = np.full(N, -1)   # first accepted fan-OFF decision block of the current day (tail envelope of CC-DBA-D)
    diag_rows = []
    M = Meas(N, meas, meas_bias_wb); M.read(tc.wb(tc.total(Xp, plant)))
    off_day = np.zeros((N, ND_)); kh_hist = np.full((N, ND_), np.nan); first_off = np.full(N, -1)
    kapw_first = np.full(N, np.nan); cg_first = np.full(N, np.nan); mok_first = np.ones(N, bool)
    cgrem_first = np.full(N, np.nan); cgmin_first = np.full(N, np.nan); off_step = np.full(N, -1)
    loc = cc is not None and cc.get('local', False); kloc = np.full(N, np.inf); PHI_m = np.zeros(N); F_m = np.zeros(N)
    if cc is not None:
        pw = dict(p); pw.update(phi=cc['phi_w'], dTo=cc['dTo_w'], hOff=cc['hOff_w'])
        gqv = np.reshape(np.broadcast_to(cc['gq'], (N,)), (N, 1)).astype(float)
        FGw = FG if cc.get('irr', 'daily') == 'potential' else FG * gqv
        rng = np.random.default_rng(cc.get('seed', 1))
    for s in range(S):
        act = ~done
        if not act.any():
            break
        g, ta, rh = G[:, s], Ta[:, s], RHa[:, s]; nd = s // STEPS_DAY; day_end = (nd + 1) * STEPS_DAY
        if s % STEPS_DAY == 0:
            if s > 0:
                Xp = _night(Xp, plant, act)
            Tin = tc.chamber_T_ss(ta, g, fan, plant); E = np.zeros(N); k0d[:] = -1
        est = M.est(); true_wb = tc.wb(tc.total(Xp, plant))
        Xm, PHI = _pools(est, p)
        if adapt and s % STEPS_DAY == 0 and s > 0:
            kh = np.where(Fcum > 1.0, np.clip(PHI / np.maximum(Fcum, 1e-6), 0.5, 2.0), kh)
            if loc:   # local (previous-day) rate estimate; the per-batch sensor bias cancels in the difference
                dF = Fcum - F_m
                kloc = np.where(dF > 0.5, np.clip((PHI - PHI_m) / np.maximum(dF, 1e-6), 0.3, 2.0), np.inf)
                PHI_m, F_m = PHI.copy(), Fcum.copy()
        if s % STEPS_DAY == 0:
            kh_hist[:, nd] = kh
            if cc is None:
                f = _first_finish(Xm, Tin, E, FG, FT, FR, p, s, S, kap=kh)
                dl = np.maximum(f, (f // STEPS_DAY + 1) * STEPS_DAY - margin)
                deadline = dl if s == 0 else np.where(dl < deadline, dl, np.where(deadline < s, dl, deadline))
        if never_off:
            u = np.ones(N)
        elif cc is not None and s % block == 0:
            qk = cc['qk'][min(nd, len(cc['qk']) - 1)]
            if cc.get('mode', 'bound') == 'bound':
                kq = kh * np.exp(-qk)
                if loc:
                    kq = np.minimum(kq, kloc * np.exp(-cc.get('qloc', 0.0)))
                    if cc.get('intraday', False):   # progress since this morning, once at least 1 h of rate factor has accrued
                        dF = Fcum - F_m
                        kq = np.where(dF > cc.get('dF_min', 1.0), np.minimum(kq, np.clip((PHI - PHI_m) / np.maximum(dF, 1e-6), 0.3, 2.0)), kq)
                if cc.get('irr', 'daily') == 'potential':   # revision: remaining-day drying-potential envelope (A4')
                    kb = min((s % STEPS_DAY) // block, len(cc['qD']) - 1)
                    if cc.get('qD_tail') is not None:   # joint envelope over the decisions from the first accepted OFF of the day
                        kq = kq * cc['qD_tail'][np.where(k0d >= 0, k0d, kb), kb]
                    else:
                        kq = kq * cc['qD'][kb]
                Xw, _ = _pools(est + cc['U_wb'], pw)
                f_w = _first_finish(Xw, Tin, E, FGw, FT, FR, pw, s, day_end, off_until=s + block, kap=kq)
                okoff = f_w < day_end
                if cc.get('Tmax') is not None:   # revision: chamber-temperature cap during fan-OFF blocks
                    sl = slice(s, min(s + block, S))
                    Gr = np.maximum(g, FG[:, sl].max(1)); Tr = np.maximum(ta, FT[:, sl].max(1))
                    hi = Tr + p['A'] + p['B'] * Gr + cc.get('dTo_hi', DTO_HI) * Gr / 600.
                    blk = okoff & (np.maximum(hi, Tin) > cc['Tmax'])
                    n_tcap += blk & act; okoff = okoff & ~blk
                if cc.get('irr', 'daily') == 'potential':
                    if diag:   # revision R2: candidate-specific check of A4' at every accepted fan-OFF decision
                        idx = np.where(okoff & act)[0]
                        if len(idx):
                            kqd = np.where(k0d >= 0, k0d, kb)[idx]
                            qf = cc['qD_tail'][kqd, kb] if cc.get('qD_tail') is not None else np.full(len(idx), cc['qD'][kb])
                            sub = lambda A: A[idx]
                            Fa = _cum_rate(sub(Xw), sub(Tin), sub(E), G[idx], Ta[idx], RHa[idx], pw, s, day_end, s + block, kq[idx])
                            Ff = _cum_rate(sub(Xw), sub(Tin), sub(E), FG[idx], FT[idx], FR[idx], pw, s, day_end, s + block, kq[idx])
                            fr = _first_finish(sub(Xp), sub(Tin), sub(E), G[idx], Ta[idx], RHa[idx], plant, s, day_end,
                                               off_until=s + block, kap=kp[idx])
                            diag_rows.append(np.c_[idx, np.full(len(idx), s), np.full(len(idx), kb), kqd, qf, Fa / np.maximum(Ff, 1e-9),
                                                   (fr < day_end).astype(float), est[idx], (first_off[idx] < 0).astype(float)])
                    k0d = np.where((k0d < 0) & okoff & act, kb, k0d)
            else:   # scenario-based SMPC benchmark
                cand = _first_finish(Xm, Tin, E, FG, FT, FR, p, s, day_end, off_until=s + block, kap=kh) < day_end
                okoff = np.zeros(N, bool); idx = np.where(cand & act)[0]
                if len(idx):
                    K = cc['K']; n_ = len(idx); L = day_end - s
                    ek = rng.choice(cc['kap_err'][min(nd, len(cc['kap_err']) - 1)], (n_, K))
                    cg = rng.choice(cc['cg_samples'], (n_, K)); me = rng.choice(cc['merr_samples'], (n_, K))
                    ps = dict(p); ps.update(phi=rng.uniform(*cc['phi_rng'], n_ * K), dTo=rng.uniform(*cc['dTo_rng'], n_ * K), hOff=rng.uniform(*cc['hOff_rng'], n_ * K))
                    rep = lambda a: np.repeat(a[idx], K, 0)
                    Xs, _ = _pools((est[idx][:, None] - me).ravel(), ps)
                    f_s = _first_finish(Xs, rep(Tin), rep(E), (FG[idx, s:day_end][:, None, :] * cg[..., None]).reshape(n_ * K, L),
                                        rep(FT[:, s:day_end]), rep(FR[:, s:day_end]), ps, 0, L, off_until=block, kap=(kh[idx][:, None] * np.exp(-ek)).ravel())
                    frac = (f_s.reshape(n_, K) < L).mean(1)
                    okoff[idx] = frac >= 1 - cc['eps']
            u = np.where(okoff, 0.0, 1.0)
            newoff = okoff & act & (first_off < 0)
            if newoff.any():
                first_off[newoff] = nd; kapw_first[newoff] = (kh * np.exp(-qk))[newoff]
                dsl = slice(nd * STEPS_DAY, day_end)
                cg_first[newoff] = (G[newoff, dsl].mean(1) / np.maximum(FG[newoff, dsl].mean(1), 1e-6))
                rsl = slice(s, day_end); off_step[newoff] = s
                cgrem_first[newoff] = G[newoff, rsl].sum(1) / np.maximum(FG[newoff, rsl].sum(1), 1e-6)   # remaining-day ratio (A4)
                hr = [slice(j, min(j + 6, day_end)) for j in range(s, day_end, 6)]                       # hourly ratios
                cgmin_first[newoff] = np.min(np.stack([G[newoff, h].sum(1) / np.maximum(FG[newoff, h].sum(1), 1e-6) for h in hr], 1), 1)
            onfirst = act & (first_off == nd)
            if cc.get('mode', 'bound') == 'bound':
                mok_first = np.where(onfirst, mok_first & (est + cc['U_wb'] >= true_wb), mok_first)
        elif s % block == 0:
            tail = int(min(np.max(np.where(act, deadline, s)) + 1, S))
            f_off = _first_finish(Xm, Tin, E, FG, FT, FR, p, s, tail, off_until=s + block, kap=kh)
            ok_off = f_off <= deadline
            if last_day_only:
                ok_off &= (f // STEPS_DAY) == (s // STEPS_DAY)
            if delay_budget is not None:
                f_on = _first_finish(Xm, Tin, E, FG, FT, FR, p, s, tail, kap=kh)
                extra = np.maximum(f_off - f_on, 0)
                ok_off &= (used + extra) <= delay_budget
                used = np.where(ok_off & act, used + extra, used)
            u = np.where(ok_off, 0.0, 1.0)
            newoff = ok_off & act & (first_off < 0); first_off[newoff] = nd
        else:
            u = fan
        sw = (u != fan) & act & (s % STEPS_DAY != 0)
        switches += sw; fan = u
        if s % block == 0:
            off_day[:, nd] += (act & (fan == 0))
        Tn, Xn, En, RHn, _ = tc.step(Tin, Xp, E, ta, rh, g, fan, plant, MD, _kap_t(kp, plant, s))
        Fcum = np.where(act, Fcum + tc.rate_factor(Tn, RHn, fan, p, 1.0) * tc.DT_H, Fcum)   # from sensed chamber T, RH
        Tin = np.where(act, Tn, Tin); Xp = np.where(act[:, None], Xn, Xp); E = np.where(act, En, E)
        steps += act; fan_on += act * fan; expo += act[:, None] * _expo(Tin); tmax, hot = _tstats(tmax, hot, Tin, act)
        rd = M.read(tc.wb(tc.total(Xp, plant)))
        fin, cnt = _finished(Xp, plant, rd, cnt, end); fin &= act
        t_end[fin] = s; done |= fin
        if return_trace:
            trace.append(np.c_[Tin, tc.wb(tc.total(Xp, plant)), fan, deadline, kh])
    out = _outputs(done, steps, fan_on, switches, t_end, expo, p_ctrl); out['kap_hat'] = kh; out['kh_hist'] = kh_hist
    out['tin_max'] = tmax; out['h_hot'] = hot; out['n_tcap'] = n_tcap
    fday = np.where(done, np.floor(t_end / STEPS_DAY), ND_)
    out['off_blocks'] = off_day.sum(1)
    out['off_fail_blocks'] = (off_day * (np.arange(ND_)[None, :] < fday[:, None])).sum(1)
    out['first_off_day'] = first_off; out['kapw_first'] = kapw_first; out['cg_first'] = cg_first; out['mok_first'] = mok_first
    out['cgrem_first'] = cgrem_first; out['cgmin_first'] = cgmin_first; out['first_off_step'] = off_step
    out['meas_bias'] = M.b
    if diag:
        out['diag'] = np.concatenate(diag_rows, 0) if diag_rows else np.zeros((0, 9))
        out['diag_cols'] = ['batch', 'step', 'kb', 'k0', 'qD', 'R_cand', 'cand_completes', 'est_wb', 'first_off_of_batch']
    if return_trace:
        out['trace'] = np.stack(trace, 1)
    return out

def simulate(G, Ta, RHa, ctrl='CON', p=None, plant=None, lam=660.0, sw_pen=1.0, H=6, seqs=None,
             forecast='persistence', p_ctrl=P_CTRL, dwell_min=2, return_trace=False, kap_plant=None, meas=None, end=None):
    """G, Ta, RHa: (N, S) arrays. p = model parameters used by the MPC; plant = parameters of the 'true' plant.
    lam: value of evaporated water (Wh per kg); default = latent heat 0.66 kWh/kg. Returns dict of per-batch outcomes."""
    p = p or tc.P0; plant = plant or p
    N, S = G.shape
    seqs = SEQ6 if seqs is None else seqs
    Q = len(seqs); kp = _plant_kap(plant, kap_plant, N)
    Xp = tc.init_state(N, plant, X0); Tin = np.zeros(N); E = np.zeros(N); fan = np.ones(N); dwell = np.full(N, 99)
    done = np.zeros(N, bool); steps = np.zeros(N, int); fan_on = np.zeros(N); switches = np.zeros(N, int)
    t_end = np.full(N, np.nan); expo = np.zeros((N, len(EA_BROWN))); cnt = np.zeros(N, int); tmax = np.full(N, -np.inf); hot = np.zeros((N, len(T_HOT)))
    M = Meas(N, meas); M.read(tc.wb(tc.total(Xp, plant)))
    trace = [] if return_trace else None
    for s in range(S):
        newday = (s % STEPS_DAY == 0)
        act = ~done
        if not act.any():
            break
        g, ta, rh = G[:, s], Ta[:, s], RHa[:, s]
        if newday:   # chamber starts the day close to its quasi-steady state
            if s > 0:
                Xp = _night(Xp, plant, act)
            Tin = tc.chamber_T_ss(ta, g, fan, plant); E = np.zeros(N)
        if ctrl == 'CON':
            u = np.ones(N)
        elif ctrl == 'MPC':
            hz = min(H, S - s, STEPS_DAY - (s % STEPS_DAY))
            if forecast == 'oracle':
                fg, ft, fr = G[:, s:s + hz], Ta[:, s:s + hz], RHa[:, s:s + hz]
            else:
                fg = np.repeat(g[:, None], hz, 1); ft = np.repeat(ta[:, None], hz, 1); fr = np.repeat(rh[:, None], hz, 1)
            Xm, _ = _pools(M.est(), p)
            sq = seqs[:, :hz]
            Xq = np.repeat(Xm[:, None, :], Q, 1); Tq = np.repeat(Tin[:, None], Q, 1); Eq = np.repeat(E[:, None], Q, 1)
            Wh = np.zeros((N, Q)); prevu = np.repeat(fan[:, None], Q, 1); nsw = np.zeros((N, Q))
            for j in range(hz):
                uj = sq[None, :, j]
                nsw += (uj != prevu); prevu = np.broadcast_to(uj, (N, Q))
                Tq, Xq, Eq, _, _ = tc.step(Tq, Xq, Eq, ft[:, j:j + 1], fr[:, j:j + 1], fg[:, j:j + 1], uj, p, MD)
                Wh += P_FAN * uj * tc.DT_H
            water = (tc.total(Xm, p)[:, None] - tc.total(Xq, p)) * MD
            J = Wh - lam * water + sw_pen * nsw
            u = sq[np.argmin(J, 1), 0].astype(float)
        else:
            raise ValueError(ctrl)
        if not newday:   # minimum dwell (except at the first interval of a day)
            u = np.where(dwell < dwell_min, fan, u)
        sw = (u != fan) & act & (s > 0) & ~newday
        switches += sw; dwell = np.where(sw, 0, dwell + 1); dwell = np.where(newday, 99, dwell)
        fan = u
        Tn, Xn, En, RHn, _ = tc.step(Tin, Xp, E, ta, rh, g, fan, plant, MD, _kap_t(kp, plant, s))
        Tin = np.where(act, Tn, Tin); Xp = np.where(act[:, None], Xn, Xp); E = np.where(act, En, E)
        steps += act; fan_on += act * fan; expo += act[:, None] * _expo(Tin); tmax, hot = _tstats(tmax, hot, Tin, act)
        rd = M.read(tc.wb(tc.total(Xp, plant)))
        fin, cnt = _finished(Xp, plant, rd, cnt, end); fin &= act
        t_end[fin] = s; done |= fin
        if return_trace:
            trace.append(np.c_[Tin, tc.wb(tc.total(Xp, plant)), fan, RHn])
    out = _outputs(done, steps, fan_on, switches, t_end, expo, p_ctrl); out['tin_max'] = tmax; out['h_hot'] = hot
    if return_trace:
        out['trace'] = np.stack(trace, 1)
    return out
