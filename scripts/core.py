"""core.py - compiled plant model, optimal fan scheduling and closed-loop controllers.

The plant equations are those of the published twin (chamber lag, humidity rise, shared rate factor f). Every kinetic structure is
written with ONE scalar progress variable z (larger = drier):
  0 two-pool  z = Phi = int f dt      X = Xe + d [a exp(-k1 z) + (1-a) exp(-k2 z)]
  1 one-pool  z = -(X - Xe)
  2 Page      z = Phi                 MR' = exp(-k z^n)
  3 Fick slab z = theta, dtheta = f g(MR') dt
Optimal schedule: forward dynamic programme over 30-min blocks with labels (number of ON blocks, last m decisions); each label keeps
the trajectory with the greatest progress. Fan energy depends only on the number of ON steps, so progress is the only other quantity
that matters, apart from the short memory of the chamber temperature and of the evaporation rate, which the last m decisions carry.
"""
import json, os
import numpy as np
from numba import njit, prange

DT = 1 / 6.0; BLK = 3
TREF, RG = 318.15, 8.314
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); DAT = os.path.join(HERE, '..', 'data')
KEYS = ['A', 'B', 'tau', 'c0', 'c1', 'k1', 'k2', 'a', 'Ea', 'gam', 'Xe_wb', 'phi', 'dTo', 'hOff', 'kap', 'struct', 'k_op', 'n_op',
        'k_pg', 'n_pg', 'cF', 'bD', 's_shr', 'hsat', 'cold', 'X0', 'Xend', 'md', 'Pf', 'Pc']
I = {k: i for i, k in enumerate(KEYS)}; NP = len(KEYS)
iA, iB, itau, ic0, ic1, ik1, ik2, ia, iEa, igam, iXe, iphi, idTo, ihOff, ikap, ist, ikop, inop, ikpg, inpg, icF, ibD, ishr, ihs, icold, iX0, iXend, imd, iPf, iPc = range(NP)
SC = {None: 0, 'twopool': 0, 'onepool': 1, 'page': 2, 'fick': 3}


def db(m):
    return m / (100 - m)


def pack(p, M0=73.0, Mf=18.0, fresh=3.6, Pf=30.0, Pc=12.0, **kw):
    """parameter vector; Xe is stored in dry basis"""
    q = dict(p); q.update(kw); v = np.zeros(NP)
    for k in ['A', 'B', 'tau', 'c0', 'c1', 'k1', 'k2', 'a', 'Ea', 'gam', 'phi', 'dTo', 'hOff', 'kap']:
        v[I[k]] = q[k]
    v[iXe] = db(q['Xe_wb']); v[ist] = SC[q.get('struct')]
    for k in ['k_op', 'n_op', 'k_pg', 'n_pg', 'cF', 'bD', 's_shr', 'hsat']:
        v[I[k]] = q.get(k, 0.0) or 0.0
    v[icold] = q.get('cold_start_h', 0.0); v[iX0] = db(M0); v[iXend] = db(Mf); v[imd] = fresh * (1 - M0 / 100); v[iPf] = Pf; v[iPc] = Pc
    return v


def load(name='params'):
    q = json.load(open(os.path.join(RES, 'Result', name + '.json')))
    return q.get('params', q)


@njit(cache=True, fastmath=False)
def psat(T):
    return 0.61094 * np.exp(17.625 * T / (T + 243.04))


@njit(cache=True)
def hum(T, RH):
    pv = RH / 100. * psat(T)
    return 0.622 * pv / (101.325 - pv)


@njit(cache=True)
def mr_fick(th):
    s = 0.0; w = 0.0
    for n in range(6):
        l = (2 * n + 1) ** 2; c = 1.0 / l; w += c; s += c * np.exp(-l * th)
    return s / w


@njit(cache=True)
def total(z, p):
    st = p[ist]
    if st == 0:
        return p[iXe] + (p[iX0] - p[iXe]) * (p[ia] * np.exp(-p[ik1] * z) + (1 - p[ia]) * np.exp(-p[ik2] * z))
    if st == 1:
        return p[iXe] - z
    if st == 2:
        return p[iXe] + (p[iX0] - p[iXe]) * np.exp(-p[ikpg] * max(z, 0.0) ** p[inpg])
    return p[iXe] + (p[iX0] - p[iXe]) * mr_fick(max(z, 0.0))


@njit(cache=True)
def z0(p):
    return -(p[iX0] - p[iXe]) if p[ist] == 1 else 0.0


@njit(cache=True)
def z_of_total(X, p):
    """progress at which the model has total moisture X (bisection)"""
    if p[ist] == 1:
        return p[iXe] - X
    if X >= p[iX0]:
        return 0.0
    if X <= p[iXe] + 1e-9:
        return 400.0
    lo, hi = 0.0, 400.0
    for _ in range(45):
        m = 0.5 * (lo + hi)
        if total(m, p) > X:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


@njit(cache=True)
def rate(Tin, wa, E, u, p):
    """rate factor with kap = 1; returns f"""
    dw = p[ic0] + p[ic1] * E
    if u == 0:
        dw *= (1 + p[ihOff] * (1 + E / p[ihs])) if p[ihs] > 0 else (1 + p[ihOff])
    w = wa + dw; pv = w * 101.325 / (0.622 + w); RH = 100 * pv / psat(Tin)
    RH = min(max(RH, 1.0), 100.0)
    return np.exp(-p[iEa] / RG * (1 / (Tin + 273.15) - 1 / TREF)) * (1.0 if u else p[iphi]) * max(1 - p[igam] * RH / 100., 0.05)


@njit(cache=True)
def tss(Ta, G, u, p):
    return Ta + p[iA] + p[iB] * G + (0.0 if u else p[idTo] * G / 600.)


@njit(cache=True)
def step(z, Tin, E, Ta, wa, G, u, p, kap, al):
    Tin = Tin + al * (tss(Ta, G, u, p) - Tin)
    f = kap * rate(Tin, wa, E, u, p); st = p[ist]; X = total(z, p)
    if st == 0 or st == 2:
        zn = z + f * DT
    elif st == 1:
        k = p[ikop] * f * (max((p[iXe] - z) / p[iX0], 1e-3)) ** p[inop]; zn = z * np.exp(-k * DT)
    else:
        mr = mr_fick(max(z, 0.0)); g = p[icF] * np.exp(p[ibD] * (mr - 1)) / (1 - p[ishr] * (1 - mr)) ** 2; zn = z + f * g * DT
    Xn = total(zn, p)
    return zn, Tin, (X - Xn) * p[imd] / DT, f


@njit(cache=True)
def kap_s(p, kap, s, SD):
    if p[icold] > 0 and s >= SD:
        return kap * min(1.0, ((s % SD) + 0.5) * DT / p[icold])
    return kap


@njit(cache=True)
def con(Ta, wa, G, p, kap, SD, s0=0, z=np.nan, Tin=np.nan, E=0.0):
    """continuous fan from step s0; returns the finishing step (S if not finished)"""
    S = len(G); al = 1 - np.exp(-DT / p[itau])
    if np.isnan(z):
        z = z0(p)
    for s in range(s0, S):
        if s % SD == 0 and (s != s0 or np.isnan(Tin)):
            Tin = tss(Ta[s], G[s], 1, p); E = 0.0
        z, Tin, E, _ = step(z, Tin, E, Ta[s], wa[s], G[s], 1, p, kap_s(p, kap, s, SD), al)
        if total(z, p) <= p[iXend]:
            return s
    return S


@njit(cache=True)
def run_seq(Ta, wa, G, p, kap, SD, useq, s0=0, z=np.nan, Tin=np.nan, E=0.0, u_prev=1):
    """simulate a block sequence (fan ON after its end); returns finishing step, ON steps"""
    S = len(G); al = 1 - np.exp(-DT / p[itau]); on = 0
    if np.isnan(z):
        z = z0(p)
    for s in range(s0, S):
        b = (s - s0) // BLK; u = useq[b] if b < len(useq) else 1
        if s % SD == 0 and (s != s0 or np.isnan(Tin)):
            Tin = tss(Ta[s], G[s], u_prev, p); E = 0.0
        u_prev = u
        z, Tin, E, _ = step(z, Tin, E, Ta[s], wa[s], G[s], u, p, kap_s(p, kap, s, SD), al); on += u
        if total(z, p) <= p[iXend]:
            return s, on
    return S, on


@njit(cache=True)
def optimal(Ta, wa, G, p, kap, SD, m, s0, z, Tin, E, u_prev, smax, want_first):
    """cheapest completion on each calendar day. Costs are in Wh from step s0. s0 must be a block start; smax (exclusive) a day end.
    Returns best[d] (inf if infeasible) and first[d], the first decision of that schedule (want_first)."""
    nd = smax // SD; best = np.full(nd, np.inf); first = np.full(nd, -1); H_ = 1 << m; B = (smax - s0) // BLK
    al = 1 - np.exp(-DT / p[itau]); ef = p[iPf] * DT; ec = p[iPc] * DT
    Z = np.full((B + 1, H_), -np.inf); T = np.zeros((B + 1, H_)); Ev = np.zeros((B + 1, H_)); F = np.full((B + 1, H_), -1)
    Z2 = np.empty_like(Z); T2 = np.empty_like(T); E2 = np.empty_like(Ev); F2 = np.empty_like(F)
    h0 = (H_ - 1) if u_prev else 0
    Z[0, h0] = z; T[0, h0] = Tin; Ev[0, h0] = E
    for b in range(B):
        sb = s0 + b * BLK; Z2[:b + 2] = -np.inf
        d = sb // SD; alive = False
        for n in range(b + 1):
            # bound: a label can only beat the best cost of this or an earlier day if its cost so far is lower
            c0 = n * BLK * ef + b * BLK * ec
            for h in range(H_):
                if Z[n, h] == -np.inf:
                    continue
                for u in range(2):
                    zz, tt, ee = Z[n, h], T[n, h], Ev[n, h]; fin = -1
                    for j in range(BLK):
                        s = sb + j
                        if s % SD == 0 and (s != s0 or np.isnan(tt)):
                            tt = tss(Ta[s], G[s], h & 1, p); ee = 0.0
                        zz, tt, ee, _ = step(zz, tt, ee, Ta[s], wa[s], G[s], u, p, kap_s(p, kap, s, SD), al)
                        if total(zz, p) <= p[iXend]:
                            fin = j; break
                    fd = u if b == 0 else F[n, h]
                    if fin >= 0:
                        c = c0 + (fin + 1) * (ec + u * ef)
                        if c < best[d] - 1e-9 or (want_first and abs(c - best[d]) <= 1e-9 and fd > first[d]):
                            best[d] = c; first[d] = fd
                        continue
                    n2 = n + u; h2 = ((h << 1) | u) & (H_ - 1)
                    if zz > Z2[n2, h2]:
                        Z2[n2, h2] = zz; T2[n2, h2] = tt; E2[n2, h2] = ee; F2[n2, h2] = fd; alive = True
        Z, Z2 = Z2, Z; T, T2 = T2, T; Ev, E2 = E2, Ev; F, F2 = F2, F
        if not alive:
            break
    return best, first


@njit(cache=True)
def psi_slack(Ta, wa, G, p, kap, SD, s_end):
    """law inputs from the CON run only: effective OFF/ON ratio (quasi-steady OFF and ON rates at the CON evaporation rate), and the
    drying potential before and after CON completion within the CON day."""
    al = 1 - np.exp(-DT / p[itau]); z = z0(p); Tin = 0.0; E = 0.0; so = 0.0; sn = 0.0; pre = 0.0; post = 0.0
    last = (s_end // SD + 1) * SD
    for s in range(last):
        if s % SD == 0:
            Tin = tss(Ta[s], G[s], 1, p); E = 0.0
        E0 = E; z, Tin, E, f = step(z, Tin, E, Ta[s], wa[s], G[s], 1, p, kap_s(p, kap, s, SD), al)
        fon = rate(tss(Ta[s], G[s], 1, p), wa[s], E0, 1, p); fof = rate(tss(Ta[s], G[s], 0, p), wa[s], E0 * p[iphi], 0, p)
        so += fof; sn += fon
        if s <= s_end:
            pre += fon
        else:
            post += fon
    return so / sn, pre, post


@njit(parallel=True, cache=True)
def batch_oracle(TA, WA, GG, PP, KAP, SD, m, extra):
    """CON and optimal dryer electricity (kWh) for completion 0..extra days after the CON day; law inputs"""
    N = GG.shape[0]; S = GG.shape[1]
    Ec = np.full(N, np.nan); tc = np.full(N, np.nan); dc = np.full(N, -1); Eo = np.full((N, extra + 1), np.nan)
    psi = np.full(N, np.nan); pre = np.full(N, np.nan); post = np.full(N, np.nan)
    for i in prange(N):
        p = PP[i]; s = con(TA[i], WA[i], GG[i], p, KAP[i], SD)
        if s >= S:
            continue
        d = s // SD; dc[i] = d; tc[i] = (s + 1) * DT; Ec[i] = (p[iPf] + p[iPc]) * (s + 1) * DT / 1000.
        psi[i], pre[i], post[i] = psi_slack(TA[i], WA[i], GG[i], p, KAP[i], SD, s)
        smax = min((d + 1 + extra) * SD, S)
        b, _ = optimal(TA[i], WA[i], GG[i], p, KAP[i], SD, m, 0, z0(p), np.nan, 0.0, 1, smax, False)
        cur = np.inf
        for k in range(extra + 1):      # cheapest completion no later than day d + k
            if d + k < len(b):
                for q in range(d + k + 1):
                    cur = min(cur, b[q])
                Eo[i, k] = cur / 1000.
    return Ec, tc, dc, Eo, psi, pre, post


@njit(parallel=True, cache=True)
def per_day(TA, WA, GG, P, K, dc, nd):
    """optimal dryer electricity (Wh) by calendar day of completion, days 0..nd-1, up to three days after the CON day dc"""
    N = GG.shape[0]; o = np.full((N, nd), np.inf)
    for i in prange(N):
        b, _ = optimal(TA[i], WA[i], GG[i], P[i], K[i], 54, 2, 0, z0(P[i]), np.nan, 0.0, 1, min((dc[i] + 4) * 54, GG.shape[1]), False)
        o[i, :len(b)] = b
    return o


@njit(parallel=True, cache=True)
def brute(TA, WA, GG, p, KAP, SD, nb, m):
    """exhaustive enumeration of 2^nb schedules against the dynamic programme (one-day problems)"""
    N = GG.shape[0]; out = np.full((N, 2), np.nan)
    for i in prange(N):
        if con(TA[i], WA[i], GG[i], p, KAP[i], SD) >= SD:
            continue
        bst = np.inf; seq = np.ones(nb, dtype=np.int64)
        for c in range(1 << nb):
            for j in range(nb):
                seq[j] = (c >> j) & 1
            s, on = run_seq(TA[i, :SD], WA[i, :SD], GG[i, :SD], p, KAP[i], SD, seq)
            if s < SD:
                e = p[iPf] * DT * on + p[iPc] * DT * (s + 1)
                if e < bst:
                    bst = e
        b, _ = optimal(TA[i], WA[i], GG[i], p, KAP[i], SD, m, 0, z0(p), np.nan, 0.0, 1, SD, False)
        out[i, 0] = bst; out[i, 1] = b[0]
    return out


# ---------------------------------------------------------------- closed loop
# ctrl 0 CON | 1 CC rule (pessimistic one-block projection, completion today) | 2 TE-MPC (receding-horizon optimum)
@njit(cache=True)
def kap_hat(Phi, F, old):
    return min(max(Phi / max(F, 1e-6), 0.5), 2.0) if F > 1.0 else old


@njit(parallel=True, cache=True)
def closed_loop(TA, WA, GG, TP, WP, GP, PL, KAP, PM, PW, KM, SD, ctrl, noise, bias, U, qk, qD, info_w, info_k, Er, marg, ahead, m, ratecap, sensor_end, nsm):
    """TA.. (N,S) actual weather; TP.. (N,SD) weather of the day before the start. PL plant, PM controller model (nominal), PW model
    used by the CC projection (worst-case fan-OFF parameters). KM: model batch multiplier known to the controller if info_k.
    noise (N,S+1), bias (N): moisture reading errors (%wb). info_w: perfect weather; otherwise today = yesterday's weather, as are all
    later days (no look-ahead). marg: fraction by which TE-MPC scales the batch multiplier down.
    Returns finishing step, ON steps, accepted OFF blocks, OFF blocks on days without completion, switches."""
    N, S = GG.shape; out = np.full((N, 5), np.nan)
    for i in prange(N):
        pl, pm, pw = PL[i], PM[i], PW[i]; alp = 1 - np.exp(-DT / pl[itau])
        z = z0(pl); Tin = 0.0; E = 0.0; u = 1; up = 1; kh = KM[i] if info_k else 1.0; F = 0.0; kloc = np.inf; PHm = 0.0; Fm = 0.0
        buf = np.zeros(nsm); nbuf = 0; X = total(z, pl); wb_ = 100 * X / (1 + X)
        buf[0] = wb_ + bias[i] + noise[i, 0]; nbuf = 1; on = 0; off = 0; k0 = -1; sw = 0; cnt = 0; fin = S; offday = 0; offbad = 0
        Lh = (ahead + 1) * SD; fT = np.zeros(S); fW = np.zeros(S); fG = np.zeros(S)
        for s in range(S):
            d = s // SD; sd = s % SD
            est = 0.0
            for j in range(min(nbuf, nsm)):
                est += buf[j]
            est /= min(nbuf, nsm)
            if sd == 0:
                Tin = tss(TA[i, s], GG[i, s], up, pl); E = 0.0; k0 = -1
                if d > 0:
                    offbad += offday
                offday = 0
                for q in range(s, min(s + Lh, S)):
                    if info_w:
                        fT[q] = TA[i, q]; fW[q] = WA[i, q]; fG[q] = GG[i, q]
                    elif d == 0:
                        fT[q] = TP[i, q % SD]; fW[q] = WP[i, q % SD]; fG[q] = GP[i, q % SD]
                    else:
                        r = (d - 1) * SD + q % SD; fT[q] = TA[i, r]; fW[q] = WA[i, r]; fG[q] = GG[i, r]
            e_ = min(max(est, 1.0), 99.0); zm = z_of_total(e_ / (100 - e_), pm)
            # progress in units of int f dt (two-pool/Page: z itself); for the other model structures the dose table is supplied via zdose
            Phi = dose(zm, pm)
            if sd == 0 and s > 0 and not info_k:
                kh = kap_hat(Phi, F, kh); dF = F - Fm
                kloc = min(max((Phi - PHm) / max(dF, 1e-6), 0.3), 2.0) if dF > 0.5 else np.inf
                PHm = Phi; Fm = F
            if ctrl == 0:
                u = 1
            elif s % BLK == 0:
                de = (d + 1) * SD
                if ctrl == 1:
                    kb = sd // BLK; kq = kh * np.exp(-qk[min(d, len(qk) - 1)])
                    if ratecap and not info_k:
                        kq = min(kq, kloc); dF = F - Fm
                        if dF > 1.0:
                            kq = min(kq, min(max((Phi - PHm) / max(dF, 1e-6), 0.3), 2.0))
                    if not info_w:
                        kq *= qD[k0 if k0 >= 0 else kb, kb]
                    ew = min(max(est + U, 1.0), 99.0); zw = z_of_total(ew / (100 - ew), pw)
                    sq = np.zeros(1, dtype=np.int64)
                    f_, _ = run_seq(fT[:de], fW[:de], fG[:de], pw, kq, SD, sq, s, zw, Tin, E, up)
                    u = 0 if f_ < de else 1
                    if u == 0 and k0 < 0:
                        k0 = kb
                else:
                    smax = min((d + ahead + 1) * SD, S); cost, first = optimal(fT, fW, fG, pm, kh * (1 - marg), SD, m, s, zm, Tin, E, up, smax, True)
                    bj = np.inf; u = 1
                    for q in range(d, len(cost)):
                        c = cost[q] + Er * 1000 * (q - d)
                        if c < bj - 1e-9:
                            bj = c; u = first[q]
                if u == 0:
                    off += 1; offday += 1
            if sd != 0 and u != up:
                sw += 1
            up = u
            z, Tin, E, f = step(z, Tin, E, TA[i, s], WA[i, s], GG[i, s], u, pl, kap_s(pl, KAP[i], s, SD), alp)
            F += rate(Tin, WA[i, s], E, u, pm) * DT if info_k else rate_sensed(Tin, WA[i, s], E, u, pl, pm) * DT
            on += u; X = total(z, pl); wb_ = 100 * X / (1 + X); rd = wb_ + bias[i] + noise[i, s + 1]
            buf[nbuf % nsm] = rd; nbuf += 1
            if sensor_end:
                cnt = cnt + 1 if (rd + 0.65 <= 19.0 and rd >= 17.0) else 0
                done = cnt >= 2
            else:
                done = X <= pl[iXend]
            if done:
                fin = s; break
        out[i, 0] = fin; out[i, 1] = on; out[i, 2] = off; out[i, 3] = offbad; out[i, 4] = sw
    return out


@njit(cache=True)
def rate_sensed(Tin, wa, E, u, pl, pm):
    """rate factor of the controller model at the sensed chamber temperature and humidity (humidity produced by the plant)"""
    dw = pl[ic0] + pl[ic1] * E
    if u == 0:
        dw *= (1 + pl[ihOff] * (1 + E / pl[ihs])) if pl[ihs] > 0 else (1 + pl[ihOff])
    w = wa + dw; RH = min(max(100 * w * 101.325 / (0.622 + w) / psat(Tin), 1.0), 100.0)
    return np.exp(-pm[iEa] / RG * (1 / (Tin + 273.15) - 1 / TREF)) * (1.0 if u else pm[iphi]) * max(1 - pm[igam] * RH / 100., 0.05)


@njit(cache=True)
def dose(z, p):
    """int f dt (h at 45 degC, fan ON, dry air) needed to reach progress z from the fresh product"""
    st = p[ist]
    if st == 0 or st == 2:
        return z
    n = 200
    if st == 1:
        a, b = z0(p), z; h = (b - a) / n; s = 0.0
        for k in range(n):
            x = a + (k + 0.5) * h; s += h / (-x * p[ikop] * max((p[iXe] - x) / p[iX0], 1e-3) ** p[inop])
        return s
    h = z / n; s = 0.0
    for k in range(n):
        mr = mr_fick((k + 0.5) * h); s += h / (p[icF] * np.exp(p[ibD] * (mr - 1)) / (1 - p[ishr] * (1 - mr)) ** 2)
    return s


# ---------------------------------------------------------------- weather
def local_grid(time_h, H0=8.0, SD=54):
    """local dates and mid-step times (hours since the first record) for a daily window starting at H0 local time"""
    import pandas as pd
    t0 = pd.Timestamp(time_h[0].astype('datetime64[h]')); fl = t0 + pd.Timedelta(hours=7); ll = pd.Timestamp(time_h[-1].astype('datetime64[h]')) + pd.Timedelta(hours=7)
    dates = pd.date_range(fl.normalize() + pd.Timedelta(days=1), ll.normalize() - pd.Timedelta(days=1), freq='D')
    base = np.array([(d + pd.Timedelta(hours=H0) - pd.Timedelta(hours=7) - t0) / pd.Timedelta(hours=1) for d in dates])
    return dates, base[:, None] + np.arange(SD)[None, :] / 6.0 + 1 / 12.0


def interp(x, tq, off=0.0):
    t = tq - off; i = np.clip(np.floor(t).astype(int), 0, len(x) - 2); w = np.clip(t - i, 0, 1)
    return x[i] * (1 - w) + x[i + 1] * w


def days(T, RH, G, steps):
    """daytime arrays (days, SD): temperature, humidity ratio, irradiance (hour-ending means centred at hh-0.5)"""
    Ta = interp(T, steps); Rh = interp(RH, steps); g = np.clip(interp(G, steps, -0.5), 0, None)
    pv = Rh / 100 * 0.61094 * np.exp(17.625 * Ta / (Ta + 243.04))
    return Ta, 0.622 * pv / (101.325 - pv), g


def stack(A, starts, nd):
    return A[np.asarray(starts)[:, None] + np.arange(nd)[None, :]].reshape(len(starts), -1).astype(np.float64)


def law(Tc, s, psi, phs, H=0.0, n=0):
    """slack law: fractional saving available with n extra days"""
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (s + n * H) / Tc * (psi - phs) / (1 - psi); b = 1 - phs / psi
        r = np.where(psi >= 1, b, np.minimum(a, b))
    return np.where(psi > phs, r, 0.0)


def law_pot(Tc, s, psi, phs, pre, post, H=0.0, n=0):
    """potential-weighted slack law: the slack is measured by the fan-ON drying potential left after CON completion (post) relative
    to the potential of the whole CON period (pre + post over Tc + s hours). An extra day adds the mean daily potential."""
    fbar = (pre + post) / (Tc + s)
    with np.errstate(divide='ignore', invalid='ignore'):
        x = (post + n * H * fbar) / ((1 - psi) * fbar); a = (phs_x(x, phs) - (s + n * H)) / Tc; b = 1 - phs / psi
        r = np.where(psi >= 1, b, np.minimum(a, b))
    return np.where(psi > phs, np.maximum(r, 0.0), 0.0)


def phs_x(x, phs):
    return (1 - phs) * x


def mbb(x, L=14, B=2000, seed=11, y=None):
    """moving-block bootstrap interval for mean(x) or mean(x)/mean(y)"""
    rng = np.random.default_rng(seed); n = len(x); nb = int(np.ceil(n / L)); st = []
    for _ in range(B):
        i = (rng.integers(0, n - L + 1, nb)[:, None] + np.arange(L)).ravel()[:n]
        st.append(np.mean(x[i]) if y is None else np.sum(x[i]) / np.sum(y[i]))
    return np.percentile(st, [2.5, 97.5])
