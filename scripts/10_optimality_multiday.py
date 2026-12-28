"""10_optimality_multiday.py - POST HOC checks of the dynamic programme on complete multi-day batches (added after review of the draft).
(a) exhaustive enumeration of multi-day problems: 2-day batches in 1-h blocks and 3-day batches in 1.5-h blocks (2^18 schedules each);
(b) a second programme that does not truncate the memory: per number of ON blocks it keeps every state that is not dominated in
    progress (higher), chamber temperature (higher) and evaporation rate (lower), up to CAP states; full 30-min problems;
(c) the pruning rule itself: pairs of trajectories with the same number of ON blocks and the same last m decisions, adjacent in
    progress, continued with the same decisions. By how much can the one that was behind (pruned) overtake the one that was kept?"""
import json, os, types, numpy as np
from numba import njit, prange
import core as c
from sites import Site
SRC = open(os.path.join(c.HERE, 'core.py'), encoding='utf-8').read()


def core_with_block(blk):
    """copy of core.py with another decision interval (compiled without the file cache)"""
    m = types.ModuleType(f'core_b{blk}'); m.__file__ = os.path.join(c.HERE, 'core.py')
    exec(compile(SRC.replace('BLK = 3', f'BLK = {blk}').replace('cache=True', 'cache=False'), m.__name__, 'exec'), m.__dict__); return m


S = Site('KamphaengSaen'); dev = np.where(S.yr <= 2024)[0]; out = {}; q = c.load(); SD = 54
# (a) ---------------------------------------------------------------------------------------------------------------
P0 = c.pack(q); Ec, tc, dc, *_ = c.batch_oracle(S.Ta, S.wa, S.G, np.tile(P0, (len(S.starts), 1)), np.ones(len(S.starts)), SD, 1, 0)
def enum(mod, pk, D, blk, days, ms):
    nb = D // blk
    @njit(parallel=True)
    def go(TA, WA, GG, p, m):
        N = GG.shape[0]; o = np.full((N, 2), np.nan)
        for i in prange(N):
            b, _ = mod.optimal(TA[i], WA[i], GG[i], p, 1.0, SD, m, 0, mod.z0(p), np.nan, 0.0, 1, D, False); best = np.inf; sq = np.ones(nb, dtype=np.int64)
            for k in range(1 << nb):
                for j in range(nb):
                    sq[j] = (k >> j) & 1
                s, on = mod.run_seq(TA[i, :D], WA[i, :D], GG[i, :D], p, 1.0, SD, sq)
                if s < D:
                    best = min(best, p[mod.iPf] * mod.DT * on + p[mod.iPc] * mod.DT * (s + 1))
            o[i, 0] = best; o[i, 1] = b.min()
        return o
    r = {}
    for m in ms:
        e = go(S.Ta[pk], S.wa[pk], S.G[pk], P, m); ok = np.isfinite(e[:, 0]); x = e[ok, 1] - e[ok, 0]
        r[f'm{m}'] = dict(n=int(ok.sum()), exact=float(np.mean(x < 1e-6)), max_excess_wh=float(x.max()), mean_excess_wh=float(x.mean()), mean_opt_wh=float(e[ok, 0].mean()))
    return r
# three-day batches of the reference product, 1.5-h blocks
M9 = core_with_block(9); P = P0; pk = np.array([i for i in dev if dc[i] == 2])[::5][:200]; out['enum_3day_1.5h'] = enum(M9, pk, 162, 9, 3, (1, 2)); print(out, flush=True)
# two-day batches (partly dried product, 50 %wb), 1-h blocks
M6 = core_with_block(6); P = c.pack(q, M0=50.0, fresh=3.6 * 27 / 50); d2 = c.batch_oracle(S.Ta, S.wa, S.G, np.tile(P, (len(S.starts), 1)), np.ones(len(S.starts)), SD, 1, 0)[2]
pk = np.array([i for i in dev if d2[i] == 1])[::5][:200]; out['enum_2day_1h'] = enum(M6, pk, 108, 6, 2, (1, 2)); print(out['enum_2day_1h'], flush=True)


# (b) ---------------------------------------------------------------------------------------------------------------
@njit(parallel=True)
def pareto(TA, WA, GG, p, DC, CAP):
    N = GG.shape[0]; o = np.full((N, 3), np.nan); al = 1 - np.exp(-c.DT / p[c.itau]); ef = p[c.iPf] * c.DT; ec = p[c.iPc] * c.DT
    for i in prange(N):
        D = (DC[i] + 1) * SD; B = D // 3; best = np.inf; over = 0; mx = 1
        A = np.zeros((B + 2, CAP, 4)); n_ = np.zeros(B + 2, dtype=np.int64); A[0, 0] = np.array([c.z0(p), np.nan, 0.0, 1.0]); n_[0] = 1
        tmp = np.zeros((2 * CAP, 4))
        for b in range(B):
            A2 = np.zeros((B + 2, CAP, 4)); m_ = np.zeros(B + 2, dtype=np.int64)
            for n in range(b + 2):                     # target label n: from n (OFF) and n-1 (ON)
                k = 0
                for u in range(2):
                    src = n - u
                    if src < 0 or src > b:
                        continue
                    for a in range(n_[src]):
                        z, T, E, up = A[src, a, 0], A[src, a, 1], A[src, a, 2], A[src, a, 3]; fin = -1
                        for j in range(3):
                            s = 3 * b + j
                            if s % SD == 0:
                                T = c.tss(TA[i, s], GG[i, s], 1 if up > .5 else 0, p); E = 0.0
                            z, T, E, _ = c.step(z, T, E, TA[i, s], WA[i, s], GG[i, s], u, p, 1.0, al)
                            if c.total(z, p) <= p[c.iXend]:
                                fin = j; break
                        if fin >= 0:
                            best = min(best, 3 * (src * ef + b * ec) + (fin + 1) * (ec + u * ef)); continue
                        tmp[k, 0] = z; tmp[k, 1] = T; tmp[k, 2] = E; tmp[k, 3] = u; k += 1
                if k == 0:
                    continue
                od = np.argsort(-tmp[:k, 0]); g = 0
                for x in od:
                    dom = False
                    for y in range(g):                 # kept states have at least this progress
                        if A2[n, y, 1] >= tmp[x, 1] and A2[n, y, 2] <= tmp[x, 2] and (A2[n, y, 3] == tmp[x, 3] or (s + 1) % SD != 0):
                            dom = True; break
                    if dom:
                        continue
                    if g == CAP:
                        over += 1; break
                    A2[n, g] = tmp[x]; g += 1
                m_[n] = g; mx = max(mx, g)
            A = A2; n_ = m_
        o[i, 0] = best; o[i, 1] = over; o[i, 2] = mx
    return o


ix = dev[::4]; r = pareto(S.Ta[ix], S.wa[ix], S.G[ix], P0, dc[ix], 300); Eo = 1000 * c.batch_oracle(S.Ta[ix], S.wa[ix], S.G[ix], np.tile(P0, (len(ix), 1)), np.ones(len(ix)), SD, 2, 0)[3][:, 0]; x = Eo - r[:, 0]
out['pareto'] = dict(n=len(ix), max_excess_wh=float(x.max()), min_excess_wh=float(x.min()), exact=float(np.mean(abs(x) < 1e-6)), largest_front=int(r[:, 2].max()), batches_with_capped_labels=int((r[:, 1] > 0).sum())); print(out['pareto'], flush=True)


# (c) ---------------------------------------------------------------------------------------------------------------
@njit(parallel=True)
def overtake(TA, WA, GG, p, DC, m, K, seed):
    """largest later lead (h of dose) of a trajectory that was behind at the pruning time"""
    N = GG.shape[0]; o = np.zeros((N, 2)); al = 1 - np.exp(-c.DT / p[c.itau]); zend = c.z_of_total(p[c.iXend], p)
    for i in prange(N):
        np.random.seed(seed + i); D = (DC[i] + 1) * SD; B = D // 3; cnt = 0; w = 0.0
        for rep in range(40):
            b0 = np.random.randint(m + 2, B - 2); non = np.random.randint(1, b0 - m); tail = np.random.randint(0, 2, m); fut = np.random.randint(0, 2, B); st = np.zeros((K, 3))
            for k in range(K):
                sq = np.zeros(b0, dtype=np.int64); sq[:non] = 1; h = sq[:b0 - m].copy(); np.random.shuffle(h); sq[:b0 - m] = h; sq[b0 - m:] = tail
                z, T, E, up = c.z0(p), 0.0, 0.0, 1
                for s in range(3 * b0):
                    u = sq[s // 3]
                    if s % SD == 0:
                        T = c.tss(TA[i, s], GG[i, s], up, p); E = 0.0
                    up = u; z, T, E, _ = c.step(z, T, E, TA[i, s], WA[i, s], GG[i, s], u, p, 1.0, al)
                st[k] = np.array([z, T, E])
            od = np.argsort(-st[:, 0])
            for y in range(K - 1):
                a = st[od[y]].copy(); d = st[od[y + 1]].copy()
                if a[0] >= zend:
                    continue
                up = tail[m - 1]; cnt += 1
                for s in range(3 * b0, D):
                    u = fut[s // 3]
                    if s % SD == 0:
                        a[1] = d[1] = c.tss(TA[i, s], GG[i, s], up, p); a[2] = d[2] = 0.0
                    up = u
                    a[0], a[1], a[2], _ = c.step(a[0], a[1], a[2], TA[i, s], WA[i, s], GG[i, s], u, p, 1.0, al); d[0], d[1], d[2], _ = c.step(d[0], d[1], d[2], TA[i, s], WA[i, s], GG[i, s], u, p, 1.0, al)
                    w = max(w, d[0] - a[0])
                    if a[0] > zend:
                        break
        o[i, 0] = w; o[i, 1] = cnt
    return o


for m in (2, 5):
    r = overtake(S.Ta[ix], S.wa[ix], S.G[ix], P0, dc[ix], m, 60, 100); B = int((dc[ix].max() + 1) * 18)
    out[f'overtake_m{m}'] = dict(pairs=int(r[:, 1].sum()), max_lead_h=float(r[:, 0].max()), blocks_max=B, accumulated_bound_h=float(r[:, 0].max() * B)); print(m, out[f'overtake_m{m}'], flush=True)
json.dump(out, open(f'{c.RES}/10_optimality_multiday.json', 'w'), indent=1)
