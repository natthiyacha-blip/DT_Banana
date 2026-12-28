"""common.py - controller design quantities (archive v9, 2021-2024 only), sensor noise and a wrapper of the closed loop."""
import json, numpy as np
from scipy.stats import norm
import core as c
PHI, DTO, HOF = (0.3, 0.9), (0.0, 6.0), (0.5, 3.0)
_D = json.load(open(f'{c.RES}/Result/cc_design.json')); _P = json.load(open(f'{c.RES}/Result/cc_design_potential.json'))


def cc_design(site, eps):
    e = str(eps)
    if e in _D['qk']:
        qk, U = _D['qk'][e], _D['U'][e]
    else:
        qk = [float(np.quantile(a, 1 - eps / 3)) for a in _D['kap_err']]
        U = float(_D['sigma_b'] * norm.ppf(1 - eps / 6) + _D['sigma_e'] / np.sqrt(_D['smooth']) * norm.ppf(1 - eps / (6 * 18)))
    return dict(qk=np.array(qk, float), U=float(U), qD=np.array(_P['sites'][site]['qD_tail'][e], float), sig=_D['sigma_lnkap'], sb=_D['sigma_b'], se=_D['sigma_e'])


def sensor_noise(D, N, S, seed, scale=1.0):
    rng = np.random.default_rng(seed); b = rng.normal(0, D['sb'] * scale, N)
    return np.stack([rng.normal(0, D['se'] * scale, N) for _ in range(S + 1)], 1), b


def loop(S, ctrl, PL, PM, KAP, D, noise=None, bias=None, info_w=False, info_k=False, Er=0.0, marg=0.0, ahead=3, m=2, sensor_end=False, ratecap=True, PW=None):
    """noise None = perfect moisture measurement. With info_k the caller passes PM with the true fan-OFF parameters."""
    N, L = S.G.shape; perfect = noise is None
    nz = np.zeros((N, L + 1)) if perfect else noise; bs = np.zeros(N) if perfect else bias
    if PW is None:
        PW = PM.copy()
        if not info_k:
            PW[:, c.iphi], PW[:, c.idTo], PW[:, c.ihOff] = PHI[0], DTO[0], HOF[1]
    qk = np.zeros(1) if info_k else D['qk']
    o = c.closed_loop(S.Ta, S.wa, S.G, S.Tp, S.wp, S.Gp, PL, KAP, PM, PW, KAP, S.SD, {'CON': 0, 'CC': 1, 'TE': 2}[ctrl], nz, bs, 0.0 if perfect else D['U'],
                      qk, D['qD'], info_w, info_k, Er, marg, ahead, m, ratecap, sensor_end, 1 if perfect else 6)
    fin = o[:, 0]; done = fin < L; steps = np.minimum(fin + 1, L)
    return dict(done=done, day=np.where(done, fin // S.SD, S.nd), kwh=(PL[:, c.iPf] * o[:, 1] + PL[:, c.iPc] * steps) * c.DT / 1000., off=o[:, 2], offbad=o[:, 3], sw=o[:, 4], hours=steps * c.DT)
