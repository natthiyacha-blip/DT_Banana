"""sites.py - batch forcing of the two sites (daily starts, as in archive v9) and of the national cells (weekly starts)."""
import numpy as np, pandas as pd
import core as c


class Site:
    def __init__(self, name='KamphaengSaen', nd=8, SD=54, H0=8.0, step=1):
        z = np.load(f'{c.DAT}/era5_sites.npz'); self.name = name; t = z['time'].astype('datetime64[h]')
        self._s = [z[f'{name}_{k}'].astype(float) for k in ('T', 'RH', 'G')]; self._init(t, nd, SD, H0, step)

    def _init(self, t, nd, SD, H0, step):
        self.SD, self.nd = SD, nd; self.dates, self.steps = c.local_grid(t, H0, SD)
        self.starts = np.arange(1, len(self.dates) - nd, step); dd = pd.DatetimeIndex(self.dates[self.starts]); self.yr = dd.year.values; self.mon = dd.month.values
        self.dTa, self.dwa, self.dG = c.days(*self._s, self.steps)
        self.Ta, self.wa, self.G = (c.stack(a, self.starts, nd) for a in (self.dTa, self.dwa, self.dG))
        self.Tp, self.wp, self.Gp = (c.stack(a, self.starts - 1, 1) for a in (self.dTa, self.dwa, self.dG))

    def raw(self):
        rh = c.interp(self._s[1], self.steps)
        return self.G, self.Ta, c.stack(rh, self.starts, self.nd)


class National:
    """loads the 686-cell file once; cell(k) returns a Site-like object with weekly starts"""
    def __init__(self):
        z = np.load(f'{c.DAT}/era5_national.npz'); self.t = z['time'].astype('datetime64[h]'); self.lat, self.lon = z['lat'], z['lon']
        self.T, self.RH, self.G = z['T'], z['RH'], z['G']; self.n = len(self.lat)
        d = lambda la, lo: np.hypot(self.lat - la, self.lon - lo)
        self.excl = np.where((d(14.02, 99.97) < 0.3))[0]          # development cell and its neighbours
        self.confirm = np.setdiff1d(np.arange(self.n), self.excl)

    def cell(self, k, nd=8, SD=54, H0=8.0, step=7):
        s = Site.__new__(Site); s.name = f'cell{k}'; s._s = [self.T[:, k].astype(float), self.RH[:, k].astype(float), self.G[:, k].astype(float)]
        s._init(self.t, nd, SD, H0, step); return s
