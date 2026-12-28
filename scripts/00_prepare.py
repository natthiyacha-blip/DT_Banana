"""00_prepare.py - ERA5 series (2 m temperature, relative humidity, irradiance) of the 686 national cells, 2021-2025.
Needs the raw monthly NetCDF files (DT_BANANA_DIR). The cell list is that of the earlier screening (results/v9/national_cells.csv)."""
import glob, os, sys, numpy as np, pandas as pd, xarray as xr
import core as c
BASE = os.environ.get('DT_BANANA_DIR', r'D:\DT_Banana'); SUBD = 'ERA5_SingleLevels_Hourly_2021_2025'
ROOT = os.path.join(BASE, SUBD + '-20261016T062349Z-1-001', SUBD)
N = pd.read_csv(f'{c.RES}/v9/national_cells.csv')[['cell', 'lat', 'lon']].drop_duplicates('cell').sort_values('cell')
out = {}
for v in ['2t', '2d', 'ssrd']:
    fs = sorted(glob.glob(f'{ROOT}/{v}/era5_{v}_TH_*.nc')); assert len(fs) == 60, (v, len(fs))
    A, t = [], []
    for f in fs:
        with xr.open_dataset(f) as d:
            la, lo = d.latitude.values, d.longitude.values
            i = np.abs(la[None, :] - N.lat.values[:, None]).argmin(1); j = np.abs(lo[None, :] - N.lon.values[:, None]).argmin(1)
            assert np.abs(la[i] - N.lat.values).max() < 0.01 and np.abs(lo[j] - N.lon.values).max() < 0.01
            A.append(d[v].values[:, i, j].astype(np.float32)); t.append(d.time.values)
    out[v] = np.concatenate(A); tt = np.concatenate(t); print(v, out[v].shape, tt[0], tt[-1], flush=True)
assert (np.diff(tt) == np.timedelta64(1, 'h')).all()
T = out['2t'] - 273.15; Td = out['2d'] - 273.15; es = lambda x: np.exp(17.625 * x / (243.04 + x))
RH = np.clip(100 * es(Td) / es(T), 1, 100); G = np.clip(out['ssrd'] / 3600., 0, None)
assert np.isfinite(T).all() and np.isfinite(RH).all() and np.isfinite(G).all()
np.savez_compressed(f'{c.DAT}/era5_national.npz', time=tt.astype('datetime64[h]').astype(np.int64), lat=N.lat.values, lon=N.lon.values,
                    cell=N.cell.values, T=np.round(T, 2).astype(np.float32), RH=np.round(RH, 1).astype(np.float32), G=np.round(G, 1).astype(np.float32))
print('size MB', os.path.getsize(f'{c.DAT}/era5_national.npz') / 1e6)
