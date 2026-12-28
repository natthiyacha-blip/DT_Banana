"""era5_national.npz (147 MB) exceeds the GitHub file limits, so it is stored in parts.
py join_parts.py          rebuilds era5_national.npz from era5_national_part*.bin and checks its SHA-256
py join_parts.py split    makes the parts (24 MB each)"""
import glob, hashlib, os, sys
H = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(H, 'era5_national.npz'); N = 24 * 10**6
if sys.argv[1:] == ['split']:
    b = open(F, 'rb').read()
    for i in range(0, len(b), N):
        open(os.path.join(H, f'era5_national_part{i // N + 1:02d}.bin'), 'wb').write(b[i:i + N])
    open(os.path.join(H, 'era5_national.sha256'), 'w').write(hashlib.sha256(b).hexdigest())
else:
    b = b''.join(open(f, 'rb').read() for f in sorted(glob.glob(os.path.join(H, 'era5_national_part*.bin'))))
    assert hashlib.sha256(b).hexdigest() == open(os.path.join(H, 'era5_national.sha256')).read().strip(), 'checksum mismatch'
    open(F, 'wb').write(b)
print('done')
