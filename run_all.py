"""run_all.py - reproduces every result and figure.
py run_all.py            scripts 01-13 (about 3-4 h on 20 threads; 05 and 06 take most of it)
py run_all.py quick      08_figures only, from the stored results
00_prepare.py is needed only to rebuild the weather files from the original ERA5 downloads."""
import glob, os, subprocess, sys
R = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(R, 'data')
if not os.path.exists(os.path.join(D, 'era5_national.npz')) and sys.argv[1:] != ['quick']:
    if glob.glob(os.path.join(D, 'era5_national_part*.bin')):
        subprocess.run([sys.executable, os.path.join(D, 'join_parts.py')], check=True)
    else:
        sys.exit('data/era5_national.npz is missing: download ERA5 and run scripts/00_prepare.py first (README, section Weather).')
S = ['08_figures.py'] if sys.argv[1:] == ['quick'] else ['01_verify_core.py', '02_limits.py', '03_regimes.py', '04_weather_timing.py', '05_decision_accuracy.py', '06_information.py', '07_waiting.py', '10_optimality_multiday.py', '11_law_diagnostics.py', '12_net_optimum.py', '13_claim_limits.py', 'Script/28_external_validation.py', '08_figures.py', '09_check_results.py']
for s in S:
    print('==', s, flush=True); subprocess.run([sys.executable, '-W', 'ignore', s], cwd=os.path.join(R, 'scripts'), check=True)
