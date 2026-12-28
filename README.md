# Achievable electricity savings in intermittent solar drying

Code, weather data and results for the paper *Achievable Electricity Savings in Intermittent Solar Drying: Calendar Constraints, Refrigeration Penalties and Information Limits* (N. Sujinda, T. Saengsuwan).

The study computes a numerically verified near-optimal benchmark of the electricity saving that fan scheduling can reach in a solar banana dryer without an extra drying day, explains it with a physics-based relation that has no fitted constants, and measures how much of it is lost to missing information, cautious decision rules and wrong kinetic models. It is a simulation study. No new experiment was made.

## Run
```
pip install -r requirements.txt
python data/join_parts.py      # once: rebuilds data/era5_national.npz and checks its SHA-256
python run_all.py              # all analyses and figures, several hours on 20 threads
python run_all.py quick        # figures only, from the stored results
python scripts/09_check_results.py   # compares the stored results with the values printed in the paper
```
Tested with Python 3.13 on Windows 11.

## Contents
| Path | Content |
|---|---|
| `ANALYSIS_PLAN.md` | Hypotheses, criteria and data roles written before the analyses; deviations |
| `scripts/core.py` | Compiled plant model, dynamic programme, slack relation, closed-loop controllers |
| `scripts/sites.py`, `common.py` | Batch weather; controller design quantities and sensor errors |
| `scripts/00_prepare.py` | Builds the national weather file from raw ERA5 (not needed to reproduce the paper) |
| `scripts/01_verify_core.py` | Checks against the archived simulator, enumeration and the relaxation bound |
| `scripts/02_limits.py` | Optimal saving and slack relation: two sites, six kinetic structures, 686 cells |
| `scripts/03_regimes.py` | Energy-reversal regimes over random configurations |
| `scripts/04_weather_timing.py` | Mirrored irradiance and out-of-sample regressions |
| `scripts/05_decision_accuracy.py` | Model accuracy against unsafe fan decisions |
| `scripts/06_information.py` | Information factorial, Shapley shares, controller settings |
| `scripts/07_waiting.py` | Saving if the fan may stop only on the last day(s) (exploratory) |
| `scripts/08_figures.py` | All figures |
| `scripts/09_check_results.py` | Stored results against the values printed in the paper |
| `scripts/10_optimality_multiday.py` | Post hoc: multi-day enumeration, programme without memory truncation, pruning error |
| `scripts/11_law_diagnostics.py` | Post hoc: slack diagnostics, domain of validity, both break-even energies, trees with equal inputs, leave-one-structure-out |
| `scripts/12_net_optimum.py` | Post hoc: net-electricity optimum over all completion days, memory m = 2 against 5 for random plants |
| `scripts/13_claim_limits.py` | Post hoc: savings where psi <= phi*, order and batch range of the break-even energies |
| `scripts/v9/28_external_validation.py` | Component checks with open data in `data/external/` (licences there) |
| `results/` | Output of the scripts; `results/v9/` holds inputs archived from the earlier controller study |
| `scripts/v9/` | Simulator of that study, used only for verification |

## Weather
`data/era5_sites.npz` (two sites) and `data/era5_national_part*.bin` (686 cells; split because of file-size limits) contain hourly 2-m temperature, relative humidity and surface solar irradiance for 2021-2025, derived from ERA5 (ds633.0, https://doi.org/10.5065/BH6N-5N20). Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it.

## Licence
Code: MIT (see `LICENSE`). The weather files follow the ERA5 licence.
