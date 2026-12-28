# Achievable electricity savings in intermittent solar drying

Code, weather data and results for the paper *Achievable Electricity Savings in Intermittent Solar Drying: Calendar Constraints, Refrigeration Penalties and Information Limits* (N. Sujinda, T. Saengsuwan). Repository: https://github.com/natthiyacha-blip/DT_Banana

The study computes a numerically verified near-optimal benchmark of the electricity saving that fan scheduling can reach in a solar banana dryer without an extra drying day, explains it with a physics-based relation that has no fitted constants, and measures how much of it is lost to missing information, cautious decision rules and wrong kinetic models. It is a simulation study. No new experiment was made.

## Run
```
pip install -r requirements.txt
python scripts/00_prepare.py   # once: builds data/era5_national.npz from downloaded ERA5 (see Weather)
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
| `scripts/Script/28_external_validation.py` | Component checks with open data in `data/external/` (licences there) |
| `results/` | Output of the scripts; `results/Result/` holds inputs archived from the earlier controller study (version 9) |
| `scripts/Script/` | Simulator of that study, used only for verification |

## Weather
`data/era5_sites.npz` (two sites, 0.8 MB) is included. It contains hourly 2-m temperature, relative humidity and surface solar irradiance for 2021-2025, derived from ERA5 (ds633.0, https://doi.org/10.5065/BH6N-5N20).

The national file `data/era5_national.npz` (686 cells, 147 MB) is too large for the repository and has to be rebuilt by the user:
1. Download hourly ERA5 single-level data for 2021-2025 for the window 5-21 N, 97-106 E (0.25 deg): 2-m temperature (`2t`, parameter 167) and 2-m dew point (`2d`, 168) from the analysis files `e5.oper.an.sfc`, and surface solar radiation downwards (`ssrd`, 169) from the forecast accumulations `e5.oper.fc.sfc.accumu`. The paper used the NSF NCAR copy of ds633.0 on AWS Open Data (`s3://nsf-ncar-era5`, anonymous access); the Copernicus Climate Data Store provides the same fields.
2. Store one file per variable and month as `ERA5_DIR/<var>/era5_<var>_TH_YYYYMM.nc` (variables named `2t`, `2d`, `ssrd`; coordinates `time`, `latitude`, `longitude`). `ssrd` must be the accumulation over the hour ending at the time stamp, in J m-2.
3. Set the environment variable `ERA5_DIR` and run `python scripts/00_prepare.py`. The script compares the result with the fingerprints in `data/era5_national_arrays.json` and reports whether every array is identical to the one used in the paper.

`run_all.py quick` (all figures from the stored results) and `scripts/09_check_results.py` need only the files in the repository. Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it.

## Licence
Code: MIT (see `LICENSE`). The weather files follow the ERA5 licence.
