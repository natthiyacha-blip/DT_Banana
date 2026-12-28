# Achievable electricity savings in intermittent solar drying

Code, data and results for the paper *Achievable Electricity Savings in Intermittent Solar Drying: Calendar Constraints, Refrigeration Penalties and Information Limits* (N. Sujinda, T. Saengsuwan). Repository: https://github.com/natthiyacha-blip/DT_Banana

The study computes a numerically verified near-optimal benchmark of the electricity saving that fan scheduling can reach in a solar banana dryer without an extra drying day, explains it with a physics-based relation that has no fitted constants, and measures how much of it is lost to missing information, cautious decision rules and wrong kinetic models. It is a simulation study. No new experiment was made.

## Run
```
pip install -r requirements.txt
python run_all.py                    # all analyses and figures, several hours on 20 threads
python run_all.py quick              # figures only, from the stored results
python scripts/09_check_results.py   # compares the stored results with the values printed in the paper
```
Tested with Python 3.13 on Windows 11.

## Data
All input data are in `data/`:
| File | Content |
|---|---|
| `era5_sites.npz` | Hourly 2-m temperature (`<site>_T`, °C), relative humidity (`<site>_RH`, %) and surface solar irradiance (`<site>_G`, W m-2), 2021-2025, at the ERA5 grid points of Kamphaeng Saen (14.0 N, 100.0 E) and Chiang Rai (20.0 N, 99.75 E); `time` in hours since 1970 |
| `era5_national_part01.bin` ... `part07.bin` | `era5_national.npz` (147 MB) split into parts of 24 MB because of the GitHub file limit: the same quantities (`T`, `RH`, `G`, time x cell) for the 686 cells listed in `results/Result/national_cells.csv`. `run_all.py` joins them on the first run; `python data/join_parts.py` does it by hand and checks the SHA-256 in `era5_national.sha256` |
| `external/` | Open data of the component checks (Supplementary Note S6); sources, licences and MD5 sums in `external/README.md` |

The weather series are derived from ERA5 (ds633.0, https://doi.org/10.5065/BH6N-5N20). Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of it.

## Contents
| Path | Content |
|---|---|
| `ANALYSIS_PLAN.md` | Hypotheses, criteria and data roles written before the analyses; deviations |
| `scripts/core.py` | Compiled plant model, dynamic programme, slack relation, closed-loop controllers |
| `scripts/sites.py`, `common.py` | Batch weather; controller design quantities and sensor errors |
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
| `scripts/Script/28_external_validation.py` | Component checks with the open data in `data/external/` |
| `data/` | Input data (see Data) |
| `results/` | Output of the scripts; `results/Result/` holds inputs archived from the earlier controller study (version 9) |
| `scripts/Script/` | Simulator of that study, used only for verification |

## Licence
Code: MIT (see `LICENSE`). The weather files follow the ERA5 licence (CC BY 4.0 via ds633.0); the external data keep the licences listed in `data/external/README.md`.
