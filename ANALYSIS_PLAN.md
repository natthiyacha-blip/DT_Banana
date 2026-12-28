# Analysis plan (written 20 December 2026, before any of the analyses below were run)

Question: what limits the electricity saving of fan scheduling in solar drying when drying stops every evening?

## What has already been seen
The rejected controller paper (archive v9) reported, for Kamphaeng Saen (KPS) and Chiang Rai (CR), 2021-2025, the savings and
extra days of CON, economic MPC, DBA-U/M, SMPC, CC-DBA and CC-DBA-D, and a screening of 686 ERA5 cells with CON, economic MPC
and DBA/CC-DBA. **2025 is therefore not an untouched year**, and the 686 cells are not untouched weather. None of the quantities
below (optimal benchmark, slack law, regime map, decision-error metrics, mirrored weather) had been computed for any site.

## Data roles
- Development: KPS, batch starts 2021-2024. Code, law and metrics may be debugged here.
- Confirmation: KPS 2025 (previously seen weather), CR, and the remaining national ERA5 cells (weekly starts).
- No constant of the law is fitted. If any definition is changed after looking at confirmation results, it is listed under
  "Deviations" at the end of this file.

## T1/T3 Optimal benchmark
Minimise dryer electricity over 30-min fan blocks with perfect knowledge of weather, kinetics and moisture, subject to completion
no later than the calendar day of CON. Dynamic programme over (block, number of ON blocks, last m decisions), keeping the label
with the greatest drying progress. Optimality evidence: (a) m = 1-4, (b) exhaustive enumeration of one-day problems,
(c) a certified lower bound on electricity from a relaxation. It is called "optimal" only to the extent of the reported gap.

## Slack law (derived, not fitted)
P = Pf + Pc, phi* = Pc/P, psi = effective fan-OFF/fan-ON rate ratio, Tc = active hours of CON, s = hours from CON completion to
17:00, H = operating hours per day, n = extra days:
  S(n) = min{ (s + nH)/Tc * (psi - phi*)/(1 - psi), 1 - phi*/psi } if psi > phi*, else 0.
**H1** supported if, on confirmation cells, the cell-mean MAE is <= 2 percentage points and batch-level R2 >= 0.7.

## T4 Energy-reversal regimes
Latin hypercube over phi 0.1-1.0, Er 0-1.5 kWh/night, H 6-12 h, Pf 10-100 W, Pc 2-20 W, M0 65-80 %wb, Mf 16-20 %wb, dToff 0-6 K,
hoff 0.5-3. For the policy that minimises dryer electricity only: I saving without extra nights; II extra nights, net saving;
III extra nights, net loss (reversal); IV no dryer saving. **H2** supported if the law predicts the regime on confirmation cells with
balanced accuracy >= 0.85 and better than the single rules "phi > phi*" and "Er threshold tuned on development data".

## T5/T6 Decision-relevant accuracy
Model j is used for decisions on plant i (six kinetic structures, ordered pairs; 74 ensemble members as plants for the central twin).
Accuracy metrics: global MR RMSE, late-stage moisture RMSE (true moisture <= 30 %wb), late-stage rate error, endpoint-time error,
remaining-dose error. Outcomes: false-safe fan-OFF decisions, extra-day rate, net electricity regret. Metrics from KPS 2021-2024,
outcomes from CR and KPS 2025. **H3** supported if a late-stage metric has a higher rank correlation with the false-safe rate
than global RMSE and the plant-clustered bootstrap interval of the difference excludes 0. Endpoint-related metrics are close to the
outcome by construction; this is stated whatever the result.

## T2/T7/T12 Information, refrigeration-aware MPC, matched risk
TE-MPC: receding-horizon optimum of dryer electricity + Er x nights, certainty-equivalent. Factorial 2^3 (weather, kinetic
parameters, moisture) with Shapley attribution, plus the model structure on mismatched plants. Plants draw kappa and the fan-OFF parameters
from their priors. CC-DBA-D and TE-MPC are compared at their own settings and at matched extra-day rate. No ranking is presumed.

## T8 Weather timing
(a) Irradiance mirrored in time within each day (same daily total); (b) out-of-sample value of the afternoon fraction over daily
means. **H4** supported if mirroring changes the mean optimal saving by >= 1 percentage point (block-bootstrap interval excluding 0)
and timing adds >= 0.05 to the out-of-sample R2.

## T11 Uncertainty
Moving-block bootstrap (14 d) over start dates; cells resampled as clusters for national results.

## T10 Experimental evidence
No new experiment. The open-data component checks of the earlier paper are cited as they stand and are not called validation.

## Deviations
1. (20 Dec 2026, after KPS 2021-2024, before any confirmation data) The relaxation bound announced under T1 (c) was valid but loose
   (36 % against an optimum of 24 %) because it ignored evaporation humidity. It was replaced by the dose-relaxation bound in
   `01_verify_core.py`.
2. (20 Dec 2026, after KPS 2021-2024, before any confirmation data) The clock-time law underestimated the optimum by 3.5 percentage
   points on development data because drying is slower late in the day. A potential-weighted form (`law_pot`), which measures slack by the
   remaining fan-ON drying potential instead of hours, was added. Both forms are reported on confirmation data; neither has a fitted constant.
3. (20 Dec 2026, after the information analysis) `07_waiting.py` and the last-day limit (Eq. 9 of the paper) were added to explain the result of
   the cautious rule. Exploratory.
4. (20 Dec 2026, after the first results of T5) The remaining-dose error is expressed as remaining drying time. Signed versions of the rate,
   endpoint and remaining-time errors were added. Exploratory; they play no part in the decision on H3.
5. (20 Dec 2026) The comparison at a matched extra-day rate was not possible, because TE-MPC did not reach the low rates of CC-DBA-D at any
   setting. Complete sweeps of both controllers are reported instead.
6. (20 Dec 2026, after a review of the draft; post hoc) `10_optimality_multiday.py` and `11_law_diagnostics.py` were added, the component checks
   of the earlier study were brought back, and the title was changed. No hypothesis or criterion changed.
   Correction to deviation 2: the reason given there ("drying is slower late in the day") is wrong. The potential-weighted slack is larger than
   the clock-hour slack, because the hours after CON completion are warmer and the nearly dry product humidifies the chamber less.
   Clarification for T4: regimes II and III are separated against CON (`net` in `03_regimes.py`). The marginal value of an extra day against the
   optimum without it is a different, lower threshold and is now reported separately.
7. (21 Dec 2026) Correction in `06_information.py`: the net-electricity optimum recorded the CON day for a schedule that finished one day
   earlier (one batch at KPS). Mean net saving of the optimum at KPS 257.4 -> 257.7 Wh. `12_net_optimum.py` checks this and shows that m = 2
   misses a better schedule in 1 of 3,632 batches with random plants (3 Wh).
8. (21 Dec 2026, after a second review of the draft; post hoc) `13_claim_limits.py` was added. It uses stored results only and limits three
   statements: psi > phi* is a condition of the constant-mean-rate approximation, not of time-varying schedules; the marginal values need not
   decrease outside Eq. (7); the national break-even ranges are ranges of cell means.

## Outcome
H1: clock-hour law not supported (cell MAE 3.0 pp); potential-weighted law meets the criterion (1.2 pp, R2 0.97). H2: supported (0.93 and 0.94).
H3: not supported (1 of 4 tests). H4: not supported.
