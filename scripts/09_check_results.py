"""09_check_results.py - compares the stored results with the values printed in the paper (abstract, text, Tables 2-4).
Each check rounds the stored value to the printed number of decimals. Exit code 1 if any check fails."""
import json, os, sys
from decimal import Decimal
import pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results') + os.sep
J = lambda f: json.load(open(R + f)); C = lambda f: pd.read_csv(R + f)
V, N, G, T = J('01_verify_core.json'), J('02_national_summary.json'), J('03_regimes.json'), J('04_timing.json')
S, F, FS, H, K, P, O, W = (C(f) for f in ('02_site_summary.csv', '06_factorial.csv', '06_factorial_structure.csv', '06_shapley.csv', '06_controllers.csv', '05_pairs.csv', '05_rank.csv', '07_waiting.csv'))
Z = J('13_claim_limits.json'); Q, D, U = J('10_optimality_multiday.json'), J('11_law_diagnostics.json'), J('12_net_optimum.json'); SL, BE, LO = C('11_slack.csv').set_index('domain'), C('11_break_even.csv').set_index('domain'), C('11_leave_one_structure_out.csv'); LO = LO[(LO.outcome == 'false_safe') & (LO.dropped != 'none')]
CF = C('04_counterfactual.csv'); W = W.set_index('domain')
KS, CR = 'KamphaengSaen', 'ChiangRai_CRRU'
site = lambda s, st='two-pool', per='2021-2025': S[(S.site == s) & (S.structure == st) & (S.period == per)].iloc[0]
fac = lambda s, c, k='-': F[(F.site == s) & (F.ctrl == c) & (F.know == k)].iloc[0]
sh = lambda s, q: H[(H.site == s) & (H.ctrl == 'TE') & (H.plant == 'two-pool') & (H.source == q)].wh.iloc[0]
ctl = lambda s, c, z, per='2021-2025', p='two-pool': K[(K.site == s) & (K.controller == c) & (K.setting == z) & (K.period == per) & (K.plant == p)].iloc[0]
pair = lambda p, m: P[(P['set'] == 'A') & (P.plant == p) & (P.model == m)].iloc[0]
rank = lambda st, t, m, o='false_safe': O[(O['set'] == st) & (O.test == t) & (O.outcome == o) & (O.metric == m)].iloc[0]
M, L = 'TE-MPC, Er = 0.8', 'CC-DBA-D'
best = lambda c: (lambda q: q.loc[q.net_save.idxmax(), 'setting'])(K[(K.site == KS) & (K.plant == 'two-pool') & (K.period == '2021-2024') & (K.controller == c)])
checks = [
    # name, stored value, printed value
    ('required dose (h)', V['required_dose_h'], '20.6'), ('optimality gap (pp)', V['gap_pp_of_con'], '0.009'), ('largest gap (Wh)', V['gap_max_wh'], '8'), ('enumeration agrees (share)', V['brute_exact_share_m2'], '1.0'),
    ('optimum KPS 2021-24', site(KS, per='2021-2024').opt0, '24.1'), ('optimum KPS 2025', site(KS, per='2025').opt0, '21.8'), ('optimum KPS 2021-25', site(KS).opt0, '23.6'), ('optimum CR', site(CR).opt0, '17.9'),
    ('night value KPS (Wh)', site(KS).night_wh, '271'), ('night value CR (Wh)', site(CR).night_wh, '310'),
    ('national mean', N['opt_mean'], '18.7'), ('national minimum', N['opt_min'], '13.1'), ('national maximum', N['opt_max'], '24.5'), ('national night min (Wh)', N['night_min'], '263'), ('national night max (Wh)', N['night_max'], '343'),
    ('Eq. 7 cell MAE', N['law_cell_mae'], '3.0'), ('Eq. 7 batch R2', N['law_batch_r2'], '0.85'), ('Eq. 8 cell MAE', N['pot_cell_mae'], '1.2'), ('Eq. 8 batch MAE', N['pot_batch_mae'], '1.4'), ('Eq. 8 batch R2', N['pot_batch_r2'], '0.974'),
    ('Eq. 7 regimes', G['law_bal_acc'], '0.93'), ('Eq. 8 regimes', G['pot_bal_acc'], '0.94'), ('tuned rule', G['rule_phi_er_bal_acc'], '0.58'), ('trees', G['ml_raw_parameters_bal_acc'], '0.72'), ('trees with CON', G['ml_with_con_run_bal_acc'], '0.80'),
    ('regime III share', 100 * G['shares']['3'], '47'), ('mirrored KPS (pp)', CF[(CF.site == KS) & (CF.case == 'mirrored')].dsave_pp.iloc[0], '0.27'), ('mirrored CR (pp)', CF[(CF.site == CR) & (CF.case == 'mirrored')].dsave_pp.iloc[0], '0.17'),
    ('timing gain in R2', T['boosting_plus_timing_r2'] - T['boosting_daily_means_r2'], '-0.00'),
    ('last day only KPS', W.last_day.iloc[0], '9.9'), ('last day only CR', W.last_day.iloc[1], '7.9'), ('last day only national', W.last_day.iloc[2], '9.0'), ('Eq. 9 KPS', W.limit.iloc[0], '9.6'), ('Eq. 9 CR', W.limit.iloc[1], '7.5'), ('Eq. 9 national', W.limit.iloc[2], '8.7'),
    ('MPC net KPS', fac(KS, 'TE').net_save, '-3.4'), ('MPC net CR', fac(CR, 'TE').net_save, '-3.9'), ('MPC extra days KPS', fac(KS, 'TE').extra_pct, '39'), ('MPC extra days CR', fac(CR, 'TE').extra_pct, '42'),
    ('MPC perfect information KPS', fac(KS, 'TE', 'KMW').net_save, '10.1'), ('MPC perfect information CR', fac(CR, 'TE', 'KMW').net_save, '9.5'), ('optimum net KPS', fac(KS, 'optimum, net electricity', 'all').net_save, '10.1'), ('optimum net CR', fac(CR, 'optimum, net electricity', 'all').net_save, '9.6'),
    ('chance rule KPS', fac(KS, 'CC').dryer_save, '4.5'), ('chance rule CR', fac(CR, 'CC').dryer_save, '4.1'), ('chance rule perfect KPS', fac(KS, 'CC', 'KMW').dryer_save, '7.3'), ('chance rule perfect CR', fac(CR, 'CC', 'KMW').dryer_save, '7.1'),
    ('Shapley kinetics (Wh)', sh(KS, 'K'), '147'), ('Shapley moisture (Wh)', sh(KS, 'M'), '99'), ('Shapley weather (Wh)', sh(KS, 'W'), '98'),
    ('MPC, night not priced', ctl(KS, 'TE-MPC, Er = 0.0', 0).net_save, '-31'), ('best MPC margin', best(M), '0'), ('best chance-rule risk', best(L), '0.5'),
    ('MPC KPS 2025', ctl(KS, M, 0, '2025').net_save, '-3.2'), ('chance rule KPS 2025', ctl(KS, L, .5, '2025').net_save, '2.0'), ('chance rule CR', ctl(CR, L, .5).net_save, '1.9'), ('MPC margin 0.3, extra days', ctl(KS, M, .3).extra_pct, '65'),
    ('one-pool plant, MPC', ctl(KS, M, 0, p='one-pool').net_save, '-16.3'), ('one-pool plant, chance rule', ctl(KS, L, .5, p='one-pool').net_save, '-0.0'),
    ('false-safe, two-pool on one-pool', pair('one-pool', 'two-pool')['KPS 2025|false_safe'], '58'), ('remaining time, two-pool on one-pool (h)', pair('one-pool', 'two-pool').rem_signed, '-3.1'), ('remaining time, one-pool on two-pool (h)', pair('two-pool', 'one-pool').rem_signed, '3.3'),
    ('rho RMSE KPS', rank('A', 'KPS 2025', 'mr_rmse').rho, '0.12'), ('rho RMSE CR', rank('A', 'CR', 'mr_rmse').rho, '0.10'), ('rho late rate KPS', rank('A', 'KPS 2025', 'late_rate').rho, '0.64'),
    ('H3 difference KPS', rank('A', 'KPS 2025', 'late_rate')['diff'], '0.52'), ('H3 difference CR', rank('A', 'CR', 'late_rate')['diff'], '0.40'), ('H3 lower limit CR', rank('A', 'CR', 'late_rate').dlo, '-0.20'),
    ('rho signed KPS', rank('A', 'KPS 2025', 'rem_signed').rho, '0.90'), ('rho signed CR', rank('A', 'CR', 'rem_signed').rho, '0.95'),
    ('two-day enumeration agrees (share)', Q['enum_2day_1h']['m2']['exact'], '1.0'), ('three-day enumeration agrees (share)', Q['enum_3day_1.5h']['m2']['exact'], '1.0'), ('programme without truncation agrees (share)', Q['pareto']['exact'], '1.0'), ('m = 2 against 5, random plants (Wh)', U[KS]['m2_minus_m5_max_wh'], '3'),
    ('clock slack, national (h)', SL.slack.National, '3.88'), ('weighted slack, national (h)', SL.slack_pot.National, '4.10'), ('weighted slack larger (%)', SL.share_higher.National, '75'), ('bias of Eq. 8 (pp)', SL.bias8.National, '-1.2'),
    ('marginal value KPS (Wh)', BE.marg1.KPS, '271'), ('marginal value CR (Wh)', BE.marg1.CR, '310'), ('CON-relative break-even KPS (Wh)', BE.con1.KPS, '492'), ('CON-relative break-even CR (Wh)', BE.con1.CR, '495'), ('CON-relative, national min', BE.con1_min.National, '475'), ('CON-relative, national max', BE.con1_max.National, '517'),
    ('second extra day KPS (Wh)', BE.marg2.KPS, '23'), ('second extra day CR (Wh)', BE.marg2.CR, '71'), ('regime IIa (%)', 100 * D['regimes5']['shares']['21'], '16'), ('regime IIb (%)', 100 * D['regimes5']['shares']['22'], '11'), ('five classes, Eq. 8', D['regimes5']['pot'], '0.91'), ('trees, inputs of Eq. 7', D['ml']['law inputs'], '0.87'),
    ('leave-one-out, signed, min', LO.rem_signed.min(), '0.86'), ('leave-one-out, signed, max', LO.rem_signed.max(), '0.95'), ('leave-one-out, RMSE, min', LO.mr_rmse.min(), '-0.01'), ('leave-one-out, RMSE, max', LO.mr_rmse.max(), '0.17'),
    ('batches with psi <= phi*', Z['psi_below_phs']['n'], '9615'), ('mean saving there (%)', Z['psi_below_phs']['mean_sav0_pp'], '1.7'), ('saving above 1 % there (batches)', Z['psi_below_phs']['n_above_1pct'], '4520'), ('second extra day worth more (batches)', Z['order']['second_above_first'], '86'), ('its largest excess (Wh)', Z['order']['largest_excess_wh'], '55'), ('marginal above CON-relative (batches)', Z['order']['marginal_above_con_relative'], '0'),
    ('marginal value, batch min (Wh)', Z['batch_range_wh']['marg1'][0], '27'), ('marginal value, batch max (Wh)', Z['batch_range_wh']['marg1'][1], '520'), ('CON-relative, batch min (Wh)', Z['batch_range_wh']['con1'][0], '252'), ('CON-relative, batch max (Wh)', Z['batch_range_wh']['con1'][1], '776')]
bad = 0
for name, val, prt in checks:
    d = -Decimal(prt).as_tuple().exponent; ok = abs(float(val) - float(prt)) <= 0.5 * 10 ** -d + 1e-9; bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:45s} stored {float(val):10.4f}   printed {prt}")
print(f'{len(checks) - bad} of {len(checks)} values agree'); sys.exit(1 if bad else 0)
