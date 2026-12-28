"""08_figures.py - all figures from the files in results/ (1000 dpi PNG and LZW TIFF).  usage: py 08_figures.py [numbers]"""
import json, os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import core as c
from sites import Site
OUT = os.environ.get('FIG_DIR', os.path.join(c.HERE, '..', '..', 'figures')); os.makedirs(OUT, exist_ok=True); R = c.RES
BL, OR, AQ, VI, RD, GR = '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ec4647', '#8a8a8a'; INK, INK2 = '#191919', '#595959'
SEQ = LinearSegmentedColormap.from_list('b', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#8a8a8a', 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.labelcolor': INK, 'axes.grid': True, 'grid.color': '#e9e9e9', 'grid.linewidth': .5, 'axes.axisbelow': True, 'mathtext.default': 'regular'})
SN = {'KamphaengSaen': 'KPS', 'ChiangRai_CRRU': 'CR'}; PHS = 12 / 42.
tag = lambda ax, t, x=-.16, y=1.03: ax.text(x, y, f'({t})', transform=ax.transAxes, weight='bold', size=9, ha='left', va='bottom')


def save(f, n):
    f.savefig(f'{OUT}/{n}.png', dpi=int(os.environ.get('FIG_DPI', 1000))); f.savefig(f'{OUT}/{n}.tif', dpi=int(os.environ.get('FIG_DPI', 1000)), pil_kwargs={'compression': 'tiff_lzw'}); plt.close(f); print(n, flush=True)


def schedule(S, i, p):
    """optimal block schedule, rebuilt by re-solving at every block with perfect information; returns moisture and fan state per step"""
    Ta, wa, G = S.Ta[i], S.wa[i], S.G[i]; s = c.con(Ta, wa, G, p, 1.0, 54); de = (s // 54 + 1) * 54; al = 1 - np.exp(-c.DT / p[c.itau]); out = []
    for opt in (False, True):
        z, T, E, u, up, M, U = c.z0(p), np.nan, 0.0, 1, 1, [], []
        for k in range(de):
            if k % c.BLK == 0 and opt:
                b, f = c.optimal(Ta, wa, G, p, 1.0, 54, 3, k, z, T, E, up, de, True); u = int(f[np.argmin(b)])
            if k % 54 == 0:
                T = c.tss(Ta[k], G[k], up, p); E = 0.0
            X = c.total(z, p); M.append(100 * X / (1 + X)); U.append(u); up = u
            z, T, E, _ = c.step(z, T, E, Ta[k], wa[k], G[k], u, p, 1.0, al)
            if c.total(z, p) <= p[c.iXend]:
                X = c.total(z, p); M.append(100 * X / (1 + X)); break
        out.append((np.array(M), np.array(U)))
    return out


def fig1():
    q = c.load(); p = c.pack(q); S = Site('KamphaengSaen'); B = pd.read_csv(f'{R}/02_site_batches.csv.gz'); B = B[(B.site == 'KamphaengSaen') & (B.structure == 'two-pool')].reset_index(drop=True)
    i = int(((B.slack - B.slack.median()).abs() + 20 * ((1 - B.E0 / B.Ec) - (1 - B.E0 / B.Ec).median()).abs() + 50 * (B.days != 3)).idxmin()); (mc, uc), (mo, uo) = schedule(S, i, p)
    e = lambda u: (30 * u.sum() + 12 * len(u)) / 6000.; print('batch', S.dates[S.starts[i]].date(), 'slack', B.slack[i], 'saving', 1 - B.E0[i] / B.Ec[i], 'rebuilt', 1 - e(uo) / e(uc))
    json.dump(dict(date=str(S.dates[S.starts[i]].date()), slack=float(B.slack[i]), saving=float(100 * (1 - B.E0[i] / B.Ec[i])), con_kwh=float(B.Ec[i]), opt_kwh=float(B.E0[i]), rebuilt=float(100 * (1 - e(uo) / e(uc))), off_by_day=[int(3 - 0) * 0 + int((uo[d * 54:(d + 1) * 54] == 0).sum()) / 6 for d in range(3)]), open(f'{R}/08_example_batch.json', 'w'), indent=1)
    f = plt.figure(figsize=(7.1, 3.0)); g = f.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[3.3, 1], hspace=.1, wspace=.27, left=.07, right=.985, top=.92, bottom=.14)
    a, b, d = f.add_subplot(g[0, 0]), f.add_subplot(g[1, 0]), f.add_subplot(g[:, 1]); t = lambda n: np.arange(n) / 6.
    a.plot(t(len(mc)), mc, color=GR, lw=1.8, label='Continuous fan (CON)'); a.plot(t(len(mo)), mo, color=BL, lw=1.8, label='Optimal schedule, same day'); a.axhline(18, color=INK2, lw=.7, ls=(0, (4, 3))); a.text(.2, 19, 'endpoint 18 %wb', size=7, color=INK2)
    te = (len(mc) - 1) / 6; a.annotate('', (te, 30), (27, 30), arrowprops=dict(arrowstyle='<->', lw=.8, color=INK, shrinkA=0, shrinkB=0)); a.text((te + 27) / 2, 31.5, 'slack s', ha='center', size=7.5); a.plot([te, te], [18, 30], color=INK2, lw=.6)
    for x in (9, 18):
        a.axvline(x, color='#bdbdbd', lw=.8); b.axvline(x, color='#bdbdbd', lw=.8)
    for k in range(3):
        a.text(9 * k + 4.5, 75.5, f'Day {k + 1}', ha='center', size=7.5, color=INK2)
    a.set(ylabel='Moisture (%wb)', xlim=(0, 27), ylim=(10, 79)); a.legend(loc='upper right', bbox_to_anchor=(1, .93)); a.tick_params(labelbottom=False)
    for y, u, col in ((1, uc, GR), (0, uo, BL)):
        on = np.flatnonzero(u); b.broken_barh([(k / 6., 1 / 6.) for k in on], (y - .32, .64), color=col, lw=0)
    b.set(yticks=[0, 1], yticklabels=['Optimal', 'CON'], ylim=(-.55, 1.55), xlim=(0, 27), xlabel='Operating time since the start (h; nights omitted)', xticks=range(0, 28, 3)); b.grid(False, axis='y'); b.text(27, 1, 'bars: fan ON ', size=7, ha='right', va='center', color=INK2)
    x = np.linspace(PHS, .999, 400)
    for r, col in ((.05, '#9dc8f7'), (.2, BL), (.5, '#0e3d7e')):
        d.plot(x, 100 * c.law(1.0, r, x, PHS), color=col, lw=1.8)
    d.plot(x, 100 * (1 - PHS / x), color=INK2, lw=1, ls=(0, (4, 3)))
    for r, xx, dx, dy in ((.05, .83, .02, -5), (.2, .71, .025, -3), (.5, .50, -.015, 3)):
        d.text(xx + dx, 100 * c.law(1.0, r, np.array([xx]), PHS)[0] + dy, f'$s/T_c$ = {r}', size=7, color=INK, ha='right' if r == .5 else 'left', bbox=dict(fc='white', ec='none', pad=.5, alpha=.8))
    d.text(.30, 57, 'saturation, 1 − φ*/ψ', size=7, color=INK2); d.axvline(.633, color=INK2, lw=.7, ls=':'); d.text(.64, 1.2, 'reference\ndryer', size=6.5, color=INK2); d.axvspan(.2, PHS, color='#efefef', lw=0); d.text(.215, 3, 'no saving (ψ ≤ φ*)', rotation=90, size=7, color=INK2, va='bottom')
    d.set(xlabel='Effective fan-OFF/fan-ON rate ratio ψ', ylabel='Saving, no extra day (%)', xlim=(.2, 1), ylim=(0, 75)); tag(a, 'a', -.12); tag(d, 'b', -.17, 1.02); save(f, 'Figure_1')


def fig2():
    A = pd.read_csv(f'{R}/02_national_batches.csv.gz'); C = pd.read_csv(f'{R}/02_national_cells.csv'); K = C[C.confirm]; y = 100 * (1 - A.E0 / A.Ec)
    f, ax = plt.subplots(1, 3, figsize=(7.1, 2.75)); f.subplots_adjust(left=.07, right=.93, bottom=.15, top=.91, wspace=.5); a = ax[0]
    h = a.hexbin(100 * A.pot0, y, gridsize=45, cmap=SEQ, bins='log', mincnt=1, linewidths=0, extent=(0, 60, 0, 60)); a.plot([0, 60], [0, 60], color=INK, lw=.8, ls=(0, (4, 3))); a.set(xlabel='Slack relation (%)', ylabel='Optimal saving, no extra day (%)', xlim=(0, 60), ylim=(0, 60), xticks=range(0, 61, 15), yticks=range(0, 61, 15))
    cb = f.colorbar(h, ax=a, shrink=.55, pad=.03, aspect=14, anchor=(0, .0)); cb.outline.set_visible(False); cb.set_label('Batches', size=7); cb.ax.tick_params(labelsize=6.5); J = json.load(open(f'{R}/02_national_summary.json')); a.text(2, 55, f"R² = {J['pot_batch_r2']:.3f}\nMAE = {J['pot_batch_mae']:.1f} pp", size=7.5, va='center')
    for a, v, lab in ((ax[1], C.opt0, 'Optimal saving,\nno extra day (%)'), (ax[2], C.night_wh, 'Dryer electricity saved\nby one extra day (Wh)')):
        s = a.scatter(C.lon, C.lat, c=v, marker='s', s=6.2, cmap=SEQ, linewidths=0); a.set_aspect(1 / np.cos(np.radians(13.5))); a.set(xlim=(97, 106), ylim=(5.3, 20.8), xlabel='Longitude (°E)', ylabel='Latitude (°N)', xticks=[98, 101, 104], yticks=[6, 10, 14, 18]); a.grid(False)
        cb = f.colorbar(s, ax=a, shrink=.8, pad=.03, aspect=20); cb.outline.set_visible(False); cb.set_label(lab, size=7); cb.ax.tick_params(labelsize=6.5)
        for n, la, lo, dx in (('KPS', 14.02, 99.97, -.25), ('CR', 19.98, 99.85, -.25)):
            a.plot(lo, la, 'o', ms=4.5, mfc='white', mec=INK, mew=1); a.text(lo + dx, la, n, size=7, va='center', ha='right', bbox=dict(fc='white', ec='none', pad=.6, alpha=.75))
    tag(ax[0], 'a', -.24); tag(ax[1], 'b', -.28); tag(ax[2], 'c', -.28); save(f, 'Figure_2')


def fig3():
    D = pd.read_csv(f'{R}/03_confirm.csv.gz'); J = json.load(open(f'{R}/03_regimes.json')); D = D[D.psi > D.phs].copy(); n = D.pot_n
    sat = 1 - D.phs / D.psi; cover = D.pot_sav0 / sat; be = D.pot_sav * D.Ec / n.where(n > 0); x = D.Er / be
    f, ax = plt.subplots(1, 2, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1, 1.1])); f.subplots_adjust(left=.075, right=.985, bottom=.2, top=.9, wspace=.82); a = ax[0]
    Q = D.assign(x=x, cover=cover); Q = Q[Q.reg.isin([2, 3]) & (Q.pot_n > 0)]; e = np.geomspace(.05, 20, 25); g = Q.groupby(pd.cut(Q.x, e)).reg.agg(lambda r: 100 * np.mean(r == 3)); m = np.sqrt(e[1:] * e[:-1]); k = Q.groupby(pd.cut(Q.x, e)).size().values >= 50
    a.axvspan(.05, 1, color='#e4f0fd', lw=0); a.axvspan(1, 20, color='#fdeadf', lw=0); a.plot(m[k], g.values[k], color=INK, lw=1.2, marker='o', ms=4.5, mfc=BL, mec='white', mew=.7); a.axvline(1, color=INK, lw=.8, ls=(0, (4, 3))); a.set(xscale='log', xlim=(.05, 20), ylim=(-3, 103), xlabel='Refrigeration energy per night /\nCON-relative break-even, Eq. (11)', ylabel='Batches with energy reversal (%)', xticks=[.1, 1, 10], xticklabels=['0.1', '1', '10'])
    a.text(.065, 92, 'II  extra nights,\nnet saving', size=7.5, va='top'); a.text(1.25, 14, 'III  extra nights,\nnet loss (reversal)', size=7.5, va='top')
    a = ax[1]; L = [('Slack relation, potential-weighted', J['pot_bal_acc'], BL), ('Slack relation, clock hours', J['law_bal_acc'], BL), ('Boosted trees, inputs of Eq. (7)', json.load(open(f'{R}/11_law_diagnostics.json'))['ml']['law inputs'], GR), ('Boosted trees, system + CON run', J['ml_with_con_run_bal_acc'], GR), ('Boosted trees, system inputs', J['ml_raw_parameters_bal_acc'], GR), ('φ > φ* and tuned night threshold', J['rule_phi_er_bal_acc'], GR), ('φ > φ* only', J['rule_phi_bal_acc'], GR)]
    for j, (nm, v, col) in enumerate(L):
        a.barh(-j, v, height=.58, color=col, lw=0); a.text(v - .015, -j, f'{v:.2f}', va='center', ha='right', size=7.5, color='white')
    a.set(yticks=[-j for j in range(len(L))], yticklabels=[l[0] for l in L], xlim=(0, 1.08), xlabel='Balanced accuracy, four regimes (confirmation set)'); a.axvline(.85, color=INK2, lw=.8, ls=(0, (4, 3))); a.text(.845, .62, 'criterion 0.85', size=6.5, color=INK2, ha='right', va='center'); a.set_ylim(-6.5, .85); a.grid(False, axis='y'); a.tick_params(axis='y', length=0); tag(ax[0], 'a', -.17); tag(ax[1], 'b', -.72); save(f, 'Figure_3')


def fig4():
    W = pd.read_csv(f'{R}/07_waiting.csv').set_index('domain'); F = pd.read_csv(f'{R}/06_factorial.csv'); H = pd.read_csv(f'{R}/06_shapley.csv')
    f, ax = plt.subplots(1, 3, figsize=(7.1, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25, 1.05])); f.subplots_adjust(left=.065, right=.99, bottom=.2, top=.86, wspace=.42); a = ax[0]
    lab = ['any\nday', 'last two\ndays', 'last day\nonly']
    for nm, col, mk in (('KPS', BL, 'o'), ('CR', OR, 's'), ('100 national cells', AQ, '^')):
        v = W.loc[nm, ['all_days', 'last_two', 'last_day']].values.astype(float); a.plot(range(3), v, color=col, lw=1.6, marker=mk, ms=5, mec='white', mew=.7, label=nm); a.plot(2, W.loc[nm, 'limit'], marker='_', ms=13, mew=1.3, color=INK, lw=0)
    a.set(xticks=range(3), xticklabels=lab, ylim=(0, 27), xlim=(-.3, 2.4), ylabel='Optimal saving (%)', xlabel='Fan may be switched off on'); a.legend(*[x + [y] for x, y in zip(map(list, a.get_legend_handles_labels()), (Line2D([], [], marker='_', ms=9, mew=1.3, color=INK, lw=0), 'last-day limit, Eq. (9)'))], loc='lower left', handlelength=1.4, borderpad=0)
    a = ax[1]; kn = ['-', 'W', 'K', 'M', 'KW', 'MW', 'KM', 'KMW']; nl = ['none', 'W', 'K', 'M', 'W+K', 'W+M', 'K+M', 'all']
    for st, sh in (('KamphaengSaen', -.1), ('ChiangRai_CRRU', .1)):
        for ct, col, mk in (('TE', BL, 'o'), ('CC', OR, 's')):
            v = F[(F.site == st) & (F.ctrl == ct)].set_index('know').net_save_wh[kn]; a.plot(np.arange(8) + sh, v, lw=0, marker=mk, ms=5, mfc=col if st == 'KamphaengSaen' else 'white', mec=col, mew=1.1)
    a.axhline(0, color=INK, lw=.8); a.set(xticks=range(8), xticklabels=nl, ylabel='Net saving (Wh per batch)', xlabel='Perfect information on', ylim=(-130, 300)); a.tick_params(axis='x', labelsize=6.6)
    h = [Line2D([], [], marker='o', color=BL, lw=0, ms=5), Line2D([], [], marker='s', color=OR, lw=0, ms=5), Line2D([], [], marker='o', mfc='white', mec=INK2, lw=0, ms=5)]; a.legend(h, ['Refrigeration-aware MPC', 'Last-day chance rule', 'open: CR'], loc='upper left', handletextpad=.1, borderpad=0)
    a = ax[2]; src = ['W', 'K', 'M', 'rule']; nm = ['Weather', 'Plant\nkinetics', 'Moisture', 'Decision\nrule']
    for st, sh in (('KamphaengSaen', -.1), ('ChiangRai_CRRU', .1)):
        for ct, col, mk in (('TE', BL, 'o'), ('CC', OR, 's')):
            v = H[(H.site == st) & (H.ctrl == ct) & (H.plant == 'two-pool')].set_index('source').loc[src]; x = np.arange(4) + sh
            a.errorbar(x, v.wh, yerr=[v.wh - v.lo, v.hi - v.wh], fmt=mk, ms=5, mfc=col if st == 'KamphaengSaen' else 'white', mec=col, ecolor=col, elinewidth=1, capsize=0, mew=1.1)
    a.axhline(0, color=INK, lw=.8); a.set(xticks=range(4), xticklabels=nm, ylabel='Net saving lost (Wh per batch)', ylim=(-10, 225), xlabel='Source'); a.tick_params(axis='x', labelsize=6.8)
    for x, t, d in zip(ax, 'abc', (-.2, -.2, -.22)):
        x.grid(False, axis='x'); tag(x, t, d, 1.05)
    save(f, 'Figure_4')


def fig5():
    T = pd.read_csv(f'{R}/05_pairs.csv'); O = pd.read_csv(f'{R}/05_rank.csv'); f, ax = plt.subplots(1, 3, figsize=(7.1, 2.75), gridspec_kw=dict(width_ratios=[1, 1, 1.2])); f.subplots_adjust(left=.07, right=.985, bottom=.2, top=.88, wspace=.34); B_ = ax[2].get_position(); ax[2].set_position([B_.x0 + .1, B_.y0, B_.width - .1, B_.height]); y = 'KPS 2025|false_safe'
    for a, x, lab in ((ax[0], 'mr_rmse', 'RMSE of the whole MR curve (–)'), (ax[1], 'rem_signed', 'Model too fast  ←   0   →  too slow\nError of the remaining time (h)')):
        for st, col, mk, s in (('B', GR, 'o', 11), ('A', BL, 'D', 20)):
            Q = T[T['set'] == st]; a.scatter(Q[x], Q[y], s=s, marker=mk, color=col, lw=.5, edgecolors='white', label={'A': 'Structure pairs (30)', 'B': 'Ensemble members (74)'}[st])
        r = [O[(O['set'] == st) & (O.test == 'KPS 2025') & (O.outcome == 'false_safe') & (O.metric == x)].rho.iloc[0] for st in 'AB']; a.set(xlabel=lab, ylabel='False-safe fan-OFF decisions (%)', ylim=(-3, None)); a.set_title((f'ρ = {r[0]:.2f} (pairs), {r[1]:.2f} (members)' if x == 'mr_rmse' else f'|ρ| = {r[0]:.2f} (pairs), {r[1]:.2f} (members)'), size=7.2, color=INK2, pad=3)
    ax[0].legend(loc='upper left', handletextpad=.1, borderpad=0)
    a = ax[2]; M = [('mr_rmse', 'Whole-curve RMSE'), ('late_rmse', 'Late moisture RMSE'), ('late_rate', 'Late rate error'), ('end_err', 'Endpoint time'), ('rem_err', 'Remaining time'), ('rem_signed', 'Remaining time, signed')]
    for nm, col, mk, sh in (('KPS 2025', BL, 'o', .12), ('CR', OR, 's', -.12)):
        Q = O[(O['set'] == 'A') & (O.test == nm) & (O.outcome == 'false_safe')].set_index('metric').loc[[m[0] for m in M]]; yy = -np.arange(6) + sh; a.errorbar(Q.rho, yy, xerr=[Q.rho - Q.lo, Q.hi - Q.rho], fmt=mk, ms=5, color=col, elinewidth=1, mec='white', mew=.6, label=nm)
    a.axvline(0, color=INK, lw=.8); a.set(yticks=-np.arange(6), yticklabels=[m[1] for m in M], xlabel='Rank correlation with\nfalse-safe decisions (pairs)', xlim=(-1.02, 1.05)); a.tick_params(axis='y', length=0); a.grid(False, axis='y'); a.legend(loc='upper left', bbox_to_anchor=(-.02, 1.12), ncol=2, columnspacing=1, handletextpad=.2, borderpad=0); tag(ax[0], 'a', -.24, 1.06); tag(ax[1], 'b', -.24, 1.06); tag(a, 'c', -.9, 1.06); save(f, 'Figure_5')


def fig6():
    T = pd.read_csv(f'{R}/06_controllers.csv'); T = T[T.period == '2021-2025']; f, ax = plt.subplots(1, 2, figsize=(7.1, 2.8), sharey=True); f.subplots_adjust(left=.085, right=.985, bottom=.16, top=.88, wspace=.1)
    for a, pl, tt in ((ax[0], 'two-pool', 'Model structure matches the plant'), (ax[1], 'one-pool', 'One-pool plant, two-pool model')):
        for st in SN:
            for nm, col, mk, lb in (('TE-MPC, Er = 0.8', BL, 'o', 'MPC with the night priced'), ('TE-MPC, Er = 0.0', AQ, '^', 'MPC, night not priced'), ('CC-DBA-D', OR, 's', 'Last-day chance rule')):
                Q = T[(T.site == st) & (T.plant == pl) & (T.controller == nm)].sort_values('setting'); a.plot(Q.extra_pct, Q.net_save, color=col, lw=1.2, ls='-' if SN[st] == 'KPS' else (0, (3, 2)), marker=mk, ms=4.5, mfc=col if SN[st] == 'KPS' else 'white', mec=col, mew=1, label=lb if SN[st] == 'KPS' else None)
        a.axhline(0, color=INK, lw=.8); a.set_title(tt, size=8, pad=4); a.set(xlabel='Batches with an extra day (%)', xlim=(-3, 103))
    ax[0].set_ylabel('Net electricity saving (%)'); h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h + [Line2D([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), marker='o', mfc='white', ms=4.5)], l + ['open, dashed: CR'], loc='lower left', borderpad=0); tag(ax[0], 'a', -.14); tag(ax[1], 'b', -.04); save(f, 'Figure_6')


for k in (sys.argv[1:] or '123456'):
    globals()[f'fig{k}']()
