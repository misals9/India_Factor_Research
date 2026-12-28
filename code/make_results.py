"""
Build the published tables and figures from the two output workbooks.

    python code/make_results.py [portfolio_workbook.xlsx] [fama_macbeth_workbook.xlsx]

Writes CSV tables to results/, figures to results/figures/, and refreshes the
headline section of README.md. Only aggregate results are written.

Double-sort tables are written only if the workbook was produced with next-month
returns. Workbooks from the earlier same-month version are detected (they have one
month more than the univariate sorts) and their double sorts are skipped.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get('FACTOR_OUTPUT_DIR', os.path.join(ROOT, 'output'))
PS = sys.argv[1] if len(sys.argv) > 1 else f'{OUT}/portfolio_sorts/Portfolio_Sorts_Complete_v2.xlsx'
FM = sys.argv[2] if len(sys.argv) > 2 else f'{OUT}/fama_macbeth/Fama_MacBeth_Results_v2.1_ExcessReturns.xlsx'
RES = os.environ.get('FACTOR_RESULTS_DIR', os.path.join(ROOT, 'results'))
README = os.path.join(ROOT, 'README.md') if 'FACTOR_RESULTS_DIR' not in os.environ else None
for sub in ('portfolio_sorts', 'fama_macbeth', 'figures'):
    os.makedirs(os.path.join(RES, sub), exist_ok=True)

FACTORS = ['SMB', 'HML', 'WML', 'QMJ', 'IVOL']
LABEL = {'SMB': 'Size', 'HML': 'Value', 'WML': 'Momentum', 'QMJ': 'Quality', 'IVOL': 'Idiosyncratic volatility'}
CHAR = {'SMB': 'log_size', 'HML': 'bm', 'WML': 'momentum', 'QMJ': 'gp', 'IVOL': 'ivol'}

PS_SHEETS = {
    'Filter_Waterfall': 'filter_sequence', 'Characteristic_Distributions': 'summary_statistics',
    'Baseline_Stats': 'univariate_factor_returns', 'Baseline_Quintiles': 'quintile_returns',
    'Source_of_Premia': 'long_short_decomposition', 'Pearson_Corr': 'factor_correlations_pearson',
    'Spearman_Corr': 'factor_correlations_spearman', 'All_Results': 'robustness',
    'Turnover_Analysis': 'turnover', 'Risk_Metrics': 'risk_metrics', 'Baseline_Returns': 'monthly_factor_returns'}
DS_SHEETS = {
    'FF_2x3_Summary': 'double_sort_2x3_summary', '2x3_Factor_by_Size': 'double_sort_2x3_by_size',
    '5x5_Aggregate_Summary': 'double_sort_5x5_summary', '5x5_FactorPrem_by_Size': 'double_sort_5x5_premia_by_size',
    '5x5_SMB_by_Factor': 'double_sort_5x5_smb_by_factor'}
FM_SHEETS = {
    'Univariate': 'univariate', 'Multivariate': 'multivariate', 'Monthly_Coefficients': 'monthly_coefficients',
    'VIF_Summary': 'vif_summary', 'PCA_Loadings': 'pca_loadings', 'PCA_Variance': 'pca_variance',
    'Ortho_Comparison': 'orthogonalised_comparison', 'Orthogonalized_FM': 'orthogonalised_both_orderings',
    'Ortho_Stats': 'orthogonalisation_r2'}


def export(book, sheets, folder):
    for sheet, name in sheets.items():
        df = pd.read_excel(book, sheet_name=sheet).rename(columns={'Unnamed: 0': 'Factor'})
        if sheet == 'All_Results':
            df = df.dropna(subset=['Factor'])
        df.to_csv(f'{RES}/{folder}/{name}.csv', index=False, float_format='%.6g')


def stars(p):
    return '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''


# ---------------------------------------------------------------- tables
ps, fm = pd.ExcelFile(PS), pd.ExcelFile(FM)
export(ps, PS_SHEETS, 'portfolio_sorts')
export(fm, FM_SHEETS, 'fama_macbeth')
base = ps.parse('Baseline_Stats').set_index('Factor')
two = ps.parse('FF_2x3_Summary').set_index('Factor')
has_double = two['N_Months'].max() <= base['N Months'].max()
for name in DS_SHEETS.values():                       # never leave stale double sorts behind
    path = f'{RES}/portfolio_sorts/{name}.csv'
    if os.path.exists(path):
        os.remove(path)
if has_double:
    export(ps, DS_SHEETS, 'portfolio_sorts')
else:
    print('Double sorts skipped: this workbook uses same-month returns. Rerun Portfolio_sorts_final.py.')

allr = ps.parse('All_Results')
ew = allr[allr['Specification'] == 'Equal-Weighted'].set_index('Factor')
uni = fm.parse('Univariate').query("Variable != 'Intercept'").set_index('Variable')
full = fm.parse('Multivariate').query("Model == 'Full Model'").set_index('Variable')

cols = ['Value-weighted sort', 'Equal-weighted sort']
cols += ['2x3 double sort'] if has_double else []
cols += ['Fama-MacBeth, univariate', 'Fama-MacBeth, all five']
md = ['| Factor | ' + ' | '.join(cols) + ' |', '|---|' + '---:|' * len(cols)]
cell = lambda m, t, p, d=2: f'{m:.{d}f}{stars(p)} ({t:.2f})'.replace('*', '\\*').replace('-', '\u2212')
for f in FACTORS:
    b, e, u, a = base.loc[f], ew.loc[f], uni.loc[CHAR[f]], full.loc[CHAR[f]]
    row = [cell(b['Mean (%/mo)'], b['t-stat (NW)'], b['p-value']), cell(e['Mean (%/mo)'], e['t-stat (NW)'], e['p-value'])]
    if has_double:
        row.append(cell(two.loc[f, 'Mean_%/mo'], two.loc[f, 't_stat_NW'], two.loc[f, 'p_value']))
    row += [cell(x['Mean Coef'] * 100, x['t-stat (NW)'], x['p-value']) for x in (u, a)]
    md.append(f'| {LABEL[f]} ({f}) | ' + ' | '.join(row) + ' |')

# ---------------------------------------------------------------- figures
INK, INK2, GRID, BLUE, ORANGE = '#191919', '#666666', '#e6e6e6', '#257de0', '#f47230'
COL = dict(zip(FACTORS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': INK, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'xtick.major.size': 0,
                     'ytick.major.size': 0, 'figure.dpi': 160, 'savefig.facecolor': 'white'})


def save(fig, name):
    fig.savefig(f'{RES}/figures/{name}.png', bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


# 1. Growth of Rs 1 (returns are earned in the month after the formation date)
ret = ps.parse('Baseline_Returns').set_index('date')[FACTORS]
ret.index = pd.to_datetime(ret.index) + pd.offsets.MonthEnd(1)
wealth = (1 + ret).cumprod()
wealth.loc[ret.index[0] - pd.offsets.MonthEnd(1)] = 1.0
wealth = wealth.sort_index()
fig, ax = plt.subplots(figsize=(8, 4.2))
ends = np.log(wealth.iloc[-1].sort_values())
pos = ends.copy()
for i in range(1, len(pos)):                          # keep end labels apart
    pos.iloc[i] = max(pos.iloc[i], pos.iloc[i - 1] + 0.32)
for f in FACTORS:
    ax.plot(wealth.index, wealth[f], color=COL[f], lw=1.8)
    ax.annotate(f'{f}  {wealth[f].iloc[-1]:.2g}', (wealth.index[-1], wealth[f].iloc[-1]),
                xytext=(wealth.index[-1] + pd.DateOffset(days=260), np.exp(pos[f])), va='center', color=INK,
                arrowprops=dict(arrowstyle='-', color=COL[f], lw=1.2, shrinkA=1, shrinkB=1))
ax.set_yscale('log')
lo, hi = wealth.min().min(), wealth.max().max()
ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lo * .8 <= t <= hi * 1.3]
ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
ax.minorticks_off()
ax.hlines(ticks, wealth.index[0], wealth.index[-1], color=GRID, lw=.7, zorder=0)
ax.plot([wealth.index[0], wealth.index[-1]], [1, 1], color=INK2, lw=.8)
ax.set_xlim(wealth.index[0], wealth.index[-1] + pd.DateOffset(days=1000))
ax.set_title('Growth of Rs 1 in each long-short factor (value weighted, log scale)', loc='left', fontsize=10.5, fontweight='bold')
save(fig, 'cumulative_factor_returns')

# 2. Mean return by quintile
q = ps.parse('Baseline_Quintiles')
fig, axes = plt.subplots(1, 5, figsize=(9, 2.7), sharey=True)
sides = {'SMB': ('Small', 'Large'), 'HML': ('Low B/M', 'High B/M'), 'WML': ('Losers', 'Winners'),
         'QMJ': ('Low', 'High'), 'IVOL': ('Low', 'High')}
for ax, f in zip(axes, FACTORS):
    v = q[q['Factor'] == f].sort_values('Quantile')['Mean (%/mo)'].to_numpy()
    ax.bar(range(5), v, width=.72, color=BLUE)
    for i in (0, 4):
        ax.text(i, v[i] + .05, f'{v[i]:.2f}', ha='center', fontsize=8)
    ax.set_xticks([0, 4], sides[f])
    ax.set_title(LABEL[f].replace('Idiosyncratic volatility', 'Idio. volatility'), loc='left', fontsize=9.5, fontweight='bold')
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Mean return, % per month')
fig.tight_layout(w_pad=1.2)
save(fig, 'quintile_returns')

# 3. Fama-MacBeth slopes with 95% Newey-West intervals
fig, ax = plt.subplots(figsize=(7, 3.3))
for k, (tab, c, lab, mk) in enumerate([(uni, BLUE, 'On its own', 'o'), (full, ORANGE, 'With all five characteristics', 's')]):
    m = np.array([tab.loc[CHAR[f], 'Mean Coef'] * 100 for f in FACTORS])
    se = np.abs(m / np.array([tab.loc[CHAR[f], 't-stat (NW)'] for f in FACTORS]))
    y = np.arange(5)[::-1] + (.14 if k == 0 else -.14)
    ax.errorbar(m, y, xerr=1.96 * se, fmt=mk, color=c, ms=6, lw=1.8, label=lab)
ax.axvline(0, color=INK2, lw=.8)
ax.set_yticks(np.arange(5)[::-1], [LABEL[f] for f in FACTORS])
ax.tick_params(axis='y', labelcolor=INK)
ax.grid(axis='x', color=GRID, lw=.7)
ax.set_axisbelow(True)
ax.set_xlabel('Change in next-month return for a one-standard-deviation increase, percentage points')
ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.4, -.2), ncol=2)
ax.set_title('Fama-MacBeth slopes with 95% confidence intervals', loc='left', fontsize=10.5, fontweight='bold')
save(fig, 'fama_macbeth_slopes')

# ---------------------------------------------------------------- README
if README:
    text = open(README, encoding='utf-8').read()
    a, b = '<!-- HEADLINE:START -->', '<!-- HEADLINE:END -->'
    note = '' if has_double else '\n\n*Double-sort results will be added after the corrected rerun.*'
    text = text[:text.index(a) + len(a)] + '\n' + '\n'.join(md) + note + '\n' + text[text.index(b):]
    open(README, 'w', encoding='utf-8').write(text)
print('\n'.join(md))
print(f'Results written to {RES}')
