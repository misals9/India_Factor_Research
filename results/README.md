# Results

Aggregate results only, written by `code/make_results.py`. Do not edit the CSV files or figures by hand.

Premia and returns are in percent per month unless stated. `monthly_factor_returns.csv`, `monthly_coefficients.csv` and the Fama-MacBeth coefficients are in decimals. In the monthly files, `date` is the formation month *t*, and the return is earned in month *t*+1.

## `portfolio_sorts/`

| File | Contents |
|---|---|
| `filter_sequence.csv` | Sample size after each filter |
| `summary_statistics.csv` | Distribution of firm characteristics |
| `univariate_factor_returns.csv` | The five long-short factors, value weighted |
| `quintile_returns.csv` | Quintile portfolios |
| `long_short_decomposition.csv` | Long and short legs |
| `factor_correlations_*.csv` | Time-series correlations of monthly factor returns |
| `robustness.csv` | Alternative weights, universes, breakpoints and subperiods |
| `turnover.csv`, `risk_metrics.csv` | Turnover, Sharpe ratios and drawdowns |
| `monthly_factor_returns.csv` | Monthly factor returns |
| `double_sort_*.csv` | 5x5 and 2x3 double sorts, written once the corrected sorts have been rerun |

## `fama_macbeth/`

Univariate and multivariate regressions, monthly coefficients, VIFs, PCA and orthogonalised specifications. The dependent variable is next month's return in excess of the risk-free rate.
