# Factor premia in Indian equities

Code, data definitions and results for *Do Factor Premia Transfer to Emerging Markets? Evidence from India*, a chapter of Misal Singh's PhD thesis at IIT Bombay.

The study tests five factors (size, value, momentum, quality and idiosyncratic volatility) on non-financial firms listed on the NSE and BSE, from September 2001 to February 2025. It uses portfolio sorts, double sorts and Fama-MacBeth regressions.

## Headline results

<!-- HEADLINE:START -->
| Factor | Value-weighted sort | Equal-weighted sort | Fama-MacBeth, univariate | Fama-MacBeth, all five |
|---|---:|---:|---:|---:|
| Size (SMB) | 1.01\*\* (2.50) | 1.40\*\*\* (3.72) | −1.43\*\*\* (−9.55) | −0.87\*\*\* (−6.62) |
| Value (HML) | 0.85\* (1.95) | 1.63\*\*\* (4.74) | 0.76\*\*\* (4.95) | 0.39\*\*\* (3.44) |
| Momentum (WML) | 0.63 (1.43) | 1.11\*\*\* (3.29) | 0.31\*\*\* (2.80) | 0.39\*\*\* (4.21) |
| Quality (QMJ) | 0.13 (0.42) | 0.11 (0.56) | −0.09\* (−1.71) | 0.10\*\* (2.22) |
| Idiosyncratic volatility (IVOL) | −0.59 (−1.28) | −2.05\*\*\* (−5.43) | 1.10\*\*\* (7.30) | 0.28\*\* (1.98) |
<!-- HEADLINE:END -->

*Percent per month, with Newey-West t-statistics (6 lags) in parentheses. \*\*\*, \*\*, \*: significant at 1%, 5%, 10%.*

- **How to read the signs:** IVOL is long low-volatility stocks, so a negative sort value means high-volatility stocks earned more. For size, a negative Fama-MacBeth slope means small stocks earned more.
- **Fama-MacBeth columns** show the change in next month's return for a one-standard-deviation increase in the characteristic.

## Double sorts from saved workbook (no rerun)

The following are pulled directly from:
`/Users/misal1/Downloads/Prowess_data/Factor Research/data/output/PortfolioSorts_Oct2026_MomFix/Portfolio_Sorts_Complete_v2.xlsx`.

### Fama-French 2x3 double sorts

Source sheet: `FF_2x3_Summary` (282 months).

| Factor | Premium (%/mo) | Newey-West t-stat |
|---|---:|---:|
| Size (SMB) | 1.57%*** | (5.02) |
| Value (HML) | 0.28% | (0.92) |
| Momentum (WML) | 1.18%*** | (3.02) |
| Quality (QMJ) | −0.11% | (−0.58) |
| Idiosyncratic volatility (IVOL) | −3.14%*** | (−6.48) |

### 5x5 independent double sorts (aggregate premium)

Source sheet: `5x5_Aggregate_Summary` (282 months). Aggregate premium is the average factor spread across size quintiles each month.

| Factor | Premium (%/mo) | Newey-West t-stat |
|---|---:|---:|
| Size (SMB) | 2.01%*** | (5.31) |
| Value (B/M, HML proxy) | −0.17% | (−0.49) |
| Momentum (Mom, WML proxy) | 1.42%*** | (3.12) |
| Quality (GP, QMJ proxy) | −0.29% | (−1.28) |
| Idiosyncratic volatility (IVOL) | −3.44%*** | (−6.74) |

***, **, * denote significance at 1%, 5%, 10% based on reported p-values.

![Growth of Rs 1 in each factor](results/figures/cumulative_factor_returns.png)

![Mean return by quintile](results/figures/quintile_returns.png)

![Fama-MacBeth slopes](results/figures/fama_macbeth_slopes.png)

All tables are in [`results/`](results/), as CSV files.

## Reproduce the results

You need Python 3.12 or later (tested on 3.13), and a CMIE Prowess dx subscription for the firm-level data.

```bash
git clone https://github.com/misals9/India_Factor_Research.git
cd India_Factor_Research
pip install -r requirements.txt

# 1. Put the Prowess extracts in data/raw/ (see data/README.md)
# 2. Run the analysis
python code/Portfolio_sorts_final.py
python code/FMregressions.py
# 3. Rebuild the tables, figures and the headline table above
python code/make_results.py
```

To keep the data elsewhere, set `FACTOR_DATA_DIR`. To change where the workbooks are written, set `FACTOR_OUTPUT_DIR`.

### Without a Prowess subscription

You can check that the code runs by using synthetic data. This takes about two minutes, and the numbers have no economic meaning.

```bash
python code/make_synthetic_data.py data/synthetic
export FACTOR_DATA_DIR=data/synthetic FACTOR_OUTPUT_DIR=output/synthetic FACTOR_RESULTS_DIR=output/synthetic/results
python code/Portfolio_sorts_final.py
python code/FMregressions.py
python code/make_results.py
```

### Check your sample

With the March 2025 Prowess vintage, the filters should leave 489,449 stock-months and 4,781 firms over 282 months. [`filter_sequence.csv`](results/portfolio_sorts/filter_sequence.csv) gives the count after each filter.

## Repository contents

| Path | Purpose |
|---|---|
| `code/Portfolio_sorts_final.py` | Filters, characteristics, univariate sorts, robustness checks, double sorts, turnover and risk metrics |
| `code/FMregressions.py` | Fama-MacBeth regressions, VIF, orthogonalisation and PCA |
| `code/make_results.py` | Builds `results/` and the headline table from the output workbooks |
| `code/make_synthetic_data.py` | Creates random data in the Prowess format, for testing |
| `data/` | Field definitions, download instructions and the risk-free rate |
| `results/` | Aggregate tables, monthly factor returns and figures |

## Method

| Item | Choice |
|---|---|
| Filters, in order | At least 15 trading days in the month; price of at least Rs 5; non-financial; positive market cap; market cap at or above the 10th percentile; more than 6 months since listing; no zero or negative book value |
| Returns | Compounded from daily returns; daily and monthly returns capped at ±100%; −30% in the delisting month |
| Timing | Sorted at the end of month *t*; return earned in month *t*+1 |
| Breakpoints | Quintiles of the 500 largest stocks, applied to all stocks |
| Rebalancing | Size, value and quality every September; momentum and volatility monthly |
| Size | Market capitalisation |
| Value | (Total capital + reserves) / market capitalisation |
| Momentum | Return over the 11 months before formation month *t* |
| Quality | (Sales − raw materials − packaging − finished goods purchased − power and fuel) / total assets |
| Idiosyncratic volatility | Annualised standard deviation of market-model residuals, from 12 months of daily returns (at least 120 days) |

## Data availability

The firm-level data come from **CMIE Prowess dx** (March 2025 vintage). They are proprietary, available by subscription, and **not included here**. The risk-free rate comes from the IIM Ahmedabad factor library. See [`data/README.md`](data/README.md).

## Citation

If you use this code or these results, please cite:

```bibtex
@software{singh_india_factor_research,
  author = {Singh, Misal},
  title  = {India Factor Research: code and results for factor premia in Indian equities},
  year   = {2026},
  url    = {https://github.com/misals9/India_Factor_Research}
}
```

GitHub's **Cite this repository** button gives the same details, from [`CITATION.cff`](CITATION.cff). Please also state the commit or release you used. If you use the risk-free rate, cite Agarwalla, Jacob and Varma (2013).

## Licence

The code, documentation and aggregate results may be used, changed and shared for non-commercial purposes under the [PolyForm Noncommercial License 1.0.0](LICENSE). For commercial use, contact the author.

The licence does not cover CMIE data or the IIM Ahmedabad risk-free rate, which remain subject to their owners' terms.
