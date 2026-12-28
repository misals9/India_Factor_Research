"""
Comprehensive Portfolio Sorts Analysis for Indian Equity Markets
=================================================================
Version 2.0 - Full Fama-French Standard Implementation

Factors:
1. SMB (Size) - Small minus Big
2. HML (Value) - High B/M minus Low B/M  
3. WML (Momentum) - Winners minus Losers (12-1)
4. QMJ (Quality) - Novy-Marx (2013) Gross Profitability
5. IVOL (Idiosyncratic Volatility)

Fama-French Standard Methodology:
- NYSE-STYLE BREAKPOINTS: Top 500 stocks determine quintile breakpoints
  (Following Fama-French who use NYSE stocks for breakpoints)
- Book Value > 0 (entire sample)
- Exclude financial sector
- IPO filter (exclude first 6 months after listing)
- Market cap > 10th percentile
- Minimum 15 trading days per month
- Price >= Rs 5
- Extreme return cap (±100%)
- Delisting adjustment (-30%)

Robustness Checks:
1. Baseline (VW, NYSE-style BP, ex-financials)
2. Equal-weighted
3. Including financials
4. Top 500 only
5. Pre-GFC (2001-2008) - Before Global Financial Crisis
6. Post-GFC (2008-2025) - After Global Financial Crisis
7. First half (2001-2013) - Equal split
8. Second half (2013-2025) - Equal split
9. Pre-COVID (2001-2020) - Before pandemic
10. Post-COVID (2020-2025) - Pandemic & recovery
11. Decile portfolios
12. Excluding microcaps (>20th pctl)
13. Terciles
14. Equal-count quintiles (standard breakpoints)
15. January effect analysis
16. Delisting return -50%
17. Delisting return -100%

Additional Analysis:
- Pearson and Spearman correlations
- Persistence analysis
- GRS Test (Gibbons-Ross-Shanken)
- Data summary (academic style)

Author: Misal Singh
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.linalg import inv
import statsmodels.api as sm
from datetime import datetime
import warnings
import os
import gc

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Set FACTOR_DATA_DIR and FACTOR_OUTPUT_DIR to use other folders (see README.md)
DATA_FOLDER = os.environ.get('FACTOR_DATA_DIR', 'data/raw')       # Prowess extracts
OUTPUT_FOLDER = os.environ.get('FACTOR_OUTPUT_DIR', 'output')     # Results are written here
RF_FILE = f'{DATA_FOLDER}/Riskfreemonthly.csv'
if not os.path.exists(RF_FILE):
    RF_FILE = 'data/Riskfreemonthly.csv'                          # Copy in this repository

CONFIG = {
    # Data files
    'price_file': f'{DATA_FOLDER}/sharepricedata.txt',
    'fundamentals_file': f'{DATA_FOLDER}/fundamentalsdata.txt',
    'novymarx_file': f'{DATA_FOLDER}/novymarxfundamentalsdata.txt',
    'industry_file': f'{DATA_FOLDER}/Industrytype_1_for_nonfinancials.txt',
    'industry_detail_file': f'{DATA_FOLDER}/industrydata.txt',  # Detailed industry classification
    'delisting_file': f'{DATA_FOLDER}/nsebsedelistingdates.txt',
    'rf_file': RF_FILE,  # Risk-free rate file
    
    'output_folder': f'{OUTPUT_FOLDER}/portfolio_sorts',
    
    # Sample period
    'start_date': '2001-09-30',
    'end_date': '2025-02-28',
    
    # Subperiod breakpoints (regime-based, economically motivated)
    'subperiods': {
        'pre_gfc': ('2001-09-30', '2008-08-31'),      # Pre-Global Financial Crisis
        'post_gfc': ('2008-09-30', '2025-02-28'),     # Post-GFC
        'first_half': ('2001-09-30', '2013-06-30'),   # Equal split (first half)
        'second_half': ('2013-07-31', '2025-02-28'),  # Equal split (second half)
        'pre_covid': ('2001-09-30', '2020-02-29'),    # Before COVID
        'post_covid': ('2020-03-31', '2025-02-28'),   # COVID & recovery
        'bull_2003_07': ('2003-04-30', '2007-12-31'), # Indian bull market
        'crisis_2008': ('2008-01-31', '2009-03-31'),  # GFC period
        'modi_era': ('2014-06-30', '2025-02-28'),     # Post-2014 election
    },
    'midpoint': '2013-06-30',  # Legacy: exact midpoint for equal split
    
    # Filters
    'min_mktcap_percentile': 10,
    'min_trading_days': 15,
    'min_price': 5,
    'ipo_exclusion_months': 6,          # Exclude first 6 months after listing
    'extreme_return_cap': 1.0,          # ±100% monthly return cap
    'min_daily_obs_for_ivol': 120,
    'delisting_return': -0.30,
    
    # NYSE-style breakpoints
    'breakpoint_top_n': 500,            # Use top 500 for breakpoints
    
    # Processing
    'chunk_size': 500000,
    'annual_rebalance_month': 9,
    
    # The stock-level panel contains licensed Prowess data. Never publish it.
    'export_stock_level': False,
    
    # Standard errors
    'nw_lags': 6,
    
    # Winsorization
    'winsorize_lower': 0.01,
    'winsorize_upper': 0.99,
}


# =============================================================================
# COLUMN MAPPINGS
# =============================================================================

PRICE_COLS = {
    'co_code': 'co_code',
    'company_name': 'company_name',
    'co_stkdate': 'date',
    'bse_closing_price': 'bse_price',
    'bse_returns': 'bse_return',
    'bse_traded_val': 'bse_turnover',
    'bse_no_of_trans': 'bse_trades',
    'bse_market_cap': 'bse_mcap',
    'nse_closing_price': 'nse_price',
    'nse_returns': 'nse_return',
    'nse_traded_val': 'nse_turnover',
    'nse_no_of_trans': 'nse_trades',
    'nse_market_cap': 'nse_mcap',
}

FUND_COLS = {
    'sa_finance1_cocode': 'co_code',
    'sa_company_name': 'company_name',
    'sa_finance1_year': 'fiscal_year_end',
    'sa_ann_rep_months': 'fiscal_months',
    'sa_fs_format': 'fs_format',
    'sa_pbdita': 'pbdita',
    'sa_pat_net_of_pe_pc_avg_networth': 'roe',
    'sa_total_capital': 'total_capital',
    'sa_resv': 'reserves',
}

NOVYMARX_COLS = {
    'sa_finance1_cocode': 'co_code',
    'sa_company_name': 'company_name',
    'sa_finance1_year': 'fiscal_year_end',
    'sa_ann_rep_months': 'fiscal_months',
    'sa_industrial_sales': 'revenue',
    'sa_rawmat_stores_spares': 'raw_materials',
    'sa_packaging': 'packaging',
    'sa_purchase_fg': 'purchase_fg',
    'sa_power_fuel_water_charges': 'power_fuel',
    'sa_total_assets': 'total_assets',
}

INDUSTRY_COLS = {
    'co_code': 'co_code',
    'company_name': 'company_name',
    'co_industry_type': 'industry_type',
}

DELIST_COLS = {
    'co_code': 'co_code',
    'company_name': 'company_name',
    'nse_first_traded_date': 'nse_first_date',
    'nse_delist_date': 'nse_delist_date',
    'bse_first_traded_date': 'bse_first_date',
    'bse_delist_date': 'bse_delist_date',
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def winsorize(series, lower=0.01, upper=0.99):
    """Winsorize at specified percentiles."""
    if series.dropna().empty:
        return series
    lower_bound = series.quantile(lower)
    upper_bound = series.quantile(upper)
    return series.clip(lower=lower_bound, upper=upper_bound)


def winsorize_cross_sectional(df, column, date_col='date', lower=0.01, upper=0.99):
    """Winsorize within each cross-section."""
    return df.groupby(date_col)[column].transform(
        lambda x: winsorize(x, lower, upper)
    )


def newey_west_tstat(series, lags=6):
    """Calculate Newey-West adjusted t-statistic."""
    series = series.dropna()
    n = len(series)
    if n < 12:
        return np.nan, np.nan
    
    try:
        X = np.ones((n, 1))
        model = sm.OLS(series.values, X)
        results = model.fit(cov_type='HAC', cov_kwds={'maxlags': lags})
        return results.tvalues[0], results.pvalues[0]
    except:
        mean = series.mean()
        se = series.std() / np.sqrt(n)
        t = mean / se if se > 0 else 0
        p = 2 * (1 - stats.t.cdf(abs(t), n-1))
        return t, p


# =============================================================================
# RISK-FREE RATE AND EXCESS RETURN FUNCTIONS
# =============================================================================

def load_risk_free_rate(filepath):
    """
    Load monthly risk-free rate from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to Riskfreemonthly.csv
    
    Returns:
    --------
    rf_df : DataFrame with columns [date, rf]
    rf_dict : dict mapping date to rf rate (in decimal)
    """
    print("\n" + "="*70)
    print("LOADING RISK-FREE RATE")
    print("="*70)
    
    rf_df = pd.read_csv(filepath)
    
    # Parse date (format: YYYY-MM)
    rf_df['date'] = pd.to_datetime(rf_df['Date'], format='%Y-%m')
    rf_df['date'] = rf_df['date'] + pd.offsets.MonthEnd(0)
    
    # Convert RF to numeric (handle 'NA' values)
    rf_df['rf'] = pd.to_numeric(rf_df['RF'].replace('NA', np.nan), errors='coerce')
    
    # RF is in percent (e.g., 0.51 = 0.51%), convert to decimal for calculations
    rf_df['rf_decimal'] = rf_df['rf'] / 100
    
    # Create dictionary for quick lookup
    rf_dict = dict(zip(rf_df['date'], rf_df['rf_decimal']))
    
    # Summary
    valid_rf = rf_df['rf'].dropna()
    print(f"  Period: {rf_df['date'].min().strftime('%Y-%m')} to {rf_df['date'].max().strftime('%Y-%m')}")
    print(f"  Valid observations: {len(valid_rf)}")
    print(f"  Mean Rf: {valid_rf.mean():.3f}% per month ({valid_rf.mean()*12:.2f}% annualized)")
    
    return rf_df[['date', 'rf', 'rf_decimal']], rf_dict


def create_monthly_quintile_returns_df(quantile_returns_dict):
    """
    Convert quantile returns dictionary to wide-format DataFrames.
    
    Returns dict: {factor_name: DataFrame with date index and Q1-Q5 columns}
    """
    monthly_returns = {}
    
    for factor_name, port_ret in quantile_returns_dict.items():
        if port_ret is None or len(port_ret) == 0:
            continue
        
        # Pivot to wide format
        pivot = port_ret.pivot(index='date', columns='quantile', values='return')
        pivot.columns = [f'Q{int(q)}' for q in pivot.columns]
        pivot = pivot.sort_index()
        
        monthly_returns[factor_name] = pivot
    
    return monthly_returns


def calculate_excess_return_analysis(quantile_returns_dict, rf_dict, nw_lags=6):
    """
    Calculate excess returns (over risk-free rate) for each quintile portfolio.
    
    CORRECT METHODOLOGY:
    1. For each month t: Excess_t = Return_t - Rf_t
    2. Calculate mean and t-stat of the monthly excess return series
    
    Returns:
    --------
    excess_stats_df : DataFrame with excess return statistics
    monthly_excess_combined : DataFrame with all monthly excess returns
    all_monthly_excess : dict with factor-level DataFrames
    """
    print("\n" + "="*70)
    print("EXCESS RETURN ANALYSIS (Over Risk-Free Rate)")
    print("="*70)
    
    factor_config = {
        'SMB': {'long': 'Q1', 'short': 'Q5', 'long_name': 'Small (Q1)', 'short_name': 'Large (Q5)'},
        'HML': {'long': 'Q5', 'short': 'Q1', 'long_name': 'High B/M (Q5)', 'short_name': 'Low B/M (Q1)'},
        'WML': {'long': 'Q5', 'short': 'Q1', 'long_name': 'Winners (Q5)', 'short_name': 'Losers (Q1)'},
        'QMJ': {'long': 'Q5', 'short': 'Q1', 'long_name': 'High GP/A (Q5)', 'short_name': 'Low GP/A (Q1)'},
        'IVOL': {'long': 'Q1', 'short': 'Q5', 'long_name': 'Low IVOL (Q1)', 'short_name': 'High IVOL (Q5)'},
    }
    
    all_stats = []
    all_monthly_excess = {}
    
    for factor_name, port_ret_df in quantile_returns_dict.items():
        if port_ret_df is None or len(port_ret_df) == 0:
            continue
        
        if factor_name not in factor_config:
            continue
        
        config = factor_config[factor_name]
        
        # Convert to wide format
        if isinstance(port_ret_df, pd.DataFrame) and 'quantile' in port_ret_df.columns:
            pivot = port_ret_df.pivot(index='date', columns='quantile', values='return')
            pivot.columns = [f'Q{int(q)}' for q in pivot.columns]
        else:
            pivot = port_ret_df
        
        # Calculate monthly excess returns for each quintile
        excess_returns = pd.DataFrame(index=pivot.index)
        
        for q_col in pivot.columns:
            rf_series = pivot.index.map(lambda x: rf_dict.get(x, np.nan))
            excess_returns[q_col] = pivot[q_col] - rf_series
        
        all_monthly_excess[factor_name] = excess_returns
        
        # Calculate statistics for long and short legs
        for leg, q_col, leg_name in [('Long', config['long'], config['long_name']), 
                                      ('Short', config['short'], config['short_name'])]:
            if q_col not in excess_returns.columns:
                continue
            
            excess_series = excess_returns[q_col].dropna()
            raw_return_series = pivot[q_col].dropna()
            
            if len(excess_series) < 12:
                continue
            
            mean_excess = excess_series.mean() * 100
            mean_raw = raw_return_series.mean() * 100
            std_excess = excess_series.std() * 100
            
            t_stat, p_value = newey_west_tstat(excess_series * 100, nw_lags)
            
            if p_value < 0.01:
                stars = '***'
            elif p_value < 0.05:
                stars = '**'
            elif p_value < 0.10:
                stars = '*'
            else:
                stars = ''
            
            all_stats.append({
                'Factor': factor_name,
                'Leg': leg,
                'Portfolio': leg_name,
                'Quintile': q_col,
                'Mean Return (%/mo)': round(mean_raw, 3),
                'Mean Excess (%/mo)': round(mean_excess, 3),
                'Std Dev (%)': round(std_excess, 3),
                't-stat (NW)': round(t_stat, 2),
                'p-value': round(p_value, 4),
                'Significance': stars,
                'N Months': len(excess_series)
            })
            
            print(f"  {factor_name} {leg} ({leg_name}): Excess={mean_excess:.2f}%, t={t_stat:.2f}{stars}")
    
    excess_stats_df = pd.DataFrame(all_stats)
    
    # Combined monthly excess returns
    monthly_excess_combined = pd.DataFrame()
    for factor_name, excess_df in all_monthly_excess.items():
        for col in excess_df.columns:
            monthly_excess_combined[f'{factor_name}_{col}'] = excess_df[col]
    
    return excess_stats_df, monthly_excess_combined, all_monthly_excess


def create_source_of_premia_table(excess_stats_df):
    """Create summary table showing source of premia (long vs short leg)."""
    if excess_stats_df is None or len(excess_stats_df) == 0:
        return pd.DataFrame()
    
    summary_rows = []
    
    for factor in excess_stats_df['Factor'].unique():
        factor_data = excess_stats_df[excess_stats_df['Factor'] == factor]
        
        long_data = factor_data[factor_data['Leg'] == 'Long']
        short_data = factor_data[factor_data['Leg'] == 'Short']
        
        if len(long_data) == 0 or len(short_data) == 0:
            continue
        
        long_row = long_data.iloc[0]
        short_row = short_data.iloc[0]
        
        premium = long_row['Mean Return (%/mo)'] - short_row['Mean Return (%/mo)']
        
        summary_rows.append({
            'Factor': factor,
            'Long Leg': long_row['Portfolio'],
            'Long Return (%/mo)': long_row['Mean Return (%/mo)'],
            'Long Excess (%/mo)': long_row['Mean Excess (%/mo)'],
            'Long t-stat': f"{long_row['t-stat (NW)']:.2f}{long_row['Significance']}",
            'Short Leg': short_row['Portfolio'],
            'Short Return (%/mo)': short_row['Mean Return (%/mo)'],
            'Short Excess (%/mo)': short_row['Mean Excess (%/mo)'],
            'Short t-stat': f"{short_row['t-stat (NW)']:.2f}{short_row['Significance']}",
            'Premium (%/mo)': round(premium, 3)
        })
    
    return pd.DataFrame(summary_rows)


def calculate_statistics(returns, name='Factor'):
    """Calculate comprehensive statistics for a return series."""
    r = returns.dropna()
    n = len(r)
    
    if n < 12:
        return None
    
    mean_ret = r.mean()
    std_ret = r.std()
    t_stat, p_value = newey_west_tstat(r, CONFIG['nw_lags'])
    
    ann_mean = mean_ret * 12
    ann_std = std_ret * np.sqrt(12)
    sharpe = ann_mean / ann_std if ann_std > 0 else 0
    
    skew = r.skew()
    kurt = r.kurtosis()
    min_ret = r.min()
    max_ret = r.max()
    pct_positive = (r > 0).mean() * 100
    autocorr = r.autocorr(lag=1) if n > 1 else np.nan
    cum_ret = (1 + r).prod() - 1
    
    return {
        'Factor': name,
        'Mean (%/mo)': round(mean_ret * 100, 3),
        'Std Dev (%)': round(std_ret * 100, 3),
        't-stat (NW)': round(t_stat, 2),
        'p-value': round(p_value, 4),
        'Ann. Mean (%)': round(ann_mean * 100, 2),
        'Ann. Std (%)': round(ann_std * 100, 2),
        'Sharpe': round(sharpe, 3),
        'Skewness': round(skew, 3),
        'Kurtosis': round(kurt, 3),
        'Min (%)': round(min_ret * 100, 2),
        'Max (%)': round(max_ret * 100, 2),
        '% Positive': round(pct_positive, 1),
        'Autocorr(1)': round(autocorr, 3) if not np.isnan(autocorr) else np.nan,
        'Cum. Return (%)': round(cum_ret * 100, 1),
        'N Months': n,
    }


def check_duplicates(df, id_cols=['co_code', 'date']):
    """Check and remove duplicate observations."""
    n_before = len(df)
    n_duplicates = df.duplicated(subset=id_cols, keep='first').sum()
    
    if n_duplicates > 0:
        print(f"    ⚠️ Found {n_duplicates:,} duplicate observations - removing")
        df = df.drop_duplicates(subset=id_cols, keep='first')
    else:
        print(f"    ✓ No duplicates found")
    
    return df


# =============================================================================
# GRS TEST (Gibbons-Ross-Shanken 1989)
# =============================================================================

def grs_test(factor_returns, market_returns):
    """
    Gibbons-Ross-Shanken (1989) test for joint significance of alphas.
    
    Tests H0: All portfolio alphas are jointly zero
    
    Parameters:
    -----------
    factor_returns : DataFrame with factor return columns
    market_returns : Series with market returns
    
    Returns:
    --------
    Dictionary with GRS statistic, p-value, and individual alphas
    """
    print("\n" + "="*70)
    print("GRS TEST (Gibbons-Ross-Shanken 1989)")
    print("="*70)
    
    # Align data
    common_idx = factor_returns.index.intersection(market_returns.index)
    Y = factor_returns.loc[common_idx].values  # T x N matrix of factor returns
    X = market_returns.loc[common_idx].values  # T x 1 market returns
    
    T, N = Y.shape
    
    if T < N + 10:
        print(f"  Insufficient observations: T={T}, N={N}")
        return None
    
    # Add constant to X
    X = sm.add_constant(X)
    
    # Run regressions for each factor
    alphas = []
    residuals = []
    
    for i in range(N):
        model = sm.OLS(Y[:, i], X)
        results = model.fit()
        alphas.append(results.params[0])
        residuals.append(results.resid)
    
    alphas = np.array(alphas)
    residuals = np.array(residuals).T  # T x N
    
    # Covariance matrix of residuals
    Sigma = np.cov(residuals.T)
    
    # Market excess return stats
    mkt_mean = X[:, 1].mean()
    mkt_var = X[:, 1].var()
    
    # Sharpe ratio squared of market
    SR2_mkt = (mkt_mean ** 2) / mkt_var if mkt_var > 0 else 0
    
    # GRS statistic
    try:
        Sigma_inv = inv(Sigma)
        alpha_Sigma_alpha = alphas @ Sigma_inv @ alphas
        
        GRS = ((T - N - 1) / N) * (1 / (1 + SR2_mkt)) * alpha_Sigma_alpha
        
        # p-value from F distribution
        p_value = 1 - stats.f.cdf(GRS, N, T - N - 1)
        
        print(f"\n  Number of factors (N): {N}")
        print(f"  Number of months (T): {T}")
        print(f"  GRS Statistic: {GRS:.4f}")
        print(f"  p-value: {p_value:.4f}")
        print(f"  Critical value (5%): {stats.f.ppf(0.95, N, T-N-1):.4f}")
        
        if p_value < 0.05:
            print(f"  → Reject H0: Alphas are jointly significant at 5% level")
        else:
            print(f"  → Fail to reject H0: Alphas are not jointly significant")
        
        # Individual alphas
        print(f"\n  Individual Factor Alphas:")
        factor_names = factor_returns.columns.tolist()
        for i, name in enumerate(factor_names):
            print(f"    {name}: {alphas[i]*100:.3f}%/mo")
        
        return {
            'GRS_statistic': GRS,
            'p_value': p_value,
            'N_factors': N,
            'T_months': T,
            'alphas': dict(zip(factor_names, alphas)),
            'reject_H0': p_value < 0.05
        }
    
    except Exception as e:
        print(f"  Error computing GRS test: {e}")
        return None


# =============================================================================
# SPANNING REGRESSIONS (Factor Alpha Tests)
# =============================================================================

def run_spanning_regressions(factor_returns_df, market_returns, rf_dict=None, nw_lags=6):
    """
    Run spanning regressions to test if each factor has alpha after controlling for other factors.
    
    For each factor F, tests:
    - CAPM:     F_t = α + β₁·MKT_t + ε_t
    - FF3:      F_t = α + β₁·MKT_t + β₂·SMB_t + β₃·HML_t + ε_t  
    - Carhart:  F_t = α + β₁·MKT_t + β₂·SMB_t + β₃·HML_t + β₄·WML_t + ε_t
    - Full:     F_t = α + β·(all other factors) + ε_t
    
    Parameters:
    -----------
    factor_returns_df : DataFrame with columns ['SMB', 'HML', 'WML', 'QMJ', 'IVOL', ...]
    market_returns : DataFrame with columns ['date', 'mkt_return_monthly']
    rf_dict : dict mapping dates to risk-free rates (optional, for excess returns)
    nw_lags : int, Newey-West lags for HAC standard errors
    
    Returns:
    --------
    spanning_results : DataFrame with alpha and t-stat for each factor under each model
    spanning_details : dict with detailed regression outputs
    """
    print("\n" + "="*70)
    print("SPANNING REGRESSIONS (Factor Alpha Tests)")
    print("="*70)
    
    if factor_returns_df is None or len(factor_returns_df) == 0:
        print("  No factor returns available")
        return None, None
    
    # Prepare market returns
    mkt_df = market_returns.set_index('date')['mkt_return_monthly']
    
    # Subtract risk-free rate from market if available
    if rf_dict:
        mkt_excess = []
        for date in mkt_df.index:
            rf = rf_dict.get(date, 0)
            mkt_excess.append(mkt_df.loc[date] - rf)
        mkt_series = pd.Series(mkt_excess, index=mkt_df.index, name='MKT')
    else:
        mkt_series = mkt_df.rename('MKT')
    
    # Align factor returns with market
    common_idx = factor_returns_df.index.intersection(mkt_series.index)
    
    if len(common_idx) < 36:
        print(f"  Insufficient overlapping observations: {len(common_idx)}")
        return None, None
    
    factor_df = factor_returns_df.loc[common_idx].copy()
    mkt_aligned = mkt_series.loc[common_idx]
    
    # Add MKT to the factor DataFrame for regressions
    all_factors = factor_df.copy()
    all_factors['MKT'] = mkt_aligned
    
    print(f"  Using {len(common_idx)} monthly observations")
    print(f"  Factors: {list(factor_df.columns)}")
    
    # Define factor models
    # Note: When testing a factor, we exclude it from RHS
    base_factors = ['MKT', 'SMB', 'HML', 'WML', 'QMJ', 'IVOL']
    available_factors = [f for f in base_factors if f in all_factors.columns]
    
    print(f"  Available factors for spanning: {available_factors}")
    
    # Results storage
    results_list = []
    details = {}
    
    # Factors to test (exclude MKT - we test our constructed factors)
    test_factors = [f for f in factor_df.columns if f != 'MKT']
    
    for test_factor in test_factors:
        print(f"\n  Testing {test_factor}...")
        
        y = all_factors[test_factor].values
        factor_results = {'Factor': test_factor}
        details[test_factor] = {}
        
        # Model 1: CAPM (just MKT)
        if 'MKT' in all_factors.columns:
            X_capm = sm.add_constant(all_factors['MKT'].values)
            try:
                model = sm.OLS(y, X_capm).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                alpha_capm = model.params[0] * 100  # Convert to %
                tstat_capm = model.tvalues[0]
                pval_capm = model.pvalues[0]
                factor_results['CAPM_α (%)'] = round(alpha_capm, 3)
                factor_results['CAPM_t'] = round(tstat_capm, 2)
                factor_results['CAPM_p'] = round(pval_capm, 4)
                details[test_factor]['CAPM'] = {
                    'alpha': alpha_capm, 't': tstat_capm, 'p': pval_capm,
                    'betas': dict(zip(['const', 'MKT'], model.params)),
                    'R2': model.rsquared
                }
                print(f"    CAPM: α={alpha_capm:.3f}%/mo (t={tstat_capm:.2f})")
            except Exception as e:
                print(f"    CAPM failed: {e}")
                factor_results['CAPM_α (%)'] = np.nan
                factor_results['CAPM_t'] = np.nan
        
        # Model 2: FF3 (MKT + SMB + HML)
        ff3_factors = ['MKT', 'SMB', 'HML']
        ff3_rhs = [f for f in ff3_factors if f in all_factors.columns and f != test_factor]
        
        if len(ff3_rhs) >= 1:
            X_ff3 = sm.add_constant(all_factors[ff3_rhs].values)
            try:
                model = sm.OLS(y, X_ff3).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                alpha_ff3 = model.params[0] * 100
                tstat_ff3 = model.tvalues[0]
                pval_ff3 = model.pvalues[0]
                factor_results['FF3_α (%)'] = round(alpha_ff3, 3)
                factor_results['FF3_t'] = round(tstat_ff3, 2)
                factor_results['FF3_p'] = round(pval_ff3, 4)
                details[test_factor]['FF3'] = {
                    'alpha': alpha_ff3, 't': tstat_ff3, 'p': pval_ff3,
                    'betas': dict(zip(['const'] + ff3_rhs, model.params)),
                    'R2': model.rsquared
                }
                print(f"    FF3:  α={alpha_ff3:.3f}%/mo (t={tstat_ff3:.2f})")
            except Exception as e:
                print(f"    FF3 failed: {e}")
                factor_results['FF3_α (%)'] = np.nan
                factor_results['FF3_t'] = np.nan
        
        # Model 3: Carhart 4-Factor (MKT + SMB + HML + WML)
        ff4_factors = ['MKT', 'SMB', 'HML', 'WML']
        ff4_rhs = [f for f in ff4_factors if f in all_factors.columns and f != test_factor]
        
        if len(ff4_rhs) >= 1:
            X_ff4 = sm.add_constant(all_factors[ff4_rhs].values)
            try:
                model = sm.OLS(y, X_ff4).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                alpha_ff4 = model.params[0] * 100
                tstat_ff4 = model.tvalues[0]
                pval_ff4 = model.pvalues[0]
                factor_results['Carhart_α (%)'] = round(alpha_ff4, 3)
                factor_results['Carhart_t'] = round(tstat_ff4, 2)
                factor_results['Carhart_p'] = round(pval_ff4, 4)
                details[test_factor]['Carhart'] = {
                    'alpha': alpha_ff4, 't': tstat_ff4, 'p': pval_ff4,
                    'betas': dict(zip(['const'] + ff4_rhs, model.params)),
                    'R2': model.rsquared
                }
                print(f"    Carhart: α={alpha_ff4:.3f}%/mo (t={tstat_ff4:.2f})")
            except Exception as e:
                print(f"    Carhart failed: {e}")
                factor_results['Carhart_α (%)'] = np.nan
                factor_results['Carhart_t'] = np.nan
        
        # Model 4: Full Model (all available factors except the one being tested)
        full_rhs = [f for f in available_factors if f != test_factor]
        
        if len(full_rhs) >= 1:
            X_full = sm.add_constant(all_factors[full_rhs].values)
            try:
                model = sm.OLS(y, X_full).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                alpha_full = model.params[0] * 100
                tstat_full = model.tvalues[0]
                pval_full = model.pvalues[0]
                factor_results['Full_α (%)'] = round(alpha_full, 3)
                factor_results['Full_t'] = round(tstat_full, 2)
                factor_results['Full_p'] = round(pval_full, 4)
                factor_results['Full_RHS'] = ', '.join(full_rhs)
                details[test_factor]['Full'] = {
                    'alpha': alpha_full, 't': tstat_full, 'p': pval_full,
                    'betas': dict(zip(['const'] + full_rhs, model.params)),
                    'R2': model.rsquared,
                    'rhs_factors': full_rhs
                }
                print(f"    Full: α={alpha_full:.3f}%/mo (t={tstat_full:.2f}), R²={model.rsquared:.3f}")
            except Exception as e:
                print(f"    Full failed: {e}")
                factor_results['Full_α (%)'] = np.nan
                factor_results['Full_t'] = np.nan
        
        results_list.append(factor_results)
    
    # Create summary DataFrame
    spanning_df = pd.DataFrame(results_list)
    
    # Reorder columns for cleaner output
    col_order = ['Factor', 
                 'CAPM_α (%)', 'CAPM_t', 'CAPM_p',
                 'FF3_α (%)', 'FF3_t', 'FF3_p',
                 'Carhart_α (%)', 'Carhart_t', 'Carhart_p',
                 'Full_α (%)', 'Full_t', 'Full_p', 'Full_RHS']
    spanning_df = spanning_df[[c for c in col_order if c in spanning_df.columns]]
    
    # Print summary table
    print("\n" + "-"*70)
    print("SPANNING REGRESSION SUMMARY")
    print("-"*70)
    print("\nAlpha (% per month) with Newey-West t-statistics:")
    print()
    
    summary_cols = ['Factor', 'CAPM_α (%)', 'CAPM_t', 'FF3_α (%)', 'FF3_t', 
                    'Carhart_α (%)', 'Carhart_t', 'Full_α (%)', 'Full_t']
    summary_cols = [c for c in summary_cols if c in spanning_df.columns]
    print(spanning_df[summary_cols].to_string(index=False))
    
    # Interpretation
    print("\n" + "-"*70)
    print("INTERPRETATION")
    print("-"*70)
    print("* p<0.10, ** p<0.05, *** p<0.01")
    print()
    
    for _, row in spanning_df.iterrows():
        factor = row['Factor']
        full_alpha = row.get('Full_α (%)', np.nan)
        full_t = row.get('Full_t', np.nan)
        full_p = row.get('Full_p', np.nan)
        
        if pd.notna(full_alpha) and pd.notna(full_t):
            sig = '***' if full_p < 0.01 else '**' if full_p < 0.05 else '*' if full_p < 0.10 else ''
            if abs(full_t) >= 1.96:
                print(f"  {factor}: α={full_alpha:.3f}%/mo (t={full_t:.2f}){sig} → Significant alpha, NOT redundant")
            else:
                print(f"  {factor}: α={full_alpha:.3f}%/mo (t={full_t:.2f}){sig} → No significant alpha, potentially redundant")
    
    return spanning_df, details


def create_spanning_regression_tables(spanning_df, details):
    """
    Create formatted tables for spanning regression results.
    
    Returns multiple DataFrames for different export formats.
    """
    if spanning_df is None or len(spanning_df) == 0:
        return {}
    
    tables = {}
    
    # Table 1: Alpha summary (compact)
    alpha_cols = ['Factor']
    for model in ['CAPM', 'FF3', 'Carhart', 'Full']:
        if f'{model}_α (%)' in spanning_df.columns:
            alpha_cols.extend([f'{model}_α (%)', f'{model}_t'])
    
    tables['Alpha_Summary'] = spanning_df[alpha_cols].copy()
    
    # Table 2: Full model details with betas
    if details:
        full_details = []
        for factor, model_results in details.items():
            if 'Full' in model_results:
                full = model_results['Full']
                row = {
                    'Factor': factor,
                    'Alpha (%)': round(full['alpha'], 3),
                    't-stat': round(full['t'], 2),
                    'p-value': round(full['p'], 4),
                    'R²': round(full['R2'], 3)
                }
                # Add beta coefficients
                for rhs_factor, beta in full['betas'].items():
                    if rhs_factor != 'const':
                        row[f'β_{rhs_factor}'] = round(beta, 3)
                full_details.append(row)
        
        if full_details:
            tables['Full_Model_Details'] = pd.DataFrame(full_details)
    
    # Table 3: Model progression (how alpha changes as controls added)
    progression = []
    for _, row in spanning_df.iterrows():
        prog_row = {'Factor': row['Factor']}
        for model in ['CAPM', 'FF3', 'Carhart', 'Full']:
            alpha_col = f'{model}_α (%)'
            if alpha_col in row:
                prog_row[model] = row[alpha_col]
        progression.append(prog_row)
    
    tables['Alpha_Progression'] = pd.DataFrame(progression)
    
    return tables


# =============================================================================
# QUINTILE PORTFOLIO ALPHAS
# =============================================================================

def calculate_quintile_alphas(quantile_returns_dict, market_returns, factor_returns_df, 
                               rf_dict=None, nw_lags=6):
    """
    Calculate CAPM, FF3, and Carhart alphas for each quintile portfolio.
    
    This shows whether the factor premium comes from:
    - Long leg outperforming (Q1 or Q5 has positive alpha)
    - Short leg underperforming (Q1 or Q5 has negative alpha)
    - Both
    
    Parameters:
    -----------
    quantile_returns_dict : dict of DataFrames with quintile returns for each factor
    market_returns : DataFrame with ['date', 'mkt_return_monthly']
    factor_returns_df : DataFrame with SMB, HML, WML columns for FF3/Carhart
    rf_dict : dict mapping dates to risk-free rates
    nw_lags : int, Newey-West lags
    
    Returns:
    --------
    quintile_alphas_df : DataFrame with alpha statistics for each quintile
    """
    print("\n" + "="*70)
    print("QUINTILE PORTFOLIO ALPHAS")
    print("="*70)
    
    if not quantile_returns_dict:
        print("  No quantile returns available")
        return None
    
    # Prepare market returns
    mkt_df = market_returns.set_index('date')['mkt_return_monthly']
    
    # Subtract risk-free rate from market if available
    if rf_dict:
        mkt_excess = pd.Series(index=mkt_df.index, dtype=float)
        for date in mkt_df.index:
            rf = rf_dict.get(date, 0)
            mkt_excess.loc[date] = mkt_df.loc[date] - rf
        mkt_series = mkt_excess.rename('MKT')
    else:
        mkt_series = mkt_df.rename('MKT')
    
    results_list = []
    
    for factor_name, port_ret_df in quantile_returns_dict.items():
        print(f"\n  {factor_name}:")
        
        if port_ret_df is None or len(port_ret_df) == 0:
            continue
        
        # Pivot to get quintile returns by date
        pivot = port_ret_df.pivot(index='date', columns='quantile', values='return')
        
        for q in sorted(pivot.columns):
            q_returns = pivot[q].dropna()
            
            # Subtract risk-free rate from quintile returns (excess returns)
            if rf_dict:
                q_excess = pd.Series(index=q_returns.index, dtype=float)
                for date in q_returns.index:
                    rf = rf_dict.get(date, 0)
                    q_excess.loc[date] = q_returns.loc[date] - rf
                q_returns = q_excess
            
            # Align with market and factors
            common_idx = q_returns.index.intersection(mkt_series.index)
            
            if len(common_idx) < 36:
                continue
            
            y = q_returns.loc[common_idx].values
            mkt_aligned = mkt_series.loc[common_idx]
            
            result_row = {
                'Factor': factor_name,
                'Quintile': int(q),
                'Mean (%)': round(q_returns.mean() * 100, 3),
                'Std (%)': round(q_returns.std() * 100, 3),
                'N_Months': len(common_idx)
            }
            
            # Model 1: CAPM
            X_capm = sm.add_constant(mkt_aligned.values)
            try:
                model = sm.OLS(y, X_capm).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                result_row['CAPM_α (%)'] = round(model.params[0] * 100, 3)
                result_row['CAPM_t'] = round(model.tvalues[0], 2)
                result_row['CAPM_β_MKT'] = round(model.params[1], 3)
            except:
                result_row['CAPM_α (%)'] = np.nan
                result_row['CAPM_t'] = np.nan
            
            # Model 2: FF3 (if SMB, HML available)
            if factor_returns_df is not None and 'SMB' in factor_returns_df.columns and 'HML' in factor_returns_df.columns:
                ff3_idx = common_idx.intersection(factor_returns_df.index)
                if len(ff3_idx) >= 36:
                    y_ff3 = q_returns.loc[ff3_idx].values
                    X_ff3_data = pd.DataFrame({
                        'MKT': mkt_series.loc[ff3_idx],
                        'SMB': factor_returns_df.loc[ff3_idx, 'SMB'],
                        'HML': factor_returns_df.loc[ff3_idx, 'HML']
                    })
                    X_ff3 = sm.add_constant(X_ff3_data.values)
                    try:
                        model = sm.OLS(y_ff3, X_ff3).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                        result_row['FF3_α (%)'] = round(model.params[0] * 100, 3)
                        result_row['FF3_t'] = round(model.tvalues[0], 2)
                    except:
                        result_row['FF3_α (%)'] = np.nan
                        result_row['FF3_t'] = np.nan
            
            # Model 3: Carhart 4-Factor (if WML also available)
            if factor_returns_df is not None and 'WML' in factor_returns_df.columns:
                ff4_idx = common_idx.intersection(factor_returns_df.index)
                if len(ff4_idx) >= 36 and 'SMB' in factor_returns_df.columns and 'HML' in factor_returns_df.columns:
                    y_ff4 = q_returns.loc[ff4_idx].values
                    X_ff4_data = pd.DataFrame({
                        'MKT': mkt_series.loc[ff4_idx],
                        'SMB': factor_returns_df.loc[ff4_idx, 'SMB'],
                        'HML': factor_returns_df.loc[ff4_idx, 'HML'],
                        'WML': factor_returns_df.loc[ff4_idx, 'WML']
                    })
                    X_ff4 = sm.add_constant(X_ff4_data.values)
                    try:
                        model = sm.OLS(y_ff4, X_ff4).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
                        result_row['Carhart_α (%)'] = round(model.params[0] * 100, 3)
                        result_row['Carhart_t'] = round(model.tvalues[0], 2)
                    except:
                        result_row['Carhart_α (%)'] = np.nan
                        result_row['Carhart_t'] = np.nan
            
            results_list.append(result_row)
            
            # Print summary
            capm_alpha = result_row.get('CAPM_α (%)', np.nan)
            capm_t = result_row.get('CAPM_t', np.nan)
            if pd.notna(capm_alpha):
                sig = '***' if abs(capm_t) > 2.58 else '**' if abs(capm_t) > 1.96 else '*' if abs(capm_t) > 1.65 else ''
                print(f"    Q{int(q)}: Mean={result_row['Mean (%)']:.2f}%, CAPM α={capm_alpha:.3f}% (t={capm_t:.2f}){sig}")
    
    if not results_list:
        return None
    
    quintile_alphas_df = pd.DataFrame(results_list)
    
    # Reorder columns
    col_order = ['Factor', 'Quintile', 'Mean (%)', 'Std (%)', 'N_Months',
                 'CAPM_α (%)', 'CAPM_t', 'CAPM_β_MKT',
                 'FF3_α (%)', 'FF3_t',
                 'Carhart_α (%)', 'Carhart_t']
    quintile_alphas_df = quintile_alphas_df[[c for c in col_order if c in quintile_alphas_df.columns]]
    
    # Print interpretation
    print("\n" + "-"*70)
    print("SOURCE OF PREMIUM ANALYSIS")
    print("-"*70)
    
    for factor in quintile_alphas_df['Factor'].unique():
        factor_data = quintile_alphas_df[quintile_alphas_df['Factor'] == factor]
        
        if len(factor_data) < 2:
            continue
        
        q1_alpha = factor_data[factor_data['Quintile'] == 1]['CAPM_α (%)'].values
        q5_alpha = factor_data[factor_data['Quintile'] == 5]['CAPM_α (%)'].values
        
        if len(q1_alpha) > 0 and len(q5_alpha) > 0:
            q1_alpha = q1_alpha[0]
            q5_alpha = q5_alpha[0]
            
            print(f"\n  {factor}:")
            print(f"    Q1 (Long) CAPM α: {q1_alpha:.3f}%/mo")
            print(f"    Q5 (Short) CAPM α: {q5_alpha:.3f}%/mo")
            
            if q1_alpha > 0 and q5_alpha < 0:
                print(f"    → Premium from BOTH: Long outperforms AND Short underperforms")
            elif q1_alpha > 0:
                print(f"    → Premium mainly from LONG leg (Q1 outperformance)")
            elif q5_alpha < 0:
                print(f"    → Premium mainly from SHORT leg (Q5 underperformance)")
            else:
                print(f"    → Unclear source (both positive or both negative alpha)")
    
    return quintile_alphas_df


# =============================================================================
# INFORMATION RATIO, MAX DRAWDOWN, TURNOVER, INDUSTRY NEUTRALITY
# =============================================================================

def calculate_factor_risk_metrics(factor_returns_df, market_returns, rf_dict=None, nw_lags=6):
    """
    Calculate comprehensive risk metrics for each factor:
    - Information Ratio (IR = alpha / tracking error)
    - Maximum Drawdown
    - Calmar Ratio (annualized return / max drawdown)
    
    Parameters:
    -----------
    factor_returns_df : DataFrame with factor return columns
    market_returns : DataFrame with ['date', 'mkt_return_monthly']
    rf_dict : dict mapping dates to risk-free rates
    nw_lags : int, Newey-West lags
    
    Returns:
    --------
    risk_metrics_df : DataFrame with risk metrics for each factor
    drawdown_details : dict with drawdown time series for each factor
    """
    print("\n" + "="*70)
    print("FACTOR RISK METRICS")
    print("="*70)
    
    if factor_returns_df is None or len(factor_returns_df) == 0:
        print("  No factor returns available")
        return None, None
    
    # Prepare market returns
    mkt_df = market_returns.set_index('date')['mkt_return_monthly']
    
    # Subtract risk-free rate from market if available
    if rf_dict:
        mkt_excess = pd.Series(index=mkt_df.index, dtype=float)
        for date in mkt_df.index:
            rf = rf_dict.get(date, 0)
            mkt_excess.loc[date] = mkt_df.loc[date] - rf
        mkt_series = mkt_excess
    else:
        mkt_series = mkt_df
    
    results = []
    drawdown_details = {}
    
    for factor in factor_returns_df.columns:
        print(f"\n  {factor}:")
        
        factor_ret = factor_returns_df[factor].dropna()
        
        if len(factor_ret) < 24:
            continue
        
        # Align with market
        common_idx = factor_ret.index.intersection(mkt_series.index)
        if len(common_idx) < 24:
            continue
        
        y = factor_ret.loc[common_idx].values
        X = sm.add_constant(mkt_series.loc[common_idx].values)
        
        result_row = {'Factor': factor}
        
        # Basic statistics
        mean_ret = factor_ret.mean()
        std_ret = factor_ret.std()
        result_row['Mean (%/mo)'] = round(mean_ret * 100, 3)
        result_row['Std (%/mo)'] = round(std_ret * 100, 3)
        result_row['Sharpe (ann)'] = round(mean_ret / std_ret * np.sqrt(12), 3) if std_ret > 0 else np.nan
        
        # CAPM regression for Information Ratio
        try:
            model = sm.OLS(y, X).fit(cov_type='HAC', cov_kwds={'maxlags': nw_lags})
            alpha = model.params[0]
            tracking_error = np.std(model.resid)  # Residual standard deviation
            
            # Information Ratio = alpha / tracking error (annualized)
            ir = (alpha / tracking_error) * np.sqrt(12) if tracking_error > 0 else np.nan
            
            result_row['Alpha (%/mo)'] = round(alpha * 100, 3)
            result_row['Alpha_t'] = round(model.tvalues[0], 2)
            result_row['Tracking_Error (%/mo)'] = round(tracking_error * 100, 3)
            result_row['Info_Ratio (ann)'] = round(ir, 3)
            
            print(f"    Alpha: {alpha*100:.3f}%/mo, Tracking Error: {tracking_error*100:.2f}%")
            print(f"    Information Ratio: {ir:.3f}")
        except Exception as e:
            print(f"    CAPM regression failed: {e}")
            result_row['Info_Ratio (ann)'] = np.nan
        
        # Maximum Drawdown
        cumulative = (1 + factor_ret).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max
        max_dd = drawdown.min()
        
        # Find drawdown period
        max_dd_date = drawdown.idxmin()
        peak_date = cumulative.loc[:max_dd_date].idxmax()
        
        # Find recovery date (if any)
        post_trough = cumulative.loc[max_dd_date:]
        recovery_mask = post_trough >= cumulative.loc[peak_date]
        recovery_date = recovery_mask.idxmax() if recovery_mask.any() else None
        
        result_row['Max_Drawdown (%)'] = round(max_dd * 100, 2)
        result_row['DD_Peak'] = peak_date.strftime('%Y-%m') if hasattr(peak_date, 'strftime') else str(peak_date)
        result_row['DD_Trough'] = max_dd_date.strftime('%Y-%m') if hasattr(max_dd_date, 'strftime') else str(max_dd_date)
        result_row['DD_Recovery'] = recovery_date.strftime('%Y-%m') if recovery_date and hasattr(recovery_date, 'strftime') else 'Not recovered'
        
        # Calmar Ratio (annualized return / max drawdown)
        ann_return = mean_ret * 12
        calmar = abs(ann_return / max_dd) if max_dd != 0 else np.nan
        result_row['Calmar_Ratio'] = round(calmar, 3)
        
        print(f"    Max Drawdown: {max_dd*100:.2f}% ({result_row['DD_Peak']} to {result_row['DD_Trough']})")
        print(f"    Calmar Ratio: {calmar:.3f}")
        
        results.append(result_row)
        
        # Store drawdown series for potential plotting
        drawdown_details[factor] = {
            'cumulative': cumulative,
            'drawdown': drawdown,
            'max_dd': max_dd,
            'peak_date': peak_date,
            'trough_date': max_dd_date,
            'recovery_date': recovery_date
        }
    
    risk_metrics_df = pd.DataFrame(results)
    
    # Reorder columns
    col_order = ['Factor', 'Mean (%/mo)', 'Std (%/mo)', 'Sharpe (ann)',
                 'Alpha (%/mo)', 'Alpha_t', 'Tracking_Error (%/mo)', 'Info_Ratio (ann)',
                 'Max_Drawdown (%)', 'DD_Peak', 'DD_Trough', 'DD_Recovery', 'Calmar_Ratio']
    risk_metrics_df = risk_metrics_df[[c for c in col_order if c in risk_metrics_df.columns]]
    
    # Print summary table
    print("\n" + "-"*70)
    print("RISK METRICS SUMMARY")
    print("-"*70)
    summary_cols = ['Factor', 'Sharpe (ann)', 'Info_Ratio (ann)', 'Max_Drawdown (%)', 'Calmar_Ratio']
    print(risk_metrics_df[[c for c in summary_cols if c in risk_metrics_df.columns]].to_string(index=False))
    
    return risk_metrics_df, drawdown_details


def calculate_turnover_analysis(monthly_df, characteristics=['market_cap', 'bm', 'momentum', 'gp', 'ivol'], 
                                 n_quantiles=5):
    """
    Calculate portfolio turnover - how often stocks move between quintiles.
    
    Turnover = % of stocks that change quintile from month t to month t+1
    
    Parameters:
    -----------
    monthly_df : DataFrame with stock characteristics
    characteristics : list of characteristic columns to analyze
    n_quantiles : number of quantiles
    
    Returns:
    --------
    turnover_df : DataFrame with turnover statistics
    transition_matrices : dict of transition matrices for each characteristic
    """
    print("\n" + "="*70)
    print("TURNOVER ANALYSIS")
    print("="*70)
    
    if monthly_df is None or len(monthly_df) == 0:
        print("  No data available")
        return None, None
    
    results = []
    transition_matrices = {}
    
    for char in characteristics:
        if char not in monthly_df.columns:
            print(f"  {char}: Column not found, skipping")
            continue
        
        print(f"\n  {char}:")
        
        df = monthly_df[['co_code', 'date', char]].dropna().copy()
        
        if len(df) < 1000:
            print(f"    Insufficient data")
            continue
        
        # Assign quintiles each month
        df['quintile'] = df.groupby('date')[char].transform(
            lambda x: pd.qcut(x, n_quantiles, labels=range(1, n_quantiles+1), duplicates='drop')
            if len(x) >= n_quantiles else np.nan
        )
        df = df.dropna(subset=['quintile'])
        df['quintile'] = df['quintile'].astype(int)
        
        # Sort and get next month's quintile
        df = df.sort_values(['co_code', 'date'])
        df['next_quintile'] = df.groupby('co_code')['quintile'].shift(-1)
        df['next_date'] = df.groupby('co_code')['date'].shift(-1)
        
        # Only keep consecutive months
        df['month_diff'] = (df['next_date'] - df['date']).dt.days
        df = df[(df['month_diff'] > 20) & (df['month_diff'] < 45)]  # ~1 month apart
        df = df.dropna(subset=['next_quintile'])
        df['next_quintile'] = df['next_quintile'].astype(int)
        
        if len(df) < 100:
            print(f"    Insufficient transition data")
            continue
        
        # Calculate turnover
        df['changed'] = (df['quintile'] != df['next_quintile']).astype(int)
        
        # Overall turnover
        overall_turnover = df['changed'].mean() * 100
        
        # Turnover by quintile
        turnover_by_q = df.groupby('quintile')['changed'].mean() * 100
        
        # Monthly turnover
        monthly_turnover = df.groupby('date')['changed'].mean() * 100
        
        # Transition matrix
        transition = pd.crosstab(df['quintile'], df['next_quintile'], normalize='index') * 100
        transition_matrices[char] = transition
        
        # Average stay rate (diagonal)
        stay_rate = np.diag(transition.values).mean()
        
        result_row = {
            'Characteristic': char,
            'Overall_Turnover (%)': round(overall_turnover, 2),
            'Stay_Rate (%)': round(stay_rate, 2),
            'Q1_Turnover (%)': round(turnover_by_q.get(1, np.nan), 2),
            'Q5_Turnover (%)': round(turnover_by_q.get(n_quantiles, np.nan), 2),
            'Monthly_Turnover_Std': round(monthly_turnover.std(), 2),
            'N_Transitions': len(df)
        }
        results.append(result_row)
        
        print(f"    Overall Turnover: {overall_turnover:.1f}% (Stay Rate: {stay_rate:.1f}%)")
        print(f"    Q1 Turnover: {turnover_by_q.get(1, np.nan):.1f}%, Q5 Turnover: {turnover_by_q.get(n_quantiles, np.nan):.1f}%")
    
    turnover_df = pd.DataFrame(results)
    
    if len(turnover_df) > 0:
        print("\n" + "-"*70)
        print("TURNOVER SUMMARY")
        print("-"*70)
        print(turnover_df.to_string(index=False))
        
        print("\n  Interpretation:")
        print("    - Low turnover (< 30%) → Characteristics are persistent")
        print("    - High turnover (> 50%) → Characteristics are noisy/transient")
        print("    - Stay rate shows % of stocks remaining in same quintile")
    
    return turnover_df, transition_matrices


def calculate_industry_neutrality(monthly_df, factor_returns_df, industry_col='industry_code',
                                   characteristics=['market_cap', 'bm', 'momentum', 'gp', 'ivol'],
                                   n_quantiles=5, weight_type='vw'):
    """
    Test if factor returns are driven by industry bets.
    
    Method:
    1. Calculate industry-neutral factor returns (within-industry quintiles)
    2. Compare to unconditional factor returns
    3. If similar → Factor is NOT driven by industry bets
    4. If different → Factor may be capturing industry effects
    
    Parameters:
    -----------
    monthly_df : DataFrame with stock data including industry classification
    factor_returns_df : DataFrame with unconditional factor returns
    industry_col : column name for industry classification
    characteristics : list of characteristics to test
    n_quantiles : number of quantiles
    weight_type : 'vw' or 'ew'
    
    Returns:
    --------
    neutrality_results : DataFrame comparing neutral vs unconditional returns
    neutral_factor_returns : DataFrame with industry-neutral factor returns
    """
    print("\n" + "="*70)
    print("INDUSTRY NEUTRALITY TESTS")
    print("="*70)
    
    if monthly_df is None or len(monthly_df) == 0:
        print("  No data available")
        return None, None
    
    # Check if industry column exists
    if industry_col not in monthly_df.columns:
        # Try to find industry column
        potential_cols = [c for c in monthly_df.columns if 'industry' in c.lower() or 'sector' in c.lower()]
        if potential_cols:
            industry_col = potential_cols[0]
            print(f"  Using '{industry_col}' as industry column")
        else:
            print(f"  Industry column not found. Cannot perform industry neutrality test.")
            return None, None
    
    results = []
    neutral_returns = {}
    
    for char in characteristics:
        if char not in monthly_df.columns:
            continue
        
        print(f"\n  Testing {char}...")
        
        df = monthly_df[['co_code', 'date', char, 'return_1m', 'market_cap', industry_col]].dropna().copy()
        
        if len(df) < 1000:
            print(f"    Insufficient data")
            continue
        
        # Count industries
        n_industries = df[industry_col].nunique()
        print(f"    Industries: {n_industries}")
        
        if n_industries < 3:
            print(f"    Too few industries for neutrality test")
            continue
        
        # Assign WITHIN-INDUSTRY quintiles using apply (not transform)
        def assign_quintiles(group):
            """Assign quintiles within each industry-month group."""
            if len(group) < n_quantiles:
                group['neutral_quintile'] = np.nan
            else:
                try:
                    group['neutral_quintile'] = pd.qcut(group[char], n_quantiles, labels=range(1, n_quantiles+1), duplicates='drop')
                except ValueError:
                    group['neutral_quintile'] = np.nan
            return group
        
        df = df.groupby(['date', industry_col], group_keys=False).apply(assign_quintiles)
        
        df = df.dropna(subset=['neutral_quintile'])
        if len(df) == 0:
            print(f"    No valid quintile assignments")
            continue
        df['neutral_quintile'] = df['neutral_quintile'].astype(int)
        
        # Calculate industry-neutral portfolio returns
        df = df.sort_values(['co_code', 'date'])
        df['fwd_return'] = df.groupby('co_code')['return_1m'].shift(-1)
        df = df.dropna(subset=['fwd_return'])
        
        if len(df) < 500:
            print(f"    Insufficient data after filtering")
            continue
        
        # Calculate portfolio returns
        if weight_type == 'vw':
            df['weight'] = df.groupby(['date', 'neutral_quintile'])['market_cap'].transform(
                lambda x: x / x.sum()
            )
        else:
            df['weight'] = df.groupby(['date', 'neutral_quintile'])['market_cap'].transform(
                lambda x: 1.0 / len(x)
            )
        
        df['weighted_return'] = df['weight'] * df['fwd_return']
        
        port_ret = df.groupby(['date', 'neutral_quintile'])['weighted_return'].sum().reset_index()
        port_ret.columns = ['date', 'quantile', 'return']
        
        # Calculate long-short return
        pivot = port_ret.pivot(index='date', columns='quantile', values='return')
        
        # Determine long/short legs (same logic as main factor construction)
        if char in ['market_cap']:  # SMB: long small (Q1), short big (Q5)
            long_q, short_q = 1, n_quantiles
        else:  # HML, WML, QMJ: long high (Q5), short low (Q1); IVOL: long low (Q1), short high (Q5)
            if char == 'ivol':
                long_q, short_q = 1, n_quantiles
            else:
                long_q, short_q = n_quantiles, 1
        
        if long_q not in pivot.columns or short_q not in pivot.columns:
            print(f"    Missing quintiles in neutral portfolios")
            continue
        
        neutral_factor = (pivot[long_q] - pivot[short_q]).dropna()
        neutral_returns[char] = neutral_factor
        
        # Compare to unconditional factor
        factor_name_map = {
            'market_cap': 'SMB', 'log_size': 'SMB',
            'bm': 'HML',
            'momentum': 'WML',
            'gp': 'QMJ',
            'ivol': 'IVOL'
        }
        
        unconditional_name = factor_name_map.get(char, char.upper())
        
        if factor_returns_df is not None and unconditional_name in factor_returns_df.columns:
            uncond_factor = factor_returns_df[unconditional_name]
            
            # Align dates
            common_idx = neutral_factor.index.intersection(uncond_factor.index)
            
            if len(common_idx) >= 36:
                neutral_mean = neutral_factor.loc[common_idx].mean() * 100
                uncond_mean = uncond_factor.loc[common_idx].mean() * 100
                
                # Calculate correlation
                corr = neutral_factor.loc[common_idx].corr(uncond_factor.loc[common_idx])
                
                # T-test for difference
                diff = neutral_factor.loc[common_idx] - uncond_factor.loc[common_idx]
                diff_mean = diff.mean() * 100
                diff_t = diff.mean() / (diff.std() / np.sqrt(len(diff))) if diff.std() > 0 else np.nan
                
                result_row = {
                    'Characteristic': char,
                    'Factor': unconditional_name,
                    'Unconditional_Mean (%/mo)': round(uncond_mean, 3),
                    'Industry_Neutral_Mean (%/mo)': round(neutral_mean, 3),
                    'Difference (%/mo)': round(diff_mean, 3),
                    'Diff_t-stat': round(diff_t, 2),
                    'Correlation': round(corr, 3),
                    'N_Months': len(common_idx)
                }
                results.append(result_row)
                
                print(f"    Unconditional: {uncond_mean:.3f}%/mo")
                print(f"    Industry-Neutral: {neutral_mean:.3f}%/mo")
                print(f"    Correlation: {corr:.3f}")
                
                if abs(diff_t) < 1.96 and corr > 0.7:
                    print(f"    → Factor is NOT driven by industry bets (similar returns, high corr)")
                elif corr < 0.5:
                    print(f"    → Factor MAY be capturing industry effects (low correlation)")
                else:
                    print(f"    → Mixed evidence")
    
    neutrality_df = pd.DataFrame(results) if results else None
    neutral_returns_df = pd.DataFrame(neutral_returns) if neutral_returns else None
    
    if neutrality_df is not None and len(neutrality_df) > 0:
        print("\n" + "-"*70)
        print("INDUSTRY NEUTRALITY SUMMARY")
        print("-"*70)
        print(neutrality_df.to_string(index=False))
        
        print("\n  Interpretation:")
        print("    - High correlation (>0.7) + Similar means → Factor NOT driven by industry")
        print("    - Low correlation (<0.5) → Factor may be capturing industry bets")
        print("    - Significant difference → Industry matters for this factor")
    
    return neutrality_df, neutral_returns_df


# =============================================================================
# DATA LOADING FUNCTIONS
# =============================================================================

def load_industry_data():
    """Load industry classification."""
    print("\n" + "="*70)
    print("STEP 1: LOADING INDUSTRY DATA")
    print("="*70)
    
    df = pd.read_csv(CONFIG['industry_file'], sep='|', dtype=str)
    df = df.rename(columns=INDUSTRY_COLS)
    
    df['co_code'] = pd.to_numeric(df['co_code'], errors='coerce')
    df['industry_type'] = pd.to_numeric(df['industry_type'], errors='coerce')
    
    # Check for duplicates
    df = check_duplicates(df, ['co_code'])
    
    non_fin = set(df[df['industry_type'] == 1]['co_code'].dropna().unique())
    all_companies = set(df['co_code'].dropna().unique())
    
    print(f"  Total companies: {len(all_companies):,}")
    print(f"  Non-financial: {len(non_fin):,}")
    print(f"  Financial: {len(all_companies) - len(non_fin):,}")
    
    return non_fin, all_companies


def load_detailed_industry_data():
    """Load detailed industry classification for industry neutrality tests."""
    print("\n" + "="*70)
    print("LOADING DETAILED INDUSTRY DATA")
    print("="*70)
    
    if 'industry_detail_file' not in CONFIG or not os.path.exists(CONFIG['industry_detail_file']):
        print("  Industry detail file not found - skipping")
        return None
    
    df = pd.read_csv(CONFIG['industry_detail_file'], sep='|', dtype=str)
    
    df['co_code'] = pd.to_numeric(df['co_code'], errors='coerce')
    
    # Create sector code from first 8 digits of industry group code (gives ~38 sectors)
    df['sector_code'] = df['co_industry_gp_code'].str[:8]
    
    # Also keep industry name for reference
    df = df[['co_code', 'co_industry_name', 'sector_code']].dropna(subset=['co_code'])
    
    # Check for duplicates and keep first
    df = df.drop_duplicates(subset=['co_code'], keep='first')
    
    n_sectors = df['sector_code'].nunique()
    n_industries = df['co_industry_name'].nunique()
    
    print(f"  Companies with industry data: {len(df):,}")
    print(f"  Unique sectors (8-digit code): {n_sectors}")
    print(f"  Unique industries (detailed): {n_industries}")
    
    # Show top sectors
    print(f"\n  Top 10 sectors by company count:")
    for sector, count in df['sector_code'].value_counts().head(10).items():
        print(f"    {sector}: {count} companies")
    
    return df


def load_listing_dates():
    """Load first trading dates for IPO filter."""
    print("\n" + "="*70)
    print("STEP 2: LOADING LISTING & DELISTING DATA")
    print("="*70)
    
    df = pd.read_csv(CONFIG['delisting_file'], sep='|', dtype=str)
    df = df.rename(columns=DELIST_COLS)
    
    df['co_code'] = pd.to_numeric(df['co_code'], errors='coerce')
    
    for col in ['nse_first_date', 'bse_first_date', 'nse_delist_date', 'bse_delist_date']:
        df[col] = pd.to_datetime(df[col], format='%Y%m%d', errors='coerce')
    
    # First listing date (earliest of NSE/BSE)
    df['first_traded_date'] = df[['nse_first_date', 'bse_first_date']].min(axis=1)
    
    # Delisting date (earliest)
    df['delist_date'] = df[['nse_delist_date', 'bse_delist_date']].min(axis=1)
    
    # IPO exclusion end date (6 months after listing)
    df['ipo_exclusion_end'] = df['first_traded_date'] + pd.DateOffset(months=CONFIG['ipo_exclusion_months'])
    
    print(f"  Companies with listing dates: {df['first_traded_date'].notna().sum():,}")
    print(f"  Companies with delisting dates: {df['delist_date'].notna().sum():,}")
    print(f"  IPO exclusion period: {CONFIG['ipo_exclusion_months']} months")
    
    listing_df = df[['co_code', 'first_traded_date', 'ipo_exclusion_end']].dropna(subset=['first_traded_date'])
    delist_df = df[df['delist_date'].notna()][['co_code', 'delist_date']]
    
    return listing_df, delist_df


def load_fundamentals():
    """Load fundamentals including Novy-Marx data."""
    print("\n" + "="*70)
    print("STEP 3: LOADING FUNDAMENTALS")
    print("="*70)
    
    # Basic fundamentals
    print("\n  Loading basic fundamentals...")
    fund_df = pd.read_csv(CONFIG['fundamentals_file'], sep='|', dtype=str)
    fund_df = fund_df.rename(columns=FUND_COLS)
    
    fund_df['fiscal_year_end'] = pd.to_datetime(fund_df['fiscal_year_end'], 
                                                 format='%Y%m%d', errors='coerce')
    fund_df['fiscal_year'] = fund_df['fiscal_year_end'].dt.year
    fund_df['co_code'] = pd.to_numeric(fund_df['co_code'], errors='coerce')
    
    for col in ['fiscal_months', 'total_capital', 'reserves', 'roe']:
        fund_df[col] = pd.to_numeric(fund_df[col].replace('NA', None), errors='coerce')
    
    fund_df['book_value'] = fund_df['total_capital'] + fund_df['reserves']
    fund_df['roe'] = fund_df['roe'] / 100
    fund_df = fund_df[fund_df['fiscal_months'] == 12].copy()
    
    # Check duplicates
    fund_df = check_duplicates(fund_df, ['co_code', 'fiscal_year'])
    
    print(f"    Observations: {len(fund_df):,}")
    print(f"    Book Value available: {fund_df['book_value'].notna().sum():,}")
    print(f"    Book Value > 0: {(fund_df['book_value'] > 0).sum():,}")
    
    # Novy-Marx fundamentals
    print("\n  Loading Novy-Marx fundamentals...")
    nm_df = pd.read_csv(CONFIG['novymarx_file'], sep='|', dtype=str)
    nm_df = nm_df.rename(columns=NOVYMARX_COLS)
    
    nm_df['fiscal_year_end'] = pd.to_datetime(nm_df['fiscal_year_end'], 
                                               format='%Y%m%d', errors='coerce')
    nm_df['fiscal_year'] = nm_df['fiscal_year_end'].dt.year
    nm_df['co_code'] = pd.to_numeric(nm_df['co_code'], errors='coerce')
    
    for col in ['fiscal_months', 'revenue', 'raw_materials', 'packaging', 
                'purchase_fg', 'power_fuel', 'total_assets']:
        nm_df[col] = pd.to_numeric(nm_df[col].replace('NA', None), errors='coerce')
    
    nm_df = nm_df[nm_df['fiscal_months'] == 12].copy()
    
    nm_df['cogs'] = (nm_df['raw_materials'].fillna(0) + 
                    nm_df['packaging'].fillna(0) + 
                    nm_df['purchase_fg'].fillna(0) + 
                    nm_df['power_fuel'].fillna(0))
    nm_df['gross_profit'] = nm_df['revenue'] - nm_df['cogs']
    nm_df['gross_profitability'] = np.where(
        (nm_df['total_assets'] > 0) & (nm_df['revenue'].notna()),
        nm_df['gross_profit'] / nm_df['total_assets'],
        np.nan
    )
    
    # Check duplicates
    nm_df = check_duplicates(nm_df, ['co_code', 'fiscal_year'])
    
    print(f"    Observations: {len(nm_df):,}")
    print(f"    Gross Profitability available: {nm_df['gross_profitability'].notna().sum():,}")
    
    # Merge
    fund_df = fund_df.merge(
        nm_df[['co_code', 'fiscal_year', 'gross_profitability', 'total_assets']],
        on=['co_code', 'fiscal_year'],
        how='outer'
    )
    
    # Winsorize
    fund_df['roe'] = winsorize(fund_df['roe'], 0.01, 0.99)
    fund_df['gross_profitability'] = winsorize(fund_df['gross_profitability'], 0.01, 0.99)
    
    print(f"\n  Combined fundamentals: {len(fund_df):,}")
    
    return fund_df


def process_price_data():
    """Process daily price data."""
    print("\n" + "="*70)
    print("STEP 4: PROCESSING PRICE DATA")
    print("="*70)
    
    file_size = os.path.getsize(CONFIG['price_file']) / (1024**3)
    print(f"  File size: {file_size:.2f} GB")
    print(f"  Return format: Converting from gross (1+r) to net (r)")
    print(f"  Extreme return cap: ±{CONFIG['extreme_return_cap']*100:.0f}%")
    
    monthly_data = []
    daily_data = []
    
    chunk_num = 0
    total_rows = 0
    buffer_start = pd.Timestamp('1999-01-01')
    start_time = datetime.now()
    
    return_stats = {'sum': 0, 'count': 0, 'capped': 0}
    
    for chunk in pd.read_csv(CONFIG['price_file'], sep='|', dtype=str, 
                              chunksize=CONFIG['chunk_size']):
        chunk_num += 1
        total_rows += len(chunk)
        
        if chunk_num % 5 == 0:
            elapsed = (datetime.now() - start_time).seconds
            print(f"    Chunk {chunk_num}: {total_rows:,} rows ({elapsed}s)")
        
        chunk = chunk.rename(columns=PRICE_COLS)
        chunk['date'] = pd.to_datetime(chunk['date'], format='%Y%m%d', errors='coerce')
        chunk = chunk[(chunk['date'] >= buffer_start) & 
                      (chunk['date'] <= CONFIG['end_date'])]
        
        if len(chunk) == 0:
            continue
        
        chunk['co_code'] = pd.to_numeric(chunk['co_code'], errors='coerce')
        
        for col in ['bse_price', 'nse_price', 'bse_return', 'nse_return', 
                    'bse_mcap', 'nse_mcap']:
            chunk[col] = pd.to_numeric(chunk[col].replace('NA', None), errors='coerce')
        
        # Convert gross returns to net returns
        chunk['bse_return'] = chunk['bse_return'] - 1
        chunk['nse_return'] = chunk['nse_return'] - 1
        
        chunk['close_price'] = chunk['bse_price'].fillna(chunk['nse_price'])
        chunk['daily_return'] = chunk['bse_return'].fillna(chunk['nse_return'])
        chunk['market_cap'] = chunk['bse_mcap'].fillna(chunk['nse_mcap'])
        
        # Cap extreme daily returns at ±100% (for daily, use same cap)
        daily_cap = CONFIG['extreme_return_cap']
        extreme_mask = chunk['daily_return'].abs() > daily_cap
        return_stats['capped'] += extreme_mask.sum()
        chunk.loc[extreme_mask, 'daily_return'] = np.sign(chunk.loc[extreme_mask, 'daily_return']) * daily_cap
        
        # Track stats
        valid_returns = chunk['daily_return'].dropna()
        if len(valid_returns) > 0:
            return_stats['sum'] += valid_returns.sum()
            return_stats['count'] += len(valid_returns)
        
        chunk = chunk.dropna(subset=['close_price', 'co_code', 'date'])
        
        if len(chunk) == 0:
            continue
        
        daily_data.append(chunk[['co_code', 'date', 'daily_return', 'market_cap', 'close_price']].copy())
        
        # Monthly aggregation with compounding
        chunk['year_month'] = chunk['date'].dt.to_period('M')
        
        def compound_returns(x):
            valid = x.dropna()
            if len(valid) == 0:
                return np.nan
            return np.prod(1 + valid) - 1
        
        monthly_chunk = chunk.groupby(['co_code', 'year_month']).agg({
            'date': 'last',
            'close_price': 'last',
            'daily_return': [compound_returns, 'count'],
            'market_cap': 'last',
        })
        
        monthly_chunk.columns = ['date', 'close_price', 'return_1m', 'trading_days', 'market_cap']
        monthly_chunk = monthly_chunk.reset_index()
        monthly_chunk['month_end'] = monthly_chunk['year_month'].dt.to_timestamp('M')
        
        monthly_data.append(monthly_chunk)
        
        del chunk
        gc.collect()
    
    elapsed = (datetime.now() - start_time).seconds
    print(f"\n  Total: {total_rows:,} rows ({elapsed}s)")
    print(f"  Extreme returns capped: {return_stats['capped']:,}")
    
    if return_stats['count'] > 0:
        mean_ret = return_stats['sum'] / return_stats['count']
        print(f"  Mean daily return: {mean_ret*100:.4f}%")
    
    # Combine
    monthly_df = pd.concat(monthly_data, ignore_index=True)
    monthly_df = monthly_df.sort_values(['co_code', 'month_end'])
    monthly_df = monthly_df.groupby(['co_code', 'month_end']).last().reset_index()
    monthly_df['date'] = monthly_df['month_end']
    
    # Check duplicates
    print("\n  Checking for duplicates in monthly data...")
    monthly_df = check_duplicates(monthly_df, ['co_code', 'date'])
    
    # Cap monthly extreme returns
    extreme_monthly = monthly_df['return_1m'].abs() > CONFIG['extreme_return_cap']
    n_capped = extreme_monthly.sum()
    monthly_df.loc[extreme_monthly, 'return_1m'] = np.sign(monthly_df.loc[extreme_monthly, 'return_1m']) * CONFIG['extreme_return_cap']
    print(f"  Monthly extreme returns capped: {n_capped:,}")
    
    daily_df = pd.concat(daily_data, ignore_index=True)
    daily_df = daily_df.sort_values(['co_code', 'date'])
    
    print(f"\n  Monthly observations: {len(monthly_df):,}")
    print(f"  Daily observations: {len(daily_df):,}")
    print(f"  Unique stocks: {monthly_df['co_code'].nunique():,}")
    print(f"  Date range: {monthly_df['date'].min().strftime('%Y-%m')} to {monthly_df['date'].max().strftime('%Y-%m')}")
    print(f"  Mean monthly return: {monthly_df['return_1m'].mean()*100:.2f}%")
    
    return monthly_df, daily_df


def calculate_market_return(daily_df):
    """Calculate value-weighted market return."""
    print("\n  Calculating market returns...")
    
    df = daily_df.dropna(subset=['daily_return', 'market_cap']).copy()
    df['weight'] = df.groupby('date')['market_cap'].transform(lambda x: x / x.sum())
    df['weighted_return'] = df['weight'] * df['daily_return']
    
    market_ret = df.groupby('date')['weighted_return'].sum().reset_index()
    market_ret.columns = ['date', 'mkt_return']
    
    # Also create monthly market return
    market_ret_monthly = market_ret.copy()
    market_ret_monthly['year_month'] = market_ret_monthly['date'].dt.to_period('M')
    market_ret_monthly = market_ret_monthly.groupby('year_month').apply(
        lambda x: np.prod(1 + x['mkt_return']) - 1
    ).reset_index()
    market_ret_monthly.columns = ['year_month', 'mkt_return_monthly']
    market_ret_monthly['date'] = market_ret_monthly['year_month'].dt.to_timestamp('M')
    
    print(f"    Daily market return observations: {len(market_ret):,}")
    print(f"    Monthly market return observations: {len(market_ret_monthly):,}")
    
    return market_ret, market_ret_monthly[['date', 'mkt_return_monthly']]


def calculate_ivol(daily_df, market_ret, window_months=12):
    """Calculate idiosyncratic volatility from market model."""
    print("\n" + "="*70)
    print("STEP 5: CALCULATING IDIOSYNCRATIC VOLATILITY")
    print("="*70)
    
    daily_df = daily_df.merge(market_ret, on='date', how='left')
    daily_df = daily_df.dropna(subset=['daily_return', 'mkt_return'])
    
    daily_df['year_month'] = daily_df['date'].dt.to_period('M')
    month_ends = sorted(daily_df['year_month'].unique())
    
    print(f"  Processing {len(month_ends)} months...")
    
    ivol_data = []
    
    for i, month in enumerate(month_ends):
        if (i + 1) % 50 == 0:
            print(f"    Month {i+1}/{len(month_ends)}")
        
        month_end = month.to_timestamp('M')
        lookback_start = month_end - pd.DateOffset(months=window_months)
        
        mask = (daily_df['date'] > lookback_start) & (daily_df['date'] <= month_end)
        window_data = daily_df[mask]
        
        for co_code, stock_data in window_data.groupby('co_code'):
            if len(stock_data) < CONFIG['min_daily_obs_for_ivol']:
                continue
            
            try:
                y = stock_data['daily_return'].values
                X = sm.add_constant(stock_data['mkt_return'].values)
                results = sm.OLS(y, X).fit()
                ivol = np.std(results.resid) * np.sqrt(252)
                
                ivol_data.append({
                    'co_code': co_code,
                    'date': month_end,
                    'ivol': ivol
                })
            except:
                continue
    
    ivol_df = pd.DataFrame(ivol_data)
    ivol_df['ivol'] = winsorize(ivol_df['ivol'], 0.01, 0.99)
    
    print(f"\n  IVOL observations: {len(ivol_df):,}")
    print(f"  Mean IVOL: {ivol_df['ivol'].mean()*100:.1f}%")
    
    return ivol_df[['co_code', 'date', 'ivol']]


def calculate_momentum(monthly_df):
    """Calculate 12-1 month momentum."""
    print("\n" + "="*70)
    print("STEP 6: CALCULATING MOMENTUM")
    print("="*70)
    
    df = monthly_df.sort_values(['co_code', 'date']).copy()
    
    df['return_clipped'] = df['return_1m'].clip(lower=-0.99, upper=CONFIG['extreme_return_cap'])
    df['log_ret'] = np.log(1 + df['return_clipped'])
    
    df['log_ret_12m'] = df.groupby('co_code')['log_ret'].transform(
        lambda x: x.rolling(12, min_periods=12).sum()
    )
    
    # 12-1 momentum: cumulative return t-11..t-1 (skip formation month t)
    df['log_ret_11m'] = df['log_ret_12m'] - df['log_ret']
    
    df['momentum'] = np.exp(df['log_ret_11m']) - 1
    df['momentum'] = winsorize(df['momentum'], 0.01, 0.99)
    
    # Track return history for minimum requirement
    df['return_history_months'] = df.groupby('co_code').cumcount() + 1
    
    print(f"  Momentum available: {df['momentum'].notna().sum():,}")
    print(f"  Mean momentum: {df['momentum'].mean()*100:.2f}%")
    
    return df[['co_code', 'date', 'momentum', 'return_history_months']]


# =============================================================================
# FILTER FUNCTIONS
# =============================================================================

def apply_baseline_filters(monthly_df, fund_df, non_fin_codes, listing_df, delist_df,
                           exclude_financials=True, min_mktcap_pctl=10, 
                           require_positive_bv=True, apply_ipo_filter=True,
                           top_n=None, delisting_return=None, return_filter_stats=False):
    """Apply all baseline filters following Fama-French standards.
    
    Parameters:
    -----------
    delisting_return : float, optional
        Return to assign for delisting month. If None, uses CONFIG['delisting_return'].
        Common values: -0.30 (CRSP standard), -0.50 (aggressive), -1.00 (complete loss)
    return_filter_stats : bool, default False
        If True, returns tuple (df, filter_stats_df) with filter waterfall statistics
    """
    
    df = monthly_df.copy()
    initial = len(df)
    initial_stocks = df['co_code'].nunique()
    
    # Track filter statistics
    filter_stats = []
    filter_stats.append({
        'Step': 0,
        'Filter': 'Initial (Raw Data)',
        'Observations': initial,
        'Unique_Stocks': initial_stocks,
        'Obs_Retained_Pct': 100.0,
        'Obs_Removed': 0,
        'Obs_Removed_Pct': 0.0
    })
    
    def _track_filter(step, name, df_after):
        """Helper to track filter statistics."""
        obs = len(df_after)
        stocks = df_after['co_code'].nunique()
        removed = initial - obs
        filter_stats.append({
            'Step': step,
            'Filter': name,
            'Observations': obs,
            'Unique_Stocks': stocks,
            'Obs_Retained_Pct': round(obs / initial * 100, 2),
            'Obs_Removed': removed,
            'Obs_Removed_Pct': round(removed / initial * 100, 2)
        })
    
    print(f"\n  Applying Fama-French standard filters...")
    print(f"    Initial observations: {initial:,} ({initial_stocks:,} unique stocks)")
    
    # =========================================================================
    # DUPLICATE CHECK
    # =========================================================================
    df = check_duplicates(df, ['co_code', 'date'])
    
    # =========================================================================
    # Filter 1: Trading days
    # =========================================================================
    df = df[df['trading_days'] >= CONFIG['min_trading_days']]
    _track_filter(1, f"Trading days ≥{CONFIG['min_trading_days']}", df)
    print(f"    After trading days (≥{CONFIG['min_trading_days']}): {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 2: Price
    # =========================================================================
    df = df[df['close_price'] >= CONFIG['min_price']]
    _track_filter(2, f"Price ≥Rs {CONFIG['min_price']}", df)
    print(f"    After price (≥Rs {CONFIG['min_price']}): {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 3: Exclude financials (Fama-French: exclude before universe construction)
    # Rationale: Financial firms have different leverage/book value interpretation
    # =========================================================================
    if exclude_financials and non_fin_codes is not None:
        df = df[df['co_code'].isin(non_fin_codes)]
        _track_filter(3, "Exclude financials", df)
        print(f"    After excluding financials: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 4: Market cap > 0
    # =========================================================================
    df = df[df['market_cap'] > 0]
    _track_filter(4, "Market cap > 0", df)
    print(f"    After market_cap > 0: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 5: Market cap percentile (calculated within non-financials)
    # =========================================================================
    df['mktcap_pctl'] = df.groupby('date')['market_cap'].transform(
        lambda x: x.rank(pct=True) * 100
    )
    df = df[df['mktcap_pctl'] >= min_mktcap_pctl]
    _track_filter(5, f"Market cap ≥{min_mktcap_pctl}th pctl", df)
    print(f"    After market cap ≥{min_mktcap_pctl}th pctl: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 6: IPO filter (exclude first 6 months)
    # =========================================================================
    if apply_ipo_filter and listing_df is not None and len(listing_df) > 0:
        df = df.merge(listing_df[['co_code', 'ipo_exclusion_end']], on='co_code', how='left')
        
        before_ipo = len(df)
        # Keep if: no listing date OR date > ipo_exclusion_end
        df = df[(df['ipo_exclusion_end'].isna()) | (df['date'] > df['ipo_exclusion_end'])]
        _track_filter(6, f"IPO filter ({CONFIG['ipo_exclusion_months']} months)", df)
        print(f"    After IPO filter ({CONFIG['ipo_exclusion_months']} months): {len(df):,} ({len(df)/initial*100:.1f}%)")
        df = df.drop(columns=['ipo_exclusion_end'], errors='ignore')
    
    # =========================================================================
    # Filter 7: Book Value > 0 (Fama-French standard)
    # =========================================================================
    if require_positive_bv and fund_df is not None:
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['fiscal_year_avail'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
        
        fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
        fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
        
        df = df.merge(
            fund_annual[['co_code', 'fiscal_year_avail', 'book_value']],
            on=['co_code', 'fiscal_year_avail'],
            how='left'
        )
        
        before_bv = len(df)
        # Keep if: book_value > 0 OR book_value is NaN (no data)
        # For strict Fama-French: df = df[df['book_value'] > 0]
        # More lenient: keep NaN but exclude negative
        df = df[(df['book_value'] > 0) | (df['book_value'].isna())]
        _track_filter(7, "Book Value > 0", df)
        print(f"    After Book Value > 0: {len(df):,} ({len(df)/initial*100:.1f}%)")
        
        df = df.drop(columns=['book_value', 'year', 'month', 'fiscal_year_avail'], errors='ignore')
    
    # =========================================================================
    # Adjustment: Delisting return (not a filter, applies return adjustment)
    # =========================================================================
    n_delist_adjusted = 0
    delist_ret = delisting_return if delisting_return is not None else CONFIG['delisting_return']
    if delist_df is not None and len(delist_df) > 0:
        delist_temp = delist_df.copy()
        delist_temp['delist_month'] = delist_temp['delist_date'].dt.to_period('M').dt.to_timestamp('M')
        
        df = df.merge(delist_temp[['co_code', 'delist_month']], on='co_code', how='left')
        
        mask = df['date'] == df['delist_month']
        n_delist_adjusted = mask.sum()
        df.loc[mask, 'return_1m'] = delist_ret
        print(f"    Delisting adjustments applied: {n_delist_adjusted} (return = {delist_ret:.0%})")
        df = df.drop(columns=['delist_month'], errors='ignore')
    
    # =========================================================================
    # Filter 8: Top N (optional universe restriction)
    # =========================================================================
    if top_n is not None:
        df['mktcap_rank'] = df.groupby('date')['market_cap'].rank(ascending=False)
        df = df[df['mktcap_rank'] <= top_n]
        _track_filter(8, f"Top {top_n} stocks", df)
        print(f"    After top {top_n}: {len(df):,} ({len(df)/initial*100:.1f}%)")
        df = df.drop(columns=['mktcap_rank'], errors='ignore')
    
    # Final summary
    stocks_per_month = df.groupby('date')['co_code'].nunique()
    print(f"\n    Final: {len(df):,} observations ({len(df)/initial*100:.1f}% of original)")
    print(f"    Stocks/month: mean={stocks_per_month.mean():.0f}, min={stocks_per_month.min()}, max={stocks_per_month.max()}")
    
    # Add final row to filter stats
    filter_stats.append({
        'Step': 'Final',
        'Filter': 'FINAL (After all filters)',
        'Observations': len(df),
        'Unique_Stocks': df['co_code'].nunique(),
        'Obs_Retained_Pct': round(len(df) / initial * 100, 2),
        'Obs_Removed': initial - len(df),
        'Obs_Removed_Pct': round((initial - len(df)) / initial * 100, 2),
        'Delist_Adjustments': n_delist_adjusted,
        'Delist_Return': delist_ret
    })
    
    # Create filter stats DataFrame
    filter_stats_df = pd.DataFrame(filter_stats)
    
    if return_filter_stats:
        return df, filter_stats_df
    return df


# =============================================================================
# PORTFOLIO FORMATION
# =============================================================================

def get_nyse_breakpoints(df, characteristic, n_quantiles, date_col='date', top_n=500):
    """
    Calculate NYSE-style breakpoints using top N stocks only.
    """
    breakpoints = {}
    
    for date, group in df.groupby(date_col):
        # Get top N stocks by market cap
        top_stocks = group.nlargest(top_n, 'market_cap')
        
        char_values = top_stocks[characteristic].dropna()
        
        if len(char_values) < n_quantiles:
            breakpoints[date] = None
            continue
        
        # Calculate percentile breakpoints
        percentiles = np.linspace(0, 100, n_quantiles + 1)[1:-1]
        bp = np.percentile(char_values, percentiles)
        breakpoints[date] = bp
    
    return breakpoints


def assign_quantiles_nyse_style(df, characteristic, n_quantiles=5, date_col='date', top_n=500):
    """
    Assign quantiles using NYSE-style breakpoints.
    Breakpoints determined by top N stocks, then applied to all stocks.
    """
    col_name = f'{characteristic}_q{n_quantiles}'
    
    # Get breakpoints from top stocks
    breakpoints = get_nyse_breakpoints(df, characteristic, n_quantiles, date_col, top_n)
    
    def assign_with_bp(group):
        date = group[date_col].iloc[0]
        bp = breakpoints.get(date)
        
        if bp is None:
            return pd.Series(np.nan, index=group.index)
        
        values = group[characteristic]
        result = pd.Series(np.nan, index=group.index)
        
        for idx, val in values.items():
            if pd.isna(val):
                continue
            
            # Find which quantile
            q = 1
            for b in bp:
                if val > b:
                    q += 1
                else:
                    break
            result[idx] = q
        
        return result
    
    df[col_name] = df.groupby(date_col, group_keys=False).apply(assign_with_bp)
    df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
    
    return df, col_name


def assign_quantiles(df, characteristic, n_quantiles=5, date_col='date'):
    """Assign quantiles using standard equal-count method."""
    col_name = f'{characteristic}_q{n_quantiles}'
    
    def qrank(x):
        valid = x.dropna()
        if len(valid) < n_quantiles:
            return pd.Series(np.nan, index=x.index)
        try:
            labels = list(range(1, n_quantiles + 1))
            return pd.qcut(valid, q=n_quantiles, labels=labels, duplicates='drop')
        except:
            return pd.Series(np.nan, index=x.index)
    
    df[col_name] = df.groupby(date_col)[characteristic].transform(qrank)
    df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
    
    return df, col_name


def calculate_portfolio_returns(df, quantile_col, weight_type='vw'):
    """Calculate portfolio returns for each quantile."""
    temp = df[df[quantile_col].notna()].copy()
    
    if len(temp) == 0:
        return pd.DataFrame()
    
    temp = temp.sort_values(['co_code', 'date'])
    temp['fwd_return'] = temp.groupby('co_code')['return_1m'].shift(-1)
    temp = temp.dropna(subset=['fwd_return'])
    
    if len(temp) == 0:
        return pd.DataFrame()
    
    if weight_type == 'vw':
        temp['weight'] = temp.groupby(['date', quantile_col])['market_cap'].transform(
            lambda x: x / x.sum()
        )
    else:
        temp['weight'] = temp.groupby(['date', quantile_col])['market_cap'].transform(
            lambda x: 1.0 / len(x)
        )
    
    temp['weighted_return'] = temp['weight'] * temp['fwd_return']
    
    port_ret = temp.groupby(['date', quantile_col]).agg({
        'weighted_return': 'sum',
        'co_code': 'count',
        'market_cap': 'mean'
    }).reset_index()
    port_ret.columns = ['date', 'quantile', 'return', 'n_stocks', 'avg_mktcap']
    
    return port_ret


def calculate_factor_return(port_ret, long_q, short_q):
    """Calculate long-short factor return."""
    pivot = port_ret.pivot(index='date', columns='quantile', values='return')
    
    if long_q not in pivot.columns or short_q not in pivot.columns:
        return pd.Series(dtype=float)
    
    factor_ret = pivot[long_q] - pivot[short_q]
    return factor_ret.dropna()


def calculate_quantile_statistics(port_ret, factor_name):
    """Calculate statistics for each quantile portfolio."""
    stats_list = []
    
    for q in sorted(port_ret['quantile'].unique()):
        q_ret = port_ret[port_ret['quantile'] == q]['return']
        
        if len(q_ret) < 12:
            continue
        
        stats = calculate_statistics(q_ret, f'Q{int(q)}')
        if stats:
            stats['Factor'] = factor_name
            stats['Quantile'] = int(q)
            stats_list.append(stats)
    
    return pd.DataFrame(stats_list)


# =============================================================================
# MAIN PORTFOLIO SORTS
# =============================================================================

def run_portfolio_sorts(monthly_df, fund_df, ivol_df, mom_df,
                        weight_type='vw', n_quantiles=5, label='Baseline',
                        use_nyse_breakpoints=False, breakpoint_top_n=500):
    """Run portfolio sorts for all factors."""
    print(f"\n{'='*70}")
    print(f"PORTFOLIO SORTS: {label}")
    print(f"  Weight: {weight_type.upper()}, Quantiles: {n_quantiles}")
    if use_nyse_breakpoints:
        print(f"  NYSE-style breakpoints: Top {breakpoint_top_n} stocks")
    print("="*70)
    
    df = monthly_df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['fiscal_year_avail'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # Merge fundamentals
    fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
    fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
    
    df = df.merge(
        fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
        on=['co_code', 'fiscal_year_avail'],
        how='left'
    )
    
    # Merge IVOL and Momentum
    df = df.merge(ivol_df, on=['co_code', 'date'], how='left')
    df = df.merge(mom_df, on=['co_code', 'date'], how='left')
    
    # Calculate characteristics
    df['log_size'] = np.log(df['market_cap'])
    df['bm'] = np.where(
        (df['market_cap'] > 0) & (df['book_value'] > 0),
        df['book_value'] / df['market_cap'],
        np.nan
    )
    df['bm'] = winsorize_cross_sectional(df, 'bm', 'date', 0.01, 0.99)
    df['gp'] = df['gross_profitability']
    
    # Define factors
    # Note: SMB uses raw market_cap for sorting (Fama-French standard)
    # ln(market_cap) gives identical ranking but raw market_cap is convention
    factors = {
        'SMB': {'char': 'market_cap', 'long': 1, 'short': n_quantiles, 'rebal': 'annual'},
        'HML': {'char': 'bm', 'long': n_quantiles, 'short': 1, 'rebal': 'annual'},
        'WML': {'char': 'momentum', 'long': n_quantiles, 'short': 1, 'rebal': 'monthly'},
        'QMJ': {'char': 'gp', 'long': n_quantiles, 'short': 1, 'rebal': 'annual'},
        'IVOL': {'char': 'ivol', 'long': 1, 'short': n_quantiles, 'rebal': 'monthly'},
    }
    
    all_factor_returns = {}
    all_quantile_returns = {}
    all_quantile_stats = []
    all_stats = []
    
    for factor_name, config in factors.items():
        print(f"\n  Processing {factor_name}...")
        
        char = config['char']
        
        if char not in df.columns:
            print(f"    Skipping - column not found")
            continue
        
        n_valid = df[char].notna().sum()
        if n_valid < 1000:
            print(f"    Skipping - insufficient data ({n_valid})")
            continue
        
        # Assign quantiles
        if config['rebal'] == 'annual':
            df_sept = df[df['month'] == 9].copy()
            
            if len(df_sept) == 0:
                print(f"    Skipping - no September data")
                continue
            
            if use_nyse_breakpoints:
                df_sept, q_col = assign_quantiles_nyse_style(df_sept, char, n_quantiles, 'date', breakpoint_top_n)
            else:
                df_sept, q_col = assign_quantiles(df_sept, char, n_quantiles)
            
            df_sept['formation_year'] = df_sept['year']
            df['formation_year'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
            
            df = df.drop(columns=[q_col], errors='ignore')
            df = df.merge(
                df_sept[['co_code', 'formation_year', q_col]],
                on=['co_code', 'formation_year'],
                how='left'
            )
        else:
            if use_nyse_breakpoints:
                df, q_col = assign_quantiles_nyse_style(df, char, n_quantiles, 'date', breakpoint_top_n)
            else:
                df, q_col = assign_quantiles(df, char, n_quantiles)
        
        # Calculate portfolio returns
        port_ret = calculate_portfolio_returns(df, q_col, weight_type)
        
        if len(port_ret) == 0:
            print(f"    No portfolio returns")
            continue
        
        factor_ret = calculate_factor_return(port_ret, config['long'], config['short'])
        
        if len(factor_ret) == 0:
            print(f"    No factor returns")
            continue
        
        all_factor_returns[factor_name] = factor_ret
        all_quantile_returns[factor_name] = port_ret
        
        stats = calculate_statistics(factor_ret, factor_name)
        if stats:
            all_stats.append(stats)
            print(f"    {factor_name}: {stats['Mean (%/mo)']:.2f}%/mo, t={stats['t-stat (NW)']:.2f}, N={stats['N Months']}")
        
        q_stats = calculate_quantile_statistics(port_ret, factor_name)
        if len(q_stats) > 0:
            all_quantile_stats.append(q_stats)
    
    factor_returns_df = pd.DataFrame(all_factor_returns)
    stats_df = pd.DataFrame(all_stats) if all_stats else pd.DataFrame()
    quantile_stats_df = pd.concat(all_quantile_stats, ignore_index=True) if all_quantile_stats else pd.DataFrame()
    
    return {
        'factor_returns': factor_returns_df,
        'quantile_returns': all_quantile_returns,
        'statistics': stats_df,
        'quantile_statistics': quantile_stats_df,
        'label': label,
        'weight_type': weight_type,
        'n_quantiles': n_quantiles
    }


# =============================================================================
# JANUARY EFFECT ANALYSIS
# =============================================================================

def january_effect_analysis(factor_returns_df):
    """Analyze January effect in factor returns."""
    print("\n" + "="*70)
    print("JANUARY EFFECT ANALYSIS")
    print("="*70)
    
    if factor_returns_df.empty:
        print("  No factor returns available")
        return None
    
    results = []
    
    df = factor_returns_df.copy()
    df['month'] = df.index.month
    df['is_january'] = df['month'] == 1
    
    for factor in factor_returns_df.columns:
        jan_ret = df[df['is_january']][factor].dropna()
        non_jan_ret = df[~df['is_january']][factor].dropna()
        
        if len(jan_ret) < 5 or len(non_jan_ret) < 50:
            continue
        
        jan_mean = jan_ret.mean() * 100
        non_jan_mean = non_jan_ret.mean() * 100
        diff = jan_mean - non_jan_mean
        
        # t-test for difference
        t_stat, p_value = stats.ttest_ind(jan_ret, non_jan_ret)
        
        results.append({
            'Factor': factor,
            'January Mean (%)': round(jan_mean, 3),
            'Non-Jan Mean (%)': round(non_jan_mean, 3),
            'Difference (%)': round(diff, 3),
            't-stat': round(t_stat, 2),
            'p-value': round(p_value, 4),
            'N January': len(jan_ret),
            'N Non-Jan': len(non_jan_ret)
        })
        
        print(f"  {factor}: Jan={jan_mean:.2f}%, Non-Jan={non_jan_mean:.2f}%, Diff={diff:.2f}% (t={t_stat:.2f})")
    
    return pd.DataFrame(results) if results else None


# =============================================================================
# ROBUSTNESS CHECKS
# =============================================================================

def run_all_robustness_checks(monthly_df_full, fund_df, ivol_df, mom_df,
                               non_fin_codes, all_codes, listing_df, delist_df):
    """Run all robustness specifications."""
    
    results = {}
    
    # =========================================================================
    # 1. BASELINE (NYSE-Style Breakpoints - Fama-French Standard)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 1: BASELINE (VW, NYSE-Style BP, Ex-Fin, BV>0, IPO filter)")
    print("#"*70)
    
    baseline_df = apply_baseline_filters(
        monthly_df_full, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, min_mktcap_pctl=10, 
        require_positive_bv=True, apply_ipo_filter=True
    )
    
    # NYSE-style breakpoints as BASELINE (following Fama-French)
    results['01_Baseline_VW'] = run_portfolio_sorts(
        baseline_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Baseline (VW, FF-Style)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 2. EQUAL-WEIGHTED (with NYSE-style breakpoints)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 2: EQUAL-WEIGHTED")
    print("#"*70)
    
    results['02_Equal_Weighted'] = run_portfolio_sorts(
        baseline_df, fund_df, ivol_df, mom_df,
        weight_type='ew', n_quantiles=5, label='Equal-Weighted',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 3. INCLUDING FINANCIALS
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 3: INCLUDING FINANCIALS")
    print("#"*70)
    
    incl_fin_df = apply_baseline_filters(
        monthly_df_full, fund_df, all_codes, listing_df, delist_df,
        exclude_financials=False, min_mktcap_pctl=10,
        require_positive_bv=True, apply_ipo_filter=True
    )
    
    results['03_Incl_Financials'] = run_portfolio_sorts(
        incl_fin_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Including Financials',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 4. TOP 500 ONLY (Standard breakpoints - same as NYSE-style for this sample)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 4: TOP 500 (Standard BP = NYSE-style for this sample)")
    print("#"*70)
    
    top500_df = apply_baseline_filters(
        monthly_df_full, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, min_mktcap_pctl=0,
        require_positive_bv=True, apply_ipo_filter=True, top_n=500
    )
    
    # For Top 500, standard breakpoints = NYSE-style (same universe)
    results['04_Top500'] = run_portfolio_sorts(
        top500_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Top 500',
        use_nyse_breakpoints=False  # Standard = NYSE when universe is top 500
    )
    
    # =========================================================================
    # 5. PRE-GFC (2001-2008) - Before Global Financial Crisis
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 5: PRE-GFC (Sept 2001 - Aug 2008)")
    print("#"*70)
    
    pre_gfc_start, pre_gfc_end = CONFIG['subperiods']['pre_gfc']
    pre_gfc_df = baseline_df[
        (baseline_df['date'] >= pre_gfc_start) & 
        (baseline_df['date'] <= pre_gfc_end)
    ]
    print(f"  Period: {pre_gfc_start} to {pre_gfc_end} ({len(pre_gfc_df['date'].unique())} months)")
    
    results['05_PreGFC'] = run_portfolio_sorts(
        pre_gfc_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Pre-GFC (2001-2008)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 6. POST-GFC (2008-2025) - After Global Financial Crisis
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 6: POST-GFC (Sept 2008 - Feb 2025)")
    print("#"*70)
    
    post_gfc_start, post_gfc_end = CONFIG['subperiods']['post_gfc']
    post_gfc_df = baseline_df[
        (baseline_df['date'] >= post_gfc_start) & 
        (baseline_df['date'] <= post_gfc_end)
    ]
    print(f"  Period: {post_gfc_start} to {post_gfc_end} ({len(post_gfc_df['date'].unique())} months)")
    
    results['06_PostGFC'] = run_portfolio_sorts(
        post_gfc_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Post-GFC (2008-2025)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 7. FIRST HALF (Equal Split) - 2001-2013
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 7: FIRST HALF (Sept 2001 - June 2013)")
    print("#"*70)
    
    first_half_start, first_half_end = CONFIG['subperiods']['first_half']
    first_half_df = baseline_df[
        (baseline_df['date'] >= first_half_start) & 
        (baseline_df['date'] <= first_half_end)
    ]
    print(f"  Period: {first_half_start} to {first_half_end} ({len(first_half_df['date'].unique())} months)")
    
    results['07_FirstHalf'] = run_portfolio_sorts(
        first_half_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='First Half (2001-2013)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 8. SECOND HALF (Equal Split) - 2013-2025
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 8: SECOND HALF (July 2013 - Feb 2025)")
    print("#"*70)
    
    second_half_start, second_half_end = CONFIG['subperiods']['second_half']
    second_half_df = baseline_df[
        (baseline_df['date'] >= second_half_start) & 
        (baseline_df['date'] <= second_half_end)
    ]
    print(f"  Period: {second_half_start} to {second_half_end} ({len(second_half_df['date'].unique())} months)")
    
    results['08_SecondHalf'] = run_portfolio_sorts(
        second_half_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Second Half (2013-2025)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 9. PRE-COVID (2001-2020) - Before Pandemic
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 9: PRE-COVID (Sept 2001 - Feb 2020)")
    print("#"*70)
    
    pre_covid_start, pre_covid_end = CONFIG['subperiods']['pre_covid']
    pre_covid_df = baseline_df[
        (baseline_df['date'] >= pre_covid_start) & 
        (baseline_df['date'] <= pre_covid_end)
    ]
    print(f"  Period: {pre_covid_start} to {pre_covid_end} ({len(pre_covid_df['date'].unique())} months)")
    
    results['09_PreCOVID'] = run_portfolio_sorts(
        pre_covid_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Pre-COVID (2001-2020)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 10. POST-COVID (2020-2025) - Pandemic & Recovery
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 10: POST-COVID (Mar 2020 - Feb 2025)")
    print("#"*70)
    
    post_covid_start, post_covid_end = CONFIG['subperiods']['post_covid']
    post_covid_df = baseline_df[
        (baseline_df['date'] >= post_covid_start) & 
        (baseline_df['date'] <= post_covid_end)
    ]
    print(f"  Period: {post_covid_start} to {post_covid_end} ({len(post_covid_df['date'].unique())} months)")
    
    results['10_PostCOVID'] = run_portfolio_sorts(
        post_covid_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Post-COVID (2020-2025)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 11. DECILES
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 11: DECILE PORTFOLIOS")
    print("#"*70)
    
    results['11_Deciles'] = run_portfolio_sorts(
        baseline_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=10, label='Deciles',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 12. EXCLUDING MICROCAPS
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 12: EXCLUDING MICROCAPS (>20th pctl)")
    print("#"*70)
    
    no_micro_df = apply_baseline_filters(
        monthly_df_full, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, min_mktcap_pctl=20,
        require_positive_bv=True, apply_ipo_filter=True
    )
    
    results['12_NoMicrocaps'] = run_portfolio_sorts(
        no_micro_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Ex-Microcaps (>20th pctl)',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 13. TERCILES
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 13: TERCILE PORTFOLIOS")
    print("#"*70)
    
    results['13_Terciles'] = run_portfolio_sorts(
        baseline_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=3, label='Terciles',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 14. EQUAL-COUNT QUINTILES (Standard breakpoints - robustness check)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 14: EQUAL-COUNT QUINTILES (Standard Breakpoints)")
    print("#"*70)
    
    results['14_EqualCount_BP'] = run_portfolio_sorts(
        baseline_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Equal-Count Quintiles (Std BP)',
        use_nyse_breakpoints=False  # Standard equal-count breakpoints
    )
    
    # =========================================================================
    # 15. JANUARY EFFECT
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 15: JANUARY EFFECT")
    print("#"*70)
    
    if '01_Baseline_VW' in results:
        jan_analysis = january_effect_analysis(results['01_Baseline_VW']['factor_returns'])
        results['15_January_Effect'] = {
            'statistics': jan_analysis,
            'label': 'January Effect Analysis'
        }
    
    # =========================================================================
    # 16. DELISTING RETURN -50% (Aggressive assumption)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 16: DELISTING RETURN -50%")
    print("#"*70)
    
    delist_50_df = apply_baseline_filters(
        monthly_df_full, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, min_mktcap_pctl=10,
        require_positive_bv=True, apply_ipo_filter=True,
        delisting_return=-0.50
    )
    
    results['16_Delist_50pct'] = run_portfolio_sorts(
        delist_50_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Delisting Return -50%',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    # =========================================================================
    # 17. DELISTING RETURN -100% (Complete loss assumption)
    # =========================================================================
    print("\n" + "#"*70)
    print("# ROBUSTNESS 17: DELISTING RETURN -100%")
    print("#"*70)
    
    delist_100_df = apply_baseline_filters(
        monthly_df_full, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, min_mktcap_pctl=10,
        require_positive_bv=True, apply_ipo_filter=True,
        delisting_return=-1.00
    )
    
    results['17_Delist_100pct'] = run_portfolio_sorts(
        delist_100_df, fund_df, ivol_df, mom_df,
        weight_type='vw', n_quantiles=5, label='Delisting Return -100%',
        use_nyse_breakpoints=True, breakpoint_top_n=CONFIG['breakpoint_top_n']
    )
    
    return results


# =============================================================================
# CORRELATION AND PERSISTENCE
# =============================================================================

def calculate_correlations(factor_returns_df):
    """Calculate Pearson and Spearman correlations."""
    print("\n" + "="*70)
    print("CORRELATION ANALYSIS")
    print("="*70)
    
    if factor_returns_df.empty or len(factor_returns_df.columns) < 2:
        print("  Insufficient data")
        return None, None
    
    pearson_corr = factor_returns_df.corr(method='pearson')
    spearman_corr = factor_returns_df.corr(method='spearman')
    
    print("\nPearson Correlation:")
    print(pearson_corr.round(3).to_string())
    
    print("\nSpearman Correlation:")
    print(spearman_corr.round(3).to_string())
    
    return pearson_corr, spearman_corr


def calculate_persistence(monthly_df, characteristics=['log_size', 'bm', 'momentum', 'gp', 'ivol']):
    """Calculate characteristic persistence."""
    print("\n" + "="*70)
    print("PERSISTENCE ANALYSIS")
    print("="*70)
    
    persistence_results = []
    
    for char in characteristics:
        if char not in monthly_df.columns:
            continue
        
        df = monthly_df[['co_code', 'date', char]].dropna().copy()
        
        if len(df) < 1000:
            continue
        
        df['rank'] = df.groupby('date')[char].rank(pct=True)
        df = df.sort_values(['co_code', 'date'])
        
        print(f"\n  {char}:")
        
        for lag in [1, 3, 6, 12]:
            df[f'rank_lag{lag}'] = df.groupby('co_code')['rank'].shift(lag)
            
            valid = df[['rank', f'rank_lag{lag}']].dropna()
            
            if len(valid) > 100:
                corr, pval = stats.spearmanr(valid['rank'], valid[f'rank_lag{lag}'])
                
                persistence_results.append({
                    'Characteristic': char,
                    'Lag (months)': lag,
                    'Rank Autocorr': corr,
                    'p-value': pval,
                    'N': len(valid)
                })
                
                print(f"    Lag {lag:2d}: {corr:.3f} (N={len(valid):,})")
    
    persistence_df = pd.DataFrame(persistence_results)
    
    if len(persistence_df) > 0:
        pivot = persistence_df.pivot(index='Characteristic', columns='Lag (months)', values='Rank Autocorr')
        return persistence_df, pivot
    
    return persistence_df, None


# =============================================================================
# DATA SUMMARY
# =============================================================================

def create_data_summary(monthly_df, fund_df, non_fin_codes, all_codes, listing_df):
    """
    Create comprehensive data summary in academic format.
    All panels in one sheet, matching the standard format.
    """
    print("\n" + "="*70)
    print("DATA SUMMARY")
    print("="*70)
    
    # We'll build one DataFrame with all panels, separated by blank rows
    all_rows = []
    
    # =========================================================================
    # PANEL A: SAMPLE OVERVIEW
    # =========================================================================
    start_date = monthly_df['date'].min()
    end_date = monthly_df['date'].max()
    n_months = monthly_df['date'].nunique()
    n_years = (end_date - start_date).days / 365.25
    
    panel_a = [
        {'Metric': 'Sample Period Start', 'Value': start_date.strftime('%Y-%m')},
        {'Metric': 'Sample Period End', 'Value': end_date.strftime('%Y-%m')},
        {'Metric': 'Number of Months', 'Value': n_months},
        {'Metric': 'Number of Years', 'Value': round(n_years, 1)},
        {'Metric': 'Total Stock-Months', 'Value': f"{len(monthly_df):,}"},
        {'Metric': 'Unique Stocks (All)', 'Value': f"{monthly_df['co_code'].nunique():,}"},
        {'Metric': 'Unique Stocks (Non-Financial)', 'Value': f"{len(monthly_df[monthly_df['co_code'].isin(non_fin_codes)]['co_code'].unique()):,}"},
        {'Metric': 'Daily Observations', 'Value': ''},  # Will be filled if available
    ]
    
    all_rows.extend(panel_a)
    all_rows.append({})  # Blank row
    all_rows.append({})  # Blank row
    
    print("\n  Panel A: Sample Overview")
    for row in panel_a:
        if row.get('Metric'):
            print(f"    {row['Metric']}: {row['Value']}")
    
    # =========================================================================
    # PANEL B: CROSS-SECTIONAL STATISTICS
    # =========================================================================
    monthly_stats = monthly_df.groupby('date').agg({
        'co_code': 'nunique',
        'market_cap': ['mean', 'median', 'std', 'sum'],
        'return_1m': ['mean', 'std'],
        'close_price': 'median',
    })
    monthly_stats.columns = ['_'.join(col) for col in monthly_stats.columns]
    
    panel_b = [
        {'Metric': 'Metric', 'Value': 'Value'},  # Header row
        {'Metric': 'Avg Stocks per Month', 'Value': int(monthly_stats['co_code_nunique'].mean())},
        {'Metric': 'Min Stocks in a Month', 'Value': int(monthly_stats['co_code_nunique'].min())},
        {'Metric': 'Max Stocks in a Month', 'Value': int(monthly_stats['co_code_nunique'].max())},
        {'Metric': 'Avg Market Cap (Rs Million)', 'Value': f"{monthly_stats['market_cap_mean'].mean():,.0f}"},
        {'Metric': 'Median Market Cap (Rs Million)', 'Value': f"{monthly_stats['market_cap_median'].mean():,.0f}"},
        {'Metric': 'Std Market Cap (Rs Million)', 'Value': f"{monthly_stats['market_cap_std'].mean():,.0f}"},
        {'Metric': 'Total Market Cap (Rs Billion)', 'Value': f"{monthly_stats['market_cap_sum'].mean()/1000:,.0f}"},
        {'Metric': 'Avg Monthly Return (%)', 'Value': round(monthly_stats['return_1m_mean'].mean() * 100, 2)},
        {'Metric': 'Std of Monthly Returns (%)', 'Value': round(monthly_stats['return_1m_std'].mean() * 100, 2)},
        {'Metric': 'Median Stock Price (Rs)', 'Value': int(monthly_stats['close_price_median'].mean())},
    ]
    
    all_rows.extend(panel_b)
    all_rows.append({})  # Blank row
    all_rows.append({})  # Blank row
    
    print("\n  Panel B: Cross-Sectional Statistics")
    for row in panel_b[1:]:  # Skip header
        if row.get('Metric'):
            print(f"    {row['Metric']}: {row['Value']}")
    
    # =========================================================================
    # PANEL C: CHARACTERISTIC COVERAGE
    # =========================================================================
    # Merge fundamentals to check coverage (only if not already present)
    df_check = monthly_df.copy()
    
    if 'book_value' not in df_check.columns:
        df_check['year'] = df_check['date'].dt.year
        df_check['month'] = df_check['date'].dt.month
        df_check['fiscal_year_avail'] = np.where(df_check['month'] >= 9, df_check['year'], df_check['year'] - 1)
        
        fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
        fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
        
        df_check = df_check.merge(
            fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
            on=['co_code', 'fiscal_year_avail'],
            how='left'
        )
    
    bv_coverage = df_check['book_value'].notna().mean() * 100 if 'book_value' in df_check.columns else 0
    gp_coverage = df_check['gross_profitability'].notna().mean() * 100 if 'gross_profitability' in df_check.columns else 0
    ret_coverage = monthly_df['return_1m'].notna().mean() * 100
    
    panel_c = [
        {'Metric': 'Characteristic', 'Value': 'Coverage (%)', 'Source': 'Source'},  # Header
        {'Metric': 'Market Cap (Size)', 'Value': 100.0, 'Source': 'Prowess Share Price'},
        {'Metric': 'Book Value (for B/M)', 'Value': round(bv_coverage, 1), 'Source': 'Prowess Fundamentals'},
        {'Metric': 'Gross Profitability (Novy-Marx)', 'Value': round(gp_coverage, 1), 'Source': 'Prowess Fundamentals (Novy-Marx)'},
        {'Metric': 'Returns (for Momentum)', 'Value': round(ret_coverage, 1), 'Source': 'Prowess Share Price'},
    ]
    
    all_rows.extend(panel_c)
    all_rows.append({})  # Blank row
    all_rows.append({})  # Blank row
    
    print("\n  Panel C: Characteristic Coverage")
    for row in panel_c[1:]:  # Skip header
        if row.get('Metric'):
            print(f"    {row['Metric']}: {row['Value']}% ({row['Source']})")
    
    # =========================================================================
    # PANEL D: YEARLY STATISTICS
    # =========================================================================
    yearly_stats = monthly_df.groupby(monthly_df['date'].dt.year).agg({
        'co_code': 'nunique',
        'market_cap': 'mean',
        'return_1m': 'mean',
    }).reset_index()
    yearly_stats.columns = ['Year', 'Stocks', 'Avg Mkt Cap (Rs M)', 'Avg Return (%)']
    yearly_stats['Avg Mkt Cap (Rs M)'] = yearly_stats['Avg Mkt Cap (Rs M)'].round(2)
    yearly_stats['Avg Return (%)'] = (yearly_stats['Avg Return (%)'] * 100).round(2)
    
    # Add header row
    panel_d_header = [{'Metric': 'Year', 'Value': 'Stocks', 'Source': 'Avg Mkt Cap (Rs M)', 'Col4': 'Avg Return (%)'}]
    all_rows.extend(panel_d_header)
    
    for _, row in yearly_stats.iterrows():
        all_rows.append({
            'Metric': int(row['Year']),
            'Value': int(row['Stocks']),
            'Source': row['Avg Mkt Cap (Rs M)'],
            'Col4': row['Avg Return (%)']
        })
    
    all_rows.append({})  # Blank row
    all_rows.append({})  # Blank row
    
    print("\n  Panel D: Yearly Statistics")
    print(f"    Years: {yearly_stats['Year'].min()} to {yearly_stats['Year'].max()}")
    print(f"    Avg stocks/year: {yearly_stats['Stocks'].mean():.0f}")
    
    # =========================================================================
    # PANEL E: FILTER IMPACT
    # =========================================================================
    total_obs = len(monthly_df)
    
    # Calculate observations after each filter
    df_temp = monthly_df.copy()
    
    # After trading days
    df_after_trading = df_temp[df_temp['trading_days'] >= CONFIG['min_trading_days']]
    n_after_trading = len(df_after_trading)
    
    # After price
    df_after_price = df_after_trading[df_after_trading['close_price'] >= CONFIG['min_price']]
    n_after_price = len(df_after_price)
    
    # After market cap percentile
    df_after_price['pctl'] = df_after_price.groupby('date')['market_cap'].transform(
        lambda x: x.rank(pct=True) * 100
    )
    df_after_mktcap = df_after_price[df_after_price['pctl'] >= CONFIG['min_mktcap_percentile']]
    n_after_mktcap = len(df_after_mktcap)
    
    # After non-financial
    df_after_nonfin = df_after_mktcap[df_after_mktcap['co_code'].isin(non_fin_codes)]
    n_after_nonfin = len(df_after_nonfin)
    
    panel_e = [
        {'Metric': 'Filter', 'Value': 'Observations', 'Source': '% of Total'},  # Header
        {'Metric': 'All observations', 'Value': total_obs, 'Source': 100},
        {'Metric': f'Trading days ≥ {CONFIG["min_trading_days"]}', 'Value': n_after_trading, 'Source': round(n_after_trading/total_obs*100, 2)},
        {'Metric': f'Price ≥ Rs {CONFIG["min_price"]}', 'Value': n_after_price, 'Source': round(n_after_price/total_obs*100, 2)},
        {'Metric': f'Market cap ≥ {CONFIG["min_mktcap_percentile"]}th pctl', 'Value': n_after_mktcap, 'Source': round(n_after_mktcap/total_obs*100, 2)},
        {'Metric': 'Non-financial only', 'Value': n_after_nonfin, 'Source': round(n_after_nonfin/total_obs*100, 2)},
    ]
    
    # Add note about additional filters applied in analysis
    panel_e.append({})
    panel_e.append({'Metric': 'Additional Filters (applied in analysis):', 'Value': '', 'Source': ''})
    panel_e.append({'Metric': f'IPO Exclusion', 'Value': f'{CONFIG["ipo_exclusion_months"]} months after listing', 'Source': ''})
    panel_e.append({'Metric': 'Book Value > 0', 'Value': 'Fama-French standard', 'Source': ''})
    panel_e.append({'Metric': 'Extreme Return Cap', 'Value': f'±{CONFIG["extreme_return_cap"]*100:.0f}%', 'Source': ''})
    panel_e.append({'Metric': 'Delisting Adjustment', 'Value': f'{CONFIG["delisting_return"]*100:.0f}% (Shumway 1997)', 'Source': ''})
    panel_e.append({'Metric': 'NYSE-Style Breakpoints', 'Value': f'Top {CONFIG["breakpoint_top_n"]} stocks', 'Source': ''})
    
    all_rows.extend(panel_e)
    
    print("\n  Panel E: Filter Impact")
    for row in panel_e[1:]:  # Skip header
        if row.get('Metric'):
            print(f"    {row['Metric']}: {row['Value']} ({row['Source']})")
    
    # Convert to DataFrame
    summary_df = pd.DataFrame(all_rows)
    
    # Rename columns to match expected format
    summary_df.columns = ['Metric', 'Value', 'Col3', 'Col4'][:len(summary_df.columns)]
    
    return summary_df

def create_expanded_data_summary(monthly_df, fund_df, ivol_df, mom_df, 
                                  non_fin_codes, all_codes, listing_df, delist_df,
                                  market_ret_monthly=None):
    """
    Create expanded data summary with percentile distributions.
    Generates all statistics for academic-style JF/JFE/RFS tables.
    """
    print("\n" + "="*70)
    print("EXPANDED DATA SUMMARY (Academic Format)")
    print("="*70)
    
    # =========================================================================
    # PREPARE DATA: Merge all characteristics
    # =========================================================================
    print("\n  Preparing merged dataset...")
    
    df = monthly_df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['fiscal_year_avail'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # Merge fundamentals (annual)
    if 'book_value' not in df.columns or 'gross_profitability' not in df.columns:
        fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
        fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
        
        df = df.merge(
            fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
            on=['co_code', 'fiscal_year_avail'],
            how='left'
        )
    
    # Merge IVOL
    if 'ivol' not in df.columns and len(ivol_df) > 0:
        df = df.merge(ivol_df[['co_code', 'date', 'ivol']], on=['co_code', 'date'], how='left')
    
    # Merge Momentum
    if 'momentum' not in df.columns and len(mom_df) > 0:
        df = df.merge(mom_df[['co_code', 'date', 'momentum']], on=['co_code', 'date'], how='left')
    
    # Calculate derived characteristics (only if book_value exists)
    df['log_size'] = np.log(df['market_cap'].replace(0, np.nan))
    
    if 'book_value' in df.columns:
        df['bm'] = df['book_value'] / df['market_cap']
        df['bm'] = df['bm'].replace([np.inf, -np.inf], np.nan)
    else:
        df['bm'] = np.nan
    
    # Winsorize characteristics (cross-sectionally)
    print("  Winsorizing characteristics...")
    for col in ['bm', 'gross_profitability', 'momentum', 'ivol']:
        if col in df.columns and df[col].notna().sum() > 0:
            df[col] = winsorize_cross_sectional(df, col, 'date', 0.01, 0.99)
    
    # =========================================================================
    # PANEL A: SAMPLE DESCRIPTION
    # =========================================================================
    print("\n  Computing Panel A: Sample Description...")
    
    start_date = df['date'].min()
    end_date = df['date'].max()
    n_months = df['date'].nunique()
    n_years = (end_date - start_date).days / 365.25
    total_obs = len(df)
    unique_firms = df['co_code'].nunique()
    unique_firms_nonfin = df[df['co_code'].isin(non_fin_codes)]['co_code'].nunique()
    firms_per_month = df.groupby('date')['co_code'].nunique()
    avg_firms = firms_per_month.mean()
    
    panel_a = {
        'sample_period_start': start_date.strftime('%B %Y'),
        'sample_period_end': end_date.strftime('%B %Y'),
        'n_months': n_months,
        'n_years': round(n_years, 1),
        'total_stock_months': total_obs,
        'unique_firms_all': unique_firms,
        'unique_firms_nonfin': unique_firms_nonfin,
        'avg_firms_per_month': round(avg_firms, 0),
    }
    
    print(f"    Sample: {panel_a['sample_period_start']} -- {panel_a['sample_period_end']}")
    print(f"    Months: {panel_a['n_months']}, Stock-months: {panel_a['total_stock_months']:,}")
    
    # =========================================================================
    # PANEL B: CROSS-SECTIONAL DISTRIBUTION
    # =========================================================================
    print("\n  Computing Panel B: Cross-Sectional Distributions...")
    
    def calc_distribution_stats(series, name):
        s = series.dropna()
        n = len(s)
        if n == 0:
            return {'variable': name, 'mean': np.nan, 'std': np.nan,
                    'p10': np.nan, 'p25': np.nan, 'p50': np.nan, 'p75': np.nan, 'p90': np.nan, 'n': 0}
        return {
            'variable': name, 'mean': s.mean(), 'std': s.std(),
            'p10': s.quantile(0.10), 'p25': s.quantile(0.25), 'p50': s.quantile(0.50), 
            'p75': s.quantile(0.75), 'p90': s.quantile(0.90), 'n': n
        }
    
    characteristics = [
        ('market_cap', 'Market cap (Rs bn)', 1e-3),
        ('log_size', 'Size (ln market cap)', 1),
        ('bm', 'Book-to-market', 1),
        ('gross_profitability', 'Gross profitability', 1),
        ('momentum', 'Past 12-1 return (%)', 100),
        ('ivol', 'Idio. volatility (%)', 100),
        ('return_1m', 'Monthly return (%)', 100),
    ]
    
    panel_b = []
    for col, label, mult in characteristics:
        if col in df.columns:
            stats = calc_distribution_stats(df[col] * mult, label)
            panel_b.append(stats)
            print(f"    {label}: Mean={stats['mean']:.2f}, P50={stats['p50']:.2f}, N={stats['n']:,}")
    
    panel_b_df = pd.DataFrame(panel_b)
    
    # =========================================================================
    # PANEL C: TIME-SERIES VARIATION
    # =========================================================================
    print("\n  Computing Panel C: Time-Series Variation...")
    
    firms_ts = df.groupby('date')['co_code'].nunique()
    panel_c = {
        'firms_per_month': {
            'mean': firms_ts.mean(), 'std': firms_ts.std(),
            'min': firms_ts.min(), 'max': firms_ts.max(),
        }
    }
    
    if market_ret_monthly is not None and len(market_ret_monthly) > 0:
        mkt_ret = market_ret_monthly['mkt_return_monthly'].dropna() * 100
        panel_c['market_return'] = {
            'mean': mkt_ret.mean(), 'std': mkt_ret.std(),
            'min': mkt_ret.min(), 'max': mkt_ret.max(),
        }
    
    # =========================================================================
    # CREATE FORMATTED DATAFRAME
    # =========================================================================
    all_rows = []
    
    # Panel A
    all_rows.append({'Variable': 'Panel A: Sample Description', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': ''})
    all_rows.append({'Variable': 'Sample period', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 
                     'N': f"{panel_a['sample_period_start']} -- {panel_a['sample_period_end']}"})
    all_rows.append({'Variable': 'Number of months (T)', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': panel_a['n_months']})
    all_rows.append({'Variable': 'Total stock-months', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': f"{panel_a['total_stock_months']:,}"})
    all_rows.append({'Variable': 'Unique firms', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': f"{panel_a['unique_firms_nonfin']:,}"})
    all_rows.append({'Variable': 'Average firms per month', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': f"{panel_a['avg_firms_per_month']:.0f}"})
    all_rows.append({'Variable': '', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': ''})
    
    # Panel B
    all_rows.append({'Variable': 'Panel B: Cross-Sectional Distribution of Firm Characteristics', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': ''})
    all_rows.append({'Variable': 'Variable', 'Mean': 'Mean', 'Std Dev': 'Std Dev', 'P10': 'P10', 'P50': 'P50', 'P90': 'P90', 'N': 'N'})
    
    for _, row in panel_b_df.iterrows():
        all_rows.append({
            'Variable': row['variable'],
            'Mean': f"{row['mean']:.2f}" if pd.notna(row['mean']) else '---',
            'Std Dev': f"{row['std']:.2f}" if pd.notna(row['std']) else '---',
            'P10': f"{row['p10']:.2f}" if pd.notna(row['p10']) else '---',
            'P50': f"{row['p50']:.2f}" if pd.notna(row['p50']) else '---',
            'P90': f"{row['p90']:.2f}" if pd.notna(row['p90']) else '---',
            'N': f"{int(row['n']):,}" if pd.notna(row['n']) else '---',
        })
    all_rows.append({'Variable': '', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': ''})
    
    # Panel C
    all_rows.append({'Variable': 'Panel C: Time-Series Variation', 'Mean': '', 'Std Dev': '', 'P10': '', 'P50': '', 'P90': '', 'N': ''})
    all_rows.append({'Variable': '', 'Mean': 'Mean', 'Std Dev': 'Std Dev', 'P10': 'Min', 'P50': 'Max', 'P90': '', 'N': ''})
    
    fpm = panel_c['firms_per_month']
    all_rows.append({'Variable': 'Firms per month', 'Mean': f"{fpm['mean']:.0f}", 'Std Dev': f"{fpm['std']:.0f}", 
                     'P10': f"{fpm['min']}", 'P50': f"{fpm['max']}", 'P90': '', 'N': ''})
    
    if 'market_return' in panel_c:
        mkt = panel_c['market_return']
        all_rows.append({'Variable': 'Market return (%)', 'Mean': f"{mkt['mean']:.2f}", 'Std Dev': f"{mkt['std']:.2f}",
                         'P10': f"{mkt['min']:.2f}", 'P50': f"{mkt['max']:.2f}", 'P90': '', 'N': ''})
    
    summary_df = pd.DataFrame(all_rows)
    
    print("\n  ✓ Expanded data summary complete!")
    
    return {
        'panel_a': panel_a,
        'panel_b': panel_b_df,
        'panel_c': panel_c,
        'summary_df': summary_df,
    }


def export_expanded_data_summary_latex(expanded_summary, output_path):
    """Export expanded data summary as a LaTeX table."""
    panel_a = expanded_summary['panel_a']
    panel_b = expanded_summary['panel_b']
    panel_c = expanded_summary['panel_c']
    
    latex = r'''\begin{table}[htbp]
        \centering
        \caption{Summary Statistics}
        \label{tab:summary_stats}
        \begin{threeparttable}
        \small
        \begin{tabular}{@{}lrrrrrr@{}}
        \toprule
        \multicolumn{7}{@{}l}{\textit{Panel A: Sample Description}} \\
        \midrule
        '''
    latex += f"\\multicolumn{{4}}{{@{{}}l}}{{Sample period}} & \\multicolumn{{3}}{{r@{{}}}}{{{panel_a['sample_period_start']} -- {panel_a['sample_period_end']}}} \\\\\n"
    latex += f"\\multicolumn{{4}}{{@{{}}l}}{{Number of months ($T$)}} & \\multicolumn{{3}}{{r@{{}}}}{{{panel_a['n_months']}}} \\\\\n"
    latex += f"\\multicolumn{{4}}{{@{{}}l}}{{Total stock-months}} & \\multicolumn{{3}}{{r@{{}}}}{{{panel_a['total_stock_months']:,}}} \\\\\n"
    latex += f"\\multicolumn{{4}}{{@{{}}l}}{{Unique firms}} & \\multicolumn{{3}}{{r@{{}}}}{{{panel_a['unique_firms_nonfin']:,}}} \\\\\n"
    latex += f"\\multicolumn{{4}}{{@{{}}l}}{{Average firms per month}} & \\multicolumn{{3}}{{r@{{}}}}{{{panel_a['avg_firms_per_month']:.0f}}} \\\\\n"
    
    latex += r'''
    \addlinespace
    \midrule
    \multicolumn{7}{@{}l}{\textit{Panel B: Cross-Sectional Distribution of Firm Characteristics}} \\
    \midrule
    Variable & Mean & Std Dev & P10 & P50 & P90 & $N$ \\
    \midrule
    '''
    
    for _, row in panel_b.iterrows():
        latex += f"{row['variable']} & {row['mean']:.2f} & {row['std']:.2f} & {row['p10']:.2f} & {row['p50']:.2f} & {row['p90']:.2f} & {int(row['n']):,} \\\\\n"
    
    latex += r'''
    \addlinespace
    \midrule
    \multicolumn{7}{@{}l}{\textit{Panel C: Time-Series Variation}} \\
    \midrule
    & Mean & Std Dev & Min & Max & & \\
    \cmidrule{1-5}
    '''
    fpm = panel_c['firms_per_month']
    latex += f"Firms per month & {fpm['mean']:.0f} & {fpm['std']:.0f} & {fpm['min']} & {fpm['max']} & & \\\\\n"
    
    if 'market_return' in panel_c:
        mkt = panel_c['market_return']
        latex += f"Market return (\\%) & {mkt['mean']:.2f} & {mkt['std']:.2f} & {mkt['min']:.2f} & {mkt['max']:.2f} & & \\\\\n"
    
    latex += r'''\bottomrule
    \end{tabular}
    \begin{tablenotes}[flushleft]\footnotesize
    \item \textit{Notes:} This table reports summary statistics for the sample. Panel A describes the sample. Panel B reports the pooled cross-sectional distribution of firm characteristics. Market capitalization is in Rs billions. Book-to-market is book equity divided by market equity. Gross profitability is revenues minus cost of goods sold, scaled by assets (Novy-Marx, 2013). Past 12-1 return is the cumulative return from month $t-12$ to $t-2$. Idiosyncratic volatility is the standard deviation of residuals from a market model regression using daily returns over the prior 12 months (annualized). Panel C reports time-series variation in sample composition. P10, P50, and P90 denote the 10th, 50th, and 90th percentiles. Sample excludes financial firms.
    \end{tablenotes}
    \end{threeparttable}
    \end{table}
    '''
    
    with open(output_path, 'w') as f:
        f.write(latex)
    print(f"  LaTeX table saved to: {output_path}")
    return latex



def export_data_summary_formatted(summary_df, writer):
    """
    Export data summary to Excel in the exact format requested.
    All in one sheet with proper column names.
    """
    # Create a clean version for export
    export_df = summary_df.copy()
    
    # Write to Excel
    export_df.to_excel(writer, sheet_name='Data_Summary', index=False, header=False)
    
    return


# =============================================================================
# DOUBLE SORTS: 5x5 AND 2x3 FAMA-FRENCH
# =============================================================================

def run_5x5_double_sort(df, char1, char2, char1_name, char2_name, weight_type='vw', top_n=500, 
                        reverse_premium=False, rebal_char1='annual', rebal_char2='annual'):
    """
    Run 5x5 independent double sort using NYSE-style breakpoints with proper rebalancing.
    
    Parameters:
    -----------
    df : DataFrame with columns: co_code, date, return_1m, market_cap, char1, char2
    char1 : str - First characteristic column (typically 'log_size' or 'market_cap')
    char2 : str - Second characteristic column (e.g., 'ivol', 'bm', 'momentum', 'gp')
    char1_name : str - Display name for char1 (e.g., 'Size')
    char2_name : str - Display name for char2 (e.g., 'IVOL')
    weight_type : 'vw' or 'ew'
    top_n : int - Number of top stocks (by market cap) to use for breakpoints (NYSE-style)
    reverse_premium : bool - If True, calculate Q1-Q5 instead of Q5-Q1 (for IVOL)
    rebal_char1 : 'annual' or 'monthly' - Rebalancing frequency for char1 (Size typically annual)
    rebal_char2 : 'annual' or 'monthly' - Rebalancing frequency for char2
    
    Rebalancing Logic (Fama-French):
    - Size, Value (B/M), Quality (GP): ANNUAL rebalancing in September
      → Assign quintiles using September characteristics, hold for 12 months
    - Momentum, IVOL: MONTHLY rebalancing
      → Recalculate quintiles each month using current characteristics
    
    Returns:
    --------
    results_df : DataFrame with 25 portfolio returns and statistics
    avg_returns : DataFrame with average returns in 5x5 matrix format
    char2_premium : DataFrame showing char2 premium within each char1 quintile
    """
    df = df.copy()
    
    # Ensure date columns
    if 'year' not in df.columns:
        df['year'] = df['date'].dt.year
    if 'month' not in df.columns:
        df['month'] = df['date'].dt.month
    
    # Drop missing values for returns and market cap (characteristics checked later)
    df = df.dropna(subset=['return_1m', 'market_cap'])
    
    if len(df) < 1000:
        print(f"    Insufficient data for {char1_name}-{char2_name} double sort")
        return None, None, None, None, None
    
    # Formation year: Sept uses current year, Oct-Aug uses previous year's September
    df['formation_year'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # ==========================================================================
    # NYSE-STYLE BREAKPOINTS with PROPER REBALANCING
    # Annual: Assign quintiles in September using Sept characteristics, merge to all months
    # Monthly: Recalculate breakpoints and reassign every month
    # ==========================================================================
    
    def assign_quintile_with_bp(val, bp):
        """Assign quintile to a single value using breakpoints."""
        if pd.isna(val):
            return np.nan
        if val <= bp[0]: return 1
        elif val <= bp[1]: return 2
        elif val <= bp[2]: return 3
        elif val <= bp[3]: return 4
        else: return 5
    
    # ----- CHAR1 (typically Size) -----
    if rebal_char1 == 'annual':
        # =======================================================================
        # ANNUAL REBALANCING: Assign quintiles in September using September 
        # characteristics, then merge to all months in the holding period.
        # Stocks keep their September assignment for 12 months.
        # =======================================================================
        
        # Get September data only
        df_sept = df[df['month'] == 9].copy()
        df_sept = df_sept.dropna(subset=[char1])
        
        # Calculate NYSE-style breakpoints for each September
        sept_assignments = []
        for year in df_sept['year'].unique():
            year_data = df_sept[df_sept['year'] == year]
            top_stocks = year_data.nlargest(min(top_n, len(year_data)), 'market_cap')
            char_values = top_stocks[char1].dropna()
            
            if len(char_values) >= 5:
                bp = np.percentile(char_values, [20, 40, 60, 80])
                
                # Assign quintiles to ALL stocks in September using these breakpoints
                year_data = year_data.copy()
                year_data[f'{char1}_q'] = year_data[char1].apply(lambda v: assign_quintile_with_bp(v, bp))
                sept_assignments.append(year_data[['co_code', 'year', f'{char1}_q']])
        
        if sept_assignments:
            sept_q = pd.concat(sept_assignments, ignore_index=True)
            sept_q = sept_q.rename(columns={'year': 'formation_year'})
            
            # Merge September quintile assignments to all months
            df = df.merge(sept_q[['co_code', 'formation_year', f'{char1}_q']], 
                         on=['co_code', 'formation_year'], how='left')
        else:
            df[f'{char1}_q'] = np.nan
    else:
        # Monthly rebalancing: Calculate fresh each month
        char1_breakpoints = get_nyse_breakpoints(df.dropna(subset=[char1]), char1, 5, 'date', top_n)
        
        def assign_monthly(group):
            date = group['date'].iloc[0]
            bp = char1_breakpoints.get(date)
            if bp is None:
                return pd.Series(np.nan, index=group.index)
            return group[char1].apply(lambda v: assign_quintile_with_bp(v, bp))
        
        df[f'{char1}_q'] = df.groupby('date', group_keys=False).apply(assign_monthly)
    
    # ----- CHAR2 (Factor) -----
    if rebal_char2 == 'annual':
        # =======================================================================
        # ANNUAL REBALANCING: Same logic - assign in September, hold for 12 months
        # =======================================================================
        
        df_sept = df[df['month'] == 9].copy()
        df_sept = df_sept.dropna(subset=[char2])
        
        sept_assignments = []
        for year in df_sept['year'].unique():
            year_data = df_sept[df_sept['year'] == year]
            top_stocks = year_data.nlargest(min(top_n, len(year_data)), 'market_cap')
            char_values = top_stocks[char2].dropna()
            
            if len(char_values) >= 5:
                bp = np.percentile(char_values, [20, 40, 60, 80])
                
                year_data = year_data.copy()
                year_data[f'{char2}_q'] = year_data[char2].apply(lambda v: assign_quintile_with_bp(v, bp))
                sept_assignments.append(year_data[['co_code', 'year', f'{char2}_q']])
        
        if sept_assignments:
            sept_q2 = pd.concat(sept_assignments, ignore_index=True)
            sept_q2 = sept_q2.rename(columns={'year': 'formation_year'})
            
            df = df.merge(sept_q2[['co_code', 'formation_year', f'{char2}_q']], 
                         on=['co_code', 'formation_year'], how='left')
        else:
            df[f'{char2}_q'] = np.nan
    else:
        # Monthly rebalancing
        char2_breakpoints = get_nyse_breakpoints(df.dropna(subset=[char2]), char2, 5, 'date', top_n)
        
        def assign_monthly_char2(group):
            date = group['date'].iloc[0]
            bp = char2_breakpoints.get(date)
            if bp is None:
                return pd.Series(np.nan, index=group.index)
            return group[char2].apply(lambda v: assign_quintile_with_bp(v, bp))
        
        df[f'{char2}_q'] = df.groupby('date', group_keys=False).apply(assign_monthly_char2)
    
    df = df.dropna(subset=[f'{char1}_q', f'{char2}_q'])
    df[f'{char1}_q'] = df[f'{char1}_q'].astype(int)
    df[f'{char2}_q'] = df[f'{char2}_q'].astype(int)

    # Use next-month return (t+1) for portfolios formed on month t characteristics
    df = df.sort_values(['co_code', 'date'])
    df['fwd_return'] = df.groupby('co_code')['return_1m'].shift(-1)
    df = df.dropna(subset=['fwd_return'])

    if len(df) == 0:
        return None, None, None, None, None
    
    # Create 25 portfolios
    df['port_id'] = df[f'{char1}_q'].astype(str) + '_' + df[f'{char2}_q'].astype(str)
    
    # Calculate portfolio returns
    port_returns = []
    
    for (date, port_id), group in df.groupby(['date', 'port_id']):
        if len(group) < 1:
            continue        
        if weight_type == 'vw':
            total_mcap = group['market_cap'].sum()
            if total_mcap > 0:
                ret = (group['fwd_return'] * group['market_cap']).sum() / total_mcap
            else:
                ret = group['fwd_return'].mean()
        else:
            ret = group['fwd_return'].mean()
        
        char1_q, char2_q = port_id.split('_')
        port_returns.append({
            'date': date,
            'port_id': port_id,
            f'{char1_name}_Q': int(char1_q),
            f'{char2_name}_Q': int(char2_q),
            'return': ret,
            'n_stocks': len(group)
        })
    
    port_df = pd.DataFrame(port_returns)
    
    if len(port_df) == 0:
        return None, None, None, None, None
    
    # Calculate statistics for each portfolio
    results = []
    for port_id in port_df['port_id'].unique():
        port_data = port_df[port_df['port_id'] == port_id]
        returns = port_data['return']
        
        mean_ret = returns.mean()
        std_ret = returns.std()
        
        # Newey-West t-stat
        t_nw, p_nw = newey_west_tstat(returns, CONFIG['nw_lags'])
        
        char1_q = port_data[f'{char1_name}_Q'].iloc[0]
        char2_q = port_data[f'{char2_name}_Q'].iloc[0]
        
        results.append({
            f'{char1_name}_Quintile': char1_q,
            f'{char2_name}_Quintile': char2_q,
            'Mean_Return_%': mean_ret * 100,
            'Std_Dev_%': std_ret * 100,
            't_stat_NW': t_nw,
            'p_value': p_nw,
            'N_Months': len(returns),
            'Avg_Stocks': port_data['n_stocks'].mean()
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values([f'{char1_name}_Quintile', f'{char2_name}_Quintile'])
    
    # Create 5x5 matrix of average returns
    avg_returns = results_df.pivot(
        index=f'{char1_name}_Quintile', 
        columns=f'{char2_name}_Quintile', 
        values='Mean_Return_%'
    )
    avg_returns.index.name = char1_name
    avg_returns.columns.name = char2_name
    
    # ==========================================================================
    # ACADEMIC STANDARD: Report premium at EACH level of the other characteristic
    # ==========================================================================
    
    # --------------------------------------------------------------------------
    # 1. Char2 premium within each Char1 quintile (e.g., HML within each Size quintile)
    # For most factors: Q5 - Q1 (e.g., HML = High B/M - Low B/M)
    # For IVOL: Q1 - Q5 (Low volatility - High volatility)
    # --------------------------------------------------------------------------
    char2_premium = []
    for q1 in range(1, 6):
        q1_data = results_df[results_df[f'{char1_name}_Quintile'] == q1]
        if len(q1_data) >= 2:
            q5_ret = q1_data[q1_data[f'{char2_name}_Quintile'] == 5]['Mean_Return_%'].values
            q1_ret = q1_data[q1_data[f'{char2_name}_Quintile'] == 1]['Mean_Return_%'].values
            if len(q5_ret) > 0 and len(q1_ret) > 0:
                # Get time series for t-stat
                q1_ts = port_df[(port_df[f'{char1_name}_Q'] == q1) & (port_df[f'{char2_name}_Q'] == 1)].set_index('date')['return']
                q5_ts = port_df[(port_df[f'{char1_name}_Q'] == q1) & (port_df[f'{char2_name}_Q'] == 5)].set_index('date')['return']
                
                # Align dates
                common_dates = q1_ts.index.intersection(q5_ts.index)
                if len(common_dates) > 12:
                    # Premium direction: Q5-Q1 for most factors, Q1-Q5 for IVOL
                    if reverse_premium:
                        spread_ts = q1_ts.loc[common_dates] - q5_ts.loc[common_dates]
                        premium_value = q1_ret[0] - q5_ret[0]
                    else:
                        spread_ts = q5_ts.loc[common_dates] - q1_ts.loc[common_dates]
                        premium_value = q5_ret[0] - q1_ret[0]
                    
                    t_nw, p_nw = newey_west_tstat(spread_ts, CONFIG['nw_lags'])
                    
                    char2_premium.append({
                        f'{char1_name}_Quintile': q1,
                        f'{char2_name}_Premium_%': premium_value,
                        't_stat_NW': t_nw,
                        'p_value': p_nw
                    })
    
    char2_premium_df = pd.DataFrame(char2_premium) if char2_premium else None
    
    # --------------------------------------------------------------------------
    # 2. Char1 premium within each Char2 quintile (e.g., SMB within each B/M quintile)
    # For Size (char1): Always Q1 - Q5 (Small - Big)
    # --------------------------------------------------------------------------
    char1_premium = []
    for q2 in range(1, 6):
        q2_data = results_df[results_df[f'{char2_name}_Quintile'] == q2]
        if len(q2_data) >= 2:
            small_ret = q2_data[q2_data[f'{char1_name}_Quintile'] == 1]['Mean_Return_%'].values
            big_ret = q2_data[q2_data[f'{char1_name}_Quintile'] == 5]['Mean_Return_%'].values
            if len(small_ret) > 0 and len(big_ret) > 0:
                # Get time series for t-stat
                small_ts = port_df[(port_df[f'{char1_name}_Q'] == 1) & (port_df[f'{char2_name}_Q'] == q2)].set_index('date')['return']
                big_ts = port_df[(port_df[f'{char1_name}_Q'] == 5) & (port_df[f'{char2_name}_Q'] == q2)].set_index('date')['return']
                
                # Align dates
                common_dates = small_ts.index.intersection(big_ts.index)
                if len(common_dates) > 12:
                    # SMB = Small - Big (Q1 - Q5)
                    spread_ts = small_ts.loc[common_dates] - big_ts.loc[common_dates]
                    premium_value = small_ret[0] - big_ret[0]
                    
                    t_nw, p_nw = newey_west_tstat(spread_ts, CONFIG['nw_lags'])
                    
                    char1_premium.append({
                        f'{char2_name}_Quintile': q2,
                        f'{char1_name}_Premium_%': premium_value,
                        't_stat_NW': t_nw,
                        'p_value': p_nw
                    })
    
    char1_premium_df = pd.DataFrame(char1_premium) if char1_premium else None
    
    # ==========================================================================
    # AGGREGATE FACTOR PREMIUM: Average Q5-Q1 spread across all size quintiles
    # This gives a single t-stat for the overall factor premium after size control
    # ==========================================================================
    aggregate_stats = None
    
    # Build monthly time series of the average factor spread across size quintiles
    # For each month: avg of (Q5-Q1 within Size Q1), (Q5-Q1 within Size Q2), ..., (Q5-Q1 within Size Q5)
    monthly_spreads = {}
    
    for date in port_df['date'].unique():
        date_data = port_df[port_df['date'] == date]
        spreads_this_month = []
        
        for size_q in range(1, 6):
            q1_ret = date_data[(date_data[f'{char1_name}_Q'] == size_q) & (date_data[f'{char2_name}_Q'] == 1)]['return'].values
            q5_ret = date_data[(date_data[f'{char1_name}_Q'] == size_q) & (date_data[f'{char2_name}_Q'] == 5)]['return'].values
            
            if len(q1_ret) > 0 and len(q5_ret) > 0:
                if reverse_premium:
                    spread = q1_ret[0] - q5_ret[0]  # Low - High for IVOL
                else:
                    spread = q5_ret[0] - q1_ret[0]  # High - Low for others
                spreads_this_month.append(spread)
        
        if len(spreads_this_month) >= 3:  # Require at least 3 size quintiles
            monthly_spreads[date] = np.mean(spreads_this_month)
    
    if len(monthly_spreads) > 24:  # Require at least 24 months
        spread_series = pd.Series(monthly_spreads)
        avg_premium = spread_series.mean() * 100  # Convert to %
        std_premium = spread_series.std() * 100
        t_nw_agg, p_nw_agg = newey_west_tstat(spread_series, CONFIG['nw_lags'])
        
        aggregate_stats = {
            'Factor': char2_name,
            'Avg_Premium_%': avg_premium,
            'Std_%': std_premium,
            't_stat_NW': t_nw_agg,
            'p_value': p_nw_agg,
            'N_Months': len(spread_series)
        }
    
    # Return BOTH margin premiums (academic standard)
    return results_df, avg_returns, char2_premium_df, char1_premium_df, aggregate_stats


def run_2x3_fama_french_sort(df, size_char, factor_char, factor_name, weight_type='vw', top_n=500, 
                             rebal_factor='annual'):
    """
    Run 2x3 Fama-French style sort for factor construction using NYSE-style breakpoints
    with PROPER rebalancing frequency.
    
    Methodology:
    - Size: Median split using TOP_N stocks' median (Small/Big)
    - Factor: 30th/70th percentile using TOP_N stocks (Low/Medium/High)
    - Creates 6 portfolios: SL, SM, SH, BL, BM, BH
    
    Factor construction:
    - Factor = (SH + BH)/2 - (SL + BL)/2  (High minus Low)
    - SMB = (SL + SM + SH)/3 - (BL + BM + BH)/3
    - For IVOL: Factor = (SL + BL)/2 - (SH + BH)/2 (Low minus High)
    
    Rebalancing (Fama-French standard):
    - Size (median): ALWAYS annual in September (like FF)
      → Assign S/B in September, hold for 12 months
    - Value (B/M), Quality (GP): Annual in September
      → Assign L/M/H in September, hold for 12 months
    - Momentum, IVOL: Monthly rebalancing
      → Recalculate L/M/H each month
    
    Parameters:
    -----------
    df : DataFrame
    size_char : str - Size characteristic column ('log_size' or 'market_cap')
    factor_char : str - Factor characteristic column
    factor_name : str - Display name (e.g., 'HML', 'WML', 'QMJ', 'IVOL')
    weight_type : 'vw' or 'ew'
    top_n : int - Number of top stocks for breakpoints (default 500)
    rebal_factor : 'annual' or 'monthly' - Rebalancing frequency for the factor
                   Size is ALWAYS annual (Fama-French standard)
    
    Returns:
    --------
    results_df : DataFrame with 6 portfolio statistics
    factor_returns : Series with constructed factor returns
    smb_returns : Series with size-neutral SMB returns
    """
    df = df.copy()
    
    # Ensure date columns
    if 'year' not in df.columns:
        df['year'] = df['date'].dt.year
    if 'month' not in df.columns:
        df['month'] = df['date'].dt.month
    
    # Drop missing values for returns (characteristics checked later)
    df = df.dropna(subset=['return_1m', 'market_cap'])
    
    if len(df) < 500:
        print(f"    Insufficient data for 2x3 {factor_name} sort")
        return None, None, None, None, None
    
    # Formation year: Oct-Aug uses previous September, Sept uses current September
    df['formation_year'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # ==========================================================================
    # SIZE: ALWAYS ANNUAL REBALANCING (Fama-French Standard)
    # Assign S/B in September using September size, hold for 12 months
    # ==========================================================================
    
    df_sept = df[df['month'] == 9].copy()
    df_sept = df_sept.dropna(subset=[size_char])
    
    # Assign size groups in September, then merge to all months
    size_assignments = []
    for year in df_sept['year'].unique():
        year_data = df_sept[df_sept['year'] == year]
        top_stocks = year_data.nlargest(min(top_n, len(year_data)), 'market_cap')
        median_size = top_stocks[size_char].median()
        
        # Assign S/B to ALL stocks in September based on median
        year_data = year_data.copy()
        year_data['size_group'] = np.where(year_data[size_char] <= median_size, 'S', 'B')
        size_assignments.append(year_data[['co_code', 'year', 'size_group']])
    
    if size_assignments:
        size_q = pd.concat(size_assignments, ignore_index=True)
        size_q = size_q.rename(columns={'year': 'formation_year'})
        df = df.merge(size_q[['co_code', 'formation_year', 'size_group']], 
                     on=['co_code', 'formation_year'], how='left')
    else:
        df['size_group'] = np.nan
    
    # ==========================================================================
    # FACTOR: Annual or Monthly rebalancing depending on factor type
    # ==========================================================================
    
    if rebal_factor == 'annual':
        # =======================================================================
        # ANNUAL: Assign L/M/H in September using September characteristics
        # =======================================================================
        df_sept_factor = df[df['month'] == 9].copy()
        df_sept_factor = df_sept_factor.dropna(subset=[factor_char])
        
        factor_assignments = []
        for year in df_sept_factor['year'].unique():
            year_data = df_sept_factor[df_sept_factor['year'] == year]
            top_stocks = year_data.nlargest(min(top_n, len(year_data)), 'market_cap')
            char_values = top_stocks[factor_char].dropna()
            
            if len(char_values) >= 3:
                p30 = char_values.quantile(0.30)
                p70 = char_values.quantile(0.70)
                
                # Assign L/M/H to ALL stocks in September
                year_data = year_data.copy()
                year_data['factor_group'] = year_data[factor_char].apply(
                    lambda v: 'L' if v <= p30 else ('H' if v > p70 else 'M')
                )
                factor_assignments.append(year_data[['co_code', 'year', 'factor_group']])
        
        if factor_assignments:
            factor_q = pd.concat(factor_assignments, ignore_index=True)
            factor_q = factor_q.rename(columns={'year': 'formation_year'})
            df = df.merge(factor_q[['co_code', 'formation_year', 'factor_group']], 
                         on=['co_code', 'formation_year'], how='left')
        else:
            df['factor_group'] = np.nan
    
    else:
        # =======================================================================
        # MONTHLY: Recalculate L/M/H each month using current characteristics
        # =======================================================================
        df_factor = df.dropna(subset=[factor_char])
        
        # Calculate breakpoints for each month
        factor_bp = {}
        for date, group in df_factor.groupby('date'):
            top_stocks = group.nlargest(min(top_n, len(group)), 'market_cap')
            char_values = top_stocks[factor_char].dropna()
            if len(char_values) >= 3:
                factor_bp[date] = (char_values.quantile(0.30), char_values.quantile(0.70))
        
        def assign_factor_monthly(row):
            date = row['date']
            bp = factor_bp.get(date)
            if bp is None:
                return np.nan
            val = row[factor_char]
            if pd.isna(val):
                return np.nan
            p30, p70 = bp
            if val <= p30:
                return 'L'
            elif val > p70:
                return 'H'
            else:
                return 'M'
        
        df['factor_group'] = df.apply(assign_factor_monthly, axis=1)
    
    df = df.dropna(subset=['size_group', 'factor_group'])

    # Use next-month return (t+1) for portfolios formed on month t characteristics
    df = df.sort_values(['co_code', 'date'])
    df['fwd_return'] = df.groupby('co_code')['return_1m'].shift(-1)
    df = df.dropna(subset=['fwd_return'])

    if len(df) == 0:
        return None, None, None, None, None
    
    # Create 6 portfolios
    df['port_id'] = df['size_group'] + df['factor_group'].astype(str)
    
    # Calculate portfolio returns
    port_returns = []
    
    for (date, port_id), group in df.groupby(['date', 'port_id']):
        if len(group) < 1:
            continue
        
        if weight_type == 'vw':
            total_mcap = group['market_cap'].sum()
            if total_mcap > 0:
                ret = (group['fwd_return'] * group['market_cap']).sum() / total_mcap
            else:
                ret = group['fwd_return'].mean()
        else:
            ret = group['fwd_return'].mean()
        
        port_returns.append({
            'date': date,
            'port_id': port_id,
            'return': ret,
            'n_stocks': len(group)
        })
    
    port_df = pd.DataFrame(port_returns)
    
    if len(port_df) == 0:
        return None, None, None, None, None
    
    # Pivot to wide format
    port_wide = port_df.pivot(index='date', columns='port_id', values='return')
    
    # Calculate statistics for each portfolio
    results = []
    for port_id in ['SL', 'SM', 'SH', 'BL', 'BM', 'BH']:
        if port_id not in port_wide.columns:
            continue
        returns = port_wide[port_id].dropna()
        
        mean_ret = returns.mean()
        std_ret = returns.std()
        t_nw, p_nw = newey_west_tstat(returns, CONFIG['nw_lags'])
        
        results.append({
            'Portfolio': port_id,
            'Size': 'Small' if port_id[0] == 'S' else 'Big',
            f'{factor_name}': {'L': 'Low', 'M': 'Medium', 'H': 'High'}[port_id[1]],
            'Mean_Return_%': mean_ret * 100,
            'Std_Dev_%': std_ret * 100,
            't_stat_NW': t_nw,
            'p_value': p_nw,
            'N_Months': len(returns)
        })
    
    results_df = pd.DataFrame(results)
    
    # Construct factor returns
    # For HML/WML/QMJ: Factor = (SH + BH)/2 - (SL + BL)/2  (High minus Low)
    # For IVOL: Factor = (SL + BL)/2 - (SH + BH)/2  (Low minus High - low vol beats high vol)
    
    required_cols = ['SH', 'BH', 'SL', 'BL', 'SM', 'BM']
    if not all(col in port_wide.columns for col in required_cols):
        print(f"    Missing portfolios for {factor_name}")
        return results_df, None, None, None, None
    
    # Factor direction depends on factor type
    if factor_name == 'IVOL':
        # IVOL: Low minus High (low volatility beats high volatility)
        factor_returns = ((port_wide['SL'] + port_wide['BL']) / 2 - 
                          (port_wide['SH'] + port_wide['BH']) / 2)
        # Factor by Size group (academic standard: report within Small AND Big)
        factor_small = port_wide['SL'] - port_wide['SH']  # Low - High within Small
        factor_big = port_wide['BL'] - port_wide['BH']    # Low - High within Big
    else:
        # HML, WML, QMJ: High minus Low
        factor_returns = ((port_wide['SH'] + port_wide['BH']) / 2 - 
                          (port_wide['SL'] + port_wide['BL']) / 2)
        # Factor by Size group (academic standard: report within Small AND Big)
        factor_small = port_wide['SH'] - port_wide['SL']  # High - Low within Small
        factor_big = port_wide['BH'] - port_wide['BL']    # High - Low within Big
    factor_returns.name = factor_name
    factor_small.name = f'{factor_name}_Small'
    factor_big.name = f'{factor_name}_Big'
    
    # SMB within this factor sort (aggregate)
    smb_returns = ((port_wide['SL'] + port_wide['SM'] + port_wide['SH']) / 3 - 
                   (port_wide['BL'] + port_wide['BM'] + port_wide['BH']) / 3)
    smb_returns.name = f'SMB_{factor_name}'
    
    # SMB by factor level (academic standard: SMB within Low, Mid, High)
    smb_low = port_wide['SL'] - port_wide['BL']   # Small - Big within Low factor
    smb_mid = port_wide['SM'] - port_wide['BM']   # Small - Big within Mid factor
    smb_high = port_wide['SH'] - port_wide['BH']  # Small - Big within High factor
    smb_low.name = f'SMB_Low{factor_name}'
    smb_mid.name = f'SMB_Mid{factor_name}'
    smb_high.name = f'SMB_High{factor_name}'
    
    # Return expanded results for academic standard reporting
    factor_by_size = pd.DataFrame({
        f'{factor_name}_Small': factor_small,
        f'{factor_name}_Big': factor_big,
        f'{factor_name}': factor_returns
    })
    
    smb_by_factor = pd.DataFrame({
        'SMB_Low': smb_low,
        'SMB_Mid': smb_mid,
        'SMB_High': smb_high,
        'SMB': smb_returns
    })
    
    return results_df, factor_returns, smb_returns, factor_by_size, smb_by_factor


def run_all_double_sorts(baseline_df, fund_df, ivol_df, mom_df, weight_type='vw'):
    """
    Run all double sorts: 5x5 Size with each factor, and 2x3 Fama-French construction.
    
    Returns:
    --------
    double_sort_5x5 : dict with results for each Size-Factor combination
    double_sort_2x3 : dict with 2x3 Fama-French factor construction results
    """
    print("\n" + "="*70)
    print("DOUBLE SORTS ANALYSIS")
    print("="*70)
    
    df = baseline_df.copy()
    
    # Ensure characteristics are available
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['fiscal_year_avail'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # Merge fundamentals if not already present
    if 'book_value' not in df.columns:
        fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
        fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
        df = df.merge(
            fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
            on=['co_code', 'fiscal_year_avail'], how='left'
        )
    
    if 'ivol' not in df.columns:
        df = df.merge(ivol_df, on=['co_code', 'date'], how='left')
    
    if 'momentum' not in df.columns:
        df = df.merge(mom_df, on=['co_code', 'date'], how='left')
    
    # Calculate characteristics
    df['log_size'] = np.log(df['market_cap'])
    df['bm'] = np.where(
        (df['market_cap'] > 0) & (df['book_value'] > 0),
        df['book_value'] / df['market_cap'],
        np.nan
    )
    df['bm'] = winsorize_cross_sectional(df, 'bm', 'date', 0.01, 0.99)
    df['gp'] = df['gross_profitability']
    
    # =========================================================================
    # 5x5 Double Sorts: Size with each factor (NYSE-style breakpoints)
    # =========================================================================
    print("\n  Running 5x5 Double Sorts (Size × Factor) with NYSE-style breakpoints...")
    print(f"    Using top {CONFIG['breakpoint_top_n']} stocks for breakpoints")
    
    double_sort_5x5 = {}
    
    # ==========================================================================
    # Part 1: Size × Factor sorts (factor premium within each size quintile)
    # ==========================================================================
    # Factor configs: (char_col, display_name, reverse_premium, rebal_frequency)
    # reverse_premium=True for IVOL (Q1-Q5: Low vol - High vol)
    # reverse_premium=False for others (Q5-Q1: High - Low)
    # rebal_frequency: 'annual' for Value/Quality, 'monthly' for Momentum/IVOL
    factor_chars = {
        'IVOL': ('ivol', 'IVOL', True, 'monthly'),           # Low vol - High vol, monthly rebal
        'Value': ('bm', 'B/M', False, 'annual'),             # High B/M - Low B/M, annual rebal
        'Momentum': ('momentum', 'Mom', False, 'monthly'),   # High mom - Low mom, monthly rebal
        'Quality': ('gp', 'GP', False, 'annual'),            # High GP - Low GP, annual rebal
    }
    
    aggregate_5x5_stats = []  # Collect aggregate stats for all factors
    
    for factor_key, (char_col, char_display, reverse_prem, rebal_factor) in factor_chars.items():
        print(f"\n    Size × {factor_key} ({rebal_factor} rebal)...")
        
        # Size is ALWAYS annual, factor rebalancing depends on factor type
        results_df, avg_returns, factor_premium_df, smb_premium_df, agg_stats = run_5x5_double_sort(
            df, 'market_cap', char_col, 'Size', char_display, weight_type,
            top_n=CONFIG['breakpoint_top_n'],
            reverse_premium=reverse_prem,
            rebal_char1='annual',     # Size: ALWAYS annual (Fama-French)
            rebal_char2=rebal_factor  # Factor: annual for Value/Quality, monthly for Mom/IVOL
        )
        
        if results_df is not None:
            double_sort_5x5[f'Size_{factor_key}'] = {
                'results': results_df,
                'matrix': avg_returns,
                'factor_premium_by_size': factor_premium_df,  # e.g., HML within each Size quintile
                'smb_premium_by_factor': smb_premium_df,       # SMB within each Factor quintile
                'aggregate_stats': agg_stats
            }
            if agg_stats:
                aggregate_5x5_stats.append(agg_stats)
                print(f"      ✓ {len(results_df)} portfolios | Avg {char_display} Premium: {agg_stats['Avg_Premium_%']:.2f}% (t={agg_stats['t_stat_NW']:.2f})")
            else:
                print(f"      ✓ {len(results_df)} portfolios")
        else:
            print(f"      ✗ Failed")
    
    # ==========================================================================
    # Part 2: B/M × Size sort (SIZE premium within each B/M quintile = SMB)
    # This is REDUNDANT with above but kept for explicit SMB calculation
    # ==========================================================================
    print(f"\n    B/M × Size (SMB premium by B/M quintile, annual rebal)...")
    
    # For SMB: reverse_premium=True because we want Q1-Q5 (Small - Big)
    results_df, avg_returns, size_premium_df, hml_premium_df, agg_stats = run_5x5_double_sort(
        df, 'bm', 'market_cap', 'B/M', 'Size', weight_type,
        top_n=CONFIG['breakpoint_top_n'],
        reverse_premium=True,      # Q1-Q5 = Small - Big
        rebal_char1='annual',      # B/M: annual
        rebal_char2='annual'       # Size: annual
    )
    
    if results_df is not None:
        double_sort_5x5['BM_Size_SMB'] = {
            'results': results_df,
            'matrix': avg_returns,
            'smb_premium_by_bm': size_premium_df,   # SMB within each B/M quintile
            'hml_premium_by_size': hml_premium_df,  # HML within each Size quintile (bonus)
            'aggregate_stats': agg_stats
        }
        if agg_stats:
            # Add SMB to aggregate stats
            agg_stats['Factor'] = 'SMB'  # Rename from 'Size' to 'SMB'
            aggregate_5x5_stats.append(agg_stats)
            print(f"      ✓ {len(results_df)} portfolios | Avg SMB Premium: {agg_stats['Avg_Premium_%']:.2f}% (t={agg_stats['t_stat_NW']:.2f})")
        else:
            print(f"      ✓ {len(results_df)} portfolios")
    else:
        print(f"      ✗ Failed")
    
    # Store aggregate 5x5 summary
    if aggregate_5x5_stats:
        double_sort_5x5['Aggregate_Summary'] = pd.DataFrame(aggregate_5x5_stats)
    
    # =========================================================================
    # 2x3 Fama-French Factor Construction (NYSE-style breakpoints)
    # =========================================================================
    print("\n  Running 2x3 Fama-French Factor Construction with NYSE-style breakpoints...")
    
    double_sort_2x3 = {}
    
    # FF factors: (char_col, char_display, rebal_frequency)
    # Rebalancing: Annual for Value/Quality, Monthly for Momentum/IVOL
    ff_factors = {
        'HML': ('bm', 'Value', 'annual'),           # Value: annual rebal (Fama-French)
        'WML': ('momentum', 'Momentum', 'monthly'), # Momentum: monthly rebal
        'QMJ': ('gp', 'Quality', 'annual'),         # Quality: annual rebal
        'IVOL': ('ivol', 'IVOL', 'monthly'),        # IVOL: monthly rebal
    }
    
    all_ff_factor_returns = {}
    all_ff_smb_returns = {}
    all_ff_factor_by_size = {}      # Factor within Small vs Big
    all_ff_smb_by_factor_level = {} # SMB within Low/Mid/High
    
    for factor_key, (char_col, char_display, rebal_factor) in ff_factors.items():
        print(f"\n    2x3 {factor_key} ({char_display}, {rebal_factor} rebal)...")
        
        results_df, factor_ret, smb_ret, factor_by_size, smb_by_factor = run_2x3_fama_french_sort(
            df, 'market_cap', char_col, factor_key, weight_type,
            top_n=CONFIG['breakpoint_top_n'],
            rebal_factor=rebal_factor  # Annual for HML/QMJ, Monthly for WML/IVOL
        )
        
        if results_df is not None:
            double_sort_2x3[factor_key] = {
                'portfolios': results_df,
                'factor_returns': factor_ret,
                'smb_returns': smb_ret,
                'factor_by_size': factor_by_size,      # Factor within Small vs Big
                'smb_by_factor_level': smb_by_factor   # SMB within Low/Mid/High
            }
            
            if factor_ret is not None:
                all_ff_factor_returns[factor_key] = factor_ret
                all_ff_factor_by_size[factor_key] = factor_by_size
                
                # Calculate factor statistics
                mean_ret = factor_ret.mean() * 100
                t_nw, p_nw = newey_west_tstat(factor_ret, CONFIG['nw_lags'])
                print(f"      ✓ {factor_key}: {mean_ret:.2f}%/mo (t={t_nw:.2f})")
            
            if smb_ret is not None:
                all_ff_smb_returns[f'SMB_{factor_key}'] = smb_ret
                all_ff_smb_by_factor_level[factor_key] = smb_by_factor
        else:
            print(f"      ✗ Failed")
    
    # Combine all 2x3 factor returns into a DataFrame
    if all_ff_factor_returns:
        ff_factors_df = pd.DataFrame(all_ff_factor_returns)
        double_sort_2x3['combined_factors'] = ff_factors_df
        
        # Also combine SMB returns
        if all_ff_smb_returns:
            smb_factors_df = pd.DataFrame(all_ff_smb_returns)
            double_sort_2x3['combined_smb'] = smb_factors_df
        
        # Calculate summary statistics for factors AND SMB
        ff_summary = []
        
        # Add factor statistics
        for col in ff_factors_df.columns:
            returns = ff_factors_df[col].dropna()
            mean_ret = returns.mean()
            std_ret = returns.std()
            t_nw, p_nw = newey_west_tstat(returns, CONFIG['nw_lags'])
            sharpe = mean_ret / std_ret * np.sqrt(12) if std_ret > 0 else 0
            
            ff_summary.append({
                'Factor': col,
                'Mean_%/mo': mean_ret * 100,
                'Std_%': std_ret * 100,
                't_stat_NW': t_nw,
                'p_value': p_nw,
                'Sharpe': sharpe,
                'N_Months': len(returns)
            })
        
        # Add SMB from Value sort (Fama-French standard: SMB sorted by B/M)
        if 'SMB_HML' in all_ff_smb_returns:
            smb_hml = all_ff_smb_returns['SMB_HML'].dropna()
            mean_smb = smb_hml.mean()
            std_smb = smb_hml.std()
            t_smb, p_smb = newey_west_tstat(smb_hml, CONFIG['nw_lags'])
            sharpe_smb = mean_smb / std_smb * np.sqrt(12) if std_smb > 0 else 0
            
            ff_summary.append({
                'Factor': 'SMB',  # Standard Fama-French SMB (from Value sort)
                'Mean_%/mo': mean_smb * 100,
                'Std_%': std_smb * 100,
                't_stat_NW': t_smb,
                'p_value': p_smb,
                'Sharpe': sharpe_smb,
                'N_Months': len(smb_hml)
            })
        
        double_sort_2x3['summary'] = pd.DataFrame(ff_summary)
        
        # =================================================================
        # ACADEMIC STANDARD: Factor premium by Size (Small vs Big)
        # FF papers report HML_Small, HML_Big, and HML separately
        # =================================================================
        factor_by_size_rows = []
        for factor_key, factor_by_size_df in all_ff_factor_by_size.items():
            if factor_by_size_df is None:
                continue
            for col in factor_by_size_df.columns:
                returns = factor_by_size_df[col].dropna()
                mean_ret = returns.mean()
                std_ret = returns.std()
                t_nw, p_nw = newey_west_tstat(returns, CONFIG['nw_lags'])
                
                # Determine size group from column name
                if '_Small' in col:
                    size_group = 'Small'
                elif '_Big' in col:
                    size_group = 'Big'
                else:
                    size_group = 'Average'
                
                factor_by_size_rows.append({
                    'Factor': factor_key,
                    'Size_Group': size_group,
                    'Mean_%/mo': mean_ret * 100,
                    'Std_%': std_ret * 100,
                    't_stat_NW': t_nw,
                    'p_value': p_nw,
                    'N_Months': len(returns)
                })
        
        if factor_by_size_rows:
            double_sort_2x3['factor_by_size'] = pd.DataFrame(factor_by_size_rows)
        
        # =================================================================
        # ACADEMIC STANDARD: SMB by Factor Level (Low, Mid, High)
        # FF papers report SMB_Low, SMB_Mid, SMB_High, and SMB separately
        # =================================================================
        smb_by_level_rows = []
        for factor_key, smb_by_factor_df in all_ff_smb_by_factor_level.items():
            if smb_by_factor_df is None:
                continue
            for col in smb_by_factor_df.columns:
                returns = smb_by_factor_df[col].dropna()
                mean_ret = returns.mean()
                std_ret = returns.std()
                t_nw, p_nw = newey_west_tstat(returns, CONFIG['nw_lags'])
                
                # Determine factor level from column name
                if 'Low' in col:
                    factor_level = 'Low'
                elif 'Mid' in col:
                    factor_level = 'Mid'
                elif 'High' in col:
                    factor_level = 'High'
                else:
                    factor_level = 'Average'
                
                smb_by_level_rows.append({
                    'Factor_Sort': factor_key,
                    'Factor_Level': factor_level,
                    'SMB_Mean_%/mo': mean_ret * 100,
                    'Std_%': std_ret * 100,
                    't_stat_NW': t_nw,
                    'p_value': p_nw,
                    'N_Months': len(returns)
                })
        
        if smb_by_level_rows:
            double_sort_2x3['smb_by_factor_level'] = pd.DataFrame(smb_by_level_rows)
    
    return double_sort_5x5, double_sort_2x3


def export_double_sorts_to_excel(writer, double_sort_5x5, double_sort_2x3):
    """Export double sort results to Excel sheets."""
    
    print("\n  Exporting double sorts...")
    
    # =========================================================================
    # 5x5 Double Sorts
    # =========================================================================
    
    # Aggregate 5x5 factor premium summary (single t-stat for each factor)
    if 'Aggregate_Summary' in double_sort_5x5:
        agg_df = double_sort_5x5['Aggregate_Summary']
        agg_df.to_excel(writer, sheet_name='5x5_Aggregate_Summary', index=False)
        print(f"    5x5 Aggregate Summary: {len(agg_df)} factors")
    
    # ==========================================================================
    # ACADEMIC STANDARD: Report BOTH factor premium by size AND SMB by factor
    # ==========================================================================
    factor_by_size_summary = []  # Factor premium (e.g., HML) within each Size quintile
    smb_by_factor_summary = []   # SMB within each Factor quintile
    
    for sort_name, data in double_sort_5x5.items():
        if sort_name == 'Aggregate_Summary':
            continue
        
        # 1. Factor premium by Size quintile (e.g., HML by Size, Mom by Size)
        factor_prem_df = data.get('factor_premium_by_size')
        if factor_prem_df is None:
            factor_prem_df = data.get('smb_premium_by_bm')
        if factor_prem_df is not None and isinstance(factor_prem_df, pd.DataFrame) and not factor_prem_df.empty:
            for _, row in factor_prem_df.iterrows():
                quintile_col = [c for c in factor_prem_df.columns if 'Quintile' in c]
                premium_col = [c for c in factor_prem_df.columns if 'Premium' in c]
                
                factor_by_size_summary.append({
                    'Double_Sort': sort_name,
                    'Quintile': row[quintile_col[0]] if quintile_col else np.nan,
                    'Factor_Premium_%': row[premium_col[0]] if premium_col else np.nan,
                    't_stat_NW': row.get('t_stat_NW', np.nan),
                    'p_value': row.get('p_value', np.nan)
                })
        
        # 2. SMB by Factor quintile (e.g., SMB by B/M, SMB by Momentum)
        smb_prem_df = data.get('smb_premium_by_factor')
        if smb_prem_df is None:
            smb_prem_df = data.get('hml_premium_by_size')
        if smb_prem_df is not None and isinstance(smb_prem_df, pd.DataFrame) and not smb_prem_df.empty:
            for _, row in smb_prem_df.iterrows():
                quintile_col = [c for c in smb_prem_df.columns if 'Quintile' in c]
                premium_col = [c for c in smb_prem_df.columns if 'Premium' in c]
                
                smb_by_factor_summary.append({
                    'Double_Sort': sort_name,
                    'Quintile': row[quintile_col[0]] if quintile_col else np.nan,
                    'SMB_Premium_%': row[premium_col[0]] if premium_col else np.nan,
                    't_stat_NW': row.get('t_stat_NW', np.nan),
                    'p_value': row.get('p_value', np.nan)
                })
    
    if factor_by_size_summary:
        factor_df = pd.DataFrame(factor_by_size_summary)
        factor_df.to_excel(writer, sheet_name='5x5_FactorPrem_by_Size', index=False)
        print(f"    Factor Premium by Size: {len(factor_df)} rows")
    
    if smb_by_factor_summary:
        smb_df = pd.DataFrame(smb_by_factor_summary)
        smb_df.to_excel(writer, sheet_name='5x5_SMB_by_Factor', index=False)
        print(f"    SMB by Factor: {len(smb_df)} rows")
    
    # Legacy summary (for backward compatibility)
    summary_5x5 = factor_by_size_summary  # Use factor by size as main summary
    
    if summary_5x5:
        summary_5x5_df = pd.DataFrame(summary_5x5)
        summary_5x5_df.to_excel(writer, sheet_name='DoubleSorts_5x5_Summary', index=False)
        print(f"    5x5 By-Quintile Summary: {len(summary_5x5_df)} rows")
    
    # Individual 5x5 matrices
    for sort_name, data in double_sort_5x5.items():
        if sort_name == 'Aggregate_Summary':
            continue
        if data.get('matrix') is not None:
            sheet_name = f'5x5_{sort_name}'[:31]  # Excel sheet name limit
            data['matrix'].to_excel(writer, sheet_name=sheet_name)
            print(f"    {sheet_name}")
        
        if data.get('results') is not None:
            sheet_name = f'5x5_{sort_name}_Detail'[:31]
            data['results'].to_excel(writer, sheet_name=sheet_name, index=False)
    
    # =========================================================================
    # 2x3 Fama-French Construction
    # =========================================================================
    
    # Summary of 2x3 factors
    if 'summary' in double_sort_2x3:
        double_sort_2x3['summary'].to_excel(writer, sheet_name='FF_2x3_Summary', index=False)
        print(f"    2x3 Summary: {len(double_sort_2x3['summary'])} factors")
    
    # ACADEMIC STANDARD: Factor premium by Size (Small vs Big)
    if 'factor_by_size' in double_sort_2x3:
        double_sort_2x3['factor_by_size'].to_excel(writer, sheet_name='2x3_Factor_by_Size', index=False)
        print(f"    2x3 Factor by Size: {len(double_sort_2x3['factor_by_size'])} rows (academic std)")
    
    # ACADEMIC STANDARD: SMB by Factor Level (Low, Mid, High)
    if 'smb_by_factor_level' in double_sort_2x3:
        double_sort_2x3['smb_by_factor_level'].to_excel(writer, sheet_name='2x3_SMB_by_Factor', index=False)
        print(f"    2x3 SMB by Factor Level: {len(double_sort_2x3['smb_by_factor_level'])} rows (academic std)")
    
    # Combined factor returns
    if 'combined_factors' in double_sort_2x3:
        double_sort_2x3['combined_factors'].to_excel(writer, sheet_name='FF_2x3_Returns')
        print(f"    2x3 Returns: {len(double_sort_2x3['combined_factors'])} months")
    
    # Individual 2x3 portfolio details
    for factor_name, data in double_sort_2x3.items():
        if factor_name in ['summary', 'combined_factors']:
            continue
        
        if data.get('portfolios') is not None:
            sheet_name = f'2x3_{factor_name}_Ports'[:31]
            data['portfolios'].to_excel(writer, sheet_name=sheet_name, index=False)
            print(f"    {sheet_name}")


# =============================================================================
# EXPORT TO EXCEL
# =============================================================================

def export_to_excel(results, correlations, persistence, grs_result, data_summary, output_path,
                    monthly_quintile_returns=None, excess_stats_df=None, 
                    source_of_premia_df=None, rf_df=None, expanded_summary=None,
                    filter_stats_df=None, double_sort_5x5=None, double_sort_2x3=None,
                    spanning_results=None, spanning_details=None, quintile_alphas=None,
                    risk_metrics=None, turnover_results=None, industry_neutrality=None):
    """Export all results to Excel including all analyses."""
    print("\n" + "="*70)
    print("EXPORTING TO EXCEL")
    print("="*70)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        
        # Data Summary (formatted as single sheet with all panels)
        if isinstance(data_summary, pd.DataFrame):
            data_summary.to_excel(writer, sheet_name='Data_Summary', index=False, header=False)
        else:
            # Legacy format - multiple panels
            row = 0
            for panel_name, panel_df in data_summary.items():
                panel_df.to_excel(writer, sheet_name='Data_Summary', startrow=row, index=False)
                row += len(panel_df) + 3
        # Expanded Data Summary (with percentiles)
        if expanded_summary is not None and 'summary_df' in expanded_summary:
            expanded_summary['summary_df'].to_excel(
                writer, sheet_name='Data_Summary_Expanded', index=False
            )
            # Also export Panel B separately
            if 'panel_b' in expanded_summary:
                expanded_summary['panel_b'].to_excel(
                    writer, sheet_name='Characteristic_Distributions', index=False
                )

        # =====================================================================
        # Filter Waterfall Statistics
        # =====================================================================
        if filter_stats_df is not None and len(filter_stats_df) > 0:
            filter_stats_df.to_excel(writer, sheet_name='Filter_Waterfall', index=False)
            print(f"  Filter waterfall: {len(filter_stats_df)} steps")

        # All Results Comparison
        comparison_rows = []
        for key, result in results.items():
            if isinstance(result, dict) and 'statistics' in result and result['statistics'] is not None:
                stats_df = result['statistics']
                if isinstance(stats_df, pd.DataFrame) and len(stats_df) > 0:
                    for _, row_data in stats_df.iterrows():
                        comparison_rows.append({
                            'Specification': result.get('label', key),
                            'Factor': row_data.get('Factor', ''),
                            'Mean (%/mo)': row_data.get('Mean (%/mo)', ''),
                            't-stat (NW)': row_data.get('t-stat (NW)', ''),
                            'p-value': row_data.get('p-value', ''),
                            'Sharpe': row_data.get('Sharpe', ''),
                            '% Positive': row_data.get('% Positive', ''),
                            'N Months': row_data.get('N Months', '')
                        })
        
        if comparison_rows:
            pd.DataFrame(comparison_rows).to_excel(writer, sheet_name='All_Results', index=False)
        
        # Baseline Results
        if '01_Baseline_VW' in results:
            baseline = results['01_Baseline_VW']
            if isinstance(baseline.get('statistics'), pd.DataFrame):
                baseline['statistics'].to_excel(writer, sheet_name='Baseline_Stats', index=False)
            if isinstance(baseline.get('factor_returns'), pd.DataFrame):
                baseline['factor_returns'].to_excel(writer, sheet_name='Baseline_Returns')
            if isinstance(baseline.get('quantile_statistics'), pd.DataFrame) and len(baseline['quantile_statistics']) > 0:
                baseline['quantile_statistics'].to_excel(writer, sheet_name='Baseline_Quintiles', index=False)
        
        # =====================================================================
        # NEW: Monthly Quintile Returns (all factors, all quintiles)
        # =====================================================================
        if monthly_quintile_returns is not None and len(monthly_quintile_returns) > 0:
            combined_quintiles = pd.DataFrame()
            for factor_name, pivot in monthly_quintile_returns.items():
                if pivot is not None and len(pivot) > 0:
                    for col in pivot.columns:
                        combined_quintiles[f'{factor_name}_{col}'] = pivot[col]
            
            if len(combined_quintiles) > 0:
                combined_quintiles.to_excel(writer, sheet_name='Monthly_Quintile_Ret')
                print(f"  Monthly quintile returns: {len(combined_quintiles)} months, {len(combined_quintiles.columns)} series")
        
        # =====================================================================
        # NEW: Excess Return Statistics (long and short leg)
        # =====================================================================
        if excess_stats_df is not None and len(excess_stats_df) > 0:
            excess_stats_df.to_excel(writer, sheet_name='Excess_Return_Stats', index=False)
            print(f"  Excess return statistics: {len(excess_stats_df)} rows")
        
        # =====================================================================
        # NEW: Source of Premia Summary Table
        # =====================================================================
        if source_of_premia_df is not None and len(source_of_premia_df) > 0:
            source_of_premia_df.to_excel(writer, sheet_name='Source_of_Premia', index=False)
            print(f"  Source of premia table: {len(source_of_premia_df)} factors")
        
        # =====================================================================
        # NEW: Risk-Free Rate Data
        # =====================================================================
        if rf_df is not None and len(rf_df) > 0:
            rf_df.to_excel(writer, sheet_name='Risk_Free_Rate', index=False)
            print(f"  Risk-free rate: {len(rf_df)} months")
        
        # GRS Test
        if grs_result is not None:
            grs_df = pd.DataFrame({
                'Metric': ['GRS Statistic', 'p-value', 'N Factors', 'T Months', 'Reject H0 (5%)'],
                'Value': [
                    grs_result['GRS_statistic'],
                    grs_result['p_value'],
                    grs_result['N_factors'],
                    grs_result['T_months'],
                    grs_result['reject_H0']
                ]
            })
            grs_df.to_excel(writer, sheet_name='GRS_Test', index=False)
            
            if 'alphas' in grs_result:
                alpha_df = pd.DataFrame(list(grs_result['alphas'].items()), columns=['Factor', 'Alpha'])
                alpha_df['Alpha (%)'] = alpha_df['Alpha'] * 100
                alpha_df.to_excel(writer, sheet_name='GRS_Test', startrow=8, index=False)
        
        # Correlations
        if correlations[0] is not None:
            correlations[0].to_excel(writer, sheet_name='Pearson_Corr')
            correlations[1].to_excel(writer, sheet_name='Spearman_Corr')
        
        # Persistence
        if persistence[0] is not None and len(persistence[0]) > 0:
            persistence[0].to_excel(writer, sheet_name='Persistence_Detail', index=False)
            if persistence[1] is not None:
                persistence[1].to_excel(writer, sheet_name='Persistence_Summary')
        
        # January Effect
        if '15_January_Effect' in results and results['15_January_Effect'].get('statistics') is not None:
            results['15_January_Effect']['statistics'].to_excel(
                writer, sheet_name='January_Effect', index=False
            )
        
        # Decile Analysis
        if '11_Deciles' in results:
            decile = results['11_Deciles']
            if isinstance(decile.get('quantile_statistics'), pd.DataFrame):
                decile['quantile_statistics'].to_excel(writer, sheet_name='Decile_Stats', index=False)
        
        # =====================================================================
        # NEW: Double Sorts (5x5 and 2x3 Fama-French)
        # =====================================================================
        if double_sort_5x5 is not None or double_sort_2x3 is not None:
            export_double_sorts_to_excel(writer, double_sort_5x5 or {}, double_sort_2x3 or {})
        
        # =====================================================================
        # NEW: Spanning Regressions (Factor Alpha Tests)
        # =====================================================================
        if spanning_results is not None and len(spanning_results) > 0:
            # Main summary table
            spanning_results.to_excel(writer, sheet_name='Spanning_Regressions', index=False)
            print(f"  Spanning regressions: {len(spanning_results)} factors tested")
            
            # Create additional formatted tables
            if spanning_details:
                spanning_tables = create_spanning_regression_tables(spanning_results, spanning_details)
                
                # Alpha progression table
                if 'Alpha_Progression' in spanning_tables:
                    spanning_tables['Alpha_Progression'].to_excel(
                        writer, sheet_name='Spanning_Alpha_Prog', index=False
                    )
                
                # Full model details with betas
                if 'Full_Model_Details' in spanning_tables:
                    spanning_tables['Full_Model_Details'].to_excel(
                        writer, sheet_name='Spanning_Full_Details', index=False
                    )
        
        # =====================================================================
        # NEW: Quintile Portfolio Alphas (CAPM, FF3, Carhart)
        # =====================================================================
        if quintile_alphas is not None and len(quintile_alphas) > 0:
            quintile_alphas.to_excel(writer, sheet_name='Quintile_Alphas', index=False)
            print(f"  Quintile alphas: {len(quintile_alphas)} rows ({quintile_alphas['Factor'].nunique()} factors)")
        
        # =====================================================================
        # NEW: Risk Metrics (Information Ratio, Max Drawdown, Calmar)
        # =====================================================================
        if risk_metrics is not None and len(risk_metrics) > 0:
            risk_metrics.to_excel(writer, sheet_name='Risk_Metrics', index=False)
            print(f"  Risk metrics: {len(risk_metrics)} factors")
        
        # =====================================================================
        # NEW: Turnover Analysis
        # =====================================================================
        if turnover_results is not None:
            turnover_df, transition_matrices = turnover_results
            if turnover_df is not None and len(turnover_df) > 0:
                turnover_df.to_excel(writer, sheet_name='Turnover_Analysis', index=False)
                print(f"  Turnover analysis: {len(turnover_df)} characteristics")
                
                # Export transition matrices
                if transition_matrices:
                    row_offset = 0
                    for char_name, trans_matrix in transition_matrices.items():
                        # Add header
                        header_df = pd.DataFrame({'Transition Matrix': [f'{char_name} (rows=current, cols=next)']})
                        header_df.to_excel(writer, sheet_name='Transition_Matrices', 
                                          startrow=row_offset, index=False, header=False)
                        trans_matrix.to_excel(writer, sheet_name='Transition_Matrices', 
                                             startrow=row_offset+1)
                        row_offset += len(trans_matrix) + 4
        
        # =====================================================================
        # NEW: Industry Neutrality Tests
        # =====================================================================
        if industry_neutrality is not None:
            neutrality_df, neutral_returns_df = industry_neutrality
            if neutrality_df is not None and len(neutrality_df) > 0:
                neutrality_df.to_excel(writer, sheet_name='Industry_Neutrality', index=False)
                print(f"  Industry neutrality: {len(neutrality_df)} factors tested")
            if neutral_returns_df is not None and len(neutral_returns_df) > 0:
                neutral_returns_df.to_excel(writer, sheet_name='Neutral_Factor_Returns')
        
        # Individual robustness sheets
        for key, result in results.items():
            if isinstance(result, dict) and 'statistics' in result:
                stats = result.get('statistics')
                if isinstance(stats, pd.DataFrame) and len(stats) > 0:
                    sheet_name = key[:31]
                    stats.to_excel(writer, sheet_name=sheet_name, index=False)
    
    print(f"  Saved to: {output_path}")
    return output_path

# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main execution."""
    print(f"\n{'='*70}")
    print("COMPREHENSIVE PORTFOLIO SORTS ANALYSIS")
    print("Version 2.0 - Full Fama-French Standard Implementation")
    print(f"{'='*70}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    os.makedirs(CONFIG['output_folder'], exist_ok=True)
    
    # Load data
    non_fin_codes, all_codes = load_industry_data()
    listing_df, delist_df = load_listing_dates()
    fund_df = load_fundamentals()
    monthly_df, daily_df = process_price_data()
    
    # Market returns
    market_ret_daily, market_ret_monthly = calculate_market_return(daily_df)
    
    # IVOL
    ivol_df = calculate_ivol(daily_df, market_ret_daily)
    
    # Momentum
    mom_df = calculate_momentum(monthly_df)
    
    del daily_df
    gc.collect()
    
    # Filter to study period
    monthly_df = monthly_df[
        (monthly_df['date'] >= CONFIG['start_date']) &
        (monthly_df['date'] <= CONFIG['end_date'])
    ]
    
    # Run robustness checks
    results = run_all_robustness_checks(
        monthly_df, fund_df, ivol_df, mom_df,
        non_fin_codes, all_codes, listing_df, delist_df
    )
    
    # Correlations
    correlations = (None, None)
    if '01_Baseline_VW' in results:
        fr = results['01_Baseline_VW'].get('factor_returns')
        if isinstance(fr, pd.DataFrame) and len(fr) > 0:
            correlations = calculate_correlations(fr)
    
    # GRS Test
    grs_result = None
    if '01_Baseline_VW' in results:
        fr = results['01_Baseline_VW'].get('factor_returns')
        if isinstance(fr, pd.DataFrame) and len(fr) > 0:
            # Align with market returns
            common_idx = fr.index.intersection(market_ret_monthly.set_index('date').index)
            if len(common_idx) > 50:
                mkt_series = market_ret_monthly.set_index('date').loc[common_idx, 'mkt_return_monthly']
                grs_result = grs_test(fr.loc[common_idx], mkt_series)
    
    # =========================================================================
    # NEW: Spanning Regressions (Factor Alpha Tests)
    # =========================================================================
    spanning_results = None
    spanning_details = None
    
    if '01_Baseline_VW' in results:
        fr = results['01_Baseline_VW'].get('factor_returns')
        if isinstance(fr, pd.DataFrame) and len(fr) > 0:
            # Load risk-free rate for excess market return calculation
            rf_dict_spanning = {}
            if 'rf_file' in CONFIG and os.path.exists(CONFIG['rf_file']):
                _, rf_dict_spanning = load_risk_free_rate(CONFIG['rf_file'])
            
            spanning_results, spanning_details = run_spanning_regressions(
                fr, market_ret_monthly, rf_dict_spanning, CONFIG['nw_lags']
            )
    
    # =========================================================================
    # NEW: Quintile Portfolio Alphas (CAPM, FF3, Carhart)
    # =========================================================================
    quintile_alphas = None
    
    if '01_Baseline_VW' in results:
        quantile_rets = results['01_Baseline_VW'].get('quantile_returns')
        fr = results['01_Baseline_VW'].get('factor_returns')
        
        if quantile_rets and isinstance(fr, pd.DataFrame) and len(fr) > 0:
            # Load risk-free rate if not already loaded
            rf_dict_alphas = {}
            if 'rf_file' in CONFIG and os.path.exists(CONFIG['rf_file']):
                _, rf_dict_alphas = load_risk_free_rate(CONFIG['rf_file'])
            
            quintile_alphas = calculate_quintile_alphas(
                quantile_rets, market_ret_monthly, fr, rf_dict_alphas, CONFIG['nw_lags']
            )
    
    # =========================================================================
    # NEW: Risk Metrics (Information Ratio, Max Drawdown, Calmar)
    # =========================================================================
    risk_metrics = None
    
    if '01_Baseline_VW' in results:
        fr = results['01_Baseline_VW'].get('factor_returns')
        if isinstance(fr, pd.DataFrame) and len(fr) > 0:
            rf_dict_risk = {}
            if 'rf_file' in CONFIG and os.path.exists(CONFIG['rf_file']):
                _, rf_dict_risk = load_risk_free_rate(CONFIG['rf_file'])
            
            risk_metrics, _ = calculate_factor_risk_metrics(
                fr, market_ret_monthly, rf_dict_risk, CONFIG['nw_lags']
            )
    
    # Persistence
    baseline_df, filter_stats_df = apply_baseline_filters(
        monthly_df, fund_df, non_fin_codes, listing_df, delist_df,
        exclude_financials=True, require_positive_bv=True, apply_ipo_filter=True,
        return_filter_stats=True
    )
    
    # Print baseline_df date range
    print("\n" + "="*70)
    print("BASELINE_DF DATE RANGE AND AVAILABILITY")
    print("="*70)
    
    if len(baseline_df) > 0:
        min_date = baseline_df['date'].min()
        max_date = baseline_df['date'].max()
        n_months = baseline_df['date'].nunique()
        n_stocks = baseline_df['co_code'].nunique()
        total_obs = len(baseline_df)
        
        print(f"\nDate Range:")
        print(f"  Earliest date: {min_date.strftime('%B %d, %Y')}")
        print(f"  Latest date:   {max_date.strftime('%B %d, %Y')}")
        print(f"  Duration:      {n_months} months ({n_months/12:.1f} years)")
        
        print(f"\nData Coverage:")
        print(f"  Total observations: {total_obs:,}")
        print(f"  Unique stocks:      {n_stocks:,}")
        print(f"  Avg stocks/month:   {total_obs/n_months:.0f}")
        
        # Monthly breakdown
        monthly_counts = baseline_df.groupby(baseline_df['date'].dt.to_period('M')).size()
        print(f"\nMonthly Stock Count Statistics:")
        print(f"  Mean:   {monthly_counts.mean():.0f} stocks/month")
        print(f"  Median: {monthly_counts.median():.0f} stocks/month")
        print(f"  Min:    {monthly_counts.min()} stocks/month (Date: {baseline_df.groupby(baseline_df['date'].dt.to_period('M')).size().idxmin()})")
        print(f"  Max:    {monthly_counts.max()} stocks/month (Date: {baseline_df.groupby(baseline_df['date'].dt.to_period('M')).size().idxmax()})")
        
        # Year breakdown
        print(f"\nYearly Breakdown:")
        yearly_counts = baseline_df.groupby(baseline_df['date'].dt.year)['co_code'].nunique()
        for year, count in yearly_counts.items():
            print(f"  {year}: {count} unique stocks")
    else:
        print(f"\n  WARNING: baseline_df is EMPTY!")
    
    print("="*70)
    
    # Add characteristics for persistence
    baseline_df['year'] = baseline_df['date'].dt.year
    baseline_df['month'] = baseline_df['date'].dt.month
    baseline_df['fiscal_year_avail'] = np.where(baseline_df['month'] >= 9, baseline_df['year'], baseline_df['year'] - 1)
    
    fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
    fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
    
    baseline_df = baseline_df.merge(
        fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
        on=['co_code', 'fiscal_year_avail'], how='left'
    )
    baseline_df = baseline_df.merge(ivol_df, on=['co_code', 'date'], how='left')
    baseline_df = baseline_df.merge(mom_df, on=['co_code', 'date'], how='left')
    
    baseline_df['log_size'] = np.log(baseline_df['market_cap'])
    baseline_df['bm'] = baseline_df['book_value'] / baseline_df['market_cap']
    baseline_df['gp'] = baseline_df['gross_profitability']
    
    persistence = calculate_persistence(baseline_df)
    
    # Data Summary (on filtered baseline data - academic standard)
    data_summary = create_data_summary(baseline_df, fund_df, non_fin_codes, all_codes, listing_df)
    expanded_summary = create_expanded_data_summary(
        monthly_df=baseline_df, 
        fund_df=fund_df, 
        ivol_df=ivol_df, 
        mom_df=mom_df,
        non_fin_codes=non_fin_codes, 
        all_codes=all_codes, 
        listing_df=listing_df, 
        delist_df=delist_df,
        market_ret_monthly=market_ret_monthly
    )
    
    # Export LaTeX version
    latex_path = os.path.join(CONFIG['output_folder'], 'Data_Summary_Expanded.tex')
    export_expanded_data_summary_latex(expanded_summary, latex_path)
    # =========================================================================
    # NEW: Load Risk-Free Rate and Calculate Excess Returns
    # =========================================================================
    rf_df = None
    rf_dict = {}
    monthly_quintile_returns = None
    excess_stats_df = None
    source_of_premia_df = None
    
    # Check if rf_file exists in CONFIG and load it
    if 'rf_file' in CONFIG and os.path.exists(CONFIG['rf_file']):
        rf_df, rf_dict = load_risk_free_rate(CONFIG['rf_file'])
        
        # Get baseline quantile returns
        if '01_Baseline_VW' in results:
            baseline_quantile_returns = results['01_Baseline_VW'].get('quantile_returns')
            
            if baseline_quantile_returns:
                # Create monthly quintile returns DataFrames (wide format)
                monthly_quintile_returns = create_monthly_quintile_returns_df(baseline_quantile_returns)
                
                # Calculate excess return statistics (CORRECT: monthly excess returns)
                excess_stats_df, monthly_excess_combined, all_monthly_excess = \
                    calculate_excess_return_analysis(baseline_quantile_returns, rf_dict, CONFIG['nw_lags'])
                
                # Create source of premia summary table
                source_of_premia_df = create_source_of_premia_table(excess_stats_df)
                
                # Print source of premia summary
                if source_of_premia_df is not None and len(source_of_premia_df) > 0:
                    print("\n" + "="*70)
                    print("SOURCE OF PREMIA SUMMARY")
                    print("="*70)
                    print(source_of_premia_df.to_string(index=False))
    else:
        print("\n  Note: Risk-free rate file not found. Skipping excess return analysis.")
        print(f"  Expected path: {CONFIG.get('rf_file', 'Not configured')}")
    
    # =========================================================================
    # SAVE BASELINE_DF AND DATE ANALYSIS TO EXCEL
    # =========================================================================
    print("\n" + "="*70)
    print("SAVING BASELINE_DF AND DATE ANALYSIS TO EXCEL")
    print("="*70)
    
    # Create date analysis summary
    if len(baseline_df) > 0:
        min_date = baseline_df['date'].min()
        max_date = baseline_df['date'].max()
        n_months = baseline_df['date'].nunique()
        n_stocks = baseline_df['co_code'].nunique()
        total_obs = len(baseline_df)
        
        # Build summary dataframe for date analysis
        date_summary_rows = [
            {'Metric': 'Date Range', 'Value': ''},
            {'Metric': 'Earliest date', 'Value': min_date.strftime('%B %d, %Y')},
            {'Metric': 'Latest date', 'Value': max_date.strftime('%B %d, %Y')},
            {'Metric': 'Duration (months)', 'Value': n_months},
            {'Metric': 'Duration (years)', 'Value': f'{n_months/12:.1f}'},
            {'Metric': '', 'Value': ''},
            {'Metric': 'Data Coverage', 'Value': ''},
            {'Metric': 'Total observations', 'Value': total_obs},
            {'Metric': 'Unique stocks', 'Value': n_stocks},
            {'Metric': 'Avg stocks/month', 'Value': f'{total_obs/n_months:.0f}'},
            {'Metric': '', 'Value': ''},
            {'Metric': 'Monthly Statistics', 'Value': ''},
        ]
        
        # Add monthly counts
        monthly_counts = baseline_df.groupby(baseline_df['date'].dt.to_period('M')).size()
        date_summary_rows.append({'Metric': 'Mean stocks/month', 'Value': f'{monthly_counts.mean():.0f}'})
        date_summary_rows.append({'Metric': 'Median stocks/month', 'Value': f'{monthly_counts.median():.0f}'})
        date_summary_rows.append({'Metric': 'Min stocks/month', 'Value': f'{monthly_counts.min()}'})
        date_summary_rows.append({'Metric': 'Max stocks/month', 'Value': f'{monthly_counts.max()}'})
        
        date_summary_df = pd.DataFrame(date_summary_rows)
        
        # Build yearly breakdown
        yearly_counts = baseline_df.groupby(baseline_df['date'].dt.year)['co_code'].nunique().reset_index()
        yearly_counts.columns = ['Year', 'Unique_Stocks']
        
        # Save to Excel
        baseline_output_path = os.path.join(CONFIG['output_folder'], 'Baseline_DF_Analysis.xlsx')
        
        with pd.ExcelWriter(baseline_output_path, engine='openpyxl') as writer:
            # Sheet 1: Date Summary
            date_summary_df.to_excel(writer, sheet_name='Date_Summary', index=False)
            
            # Sheet 2: Yearly Breakdown
            yearly_counts.to_excel(writer, sheet_name='Yearly_Breakdown', index=False)
            
            # Sheet 3: Full baseline_df (licensed stock-level data, off by default)
            if CONFIG['export_stock_level']:
                baseline_df.to_excel(writer, sheet_name='Baseline_DF', index=False)
            
            print(f"\n  ✓ Date Summary sheet saved")
            print(f"  ✓ Yearly Breakdown sheet saved")
            if CONFIG['export_stock_level']:
                print(f"  ✓ Full Baseline_DF sheet saved ({len(baseline_df):,} rows × {len(baseline_df.columns)} columns)")
        
        print(f"\n  Saved to: {baseline_output_path}")
    else:
        print("\n  WARNING: baseline_df is empty - skipping Excel export")
    
    print("="*70)
    
    # =========================================================================
    # NEW: Run Double Sorts (5x5 and 2x3 Fama-French)
    # =========================================================================
    double_sort_5x5 = None
    double_sort_2x3 = None
    
    if len(baseline_df) > 0:
        double_sort_5x5, double_sort_2x3 = run_all_double_sorts(
            baseline_df, fund_df, ivol_df, mom_df, weight_type='vw'
        )
    
    # =========================================================================
    # NEW: Turnover Analysis
    # =========================================================================
    turnover_results = None
    
    if len(baseline_df) > 0:
        turnover_df, transition_matrices = calculate_turnover_analysis(
            baseline_df, 
            characteristics=['market_cap', 'bm', 'momentum', 'gp', 'ivol'],
            n_quantiles=5
        )
        turnover_results = (turnover_df, transition_matrices)
    
    # =========================================================================
    # NEW: Industry Neutrality Tests
    # =========================================================================
    industry_neutrality = None
    
    if len(baseline_df) > 0 and '01_Baseline_VW' in results:
        fr = results['01_Baseline_VW'].get('factor_returns')
        if isinstance(fr, pd.DataFrame) and len(fr) > 0:
            # Load detailed industry data and merge with baseline_df
            industry_df = load_detailed_industry_data()
            
            if industry_df is not None:
                # Merge industry data with baseline_df
                baseline_with_industry = baseline_df.merge(
                    industry_df[['co_code', 'sector_code']], 
                    on='co_code', 
                    how='left'
                )
                
                n_with_industry = baseline_with_industry['sector_code'].notna().sum()
                print(f"\n  Merged industry data: {n_with_industry:,} obs with sector codes")
                
                neutrality_df, neutral_returns_df = calculate_industry_neutrality(
                    baseline_with_industry, fr,
                    industry_col='sector_code',
                    characteristics=['market_cap', 'bm', 'momentum', 'gp', 'ivol'],
                    n_quantiles=5, weight_type='vw'
                )
                industry_neutrality = (neutrality_df, neutral_returns_df)
            else:
                print("\n  Industry neutrality test skipped - no industry data")
    
    # Export
    output_path = os.path.join(CONFIG['output_folder'], 'Portfolio_Sorts_Complete_v2.xlsx')
    export_to_excel(results, correlations, persistence, grs_result, data_summary, output_path,
                    monthly_quintile_returns=monthly_quintile_returns,
                    excess_stats_df=excess_stats_df,
                    source_of_premia_df=source_of_premia_df,
                    rf_df=rf_df,
                    expanded_summary=expanded_summary,
                    filter_stats_df=filter_stats_df,
                    double_sort_5x5=double_sort_5x5,
                    double_sort_2x3=double_sort_2x3,
                    spanning_results=spanning_results,
                    spanning_details=spanning_details,
                    quintile_alphas=quintile_alphas,
                    risk_metrics=risk_metrics,
                    turnover_results=turnover_results,
                    industry_neutrality=industry_neutrality)
    
    # Print summary
    print("\n" + "="*70)
    print("FINAL SUMMARY: BASELINE RESULTS")
    print("="*70)
    
    if '01_Baseline_VW' in results:
        stats = results['01_Baseline_VW'].get('statistics')
        if isinstance(stats, pd.DataFrame) and len(stats) > 0:
            print("\n" + stats.to_string(index=False))
    
    print(f"\n{'='*70}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output: {output_path}")
    print("="*70)
    
    return results, correlations, persistence, grs_result


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    print("\nChecking data files...")
    
    files_to_check = [
        ('Price', CONFIG['price_file']),
        ('Fundamentals', CONFIG['fundamentals_file']),
        ('Novy-Marx', CONFIG['novymarx_file']),
        ('Industry', CONFIG['industry_file']),
        ('Delisting', CONFIG['delisting_file']),
        ('Risk-Free Rate', CONFIG['rf_file']),
    ]
    
    files_ok = True
    for name, path in files_to_check:
        if os.path.exists(path):
            size = os.path.getsize(path)
            unit = 'GB' if size > 1e9 else 'MB'
            size_val = size/1e9 if size > 1e9 else size/1e6
            print(f"  ✓ {name}: {size_val:.1f} {unit}")
        else:
            print(f"  ✗ {name}: NOT FOUND at {path}")
            files_ok = False
    
    if files_ok:
        print("\n✓ All files found. Starting...\n")
        results, correlations, persistence, grs_result = main()
    else:
        print(f"\n⚠️ Update DATA_FOLDER: {DATA_FOLDER}")