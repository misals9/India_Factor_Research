"""
Fama-MacBeth Cross-Sectional Regressions for Indian Equity Markets
===================================================================
Version 2.0 - Consistent with Portfolio Sorts Methodology

This script implements Fama-MacBeth (1973) two-pass regressions with the 
SAME filters and methodology as the portfolio sorts analysis for consistency.

Characteristics:
1. Size (Log Market Cap)
2. Value (Book-to-Market)
3. Momentum (12-1 month return)
4. Quality (Novy-Marx Gross Profitability)
5. Idiosyncratic Volatility (IVOL)

Filters (SAME AS PORTFOLIO SORTS):
- Trading days ≥ 15 per month
- Price ≥ Rs 5
- Market cap ≥ 10th percentile
- Exclude financial sector
- Book Value > 0 (Fama-French standard)
- IPO filter (exclude first 6 months after listing)
- Extreme return cap (±100%)
- Delisting adjustment (-30%)
- Winsorization (1%/99%)
- Duplicate check

Standard Errors:
- Newey-West HAC (6 lags)

Author: Misal Singh
Date: December 2025
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import warnings
import os
import gc

warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION - MUST MATCH PORTFOLIO SORTS
# =============================================================================

# Set FACTOR_DATA_DIR and FACTOR_OUTPUT_DIR to use other folders (see README.md)
DATA_FOLDER = os.environ.get('FACTOR_DATA_DIR', 'data/raw')       # Prowess extracts
OUTPUT_FOLDER = os.environ.get('FACTOR_OUTPUT_DIR', 'output')     # Results are written here
RF_FILE = f'{DATA_FOLDER}/Riskfreemonthly.csv'
if not os.path.exists(RF_FILE):
    RF_FILE = 'data/Riskfreemonthly.csv'                          # Copy in this repository

CONFIG = {
    # Data files (SAME AS PORTFOLIO SORTS)
    'price_file': f'{DATA_FOLDER}/sharepricedata.txt',
    'fundamentals_file': f'{DATA_FOLDER}/fundamentalsdata.txt',
    'novymarx_file': f'{DATA_FOLDER}/novymarxfundamentalsdata.txt',
    'industry_file': f'{DATA_FOLDER}/Industrytype_1_for_nonfinancials.txt',
    'delisting_file': f'{DATA_FOLDER}/nsebsedelistingdates.txt',
    'rf_file': RF_FILE,
    'output_folder': f'{OUTPUT_FOLDER}/fama_macbeth',
    
    # Sample period (SAME AS PORTFOLIO SORTS)
    'start_date': '2001-09-30',
    'end_date': '2025-02-28',
    
    # Filters (SAME AS PORTFOLIO SORTS)
    'min_mktcap_percentile': 10,
    'min_trading_days': 15,
    'min_price': 5,
    'ipo_exclusion_months': 6,
    'extreme_return_cap': 1.0,  # ±100%
    'delisting_return': -0.30,
    
    # IVOL calculation
    'min_daily_obs_for_ivol': 120,
    
    # Processing
    'chunk_size': 500000,
    
    # Standard errors (SAME AS PORTFOLIO SORTS)
    'nw_lags': 6,
    
    # Winsorization (SAME AS PORTFOLIO SORTS)
    'winsorize_lower': 0.01,
    'winsorize_upper': 0.99,
}


# =============================================================================
# COLUMN MAPPINGS (SAME AS PORTFOLIO SORTS)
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
    'sa_total_capital': 'total_capital',
    'sa_resv': 'reserves',
    'sa_pat_net_of_pe_pc_avg_networth': 'roe',
}

NOVYMARX_COLS = {
    'sa_finance1_cocode': 'co_code',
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
    'co_industry_type': 'industry_type',
}

DELIST_COLS = {
    'co_code': 'co_code',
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
    """Winsorize within each cross-section (month)."""
    return df.groupby(date_col)[column].transform(
        lambda x: winsorize(x, lower, upper)
    )


def standardize_cross_sectional(df, column, date_col='date'):
    """Standardize within each cross-section (mean=0, std=1)."""
    return df.groupby(date_col)[column].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )


def check_duplicates(df, id_cols, name='DataFrame'):
    """Check and remove duplicate observations."""
    n_duplicates = df.duplicated(subset=id_cols, keep='first').sum()
    
    if n_duplicates > 0:
        print(f"    ⚠️ {name}: Found {n_duplicates:,} duplicates - removing")
        df = df.drop_duplicates(subset=id_cols, keep='first')
    else:
        print(f"    ✓ {name}: No duplicates")
    
    return df


def newey_west_tstat(series, lags=6):
    """Calculate Newey-West adjusted t-statistic."""
    series = series.dropna()
    n = len(series)
    if n < 12:
        return np.nan, np.nan, np.nan
    
    try:
        X = np.ones((n, 1))
        model = sm.OLS(series.values, X)
        results = model.fit(cov_type='HAC', cov_kwds={'maxlags': lags})
        return results.params[0], results.tvalues[0], results.pvalues[0]
    except:
        mean = series.mean()
        se = series.std() / np.sqrt(n)
        t = mean / se if se > 0 else 0
        p = 2 * (1 - stats.t.cdf(abs(t), n-1))
        return mean, t, p

def load_risk_free_rate():
    """
    Load monthly risk-free rate data.
    
    Returns a dictionary mapping month-end dates to Rf values (in decimal form).
    """
    print("\n" + "="*70)
    print("LOADING RISK-FREE RATE DATA")
    print("="*70)
    
    rf_df = pd.read_csv(CONFIG['rf_file'])
    
    # Parse date (format: YYYY-MM)
    rf_df['Date'] = pd.to_datetime(rf_df['Date'], format='%Y-%m')
    # Convert to month-end to match monthly data
    rf_df['Date'] = rf_df['Date'] + pd.offsets.MonthEnd(0)
    
    # Convert RF from percent to decimal (0.51% -> 0.0051)
    rf_df['RF'] = pd.to_numeric(rf_df['RF'], errors='coerce') / 100
    
    # Filter to sample period
    rf_df = rf_df[
        (rf_df['Date'] >= CONFIG['start_date']) & 
        (rf_df['Date'] <= CONFIG['end_date'])
    ]
    # Summary statistics
    print(f"  Period: {rf_df['Date'].min().strftime('%Y-%m')} to {rf_df['Date'].max().strftime('%Y-%m')}")
    print(f"  Months: {len(rf_df)}")
    print(f"  Missing: {rf_df['RF'].isna().sum()}")
    print(f"  Mean Rf: {rf_df['RF'].mean()*100:.4f}% per month ({rf_df['RF'].mean()*1200:.2f}% annualized)")
    
    # Create dictionary for fast lookup
    rf_dict = dict(zip(rf_df['Date'], rf_df['RF']))
    
    return rf_dict, rf_df

# =============================================================================
# DATA LOADING (SAME AS PORTFOLIO SORTS)
# =============================================================================

def load_industry_data():
    """Load industry classification to identify financials."""
    print("\n" + "="*70)
    print("LOADING INDUSTRY DATA")
    print("="*70)
    
    df = pd.read_csv(CONFIG['industry_file'], sep='|', dtype=str)
    df = df.rename(columns=INDUSTRY_COLS)
    
    df['co_code'] = pd.to_numeric(df['co_code'], errors='coerce')
    df['industry_type'] = pd.to_numeric(df['industry_type'], errors='coerce')
    
    df = check_duplicates(df, ['co_code'], 'Industry data')
    
    # industry_type = 1 is non-financial
    non_fin = set(df[df['industry_type'] == 1]['co_code'].dropna().unique())
    
    print(f"  Non-financial companies: {len(non_fin):,}")
    
    return non_fin


def load_listing_dates():
    """Load first trading dates for IPO filter and delisting dates."""
    print("\n" + "="*70)
    print("LOADING LISTING & DELISTING DATA")
    print("="*70)
    
    df = pd.read_csv(CONFIG['delisting_file'], sep='|', dtype=str)
    df = df.rename(columns=DELIST_COLS)
    
    df['co_code'] = pd.to_numeric(df['co_code'], errors='coerce')
    
    for col in ['nse_first_date', 'bse_first_date', 'nse_delist_date', 'bse_delist_date']:
        df[col] = pd.to_datetime(df[col], format='%Y%m%d', errors='coerce')
    
    # First listing date (earliest)
    df['first_traded_date'] = df[['nse_first_date', 'bse_first_date']].min(axis=1)
    
    # Delisting date (earliest)
    df['delist_date'] = df[['nse_delist_date', 'bse_delist_date']].min(axis=1)
    
    # IPO exclusion end date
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
    print("LOADING FUNDAMENTALS")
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
    fund_df['roe'] = fund_df['roe'] / 100  # Convert from %
    fund_df = fund_df[fund_df['fiscal_months'] == 12].copy()
    
    fund_df = check_duplicates(fund_df, ['co_code', 'fiscal_year'], 'Basic fundamentals')
    
    print(f"    Observations: {len(fund_df):,}")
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
    
    # Novy-Marx Gross Profitability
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
    
    nm_df = check_duplicates(nm_df, ['co_code', 'fiscal_year'], 'Novy-Marx fundamentals')
    
    print(f"    Observations: {len(nm_df):,}")
    print(f"    Gross Profitability available: {nm_df['gross_profitability'].notna().sum():,}")
    
    # Merge
    fund_df = fund_df.merge(
        nm_df[['co_code', 'fiscal_year', 'gross_profitability', 'total_assets']],
        on=['co_code', 'fiscal_year'],
        how='outer'
    )
    
    print(f"\n  Combined fundamentals: {len(fund_df):,}")
    
    return fund_df


def process_price_data():
    """Process daily price data in chunks."""
    print("\n" + "="*70)
    print("PROCESSING PRICE DATA")
    print("="*70)
    
    file_size = os.path.getsize(CONFIG['price_file']) / (1024**3)
    print(f"  File size: {file_size:.2f} GB")
    print(f"  Converting returns from gross (1+r) to net (r)")
    print(f"  Extreme return cap: ±{CONFIG['extreme_return_cap']*100:.0f}%")
    
    monthly_data = []
    daily_data = []
    
    chunk_num = 0
    total_rows = 0
    buffer_start = pd.Timestamp('1999-01-01')
    start_time = datetime.now()
    
    capped_count = 0
    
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
        
        # CRITICAL: Convert gross returns (1+r) to net returns (r)
        chunk['bse_return'] = chunk['bse_return'] - 1
        chunk['nse_return'] = chunk['nse_return'] - 1
        
        chunk['close_price'] = chunk['bse_price'].fillna(chunk['nse_price'])
        chunk['daily_return'] = chunk['bse_return'].fillna(chunk['nse_return'])
        chunk['market_cap'] = chunk['bse_mcap'].fillna(chunk['nse_mcap'])
        
        # Cap extreme daily returns
        extreme_mask = chunk['daily_return'].abs() > CONFIG['extreme_return_cap']
        capped_count += extreme_mask.sum()
        chunk.loc[extreme_mask, 'daily_return'] = np.sign(chunk.loc[extreme_mask, 'daily_return']) * CONFIG['extreme_return_cap']
        
        chunk = chunk.dropna(subset=['close_price', 'co_code', 'date'])
        
        if len(chunk) == 0:
            continue
        
        # Store daily data for IVOL
        daily_data.append(chunk[['co_code', 'date', 'daily_return', 'market_cap', 'close_price']].copy())
        
        # Monthly aggregation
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
    print(f"  Extreme daily returns capped: {capped_count:,}")
    
    # Combine monthly data
    monthly_df = pd.concat(monthly_data, ignore_index=True)
    monthly_df = monthly_df.sort_values(['co_code', 'month_end'])
    monthly_df = monthly_df.groupby(['co_code', 'month_end']).last().reset_index()
    monthly_df['date'] = monthly_df['month_end']
    
    # Check duplicates
    print("\n  Checking for duplicates...")
    monthly_df = check_duplicates(monthly_df, ['co_code', 'date'], 'Monthly data')
    
    # Cap extreme monthly returns
    extreme_monthly = monthly_df['return_1m'].abs() > CONFIG['extreme_return_cap']
    n_capped = extreme_monthly.sum()
    monthly_df.loc[extreme_monthly, 'return_1m'] = np.sign(monthly_df.loc[extreme_monthly, 'return_1m']) * CONFIG['extreme_return_cap']
    print(f"  Extreme monthly returns capped: {n_capped:,}")
    
    # Combine daily data
    daily_df = pd.concat(daily_data, ignore_index=True)
    daily_df = daily_df.sort_values(['co_code', 'date'])
    
    print(f"\n  Monthly observations: {len(monthly_df):,}")
    print(f"  Daily observations: {len(daily_df):,}")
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
    
    print(f"    Market return days: {len(market_ret):,}")
    
    return market_ret


def calculate_ivol(daily_df, market_ret, window_months=12):
    """Calculate idiosyncratic volatility from market model."""
    print("\n" + "="*70)
    print("CALCULATING IDIOSYNCRATIC VOLATILITY")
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
    
    print(f"\n  IVOL observations: {len(ivol_df):,}")
    print(f"  Mean IVOL: {ivol_df['ivol'].mean()*100:.1f}%")
    
    return ivol_df[['co_code', 'date', 'ivol']]


def calculate_momentum(monthly_df):
    """Calculate 12-1 month momentum."""
    print("\n" + "="*70)
    print("CALCULATING MOMENTUM")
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
    
    print(f"  Momentum available: {df['momentum'].notna().sum():,}")
    print(f"  Mean momentum: {df['momentum'].mean()*100:.2f}%")
    
    return df[['co_code', 'date', 'momentum']]


# =============================================================================
# APPLY FILTERS (SAME AS PORTFOLIO SORTS)
# =============================================================================

def apply_fama_french_filters(monthly_df, fund_df, non_fin_codes, listing_df, delist_df,
                              return_filter_stats=False):
    """
    Apply all Fama-French standard filters.
    MUST BE IDENTICAL TO PORTFOLIO SORTS FOR CONSISTENCY.
    
    Parameters:
    -----------
    return_filter_stats : bool, default False
        If True, returns tuple (df, filter_stats_df) with filter waterfall statistics
    """
    print("\n" + "="*70)
    print("APPLYING FAMA-FRENCH FILTERS (Same as Portfolio Sorts)")
    print("="*70)
    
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
    
    print(f"  Initial observations: {initial:,} ({initial_stocks:,} unique stocks)")
    
    # =========================================================================
    # DUPLICATE CHECK
    # =========================================================================
    df = check_duplicates(df, ['co_code', 'date'], 'Monthly data')
    
    # =========================================================================
    # Filter 1: Trading days
    # =========================================================================
    df = df[df['trading_days'] >= CONFIG['min_trading_days']]
    _track_filter(1, f"Trading days ≥{CONFIG['min_trading_days']}", df)
    print(f"  After trading days (≥{CONFIG['min_trading_days']}): {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 2: Price
    # =========================================================================
    df = df[df['close_price'] >= CONFIG['min_price']]
    _track_filter(2, f"Price ≥Rs {CONFIG['min_price']}", df)
    print(f"  After price (≥Rs {CONFIG['min_price']}): {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 3: Exclude financials (Fama-French: exclude before universe construction)
    # Rationale: Financial firms have different leverage/book value interpretation
    # =========================================================================
    df = df[df['co_code'].isin(non_fin_codes)]
    _track_filter(3, "Exclude financials", df)
    print(f"  After excluding financials: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 4: Market cap > 0
    # =========================================================================
    df = df[df['market_cap'] > 0]
    _track_filter(4, "Market cap > 0", df)
    print(f"  After market_cap > 0: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 5: Market cap percentile (calculated within non-financials)
    # =========================================================================
    df['mktcap_pctl'] = df.groupby('date')['market_cap'].transform(
        lambda x: x.rank(pct=True) * 100
    )
    df = df[df['mktcap_pctl'] >= CONFIG['min_mktcap_percentile']]
    _track_filter(5, f"Market cap ≥{CONFIG['min_mktcap_percentile']}th pctl", df)
    print(f"  After market cap ≥{CONFIG['min_mktcap_percentile']}th pctl: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    # =========================================================================
    # Filter 6: IPO filter (exclude first 6 months)
    # =========================================================================
    if listing_df is not None and len(listing_df) > 0:
        df = df.merge(listing_df[['co_code', 'ipo_exclusion_end']], on='co_code', how='left')
        
        # Keep if: no listing date OR date > ipo_exclusion_end
        df = df[(df['ipo_exclusion_end'].isna()) | (df['date'] > df['ipo_exclusion_end'])]
        _track_filter(6, f"IPO filter ({CONFIG['ipo_exclusion_months']} months)", df)
        print(f"  After IPO filter ({CONFIG['ipo_exclusion_months']} months): {len(df):,} ({len(df)/initial*100:.1f}%)")
        df = df.drop(columns=['ipo_exclusion_end'], errors='ignore')
    
    # =========================================================================
    # Filter 7: Book Value > 0 (Fama-French standard)
    # =========================================================================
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
    
    # Keep if: book_value > 0 OR book_value is NaN (allow stocks without fundamentals for momentum/IVOL)
    df = df[(df['book_value'] > 0) | (df['book_value'].isna())]
    _track_filter(7, "Book Value > 0", df)
    print(f"  After Book Value > 0: {len(df):,} ({len(df)/initial*100:.1f}%)")
    
    df = df.drop(columns=['book_value', 'year', 'month', 'fiscal_year_avail'], errors='ignore')
    
    # =========================================================================
    # Adjustment: Delisting return (not a filter, applies return adjustment)
    # =========================================================================
    n_delist_adjusted = 0
    if delist_df is not None and len(delist_df) > 0:
        delist_temp = delist_df.copy()
        delist_temp['delist_month'] = delist_temp['delist_date'].dt.to_period('M').dt.to_timestamp('M')
        
        df = df.merge(delist_temp[['co_code', 'delist_month']], on='co_code', how='left')
        
        mask = df['date'] == df['delist_month']
        n_delist_adjusted = mask.sum()
        df.loc[mask, 'return_1m'] = CONFIG['delisting_return']
        print(f"  Delisting adjustments applied: {n_delist_adjusted} (return = {CONFIG['delisting_return']:.0%})")
        df = df.drop(columns=['delist_month'], errors='ignore')
    
    # Final summary
    stocks_per_month = df.groupby('date')['co_code'].nunique()
    print(f"\n  Final: {len(df):,} observations ({len(df)/initial*100:.1f}% of original)")
    print(f"  Stocks/month: mean={stocks_per_month.mean():.0f}, min={stocks_per_month.min()}, max={stocks_per_month.max()}")
    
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
        'Delist_Return': CONFIG['delisting_return']
    })
    
    # Create filter stats DataFrame
    filter_stats_df = pd.DataFrame(filter_stats)
    
    if return_filter_stats:
        return df, filter_stats_df
    return df


# =============================================================================
# FAMA-MACBETH REGRESSION
# =============================================================================

def run_fama_macbeth(df, dep_var='fwd_return', indep_vars=None, standardize=True):
    """
    Run Fama-MacBeth two-pass regressions.
    
    Pass 1: Cross-sectional regression each month
    Pass 2: Time-series average of coefficients with Newey-West SEs
    """
    print(f"\n  Running Fama-MacBeth regression...")
    print(f"    Dependent: {dep_var}")
    print(f"    Independent: {indep_vars}")
    print(f"    Standardized: {standardize}")
    
    if indep_vars is None:
        indep_vars = ['log_size', 'bm', 'momentum', 'gp', 'ivol']
    
    # Prepare data
    reg_df = df[[dep_var] + indep_vars + ['date']].dropna()
    
    if len(reg_df) < 1000:
        print(f"    Insufficient observations: {len(reg_df)}")
        return None
    
    # Standardize characteristics (cross-sectionally) if requested
    if standardize:
        for var in indep_vars:
            reg_df[var] = standardize_cross_sectional(reg_df, var, 'date')
    
    # Pass 1: Monthly cross-sectional regressions
    monthly_coefs = []
    monthly_r2 = []
    
    dates = sorted(reg_df['date'].unique())
    
    for date in dates:
        month_data = reg_df[reg_df['date'] == date]
        
        if len(month_data) < len(indep_vars) + 10:
            continue
        
        y = month_data[dep_var].values
        X = sm.add_constant(month_data[indep_vars].values)
        
        try:
            results = sm.OLS(y, X).fit()
            
            coef_dict = {'date': date, 'intercept': results.params[0]}
            for i, var in enumerate(indep_vars):
                coef_dict[var] = results.params[i + 1]
            
            coef_dict['r2'] = results.rsquared
            coef_dict['n_obs'] = len(month_data)
            
            monthly_coefs.append(coef_dict)
            monthly_r2.append(results.rsquared)
        except:
            continue
    
    if len(monthly_coefs) < 12:
        print(f"    Insufficient months: {len(monthly_coefs)}")
        return None
    
    coef_df = pd.DataFrame(monthly_coefs).set_index('date')
    
    # Pass 2: Time-series statistics with Newey-West SEs
    results_list = []
    
    # Intercept
    mean, t_stat, p_val = newey_west_tstat(coef_df['intercept'], CONFIG['nw_lags'])
    pct_pos = (coef_df['intercept'] > 0).mean() * 100
    results_list.append({
        'Variable': 'Intercept',
        'Mean Coef': mean,
        't-stat (NW)': t_stat,
        'p-value': p_val,
        '% Positive': pct_pos
    })
    
    # Independent variables
    for var in indep_vars:
        mean, t_stat, p_val = newey_west_tstat(coef_df[var], CONFIG['nw_lags'])
        pct_pos = (coef_df[var] > 0).mean() * 100
        results_list.append({
            'Variable': var,
            'Mean Coef': mean,
            't-stat (NW)': t_stat,
            'p-value': p_val,
            '% Positive': pct_pos
        })
    
    results_df = pd.DataFrame(results_list)
    
    # Summary statistics
    avg_r2 = np.mean(monthly_r2)
    avg_n = coef_df['n_obs'].mean()
    
    print(f"\n    Months: {len(coef_df)}")
    print(f"    Avg N per month: {avg_n:.0f}")
    print(f"    Avg R²: {avg_r2*100:.2f}%")
    
    return {
        'results': results_df,
        'monthly_coefs': coef_df,
        'avg_r2': avg_r2,
        'avg_n': avg_n,
        'n_months': len(coef_df)
    }


# =============================================================================
# VARIANCE INFLATION FACTOR (VIF) DIAGNOSTICS
# Following Green, Hand and Zhang (2017)
# =============================================================================

def compute_vif_diagnostics(df, characteristics=['log_size', 'bm', 'momentum', 'gp', 'ivol']):
    """
    Compute Variance Inflation Factor (VIF) diagnostics for Fama-MacBeth regressions.
    
    Following Green, Hand and Zhang (2017), who compute VIF diagnostics in the context
    of Fama-MacBeth regressions with many firm characteristics.
    
    VIF is computed for each characteristic by regressing it on the remaining 
    characteristics in the cross-section each month.
    
    VIF_j = 1 / (1 - R²_j)
    
    where R²_j is from regressing characteristic j on all other characteristics.
    
    Interpretation:
    - VIF < 5: Low multicollinearity (acceptable)
    - 5 ≤ VIF < 10: Moderate multicollinearity (caution)
    - VIF ≥ 10: Severe multicollinearity (problematic)
    
    Parameters
    ----------
    df : DataFrame
        Panel data with characteristics and date column
    characteristics : list
        List of characteristic column names
        
    Returns
    -------
    vif_summary : DataFrame
        Time-series summary of monthly VIFs (mean, median, std, min, max, % > 5, % > 10)
    vif_monthly : DataFrame
        Monthly VIF values for each characteristic
    """
    print("\n" + "="*70)
    print("VARIANCE INFLATION FACTOR (VIF) DIAGNOSTICS")
    print("Following Green, Hand and Zhang (2017)")
    print("="*70)
    
    # Prepare data - need all characteristics non-missing
    reg_df = df[['date'] + characteristics].dropna()
    dates = sorted(reg_df['date'].unique())
    
    print(f"  Characteristics: {characteristics}")
    print(f"  Sample period: {dates[0].strftime('%Y-%m')} to {dates[-1].strftime('%Y-%m')}")
    print(f"  Months: {len(dates)}")
    
    # Store monthly VIFs
    monthly_vifs = []
    
    for date in dates:
        month_data = reg_df[reg_df['date'] == date]
        
        if len(month_data) < len(characteristics) + 10:
            continue
        
        vif_row = {'date': date, 'n_obs': len(month_data)}
        
        # Compute VIF for each characteristic
        for target_var in characteristics:
            # Other variables (predictors)
            other_vars = [v for v in characteristics if v != target_var]
            
            y = month_data[target_var].values
            X = sm.add_constant(month_data[other_vars].values)
            
            try:
                results = sm.OLS(y, X).fit()
                r2 = results.rsquared
                
                # VIF = 1 / (1 - R²)
                vif = 1 / (1 - r2) if r2 < 1 else np.inf
                vif_row[target_var] = vif
            except:
                vif_row[target_var] = np.nan
        
        monthly_vifs.append(vif_row)
    
    vif_monthly = pd.DataFrame(monthly_vifs)
    vif_monthly = vif_monthly.set_index('date')
    
    # Compute time-series summary statistics
    print("\n  Computing time-series summary...")
    
    summary_data = []
    
    for var in characteristics:
        vif_series = vif_monthly[var].dropna()
        
        summary_data.append({
            'Characteristic': var,
            'Mean VIF': vif_series.mean(),
            'Median VIF': vif_series.median(),
            'Std Dev': vif_series.std(),
            'Min VIF': vif_series.min(),
            'Max VIF': vif_series.max(),
            '% Months VIF > 5': (vif_series > 5).mean() * 100,
            '% Months VIF > 10': (vif_series > 10).mean() * 100,
            'N Months': len(vif_series)
        })
    
    vif_summary = pd.DataFrame(summary_data)
    
    # Print summary table
    print("\n" + "-"*70)
    print("VIF SUMMARY: Time-Series Averages and Medians of Monthly Cross-Sectional VIFs")
    print("-"*70)
    print(f"{'Characteristic':<12} {'Mean':>8} {'Median':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'%>5':>8} {'%>10':>8}")
    print("-"*70)
    
    for _, row in vif_summary.iterrows():
        print(f"{row['Characteristic']:<12} {row['Mean VIF']:>8.2f} {row['Median VIF']:>8.2f} "
              f"{row['Std Dev']:>8.2f} {row['Min VIF']:>8.2f} {row['Max VIF']:>8.2f} "
              f"{row['% Months VIF > 5']:>7.1f}% {row['% Months VIF > 10']:>7.1f}%")
    
    print("-"*70)
    
    # Interpretation
    max_mean_vif = vif_summary['Mean VIF'].max()
    max_var = vif_summary.loc[vif_summary['Mean VIF'].idxmax(), 'Characteristic']
    
    if max_mean_vif < 5:
        print("\n  ✓ INTERPRETATION: Low multicollinearity (all mean VIFs < 5)")
        print("    Fama-MacBeth coefficient estimates are reliable.")
    elif max_mean_vif < 10:
        print(f"\n  ⚠ INTERPRETATION: Moderate multicollinearity (max mean VIF = {max_mean_vif:.2f} for {max_var})")
        print("    Exercise caution interpreting individual coefficients.")
    else:
        print(f"\n  ⚠ INTERPRETATION: Severe multicollinearity (max mean VIF = {max_mean_vif:.2f} for {max_var})")
        print("    Consider dropping or orthogonalizing highly correlated characteristics.")
    
    # Average obs per month
    avg_n = vif_monthly['n_obs'].mean()
    print(f"\n  Average observations per month: {avg_n:.0f}")
    
    return vif_summary, vif_monthly


# =============================================================================
# PRINCIPAL COMPONENT ANALYSIS (PCA) DIAGNOSTICS
# =============================================================================

def compute_pca_diagnostics(df, characteristics=['log_size', 'bm', 'momentum', 'gp', 'ivol'],
                            n_components=3):
    """
    Perform Principal Component Analysis on cross-sectional characteristics each month.
    
    This function applies PCA to the cross-sectional matrix of standardized firm
    characteristics each month and reports time-series averages of monthly principal
    component loadings.
    
    Parameters
    ----------
    df : DataFrame
        Panel data with characteristics and date column
    characteristics : list
        List of characteristic column names
    n_components : int
        Number of principal components to extract (default: 3)
        
    Returns
    -------
    pca_loadings_summary : DataFrame
        Time-series average loadings for each characteristic on PC1, PC2, PC3
    pca_variance_summary : DataFrame
        Variance explained by each principal component
    pca_monthly : DataFrame
        Monthly PCA results (loadings and variance explained)
    """
    print("\n" + "="*70)
    print("PRINCIPAL COMPONENT ANALYSIS (PCA) DIAGNOSTICS")
    print("="*70)
    
    # Prepare data - need all characteristics non-missing
    reg_df = df[['date'] + characteristics].dropna()
    dates = sorted(reg_df['date'].unique())
    
    print(f"  Characteristics: {characteristics}")
    print(f"  Sample period: {dates[0].strftime('%Y-%m')} to {dates[-1].strftime('%Y-%m')}")
    print(f"  Months: {len(dates)}")
    print(f"  Principal components: {n_components}")
    
    # Store monthly results
    monthly_loadings = []  # Loadings for each characteristic on each PC
    monthly_variance = []  # Variance explained by each PC
    
    for date in dates:
        month_data = reg_df[reg_df['date'] == date][characteristics]
        
        if len(month_data) < len(characteristics) + 10:
            continue
        
        try:
            # Standardize characteristics cross-sectionally
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(month_data)
            
            # Fit PCA
            pca = PCA(n_components=n_components)
            pca.fit(X_scaled)
            
            # Store loadings (components_ is n_components x n_features)
            loadings_row = {'date': date, 'n_obs': len(month_data)}
            for i in range(n_components):
                for j, char in enumerate(characteristics):
                    loadings_row[f'{char}_PC{i+1}'] = pca.components_[i, j]
            monthly_loadings.append(loadings_row)
            
            # Store variance explained
            variance_row = {'date': date, 'n_obs': len(month_data)}
            for i in range(n_components):
                variance_row[f'PC{i+1}_var_explained'] = pca.explained_variance_ratio_[i] * 100
            variance_row['cumulative_var'] = sum(pca.explained_variance_ratio_[:n_components]) * 100
            monthly_variance.append(variance_row)
            
        except Exception as e:
            continue
    
    loadings_df = pd.DataFrame(monthly_loadings)
    variance_df = pd.DataFrame(monthly_variance)
    
    if len(loadings_df) == 0:
        print("  ⚠ Insufficient data for PCA analysis")
        return None, None, None
    
    loadings_df = loadings_df.set_index('date')
    variance_df = variance_df.set_index('date')
    
    # ==========================================================================
    # Compute time-series averages of loadings
    # ==========================================================================
    print("\n  Computing time-series average loadings...")
    
    loadings_summary_data = []
    
    for char in characteristics:
        row = {'Characteristic': char}
        for i in range(n_components):
            col = f'{char}_PC{i+1}'
            if col in loadings_df.columns:
                row[f'PC{i+1} Loading'] = loadings_df[col].mean()
                row[f'PC{i+1} Std'] = loadings_df[col].std()
        loadings_summary_data.append(row)
    
    pca_loadings_summary = pd.DataFrame(loadings_summary_data)
    
    # ==========================================================================
    # Compute time-series averages of variance explained
    # ==========================================================================
    print("  Computing time-series average variance explained...")
    
    variance_summary_data = []
    
    for i in range(n_components):
        col = f'PC{i+1}_var_explained'
        if col in variance_df.columns:
            variance_summary_data.append({
                'Component': f'PC{i+1}',
                'Mean Var Explained (%)': variance_df[col].mean(),
                'Median Var Explained (%)': variance_df[col].median(),
                'Std Dev': variance_df[col].std(),
                'Min (%)': variance_df[col].min(),
                'Max (%)': variance_df[col].max(),
            })
    
    # Add cumulative
    variance_summary_data.append({
        'Component': f'Cumulative (PC1-PC{n_components})',
        'Mean Var Explained (%)': variance_df['cumulative_var'].mean(),
        'Median Var Explained (%)': variance_df['cumulative_var'].median(),
        'Std Dev': variance_df['cumulative_var'].std(),
        'Min (%)': variance_df['cumulative_var'].min(),
        'Max (%)': variance_df['cumulative_var'].max(),
    })
    
    pca_variance_summary = pd.DataFrame(variance_summary_data)
    
    # ==========================================================================
    # Print results
    # ==========================================================================
    print("\n" + "-"*70)
    print("PCA LOADINGS: Time-Series Averages of Monthly Principal Component Loadings")
    print("-"*70)
    print(f"{'Characteristic':<12} {'PC1':>10} {'PC2':>10} {'PC3':>10}")
    print("-"*70)
    
    for _, row in pca_loadings_summary.iterrows():
        pc1 = row.get('PC1 Loading', np.nan)
        pc2 = row.get('PC2 Loading', np.nan)
        pc3 = row.get('PC3 Loading', np.nan)
        print(f"{row['Characteristic']:<12} {pc1:>10.3f} {pc2:>10.3f} {pc3:>10.3f}")
    
    print("-"*70)
    
    print("\n" + "-"*70)
    print("VARIANCE EXPLAINED: Time-Series Averages")
    print("-"*70)
    print(f"{'Component':<25} {'Mean (%)':>12} {'Median (%)':>12} {'Std Dev':>10}")
    print("-"*70)
    
    for _, row in pca_variance_summary.iterrows():
        print(f"{row['Component']:<25} {row['Mean Var Explained (%)']:>12.2f} "
              f"{row['Median Var Explained (%)']:>12.2f} {row['Std Dev']:>10.2f}")
    
    print("-"*70)
    
    # Interpretation
    pc1_var = pca_variance_summary[pca_variance_summary['Component'] == 'PC1']['Mean Var Explained (%)'].values[0]
    cumulative_var = pca_variance_summary[pca_variance_summary['Component'].str.startswith('Cumulative')]['Mean Var Explained (%)'].values[0]
    
    print(f"\n  INTERPRETATION:")
    print(f"    - PC1 captures {pc1_var:.1f}% of cross-sectional variance on average")
    print(f"    - First {n_components} PCs capture {cumulative_var:.1f}% of total variance")
    
    # Identify dominant characteristics for PC1
    pc1_loadings = pca_loadings_summary[['Characteristic', 'PC1 Loading']].copy()
    pc1_loadings['abs_loading'] = pc1_loadings['PC1 Loading'].abs()
    pc1_loadings = pc1_loadings.sort_values('abs_loading', ascending=False)
    top_char = pc1_loadings.iloc[0]['Characteristic']
    top_loading = pc1_loadings.iloc[0]['PC1 Loading']
    
    print(f"    - PC1 loads most heavily on {top_char} (loading = {top_loading:.3f})")
    
    # Average obs per month
    avg_n = loadings_df['n_obs'].mean()
    print(f"\n  Average observations per month: {avg_n:.0f}")
    print(f"  Number of months: {len(loadings_df)}")
    
    # Combine monthly results for export
    pca_monthly = loadings_df.merge(variance_df, left_index=True, right_index=True, suffixes=('', '_var'))
    
    return pca_loadings_summary, pca_variance_summary, pca_monthly


# =============================================================================
# GRAM-SCHMIDT ORTHOGONALIZATION
# =============================================================================

def orthogonalize_characteristics(df, base_var='log_size', 
                                   vars_to_orthogonalize=['bm', 'ivol'],
                                   date_col='date'):
    """
    Orthogonalize characteristics using sequential residualization (Gram-Schmidt).
    
    At each month t, regress each target variable on the base variable and use
    the residuals as the orthogonalized characteristic:
    
        BM_i,t^⊥ = BM_i,t - δ₀,t - δ₁,t × Size_i,t
        IVOL_i,t^⊥ = IVOL_i,t - φ₀,t - φ₁,t × Size_i,t
    
    This isolates the component of each characteristic that is independent of size.
    
    Parameters
    ----------
    df : DataFrame
        Panel data with characteristics
    base_var : str
        The variable to orthogonalize against (e.g., 'log_size')
    vars_to_orthogonalize : list
        Variables to orthogonalize (e.g., ['bm', 'ivol'])
    date_col : str
        Date column name
        
    Returns
    -------
    df : DataFrame
        DataFrame with new orthogonalized columns (e.g., 'bm_orth', 'ivol_orth')
    ortho_stats : DataFrame
        Summary statistics of orthogonalization regressions
    """
    print(f"\n  Orthogonalizing {vars_to_orthogonalize} against {base_var}...")
    
    df = df.copy()
    dates = sorted(df[date_col].unique())
    
    # Store regression statistics
    ortho_stats = []
    
    for target_var in vars_to_orthogonalize:
        ortho_col = f'{target_var}_orth'
        df[ortho_col] = np.nan
        
        monthly_r2 = []
        monthly_coef = []
        
        for date in dates:
            mask = df[date_col] == date
            month_data = df.loc[mask, [base_var, target_var]].dropna()
            
            if len(month_data) < 20:
                continue
            
            try:
                y = month_data[target_var].values
                X = sm.add_constant(month_data[base_var].values)
                results = sm.OLS(y, X).fit()
                
                # Get residuals (orthogonalized values)
                residuals = results.resid
                
                # Store in dataframe
                df.loc[month_data.index, ortho_col] = residuals
                
                monthly_r2.append(results.rsquared)
                monthly_coef.append(results.params[1])  # Coefficient on base_var
                
            except:
                continue
        
        # Summary statistics
        if len(monthly_r2) > 0:
            ortho_stats.append({
                'Target Variable': target_var,
                'Orthogonalized Against': base_var,
                'Orthogonalized Column': ortho_col,
                'Mean R²': np.mean(monthly_r2),
                'Mean Coefficient': np.mean(monthly_coef),
                'Std Coefficient': np.std(monthly_coef),
                'N Months': len(monthly_r2)
            })
            
            print(f"    {target_var} → {ortho_col}: Mean R² = {np.mean(monthly_r2)*100:.2f}%, "
                  f"Mean coef on {base_var} = {np.mean(monthly_coef):.4f}")
    
    ortho_stats_df = pd.DataFrame(ortho_stats)
    
    return df, ortho_stats_df


def run_orthogonalized_fm_regressions(df, dep_var='fwd_return'):
    """
    Run Fama-MacBeth regressions with orthogonalized characteristics.
    
    Following the Gram-Schmidt procedure:
    1. Size-first ordering: Orthogonalize BM and IVOL against Size
    2. BM-first ordering: Orthogonalize Size and IVOL against BM (sensitivity check)
    
    Returns results for both orderings to assess sensitivity.
    """
    print("\n" + "="*70)
    print("FAMA-MACBETH WITH ORTHOGONALIZED CHARACTERISTICS")
    print("Gram-Schmidt Sequential Residualization")
    print("="*70)
    
    all_results = []
    all_ortho_stats = []
    
    # =========================================================================
    # ORDERING 1: Size First (Primary)
    # Orthogonalize BM and IVOL against Size
    # =========================================================================
    print("\n" + "-"*70)
    print("ORDERING 1: SIZE FIRST (Primary)")
    print("  BM⊥ = BM - f(Size)")
    print("  IVOL⊥ = IVOL - f(Size)")
    print("-"*70)
    
    df_orth1, ortho_stats1 = orthogonalize_characteristics(
        df, 
        base_var='log_size',
        vars_to_orthogonalize=['bm', 'ivol'],
        date_col='date'
    )
    ortho_stats1['Ordering'] = 'Size First'
    all_ortho_stats.append(ortho_stats1)
    
    # Run FM regression: Size + BM⊥ + Momentum + GP + IVOL⊥
    print("\n  Running Fama-MacBeth with orthogonalized characteristics...")
    
    indep_vars_orth1 = ['log_size', 'bm_orth', 'momentum', 'gp', 'ivol_orth']
    result = run_fama_macbeth(df_orth1, dep_var, indep_vars_orth1, standardize=True)
    
    if result is not None:
        for _, row in result['results'].iterrows():
            row_dict = row.to_dict()
            row_dict['Model'] = 'Orthogonalized (Size First)'
            row_dict['Avg R²'] = result['avg_r2']
            row_dict['Avg N'] = result['avg_n']
            row_dict['N Months'] = result['n_months']
            # Rename variables for clarity
            var_name = row_dict['Variable']
            if var_name == 'bm_orth':
                row_dict['Variable'] = 'BM⊥ (orth to Size)'
            elif var_name == 'ivol_orth':
                row_dict['Variable'] = 'IVOL⊥ (orth to Size)'
            all_results.append(row_dict)
    
    # =========================================================================
    # ORDERING 2: BM First (Sensitivity Check)
    # Orthogonalize Size and IVOL against BM
    # =========================================================================
    print("\n" + "-"*70)
    print("ORDERING 2: BM FIRST (Sensitivity Check)")
    print("  Size⊥ = Size - f(BM)")
    print("  IVOL⊥ = IVOL - f(BM)")
    print("-"*70)
    
    df_orth2, ortho_stats2 = orthogonalize_characteristics(
        df,
        base_var='bm',
        vars_to_orthogonalize=['log_size', 'ivol'],
        date_col='date'
    )
    ortho_stats2['Ordering'] = 'BM First'
    all_ortho_stats.append(ortho_stats2)
    
    # Run FM regression: Size⊥ + BM + Momentum + GP + IVOL⊥
    print("\n  Running Fama-MacBeth with orthogonalized characteristics...")
    
    indep_vars_orth2 = ['log_size_orth', 'bm', 'momentum', 'gp', 'ivol_orth']
    result = run_fama_macbeth(df_orth2, dep_var, indep_vars_orth2, standardize=True)
    
    if result is not None:
        for _, row in result['results'].iterrows():
            row_dict = row.to_dict()
            row_dict['Model'] = 'Orthogonalized (BM First)'
            row_dict['Avg R²'] = result['avg_r2']
            row_dict['Avg N'] = result['avg_n']
            row_dict['N Months'] = result['n_months']
            # Rename variables for clarity
            var_name = row_dict['Variable']
            if var_name == 'log_size_orth':
                row_dict['Variable'] = 'Size⊥ (orth to BM)'
            elif var_name == 'ivol_orth':
                row_dict['Variable'] = 'IVOL⊥ (orth to BM)'
            all_results.append(row_dict)
    
    # Combine orthogonalization statistics
    ortho_stats_combined = pd.concat(all_ortho_stats, ignore_index=True)
    
    results_df = pd.DataFrame(all_results)
    
    # Print summary
    print("\n" + "-"*70)
    print("ORTHOGONALIZED FM RESULTS SUMMARY")
    print("-"*70)
    
    if len(results_df) > 0:
        for model in results_df['Model'].unique():
            print(f"\n{model}:")
            model_results = results_df[results_df['Model'] == model]
            print(model_results[['Variable', 'Mean Coef', 't-stat (NW)', 'p-value']].to_string(index=False))
    
    return results_df, ortho_stats_combined


def create_ortho_comparison_table(df, dep_var='fwd_return'):
    """
    Create a side-by-side comparison table of Original vs Orthogonalized FM results.
    
    This produces a table formatted for academic papers comparing:
    - Original: Size, BM, Momentum, GP, IVOL (raw characteristics)
    - Orthogonalized: Size, BM⊥, Momentum, GP, IVOL⊥ (BM and IVOL orthogonalized to Size)
    
    Returns a DataFrame formatted for the comparison table.
    """
    print("\n" + "="*70)
    print("CREATING ORIGINAL VS ORTHOGONALIZED COMPARISON TABLE")
    print("="*70)
    
    # =========================================================================
    # Run ORIGINAL model (all raw characteristics)
    # =========================================================================
    print("\n  Running ORIGINAL model...")
    original_vars = ['log_size', 'bm', 'momentum', 'gp', 'ivol']
    original_result = run_fama_macbeth(df, dep_var, original_vars, standardize=True)
    
    if original_result is None:
        print("  ⚠ Original model failed")
        return None
    
    # =========================================================================
    # Run ORTHOGONALIZED model (Size first ordering)
    # =========================================================================
    print("\n  Running ORTHOGONALIZED model (Size first)...")
    
    # Orthogonalize BM and IVOL against Size
    df_orth, ortho_stats = orthogonalize_characteristics(
        df,
        base_var='log_size',
        vars_to_orthogonalize=['bm', 'ivol'],
        date_col='date'
    )
    
    ortho_vars = ['log_size', 'bm_orth', 'momentum', 'gp', 'ivol_orth']
    ortho_result = run_fama_macbeth(df_orth, dep_var, ortho_vars, standardize=True)
    
    if ortho_result is None:
        print("  ⚠ Orthogonalized model failed")
        return None
    
    # =========================================================================
    # Build comparison table
    # =========================================================================
    print("\n  Building comparison table...")
    
    # Variable name mapping for display
    var_display_names = {
        'Intercept': 'Intercept',
        'log_size': 'Size (ln ME)',
        'bm': 'Book-to-Market',
        'bm_orth': 'Book-to-Market⊥',
        'momentum': 'Momentum (12-1)',
        'gp': 'Gross Profitability',
        'ivol': 'Idio. Volatility',
        'ivol_orth': 'Idio. Volatility⊥',
    }
    
    # Get original results as dict
    orig_results = original_result['results'].set_index('Variable')
    ortho_results = ortho_result['results'].set_index('Variable')
    
    # Build comparison rows
    comparison_rows = []
    
    # Order of variables in table
    orig_var_order = ['Intercept', 'log_size', 'bm', 'momentum', 'gp', 'ivol']
    ortho_var_order = ['Intercept', 'log_size', 'bm_orth', 'momentum', 'gp', 'ivol_orth']
    
    for orig_var, ortho_var in zip(orig_var_order, ortho_var_order):
        row = {}
        
        # Display name (use orthogonalized name for BM and IVOL)
        if orig_var in ['bm', 'ivol']:
            row['Variable'] = var_display_names.get(ortho_var, ortho_var)
        else:
            row['Variable'] = var_display_names.get(orig_var, orig_var)
        
        # Original results
        if orig_var in orig_results.index:
            row['Original_Coef'] = orig_results.loc[orig_var, 'Mean Coef']
            row['Original_tstat'] = orig_results.loc[orig_var, 't-stat (NW)']
            row['Original_pval'] = orig_results.loc[orig_var, 'p-value']
        else:
            row['Original_Coef'] = np.nan
            row['Original_tstat'] = np.nan
            row['Original_pval'] = np.nan
        
        # Orthogonalized results
        if ortho_var in ortho_results.index:
            row['Ortho_Coef'] = ortho_results.loc[ortho_var, 'Mean Coef']
            row['Ortho_tstat'] = ortho_results.loc[ortho_var, 't-stat (NW)']
            row['Ortho_pval'] = ortho_results.loc[ortho_var, 'p-value']
        else:
            row['Ortho_Coef'] = np.nan
            row['Ortho_tstat'] = np.nan
            row['Ortho_pval'] = np.nan
        
        comparison_rows.append(row)
    
    comparison_df = pd.DataFrame(comparison_rows)
    
    # Add significance stars
    def add_stars(pval):
        if pd.isna(pval):
            return ''
        if pval < 0.01:
            return '***'
        elif pval < 0.05:
            return '**'
        elif pval < 0.10:
            return '*'
        return ''
    
    comparison_df['Original_Stars'] = comparison_df['Original_pval'].apply(add_stars)
    comparison_df['Ortho_Stars'] = comparison_df['Ortho_pval'].apply(add_stars)
    
    # Add summary statistics row
    summary_row = {
        'Variable': 'R² (%)',
        'Original_Coef': original_result['avg_r2'] * 100,
        'Original_tstat': np.nan,
        'Original_pval': np.nan,
        'Ortho_Coef': ortho_result['avg_r2'] * 100,
        'Ortho_tstat': np.nan,
        'Ortho_pval': np.nan,
        'Original_Stars': '',
        'Ortho_Stars': ''
    }
    
    n_row = {
        'Variable': 'Avg. N per month',
        'Original_Coef': original_result['avg_n'],
        'Original_tstat': np.nan,
        'Original_pval': np.nan,
        'Ortho_Coef': ortho_result['avg_n'],
        'Ortho_tstat': np.nan,
        'Ortho_pval': np.nan,
        'Original_Stars': '',
        'Ortho_Stars': ''
    }
    
    months_row = {
        'Variable': 'N Months',
        'Original_Coef': original_result['n_months'],
        'Original_tstat': np.nan,
        'Original_pval': np.nan,
        'Ortho_Coef': ortho_result['n_months'],
        'Ortho_tstat': np.nan,
        'Ortho_pval': np.nan,
        'Original_Stars': '',
        'Ortho_Stars': ''
    }
    
    comparison_df = pd.concat([
        comparison_df, 
        pd.DataFrame([summary_row, n_row, months_row])
    ], ignore_index=True)
    
    # Reorder columns for final output
    comparison_df = comparison_df[[
        'Variable', 
        'Original_Coef', 'Original_tstat', 'Original_Stars',
        'Ortho_Coef', 'Ortho_tstat', 'Ortho_Stars'
    ]]
    
    # Rename columns for clarity
    comparison_df.columns = [
        'Variable',
        'Original Coef', 'Original t-stat', 'Orig Sig',
        'Orthogonalized Coef', 'Orthogonalized t-stat', 'Orth Sig'
    ]
    
    # Print table
    print("\n" + "-"*80)
    print("COMPARISON: ORIGINAL vs ORTHOGONALIZED CHARACTERISTICS")
    print("-"*80)
    print(f"{'Variable':<25} {'Orig Coef':>10} {'t-stat':>8}   {'Orth Coef':>10} {'t-stat':>8}")
    print("-"*80)
    
    for _, row in comparison_df.iterrows():
        var = row['Variable']
        if var in ['R² (%)', 'Avg. N per month', 'N Months']:
            # Summary stats - show as single value
            orig_val = row['Original Coef']
            orth_val = row['Orthogonalized Coef']
            if var == 'Avg. N per month':
                print(f"{var:<25} {orig_val:>10.0f} {'':>8}   {orth_val:>10.0f} {'':>8}")
            elif var == 'N Months':
                print(f"{var:<25} {orig_val:>10.0f} {'':>8}   {orth_val:>10.0f} {'':>8}")
            else:
                print(f"{var:<25} {orig_val:>10.2f} {'':>8}   {orth_val:>10.2f} {'':>8}")
        else:
            orig_coef = row['Original Coef']
            orig_t = row['Original t-stat']
            orig_sig = row['Orig Sig']
            orth_coef = row['Orthogonalized Coef']
            orth_t = row['Orthogonalized t-stat']
            orth_sig = row['Orth Sig']
            print(f"{var:<25} {orig_coef:>10.4f} {orig_t:>7.2f}{orig_sig:<3} {orth_coef:>10.4f} {orth_t:>7.2f}{orth_sig:<3}")
    
    print("-"*80)
    print("Notes: ⊥ denotes orthogonalized variable (residuals from regression on Size)")
    print("       ***, **, * denote significance at 1%, 5%, 10% levels (Newey-West SE, 6 lags)")
    
    return comparison_df, ortho_stats


def run_univariate_regressions(df, dep_var='fwd_return', 
                                indep_vars=['log_size', 'bm', 'momentum', 'gp', 'ivol']):
    """Run univariate Fama-MacBeth regressions for each characteristic."""
    print("\n" + "="*70)
    print("UNIVARIATE FAMA-MACBETH REGRESSIONS")
    print("="*70)
    
    all_results = []
    
    for var in indep_vars:
        print(f"\n  {var}:")
        result = run_fama_macbeth(df, dep_var, [var], standardize=True)
        
        if result is not None:
            for _, row in result['results'].iterrows():
                row_dict = row.to_dict()
                row_dict['Model'] = f'Univariate ({var})'
                row_dict['Avg R²'] = result['avg_r2']
                row_dict['Avg N'] = result['avg_n']
                row_dict['N Months'] = result['n_months']
                all_results.append(row_dict)
    
    return pd.DataFrame(all_results)


def run_multivariate_regressions(df, dep_var='fwd_return'):
    """Run multivariate Fama-MacBeth regressions."""
    print("\n" + "="*70)
    print("MULTIVARIATE FAMA-MACBETH REGRESSIONS")
    print("="*70)
    
    all_results = []
    
    # Full model
    print("\n  FULL MODEL (all 5 characteristics):")
    full_vars = ['log_size', 'bm', 'momentum', 'gp', 'ivol']
    result = run_fama_macbeth(df, dep_var, full_vars, standardize=True)
    
    if result is not None:
        for _, row in result['results'].iterrows():
            row_dict = row.to_dict()
            row_dict['Model'] = 'Full Model'
            row_dict['Avg R²'] = result['avg_r2']
            row_dict['Avg N'] = result['avg_n']
            row_dict['N Months'] = result['n_months']
            all_results.append(row_dict)
    
    # FF3 + Momentum
    print("\n  FF3 + MOMENTUM (Size, Value, Momentum):")
    ff3m_vars = ['log_size', 'bm', 'momentum']
    result = run_fama_macbeth(df, dep_var, ff3m_vars, standardize=True)
    
    if result is not None:
        for _, row in result['results'].iterrows():
            row_dict = row.to_dict()
            row_dict['Model'] = 'FF3 + Momentum'
            row_dict['Avg R²'] = result['avg_r2']
            row_dict['Avg N'] = result['avg_n']
            row_dict['N Months'] = result['n_months']
            all_results.append(row_dict)
    
    # Size + Value + Quality
    print("\n  SIZE + VALUE + QUALITY:")
    svq_vars = ['log_size', 'bm', 'gp']
    result = run_fama_macbeth(df, dep_var, svq_vars, standardize=True)
    
    if result is not None:
        for _, row in result['results'].iterrows():
            row_dict = row.to_dict()
            row_dict['Model'] = 'Size + Value + Quality'
            row_dict['Avg R²'] = result['avg_r2']
            row_dict['Avg N'] = result['avg_n']
            row_dict['N Months'] = result['n_months']
            all_results.append(row_dict)
    
    return pd.DataFrame(all_results)


# =============================================================================
# EXPORT RESULTS
# =============================================================================

def export_results(univariate_df, multivariate_df, monthly_coefs, filter_stats_df, 
                   vif_summary=None, vif_monthly=None,
                   pca_loadings_summary=None, pca_variance_summary=None, pca_monthly=None,
                   ortho_results=None, ortho_stats=None,
                   ortho_comparison_table=None, ortho_comparison_stats=None,
                   output_path=None):
    """Export all Fama-MacBeth results to Excel."""
    print("\n" + "="*70)
    print("EXPORTING RESULTS")
    print("="*70)
    
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        
        # Summary: All results (including orthogonalized)
        all_results_list = [univariate_df, multivariate_df]
        if ortho_results is not None and len(ortho_results) > 0:
            all_results_list.append(ortho_results)
        all_results = pd.concat(all_results_list, ignore_index=True)
        all_results.to_excel(writer, sheet_name='All_Results', index=False)
        
        # Univariate results
        if len(univariate_df) > 0:
            univariate_df.to_excel(writer, sheet_name='Univariate', index=False)
        
        # Multivariate results
        if len(multivariate_df) > 0:
            multivariate_df.to_excel(writer, sheet_name='Multivariate', index=False)
        
        # Monthly coefficients (for full model)
        if monthly_coefs is not None:
            monthly_coefs.to_excel(writer, sheet_name='Monthly_Coefficients')
        
        # VIF Summary (Green, Hand and Zhang 2017)
        if vif_summary is not None:
            vif_summary.to_excel(writer, sheet_name='VIF_Summary', index=False)
        
        # Monthly VIF values
        if vif_monthly is not None:
            vif_monthly.to_excel(writer, sheet_name='VIF_Monthly')
        
        # PCA Loadings Summary
        if pca_loadings_summary is not None:
            pca_loadings_summary.to_excel(writer, sheet_name='PCA_Loadings', index=False)
        
        # PCA Variance Explained Summary
        if pca_variance_summary is not None:
            pca_variance_summary.to_excel(writer, sheet_name='PCA_Variance', index=False)
        
        # Monthly PCA results
        if pca_monthly is not None:
            pca_monthly.to_excel(writer, sheet_name='PCA_Monthly')
        
        # Original vs Orthogonalized Comparison Table (for paper)
        if ortho_comparison_table is not None and len(ortho_comparison_table) > 0:
            ortho_comparison_table.to_excel(writer, sheet_name='Ortho_Comparison', index=False)
        
        # Orthogonalization R² statistics for comparison table
        if ortho_comparison_stats is not None and len(ortho_comparison_stats) > 0:
            ortho_comparison_stats.to_excel(writer, sheet_name='Ortho_Comparison_Stats', index=False)
        
        # Orthogonalized FM results (Gram-Schmidt) - all orderings
        if ortho_results is not None and len(ortho_results) > 0:
            ortho_results.to_excel(writer, sheet_name='Orthogonalized_FM', index=False)
        
        # Orthogonalization statistics (all orderings)
        if ortho_stats is not None and len(ortho_stats) > 0:
            ortho_stats.to_excel(writer, sheet_name='Ortho_Stats', index=False)
        
        # Filter waterfall statistics
        if filter_stats_df is not None:
            filter_stats_df.to_excel(writer, sheet_name='Filter_Waterfall', index=False)
        
        # Methodology summary
        method_df = pd.DataFrame({
            'Parameter': [
                'Sample Period',
                'Min Trading Days',
                'Min Price (Rs)',
                'Min Market Cap Percentile',
                'Exclude Financials',
                'Book Value > 0',
                'IPO Exclusion (months)',
                'Extreme Return Cap',
                'Delisting Adjustment',
                'Newey-West Lags',
                'Winsorization',
                'Standardization',
                'VIF Methodology',
                'PCA Methodology',
                'Orthogonalization',
            ],
            'Value': [
                f"{CONFIG['start_date']} to {CONFIG['end_date']}",
                CONFIG['min_trading_days'],
                CONFIG['min_price'],
                f"{CONFIG['min_mktcap_percentile']}th",
                'Yes (industry_type = 1)',
                'Yes (Fama-French standard)',
                CONFIG['ipo_exclusion_months'],
                f"±{CONFIG['extreme_return_cap']*100:.0f}%",
                f"{CONFIG['delisting_return']*100:.0f}%",
                CONFIG['nw_lags'],
                f"{CONFIG['winsorize_lower']*100:.0f}% / {CONFIG['winsorize_upper']*100:.0f}%",
                'Cross-sectional (mean=0, std=1)',
                'Green, Hand and Zhang (2017): VIF = 1/(1-R²)',
                'Monthly cross-sectional PCA on standardized characteristics',
                'Gram-Schmidt: BM⊥ & IVOL⊥ orthogonalized to Size (primary), Size⊥ & IVOL⊥ to BM (sensitivity)',
            ]
        })
        method_df.to_excel(writer, sheet_name='Methodology', index=False)
    
    print(f"  Saved to: {output_path}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution pipeline."""
    print(f"\n{'='*70}")
    print("FAMA-MACBETH CROSS-SECTIONAL REGRESSIONS")
    print("Version 2.0 - Consistent with Portfolio Sorts")
    print(f"{'='*70}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    os.makedirs(CONFIG['output_folder'], exist_ok=True)
    rf_dict, rf_df = load_risk_free_rate()
    
    # =========================================================================
    # Load data (SAME AS PORTFOLIO SORTS)
    # =========================================================================
    non_fin_codes = load_industry_data()
    listing_df, delist_df = load_listing_dates()
    fund_df = load_fundamentals()
    monthly_df, daily_df = process_price_data()
    
    # Market returns for IVOL
    market_ret = calculate_market_return(daily_df)
    
    # IVOL
    ivol_df = calculate_ivol(daily_df, market_ret)
    
    # Momentum
    mom_df = calculate_momentum(monthly_df)
    
    # Free memory
    del daily_df
    gc.collect()
    
    # Filter to study period
    monthly_df = monthly_df[
        (monthly_df['date'] >= CONFIG['start_date']) &
        (monthly_df['date'] <= CONFIG['end_date'])
    ]
    
    # =========================================================================
    # Apply Fama-French filters (SAME AS PORTFOLIO SORTS)
    # =========================================================================
    filtered_df, filter_stats_df = apply_fama_french_filters(
        monthly_df, fund_df, non_fin_codes, listing_df, delist_df,
        return_filter_stats=True
    )
    
    # =========================================================================
    # Merge characteristics
    # =========================================================================
    print("\n" + "="*70)
    print("MERGING CHARACTERISTICS")
    print("="*70)
    
    df = filtered_df.copy()
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['fiscal_year_avail'] = np.where(df['month'] >= 9, df['year'], df['year'] - 1)
    
    # Fundamentals
    fund_annual = fund_df.groupby(['co_code', 'fiscal_year']).last().reset_index()
    fund_annual = fund_annual.rename(columns={'fiscal_year': 'fiscal_year_avail'})
    
    df = df.merge(
        fund_annual[['co_code', 'fiscal_year_avail', 'book_value', 'gross_profitability']],
        on=['co_code', 'fiscal_year_avail'],
        how='left'
    )
    
    # IVOL and Momentum
    df = df.merge(ivol_df, on=['co_code', 'date'], how='left')
    df = df.merge(mom_df, on=['co_code', 'date'], how='left')
    
    # Calculate characteristics
    df['log_size'] = np.log(df['market_cap'])
    df['bm'] = np.where(
        (df['market_cap'] > 0) & (df['book_value'] > 0),
        df['book_value'] / df['market_cap'],
        np.nan
    )
    df['gp'] = df['gross_profitability']
    
    # Winsorize characteristics (cross-sectionally)
    print("\n  Winsorizing characteristics...")
    for var in ['bm', 'momentum', 'gp', 'ivol']:
        if var in df.columns:
            df[var] = winsorize_cross_sectional(df, var, 'date', 
                                                 CONFIG['winsorize_lower'], 
                                                 CONFIG['winsorize_upper'])
    
    # Forward return (next month)
    # Forward return (next month) - RAW
    df = df.sort_values(['co_code', 'date'])
    df['fwd_return_raw'] = df.groupby('co_code')['return_1m'].shift(-1)
    
    # Calculate EXCESS forward return
    print("\n  Calculating excess returns...")
    
    # Get the forward month's date for Rf lookup
    df['fwd_date'] = df.groupby('co_code')['date'].shift(-1)
    
    # Map Rf to forward date
    df['rf_fwd'] = df['fwd_date'].map(rf_dict)
    
    # Calculate excess return: r - rf
    df['fwd_return'] = df['fwd_return_raw'] - df['rf_fwd']
    
    # Report
    avg_rf = df['rf_fwd'].mean()
    print(f"  Average Rf applied: {avg_rf*100:.4f}% per month")
    print(f"  Mean raw return: {df['fwd_return_raw'].mean()*100:.4f}%")
    print(f"  Mean excess return: {df['fwd_return'].mean()*100:.4f}%")    
    # Summary
    print(f"\n  Final sample:")
    print(f"    Observations: {len(df):,}")
    print(f"    With all 5 characteristics: {df[['log_size', 'bm', 'momentum', 'gp', 'ivol', 'fwd_return']].dropna().shape[0]:,}")
    
    # =========================================================================
    # Run Fama-MacBeth regressions
    # =========================================================================
    univariate_df = run_univariate_regressions(df)
    multivariate_df = run_multivariate_regressions(df)
    
    # Get monthly coefficients for full model
    full_result = run_fama_macbeth(df, 'fwd_return', 
                                    ['log_size', 'bm', 'momentum', 'gp', 'ivol'], 
                                    standardize=True)
    monthly_coefs = full_result['monthly_coefs'] if full_result else None
    
    # =========================================================================
    # VIF Diagnostics (Green, Hand and Zhang 2017)
    # =========================================================================
    vif_summary, vif_monthly = compute_vif_diagnostics(
        df, 
        characteristics=['log_size', 'bm', 'momentum', 'gp', 'ivol']
    )
    
    # =========================================================================
    # PCA Diagnostics
    # =========================================================================
    pca_loadings_summary, pca_variance_summary, pca_monthly = compute_pca_diagnostics(
        df,
        characteristics=['log_size', 'bm', 'momentum', 'gp', 'ivol'],
        n_components=3
    )
    
    # =========================================================================
    # Orthogonalized FM Regressions (Gram-Schmidt) - All Orderings
    # =========================================================================
    ortho_results, ortho_stats = run_orthogonalized_fm_regressions(df, dep_var='fwd_return')
    
    # =========================================================================
    # Original vs Orthogonalized Comparison Table (for paper)
    # =========================================================================
    ortho_comparison_table, ortho_comparison_stats = create_ortho_comparison_table(
        df, dep_var='fwd_return'
    )
    
    # =========================================================================
    # Export results
    # =========================================================================
    output_path = os.path.join(CONFIG['output_folder'], 'Fama_MacBeth_Results_v2.1_ExcessReturns.xlsx')
    export_results(univariate_df, multivariate_df, monthly_coefs, filter_stats_df,
                   vif_summary=vif_summary, vif_monthly=vif_monthly,
                   pca_loadings_summary=pca_loadings_summary, 
                   pca_variance_summary=pca_variance_summary,
                   pca_monthly=pca_monthly,
                   ortho_results=ortho_results, ortho_stats=ortho_stats,
                   ortho_comparison_table=ortho_comparison_table,
                   ortho_comparison_stats=ortho_comparison_stats,
                   output_path=output_path)
    
    # =========================================================================
    # Print summary
    # =========================================================================
    print("\n" + "="*70)
    print("SUMMARY: FULL MODEL RESULTS")
    print("="*70)
    
    full_model = multivariate_df[multivariate_df['Model'] == 'Full Model']
    if len(full_model) > 0:
        print("\n" + full_model[['Variable', 'Mean Coef', 't-stat (NW)', 'p-value', '% Positive']].to_string(index=False))
        print(f"\n  Avg R²: {full_model['Avg R²'].iloc[0]*100:.2f}%")
        print(f"  Avg N per month: {full_model['Avg N'].iloc[0]:.0f}")
        print(f"  N months: {full_model['N Months'].iloc[0]}")
    
    print(f"\n{'='*70}")
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output: {output_path}")
    print("="*70)
    
    return univariate_df, multivariate_df, monthly_coefs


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
        ('Risk-Free Rate', CONFIG['rf_file'])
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
        univariate, multivariate, monthly_coefs = main()
    else:
        print(f"\n⚠️ Update DATA_FOLDER: {DATA_FOLDER}")