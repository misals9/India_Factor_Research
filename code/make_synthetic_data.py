"""
Generate a small SYNTHETIC dataset with the same file names, fields and formats
as the CMIE Prowess dx extracts, so the pipeline can be run without a subscription.

The numbers are random. They contain no Prowess data and have no economic meaning.

Usage:  python code/make_synthetic_data.py [output_dir]     (default: data/synthetic)
"""
import os
import sys
import numpy as np
import pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else 'data/synthetic'
N_FIRMS, SEED = 120, 42
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
days = pd.bdate_range('2000-01-03', '2025-02-28')
dstr = days.strftime('%Y%m%d').to_numpy()
codes = np.arange(900001, 900001 + N_FIRMS)          # not real Prowess codes
names = [f'Synthetic Co {i:03d}' for i in range(1, N_FIRMS + 1)]
financial = np.arange(N_FIRMS) % 12 == 0
delisted = np.arange(N_FIRMS) % 20 == 7


def write(df, name):
    df.to_csv(os.path.join(OUT, name), sep='|', index=False, na_rep='NA')


mkt = rng.normal(0.0004, 0.011, len(days))
prices, listing, fund, nm = [], [], [], []
for i, (c, n) in enumerate(zip(codes, names)):
    start = 0 if i % 4 else int(rng.integers(0, 2500))
    end = int(rng.integers(4000, 6000)) if delisted[i] else len(days)
    m = end - start
    r = rng.uniform(0.6, 1.3) * mkt[start:end] + rng.normal(0, rng.uniform(0.012, 0.03), m)
    px = rng.uniform(40, 400) * np.exp(np.cumsum(r - r.mean() + 0.0003))
    mcap = px * np.exp(rng.normal(3, 1.8)) / 10
    prices.append(pd.DataFrame({
        'co_code': c, 'company_name': n, 'co_stkdate': dstr[start:end],
        'bse_closing_price': px.round(2), 'bse_returns': (1 + r).round(6),
        'bse_traded_val': 1.0, 'bse_no_of_trans': 100, 'bse_market_cap': mcap.round(4),
        'nse_closing_price': px.round(2), 'nse_returns': (1 + r).round(6),
        'nse_traded_val': 1.0, 'nse_no_of_trans': 100, 'nse_market_cap': mcap.round(4)}))
    listing.append([c, n, dstr[start], dstr[end - 1] if delisted[i] else 'NA',
                    dstr[start], dstr[end - 1] if delisted[i] else 'NA'])
    base = np.median(mcap)
    for y in range(2000, 2025):
        assets = base * rng.uniform(0.8, 2.5)
        sales = assets * rng.uniform(0.5, 1.5)
        fund.append([c, n, f'{y}0331', 12, 'Synthetic', round(sales * .15, 2), round(rng.normal(12, 8), 2),
                     round(assets * .1, 2), round(assets * rng.uniform(.05, .6), 2)])
        nm.append([c, n, f'{y}0331', 12, 'Synthetic', round(sales, 2), round(sales * .45, 2),
                   round(sales * .02, 2), round(sales * .08, 2), round(sales * .05, 2), round(assets, 2)])

write(pd.concat(prices), 'sharepricedata.txt')
write(pd.DataFrame(listing, columns=['co_code', 'company_name', 'nse_first_traded_date', 'nse_delist_date',
                                     'bse_first_traded_date', 'bse_delist_date']), 'nsebsedelistingdates.txt')
write(pd.DataFrame(fund, columns=['sa_finance1_cocode', 'sa_company_name', 'sa_finance1_year', 'sa_ann_rep_months',
                                  'sa_fs_format', 'sa_pbdita', 'sa_pat_net_of_pe_pc_avg_networth',
                                  'sa_total_capital', 'sa_resv']), 'fundamentalsdata.txt')
write(pd.DataFrame(nm, columns=['sa_finance1_cocode', 'sa_company_name', 'sa_finance1_year', 'sa_ann_rep_months',
                                'sa_fs_format', 'sa_industrial_sales', 'sa_rawmat_stores_spares', 'sa_packaging',
                                'sa_purchase_fg', 'sa_power_fuel_water_charges', 'sa_total_assets']),
      'novymarxfundamentalsdata.txt')
write(pd.DataFrame({'co_code': codes, 'company_name': names, 'co_industry_type': np.where(financial, 2, 1)}),
      'Industrytype_1_for_nonfinancials.txt')
sector = [f'0101{(i % 4) + 1:04d}00000000' for i in range(N_FIRMS)]
write(pd.DataFrame({'co_code': codes, 'company_name': names, 'co_industry_gp_code': sector,
                    'co_industry_name': [f'Synthetic sector {(i % 4) + 1}' for i in range(N_FIRMS)],
                    'co_nic_code': 'NA', 'nic_prod_code': 'NA', 'nic_name': 'NA'}), 'industrydata.txt')
months = pd.period_range('2000-01', '2025-02', freq='M').astype(str)
pd.DataFrame({'Date': months, 'RF': np.round(0.5 + 0.1 * np.sin(np.arange(len(months)) / 20), 4)}).to_csv(
    os.path.join(OUT, 'Riskfreemonthly.csv'), index=False)
print(f'Synthetic files written to {OUT}')
