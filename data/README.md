# Data

## Firm-level data (not included)

Download these from [CMIE Prowess dx](https://prowessdx.cmie.com/), using the **March 2025 vintage**, and save them in `data/raw/`. Git ignores that folder. Never commit Prowess data.

| Save as | Contents | Field definitions |
|---|---|---|
| `sharepricedata.txt` | Daily prices, returns and market cap (NSE and BSE) | [`sharepricemap.txt`](sharepricemap.txt) |
| `fundamentalsdata.txt` | Annual capital and reserves | [`fundamentalsmap.txt`](fundamentalsmap.txt) |
| `novymarxfundamentalsdata.txt` | Annual sales, costs and total assets | [`novymarxfundamentalsmap.txt`](novymarxfundamentalsmap.txt) |
| `nsebsedelistingdates.txt` | First trading and delisting dates | [`nsebsedelistingdatesmap.txt`](nsebsedelistingdatesmap.txt) |
| `Industrytype_1_for_nonfinancials.txt` | Industry type (1 = non-financial) | [`industrytypemap.txt`](industrytypemap.txt) |
| `industrydata.txt` | Industry codes, for the industry-neutrality test | [`Industrymap.txt`](Industrymap.txt) |

**Format:** pipe-delimited text, field names in the first row, dates as `YYYYMMDD`, missing values as `NA`. Each definition file lists `field|description|unit`.

**Returns:** Prowess reports gross returns (1 + *r*), which the code converts to net returns. BSE values are used when available, and NSE values otherwise.

## Risk-free rate (included)

`Riskfreemonthly.csv` has the monthly risk-free rate in percent. It is taken unchanged from the `RF` column of the Indian Fama-French and momentum factor library at IIM Ahmedabad:

> Agarwalla, S. K., Jacob, J., and Varma, J. R. (2013). *Four factor model in Indian equities market.* Working Paper 2013-09-05, Indian Institute of Management, Ahmedabad. https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/
