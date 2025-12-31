# Stage 1 Data Fetching (SEC + Prices)

This folder contains a single script: `stage1_fetch.py`.

## What it downloads
- SEC ticker->CIK mapping: `raw/sec/company_tickers.json`
- SEC submissions JSON per company: `raw/sec/submissions/CIK##########.json`
- SEC company facts JSON per company: `raw/sec/companyfacts/CIK##########.json`
- (Optional) recent filings' primary documents (10-Q/10-K): `raw/sec/filings/...`
- Daily price CSV from Stooq: `raw/prices/stooq/<TICKER>.csv`

It also writes:
- `derived/company_index.csv` (a handy manifest)
- `derived/fetch_report.json` (full fetch report)

## Run
### 1) Set SEC user agent (recommended)
Linux/macOS:
```bash
export SEC_USER_AGENT="YourName your_email@example.com"
```

Windows PowerShell:
```powershell
setx SEC_USER_AGENT "YourName your_email@example.com"
```

### 2) Run script
```bash
python stage1_fetch.py --tickers AAPL MSFT NVDA --out data
```

Optional: download filings:
```bash
python stage1_fetch.py --tickers AAPL --out data --download-filings --forms 10-Q 10-K --max-filings 8
```

If you want to refresh everything:
```bash
python stage1_fetch.py --tickers AAPL --out data --refresh
```

## Notes
- The script is designed to **not crash**: any per-ticker errors are recorded in the manifest files.
- Default rate limit is 5 requests/second (polite). You can change it with `--requests-per-second`.
