# V11 — forward-testing lab (paper only)

**Do not run another optimization on the already inspected three-year history.** This package starts a prospective experiment, with frozen policies, independent virtual portfolios and append-only predictions. It has no exchange account credentials, private exchange endpoints or order submission. It does not import V3 positions. All returns remain hypothetical, not investment recommendations. The user must review exchange market-data terms before starting non-commercial research. Live data access must be permitted for your location and host; do not bypass restrictions.

## Start on Railway (recommended for uninterrupted observation)

1. Extract this folder. Create a NEW **private** GitHub repository (e.g. `trading-v11-lab`) and upload the contents, including `Dockerfile`, `railway.toml`, `lab.py`, `v8.py`, `v9.py`, `v10.py`, `requirements.txt` and the complete `seed/` folder. Do not upload `.env`, passwords, or local state. The repository root should contain the Dockerfile. Use Git or upload subfolders intact; do not upload the ZIP itself.
2. In Railway, create a NEW service from that GitHub repository; keep V3 separate until the new service is verified. Hosting can incur charges; review your plan and set usage alerts.
3. Attach one persistent volume at `/data` (Railway project canvas → attach volume). Keep exactly one replica and disable any sleep/serverless setting. The service refuses to run on Railway without the configured mount.
4. Under service Variables set `DASHBOARD_PASSWORD` to a new unique password (12+ characters), `LAB_DATA_DIR` to `/data`, and `ACCEPT_RESEARCH_TERMS` to `yes` **only after reviewing and accepting the applicable Coinbase/Binance data terms**. Railway supplies `PORT` automatically.
5. Deploy. The Dockerfile is detected automatically. Generate a public HTTPS domain in Settings → Networking. Open it; username `viewer`, password from your variable. Do not expose the password in screenshots. `/health` confirms process readiness, not data freshness. Inspect authenticated dashboard and logs for actual quotes and data errors.
6. Confirm dashboard shows fresh quotes, three completed-candle feeds, derivative feed status, and 8 portfolios. If the Binance API returns 403/451 or is unavailable on the host, do not bypass restrictions: derivative models pause, and price-only control can continue if spot inputs are complete. A permitted region or licensed data source may be needed. No promises about API access. Wait until the first observed UTC midnight decision window to see model forecasts; the dashboard records no past trades. Use the same volume on redeploy. A new volume starts a new experiment.

## Windows (optional)

`01_install_and_test.bat` creates a venv, installs dependencies and runs the tests. Python 3.13 recommended. For local forward operation set a strong `DASHBOARD_PASSWORD` in Windows environment variables (not in the source files), run `02_local_forward.bat`, accept terms only if applicable, then `03_open_dashboard.bat`. Local service only binds 127.0.0.1; Railway uses HTTPS at its edge. Local state is in `local_state/`. Closing the process stops observation. Do not use a local DB and cloud DB as one experiment. The tests use isolated temporary databases, not live state. The Docker build and Windows launchers have not been executed in this environment.

## Frozen experimental design

- V9 funding + OI dynamic, V10 delayed regime dynamic (26h lag and calibration shrinkage), price-only dynamic control. Each starts with $1,000 divided into equal BTC, ETH, SOL sleeves; 20% of each sleeve maximum initial allocation per entry. Three additional $1,000 books repeat the exact same signals with doubled modeled fee/slippage. Cash and a static 20% crypto basket are separate benchmarks. No leverage. These eight portfolios are not pooled money.
- 72-hour prediction horizon, 305-day training and 60-day calibration, fixed 45-day retraining anchors. Model text/hash, fitting times, training rows and calibration rows persist in SQLite. Models are fitted at the first qualifying daily observation per anchor; if insufficient training data, no forecast for that model until sufficient past data is available. Model weights stay frozen once fitted. Historical feature computation starts 425 days before the anchor. Training labels end strictly before the next block. Calibration slope must be positive for entry, net predicted return must exceed 0.25% cushion. No intraday stops; daily review, intended 24–168h hold, maximum-hold enforcement at the first fresh quote even after outage. No same-day reentry following daily exit. These are engineering choices, not validated investment rules.
- Forecast timestamp is actual observation time, never a past candle. New entries only in the first 30 minutes after UTC midnight, at fresh observed Coinbase bid/ask plus modeled slippage; missing the window means missing the day. The 72h realized forecast target is the observed midpoint at the first poll within 30 minutes after its maturity (else unscored). It differs slightly from the historical open-to-open label. Market prices are polled every five minutes after the preceding cycle completes; intrapoll extremes are not captured. Transaction cost assumptions: 0.25% fee plus 0.10% slippage per side in addition to observed spread. Double-cost portfolios double fees and slippage, not spread. No fills on stale/incomplete quotes. No fake/backdated trades. Static benchmark is purchased only at first fresh quotes and held.
- Price history is seeded with user-supplied 78,840 bars and verified schema; missing candles are retried, with complete 15-minute recovery where available. Unrecoverable gaps stop new model forecasts rather than inventing prices. Funding and OI seed comes from the user's previously downloaded archive; future data uses public Binance funding rate history and hourly OI statistics, taking the daily 22:00 UTC observation. Archive vs REST OI sampling and historical publication assumptions may differ. New records have actual retrieval timestamps and are never used before observation. OI history is limited to about 30 days; old unrecoverable gaps remain missing. Derivative timestamp lag and age limits match V9/V10, not verified historical publication timing. Price-only control remains available if derivative API fails.
- SQLite WAL + full synchronous mode, transactional decisions/accounts/trade log, idempotent daily decision key, single worker lock, explicit code fingerprint. A code fingerprint change refuses to reuse the existing DB. Do not edit the database or code mid-experiment. To change model policy, use a new version/database. Health endpoint is readiness only; dashboard shows freshness separately. Back up the volume/database with SQLite's backup API or Railway backup procedure, not a raw copy of only the main file during writes.
- Dashboard has virtual balances, observed drawdown, costs, closed trades, scored forecasts, correlation, MAE, positions, recent reasons, fit audit and data coverage; authenticated exports of all predictions, outcomes, fills, and equity marks. Open positions are marked at estimated liquidation value. The dashboard refreshes every minute. No backtest performance is presented as forward returns.

## Review protocol (do not tune on early results)

Minimum first review after 90 calendar days of prospective collection **and adequate observation coverage**. 90 days is a milestone, not proof; sparse trades may require much longer. Compare every predeclared variant against cash and the static basket; report net and double-cost returns, closed trades, drawdown, missing decision days and forecast accuracy (correlation and MAE). Do not choose a model merely because it has the highest observed return; multiple models, correlated assets and overlapping forecasts reduce independence. Investigate profitability concentration and uncertainty before any changes. Continue paper-only; no automatic promotion. If all models fail, keep that finding rather than search for a positive number. No claim of future profitability.

## Data provenance and sources

The seed is the user-supplied price and derivative CSVs from V9/V10. SHA-256 hashes are recorded at initialization and shown through the status JSON; no synthetic historical prices added. Data dates are historical. The live APIs were not reachable from the build environment (DNS unavailable); the offline tests verify behavior using seed and mock responses, not provider connectivity or deployment. Review current terms and API documentation:
- https://docs.cdp.coinbase.com/exchange/reference/exchangerestapi_getproductcandles
- https://docs.cdp.coinbase.com/exchange/reference/exchangerestapi_getproductticker
- https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Get-Funding-Rate-History
- https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Open-Interest-Statistics
- https://github.com/binance/binance-public-data
- https://docs.railway.com/volumes

## Files

- `lab.py` — forward service and dashboard.
- `v8.py`, `v9.py`, `v10.py` — research model/feature helpers reused from the prior releases; not separately run in this package.
- `seed/` — all nine historical input CSVs, not live state.
- `test_lab.py`, `validation.txt` — offline verification.
- `Dockerfile`, `railway.toml` — cloud deployment.
- `01_install_and_test.bat`, `02_local_forward.bat`, `03_open_dashboard.bat` — optional local operation.
