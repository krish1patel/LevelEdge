# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

LevelEdge has three parts, all in one dashboard:

- **Portfolio (default view):** a paper-traded book, 70% 60/40 (SPY/IEF) + 30% trend sleeve over 11 ETFs, rebalanced weekly in an Alpaca **paper** account (`leveledge.live`, `leveledge.broker`, `scripts/paper_trade.py`, `.github/workflows/paper_trade.yml`). No margin and whole shares only, because the user copies the trades by hand in a real Fidelity account (`scripts/mirror_ticket.py` plans their orders from a Fidelity positions export).
- **Forecaster:** a **calibrated probability that a stock or crypto price closes above a level K at a target time T**, plus the full forecast distribution (`leveledge` v2 forecaster; live forward test via `scripts/forwardtest.py` → Supabase `forwardtest_logs`).
- **Research:** the evidence log (`/api/research`, built from `benchmarks/results/*`).

`app/api.py` + `web/` serve the JSON API and the React/Vite dashboard from one container (port 7860, HuggingFace Space).

### Evidence that shaped the product (don't re-litigate without new data)

- LevelEdge's probabilities **do not beat Kalshi's prices** after fees: taker (15–60 min, `kalshi_edge.py`), market-making (`kalshi_maker.py`) and morning-to-4 PM over 2024–2026 (`kalshi_horizon.py`) all failed. Don't build trading UI on Kalshi edge.
- The trend sleeve beats random pickers but not 60/40 on Sharpe; its value is smaller drawdowns (`etf_trend.py`).
- Leveraged ETFs are the only cheap leverage in a cash account (`aggressive_research.py`, `aggressive_longrun.py`): held without a sell rule, 2x/3x funds lost 91-100% in past crashes; with the 200-day-average rule they survived but with -59% (2x S&P) to -90% (3x Nasdaq-100) worst falls. The Nasdaq-100's 2007-2026 run flatters any QQQ choice; judge on the 1985+ record.
- News sentiment fails (`news_sentiment.py`): the FRBSF Daily News Sentiment Index timed the S&P 500 well before 2020 and badly after (Sharpe 0.71 vs 0.48, then 0.22 vs 0.65); trust score C. Don't build a news-driven trading feature on it.
- Every strategy carries a trust score (`docs/trust-score.md`); a new strategy should be added to `integrity.STRATEGIES` and graded before it's proposed.
- Buying the dip fails (`dip_research.py`): after a 20% monthly fall an S&P 500 member beat the average member bought the same day only 49% of the time over the next 3 months (P(up) 63% vs 74%); no dip rule on stocks or ETFs passed both periods. A broader 36-ETF trend sleeve did not beat the 11-ETF one.
- Leverage loses at retail margin rates. At Fidelity's ~11.6% (T-bill + ~7.5%, Nov 2026) the 1.5x book earned 6.6%/yr with a -37% worst fall vs 7.3% and -24% unlevered (2007-2026); the T-bill + 2% assumption had made 1.5x look like 9.0%. The book is unlevered (`core6040_trend30_cash_v3`, from 2026-11-16).
- An 80-variant search failed its 2020+ holdout with reversed rankings (`etf_research.py`). The traded book uses the original pre-declared rules. Adding variants means re-running the holdout protocol, not picking a winner.
- LevelEdge's `VolScaler` ties EWMA on daily ETF vol; EWMA is used in the portfolio.
- Volatility (move size) is forecastable; the timing of falls is not. HMM, jump models, VIX, turbulence and absorption ratio all fail to predict 5% monthly drops out of sample (`regime_research.py`). Puts and collars on the core cost more than they protect (`put_hedge_research.py`). Only the 12-month trend filter on the core passed its pre-declared test (`hedge_research.py`); it is not adopted until the user decides.

## Setup

```bash
uv venv -p 3.13 .venv && uv pip install -p .venv -r requirements.txt && uv pip install -p .venv -e ".[web,dev]"
cd web && npm ci && npm run build      # frontend → web/dist
```

`.env` (optional): `SUPABASE_URL`, `SUPABASE_KEY` (track record and forward-test logging), `POLYGON_API_KEY`, `ALPACA_API_KEY_ID` + `ALPACA_API_SECRET_KEY` (or `ALPACA_API_KEY` + `ALPACA_SECRET_KEY`; paper keys: live paper account on the Portfolio tab and the paper-trading job).
Set `LEVELEDGE_DISABLE_LOGGING=1` to stop `Predictor.predict_xgb()` writing to Supabase (tests and benchmarks set this).

## Running things

```bash
.venv/bin/uvicorn app.api:app --reload --port 7860   # API + built dashboard at http://127.0.0.1:7860
cd web && npm run dev                               # hot-reload UI at :5173, proxies /api to :7860
.venv/bin/python -m pytest -q tests                 # offline tests (synthetic data, no network)
.venv/bin/python benchmarks/compare.py              # v1-vs-v2 out-of-sample benchmark (~8 min, network)
python scripts/forwardtest.py                       # live forward test (needs Supabase); --ledger-out F also writes ledger records
python src/leveledge/ledger.py verify <path|URL> --check-tsa   # verify the public forecast ledger (stdlib only)
python scripts/paper_trade.py --force               # paper rebalance plan (dry run; add --execute to submit)
python scripts/mirror_ticket.py --positions <Fidelity positions CSV>   # whole-share orders to copy the book in Fidelity
.venv/bin/python benchmarks/paper_portfolio.py      # backtest of the traded book -> results/paper_portfolio (dashboard data)
.venv/bin/python benchmarks/etf_research.py         # 80-variant search with 2020+ holdout
.venv/bin/python benchmarks/kalshi_edge.py          # model vs Kalshi prices (network; caches in benchmarks/cache/)
```

## Architecture (v2)

```python
from leveledge import forecast
m = forecast("SPY", target_datetime, "15m", as_of=None)   # one fit serves every level (cached)
m.prob_above([600, 605, 610])   # monotone in level by construction
m.quantiles(); m.curve(); m.fan(); m.level_backtest(605); m.interval_coverage()
```

| Module | Responsibility |
|---|---|
| `sessions.py` | Bar end times, NYSE sessions (early closes included), dropping the in-progress bar, `compute_horizon()` → exact bars to the target and the bar close it resolves on |
| `data.py` | yfinance fetch within per-interval history limits; `clean_bars()` (regular session only, completed bars only) applied to every source |
| `features.py` | Stationary features only (returns, ratios, vol units). Never feed raw price levels. `tests/test_features.py` enforces no look-ahead and scale invariance |
| `model.py` | `LevelForecaster`: `VolScaler` (diurnal profile + mean-reverting variance, fitted by likelihood) → z-scores → `EmpiricalBaseline` (kernel survival function + Student-t tail) → XGBoost boosted from the baseline margin with a monotone constraint on the level → non-negative, intercept-free stacker → **held-out-fold gate** (classifier weight 0 unless it beats the baseline on the last fold) |
| `predictor.py` | `forecast()` with an LRU cache; `Predictor` = backward-compatible one-level API used by the scripts |
| `portfolio.py` | ETF data, momentum signals, vol-targeted sizing, daily backtest with next-open fills and costs, metrics, block-bootstrap Sharpe CIs, deflated Sharpe |
| `live.py` | The traded book (`STRATEGY_ID = core6040_trend30_cash_v3`), weekly rebalance day on the NYSE calendar, partial-daily-bar guard, `current_targets()` |
| `broker.py` | Alpaca client locked to paper; `plan_orders()` never borrows and skips drift under the band |
| `kalshi.py` / `edge.py` | Kalshi public market data (live and archived candles); after-fee edge and joint event-level Kelly sizing |
| `regime.py` | GJR-GARCH-t with filtered historical simulation, HAR, two-state HMM, statistical jump model, turbulence, absorption ratio, CRPS (numpy/scipy only) |
| `safety.py` | Pre-trade checks run by `scripts/paper_trade.py` before any order (account, data freshness, plausible moves, price cross-check, order sizes, gross, no borrowing, duplicate runs) |
| `mirror.py` | Fidelity positions CSV parser and the whole-share, no-margin ticket for copying the book in a real account |
| `ledger.py` | Verifiable forecast ledger (stdlib only): hash-chained records, RFC 3161 anchors on the head, idempotent `reconcile()` that appends scores, `verify()` that recomputes everything. Operated by `scripts/ledger.py` and `scripts/ledger_push.sh` on the public `ledger` branch |
| `integrity.py` | The research-integrity engine: strategy registry, `plan()` into independent tasks (base, grid, shuffle), `run_task()`, `aggregate()` into eight checks and a 0-100 trust score. Run by `scripts/integrity.py` locally or on the scan workers via SQS |
| `news.py` | The FRBSF Daily News Sentiment Index, lagged 8 days for publication, and the signals tested from it |
| `mood.py` | "Real move or noise?": the S&P 500's latest 3%+ move judged by size (vs pre-move EWMA volatility, historical frequency), breadth (the 100 scan names), fear (VIX percentile) and news tone (FRBSF index shift ≥ 0.5 normal months); live headlines scored by VADER + `FINANCE_LEXICON` shown but not counted. Descriptive only: never present it as a timing signal |
| `scan.py` | The daily market scan: the universe (100 tickers), `analyze()` (one-week forecast plus trend, volatility and drawdown context), plain-English `insights()`, `notable()` ranking. Run on AWS by `app/worker.py` (EventBridge Scheduler → SQS → Lambda → DynamoDB, `deploy/aws/scan.sh`) or locally by `scripts/market_scan.py` |
| `outlook.py` | Live S&P 500 outlook for `/api/outlook`: average of VIX, HAR and GJR distributions; 1-day to 3-month fan, odds, the book's range via its beta |

Validation: expanding walk-forward, last 60% of rows in 6 folds, purge `h` bars plus embargo `h` bars. Metrics: log loss, Brier, AUC, reliability, 80%-range coverage, per-level Brier skill vs climatology.

Model decisions are evidence-backed by `benchmarks/compare.py` (results in `benchmarks/results/summary.json`; the pre-gate run is archived in `benchmarks/results/run1_ungated/`). Don't add model complexity without re-running it. Report Brier differences with the day-block bootstrap CI it prints.

## Invariants (don't break)

- Never use `scale_pos_weight` or class reweighting: it destroys calibration (v1's main defect).
- Never fit anything (vol profile, baseline, stacker) on rows that overlap a test fold's labels.
- The stacker has no intercept (an intercept learns the CV window's drift).
- P(above) must be non-increasing in the level.
- Times are US/Eastern; bars are indexed by start time; stocks use regular-session bars only.
- Paper trading only: never remove the `LEVELEDGE_ALLOW_LIVE_TRADING` guard or let `plan_orders` spend more than cash plus sale proceeds.
- The user mirrors every paper trade in a real Fidelity account: keep `MAX_GROSS = 1.0`, `WHOLE_SHARES = True` and the `no_borrowing` check, and price any backtest that borrows at a retail margin rate, not T-bill + 2%.
- The `ledger` branch is append-only: never force-push, rewrite or delete it, and never change `canonical()`, `record_hash()` or the record fields (that breaks every existing hash). Validate forecasts with `check_forecast()` before appending; a bad record can never be removed. Scores are appended by `reconcile()`, never edited.
- Never bypass or loosen `leveledge.safety.pretrade_checks` to get a run through; a halted run is the system working. The forward log (`forward-log` branch) is append-only: never rewrite or delete its history.
- The traded book's rules are pre-declared; changing them needs `paper_portfolio.py` and the holdout protocol re-run, and a new `STRATEGY_ID`.
- Stock forecasts are not compared with markets before 09:45 ET (the model has no bar from the session yet).
- Forward-test rows carry `model_type` (`leveledge_v2_stacked`, v1 rows are `xgboost_classifier`) so the dashboard can compare versions.

## Frontend

`web/src/`: `App.tsx` (shell with Portfolio / Forecaster / Research sections; hash routes `#research`, `#forecast`, `#diagnostics`, `#track`, default portfolio; `?ticker=` links open the forecaster), `components/Portfolio.tsx`, `Outlook.tsx`, `Research.tsx`, `FanChart.tsx` (signature chart, x-axis in trading bars), `LevelsPanel`, `TrustPanel`, `Diagnostics`, `TrackRecord`, `LedgerCard`, `XYChart`. Hand-built SVG with d3-scale/d3-shape. Tokens live in `styles.css`. Design context: `PRODUCT.md`, `DESIGN.md`, `.impeccable/surfaces/`.

## Deployment

Public dashboard: https://leveledge.vercel.app (Vercel project `leveledge`, account shlok-p07) with the API on AWS Lambda `leveledge-api` (us-east-1, arm64 image in ECR, Function URL; `web/vercel.json` rewrites `/api/*` to it). Redeploy: `bash deploy/aws/deploy.sh` then `cd web && vercel deploy --prod`. Keep the cost guards (reserved concurrency 5, ECR keeps 2 images, 7-day logs) and keep `deploy/aws/requirements-lambda.txt` to what the API imports. A $10/month budget `leveledge-10usd` emails the user; `bash deploy/aws/pause.sh` stops the API (reserved concurrency 0). The market scan runs on AWS (`leveledge-scan` Lambda, SQS with a dead-letter queue, DynamoDB with 120-day expiry, EventBridge Scheduler at 5:45 PM ET); keep its concurrency cap (5) and keep writes conditional so retries stay idempotent. The dashboard is always dark (`data-theme="dark"`; no theme toggle). The user is on free student credits: never add always-on resources (EC2, NAT gateways, RDS, provisioned App Runner) without asking.

`Dockerfile` (multi-stage: Node builds `web/dist`, Python serves it). `.github/workflows/sync_to_hf.yml` pushes `main` to the HuggingFace Space, so **every push to main deploys**. Add `SUPABASE_URL` and `SUPABASE_KEY` as Space secrets for the track record.

## Repository layout and docs

Every folder has a README; the guides are in `docs/` (architecture, forecaster, portfolio, forecast-ledger, deployment, operations) and the research log is `benchmarks/README.md`. Keep them current: a new study gets a row in `benchmarks/README.md`, a new script a row in `scripts/README.md`, a new workflow a row in `.github/workflows/README.md` and `docs/operations.md`. Docs follow Google developer-docs style (task headings, second person, present tense, runnable code).

The root `README.md` has no YAML header: `scripts/sync_space.sh` prepends `deploy/huggingface/space_header.yml` when syncing to the HuggingFace Space.

## Legacy

`legacy/` holds the v1-era Streamlit apps, CLI and testing scripts (`legacy/examples/`), the QQQ/ETH/SOL backtests (`legacy/backtests/`) and a one-off Supabase fix (`legacy/maintenance/`). Nothing in production imports it; most of it still runs on the compatible `Predictor` API. `benchmarks/legacy_v1.py` is a frozen copy of v1, used only by `benchmarks/compare.py`, and stays in `benchmarks/`.
