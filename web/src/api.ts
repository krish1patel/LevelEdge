export interface Backtest {
  brier_skill: number | null;
  base_rate: number;
  blend_brier: number;
  climatology_brier: number;
  baseline_brier: number;
  n: number;
}

export interface LevelRow {
  input: string;
  level: number;
  move_pct: number;
  p_above: number;
  p_below: number;
  p_baseline: number;
  p_model: number;
  k_sigma: number;
  backtest: Backtest | null;
}

export interface Score {
  log_loss: number;
  brier: number;
  auc: number | null;
  n: number;
}

export interface ForecastResponse {
  meta: {
    ticker: string;
    interval: string;
    spot: number;
    anchor_time: string;
    effective_target: string;
    requested_target: string;
    horizon_bars: number;
    sessions_crossed: number;
    sigma_pct: number;
    is_backtest: boolean;
    as_of: string;
    is_crypto: boolean;
    elapsed_s: number;
  };
  levels: LevelRow[];
  events: { kind: string; date: string }[];
  quantiles: Record<string, number>;
  history: { t: string; o: number; h: number; l: number; c: number }[];
  fan: { time: string; step: number; q10: number; q25: number; q50: number; q75: number; q90: number }[];
  curve: { level: number; p_above: number; p_baseline: number }[];
  trust: { verdict: "model_adds_skill" | "baseline" | "unvalidated"; detail: string; coverage80: number | null; xgb_weight: number; baseline_weight: number };
  diagnostics: {
    metrics: Record<string, Score>;
    regime_metrics: Record<string, Record<string, Score>>;
    weights: { xgb: number; baseline: number; intercept: number };
    vol_half_life_bars: number | null;
    vol_inflation: number;
    rows: number;
    history_start: string;
    history_end: string;
    reliability: { forecast: number; observed: number; n: number }[];
    importance: { name: string; share: number }[];
  };
}

export interface ForecastRequest {
  ticker: string;
  target: string;
  interval: string;
  levels: string[];
  as_of?: string | null;
}

export class ApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Can't reach the LevelEdge server. Check your connection and try again.");
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof body?.detail === "string" ? body.detail
      : Array.isArray(body?.detail) ? "Some inputs are invalid. Check the ticker, target and levels." : `Request failed (${res.status}).`;
    throw new ApiError(detail);
  }
  return body as T;
}

export const getForecast = (req: ForecastRequest, signal?: AbortSignal) =>
  call<ForecastResponse>("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal,
  });

export interface TrackModel {
  n: number;
  brier: number;
  log_loss: number;
  brier_skill_vs_base_rate: number;
  ece: number;
  base_rate: number;
  reliability: { forecast: number; observed: number; n: number }[];
}

export type TrackRecord =
  | { status: "not_configured" | "error" | "empty"; message: string }
  | {
      status: "ok";
      rows: number;
      first: string;
      last: string;
      days: number;
      by_model: Record<string, TrackModel>;
      daily: { model_type: string; day: string; brier: number; n: number }[];
      by_interval: ({ model_type: string; interval: string } & Omit<TrackModel, "reliability">)[];
    };

export const getTrackRecord = (days: number) => call<TrackRecord>(`/api/track-record?days=${days}`);

export type Benchmark =
  | { status: "missing"; message: string }
  | {
      status: "ok";
      forecasts: number;
      days: [string, string];
      overall: Record<string, { log_loss: number; brier: number; auc: number; ece: number; brier_skill_vs_v1: number }>;
      [k: string]: unknown;
    };

export const getBenchmark = () => call<Benchmark>("/api/benchmark");

// ---------------------------------------------------------------------------
// paper portfolio
// ---------------------------------------------------------------------------
export interface PerfMetrics {
  start: string;
  end: string;
  years: number;
  cagr: number;
  vol: number;
  sharpe: number;
  sortino: number | null;
  max_drawdown: number;
  calmar: number | null;
  worst_month: number;
  pct_positive_months: number;
  total_return: number;
  turnover_per_year?: number;
}

export type SeriesKey = "book" | "sixty_forty" | "spy_buy_hold" | "trend_sleeve_alone";
export interface DiffCI { diff: number; ci95: [number, number] }

export interface PortfolioBacktest {
  strategy: string;
  period: [string, string];
  labels: Record<SeriesKey, string>;
  cost_bps: number;
  metrics: Record<SeriesKey, PerfMetrics>;
  dev: Record<SeriesKey, PerfMetrics>;
  holdout: Record<SeriesKey, PerfMetrics>;
  sharpe_vs_sixty_forty: { full: DiffCI; holdout: DiffCI };
  random_sleeve: { sims: number; p_long: number; sharpe_p5_median_p95: [number, number, number]; max_dd_median: number; p_value_book_sharpe: number };
  crisis_windows: ({ label: string; start: string; end: string } & Record<SeriesKey, number>)[];
  equity_weekly: ({ date: string } & Record<SeriesKey, number>)[];
  drawdown_weekly: ({ date: string } & Record<SeriesKey, number>)[];
}

export interface TargetAsset {
  symbol: string;
  name: string;
  weight: number;
  core_weight: number;
  trend_weight: number;
  trend_on: boolean;
  return_12m: number;
  vol_annual: number;
  last_close: number;
  flip_price: number;   // price where the trend signal flips at the latest close
  flip_move: number;    // move from the last close needed to reach it
}

export interface Targets {
  strategy: string;
  as_of_close: string;
  rebalance_today: boolean;
  next_rebalance: string;
  weights: Record<string, number>;
  cash_weight: number;
  gross: number;
  leverage: number;
  assets: TargetAsset[];
  sleeve_gross: number;
}

export type LivePaper =
  | { status: "not_configured" | "error"; message: string }
  | {
      status: "ok";
      paper: boolean;
      account: { equity: number; cash: number; last_equity: number };
      positions: { symbol: string; qty: number; market_value: number; unrealized_pl: number; weight: number }[];
      orders: { symbol: string; side: string; status: string; notional: number | null; qty: number | null;
                filled_avg_price: number | null; submitted_at: string; filled_at: string | null }[];
      curve: { date: string; book: number; spy_buy_hold: number | null; sixty_forty: number | null }[];
    };

export interface PortfolioResponse {
  strategy: string;
  design: { core: Record<string, number>; core_share: number; trend_share: number };
  targets: Targets | null;
  targets_status: string;
  backtest: PortfolioBacktest | null;
  live: LivePaper;
}

export const getPortfolio = () => call<PortfolioResponse>("/api/portfolio");

// ---------------------------------------------------------------------------
// research log
// ---------------------------------------------------------------------------
export interface Cal { n: number; brier: number; log_loss: number; ece: number }
export interface TradeStats {
  trades: number;
  avg_pnl_cents?: number;
  avg_pnl_cents_ci95?: [number, number];
  random_picker?: { p_value_strategy_beats_random: number };
}

export interface ResearchResponse {
  forecaster?: { forecasts: number; overall: Record<string, { brier: number; log_loss: number }>;
    brier_diff_v2_minus_v1?: { point: number; ci95: [number, number] } };
  kalshi_taker?: { rows: number; events: number; period: [string, string];
    liquid: { rows: number; calibration: Record<string, Cal>; brier_v2_minus_market: DiffCI; primary: TradeStats } };
  kalshi_maker?: { variants: number; rows: number;
    results: { variant: string; model_avg_pnl_cents: number; model_ci95: [number, number]; model_fills: number; mid_avg_pnl_cents: number }[] };
  kalshi_horizon?: { rows: number; events: number; period: [string, string];
    liquid: { calibration: Record<string, Cal>; brier_v2_minus_market: DiffCI; primary: TradeStats } };
  etf_trend?: { period: [string, string]; metrics: Record<string, PerfMetrics>; vol_engine: { ewma: number; leveledge: number };
    random_picker: { sims: number; sharpe_mean: number; p_value_strategy_sharpe: number } };
  etf_search?: { period: { dev: [string, string]; holdout: [string, string] }; trials: number; selected: string;
    deflated_sharpe_dev: { sharpe_annual: number; expected_max_sharpe_of_noise_annual: number; deflated_sharpe_prob: number };
    dev: Record<string, PerfMetrics>; holdout: Record<string, PerfMetrics>;
    holdout_sharpe_vs: Record<string, DiffCI>;
    rank_stability: { spearman_dev_vs_holdout: number; top10_dev_holdout_ranks: number[] } };
  etf_search_points?: { variant: string; dev: number; hold: number }[];
  return_models?: {
    main: ModelStudy; fresh: ModelStudy | null;
    reward_vs_levered_sixty_forty?: { vol: number; auto_reward: PerfMetrics; sixty_forty_levered: PerfMetrics };
  };
  construction?: { selected: string; dev: Record<string, PerfMetrics>; holdout: Record<string, PerfMetrics>;
    holdout_sharpe_vs: Record<string, DiffCI>;
    frontier: { family: string; knob: number; cagr: number; vol: number; sharpe: number; max_drawdown: number; worst_year: number }[] };
  reward?: { selected: string; dd_limit: number; holdout: Record<string, PerfMetrics>; full: Record<string, PerfMetrics> };
  stock_factors?: { period: [string, string]; coverage: { share_2006: number; share_2019: number; share_2025: number };
    dev_vs_ew: Record<string, { excess_cagr: number; info_ratio: number; ir_ci95: [number, number] }>;
    holdout_vs_ew: Record<string, { excess_cagr: number; info_ratio: number; ir_ci95: [number, number] }>;
    dev: Record<string, PerfMetrics>; holdout: Record<string, PerfMetrics> };
  literature?: { period: [string, string]; selected: string; full: Record<string, PerfMetrics>; dev: Record<string, PerfMetrics>;
    holdout: Record<string, PerfMetrics>; holdout_vs_current_book: DiffCI;
    deflated: { deflated_sharpe_prob: number; trials: number };
    per_day_bp: Record<string, number>;
    bands: Record<string, { cagr: number; turnover_per_year: number; cost_drag_bp_per_year: number; orders_per_year: number; tracking_error_vs_full: number }>;
    band_selected: string };
}

export interface ModelStudy {
  forecast: Record<string, { oos_r2: number; ic_mean: number }>;
  metrics: Record<string, PerfMetrics>;
  sharpe_vs_rule: Record<string, DiffCI>;
}

export interface Brief { cagr: number; sharpe: number; max_drawdown: number; vol: number }
export interface ResearchExtra {
  hedge?: { adopted: string[]; variants: Record<string, Record<"full" | "dev" | "holdout", Brief>> };
  put_hedge?: { variants: Record<string, { full: Brief; premium: number | null }> };
  regime?: { range_holdout: Record<string, { cover80: number; cover95: number; crps_skill_vs_hist: number } | null>;
             danger_auc: Record<string, { dev: number; holdout: number }>; base_rate: number };
  dip?: { fell_20_1m: { n: number; mean_ret: number; median_ret: number; p_profit: number; p10_ret: number; bench_p_profit: number; p_beat_bench: number };
          any_member: { mean_ret: number; p_profit: number }; strategy: Record<string, { dips: Brief; spy: Brief }> };
  leveraged?: Record<string, { cagr: number; max_dd: number; windows: Record<string, number> }>;
  intraday?: { period: [string, string]; orb_1bp: Brief; intramom_1bp: Brief; qqq: Brief };
  integrity?: { generated_at: string; executor: string; tasks: number; compute_seconds: number; run_id?: string;
                weights: Record<string, number>; strategies: TrustReport[] };
  news?: { source: string; period: [string, string]; lag_days: number; overlay_passes: boolean; base_rate: number;
           crash_auc: Record<string, { dev: number; holdout: number }>; corr: Record<string, { r: number; ci95: [number, number] }>;
           runs: Record<string, Record<"full" | "dev" | "holdout", Brief> & { passes?: boolean; in_market?: number }> };
}
export interface TrustReport {
  id: string; name: string; benchmark: string; score: number; grade: string; verdict: string; variants: number; shuffles: number;
  checks: Record<string, { score: number; status: "pass" | "warn" | "fail" | "n/a"; detail: string }>;
  findings: string[]; period: [string, string];
  metrics: Record<"full" | "dev" | "holdout", { cagr: number; sharpe: number; max_drawdown: number }>;
}

export const getResearch = () => call<ResearchResponse & ResearchExtra>("/api/research");

// ---------------------------------------------------------------------------
// market outlook
// ---------------------------------------------------------------------------
export type Quantiles = Record<"q025" | "q050" | "q100" | "q250" | "q500" | "q750" | "q900" | "q950" | "q975", number>;

export interface OutlookHorizon {
  h: number;
  label: string;
  ret: Quantiles;          // simple returns
  p_down5: number;
  p_down10: number;
  p_up5: number;
  p_up: number;
}

export type Outlook =
  | { status: "error"; message: string }
  | {
      status: "ok";
      as_of_close: string;
      index: string;
      spot: number;
      method: string;
      risk: { vol_forecast_annual: number; vol_percentile: number; label: "calm" | "normal" | "elevated" | "stressed"; vix: number };
      state: { trend_12m_excess: number; above_sma10: boolean; drawdown_from_high: number };
      horizons: OutlookHorizon[];
      fan: ({ step: number } & Quantiles)[];      // index levels
      history: { date: string; close: number }[];
      book?: { beta: number; resid_vol_annual: number; horizons: Record<string, Quantiles & { p_down5: number }> } | null;
      record?: Record<string, Record<"dev" | "holdout", { cover80: number; cover95: number; crps_skill_vs_hist: number; n: number }>>;
      forward?: ForwardRecord;
    };

export type ForwardRecord =
  | { status: "unavailable" | "empty"; message?: string; url: string }
  | {
      status: "ok";
      url: string;
      view_url: string;
      logged: number;
      first: string | null;
      next_result: string | null;
      horizons: Record<string, { label: string; n: number; cover50?: number; cover80?: number; cover90?: number; cover95?: number; brier_up?: number }>;
    };

export const getOutlook = () => call<Outlook>("/api/outlook");

export type Ledger =
  | {
      status: "ok"; url: string; view_url: string; verify_cmd: string;
      ok: boolean; problems: string[]; records: number; forecasts: number; scored: number; scored_on_time: number;
      pending: number; anchors: number; head: string; head_seq: number; brier_on_time: number | null;
      first: string | null; last_anchor: string | null; tsa: string | null;
      by_interval: Record<string, { n: number; brier: number }>;
      reliability: { forecast: number; observed: number; n: number }[]; levels_scored: number;
    }
  | { status: "empty" | "unavailable" | "error"; message?: string; url?: string };

export const getLedger = () => call<Ledger>("/api/ledger");

export interface ScanRow {
  ticker: string; name: string; group: string; as_of: string; target: string; price: number;
  range80: [number, number]; median: number; swing: number; p_up: number; coverage80: number | null;
  ret_1d: number | null; ret_1m: number | null; ret_12m: number | null; vol_pct: number | null;
  vs_sma200: number | null; from_high: number | null; seconds?: number;
  insights: { kind: string; weight: number; text: string }[];
}
export type Scan =
  | { status: "ok"; scan_date: string; total: number; started_at: string | null; horizon_days: number; rows: ScanRow[];
      notable: { ticker: string; name: string; kind: string; weight: number; text: string }[];
      summary: { analyzed: number; in_uptrend: number; volatile: number; median_swing: number | null; biggest_swing: string | null } }
  | { status: "empty" | "not_configured" | "error"; message: string };

export const getScan = () => call<Scan>("/api/scan");

export interface MoodHeadline { title: string; published: string; source: string; score: number; tone: "negative" | "positive" | "neutral" }
export interface Mood {
  status?: "error"; message?: string;
  as_of: string; spx: number;
  move: null | { start: string; end: string; move: number; days: number; start_level: number; end_level: number; since_end: number };
  verdict: { label: string; agree: number; of: number; text: string; disagree?: string[] };
  checks: {
    size?: { normal_swing: number; z: number; frequency: number; level: string; passes: boolean };
    breadth?: { n: number; same_direction: number | null; median_move: number | null; above_50d_now: number; passes: boolean };
    fear?: { peak: number; peak_pct: number; now: number; now_pct: number; before: number; passes: boolean };
    news?: { latest_date: string; latest: number; percentile: number; before: number; change_since_move: number; change_z: number;
             headlines: null | { n: number; negative: number; positive: number; neutral: number; net: number | null; scanned: number; items: MoodHeadline[] };
             passes: boolean };
  };
  history?: { date: string; close: number }[];
}
export const getMood = () => call<Mood>("/api/mood");
