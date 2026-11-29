"""
Real move or noise? Four independent checks on the market's latest big move, for people who don't
read charts for a living.

A price move is "noise" when it fits inside the swings the market makes anyway. This module finds the
S&P 500's largest peak-to-trough fall (or rise) in the last ``LOOKBACK`` sessions and asks:

  1. size     How big was it against normal swings? Volatility is measured *before* the move (EWMA,
              RiskMetrics lambda 0.94), so the move can't inflate its own yardstick. Also: how often a
              fall this size, over this many days, has happened since 1990.
  2. breadth  Did most of the 100 major US stocks and funds in the daily scan move the same way,
              or only a few?
  3. fear     Did the options market price in fear (the VIX, against its history since 1990)?
  4. news     What tone did the news take? The FRBSF Daily News Sentiment Index (24 newspapers,
              lexical, published weekly with a lag) and today's market headlines, scored by VADER
              (Hutto & Gilbert 2014) with a small finance vocabulary added.

Independent sources agreeing is what makes a move real. None of this predicts the next move: news
sentiment failed as a timing signal in benchmarks/news_sentiment.py, and no signal timed falls in
benchmarks/regime_research.py. The output says so.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

LOOKBACK = 21          # sessions searched for the latest big move
MIN_MOVE = 0.03        # smaller peak-to-trough moves are reported as "no big move"

# Finance words VADER's general lexicon misses or under-weights (VADER scale: -4 .. +4).
FINANCE_LEXICON = {
    "plunge": -3.0, "plunges": -3.0, "plunged": -3.0, "plummet": -3.2, "plummets": -3.2, "plummeted": -3.2,
    "selloff": -2.6, "sell-off": -2.6, "sells": -0.8, "tumble": -2.6, "tumbles": -2.6, "tumbled": -2.6,
    "slump": -2.4, "slumps": -2.4, "slide": -1.8, "slides": -1.8, "sink": -2.0, "sinks": -2.0, "sank": -2.0,
    "crash": -3.2, "crashes": -3.2, "rout": -3.0, "bear": -1.6, "bearish": -2.0, "correction": -1.8,
    "recession": -2.6, "downgrade": -2.0, "downgrades": -2.0, "layoffs": -2.2, "default": -2.4,
    "volatility": -0.8, "fears": -2.0, "jitters": -1.8, "losses": -2.0, "worst": -2.6, "drop": -1.6, "drops": -1.6,
    "rally": 2.4, "rallies": 2.4, "rallied": 2.4, "surge": 2.4, "surges": 2.4, "surged": 2.4, "soar": 2.8,
    "soars": 2.8, "soared": 2.8, "rebound": 2.0, "rebounds": 2.0, "jump": 1.8, "jumps": 1.8, "gain": 1.6,
    "gains": 1.6, "bull": 1.6, "bullish": 2.0, "upgrade": 2.0, "upgrades": 2.0, "record": 1.2, "beats": 1.6,
    "comeback": 2.0, "recovery": 1.8, "rises": 1.4, "climbs": 1.6,
}
# Personal-finance and stock-picking stories mention "stocks" without being market news.
NOT_NEWS = re.compile(r"\b(retire|retirement|401\(k\)|ira|millionaires?|buffett|should you|better buy|here's why|here's how|"
                      r"social security|dividend stock|buy now|my portfolio|is .{1,40} stock (a|underperforming|outperforming))\b", re.I)
NEWS_STD_30D = 0.0928  # standard deviation of 30-day changes in the FRBSF index, 1980-2026
MARKET_WORDS = re.compile(r"\b(stocks?|market|s&p|dow|nasdaq|shares|index|indexes|wall street|rally|selloff|sell-off|"
                          r"fed|rates?|inflation|treasur|yields?|recession|earnings|volatility|vix|bonds?|investors?)\b", re.I)


def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    a = SentimentIntensityAnalyzer()
    a.lexicon.update(FINANCE_LEXICON)
    return a


def score_headlines(items: list[dict]) -> dict:
    """Score market-related headlines; drop the rest (personal-finance and lifestyle stories)."""
    a = _analyzer()
    seen, rows = set(), []
    for it in items:
        title = (it.get("title") or "").strip()
        if not title or title in seen or not MARKET_WORDS.search(title) or NOT_NEWS.search(title):
            continue
        seen.add(title)
        c = a.polarity_scores(title)["compound"]
        rows.append({**it, "score": round(c, 3), "tone": "negative" if c <= -0.05 else "positive" if c >= 0.05 else "neutral"})
    rows.sort(key=lambda r: r.get("published", ""), reverse=True)
    n = len(rows)
    neg, pos = sum(r["tone"] == "negative" for r in rows), sum(r["tone"] == "positive" for r in rows)
    return {"n": n, "negative": neg, "positive": pos, "neutral": n - neg - pos,
            "net": round((pos - neg) / n, 3) if n else None, "items": rows[:8], "scanned": len(items)}


def fetch_headlines(tickers=("SPY", "QQQ", "DIA", "IWM", "^GSPC")) -> list[dict]:
    import yfinance as yf

    out = []
    for t in tickers:
        try:
            for it in yf.Ticker(t).news or []:
                c = it.get("content", it)
                out.append({"title": c.get("title"), "published": c.get("pubDate") or "",
                            "source": (c.get("provider") or {}).get("displayName", "")})
        except Exception:  # noqa: BLE001 - headlines are a supplement; the other checks stand without them
            continue
    return out


def ewma_vol(r: pd.Series, lam: float = 0.94) -> pd.Series:
    return np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=False).mean())


def latest_move(close: pd.Series, lookback: int = LOOKBACK) -> dict | None:
    """The largest peak-to-trough fall (or trough-to-peak rise) within the last ``lookback`` sessions."""
    w = close.iloc[-lookback - 1:]
    best = None
    for i in range(len(w)):
        for j in range(i + 1, len(w)):
            m = w.iloc[j] / w.iloc[i] - 1
            if best is None or abs(m) > abs(best[2]):
                best = (w.index[i], w.index[j], m)
    if best is None or abs(best[2]) < MIN_MOVE:
        return None
    start, end, move = best
    return {"start": start, "end": end, "move": float(move), "days": int(close.index.get_loc(end) - close.index.get_loc(start))}


def size_check(close: pd.Series, mv: dict) -> dict:
    r = np.log(close).diff().dropna()
    vol = ewma_vol(r)
    sigma_d = float(vol.loc[:mv["start"]].iloc[-2])               # measured before the move began
    k = mv["days"]
    normal = sigma_d * np.sqrt(k)
    z = float(np.log1p(mv["move"]) / normal)
    hist = (close / close.shift(k) - 1).dropna()
    hist = hist[hist.index >= "1990-01-01"]
    freq = float((hist <= mv["move"]).mean() if mv["move"] < 0 else (hist >= mv["move"]).mean())
    level = "extreme" if abs(z) >= 3 else "large" if abs(z) >= 2 else "notable" if abs(z) >= 1 else "normal"
    return {"normal_swing": float(np.expm1(normal)), "z": z, "frequency": freq, "level": level, "passes": abs(z) >= 2}


def breadth_check(closes: pd.DataFrame, mv: dict) -> dict:
    """Share of the scan universe that moved the same way as the index over the same days."""
    c = closes.loc[:mv["end"]]
    a, b = c.loc[:mv["start"]].iloc[-1], c.iloc[-1]
    ret = (b / a - 1).dropna()
    same = float((np.sign(ret) == np.sign(mv["move"])).mean()) if len(ret) else None
    last = closes.dropna(axis=1, how="all").ffill()
    above50 = float((last.iloc[-1] > last.rolling(50).mean().iloc[-1]).mean())
    return {"n": int(len(ret)), "same_direction": same, "median_move": float(ret.median()) if len(ret) else None,
            "worst": ret.nsmallest(3).round(4).to_dict(), "above_50d_now": above50,
            "passes": same is not None and same >= 0.7}


def fear_check(vix: pd.Series, mv: dict) -> dict:
    hist = vix[vix.index >= "1990-01-01"]
    peak = float(vix.loc[mv["start"]:].max())
    now = float(vix.iloc[-1])
    pct = lambda x: float((hist < x).mean())  # noqa: E731
    return {"peak": peak, "peak_pct": pct(peak), "now": now, "now_pct": pct(now), "before": float(vix.loc[:mv["start"]].iloc[-1]),
            "passes": pct(peak) >= 0.8 if mv["move"] < 0 else pct(peak) <= 0.5}


def news_check(sent: pd.Series, headlines: dict | None, mv: dict) -> dict:
    last = sent.index[-1]
    month_ago = sent.loc[:last - pd.Timedelta(days=30)].iloc[-1]
    before = sent.loc[:mv["start"]].iloc[-1] if mv["start"] >= sent.index[0] else month_ago
    pct = float((sent < sent.iloc[-1]).mean())
    change = float(sent.iloc[-1] - before)
    z = change / NEWS_STD_30D
    # the newspapers confirm a move only if their tone shifted at least half a normal month's variation the same way;
    # headlines are shown as examples but not counted, because single headlines are noisy
    agrees = z <= -0.5 if mv["move"] < 0 else z >= 0.5
    return {"latest_date": last.strftime("%Y-%m-%d"), "latest": float(sent.iloc[-1]), "percentile": pct, "before": float(before),
            "change_since_move": change, "change_z": round(z, 2), "month_change": float(sent.iloc[-1] - month_ago),
            "headlines": headlines, "passes": bool(agrees)}


def verdict(mv: dict | None, checks: dict) -> dict:
    if mv is None:
        return {"label": "No big move", "agree": 0, "of": 0,
                "text": f"The S&P 500 hasn't moved more than {MIN_MOVE:.0%} from a recent high or low in the past month. Day-to-day moves are within normal noise."}
    agree = sum(bool(c["passes"]) for c in checks.values())
    fall = mv["move"] < 0
    label = ("A real selloff" if fall else "A real rally") if agree >= 3 else ("Probably real" if agree == 2 else "Mostly noise")
    names = {"size": "its size", "breadth": "how many stocks joined in", "fear": "the fear gauge", "news": "the news tone"}
    no = [names[k] for k, c in checks.items() if not c["passes"]]
    return {"label": label, "agree": agree, "of": len(checks), "disagree": [k for k, c in checks.items() if not c["passes"]],
            "text": f"{agree} of {len(checks)} independent checks say this {'fall' if fall else 'rise'} was real, not noise"
                    + (f"; {' and '.join(no)} did not confirm it." if no else ".")}


def market_mood(closes_universe: pd.DataFrame | None = None, now: datetime | None = None, with_headlines: bool = True) -> dict:
    """Everything the dashboard's 'Real move or noise?' card shows."""
    import yfinance as yf

    from .news import load_sentiment
    from .scan import UNIVERSE

    def hist(sym, period="max"):
        h = yf.Ticker(sym).history(period=period, auto_adjust=False)["Close"]
        h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
        return h.dropna()

    spx, vix = hist("^GSPC"), hist("^VIX")
    mv = latest_move(spx)
    out = {"as_of": spx.index[-1].strftime("%Y-%m-%d"), "spx": float(spx.iloc[-1]), "generated_at": datetime.now(timezone.utc).isoformat()}
    if mv is None:
        out.update(move=None, checks={}, verdict=verdict(None, {}))
        return out
    if closes_universe is None:
        tick = [s for s, _, _ in UNIVERSE]
        raw = yf.download(tick, period="9mo", interval="1d", auto_adjust=True, progress=False, threads=True)["Close"]
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
        closes_universe = raw
    heads = None
    if with_headlines:
        try:
            heads = score_headlines(fetch_headlines())
        except Exception:  # noqa: BLE001
            heads = None
    checks = {"size": size_check(spx, mv), "breadth": breadth_check(closes_universe, mv), "fear": fear_check(vix, mv),
              "news": news_check(load_sentiment(), heads, mv)}
    since = float(spx.iloc[-1] / spx.loc[mv["end"]] - 1)
    out.update(move={**mv, "start": mv["start"].strftime("%Y-%m-%d"), "end": mv["end"].strftime("%Y-%m-%d"),
                     "start_level": float(spx.loc[mv["start"]]), "end_level": float(spx.loc[mv["end"]]), "since_end": since},
               checks=checks, verdict=verdict(mv, checks),
               history=[{"date": d.strftime("%Y-%m-%d"), "close": float(c)} for d, c in spx.iloc[-63:].items()])
    return out


__all__ = ["market_mood", "latest_move", "size_check", "breadth_check", "fear_check", "news_check", "score_headlines",
           "verdict", "FINANCE_LEXICON"]
