import numpy as np
import pandas as pd

from leveledge import mood


def _prices(n=2000, seed=0, crash=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.01, n)
    if crash:
        r[-crash[0]:] = crash[1] / crash[0]                 # a steady fall over the last k days
    idx = pd.bdate_range("1995-01-02", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx)


def test_ordinary_wiggles_are_noise_and_a_crash_is_extreme():
    calm = _prices()
    mv = mood.latest_move(calm)
    if mv is not None:                                      # random walks wander; any move found must look ordinary
        assert mood.size_check(calm, mv)["level"] in ("normal", "notable", "large")
    crashed = _prices(crash=(10, -0.12))
    mv = mood.latest_move(crashed)
    s = mood.size_check(crashed, mv)
    assert mv["move"] < -0.08 and s["level"] == "extreme" and s["passes"] and s["frequency"] < 0.02


def test_breadth_counts_names_moving_with_the_index():
    idx = pd.bdate_range("2026-01-01", periods=120)
    base = pd.DataFrame(100.0, index=idx, columns=[f"S{i}" for i in range(10)])
    base.iloc[-10:, :8] = 90.0                              # 8 of 10 fell over the last 10 days
    mv = {"start": idx[-11], "end": idx[-1], "move": -0.1}
    b = mood.breadth_check(base, mv)
    assert b["same_direction"] == 0.8 and b["passes"]


def test_news_needs_a_meaningful_shift_to_confirm():
    days = pd.date_range("2026-08-01", "2026-11-30")
    mv = {"start": pd.Timestamp("2026-10-28"), "end": pd.Timestamp("2026-11-20"), "move": -0.1}
    flat = pd.Series(0.05, index=days)
    flat.iloc[-5:] = 0.046                                  # a tiny dip is not confirmation
    assert not mood.news_check(flat, None, mv)["passes"]
    sour = pd.Series(0.05, index=days)
    sour.loc["2026-11-01":] = -0.05                         # about 1 normal month's swing down
    assert mood.news_check(sour, None, mv)["passes"]


def test_headlines_skip_personal_finance_and_read_market_verbs():
    items = [{"title": "Stocks plunge as selloff deepens", "published": "2026-11-20T15:00:00Z"},
             {"title": "She Plans to Retire in 2028 With a $1.2 Million 401(k), 80% in Stocks", "published": "2026-11-20T14:00:00Z"},
             {"title": "Dow rallies 900 points as investors cheer cooler inflation", "published": "2026-11-21T15:00:00Z"},
             {"title": "Recipe: the best pumpkin pie", "published": "2026-11-21T10:00:00Z"}]
    h = mood.score_headlines(items)
    titles = [i["title"] for i in h["items"]]
    assert h["n"] == 2 and not any("Retire" in t or "pie" in t for t in titles)
    tone = {i["title"]: i["tone"] for i in h["items"]}
    assert tone["Stocks plunge as selloff deepens"] == "negative"
    assert tone["Dow rallies 900 points as investors cheer cooler inflation"] == "positive"


def test_verdict_counts_agreement_and_names_the_dissent():
    mv = {"move": -0.1}
    checks = {k: {"passes": k != "news"} for k in ("size", "breadth", "fear", "news")}
    v = mood.verdict(mv, checks)
    assert v["agree"] == 3 and v["label"] == "A real selloff" and "news tone" in v["text"]
    assert mood.verdict(None, {})["label"] == "No big move"
