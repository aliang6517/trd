import numpy as np
import pandas as pd
import pytest

from research.options_model import (Costs, bs_delta, bs_price, run_portfolio, skew_adj, strike_for_delta,
                                    half_spread)
from research.signals import add_forward, add_signals, features, fwd_max, rsi_simple


def test_rsi_known_values():
    r = rsi_simple(pd.Series([10.0, 11.0, 10.0]), 2)
    assert r.iloc[-1] == pytest.approx(50.0)
    assert rsi_simple(pd.Series([10.0, 11.0, 12.0]), 2).iloc[-1] == 100.0
    assert rsi_simple(pd.Series([12.0, 11.0, 10.0]), 2).iloc[-1] == 0.0
    assert np.isnan(rsi_simple(pd.Series([10.0, 11.0]), 2).iloc[-1])
    # 2 changes: +3, -1 -> avg gain 1.5, avg loss .5 -> RS 3 -> RSI 75
    assert rsi_simple(pd.Series([10.0, 13.0, 12.0]), 2).iloc[-1] == pytest.approx(75.0)


def test_rsi_matches_live_strategy():
    from algo.oversold_bounce_strategy import OversoldBounceStrategy
    rng = np.random.default_rng(1)
    closes = list(100 + np.cumsum(rng.normal(0, 1, 30)))
    s = OversoldBounceStrategy(daily_closes=closes[:-1])
    assert s._rsi(closes[-1]) == pytest.approx(rsi_simple(pd.Series(closes), 2).iloc[-1])


def test_bs_known_value_and_parity():
    assert bs_price(100, 100, 1, 0.05, 0.2, 1) == pytest.approx(10.4506, abs=1e-3)
    assert bs_price(100, 100, 1, 0.05, 0.2, -1) == pytest.approx(5.5735, abs=1e-3)
    for S, K, T, r, sig in [(100, 90, 0.3, 0.04, 0.25), (50, 60, 0.1, 0.02, 0.4), (300, 300, 2.0, 0.05, 0.15)]:
        c, p = bs_price(S, K, T, r, sig, 1), bs_price(S, K, T, r, sig, -1)
        assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-9)
    assert bs_price(100, 90, 0.0, 0.04, 0.2, 1) == 10.0  # intrinsic at expiry


def test_strike_for_delta_roundtrip_and_skew():
    for cp in (1, -1):
        for d in (0.3, 0.5, 0.7, 0.85):
            K = strike_for_delta(100.0, 30 / 365, 0.04, 0.2, d, cp)
            assert abs(bs_delta(100.0, K, 30 / 365, 0.04, 0.2, cp)) == pytest.approx(d, abs=1e-9)
    assert skew_adj(0.3, -1) == pytest.approx(0.04)
    assert skew_adj(0.3, +1) == 0.0
    assert skew_adj(0.7, -1) == 0.0


def test_half_spread_rule():
    c = Costs()
    assert half_spread(0.10, True, c) == pytest.approx(0.02)       # floor
    assert half_spread(10.0, True, c) == pytest.approx(0.30)       # 3%
    assert half_spread(10.0, False, c) == pytest.approx(0.50)      # 5%


def _px(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}, index=idx), \
        pd.Series(20 + rng.normal(0, 3, n), index=idx), pd.Series(21 + rng.normal(0, 3, n), index=idx)


def test_no_lookahead_in_signals():
    px, vix, v3 = _px()
    full = add_signals(features(px, vix, v3))
    for t in (260, 300, 399):
        part = add_signals(features(px.iloc[: t + 1], vix.iloc[: t + 1], v3.iloc[: t + 1]))
        a, b = full.iloc[t], part.iloc[t]
        pd.testing.assert_series_equal(a, b, check_names=False)
    # perturbing the future must not change today's features
    px2 = px.copy()
    px2.iloc[300:] *= 1.5
    pert = add_signals(features(px2, vix, v3))
    pd.testing.assert_frame_equal(full.iloc[:300], pert.iloc[:300])


def test_forward_returns_use_future_only_as_outcomes():
    px, vix, v3 = _px()
    f = add_forward(add_signals(features(px, vix, v3)))
    c = f["close"]
    assert f["fwd3"].iloc[10] == pytest.approx(c.iloc[13] / c.iloc[10] - 1)
    assert fwd_max(c, 5).iloc[10] == pytest.approx((c.iloc[11:16] / c.iloc[10] - 1).max())
    assert fwd_max(c, 5, -1).iloc[10] == pytest.approx((-(c.iloc[11:16] / c.iloc[10] - 1)).max())
    assert np.isnan(f["fwd5"].iloc[-1])


def test_portfolio_skips_unaffordable_and_respects_slots():
    d = pd.Timestamp("2020-01-02")
    tr = pd.DataFrame({"sym": ["SPY", "QQQ"], "date": [d, d], "exit_date": [d + pd.Timedelta(days=5)] * 2,
                       "ret": [0.5, 0.5], "cost": [1000.0, 200.0]})
    r = run_portfolio(tr, 5000.0, 0.05, "options")  # budget $250: SPY unaffordable, QQQ 1 contract
    assert r["trades"] == 1 and r["skip_afford"] == 1
    assert r["final"] == pytest.approx(5000 + 100.0)
