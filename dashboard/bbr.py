"""BB RSI Reversal - long-only idea, DISPLAY / RESEARCH ONLY (no exits, no orders, no strategy).

ONE shared module: the chart endpoint (/api/bbr in app.py) and research/bbr_after_entry_study.py both import
compute_all() from here, so what is drawn on the chart is exactly what the research measures.

INDICATORS (TradingView-exact):
  - Bollinger: basis = SMA(close, 21); dev = 3 * stdev(close, 21) with TradingView's ta.stdev = POPULATION
    (ddof=0, not sample); lower = basis - dev, upper = basis + dev.
  - RSI(14) on close, Wilder smoothing: ta.rma seeded with the SMA of the first 14 values, then
    rma[t] = (rma[t-1]*13 + x[t]) / 14. rsi = 100 if avg_loss == 0, 0 if avg_gain == 0.
  - ATR(14) = ta.rma(tr, 14), tr[0] = high - low, tr[i] = max(h-l, |h-c[i-1]|, |l-c[i-1]|) (true range,
    continuous across session gaps like TradingView on a futures chart).
  Indicators are computed over the bar SEQUENCE exactly as TradingView would (missing minutes are simply not
  bars). Wilder smoothing needs warm-up: callers should give >= ~1500 bars before the first bar they use.

SIGNAL (all evaluated with data up to and including the close of the reversal bar i - no lookahead):
  1. NEAR THE BAND: at least one of the last NEAR_LOOKBACK bars (the reversal bar i included; default 2 = bars i and
     i-1) has low[j] <= lower[j] + NEAR_ATR * atr[j] (each bar against its OWN band and ATR; at/below the band also
     counts; NEAR_ATR = 0 means it must touch). NEAR_LOOKBACK = 2 is exactly the earlier "bar i or bar i-1" rule.
     NEAR_LOOKBACK must be <= 21 so the window stays inside the 21-bar lookback the research's gap check covers.
  2. OVERSOLD: RSI < RSI_LEVEL (30) on bar i or on any of the RSI_WINDOW (3) bars before it
     (RSI_WINDOW = 0 -> the reversal bar itself only).
  3. REVERSAL CANDLE: green (close > open), body <= BODY_FRAC * mean(body of bars i-3..i-1), and at least 2 of
     those 3 bars are red (close < open).
  4. PRIOR_DROP (OPTIONAL, OFF by default; DROP_BARS = 0 means off): over the DROP_BARS bars BEFORE the
     reversal bar (bars i-DROP_BARS .. i-1, the reversal bar itself excluded) price FELL at least
     DROP_ATR * atr[i]: the drop is measured from the highest high of that window to the lowest low that
     occurs at or AFTER that high bar inside the window (a real fall, not just a wide range). Tested
     DROP_BARS in {10, 20}, DROP_ATR in {4, 6, 8}. DROP_BARS must be <= 20 so the window stays inside the
     21-bar lookback that the research's gap check already covers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

TICK = 0.25                 # MNQ tick
BB_LEN = 21
BB_MULT = 3.0
RSI_LEN = 14
ATR_LEN = 14
WARMUP_BARS = 2000          # bars before the first displayed bar, so Wilder smoothing has converged

DEFAULT_NEAR_ATR = 0.5
DEFAULT_BODY_FRAC = 0.75
DEFAULT_RSI_LEVEL = 30.0
DEFAULT_RSI_WINDOW = 3
DEFAULT_NEAR_LOOKBACK = 2   # bars (incl. the reversal bar) in which NEAR_BAND may be met; 2 = reversal bar + the bar before
DEFAULT_DROP_BARS = 0       # 0 = PRIOR_DROP off (the default)
DEFAULT_DROP_ATR = 6.0      # used only when DROP_BARS > 0; also the value shown in the settings gear


def rma_tv(x, n: int) -> np.ndarray:
    """TradingView ta.rma: first value = SMA of the first n valid values, then alpha = 1/n recursion."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < n:
        return out
    first = int(valid[0])
    seed_pos = first + n - 1
    y = x.copy()
    y[:seed_pos] = np.nan
    y[seed_pos] = x[first:seed_pos + 1].mean()
    # pandas ewm(adjust=False) starts from the first non-NaN value -> y[seed_pos] is the seed, exactly as TV
    return pd.Series(y).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def _shift(a: np.ndarray, k: int, fill) -> np.ndarray:
    out = np.full(len(a), fill, dtype=a.dtype)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """sma, upper, lower (3-sigma, population stdev), atr, rsi - index = df.index."""
    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    cs = pd.Series(c)
    sma = cs.rolling(BB_LEN).mean().to_numpy()
    sd = cs.rolling(BB_LEN).std(ddof=0).to_numpy()
    prev_c = _shift(c, 1, np.nan)
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    tr[0] = h[0] - l[0]
    atr = rma_tv(tr, ATR_LEN)
    ch = np.diff(c, prepend=np.nan)
    up = rma_tv(np.where(np.isnan(ch), np.nan, np.maximum(ch, 0.0)), RSI_LEN)
    dn = rma_tv(np.where(np.isnan(ch), np.nan, np.maximum(-ch, 0.0)), RSI_LEN)
    with np.errstate(all="ignore"):
        rsi = np.where(dn == 0, 100.0, np.where(up == 0, 0.0, 100.0 - 100.0 / (1.0 + up / dn)))
    rsi = np.where(np.isnan(up) | np.isnan(dn), np.nan, rsi)
    return pd.DataFrame({"sma": sma, "upper": sma + BB_MULT * sd, "lower": sma - BB_MULT * sd,
                         "atr": atr, "rsi": rsi}, index=df.index)


def signal_masks(df: pd.DataFrame, ind: pd.DataFrame, near_atr: float = DEFAULT_NEAR_ATR,
                 body_frac: float = DEFAULT_BODY_FRAC, rsi_level: float = DEFAULT_RSI_LEVEL,
                 rsi_window: int = DEFAULT_RSI_WINDOW, drop_bars: int = DEFAULT_DROP_BARS,
                 drop_atr: float = DEFAULT_DROP_ATR, near_lookback: int = DEFAULT_NEAR_LOOKBACK) -> dict:
    """Boolean arrays aligned to df: near, oversold, candle, drop (PRIOR_DROP; all True when off), base (= near &
    oversold, no candle), signal_nodrop (base & candle) and signal (= signal_nodrop & drop)."""
    o = df["Open"].to_numpy(float)
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    lower = ind["lower"].to_numpy()
    atr = ind["atr"].to_numpy()
    rsi = ind["rsi"].to_numpy()
    with np.errstate(invalid="ignore"):
        near_bar = l <= lower + near_atr * atr
        near = near_bar.copy()
        for k in range(1, max(1, int(near_lookback))):          # near_lookback = 2 -> bar i | bar i-1 (the earlier rule)
            near |= _shift(near_bar, k, False)
        rsi_low = rsi < rsi_level
        over = rsi_low.copy()
        for k in range(1, int(rsi_window) + 1):
            over |= _shift(rsi_low, k, False)
        body = np.abs(c - o)
        red = c < o
        avg3 = (_shift(body, 1, np.nan) + _shift(body, 2, np.nan) + _shift(body, 3, np.nan)) / 3.0
        red3 = (_shift(red, 1, False).astype(int) + _shift(red, 2, False).astype(int)
                + _shift(red, 3, False).astype(int))
        candle = (c > o) & (body <= body_frac * avg3) & (red3 >= 2)
    base = near & over
    drop = prior_drop_mask(h, l, atr, int(drop_bars), float(drop_atr)) if int(drop_bars) > 0 \
        else np.ones(len(c), dtype=bool)
    signal_nodrop = base & candle
    return {"near": near, "oversold": over, "candle": candle, "drop": drop, "base": base,
            "signal_nodrop": signal_nodrop, "signal": signal_nodrop & drop}


def prior_drop_mask(h: np.ndarray, l: np.ndarray, atr: np.ndarray, drop_bars: int, drop_atr: float) -> np.ndarray:
    """PRIOR_DROP: for bar i, window = bars i-drop_bars .. i-1 (reversal bar excluded). drop = highest high of the
    window minus the lowest low at or after that high's bar (first occurrence of the highest high, i.e. the
    largest possible fall); True if drop >= drop_atr * atr[i]. Needs drop_bars full bars before i."""
    n = len(h)
    k = int(drop_bars)
    out = np.zeros(n, dtype=bool)
    if k < 2 or n <= k:
        return out
    sw_h = sliding_window_view(h, k)            # window s covers bars s .. s+k-1  -> reversal bar i = s + k
    sw_l = sliding_window_view(l, k)
    pos = np.arange(k)[None, :]
    CH = 200_000
    n_win = n - k                                # windows s = 0 .. n-k-1  (i = k .. n-1)
    for s0 in range(0, n_win, CH):
        s1 = min(n_win, s0 + CH)
        hw, lw = sw_h[s0:s1], sw_l[s0:s1]
        ih = hw.argmax(axis=1)
        hh = hw[np.arange(len(hw)), ih]
        ll = np.where(pos >= ih[:, None], lw, np.inf).min(axis=1)
        i_idx = np.arange(s0, s1) + k
        with np.errstate(invalid="ignore"):
            out[i_idx] = (hh - ll) >= drop_atr * atr[i_idx]
    return out


def compute_all(df: pd.DataFrame, near_atr: float = DEFAULT_NEAR_ATR, body_frac: float = DEFAULT_BODY_FRAC,
                rsi_level: float = DEFAULT_RSI_LEVEL, rsi_window: int = DEFAULT_RSI_WINDOW,
                drop_bars: int = DEFAULT_DROP_BARS, drop_atr: float = DEFAULT_DROP_ATR,
                near_lookback: int = DEFAULT_NEAR_LOOKBACK):
    """-> (indicators DataFrame, masks dict). df: 1-minute OHLC, ET-naive increasing index."""
    ind = compute_indicators(df)
    return ind, signal_masks(df, ind, near_atr, body_frac, rsi_level, rsi_window, drop_bars, drop_atr, near_lookback)
