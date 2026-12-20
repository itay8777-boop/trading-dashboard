"""
RESEARCH ONLY - shared helper module, not run directly. Imported by cup_handle_v3_trade_test.py
and cup_handle_v3_cancel_sensitivity.py so the D-confirm/cancel/entry simulator, the two MA20
exits, and the metrics helpers exist in exactly one place.

D CONFIRMATION AND CANCEL (new layer on top of dashboard/cup_handle.py's own detection): the
shared v3 detector already validates the full (A, B, C, D, E) shape non-causally (it knows the
eventual handle low and breakout bar in advance - fine for cataloging patterns, not for a
realistic fill). Here, for each detected pattern we keep only (A, B, C) as "this cup is valid"
and re-walk forward from C+1 on the pattern's OWN timeframe:
  - D starts as the first handle bar's low and only ever moves DOWN (a new lower low replaces
    it) until it is CONFIRMED - the first time a LATER bar's low exceeds the current D's low
    (price has started rising away from it).
  - Once confirmed, two things can happen first: CANCEL (a bar trades below D's low - by more
    than D_CANCEL_TOLERANCE_TICKS, default 0) or ENTRY (a bar trades above C's high). If a
    single bar satisfies both in the same bar, CANCEL wins (we can't know the intrabar order
    from OHLC alone, so the conservative reading is taken).
  - D_CANCEL_TOLERANCE_TICKS=None reproduces the chart's own (non-causal) behavior: no cancel
    concept at all, D simply keeps moving down with every new low exactly like
    dashboard/cup_handle.py's main scan loop, and entry fires on the same breakout bar that
    module would have used as E.

COSTS: same convention as dashboard/strategy.py (_finalize_long below mirrors that module's own
formula exactly) - tick=0.25, slippage ADDED against the trader on entry and SUBTRACTED against
the trader on exit (for a long), commission $1/side x 2, MNQ multiplier=$2/point.

ENTRY FILL: C's high + 1 tick (the stated trigger), unchanged regardless of D_CANCEL_TOLERANCE.
STOP: D's low - 1 tick, fixed for the whole trade (never trails) - checked on 1-minute bars.

EXITS (checked on 1-MINUTE bars starting at the first 1-minute bar AFTER the pattern's own
breakout bar has fully elapsed - e.g. for a 5m pattern, starting at the 1m bar at [breakout bar
start + 5 minutes]; trivially "the next 1m bar" for 1m patterns):
  EXIT 1 - MA20 BREAK: SMA20 computed on the pattern's own timeframe, forward-filled onto the
    1-minute timeline WITHOUT lookahead (shifted by one bar before the ffill, so a still-forming
    higher-timeframe bar never leaks its own in-progress SMA20 into the 1-minute bars inside
    it - only the LAST FULLY CLOSED higher-timeframe bar's value is ever used). A WARNING bar is
    a (1-minute) bar that CLOSES below this SMA20 value. Once set, the warning rolls forward to
    the most recent closing-below-SMA20 bar (replacing the old one) as long as price keeps
    closing below SMA20 without breaching the warning bar's own low first; a close back above
    SMA20 cancels the warning entirely (back to no active warning). Exit triggers the moment a
    bar trades (intrabar low) below the ACTIVE warning bar's low, at warning_low - 1 tick.
  EXIT 2 - same mechanism, but it only switches on once price has traded (intrabar high) at
    least 10 points above the entry price; before that, only the D-based hard stop is active.
    Once armed, EXIT 2 stays armed for the rest of the trade (a one-way latch), matching the
    "before that, only the stop" phrasing (implying after that, the MA20 mechanism takes over
    permanently, not just while price happens to still be above entry+10).
  Both: forced close at that day's 16:59 ET bar if still open (this dataset's own daily
  session boundary, used identically in research/cup_handle_trade_test.py).
"""
import numpy as np
import pandas as pd

TICK = 0.25
MULTIPLIER = 2.0
SLIPPAGE_TICKS = 2.0
COMMISSION_PER_SIDE = 1.0
SLIP = SLIPPAGE_TICKS * TICK


def finalize_long(entry_raw, exit_raw):
    entry_fill = entry_raw + SLIP
    exit_fill = exit_raw - SLIP
    return (exit_fill - entry_fill) * MULTIPLIER - 2 * COMMISSION_PER_SIDE


def session_of(ts):
    hm = ts.hour * 60 + ts.minute
    if hm >= 18 * 60 or hm < 3 * 60:
        return "18:00-03:00"
    if hm < 9 * 60 + 30:
        return "03:00-09:30"
    if hm < 10 * 60 + 30:
        return "09:30-10:30"
    return "10:30-16:00"


def metrics(trades):
    if not trades:
        return dict(n=0, win_rate=np.nan, pf=np.nan, net=0.0, max_dd=0.0,
                     avg_win=np.nan, avg_loss=np.nan, avg_bars=np.nan, median_r_points=np.nan)
    pnls = np.array([t["pnl"] for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_win = wins.sum() if len(wins) else 0.0
    gross_loss = -losses.sum() if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    eq = np.cumsum(pnls)
    running_max = np.maximum.accumulate(eq)
    max_dd = float((running_max - eq).max())
    r_points = np.array([t["exit_raw"] - t["entry_raw"] for t in trades])  # gross point move
    bars = np.array([t["bars_in_trade"] for t in trades])
    return dict(n=len(trades), win_rate=float((pnls > 0).mean() * 100),
                pf=float(pf), net=float(pnls.sum()), max_dd=max_dd,
                avg_win=float(wins.mean()) if len(wins) else np.nan,
                avg_loss=float(losses.mean()) if len(losses) else np.nan,
                avg_bars=float(bars.mean()), median_r_points=float(np.median(r_points)))


def metrics_gross(trades):
    """Same shape as metrics(), but PnL with no costs at all (no commission, no slippage) -
    uses entry_raw/exit_raw directly, matching the module docstring's GROSS vs NET split."""
    if not trades:
        return dict(n=0, win_rate=np.nan, pf=np.nan, net=0.0, max_dd=0.0,
                     avg_win=np.nan, avg_loss=np.nan, avg_bars=np.nan, median_r_points=np.nan)
    pnls = np.array([(t["exit_raw"] - t["entry_raw"]) * MULTIPLIER for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    gross_win = wins.sum() if len(wins) else 0.0
    gross_loss = -losses.sum() if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    eq = np.cumsum(pnls)
    running_max = np.maximum.accumulate(eq)
    max_dd = float((running_max - eq).max())
    r_points = np.array([t["exit_raw"] - t["entry_raw"] for t in trades])
    bars = np.array([t["bars_in_trade"] for t in trades])
    return dict(n=len(trades), win_rate=float((pnls > 0).mean() * 100),
                pf=float(pf), net=float(pnls.sum()), max_dd=max_dd,
                avg_win=float(wins.mean()) if len(wins) else np.nan,
                avg_loss=float(losses.mean()) if len(losses) else np.nan,
                avg_bars=float(bars.mean()), median_r_points=float(np.median(r_points)))


def find_pattern_entry(pattern, H_tf, L_tf, n_tf, d_cancel_tolerance_ticks=0.0):
    """D-confirm/cancel/entry walk-forward on the pattern's OWN timeframe, starting at C+1.
    Returns a dict with d_idx/d_price/stop_price/entry_idx(=breakout bar)/entry_raw, or None
    with a reason ('canceled' or 'no_breakout') - canceled patterns are counted separately by
    the caller. For the "cancel rule OFF" variant, do NOT call this function at all - use
    find_pattern_entry_cancel_off below instead (cancel-off isn't "infinite tolerance": it means
    D keeps moving down with no "confirmed, locked-in" concept at all, which is a different
    state machine, not this one with a very large tolerance)."""
    a_idx, c_idx, c_price = pattern["a_idx"], pattern["c_idx"], pattern["c_price"]
    tol = d_cancel_tolerance_ticks * TICK

    d_idx = c_idx + 1
    if d_idx >= n_tf:
        return None, "no_breakout"
    d_price = L_tf[d_idx]
    d_confirmed = False
    t = c_idx + 2
    max_scan = min(c_idx + 1 + 2000, n_tf)  # generous safety cap, matches V3_SEARCH_MAX_BARS spirit
    while t < max_scan:
        low_t, high_t = L_tf[t], H_tf[t]
        if not d_confirmed:
            if low_t < d_price:
                d_price = low_t
                d_idx = t
            elif low_t > d_price:
                d_confirmed = True
            # low_t == d_price: neither a new low nor a confirmation yet - keep scanning
            if high_t > c_price:
                # breakout before D ever confirms - no trade for this candidate (D never rose
                # above the still-forming low before price broke out; nothing to cancel either).
                return None, "no_breakout"
        else:
            canceled = low_t < d_price - tol
            broke_out = high_t > c_price
            if canceled:
                return None, "canceled"
            if broke_out:
                entry_raw = c_price + TICK
                stop_price = d_price - TICK
                return dict(a_idx=a_idx, c_idx=c_idx, c_price=c_price,
                            d_idx=d_idx, d_price=d_price, stop_price=stop_price,
                            entry_idx=t, entry_raw=entry_raw), None
        t += 1
    return None, "no_breakout"


def find_pattern_entry_cancel_off(pattern):
    """"Cancel rule OFF" variant: trust the shared v3 detector's OWN (non-causal) D and E
    directly - D simply ends up as the lowest low of the eventual handle, E is the first bar
    whose high clears C, exactly as the live chart already computes it. Never cancels."""
    return dict(a_idx=pattern["a_idx"], c_idx=pattern["c_idx"], c_price=pattern["c_price"],
                d_idx=pattern["d_idx"], d_price=pattern["d_price"],
                stop_price=pattern["d_price"] - TICK,
                entry_idx=pattern["e_idx"], entry_raw=pattern["c_price"] + TICK), None


def build_tf_sma20_on_1m(bars_tf, idx1m, ma20_length=20, tf_minutes=None):
    """SMA20 of the pattern's own timeframe, forward-filled onto the 1-minute index.

    BUG FIX (audited 2026-11-15, same cause/fix as dashboard/strategy.py's run_cup_handle_
    backtest): the one-bar shift below is only correct - and only needed - for the cross-
    timeframe case (watching a 5m/15m pattern's SMA20 on 1m bars, where using the still-
    forming higher-timeframe bar's own close would be lookahead). When tf_minutes == 1,
    "pattern timeframe" and "monitoring timeframe" are the SAME 1-minute bars - there is no
    lookahead risk, and shifting anyway would make this SMA20 lag the live chart's own
    unshifted MA20 (assets/indicators.js: smaPoints) by one bar.

    tf_minutes defaults to None to preserve the original always-shift behavior for callers
    that don't pass it (e.g. research/cup_handle_v3_cancel_sensitivity.py, left unmodified -
    not in scope for this fix)."""
    sma_tf = bars_tf["Close"].rolling(ma20_length, min_periods=ma20_length).mean()
    if tf_minutes == 1:
        return sma_tf.reindex(idx1m, method="ffill")
    sma_tf_shifted = sma_tf.shift(1)
    return sma_tf_shifted.reindex(idx1m, method="ffill")


def simulate_exit(entry_1m_pos, entry_raw, stop_price, idx1m, H1, L1, C1, sma_on_1m_arr,
                   rth1659_mask, n1, require_arm_points=None):
    """EXIT 1 (require_arm_points=None) or EXIT 2 (require_arm_points=10.0) - see module
    docstring for the exact warning-bar state machine. Same-bar convention: stop checked before
    the MA20-break/arm logic each bar (stop wins ties, same as cup_handle_trade_test.py)."""
    entry_price_for_arm = entry_raw + SLIP
    armed = require_arm_points is None
    arm_level = (entry_price_for_arm + require_arm_points) if require_arm_points is not None else None
    warning_idx = None
    warning_low = None

    for p in range(entry_1m_pos, n1):
        low_p, high_p, close_p = L1[p], H1[p], C1[p]
        if low_p <= stop_price:
            return p, stop_price, "STOP"

        if not armed:
            if high_p >= arm_level:
                armed = True
            if rth1659_mask[p]:
                return p, close_p, "TIME"
            continue

        if warning_idx is not None:
            if low_p < warning_low:
                return p, warning_low - TICK, "MA20_BREAK"

        sma_p = sma_on_1m_arr[p]
        if np.isfinite(sma_p):
            if close_p < sma_p:
                warning_idx, warning_low = p, low_p
            elif close_p > sma_p and warning_idx is not None:
                warning_idx, warning_low = None, None

        if rth1659_mask[p]:
            return p, close_p, "TIME"

    p = n1 - 1
    return p, C1[p], "TIME"
