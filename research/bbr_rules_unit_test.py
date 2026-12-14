"""
Unit tests (hand-built arrays, no market data) for the new BB RSI Reversal rules in dashboard/strategy.py:
buy-stop entry with ENTRY_VALID_BARS, open-ended exits (stop / target / gap / tie / weekend / ROLL / MAX_HOLD / unresolved),
and the one-trade-at-a-time selection. Run:  python research/bbr_rules_unit_test.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dashboard.strategy import (  # noqa: E402
    _bbr_first_stop_or_target, _bbr_open_ended_exits, _bbr_resolve_entries, _bbr_select_sequential, _bbr_fmt_hold)

TICK = 0.25


def mk(n, **over):
    a = {"o": np.full(n, 100.0), "h": np.full(n, 101.0), "l": np.full(n, 99.0), "c": np.full(n, 100.0)}
    for k, (j, v) in over.items():
        a[k[0]][j] = v          # e.g. h13=(13, 105.0) is passed as dict below
    return a


def arrays(n, edits):
    o, h, l, c = np.full(n, 100.0), np.full(n, 101.0), np.full(n, 99.0), np.full(n, 100.0)
    d = {"o": o, "h": h, "l": l, "c": c}
    for (name, j), v in edits.items():
        d[name][j] = v
    return o, h, l, c


# ---------------------------------------------------------------- 1. buy-stop entry
n = 60
tmin = np.arange(n, dtype=np.int64)
# reversal bar 10 has high 100.0 -> trigger 100.25. fills at bar 13 (3rd valid bar): high 101 >= 100.25 (all bars have high 101!) -> make others low
o, h, l, c = arrays(n, {})
h[:] = 100.0                     # nothing reaches the trigger
h[10] = 100.0
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tmin, n, TICK)
assert len(s) == 0, "no bar above the trigger -> cancelled"
h[13] = 100.5                    # 3rd bar after the reversal bar -> still valid (K=3), fills at the trigger
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tmin, n, TICK)
assert s.tolist() == [10] and e.tolist() == [13] and abs(en[0] - 100.25) < 1e-9, (s, e, en)
h[13] = 100.0; h[14] = 100.5     # 4th bar -> cancelled with K=3 ...
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tmin, n, TICK); assert len(s) == 0
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 4, o, h, c, tmin, n, TICK)     # ... valid with ENTRY_VALID_BARS=4
assert e.tolist() == [14], e
h[11] = 103.0; o[11] = 102.0     # gaps above the trigger: fills at the bar's OPEN
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tmin, n, TICK)
assert e.tolist() == [11] and abs(en[0] - 102.0) < 1e-9, (e, en)
o[11] = 100.1                    # opens below the trigger, trades through it -> fills AT the trigger
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tmin, n, TICK); assert abs(en[0] - 100.25) < 1e-9
# a data gap inside the validity window cancels it (the clock span must stay <= K + 7 minutes)
tm2 = tmin.copy(); tm2[12:] += 30
s, e, en = _bbr_resolve_entries(np.array([10]), 2, 3, o, h, c, tm2, n, TICK); assert len(s) == 0
print("1. buy stop: trigger/fill-at-trigger/gap-fills-at-open/ENTRY_VALID_BARS cancel/gap-in-window cancel: OK")

# ---------------------------------------------------------------- 2. first stop-or-target search (tie -> stop, chunk boundaries)
m = 20000
lo, hi_ = np.full(m, 99.0), np.full(m, 101.0)
hi_[5000] = 130.0
assert _bbr_first_stop_or_target(lo, hi_, 0, m, 90.0, 130.0) == (5000, "target")
lo[5000] = 89.0
assert _bbr_first_stop_or_target(lo, hi_, 0, m, 90.0, 130.0) == (5000, "stop")        # same bar -> STOP
lo[3000] = 89.5
assert _bbr_first_stop_or_target(lo, hi_, 0, m, 90.0, 130.0) == (3000, "stop")
assert _bbr_first_stop_or_target(lo, hi_, 6000, m, 90.0, 130.0) == (None, None)       # nothing after bar 6000
assert _bbr_first_stop_or_target(lo, hi_, 0, 2000, 90.0, 130.0) == (None, None)       # limit respected
print("2. chunked stop/target search incl. same-bar tie -> stop and >4096-bar distances: OK")

# ---------------------------------------------------------------- 3. open-ended exits
n = 4000
def run(edits, e=100, entry=100.0, stop=90.0, entry_b=True, tp=30.0, max_hold=0, roll=None, tm=None):
    o, h, l, c = arrays(n, edits)
    tmin = np.arange(n, dtype=np.int64) if tm is None else tm
    roll_day = np.zeros(n, dtype=bool)
    if roll is not None:
        roll_day[roll[0]:roll[1]] = True
    res, bar, px, why = _bbr_open_ended_exits(np.array([e]), np.array([entry]), np.array([stop]), tp, entry_b,
                                              o, h, l, c, tmin, roll_day, max_hold, n)
    return bool(res[0]), int(bar[0]), float(px[0]), why[0]

# target (entry + 30 = 130) far in the future, hours later - no time limit
ok, bar, px, why = run({("h", 900): 131.0});                        assert (ok, bar, px, why) == (True, 900, 130.0, "TARGET")
# weekend: a 2-day clock gap in the middle of the trade does not matter (no time limit), target after the weekend
tm = np.arange(n, dtype=np.int64); tm[500:] += 2880
ok, bar, px, why = run({("h", 700): 131.0}, tm=tm);                 assert (ok, bar, px, why) == (True, 700, 130.0, "TARGET")
# stop touched exactly at the level -> filled at the stop
ok, bar, px, why = run({("l", 300): 90.0});                         assert (ok, bar, px, why) == (True, 300, 90.0, "STOP")
# gap through the stop: open 80 -> filled at that bar's OPEN
ok, bar, px, why = run({("o", 300): 80.0, ("l", 300): 78.0});       assert (ok, bar, px, why) == (True, 300, 80.0, "STOP")
# same bar: stop AND target -> STOP wins (at the stop)
ok, bar, px, why = run({("h", 300): 131.0, ("l", 300): 89.0});      assert (ok, bar, px, why) == (True, 300, 90.0, "STOP")
# the fill bar itself traded below the stop (entry_b) -> stopped in the fill bar at the stop price
ok, bar, px, why = run({("l", 100): 89.0});                         assert (ok, bar, px, why) == (True, 100, 90.0, "STOP")
# the target is NOT checked on the fill bar (only from the next bar): fill bar high 140 does not count
ok, bar, px, why = run({("h", 100): 140.0, ("h", 150): 131.0});     assert (ok, bar, px, why) == (True, 150, 130.0, "TARGET")
# ROLL: nothing happens, roll date starts at bar 500 -> exit at the CLOSE of bar 499, reason ROLL
ok, bar, px, why = run({("c", 499): 104.5}, roll=(500, 700));       assert (ok, bar, px, why) == (True, 499, 104.5, "ROLL")
# a stop/target BEFORE the roll still wins
ok, bar, px, why = run({("h", 200): 131.0}, roll=(500, 700));       assert (ok, bar, px, why) == (True, 200, 130.0, "TARGET")
# a target on the roll date itself does not count (the trade was already closed at the last bar before the roll)
ok, bar, px, why = run({("h", 550): 131.0}, roll=(500, 700));       assert (ok, bar, px, why) == (True, 499, 100.0, "ROLL")
# MAX_HOLD_MIN=60: nothing happens -> TIME at the close of the last bar within 60 minutes (bar 160)
ok, bar, px, why = run({("c", 160): 102.0}, max_hold=60);           assert (ok, bar, px, why) == (True, 160, 102.0, "TIME")
# MAX_HOLD_MIN=60 but the target comes first
ok, bar, px, why = run({("h", 130): 131.0}, max_hold=60);           assert (ok, bar, px, why) == (True, 130, 130.0, "TARGET")
# unresolved at the end of the data -> not a closed trade
ok, bar, px, why = run({});                                         assert ok is False
print("3. open-ended exits: target/stop/gap-at-open/tie->stop/fill-bar stop/weekend/ROLL/MAX_HOLD/unresolved: OK")

# ---------------------------------------------------------------- 4. one trade at a time
# candidates: (sig, fill, exit)
sig = np.array([10, 12, 20, 30, 31]); e = np.array([14, 13, 22, 40, 33]); ex = np.array([25, 30, 24, 45, 36])
acc = _bbr_select_sequential(sig, e, ex, "fill")
# sig12 fills at 13, BEFORE sig10 (14): it opens the trade (exit 30); sig10's pending stop is cancelled; sig20 (during the trade) ignored;
# sig30 (== exit bar 30, not after it) ignored; sig31 (> 30) is the next trade
assert acc.tolist() == [False, True, False, False, True], acc
acc = _bbr_select_sequential(sig, e, ex, "signal")
# older-signal priority: sig10 first (exit 25); sig12 and sig20 ignored; sig30 > 25 -> next trade (exit 45); sig31 ignored (during it)
assert acc.tolist() == [True, False, False, True, False], acc
# signals created while a trade is open are ignored even if they would fill inside it
sig = np.array([10, 15]); e = np.array([11, 16]); ex = np.array([40, 50])
assert _bbr_select_sequential(sig, e, ex, "fill").tolist() == [True, False]
print("4. one trade at a time: pending-order cancellation, ignore signals while open, next signal only AFTER the exit bar: OK")

assert _bbr_fmt_hold(7) == "7m" and _bbr_fmt_hold(135) == "2h 15m" and _bbr_fmt_hold(1440 + 190) == "1d 3h 10m"
print("5. holding-time format: OK\n\nALL UNIT TESTS PASSED")
