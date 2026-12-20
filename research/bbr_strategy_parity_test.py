"""
RESEARCH ONLY - parity test: dashboard.strategy.run_bb_rsi_reversal_backtest (the built-in strategy) vs the research
simulator in research/bbr_study_lib.py (used by research/bbr_exit_test.py), trade by trade, on the FROZEN snapshot.
VAULT RULE: 2019-2023 only (the library reads the snapshot with a Date < 2024-01-01 filter; the engine is run on that
same frame). The 2 selected (group, entry) pairs of step 4 = D20x4/B and D10x4/B, each with stops S2/S3 and exits
SMA/2R/T30 = the 12 combinations of research/bbr_exit_test_results.csv. Compared per trade: entry time, exit time,
entry price (+ slippage), exit price (- slippage), exit reason, net PnL; and the totals against the stored CSV.
Costs in the engine call = the research costs: slippage 2 ticks, commission 1.0 per side, multiplier 2, size 1.
"""
import numpy as np
import pandas as pd

import bbr_study_lib as L  # noqa: E402
from bbr_study_lib import bbr  # noqa: E402
from dashboard.strategy import run_bb_rsi_reversal_backtest  # noqa: E402

pd.set_option("display.width", 220)
STOPS = {"S2": 2, "S3": 3}
EXITS = {"SMA": 1, "2R": 2, "T30": 3}
GROUPS = {"D20x4": 20, "D10x4": 10}
res_csv = pd.read_csv(L.RES / "bbr_exit_test_results.csv")
res_csv = res_csv[res_csv["scope"] == "all"]
REASON = {("SMA", "target"): "SMA21", ("2R", "target"): "TARGET"}

L.hdr("PARITY: built-in strategy engine vs research simulator (2019-2023 frozen snapshot)")
all_ok = True
rows = []
for gname, bars in GROUPS.items():
    mk = bbr.signal_masks(L.m1, L.ind, 0.5, 0.75, 30.0, 3, drop_bars=bars, drop_atr=4.0)
    sig = np.flatnonzero(mk["signal"] & L.base_valid)
    for sn, smode in STOPS.items():
        for ek, emode in EXITS.items():
            # ---- research side
            s_i, e, entry, _ = L.entries_for(sig, "B")
            tr = L.simulate_trades(s_i, e, entry, L.stop_price(s_i, sn), entry_b=True, exit_kind=ek)
            tr = L.one_at_a_time(tr)
            gross, net = L.pnl_columns(tr)
            # ---- engine side (the built-in strategy, same inputs the UI passes)
            st = run_bb_rsi_reversal_backtest(
                L.m1, cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0,
                market_order=True, near_atr=0.5, body_frac=0.75, rsi_level=30.0, rsi_on_bar_only=False,
                use_prior_drop=True, drop_bars=bars, drop_atr=4.0, entry_mode=2, stop_mode=smode,
                exit_mode=emode, time_exit_min=30)
            et = st["_trades"]
            same_n = len(et) == len(tr)
            ok = same_n
            if same_n and len(tr):
                tt = L.t
                ok &= (et["EntryTime"].to_numpy() == tt[tr["e"].to_numpy()].to_numpy()).all()
                ok &= (et["ExitTime"].to_numpy() == tt[tr["exit_bar"].to_numpy()].to_numpy()).all()
                ok &= np.allclose(et["EntryPrice"].to_numpy(), tr["entry"].to_numpy() + 0.5)
                ok &= np.allclose(et["ExitPrice"].to_numpy(), tr["exit"].to_numpy() - 0.5)
                ok &= np.allclose(et["PnL"].to_numpy(), net)
                exp_reason = np.array([REASON.get((ek, k), "STOP" if k == "stop" else "TIME") for k in tr["kind"]], dtype=object)
                ok &= (et["ExitReason"].to_numpy() == exp_reason).all()
            ref = res_csv[(res_csv["group"] == gname) & (res_csv["stop"] == sn) & (res_csv["exit"] == ek)].iloc[0]
            csv_ok = (len(et) == int(ref["sig_trades"])) and abs(float(et["PnL"].sum()) - float(ref["sig_net_pnl"])) < 1e-6 * max(1, abs(ref["sig_net_pnl"])) + 1e-3
            all_ok &= bool(ok) and bool(csv_ok)
            rows.append({"group": gname, "entry": "B", "stop": sn, "exit": ek, "trades_engine": len(et), "trades_research": len(tr),
                         "trade_by_trade_identical": bool(ok), "net_pnl_engine": float(et["PnL"].sum()),
                         "net_pnl_stored_step4_csv": float(ref["sig_net_pnl"]), "matches_stored_csv": bool(csv_ok)})
print(pd.DataFrame(rows).to_string(index=False))
print("\nALL 12 COMBINATIONS IDENTICAL:", all_ok)
assert L.t.max() < L.VAULT_EXCL
print("VAULT CHECK PASSED: no data from 2024-01-01 onward was loaded or used.")


# ---- extra coverage: the strategy's DEFAULT path (entry A, PRIOR_DROP off) for every stop/exit, plus RSI-on-bar-only
L.hdr("EXTRA PARITY: entry A, PRIOR_DROP off (defaults path) and RSI_ON_BAR_ONLY, all stops/exits")
extra_ok = True
for rsi_bar_only in (False, True):
    mk = bbr.signal_masks(L.m1, L.ind, 0.5, 0.75, 30.0, 0 if rsi_bar_only else 3, drop_bars=0)
    sig = np.flatnonzero(mk["signal"] & L.base_valid)
    for sn, smode in STOPS.items():
        for ek, emode in EXITS.items():
            s_i, e, entry, _ = L.entries_for(sig, "A")
            tr = L.one_at_a_time(L.simulate_trades(s_i, e, entry, L.stop_price(s_i, sn), entry_b=False, exit_kind=ek))
            gross, net = L.pnl_columns(tr)
            st = run_bb_rsi_reversal_backtest(
                L.m1, cash=100000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0,
                market_order=True, near_atr=0.5, body_frac=0.75, rsi_level=30.0, rsi_on_bar_only=rsi_bar_only,
                use_prior_drop=False, drop_bars=20, drop_atr=4.0, entry_mode=1, stop_mode=smode,
                exit_mode=emode, time_exit_min=30)
            et = st["_trades"]
            ok = len(et) == len(tr) and (len(tr) == 0 or (
                (et["EntryTime"].to_numpy() == L.t[tr["e"].to_numpy()].to_numpy()).all()
                and (et["ExitTime"].to_numpy() == L.t[tr["exit_bar"].to_numpy()].to_numpy()).all()
                and np.allclose(et["PnL"].to_numpy(), net)))
            extra_ok &= bool(ok)
            print(f"rsi_bar_only={rsi_bar_only!s:5} entry A stop {sn} exit {ek:3}: trades {len(et):5d} vs {len(tr):5d} identical={ok}")
print("\nEXTRA: ALL IDENTICAL:", extra_ok)
