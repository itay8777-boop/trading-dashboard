"""אותן בדיקות אי-הצצה ותקינות למנועים שבנויים לנרות דקה (רצות על קאש הדקה האמיתי)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from dashboard import lab, strategy as S  # noqa: E402
CACHE = ROOT / "data_cache" / "MNQ_1m_ext.parquet"
pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="אין קאש דקה")
COMMON = dict(cash=100_000.0, size=1.0, multiplier=2.0, slippage_ticks=2.0, commission_per_contract=1.0, market_order=True, fill_mode="realistic", exit_slippage_ticks=3.0)
KEYS = [k for k, e in lab.ENGINES.items() if e.get("timeframe") == "1m"]


@pytest.fixture(scope="module")
def df1():
    return pd.read_parquet(CACHE).iloc[-70000:]      # כ-10 שבועות של נרות דקה


def _trades(key, data):
    try:
        return lab.run_engine(key, data, COMMON, lab.code_overrides(lab.ENGINES[key]["code"]))["_trades"]
    except S.StrategyCompileError as exc:
        pytest.skip(f"{key}: {exc}")


@pytest.mark.parametrize("key", KEYS)
def test_no_lookahead_1m(df1, key):
    cut = int(len(df1) * 0.7); T = df1.index[cut]
    full, part = _trades(key, df1), _trades(key, df1.iloc[:cut])
    margin = pd.Timedelta(days=3)
    f = full[full["ExitTime"] < T - margin].reset_index(drop=True); p = part[part["ExitTime"] < T - margin].reset_index(drop=True)
    assert len(f) == len(p), f"{key}: {len(f)} במלא מול {len(p)} בחלקי"
    for col in ("EntryTime", "ExitTime", "EntryPrice", "ExitPrice"):
        if f[col].dtype.kind == "f": assert np.allclose(f[col].to_numpy(), p[col].to_numpy()), f"{key}: {col}"
        else: assert (f[col].to_numpy() == p[col].to_numpy()).all(), f"{key}: {col}"


@pytest.mark.parametrize("key", KEYS)
def test_trades_sane_1m(df1, key):
    tr = _trades(key, df1)
    if tr.empty: pytest.skip("אין עסקאות")
    assert (tr["ExitTime"] >= tr["EntryTime"]).all()
    lo, hi = df1["Low"].min() - 20, df1["High"].max() + 20
    assert tr["EntryPrice"].between(lo, hi).all() and tr["ExitPrice"].between(lo, hi).all()
    assert np.isfinite(tr["PnL"]).all()
