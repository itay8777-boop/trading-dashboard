"""fix_tz_tail.py - תיקון סגמנט נרות שנשמרו בשעון Central במקום New York (שעה אחת מוקדם).

הזיהוי: החל מ-2026-08-30 17:00 הנר הראשון של יום ראשון הוא 17:00 במקום 18:00, שיא הנפח ב-08:30
במקום 09:30, ויש נרות בהפסקת 17:00-18:00. מזיזים את כל הנרות מהנקודה הזו ב-+60 דקות, מסירים כפילויות
(הראשון נשאר), ושומרים גיבוי *_pre_tzfix.parquet. שימוש: python tools/fix_tz_tail.py [--from 2026-08-30T17:00]
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "data_cache"
START = pd.Timestamp(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else pd.Timestamp("2026-08-30 17:00")
for name in ("MNQ_1m_ext.parquet", "MNQ_1m_ext_unadjusted.parquet"):
    p = ROOT / name
    if not p.exists():
        print("skip", name); continue
    df = pd.read_parquet(p)
    tail = df.index >= START
    n = int(tail.sum())
    if n == 0:
        print(name, "nothing to shift"); continue
    backup = p.with_name(p.stem + "_pre_tzfix.parquet")
    if not backup.exists():
        df.to_parquet(backup)
    idx = df.index.to_series()
    idx[tail] = idx[tail] + pd.Timedelta(hours=1)
    df.index = pd.DatetimeIndex(idx.values, name=df.index.name)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df.to_parquet(p)
    print(f"{name}: shifted {n:,} bars from {START} by +1h; last bar now {df.index.max()}; backup {backup.name}")
