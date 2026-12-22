"""Old full-history path vs load_history: asserts identical feature output on a real
5,000-row batch, and with --mode old|new prints wall time + peak RSS of that path.
Run: python tests/check_history_load_equivalence.py RAW.parquet ACCOUNTS.parquet [--mode both|old|new]"""
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_generation.generate_transactions import add_coords, compute_features_with_history, load_history
from feature_store.online_features import CITY_COORDS

COLS = ["transaction_id", "account_id", "timestamp", "amount", "merchant_category", "location", "device_id", "is_fraud"]
raw, acc_path = sys.argv[1], sys.argv[2]
mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "both"


def with_coords_old(d):  # the pre-change per-row lambda version
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    coords = d["location"].map(lambda c: CITY_COORDS.get(c, (None, None)))
    d["lat"] = coords.map(lambda t: t[0])
    d["lon"] = coords.map(lambda t: t[1])
    return d


def peak_mb():
    return psutil.Process().memory_info().peak_wset / 2**20


BATCH = Path(raw).with_name("_batch5000.parquet")  # scratch; saved so old/new runs measure only their own cost


def batch_df():  # 5,000 rows from the middle of the file, as the lake would deliver
    if mode != "both":
        return pd.read_parquet(BATCH)
    full = pd.read_parquet(raw, columns=COLS)
    mid = len(full) // 2
    b = full.iloc[mid:mid + 5000].copy()
    b.to_parquet(BATCH, index=False)
    return b


def old(batch, accounts):
    df = with_coords_old(batch.copy())
    hist = with_coords_old(pd.read_parquet(raw, columns=COLS))
    return compute_features_with_history(df, hist, accounts)


def new(batch, accounts):
    df = add_coords(batch.copy(), CITY_COORDS)
    hist = load_history(raw, COLS, df["account_id"].unique(), df["timestamp"].max(), CITY_COORDS)
    return compute_features_with_history(df, hist, accounts)


accounts = pd.read_parquet(acc_path)
if mode == "both":
    batch = batch_df()
    a, b = old(batch, accounts), new(batch, accounts)
    assert len(a) == 5000, len(a)
    assert_frame_equal(a, b)
    print(f"identical: {a.shape} rows x cols, {batch['account_id'].nunique()} accounts")
else:
    batch = batch_df()
    del_base = peak_mb()  
    t = time.perf_counter()
    (old if mode == "old" else new)(batch, accounts)
    print(f"{mode}: {time.perf_counter() - t:.1f}s, peak RSS {peak_mb():.0f} MB (baseline before run {del_base:.0f} MB)")
