"""Fails if feature_engineering ever goes back to computing history-dependent
features from the batch alone. Run: python tests/test_history_features.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_generation.generate_transactions import compute_features_with_history


def rows(ids, devs, cats, start):
    return pd.DataFrame({
        "transaction_id": ids, "account_id": "a1",
        "timestamp": pd.date_range(start, periods=len(ids), freq="1D"),
        "amount": 10.0, "merchant_category": cats, "location": "Austin",
        "device_id": devs, "is_fraud": False, "lat": 30.0, "lon": -97.0,
    })


def test():
    accounts = pd.DataFrame({"account_id": ["a1"], "home_lat": [30.0], "home_lon": [-97.0]})
    hist = rows(["t1", "t2", "t3"], ["d1", "d2", "d1"], ["food", "gas", "food"], "2025-01-01")
    batch = rows(["t4", "t5"], ["d1", "d3"], ["food", "food"], "2025-02-01")
    out = compute_features_with_history(batch, hist, accounts).set_index("transaction_id")
    assert list(out.index) == ["t4", "t5"], "only batch rows returned"
    assert out.loc["t4", "account_txn_seq_num"] == 4 and out.loc["t5", "account_txn_seq_num"] == 5
    assert out.loc["t4", "is_new_device"] == 0 and out.loc["t5", "is_new_device"] == 1
    assert out.loc["t4", "cumulative_distinct_devices"] == 2 and out.loc["t5", "cumulative_distinct_devices"] == 3
    assert out.loc["t4", "is_new_merchant_category"] == 0
    assert out.loc["t4", "cumulative_distinct_merchant_categories"] == 2
    # replayed batch (already in history) must not double count
    replay = compute_features_with_history(batch, pd.concat([hist, batch]), accounts)
    assert replay["account_txn_seq_num"].tolist() == [4, 5]


if __name__ == "__main__":
    test()
    print("ok")
