"""Check that serving/app.py's direct Redis read returns exactly the same
feature values as Feast's store.get_online_features() (all 15 features'
worth of the 12 the gateway fetches), for N sampled accounts plus a few
never-materialized ones (both must be None). Read-only against Redis.

    .venv-serving/Scripts/python serving/check_direct_read_equivalence.py --sample 300
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd
import redis

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from feature_store.store_utils import get_feature_store  # noqa: E402
from serving.app import FEAST_FETCH_FEATURES, FEATURE_REPO, FEATURE_VIEW, read_online_features  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    store = get_feature_store(FEATURE_REPO)
    cfg = store.config
    host, _, port = cfg.online_store.connection_string.split(",")[0].partition(":")
    client = redis.Redis(host=host, port=int(port), db=0)

    ids = pd.read_parquet(REPO_ROOT / "data" / "raw" / "accounts.parquet", columns=["account_id"])["account_id"].tolist()
    random.seed(args.seed)
    sample = random.sample(ids, args.sample) + ["acct_does_not_exist", "acct_999999"]

    resp = store.get_online_features(
        features=[f"{FEATURE_VIEW}:{f}" for f in FEAST_FETCH_FEATURES],
        entity_rows=[{"account_id": a} for a in sample],
    ).to_dict()

    mismatches = n_missing = 0
    for i, acct in enumerate(sample):
        direct = read_online_features(client, cfg.project, cfg.entity_key_serialization_version, acct)
        feast = {f: resp[f][i] for f in FEAST_FETCH_FEATURES}
        n_missing += feast["account_txn_seq_num"] is None
        if direct != feast:
            mismatches += 1
            if mismatches <= 5:
                print("MISMATCH", acct, {f: (feast[f], direct[f]) for f in feast if feast[f] != direct[f]})
    print(f"{len(sample)} accounts ({n_missing} cold-start/missing): {len(sample) - mismatches} identical, {mismatches} mismatched")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
