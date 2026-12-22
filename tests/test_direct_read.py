"""Run: .venv-serving/Scripts/python tests/test_direct_read.py  (no Redis needed)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import redis
from feast.infra.key_encoding_utils import serialize_entity_key
from feast.infra.online_stores.redis import RedisOnlineStore
from feast.protos.feast.types.EntityKey_pb2 import EntityKey
from feast.protos.feast.types.Value_pb2 import Null, Value
from serving.app import FEAST_FETCH_FEATURES, FEATURE_VIEW, REDIS_HASH_FIELDS, read_online_features, redis_pool_kwargs


def test_layout_matches_feast():
    """Drift detector: ask Feast's own RedisOnlineStore for the hash fields / key it would use."""
    fv = SimpleNamespace(name=FEATURE_VIEW, features=[SimpleNamespace(name=f) for f in FEAST_FETCH_FEATURES])
    _, hset_keys = RedisOnlineStore()._generate_hset_keys_for_features(fv, list(FEAST_FETCH_FEATURES))
    assert hset_keys[:-1] == REDIS_HASH_FIELDS, "feature hash-field encoding drifted from Feast"
    cfg = SimpleNamespace(project="proj", entity_key_serialization_version=3)
    ek = EntityKey(join_keys=["account_id"], entity_values=[Value(string_val="a1")])
    fake = FakeRedis({})
    read_online_features(fake, "proj", 3, "a1")
    assert fake.last_key == RedisOnlineStore()._generate_redis_keys_for_entities(cfg, [ek])[0], "redis key layout drifted"


class FakeRedis:
    def __init__(self, vals):  # vals: {feature_name: Value}
        self.vals, self.last_key = vals, None

    def hmget(self, key, fields):
        self.last_key = key
        by_field = dict(zip(REDIS_HASH_FIELDS, FEAST_FETCH_FEATURES))
        return [self.vals[by_field[f]].SerializeToString() if by_field[f] in self.vals else None for f in fields]


def test_value_kinds():
    vals = {
        "account_txn_seq_num": Value(int64_val=7),
        "txn_count_last_1h": Value(int32_val=3),
        "amount_to_avg_ratio": Value(float_val=0.5),
        "avg_amount_last_5_txns": Value(double_val=12.25),
        "is_new_device": Value(null_val=Null.NULL),
    }
    out = read_online_features(FakeRedis(vals), "p", 3, "a1")
    assert out["account_txn_seq_num"] == 7 and out["txn_count_last_1h"] == 3
    assert out["amount_to_avg_ratio"] == 0.5 and out["avg_amount_last_5_txns"] == 12.25
    assert out["is_new_device"] is None, "null_val must map to None, not enum int 0"
    assert out["home_distance_km"] is None  # missing field
    assert set(out) == set(FEAST_FETCH_FEATURES)
    assert all(v is None for v in read_online_features(FakeRedis({}), "p", 3, "x").values())  # missing account


def test_connection_string():
    assert redis_pool_kwargs("localhost:6379") == {"host": "localhost", "port": 6379}
    kw = redis_pool_kwargs("r1:6380,password=s3cret,ssl=true,db=2")
    assert kw["host"] == "r1" and kw["port"] == 6380 and kw["password"] == "s3cret" and kw["db"] == 2
    assert kw["connection_class"] is redis.SSLConnection and "ssl" not in kw
    assert "connection_class" not in redis_pool_kwargs("h:1,ssl=false")
    try:
        redis_pool_kwargs("h:1,skip_full_coverage_check=true")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown option must raise")
    redis.ConnectionPool(**kw)  # kwargs are accepted by redis-py (no connection made)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
