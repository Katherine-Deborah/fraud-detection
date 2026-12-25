# Fraud Detection Pipeline

An end-to-end fraud detection system: streaming ingestion, a feature store,
orchestrated and cloud-based model training, a model registry, real-time
serving, and drift monitoring, all containerized and runnable with one
command.

Full requirements and design rationale: [`PROJECT.md`](PROJECT.md).

This project uses a synthetic dataset built for demonstration. It does not
use or represent real financial data.

**Status:** feature-complete. All components are built and verified against
a live run of the stack. One known gap: serving latency still misses its
p99 < 50ms target under load (see [Results](#results)): with the online
store fully materialized, reading Redis directly gives p99 of 90ms / 300ms /
890ms at 5 / 50 / 100 users, down from seconds.

## Architecture

```mermaid
flowchart LR
    P[Producer<br/>synthetic transaction stream] -->|Kafka topic| C[Consumer]
    C --> L[(Data lake<br/>parquet)]
    C --> OFS[Online feature store<br/>Feast + Redis]

    subgraph Batch orchestration
        AF[Airflow DAG] --> GE[Great Expectations<br/>validation]
        GE --> FE[Feature engineering]
        FE --> OFFS[(Offline feature store)]
        FE --> DRIFT[Evidently<br/>drift report]
    end
    L --> AF
    FE -.materialize.-> OFS

    OFFS --> TR[Model training<br/>scikit-learn / PyTorch local<br/>+ AWS SageMaker]
    TR --> MLF[(MLflow registry<br/>staging → shadow → canary → production)]

    MLF -->|export ONNX| TRI[Triton Inference Server]
    OFS -->|online features by account_id| FA[FastAPI gateway<br/>/predict]
    TRI --> FA
    FA --> MON[Prometheus → Grafana]

    style AF fill:#4a5568,color:#fff
    style TR fill:#4a5568,color:#fff
    style MLF fill:#4a5568,color:#fff
    style FA fill:#4a5568,color:#fff
```

Four models are trained and compared: Logistic Regression (baseline),
Random Forest, Isolation Forest (unsupervised), and an LSTM
(sequence-based). Random Forest is currently in production.

Deployed with Docker Compose (full local stack), Kubernetes manifests
(serving layer, tested with `kind`), and a Terraform module scoped to the
SageMaker and S3 resources only.

## Repo layout

| Path | Purpose |
|---|---|
| `producer/` | Kafka producer replaying synthetic transactions as a live stream |
| `consumer/` | Kafka consumer writing to the data lake and feature store |
| `feature_store/` | Feast feature definitions (offline + online/Redis) |
| `dags/` | Airflow DAGs (ingest, validate, feature engineer, materialize) |
| `validation/` | Great Expectations checks run against each ingested batch |
| `training/` | Local and SageMaker model training code |
| `serving/` | Triton model repo + FastAPI gateway |
| `monitoring/` | Prometheus config, Grafana dashboards, Evidently reports |
| `infra/` | Terraform module (SageMaker training job resources only) |
| `k8s/` | Kubernetes manifests for the serving layer |
| `docs/` | Dataset docs, model comparison, deployment and serving writeups |

## Quickstart

`docker-compose.yml` brings up the full stack (Kafka, Redis, Postgres,
Airflow, MLflow, Triton, the FastAPI gateway, Prometheus, Grafana) with
healthchecks and `depends_on` so services start in the correct order.

Copy `.env.example` to `.env` (see the comments in that file for the
Airflow secrets it needs), then:

```bash
docker compose up -d
```

This assumes the dataset and model artifacts already exist on disk
(`data/raw/*.parquet`, `feature_store/feature_repo/registry.db`,
`serving/model_metadata.json`,
`serving/triton_model_repo/fraud_rf/1/model.onnx`). These are gitignored
on purpose (large and regenerable). See `docs/dataset.md`,
`docs/feature_store.md`, and `docs/serving.md` for how to generate each
from scratch.

Once healthy:

```bash
curl -X POST http://localhost:8090/predict -H "Content-Type: application/json" \
  -d '{"account_id":"acct_000000","amount":123.45,"merchant_category":"electronics"}'
```

Airflow: http://localhost:8080. Grafana: http://localhost:3000. MLflow:
http://localhost:5000.

To replay synthetic transactions through the live Kafka pipeline:

```bash
python consumer/consume.py          # writes valid records to data/lake/, pushes features live
python producer/produce.py --limit 5000 --rate 200   # replays the dataset
```

Further detail: [`docs/kafka.md`](docs/kafka.md) (message schema, replay
strategy), [`docs/feature_store.md`](docs/feature_store.md) (Feast/Redis
setup), [`docs/orchestration.md`](docs/orchestration.md) (the Airflow DAG),
[`docs/serving.md`](docs/serving.md) (gateway and load-test results), and
[`docs/deployment.md`](docs/deployment.md) (Compose/Kubernetes/Terraform).

## Results

Every number below comes from an actual run of the system. Full detail in
the linked docs.

### Dataset

| Metric | Value |
|---|---|
| Rows | 5,010,000 |
| Fraud rows | 10,000 (0.1996%) |
| Unique accounts | 50,000 |
| Engineered features | 15 |

### Model comparison

Chronological 70/15/15 split. Threshold selected on validation, applied
unchanged to test. Accuracy is not reported: at a 0.2% fraud rate it is
not a meaningful metric.

| Model | AUC-PR | Test recall | Test precision | Test F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.312 | 78.6% | 7.9% | 0.144 |
| Random Forest (production) | 0.655 | **86.3%** | **9.2%** | 0.167 |
| Isolation Forest (unsupervised) | 0.050 | 52.0% | 4.3% | 0.080 |
| LSTM (sequence-based, full 50k accounts) | **0.675** | 86.0% | 9.1% | 0.164 |
| LightGBM (gradient boosting) | 0.613 | 82.4% | 9.0% | 0.163 |

Random Forest is in production. After retraining on all 50,000 accounts
(locally, on GPU), the LSTM now has the highest AUC-PR (0.675) but slightly
lower recall (86.0% vs 86.3%) and has not been through the shadow/canary
gates, so it was not promoted. LightGBM, tried because boosting often wins on tabular data, did not
beat either (see `docs/model_comparison.md`). No model clears the 90% recall target at
FPR <= 2% defined in `PROJECT.md`. An error analysis (`docs/model_comparison.md`) shows why: the
synthetic generator makes geo fraud indistinguishable from legitimate travel and the first
transaction of each burst undetectable, so Random Forest needs 2.33% FPR for 90% recall.

### Serving latency

Locust load test, `serving/locustfile.py`. The gateway now reads each
account's features straight from Redis (one `HMGET`, shared connection
pool) instead of through Feast's client, which was the bottleneck under
concurrency. Measured with all 50,000 accounts materialized in Redis, 45s
per run, zero failures; "before" is the Feast-client gateway on materialized
accounts:

| Concurrent users | Before: RPS / p50 / p95 / p99 | After: RPS / p50 / p95 / p99 |
|---|---|---|
| 5 | 32.5 / 140ms / 220ms / 280ms | 88.3 / 52ms / 67ms / **90ms** |
| 50 | 37.2 / 1,200ms / 2,400ms / 2,900ms | 358.8 / 120ms / 180ms / **300ms** |
| 100 | 41.0 / 2,000ms / 3,900ms / 5,500ms | 362.8 / 220ms / 430ms / **890ms** |

This still misses the p99 < 50ms @ 500 TPS target from `PROJECT.md`: p99 is
90ms at best and throughput tops out near 360 RPS, though it is 3-10x better
than before. The original run (p99 240ms / 4.2s / 8.3s), raw CSVs and the
full investigation are in [`docs/serving.md`](docs/serving.md) and
`docs/eda/`.

### Monitoring and drift detection

Prometheus and Grafana track request rate, latency percentiles, and
fraud-flag rate for the serving layer. Evidently runs a drift check in the
Airflow DAG on a schedule.

The drift check was verified live, re-run after the history-feature fix
(real Airflow runs, real Kafka replay): a baseline batch of 5,000
transactions showed 14/29 columns drifted (48.3%, not flagged). After
replaying the same 5,000 with `amount` scaled 5x through Kafka, the check
flagged 15/29 columns (51.7%, `DRIFT DETECTED`); `amount`'s drift score went
from 0.018 to 1.72. The baseline did not drop after the fix: the replayed
batch is the dataset's first transactions, so the history features
genuinely differ from the training reference. The demo is therefore still a
near-threshold flip caused by one column, not a clean 0% to flagged jump.
Detail: [`docs/monitoring.md`](docs/monitoring.md).

## Roadmap

1. ~~Fix a feature-engineering bug where history-dependent features were
   computed from only the current batch.~~ Done: the DAG now computes them
   over each account's full history (see `docs/monitoring.md`). The
   online store has been re-materialized.
2. Close the rest of the serving-latency gap. Reading Redis directly
   (done) cut p99 to 90ms / 300ms / 890ms at 5 / 50 / 100 users; the
   remaining time is gateway + Triton on this Windows dev machine. Next:
   re-measure on Linux and profile the gateway.
3. ~~Retrain the LSTM at full scale.~~ Done locally (see above); a SageMaker
   run is still open.
4. Hyperparameter search for Random Forest and the LSTM (currently fixed
   configs).
5. Alert on drift detection instead of only logging it.

## Cost

The only paid component, AWS SageMaker training, stayed within budget: no
endpoint was left running, and a resource audit across three regions
confirmed zero active SageMaker endpoints, notebooks, or training jobs.
Everything else (Kafka, Feast, Redis, Airflow, MLflow, Triton, Prometheus,
Grafana, Docker, Kubernetes) runs self-hosted at zero cost.
