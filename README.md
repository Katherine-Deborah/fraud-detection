# Fraud Detection Pipeline

An end-to-end fraud detection system: streaming ingestion, a feature store,
orchestrated and cloud-based training, a model registry with staged rollout,
real-time serving, and drift monitoring. The whole stack runs locally with
one command.

All data is synthetic, generated for this project. No real financial data is
used.

- Full system overview: [`docs/WHITE_PAPER.md`](docs/WHITE_PAPER.md)
- Requirements and design rationale: [`PROJECT.md`](PROJECT.md)

## Status

Feature-complete and verified against a live run of the stack. Two original
targets are not met:

| Target | Result | Why |
|---|---|---|
| Recall ≥ 90% at FPR ≤ 2% | 86.3% | Bounded by the synthetic data; see [Results](#results) |
| p99 < 50 ms at 500 requests/s | Not shown | Server-side p99 is 5-89 ms depending on load; no fixed-rate test on a separate host yet |

## Architecture

```mermaid
flowchart LR
    P[Producer<br/>synthetic transaction stream] -->|Kafka topic| C[Consumer]
    C --> L[(Data lake<br/>JSON lines)]
    C --> OFS[Online feature store<br/>Feast + Redis]

    subgraph Batch orchestration
        AF[Airflow DAG] --> GE[Great Expectations<br/>validation]
        GE --> FE[Feature engineering]
        FE --> DRIFT[Evidently<br/>drift report]
    end
    L --> AF
    FE -.materialize.-> OFS

    RAW[(Raw dataset<br/>parquet)] --> TR[Training<br/>scikit-learn, LightGBM, PyTorch<br/>+ AWS SageMaker]
    TR --> MLF[(MLflow registry<br/>staging → shadow → canary → production)]

    MLF -->|export ONNX| TRI[Triton Inference Server]
    OFS -->|HMGET by account_id| FA[FastAPI gateway<br/>/predict]
    TRI --> FA
    FA --> MON[Prometheus → Grafana]
```

Five models are trained and compared: Logistic Regression (baseline),
Random Forest, Isolation Forest (unsupervised), LightGBM, and an LSTM
(sequence-based). Random Forest is in production.

Deployment: Docker Compose (full stack), Kubernetes manifests (serving layer,
tested on `kind`), and a Terraform module for the SageMaker and S3 resources
(planned, not applied).

## Repo layout

| Path | Purpose |
|---|---|
| `data_generation/` | Synthetic dataset generator and the shared feature function |
| `producer/`, `consumer/` | Kafka replay producer; consumer writing the lake and feature store |
| `feature_store/` | Feast definitions, materialization, online feature engine |
| `dags/`, `validation/` | Airflow DAG; Great Expectations checks |
| `training/` | Data prep, model scripts, registry, shadow/canary, SageMaker, ONNX export |
| `serving/` | FastAPI gateway, Triton model repo, load tests |
| `monitoring/` | Prometheus config, Grafana dashboards, Evidently reports |
| `infra/`, `k8s/` | Terraform and AWS setup; Kubernetes manifests |
| `tests/` | Regression and equivalence checks |
| `docs/` | Design records per topic |

## Quickstart

Copy `.env.example` to `.env` (the comments explain the Airflow secrets it
needs), then:

```bash
docker compose up -d
```

This starts Kafka, Redis, Postgres, Airflow, MLflow, Triton, the FastAPI
gateway, Prometheus and Grafana, ordered by health checks.

It assumes these gitignored artifacts already exist (large and regenerable):
`data/raw/*.parquet`, `feature_store/feature_repo/registry.db`,
`serving/model_metadata.json`, and
`serving/triton_model_repo/fraud_rf/1/model.onnx`. See
[`docs/dataset.md`](docs/dataset.md),
[`docs/feature_store.md`](docs/feature_store.md) and
[`docs/serving.md`](docs/serving.md) for how to generate each.

Score a transaction:

```bash
curl -X POST http://localhost:8090/predict -H "Content-Type: application/json" \
  -d '{"account_id":"acct_000000","amount":123.45,"merchant_category":"electronics"}'
```

Replay synthetic transactions through the live pipeline:

```bash
python consumer/consume.py                            # lands records, pushes features
python producer/produce.py --limit 5000 --rate 200    # replays the dataset
```

| Service | URL |
|---|---|
| Airflow | http://localhost:8080 |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 |
| Gateway | http://localhost:8090 |

More detail: [`kafka.md`](docs/kafka.md), [`feature_store.md`](docs/feature_store.md),
[`orchestration.md`](docs/orchestration.md), [`model_registry.md`](docs/model_registry.md),
[`serving.md`](docs/serving.md), [`monitoring.md`](docs/monitoring.md),
[`deployment.md`](docs/deployment.md), [`sagemaker.md`](docs/sagemaker.md).

## Results

Every number comes from an actual run of the system.

### Dataset

| Metric | Value |
|---|---|
| Rows | 5,010,000 |
| Fraud rows | 10,000 (0.1996%) |
| Accounts | 50,000 |
| Engineered features | 15 |

### Model comparison

Chronological 70/15/15 split. The threshold is picked on validation to hit
FPR ≤ 2%, then applied unchanged to test. Accuracy is not reported: at 0.2%
fraud it is meaningless.

| Model | AUC-PR | Recall | Precision | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.312 | 78.6% | 7.9% | 0.144 |
| Random Forest (production) | 0.655 | **86.3%** | **9.2%** | 0.167 |
| Isolation Forest (unsupervised) | 0.050 | 52.0% | 4.3% | 0.080 |
| LSTM (50k accounts) | **0.675** | 86.0% | 9.1% | 0.164 |
| LightGBM | 0.613 | 82.4% | 9.0% | 0.163 |

- **Random Forest is in production.** The LSTM has the best AUC-PR but
  slightly lower recall, and has not been through the shadow and canary
  gates. LightGBM, tried because boosting often wins on tabular data, did not
  beat either.
- **Why recall stops near 86-88%.** An error analysis
  ([`docs/model_comparison.md`](docs/model_comparison.md)) shows the synthetic
  generator makes geo fraud indistinguishable from legitimate travel, and the
  first transaction of each burst undetectable. Random Forest needs 2.33% FPR
  to reach 90% recall. The target can be restated as 90% recall at FPR ≤ 2.5%,
  which it meets.

### Serving latency

Locust load test on a Windows dev machine with the load generator on the
same host, 45 s per run, 50,000 accounts in Redis, zero failures. The gateway
reads each account's features directly from Redis (one `HMGET`, shared
connection pool) instead of through the Feast client, which was the
bottleneck under concurrency.

| Users | Feast client p99 | Direct Redis RPS | p50 | p95 | p99 |
|---|---|---|---|---|---|
| 5 | 280 ms | 88 | 52 ms | 67 ms | **90 ms** |
| 50 | 2,900 ms | 359 | 120 ms | 180 ms | **300 ms** |
| 100 | 5,500 ms | 363 | 220 ms | 430 ms | **890 ms** |

These are client-measured, closed-loop numbers. They overstate service
latency:

- About 45 ms comes from the Windows host to Docker Desktop path. Triton
  answers in about 1 ms from inside its own container.
- Closed-loop runs at 50-100 users mostly measure queue depth.
- Server-side p99 of the gateway (as a container) was 5.3 ms at 1 caller,
  15 ms at 5, 89 ms at 50 and 177 ms at 100.

The 500 requests/s target at p99 < 50 ms was **not** tested at a fixed rate
on a separate host, so it is neither met nor ruled out. Findings and raw CSVs:
[`docs/serving.md`](docs/serving.md), `docs/eda/`.

### Monitoring and drift detection

Prometheus and Grafana track request rate, latency percentiles and fraud-flag
rate. Evidently runs a drift check inside the Airflow DAG.

Verified live: a baseline batch of 5,000 transactions showed 14/29 columns
drifted (48.3%, not flagged). The same batch replayed through Kafka with
`amount` scaled 5x flagged 15/29 (51.7%, `DRIFT DETECTED`); the `amount` drift
score rose from 0.018 to 1.72. The baseline sits near the threshold because
the replayed batch is the dataset's first transactions, so the demo is a
near-threshold flip caused by one column. Details:
[`docs/monitoring.md`](docs/monitoring.md).

## Roadmap

Done:

- Fixed history-dependent features being computed from only the current batch.
- Serving reads Redis directly; p99 improved 3-10x.
- Retrained the LSTM at full scale (locally); added LightGBM; error analysis
  of the recall ceiling; gateway latency profile.

Open:

1. Fixed-rate latency test on Linux with a separate load generator.
2. Sequence-aware shadow/canary path so the LSTM can compete for production;
   error analysis of the LSTM by fraud pattern.
3. Hyperparameter search for Random Forest and the LSTM (configs are fixed).
4. Alert on drift instead of only logging it.
5. SageMaker run of the LSTM (needs a PyTorch entry script and cost approval).

## Cost

The only paid component, AWS SageMaker training, stayed within budget: one
Random Forest job (about $0.07 estimated), no endpoint left running, and a
resource audit across three regions found no active endpoints, notebooks or
training jobs. Everything else runs self-hosted at zero cost.
