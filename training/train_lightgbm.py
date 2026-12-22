"""Train a LightGBM (gradient-boosted trees) fraud classifier and log the run to MLflow.

Why: gradient boosting is usually the strongest family on tabular data like
these 29 engineered features. Random Forest averages many independent deep
trees; boosting builds trees one after another, each fixing the previous
trees' mistakes.

Class imbalance: no SMOTE. Unlike the other models, boosting is trained
UNWEIGHTED by default (`--scale-pos-weight 1`): measured on this dataset,
the "balanced" weight (~505) makes boosting unstable (train AUC-PR collapsed
to 0.07, validation AUC-PR peaked at tree 3 of 300), while weight 1 reached
validation AUC-PR ~0.61. AUC-PR only measures ranking, and the operating
threshold is picked on validation to hit the FPR target, so unweighted
training does not give up recall. See docs/model_comparison.md.

Early stopping uses the VALIDATION split (average precision, the same
quantity as AUC-PR). The test split is never seen during training or
stopping, and the decision threshold is picked on validation by
`evaluate_model`, exactly like the other models.

Usage:
    python training/train_lightgbm.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.data_prep import (  # noqa: E402
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    evaluate_model,
    load_dataset,
    prepare_splits,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=MLFLOW_TRACKING_URI)
    parser.add_argument("--experiment-name", default=MLFLOW_EXPERIMENT_NAME)
    parser.add_argument("--fpr-target", type=float, default=0.02)
    parser.add_argument("--n-estimators", type=int, default=2000)  # upper bound; early stopping decides
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-child-samples", type=int, default=50)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--scale-pos-weight", type=float, default=1.0)
    parser.add_argument("--run-name", default="lightgbm")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    print("loading dataset + preparing chronological splits...")
    df = load_dataset()
    X_train, y_train, X_val, y_val, X_test, y_test, _ = prepare_splits(df)

    pos_weight = args.scale_pos_weight

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(
            {
                "model_type": "LGBMClassifier",
                "class_imbalance_strategy": f"scale_pos_weight={args.scale_pos_weight}",
                "scale_pos_weight": pos_weight,
                "learning_rate": args.learning_rate,
                "num_leaves": args.num_leaves,
                "min_child_samples": args.min_child_samples,
                "early_stopping_rounds": args.early_stopping_rounds,
                "n_features": X_train.shape[1],
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "test_rows": len(X_test),
                "fpr_target": args.fpr_target,
            }
        )

        print(f"training on {len(X_train):,} rows (scale_pos_weight={pos_weight:.1f})...")
        start = time.time()
        model = lgb.LGBMClassifier(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            num_leaves=args.num_leaves,
            min_child_samples=args.min_child_samples,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            n_jobs=-1,
            random_state=42,
            metric="average_precision",  # ONLY this metric: the default binary_logloss rises at once under scale_pos_weight~500 and would stop training after ~2 trees
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(args.early_stopping_rounds, first_metric_only=True, verbose=False)],
        )
        train_seconds = time.time() - start
        mlflow.log_metric("train_seconds", train_seconds)
        mlflow.log_metric("best_iteration", model.best_iteration_)

        val_score = model.predict_proba(X_val)[:, 1]
        test_score = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_model(
            y_val.to_numpy(), val_score, y_test.to_numpy(), test_score, args.fpr_target
        )
        mlflow.log_metrics(metrics)
        mlflow.lightgbm.log_model(model, artifact_path="model")

        print(f"trained in {train_seconds:.1f}s, best_iteration={model.best_iteration_}")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
