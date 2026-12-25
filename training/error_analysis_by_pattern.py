"""Which injected fraud pattern does the production-style Random Forest miss?

Loads the latest local `random_forest` MLflow run, scores the chronological
test split, labels each fraud row with the generator pattern it came from
(A velocity burst / B geo / C new device; see data_generation/
generate_transactions.py inject_fraud), and prints recall per pattern plus
the false-positive rate needed to reach a given recall. Findings are written
up in docs/model_comparison.md ("Why recall stops near 86-88%").

    PYTHONPATH=.protobuf4 .venv-registry/Scripts/python training/error_analysis_by_pattern.py out.csv

Needs the MLflow server up (docker start fraud-mlflow). Read-only.
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, mlflow
from mlflow.tracking import MlflowClient
from training.data_prep import (load_dataset, time_split, compute_sentinel_fill_values, build_feature_matrix, MLFLOW_EXPERIMENT_NAME as N)
mlflow.set_tracking_uri("http://localhost:5000")
c=MlflowClient(); e=c.get_experiment_by_name(N)
runs=[r for r in c.search_runs([e.experiment_id],"tags.mlflow.runName = 'random_forest'",order_by=["attributes.start_time DESC"]) if r.data.tags.get("trained_via")!="sagemaker"]
r=runs[0]; thr=r.data.metrics["threshold"]; print("RF run",r.info.run_id[:8],"threshold",round(thr,4),"logged recall",round(r.data.metrics["recall"],4))
model=mlflow.sklearn.load_model(f"runs:/{r.info.run_id}/model")
df=load_dataset(); tr,va,te=time_split(df); fv=compute_sentinel_fill_values(tr)
X=build_feature_matrix(te,fv); score=model.predict_proba(X)[:,1]
te=te.reset_index(drop=True); te["score"]=score; te["hit"]=score>=thr
acc=pd.read_parquet("data/raw/accounts.parquet")[["account_id","home_city"]]
te=te.merge(acc,on="account_id",how="left")
f=te[te.is_fraud.astype(bool)].copy().sort_values(["account_id","timestamp"])
print("test fraud rows",len(f),"overall recall",round(f.hit.mean(),4))
# burst membership: another fraud row for same account within 600s
f["gap_prev"]=f.groupby("account_id")["timestamp"].diff().dt.total_seconds()
f["gap_next"]=-f.groupby("account_id")["timestamp"].diff(-1).dt.total_seconds()
burst=(f.gap_prev<=600)|(f.gap_next<=600)
newdev=f.device_id.str.contains("devFRAUD")
f["pattern"]=np.where(newdev,"C_new_device",np.where(burst,"A_velocity_burst",np.where(f.location!=f.home_city,"B_geo_far","B_geo_same_city")))
f["pos_in_burst"]=np.where(f.pattern=="A_velocity_burst",f.groupby("account_id").cumcount()+1,0)
print(f.groupby("pattern").agg(n=("hit","size"),recall=("hit","mean")).round(3))
a=f[f.pattern=="A_velocity_burst"]
print("burst recall by consecutive-position-in-account-fraud-seq (1=first seen):"); print(a.groupby(a.groupby("account_id").cumcount()+1).hit.agg(["size","mean"]).round(3).head(10))
print("score quantiles of missed fraud:",f[~f.hit].score.describe()[["25%","50%","75%","max"]].round(3).to_dict())
f.drop(columns=[c for c in f.columns if c not in ("pattern","hit","score","amount","merchant_category","location","home_city")]).to_csv(sys.argv[1],index=False)
from sklearn.metrics import roc_curve
y=te.is_fraud.astype(int).to_numpy(); s=te.score.to_numpy()
fpr,tpr,_=roc_curve(y,s)
for tgt in (0.86,0.88,0.90,0.92,0.94):
    i=np.argmax(tpr>=tgt); print(f"RF needs FPR={fpr[i]:.2%} for recall>={tgt:.0%}" if tpr[-1]>=tgt else f"never reaches {tgt:.0%}")
print("recall at FPR 1%/2%/3%/4%:",[round(float(tpr[np.searchsorted(fpr,x)]),3) for x in (0.01,0.02,0.03,0.04)])
trav=te[~te.is_fraud.astype(bool)]; print("legit rows away from home city:",f"{(trav.location!=trav.home_city).mean():.2%}")
