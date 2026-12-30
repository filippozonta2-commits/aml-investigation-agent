"""Create an immutable initial alert queue from frozen predictions."""
import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import lightgbm as lgb
import numpy as np
import pandas as pd

from aml.ml.holdout import ROOT, COLS, HIGH, MEDIUM, SIZES, digest, encode
from aml.ml.transaction_inputs import BEHAVIOR

ID = "transaction_id"
RULES = [f"AML{i:03}" for i in range(1,13)]
DETAIL = ["sender_account","receiver_account","origin","destination","amount_value",
          "product_code","payment_ccy","received_currency"]


def queue(scores):
    expected = np.select([scores.score>=HIGH,scores.score>=MEDIUM],
                         ["High","Medium"],default="Low")
    if (scores.isna().any().any() or not scores[ID].is_unique
            or not scores.score.between(0,1).all() or not (expected==scores.priority).all()):
        raise ValueError("Invalid score file or priority mismatch")
    return scores.loc[scores.priority!="Low"].copy()


def recover_rows(folder,tmp,alerts):
    from pyspark.sql import SparkSession, functions as F
    from aml.validation.inputs import recover, attach
    os.environ.setdefault("SPARK_LOCAL_IP","127.0.0.1")
    spark = (SparkSession.builder.master("local[1]").appName("AML evidence")
             .config("spark.driver.memory","2g").config("spark.sql.session.timeZone","UTC")
             .config("spark.sql.shuffle.partitions","16")
             .config("spark.sql.files.maxPartitionBytes","16m").getOrCreate())
    try:
        cfg = json.loads((folder/"manifest.json").read_text())["config"]
        keys = spark.createDataFrame([(v,) for v in alerts[ID]],[ID])
        flags = RULES+[r+"_missing" for r in RULES]
        base = (spark.read.parquet(str(folder/"parquet/split=test"))
                .select(ID,"event_time",*BEHAVIOR,*flags).join(F.broadcast(keys),ID))
        extra = recover(spark,ROOT.parent/"Data",tmp,cfg,v3=True,holdout=True,evidence=True)
        joined = attach(base,extra,len(alerts))
        joined.select(ID,"event_time",*DETAIL,*flags,
                      *[F.col(k).cast("float").alias(k) for k in COLS if k not in DETAIL]
                      ).write.parquet(str(tmp/"evidence"))
    finally:
        spark.stop()
    return pd.read_parquet(tmp/"evidence")


def explain(model,frame,lock):
    if model.feature_name()!=COLS or lock["features"]!=COLS:
        raise ValueError("Unexpected feature order")
    inputs = frame[COLS].copy()
    encode(inputs,lock["cats"],False)
    x = inputs.to_numpy(dtype="float32")
    scores = model.predict(x,num_threads=2)
    np.testing.assert_allclose(scores,frame.score,rtol=1e-9,atol=1e-12)
    values = model.predict(x,pred_contrib=True,num_threads=2)
    raw = model.predict(x,raw_score=True,num_threads=2)
    np.testing.assert_allclose(values.sum(axis=1),raw,rtol=1e-6,atol=1e-6)
    return values


def assemble(alerts,evidence,model,lock):
    frame = alerts.merge(evidence,on=[ID,"event_time"],validate="one_to_one")
    if len(frame)!=len(alerts):
        raise ValueError("Transaction IDs or timestamps changed")
    flags = frame[RULES]
    missing = frame[[k+"_missing" for k in RULES]]
    if (not flags.isin([0,1]).all().all() or not missing.isin([0,1]).all().all()
            or not flags.any(axis=1).eq(frame.v2).all()):
        raise ValueError("Rule reconciliation failed")
    shap = explain(model,frame,lock)
    fact = frame[[ID,"event_time",*DETAIL,"priority","score","v2"]].copy()
    fact.insert(0,"alert_id","ALT-"+fact[ID])
    fact["model_version"] = lock["model_hash"]
    fact["alert_status"] = "Open"
    fact["created_at"] = datetime.now(timezone.utc)
    for col,table in [("triggered_scenarios",flags),("missing_scenarios",missing)]:
        fact[col] = ["|".join(k for k,v in zip(RULES,row) if v) for row in table.to_numpy()]
    fact["top_risk_drivers"] = ["|".join(COLS[i] for i in np.argsort(-row)[:3] if row[i]>0)
                                for row in shap[:,:-1]]
    fact["base_margin"] = shap[:,-1]
    drivers = pd.DataFrame(shap[:,:-1],columns=COLS)
    drivers.insert(0,"alert_id",fact.alert_id)
    return fact.sort_values(["score",ID],ascending=[False,True]),drivers


def safe(value):
    if isinstance(value,str) and (value.startswith(("\t","\r","\n")) or
                                  value.lstrip().startswith(("=","+","-","@"))):
        return "'"+value
    return value


def run(folder):
    frozen = ROOT/"artifacts"/("frozen-"+folder.name)
    out = frozen/"alerts"
    if out.exists():
        raise FileExistsError(f"Existing queue preserved: {out}")
    lock = json.loads((frozen/"frozen.json").read_text())
    if (digest(frozen/"model.txt")!=lock["model_hash"] or
            digest(folder/"manifest.json")!=lock["manifest_hash"] or
            (lock["high"],lock["medium"])!=(HIGH,MEDIUM)):
        raise ValueError("Frozen inputs changed")
    scores = pd.read_parquet(frozen/"scores.parquet",columns=[ID,"event_time","score","priority","v2"])
    alerts = queue(scores)
    counts = alerts.priority.value_counts().to_dict()
    if len(scores)!=SIZES["test"] or counts!={"High":1735,"Medium":358}:
        raise ValueError(f"Unexpected frozen population: {counts}")
    del scores
    print("Reconciling",counts,flush=True)
    with TemporaryDirectory(dir=frozen) as work:
        tmp = Path(work)
        evidence = recover_rows(folder,tmp,alerts)
        model = lgb.Booster(model_file=str(frozen/"model.txt"))
        fact,drivers = assemble(alerts,evidence,model,lock)
        dest = tmp/"alerts"
        dest.mkdir()
        fact.to_parquet(dest/"fact_alert.parquet",index=False)
        drivers.to_parquet(dest/"shap.parquet",index=False)
        fact.apply(lambda col:col.map(safe)).to_csv(dest/"fact_alert.csv",index=False,
                                                     encoding="utf-8-sig",quoting=csv.QUOTE_ALL)
        summary = fact.groupby(["priority","product_code"]).agg(
            alerts=("alert_id","size"),rule_hits=("v2","sum")).reset_index()
        with ZipFile(dest/"reports.zip","w",ZIP_DEFLATED) as z:
            z.writestr("summary.csv",summary.to_csv(index=False))
        dest.rename(out)
    print(summary.to_string(index=False))
    print("Aggregate report:",out/"reports.zip")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    run(parser.parse_args().folder.resolve())
