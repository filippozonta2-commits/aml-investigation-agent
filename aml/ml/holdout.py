"""Freeze a single No Country model before opening July and August."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aml.ml.boost import ROOT
from aml.ml.robustness import FULL, DROP, CATS, encode, fixed_point

COLS = [c for c in FULL if c not in DROP["no_country"]]
HIGH = 0.13671340234634097
MEDIUM = 0.07514783267524687
PARAMS = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=100,
              max_bin=63, num_threads=2, force_col_wise=True, histogram_pool_size=128,
              deterministic=True, seed=42, verbosity=-1, max_delta_step=1)
TRAIN_POSITIVES = 7366
SIZES = {"train":6340134, "validation":897243, "test":1558821}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder, tmp, test):
    from pyspark.sql import SparkSession, functions as F
    from aml.validation.inputs import recover, attach
    from aml.ml.transaction_inputs import BEHAVIOR
    from prepare_ml import BASE
    meta = json.loads((folder/"manifest.json").read_text())
    if meta["A"] != BASE or any(meta["rows"][k] != v for k,v in SIZES.items()):
        raise ValueError("Expected the original full build")
    os.environ.setdefault("SPARK_LOCAL_IP","127.0.0.1")
    spark = (SparkSession.builder.master("local[1]").appName("Frozen V3")
             .config("spark.driver.memory","2g").config("spark.sql.session.timeZone","UTC")
             .config("spark.sql.shuffle.partitions","16")
             .config("spark.sql.files.maxPartitionBytes","16m").getOrCreate())
    try:
        extra = recover(spark,ROOT.parent/"Data",tmp,meta["config"],v3=True,holdout=test)
        splits = ["test"] if test else ["train","validation"]
        frames = []
        for split in splits:
            df = spark.read.parquet(str(folder/"parquet"/("split="+split)))
            frames.append(df.select("transaction_id","event_time","target","rules_triggered_count",*BEHAVIOR))
        data = frames[0] if test else frames[0].unionByName(frames[1])
        lower,upper = ("2023-07-01","2023-09-01") if test else ("2022-11-01","2023-07-01")
        data = data.where((F.col("event_time")>=F.lit(lower).cast("timestamp")) &
                          (F.col("event_time")<F.lit(upper).cast("timestamp")) &
                          F.col("target").isin(0,1))
        data = attach(data,extra,sum(SIZES[s] for s in splits))
        if not test:
            cats = {c:sorted(r[0] for r in data.select(c).distinct().collect() if r[0] is not None)
                    for c in CATS}
            (tmp/"cats.json").write_text(json.dumps(cats))
        data.select("transaction_id","event_time","target",
                    (F.col("rules_triggered_count")>0).alias("v2"),
                    *[F.col(c) if c in CATS else F.col(c).cast("float").alias(c)
                      for c in COLS]).write.parquet(str(tmp/"rows"))
    finally:
        spark.stop()


def batches(tmp):
    for path in sorted((tmp/"rows").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(32768,use_threads=False):
            yield batch.to_pandas(use_threads=False)


def freeze(tmp,out,manifest):
    cats = json.loads((tmp/"cats.json").read_text())
    n = SIZES["train"]+SIZES["validation"]
    x = np.memmap(tmp/"train.bin",mode="w+",dtype="float32",shape=(n,len(COLS)))
    y = np.empty(n,dtype="uint8")
    i = 0
    for df in batches(tmp):
        encode(df,cats,False)
        end = i+len(df)
        x[i:end] = df[COLS].to_numpy(dtype="float32")
        y[i:end] = df.target
        i = end
    if i != n or y.sum()!=TRAIN_POSITIVES:
        raise ValueError("Training population mismatch")
    data = lgb.Dataset(x,label=y,feature_name=COLS,categorical_feature=CATS)
    model = lgb.train(PARAMS,data,num_boost_round=200)
    model.save_model(str(out/"model.txt"))
    lock = dict(features=COLS,cats=cats,params=PARAMS,rounds=200,train_rows=n,
                high=HIGH,medium=MEDIUM,source="April 2023 no_country",train_end="2023-06-30",
                model_hash=digest(out/"model.txt"),manifest_hash=digest(manifest))
    (out/"frozen.json").write_text(json.dumps(lock,indent=2))


def metrics(df,period):
    y = df.target.to_numpy(dtype=int)
    s = df.score.to_numpy()
    if not np.isfinite(s).all() or not 0 < y.sum() < len(y):
        raise ValueError("Invalid holdout scores or labels")
    order = np.argsort(-s)
    ends = np.flatnonzero(np.r_[np.diff(s[order])!=0,True])
    tp = y[order].cumsum()[ends]
    ap = np.diff(np.r_[0,tp]) @ (tp/(ends+1))/y.sum()
    for policy,scores,cut in [("High",s,HIGH),("High+Medium",s,MEDIUM),
                              ("V2",df.v2.to_numpy(),1)]:
        yield dict(period=period,policy=policy,rows=len(y),positives=int(y.sum()),
                   ap=None if policy=="V2" else ap,brier=None if policy=="V2" else np.mean((s-y)**2),
                   **fixed_point(y,scores,cut))


def evaluate(tmp,out,manifest):
    lock = json.loads((out/"frozen.json").read_text())
    if (lock["model_hash"]!=digest(out/"model.txt") or lock["manifest_hash"]!=digest(manifest)
            or lock["features"]!=COLS or (lock["high"],lock["medium"])!=(HIGH,MEDIUM)):
        raise ValueError("Frozen inputs changed")
    model = lgb.Booster(model_file=str(out/"model.txt"))
    if model.feature_name()!=COLS:
        raise ValueError("Feature order mismatch")
    results = []
    for df in batches(tmp):
        encode(df,lock["cats"],False)
        scores = model.predict(df[COLS].to_numpy(dtype="float32"),num_threads=2)
        results.append(df[["transaction_id","event_time","v2","target"]].assign(score=scores))
    all_rows = pd.concat(results,ignore_index=True)
    if len(all_rows)!=SIZES["test"] or all_rows.transaction_id.nunique()!=len(all_rows):
        raise ValueError("Test reconciliation failed")
    periods = all_rows.event_time.dt.strftime("%Y-%m")
    if set(periods)!={"2023-07","2023-08"}:
        raise ValueError("Unexpected test months")
    rows = list(metrics(all_rows,"combined"))
    for month,frame in all_rows.groupby(periods):
        rows.extend(metrics(frame,month))
    table = pd.DataFrame(rows)
    table.to_csv(out/"summary.csv",index=False)
    all_rows["priority"] = np.select([all_rows.score>=HIGH,all_rows.score>=MEDIUM],
                                     ["High","Medium"],default="Low")
    all_rows.drop(columns="target").to_parquet(out/"scores.parquet",index=False)
    with ZipFile(out/"reports.zip","x",ZIP_DEFLATED) as z:
        z.write(out/"summary.csv","summary.csv")
    print(table.to_string(index=False))
    print("Reports:",out/"reports.zip")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--resume",action="store_true",help="Reuse frozen model after failed test export")
    parser.add_argument("--export",choices=["train","test"],help=argparse.SUPPRESS)
    parser.add_argument("--tmp",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    folder = args.folder.resolve()
    out = ROOT/"artifacts"/("frozen-"+folder.name)
    if args.export:
        export(folder,args.tmp,args.export=="test")
        sys.exit()
    if (out/"reports.zip").exists():
        sys.exit(f"Already evaluated. See {out}")
    frozen = (out/"frozen.json").exists()
    if frozen!=args.resume:
        sys.exit("Existing freeze requires --resume. For a fresh run omit --resume.")
    out.mkdir(parents=True,exist_ok=True)
    for stage in (["test"] if frozen else ["train","test"]):
        print("Stage:",stage,out,flush=True)
        with TemporaryDirectory(dir=out) as work:
            subprocess.run([sys.executable,"-m","aml.ml.holdout",str(folder),
                            "--export",stage,"--tmp",work],check=True)
            (freeze if stage=="train" else evaluate)(Path(work),out,folder/"manifest.json")
