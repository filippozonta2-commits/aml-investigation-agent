"""Controlled V3-E refits and expanding monthly backtests through June."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from aml.features_v3 import GROUPS, designs
from aml.ml.boost import ROOT
from aml.ml.operating import report
from aml.ml.transaction_inputs import feature_sets

FULL = designs(feature_sets()["A"])["v3E"]
PAIR = GROUPS[0] + ["pair_count_30d", "unseen_pair_30d", "reverse_transfer", "reverse_7d", "reverse_30d"]
NETWORK = GROUPS[1] + ["distinct_receivers_24h", "distinct_senders_24h", "reverse_transfer"]
CASH = PAIR + ["shared_sources_30d", "fanin_7d", "fanin_30d", "distinct_senders_24h",
               "received_count_24h", "received_7d", "received_30d"]
DROP = {"full": [], "no_pair": PAIR, "no_network": NETWORK,
        "no_country": ["destination_score", "destination_unmapped"], "cash_mask": []}
CATS = ["product_code", "payment_ccy"]


def batches(tmp, month, train, fields):
    part = "validation" if not train and month == "202306" else "train"
    for path in sorted((tmp/part).glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(32768, columns=fields+["_month"], use_threads=False):
            df = batch.to_pandas(use_threads=False)
            dates = df.pop("_month")
            keep = dates.lt(month) if train else dates.eq(month)
            if keep.any():
                yield df.loc[keep].copy()


def census(tmp, month, train):
    levels = {c:set() for c in CATS}
    n = p = 0
    for df in batches(tmp, month, train, CATS+["target"]):
        n += len(df)
        p += int(df.target.sum())
        for c in CATS:
            levels[c].update(df[c].dropna())
    if not 0 < p < n:
        raise ValueError("Invalid monthly population")
    return [n,p], {c:sorted(v) for c,v in levels.items()}


def encode(df, cats, mask):
    if mask:
        df.loc[df.product_code.isin(["CW","CD"]), CASH] = np.nan
    for c in CATS:
        df[c] = pd.Categorical(df[c], categories=cats[c]).codes


def read(tmp, month, train, cols, cats, counts, mask, types):
    n,p = counts
    x = np.memmap(tmp/"matrix.bin", mode="w+", dtype="float32", shape=(n,len(cols)))
    y = np.empty(n,dtype="uint8")
    kinds = []
    offset = 0
    june = not train and month == "202306"
    fields = cols+["target"]+(["transaction_id"] if june else [])
    for df in batches(tmp,month,train,fields):
        if june:
            labels = df.transaction_id.map(types)
            if not (labels.notna() == df.target.eq(1)).all():
                raise ValueError("June label mismatch")
            kinds.extend(labels.fillna("").tolist())
        encode(df,cats,mask)
        end = offset+len(df)
        x[offset:end] = df[cols].to_numpy(dtype="float32")
        y[offset:end] = df.target
        offset = end
    if offset != n or y.sum() != p or (june and len(types)!=p):
        raise ValueError("Export count mismatch")
    x.flush()
    return x,y,kinds


def fixed_point(y, score, threshold):
    hit = score >= threshold
    alerts = int(hit.sum())
    tp = int(y[hit].sum())
    return dict(threshold=threshold, alerts=alerts, tp=tp, fp=alerts-tp,
                fn=int(y.sum())-tp, alert_rate=alerts/len(y),
                precision=tp/alerts if alerts else None, recall=tp/int(y.sum()))


def study(tmp,out,months,country=False):
    if country and list(months) != ["202304","202305","202306"]:
        raise ValueError("Country comparison requires April, May and June in order")
    thresholds, fixed = {}, []
    info = json.loads((tmp/"info.json").read_text())
    if info["sets"]["v3E"] != FULL:
        raise ValueError("Unexpected design")
    params = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=100,
                  max_bin=63, num_threads=2, force_col_wise=True, histogram_pool_size=128,
                  deterministic=True, seed=42, verbosity=-1, max_delta_step=1)
    rows = []
    for month in months:
        tr,cats = census(tmp,month,True)
        va,_ = census(tmp,month,False)
        june = month=="202306"
        if june and (tr!=info["train"] or va!=info["validation"] or cats!=info["cats"]):
            raise ValueError("June population or category drift")
        variants = ["full","no_country"] if country else (DROP if june else ["full"])
        for name in variants:
            key = month+"_"+name
            cols = [c for c in FULL if c not in DROP[name]]
            print("Training",key,len(cols),"features",tr,va,flush=True)
            args = cols,cats
            x,y,_ = read(tmp,month,True,*args,tr,name=="cash_mask",info["types"])
            data = lgb.Dataset(x,label=y,feature_name=cols,categorical_feature=CATS)
            model = lgb.train(params,data,num_boost_round=200)
            del data,x,y
            gc.collect()
            x,y,kinds = read(tmp,month,False,*args,va,name=="cash_mask",info["types"])
            score = model.predict(x,num_threads=2)
            del x,model
            ap,points,detail,curve = report(y,score,kinds if june else np.full(len(y),"all"))
            del curve
            if country:
                for policy in ("best_f2", "recall_90"):
                    if month == "202304":
                        thresholds[name,policy] = float(points.loc[policy,"threshold"])
                    fixed.append(dict(run=key,policy=policy,reference="202304",
                                      **fixed_point(y,score,thresholds[name,policy])))
                pd.DataFrame(fixed).to_csv(out/"fixed_april.csv",index=False)
            points.to_csv(out/(key+"_points.csv"))
            if june:
                detail.to_csv(out/(key+"_typologies.csv"))
            row = dict(run=key,features=len(cols),train=tr[0],rows=va[0],positives=va[1],ap=ap,
                       brier=np.mean((score-y)**2),precision90=points.loc["recall_90","precision"],
                       fp90=int(points.loc["recall_90","fp"]),recall90=points.loc["recall_90","recall"],
                       recall_at_1pct=points.loc["budget_10_per_mille","recall"])
            rows.append(row)
            print(row,flush=True)
            pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    (out/"design.json").write_text(json.dumps(dict(inputs=FULL,drop=DROP,cash_mask=CASH,
        params=params,rounds=200),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--source",type=Path,default=ROOT.parent/"Data")
    parser.add_argument("--group",choices=["all","ablation","time","country"],default="all")
    args = parser.parse_args()
    months = {"ablation":["202306"],"time":["202304","202305"]}
    months["country"] = months["time"]+months["ablation"]
    root = ROOT/"artifacts"
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix="robustness-",dir=root))
    print("Output",out,flush=True)
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run([sys.executable,"-m","aml.ml.boost",str(args.folder.resolve()),
                        "--source",str(args.source.resolve()),"--export",tmp,"--v3"],check=True)
        study(Path(tmp),out,months.get(args.group,months["ablation"]+months["time"]),country=args.group=="country")
    with ZipFile(out.with_suffix(".zip"),"w",ZIP_DEFLATED) as archive:
        for path in out.iterdir():
            archive.write(path,path.name)
    print("Aggregate reports",out.with_suffix(".zip"))
