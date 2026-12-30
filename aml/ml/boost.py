"""LightGBM matched comparison on train and June only."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

from aml.ml.transaction_inputs import BEHAVIOR, FLOW, RULES, VERSION, feature_sets

ROOT = Path(__file__).resolve().parents[2]


def prepare(folder, source, tmp, v3=False):
    from pyspark.sql import SparkSession, functions as F
    from aml.ml.logistic import SETS, population
    from prepare_ml import CATS
    from aml.validation.inputs import EXTRA, recover, attach
    from aml.ml.audit import positive_types

    manifest = json.loads((folder/"manifest.json").read_text())
    if manifest["C"] != SETS["C"]:
        raise ValueError("Incompatible feature manifest")
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[1]").appName("AML matched export")
             .config("spark.driver.memory", "2g").config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.sql.files.maxPartitionBytes", "16m").getOrCreate())
    if not (set(BEHAVIOR) <= set(SETS["A"]) and set(RULES) <= set(SETS["B"]) and FLOW == EXTRA):
        raise ValueError("Transaction input schema changed")
    a, b = feature_sets()["A"], feature_sets()["B"]
    info = dict(sets=feature_sets(), cats={})
    if v3:
        from aml.features_v3 import designs, NAMES
        info.update(sets=designs(a), v3=True)
        b = NAMES
    try:
        extra = recover(spark, source, tmp, manifest["config"], v3=v3)
        for part, start, end in (("train", "2022-11-01", "2023-06-01"),
                                 ("validation", "2023-06-01", "2023-07-01")):
            df = spark.read.parquet(str(folder/"parquet"/("split="+part)))
            info[part] = population(df, manifest["rows"][part], start, end)
            if part == "train":
                for c in CATS:
                    info["cats"][c] = sorted(r[0] for r in df.select(c).distinct().collect()
                                              if r[0] is not None)
            selected = df.select("transaction_id", "event_time", "target", *BEHAVIOR, *RULES)
            data = attach(selected, extra, info[part][0])
            data.select("transaction_id", "target", F.date_format("event_time","yyyyMM").alias("_month"), *[
                (F.col(c) if c in CATS else F.col(c).cast("float")).alias(c)
                for c in a+b]).write.parquet(str(tmp/part))
    finally:
        spark.stop()
    info["types"] = positive_types(source/"SAML-D.csv")
    (tmp/"info.json").write_text(json.dumps(info))


def matrix(tmp, part, cols, info):
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    n, p = info[part]
    x = np.memmap(tmp/(part+".bin"), mode="w+", dtype="float32", shape=(n, len(cols)))
    y = np.empty(n, dtype="uint8")
    types = info["types"]
    kinds = []
    offset = 0
    for path in sorted((tmp/part).glob("*.parquet")):
        fields = cols + ["target"] + (["transaction_id"] if part == "validation" else [])
        for batch in pq.ParquetFile(path).iter_batches(32768, columns=fields, use_threads=False):
            frame = batch.to_pandas(use_threads=False)
            for c, levels in info["cats"].items():
                if c in cols:
                    frame[c] = pd.Categorical(frame[c], categories=levels).codes
            end = offset + len(frame)
            x[offset:end] = frame[cols].to_numpy(dtype="float32")
            y[offset:end] = frame.target
            if part == "validation":
                labels = frame.transaction_id.map(types)
                if not (labels.notna() == frame.target.eq(1)).all():
                    raise ValueError("June labels differ from source")
                kinds.extend(labels.fillna("").tolist())
            offset = end
    if offset != n or y.sum() != p or (part == "validation" and len(types) != p):
        raise ValueError("Population mismatch")
    x.flush()
    return x, y, kinds


def fit(tmp, out, key):
    import lightgbm as lgb
    from aml.ml.operating import report

    info = json.loads((tmp/"info.json").read_text())
    cols = info["sets"][key]
    print("Training", key, len(cols), "inputs", flush=True)
    x, y, _ = matrix(tmp, "train", cols, info)
    params = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=100,
                  max_bin=63, num_threads=2, force_col_wise=True, histogram_pool_size=128,
                  deterministic=True, seed=42, verbosity=-1)
    if info.get("v3"):
        params["max_delta_step"] = 1
    data = lgb.Dataset(x, label=y, feature_name=cols,
                       categorical_feature=[c for c in cols if c in info["cats"]])
    model = lgb.train(params, data, num_boost_round=200)
    model.save_model(str(out/(key+".txt")))
    del data, x, y
    gc.collect()
    x, y, kinds = matrix(tmp, "validation", cols, info)
    scores = model.predict(x, num_threads=2)
    ap, points, detail, curve = report(y, scores, kinds)
    points.to_csv(out/(key+"_points.csv"))
    detail.to_csv(out/(key+"_typologies.csv"))
    curve.to_csv(out/(key+"_pr.csv.gz"), index=False)
    (out/(key+".json")).write_text(json.dumps(dict(version="bounded-v3" if info.get("v3") else VERSION, ap=ap, features=cols, params=params,
        rounds=200, categories=info["cats"] if key != "B" else {},
        train=info["train"], validation=info["validation"]), indent=2))
    print(key, "AP", round(ap, 6), flush=True)
    print(points.iloc[:9][["alerts","tp","fp","fn","precision","recall"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent/"Data")
    parser.add_argument("--sets", choices=list("ABC"), nargs="+", default=["A"])
    parser.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--v3", action="store_true", help="Capped baseline and five cumulative V3 models")
    args = parser.parse_args()
    if args.v3:
        args.sets = ["baseline","v3A","v3B","v3C","v3D","v3E"]
    if args.export:
        prepare(args.folder, args.source, args.export, args.v3)
    else:
        import lightgbm, pyarrow
        root = ROOT/"artifacts"
        root.mkdir(exist_ok=True)
        out = Path(mkdtemp(prefix="boost-v3-" if args.v3 else "boost-tx-", dir=root))
        print("Output:", out, flush=True)
        with TemporaryDirectory(dir=out) as work:
            subprocess.run([sys.executable, "-m", "aml.ml.boost", str(args.folder.resolve()),
                            "--source", str(args.source.resolve()), "--export", work] + (["--v3"] if args.v3 else []), check=True)
            for key in dict.fromkeys(args.sets):
                fit(Path(work), out, key)
        with ZipFile(out.with_suffix(".zip"), "w", ZIP_DEFLATED) as archive:
            for path in out.iterdir():
                if path.suffix in (".json", ".csv"):
                    archive.write(path, path.name)
        print("Aggregate reports:", out.with_suffix(".zip"))
