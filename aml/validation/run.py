"""Controlled Spark LR refits on the existing train/validation partitions."""
import argparse
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorSlicer
from pyspark.ml.functions import vector_to_array
from pyspark.ml.stat import Correlation, Summarizer
from pyspark.sql import SparkSession, functions as F

from aml.ml.logistic import pipeline, population, SETS, ROOT
from aml.ml.metrics import evaluate
from aml.validation.design import GROUPS, PENALTY, diagnose, select
from aml.validation.inputs import EXTRA, attach, recover


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def fit_one(train, val, prep, estimator, name, names, std, corr, n, p, budget, out):
    indices, dropped = select(names, std, corr, name)
    slicer = VectorSlicer(inputCol="features", outputCol="selected", indices=indices)
    limit = 40 if name == "full40" else 150
    penalty = PENALTY.get(name, .0001)
    lr = (estimator.copy({}).setFeaturesCol("selected").setMaxIter(limit)
          .setTol(1e-6).setRegParam(penalty))
    print(f"Fitting {name}: {len(indices)} columns, maxIter={limit}", flush=True)
    model = lr.fit(slicer.transform(train).select("selected", "target"))
    summary = model.summary
    objective = list(summary.objectiveHistory)
    scored = model.transform(slicer.transform(val)).select(
        "target", vector_to_array("probability")[1].alias("score"))
    groups = (scored.groupBy("score").agg(F.count("*"), F.sum("target"))
              .orderBy(F.desc("score")).toLocalIterator())
    result = evaluate(groups, n, p, budget)
    result.update(experiment=name, iterations=summary.totalIterations,
                  at_limit=summary.totalIterations >= limit, penalty=penalty,
                  objective=objective, dropped=dropped, intercept=float(model.intercept),
                  coefficients={names[i]:float(v) for i,v in zip(indices, model.coefficients)})
    PipelineModel(prep.stages + [slicer, model]).write().save(str(out / ("model_"+name)))
    save(out / (name+".json"), result)
    print(f"{name} iterations={summary.totalIterations} at_limit={result['at_limit']} "
          f"AP={result['average_precision']:.6f} P@75={result['recall_75']['precision']:.4f} "
          f"FP@75={result['recall_75']['fp']} recall@1%={result['one_percent']['recall']:.4f}",
          flush=True)
    return result


def run(spark, folder, group, source, out, tmp):
    manifest = json.loads((folder/"manifest.json").read_text())
    if manifest["C"] != SETS["C"]:
        raise ValueError("Expected the original 68 feature definitions")
    train, val = [spark.read.parquet(str(folder/"parquet"/("split="+k)))
                  for k in ("train", "validation")]
    counts = manifest["rows"]
    nt, pt = population(train, counts["train"], "2022-11-01", "2023-06-01")
    n, p = population(val, counts["validation"], "2023-06-01", "2023-07-01")
    cols = list(SETS["C"])
    if group == "matched":
        print("Recovering upstream signals from batch 1", flush=True)
        extra = recover(spark, source, tmp, manifest["config"])
        train, val = attach(train, extra, nt), attach(val, extra, n)
        cols.extend(EXTRA)
    stages = pipeline(cols).getStages()
    prep = Pipeline(stages=stages[:-1]).fit(train.select(*cols))

    def encode(df):
        return (prep.transform(df.select("target", *cols)).select("features", "target")
                .persist(StorageLevel.DISK_ONLY))

    train, val = encode(train), encode(val)
    attrs = train.schema["features"].metadata["ml_attr"]["attrs"]
    names = [a["name"] for a in sorted((a for vs in attrs.values() for a in vs), key=lambda a:a["idx"])]
    print("Training-only variance and correlation checks", flush=True)
    std = train.select(Summarizer.std(F.col("features"))).first()[0].toArray()
    corr = Correlation.corr(train, "features", "pearson").first()[0].toArray()
    report = diagnose(names, std, corr)
    report.update(group=group, train_rows=nt, train_positives=pt, validation_rows=n,
                  validation_positives=p, input_columns=cols)
    save(out/"design.json", report)
    results = {}
    for name in GROUPS[group]:
        results[name] = fit_one(train, val, prep, stages[-1], name, names, std, corr, n, p,
                                manifest["benchmark"]["V2"]["alerts"], out)
        gc.collect()
    if group == "check":
        a, b = results["full40"], results["full150"]
        change = {k:abs(b["coefficients"][k]-v) for k,v in a["coefficients"].items()}
        save(out/"change.json", dict(delta_ap=b["average_precision"]-a["average_precision"],
             delta_objective=b["objective"][-1]-a["objective"][-1],
             abs_coefficient_changes=change))
    train.unpersist()
    val.unpersist()
    archive = out.with_suffix(".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for f in out.glob("*.json"):
            z.write(f, f.name)
    print("Aggregate reports:", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--group", choices=GROUPS, default="check")
    parser.add_argument("--source", type=Path, default=ROOT.parent/"Data")
    args = parser.parse_args()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    root = ROOT/"artifacts"
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix="validation-"+args.group+"-", dir=root))
    print("Output:", out, flush=True)
    session = (SparkSession.builder.master("local[1]").appName("AML LR validation")
               .config("spark.driver.memory","2g").config("spark.memory.fraction","0.45")
               .config("spark.sql.parquet.columnarReaderBatchSize","512")
               .config("spark.sql.files.maxPartitionBytes","16m")
               .config("spark.sql.session.timeZone","UTC")
               .config("spark.sql.shuffle.partitions","16").getOrCreate())
    try:
        session.sparkContext.setLogLevel("ERROR")
        with TemporaryDirectory(dir=out) as tmp:
            run(session, args.folder.resolve(), args.group, args.source.resolve(), out, Path(tmp))
    finally:
        session.stop()
