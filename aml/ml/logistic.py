"""Fit comparable Spark logistic models on the full prepared dataset."""
import argparse
import gc
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from aml.ml.metrics import evaluate
from prepare_ml import ROOT, BASE, RULES, CATS

SETS = {"A": BASE, "B": RULES, "C": BASE + RULES}


def pipeline(columns):
    cats = [c for c in columns if c in CATS]
    nums = [c for c in columns if c not in cats]
    stages, inputs, expressions = [], [], []
    for c in nums:
        expressions.append(f"coalesce(cast(`{c}` as double), 0D) as `x_{c}`")
        inputs.append("x_" + c)
        if c in BASE:
            expressions.append(f"cast(`{c}` is null as double) as `na_{c}`")
            inputs.append("na_" + c)
    stages.append(SQLTransformer(statement="SELECT *, " + ", ".join(expressions) + " FROM __THIS__"))
    if cats:
        ids = [c + "_id" for c in cats]
        vectors = [c + "_vec" for c in cats]
        stages += [StringIndexer(inputCols=cats, outputCols=ids, handleInvalid="keep"),
                   OneHotEncoder(inputCols=ids, outputCols=vectors, dropLast=False)]
        inputs += vectors
    stages += [VectorAssembler(inputCols=inputs, outputCol="features"),
               LogisticRegression(labelCol="target", regParam=0.0001, elasticNetParam=0.0,
                                  standardization=True, maxIter=40, maxBlockSizeInMB=1.0)]
    return Pipeline(stages=stages)


def population(df, expected, start, end):
    n, pos, valid = df.selectExpr("count(*)", "sum(target)",
        f"count_if(target in (0,1) and event_time >= timestamp '{start}' "
        f"and event_time < timestamp '{end}')").first()
    if n != expected or valid != n or not n or not 0 < pos < n:
        raise ValueError(f"Check partition starting {start}: {n} rows, {pos} positives, {valid} valid")
    return n, pos


def train(spark, folder, sets, out):
    manifest = json.loads((folder / "manifest.json").read_text())
    if any(manifest[k] != v for k, v in SETS.items()):
        raise ValueError("Feature definitions differ from prepare_ml.py")
    def read(split):
        return spark.read.parquet(str(folder / "parquet" / ("split=" + split)))
    training, validation = read("train"), read("validation")
    counts = manifest["rows"]
    tr = population(training, counts["train"], "2022-11-01", "2023-06-01")
    n, pos = population(validation, counts["validation"], "2023-06-01", "2023-07-01")
    budget = manifest["benchmark"]["V2"]["alerts"]
    print(f"Train {tr}, validation {(n,pos)} (rows, positives), V2 budget {budget}", flush=True)
    for k in sets:
        cols = SETS[k]
        print(f"Fitting LR-{k} on {len(cols)} input columns ...", flush=True)
        fitted = pipeline(cols).fit(training.select("target", *cols))
        fitted.write().save(str(out / ("model_" + k)))
        scored = fitted.transform(validation.select("target", *cols)).select(
            vector_to_array("probability")[1].alias("score"), "target")
        groups = (scored.groupBy("score").agg(F.count("*"), F.sum("target"))
                  .orderBy(F.desc("score")).toLocalIterator())
        result = evaluate(groups, n, pos, budget)
        result.update(inputs=cols, iterations=fitted.stages[-1].summary.totalIterations,
                      train_rows=tr[0], validation_rows=n, validation_positives=pos)
        (out / (k + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False))
        print(f"LR-{k} average precision {result['average_precision']:.5f}")
        for name in ("one_percent", "v2_budget", "recall_75"):
            print(name, result[name], flush=True)
        del fitted, scored, groups
        spark.catalog.clearCache()
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed ml-full directory")
    parser.add_argument("--sets", choices=list(SETS), nargs="+", default=list(SETS))
    parser.add_argument("--low-memory", action="store_true",
                        help="Use one local worker, 2 GiB driver heap and small Parquet batches")
    args = parser.parse_args()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    root = ROOT / "artifacts"
    root.mkdir(exist_ok=True)
    out = Path(mkdtemp(prefix="lr-", dir=root))
    print("Models and reports:", out, flush=True)
    builder = SparkSession.builder.master("local[1]" if args.low_memory else "local[2]")
    if args.low_memory:
        # Set the heap before starting the JVM. Limit concurrent row group reads.
        builder = (builder.config("spark.driver.memory", "2g")
                   .config("spark.sql.parquet.columnarReaderBatchSize", "512")
                   .config("spark.sql.inMemoryColumnarStorage.batchSize", "1000")
                   .config("spark.memory.fraction", "0.45"))
    spark = (builder.appName("AML logistic baselines")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.sql.files.maxPartitionBytes", "16m").getOrCreate())
    try:
        spark.sparkContext.setLogLevel("ERROR")
        train(spark, args.folder.resolve(), list(dict.fromkeys(args.sets)), out)
    finally:
        spark.stop()
