"""Measure first-pair interactions on train and validation. Run python -m aml.interactions."""
import argparse
import csv
import os
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

from pyspark import StorageLevel
from pyspark.sql import SparkSession, Window, functions as F

from aml.eda import ROOT, load_data
from aml.geography import dimension

START, TRAIN, VALID, END = "2022-10-01", "2022-11-01", "2023-06-01", "2023-07-01"
NAMES = ["first_pair", "new_product", "cross_border", "high_amount", "new_receiver",
         "conversion", "destination_score_6", "cash_deposit", "low_activity"]


def first(*keys):
    return F.col("ts") == F.min("ts").over(Window.partitionBy(*keys))


def signals(data, thresholds, countries):
    prior = Window.partitionBy("src").orderBy(F.col("ts").cast("long")).rangeBetween(
        Window.unboundedPreceding, -1)
    enriched = (data.withColumn("pair", first("src", "dst"))
                .withColumn("new_product", first("src", "product"))
                .withColumn("new_receiver", first("dst"))
                .withColumn("low_activity", F.count("*").over(prior) < 5)
                .where(F.col("ts") >= TRAIN)
                .join(F.broadcast(thresholds), ["product", "currency"], "left")
                .join(F.broadcast(countries), "destination", "left"))
    return enriched.select(
        F.when(F.col("ts") < VALID, "train").otherwise("validation").alias("split"),
        "y", F.col("pair").alias("first_pair"), "new_product",
        (F.col("origin") != F.col("destination")).alias("cross_border"),
        (F.col("amount") > F.col("p95")).alias("high_amount"), "new_receiver",
        (F.col("currency") != F.col("received_currency")).alias("conversion"),
        (F.col("score") >= 6).alias("destination_score_6"),
        (F.lower("product") == "cash deposit").alias("cash_deposit"), "low_activity")


def ratio(a, b):
    return round(a / b, 8) if b else None


def summarize(flags):
    expressions = [F.count("*").alias("n"), F.sum("y").alias("positive")]
    for name in NAMES:
        hit = F.col("first_pair") & F.col(name)
        expressions.extend([F.count_if(hit).alias(name),
                            F.count_if(hit & (F.col("y") == 1)).alias(name + "_tp"),
                            F.count_if(hit.isNull()).alias(name + "_missing")])
    for row in flags.groupBy("split").agg(*expressions).orderBy("split").collect():
        n, pos = row.n, row.positive
        for name in NAMES:
            alerts, tp = row[name], row[name + "_tp"]
            fp = alerts - tp
            yield dict(split=row.split, rule=name if name == "first_pair" else "pair+" + name,
                       transactions=n, positives=pos, unknown=row[name + "_missing"],
                       alerts=alerts, tp=tp, fp=fp, fn=pos-tp, tn=n-pos-fp,
                       alert_rate=ratio(alerts, n), precision=ratio(tp, alerts),
                       recall=ratio(tp, pos), lift=ratio(tp*n, alerts*pos),
                       fp_removed=row.first_pair-row.first_pair_tp-fp,
                       tp_lost=row.first_pair_tp-tp)


def run(spark, source, out):
    print("Reading October through June ...", flush=True)
    raw = load_data(spark, source / "SAML-D.csv").drop("typology")
    if raw.filter("ts is null").take(1):
        raise ValueError("Unparseable timestamp")
    data = raw.where((F.col("ts") >= START) & (F.col("ts") < END)).persist(StorageLevel.DISK_ONLY)
    if data.na.drop().count() != data.count() or data.where("amount <= 0").take(1):
        raise ValueError("Invalid fields in exploration period")
    risk = spark.read.csv(str(source / "country_risk.csv"), header=True, mode="FAILFAST")
    countries = dimension(risk).selectExpr("country_key as destination", "overall_risk_score as score")
    print("Estimating product/currency P95 on training only ...", flush=True)
    thresholds = (data.where((F.col("ts") >= TRAIN) & (F.col("ts") < VALID))
                  .groupBy("product", "currency").agg(F.count("*").alias("support"),
                      F.percentile_approx("amount", 0.95, 10000).alias("p95"))
                  .where("support >= 100").cache())
    with (out / "thresholds.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(thresholds.columns)
        writer.writerows(thresholds.orderBy("product", "currency").collect())
    print("Computing history and interactions ...", flush=True)
    rows = list(summarize(signals(data, thresholds, countries)))
    if len(rows) != 2 * len(NAMES):
        raise ValueError("Expected both training and validation transactions")
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("June validation: rule, alerts, TP, FP, precision, recall, lift")
    for r in rows:
        if r["split"] == "validation":
            print(*(r[k] for k in ("rule", "alerts", "tp", "fp", "precision", "recall", "lift")))
    with ZipFile(out.with_suffix(".zip"), "x", ZIP_DEFLATED) as archive:
        for file in out.glob("*.csv"):
            archive.write(file, file.name)
    print("Reports:", out.with_suffix(".zip"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Data")
    args = parser.parse_args()
    root = ROOT / "data"
    root.mkdir(exist_ok=True)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    session = (SparkSession.builder.master("local[2]").appName("AML interactions")
               .config("spark.sql.shuffle.partitions", "64")
               .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    try:
        session.sparkContext.setLogLevel("ERROR")
        run(session, args.source.resolve(), Path(mkdtemp(prefix="interactions-", dir=root)))
    finally:
        session.stop()
