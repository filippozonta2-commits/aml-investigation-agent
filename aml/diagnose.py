"""Read-only diagnostics for an existing local SAML-D sample."""
import argparse
import os
from pathlib import Path
from pyspark.sql import SparkSession, functions as F


def latest():
    root = Path(__file__).resolve().parents[1] / "data"
    runs = [p for p in root.glob("sample-*/run") if (p / "monitoring/summary/_SUCCESS").exists()]
    if not runs:
        raise SystemExit("No completed local sample found. Supply the run directory.")
    return max(runs, key=lambda p: (p / "monitoring/summary/_SUCCESS").stat().st_mtime)


def diagnose(spark, folder):
    print("Run:", folder, flush=True)
    key = "transaction_id"

    def read(path):
        return spark.read.parquet(str(folder / path))

    bronze = read("bronze").select(key, "Is_laundering", "Laundering_type",
                                   "Sender_account", "Receiver_account", "product_code")
    labels = read("transaction_labels")
    decisions = read("monitoring/decisions")
    review = read("gold/review").select(key)
    alerts = read("monitoring/alerts").select(key)
    for name, df in [("bronze", bronze), ("labels", labels), ("decisions", decisions),
                     ("review", review), ("alerts", alerts)]:
        n, unique = df.agg(F.count("*"), F.countDistinct(key)).first()
        print(name, n, "unique IDs", unique, flush=True)
        if n != unique:
            raise ValueError(f"Null or duplicate ID in {name}")

    def reconcile(left, right, cols, title):
        a, b = left.select(*cols), right.select(*cols)
        if a.exceptAll(b).unionByName(b.exceptAll(a)).take(1):
            raise ValueError(f"Mismatch: {title}")

    reconcile(bronze, labels, [key, "Is_laundering", "Laundering_type"], "labels")
    reconcile(bronze, decisions.select(key).unionByName(review), [key], "population")
    identifiers = [key, "Sender_account", "Receiver_account", "product_code"]
    reconcile(bronze.join(review, key, "left_anti"), decisions, identifiers, "accounts and products")
    if labels.where("Is_laundering IS NULL OR Is_laundering NOT IN ('0','1')").take(1):
        raise ValueError("Invalid labels")
    scored = (decisions.join(labels, key)
              .withColumn("y", F.col("Is_laundering").cast("int"))
              .withColumn("alert", F.expr("exists(checks, x -> x.status = 'hit')")).cache())
    reconcile(scored.where("alert"), alerts, [key], "alerts")
    print("Reconciliation OK. Time range and outcomes by label")
    scored.groupBy("y").agg(F.count("*").alias("rows"), F.count_if("alert").alias("alerts"),
                            F.min("event_time"), F.max("event_time")).show(truncate=False)
    print("Positive transactions by typology and product")
    scored.where("y=1").groupBy("Laundering_type", "product_code").agg(
        F.count("*").alias("rows"), F.count_if("alert").alias("detected")).orderBy(
            F.desc("rows")).show(100, False)
    print("Rule coverage and observed values by label")
    checks = scored.select("y", F.explode("checks").alias("c")).select("y", "c.*")
    checks.groupBy("scenario", "y", "threshold").agg(
        *[F.count_if(F.col("status") == status).alias(status)
          for status in ("hit", "clear", "missing", "excluded")],
        F.round(F.percentile_approx("observed", 0.5), 3).alias("median"),
        F.round(F.percentile_approx("observed", 0.95), 3).alias("p95"),
        F.round(F.max("observed"), 3).alias("max")).orderBy("scenario", "y").show(100, False)
    print("Prior activity on positive transactions")
    scored.where("y=1").select(key).join(read("gold/features"), key).selectExpr(
        "count_if(sent_count_24h=0) as no_prior_sent_24h",
        "count_if(received_count_24h=0) as no_prior_received_24h",
        "count_if(unseen_pair_30d) as unseen_pair_30d",
        "count_if(new_product_flag_30d) as new_product_30d").show(truncate=False)
    scored.unpersist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    folder = args.folder or latest()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    session = (SparkSession.builder.master("local[2]").appName("AML diagnostics")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    try:
        session.sparkContext.setLogLevel("ERROR")
        diagnose(session, folder)
    finally:
        session.stop()
