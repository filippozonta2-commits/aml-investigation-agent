"""Load a SAML-D CSV batch and reconcile records against Parquet."""
import sys
from pyspark.sql import SparkSession, functions as F


def ingest(spark, source, destination):
    raw = spark.read.csv(source, header=True, mode="FAILFAST")
    required = {"Sender_account", "Receiver_account", "Amount", "Date", "Time"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    invalid = ~F.coalesce(F.expr("try_cast(Amount AS decimal(24,8)) > 0"), F.lit(False))
    for name in required - {"Amount"}:
        invalid = invalid | (F.trim(F.coalesce(F.col(name), F.lit(""))) == "")
    batch = raw.withColumn("needs_review", invalid)
    before = raw.count()
    if not before:
        raise ValueError("Empty input")
    batch.write.mode("errorifexists").parquet(destination)
    saved = spark.read.parquet(destination)
    after, flagged = saved.selectExpr("count(*)", "count_if(needs_review)").first()
    if before != after:
        raise RuntimeError(f"Row mismatch: {before} -> {after}")
    return dict(source_rows=before, bronze_rows=after, needs_review=flagged)


if __name__ == "__main__":
    session = SparkSession.builder.master("local[2]").appName("SAML-D").getOrCreate()
    try:
        print(ingest(session, *sys.argv[1:]))
    finally:
        session.stop()
