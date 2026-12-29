"""Load a SAML-D CSV batch and reconcile records against Parquet."""
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from aml.products import index_csv, LABELS, META
from pyspark.sql import Window
from pyspark.sql import SparkSession, functions as F


def ingest(spark, source, destination, batch_id=0):
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "indexed.csv")
        before = index_csv(source, path, int(batch_id))
        return write_batch(spark, path, destination, before)


def write_batch(spark, source, destination, before):
    raw = spark.read.csv(source, header=True, escape='"', mode="FAILFAST")
    required = {"Sender_account", "Receiver_account", "Amount", "Date", "Time"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    invalid = ~F.coalesce(F.expr("try_cast(Amount AS decimal(24,8)) > 0"), F.lit(False))
    for name in required - {"Amount"}:
        invalid = invalid | (F.trim(F.coalesce(F.col(name), F.lit(""))) == "")
    fields = sorted(set(raw.columns) - set(LABELS + META))
    digest = F.sha2(F.to_json(F.struct(*fields), {"ignoreNullFields": "false"}), 256)
    batch = (raw.withColumn("needs_review", invalid | (F.col("product_code") == "UN"))
             .withColumn("transaction_hash", digest)
             .withColumn("ingestion_timestamp", F.current_timestamp())
             .withColumn("is_potential_duplicate",
                         F.count("*").over(Window.partitionBy("transaction_hash")) > 1))
    batch.write.parquet(destination)
    saved = spark.read.parquet(destination)
    after, unique, flagged = saved.selectExpr(
        "count(*)", "count(distinct transaction_id)", "count_if(needs_review)").first()
    if before != after or unique != before:
        raise RuntimeError(f"Rows or IDs mismatch: {before}, {after}, {unique}")
    return dict(source_rows=before, bronze_rows=after, needs_review=flagged)


if __name__ == "__main__":
    session = SparkSession.builder.master("local[2]").appName("SAML-D").getOrCreate()
    try:
        print(ingest(session, *sys.argv[1:]))
    finally:
        session.stop()
