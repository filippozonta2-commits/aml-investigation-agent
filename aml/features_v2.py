"""Append point-in-time features to an existing Gold snapshot without changing V1."""
import argparse
import os
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F
from aml.diagnose import latest
from aml.geography import key

S, R = "Sender_account", "Receiver_account"
C = F.col


def prior(*keys):
    return Window.partitionBy(*keys).orderBy("_t").rangeBetween(Window.unboundedPreceding, -1)


def history(frame):
    sent, received, pair = prior(S), prior(R), prior(S, R)
    product = prior(S, "product_code")
    time = C("_t")
    total = C("sender_count_lifetime")
    ccy = F.upper(F.trim("Received_currency"))
    base = frame.select("transaction_id", S, R, "product_code", "payment_ccy",
                        key("Receiver_bank_location").alias("_destination"),
                        C("event_time").cast("long").alias("_t"),
                        F.when(F.length(ccy) > 0, ccy != C("payment_ccy"))
                        .alias("currency_conversion_flag"),
                        C("is_cross_border").alias("cross_border_flag"))
    return (base
            .withColumn("sender_count_lifetime", F.count("*").over(sent))
            .withColumn("sender_age_days", F.coalesce((time-F.min(time).over(sent))/86400, F.lit(0.0)))
            .withColumn("time_since_last_transaction", time-F.max(time).over(sent))
            .withColumn("first_sender_ever", total == 0)
            .withColumn("established_sender_flag", total >= 5)
            .withColumn("receiver_count_lifetime", F.count("*").over(received))
            .withColumn("receiver_age_days", F.coalesce((time-F.min(time).over(received))/86400, F.lit(0.0)))
            .withColumn("first_receiver_ever", C("receiver_count_lifetime") == 0)
            .withColumn("pair_count_lifetime", F.count("*").over(pair))
            .withColumn("first_pair_ever", C("pair_count_lifetime") == 0)
            .withColumn("days_since_last_pair", (time-F.max(time).over(pair))/86400)
            .withColumn("_uses", F.count("*").over(product))
            .withColumn("first_product_ever", C("_uses") == 0)
            .withColumn("product_usage_ratio_lifetime", F.when(total > 0, C("_uses") / total))
            .withColumn("first_currency_ever", F.count("*").over(prior(S, "payment_ccy")) == 0)
            .withColumn("first_destination_ever", F.when(F.length("_destination") > 0,
                         F.count("*").over(prior(S, "_destination")) == 0))
            .drop(S, R, "product_code", "payment_ccy", "_destination", "_uses", "_t"))


def monetary(frame):
    # Map each daily distribution to the NEXT UTC day. Never use same-day peers.
    keys = ["product_code", "payment_ccy", "_day"]
    dated = frame.withColumn("_day", F.to_date("event_time"))
    refs = (dated.groupBy(*keys).agg(F.count("*").alias("_support"),
            F.percentile_approx("amount_value", [i/100 for i in range(1, 101)], 10000)
            .alias("_cuts")).where("_support >= 100")
            .withColumn("_day", F.date_add("_day", 1)))
    return (dated.join(F.broadcast(refs), keys, "left")
            .withColumn("log_amount", F.log1p("amount_value"))
            .withColumn("amount_percentile", F.when(C("_cuts").isNotNull(),
                        F.expr("size(filter(_cuts, v -> v <= amount_value)) / 100.0").cast("double")))
            .withColumn("amount_to_median_ratio", F.when(C("_cuts")[49] > 0,
                        C("amount_value").cast("double") / C("_cuts")[49]))
            .drop("_day", "_cuts", "_support"))


def build(frame):
    safe = frame.drop("Is_laundering", "Laundering_type", "is_potential_duplicate")
    return monetary(safe).join(history(safe), "transaction_id", "inner")


def run(spark, folder):
    source = spark.read.parquet(str(folder / "gold/features"))
    target = folder / "gold_v2"
    print("Reading", folder, flush=True)
    n, distinct = source.selectExpr("count(*)", "count(distinct transaction_id)").first()
    if not n or n != distinct:
        raise ValueError("Expected nonempty Gold with unique non-null IDs")
    target.mkdir(exist_ok=False)
    output = target / "features"
    build(source).write.parquet(str(output))
    saved = spark.read.parquet(str(output))
    stats = saved.selectExpr("count(*) as rows", "count(distinct transaction_id) as ids",
                             "count_if(first_pair_ever) as first_pairs",
                             "count_if(established_sender_flag) as established_sender_rows",
                             "count(amount_percentile) as amount_reference_rows").first().asDict()
    if stats["rows"] != n or stats["ids"] != n:
        raise RuntimeError(f"Reconciliation failed: expected {n}, got {stats}")
    stats["new_features"] = len(set(saved.columns) - set(source.columns))
    spark.createDataFrame([stats]).coalesce(1).write.json(str(target / "audit"))
    print(stats)
    print("V2 complete:", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve() if args.folder else latest()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[2]").appName("AML features V2")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "48").getOrCreate())
    try:
        spark.sparkContext.setLogLevel("ERROR")
        run(spark, folder)
    finally:
        spark.stop()
