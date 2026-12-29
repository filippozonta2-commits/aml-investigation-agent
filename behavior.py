"""Build point-in-time account features from one historical Silver snapshot."""
import argparse
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F

DAY = 86400


def prepare(df):
    timestamp = F.try_to_timestamp(
        F.concat(F.trim("Date"), F.lit(" "), F.trim("Time")),
        F.lit("yyyy-MM-dd HH:mm:ss"))
    parsed = (df.drop("Is_laundering", "Laundering_type", "is_potential_duplicate")
              .withColumn("event_time", timestamp)
              .withColumn("amount_value", F.expr("try_cast(Amount as decimal(24,8))"))
              .withColumn("payment_ccy", F.upper(F.trim("Payment_currency"))))
    valid = (~F.col("needs_review") & F.col("event_time").isNotNull()
             & (F.col("amount_value") > 0) & (F.length("payment_ccy") > 0))
    return parsed.withColumn("eligible", F.coalesce(valid, F.lit(False)))


def history(seconds, *keys):
    # The upper bound excludes all peers at the current second.
    return Window.partitionBy(*keys).orderBy("_epoch").rangeBetween(-seconds, -1)


def features(valid):
    sender, receiver = "Sender_account", "Receiver_account"
    hour = history(3600, sender)
    day = history(DAY, sender)
    pair = history(30 * DAY, sender, receiver)
    money = (sender, "payment_ccy")
    month = history(30 * DAY, *money)
    product = (sender, "product_code")
    by_product = history(30 * DAY, *product)
    by_currency = history(30 * DAY, *product, "payment_ccy")
    amt = F.col("amount_value").cast("double")
    base = valid.withColumn("_epoch", F.col("event_time").cast("long"))
    return (base
            .withColumn("sent_count_1h", F.count("*").over(hour))
            .withColumn("sent_count_24h", F.count("*").over(day))
            .withColumn("distinct_receivers_24h", F.size(F.collect_set(receiver).over(day)))
            .withColumn("received_count_24h", F.count("*").over(history(DAY, receiver)))
            .withColumn("distinct_senders_24h", F.size(F.collect_set(sender).over(history(DAY, receiver))))
            .withColumn("pair_count_30d", F.count("*").over(pair))
            .withColumn("unseen_pair_30d", F.col("pair_count_30d") == 0)
            .withColumn("sent_amount_24h", F.coalesce(
                F.sum("amount_value").over(history(DAY, *money)), F.lit(0)))
            .withColumn("amount_n_30d", F.count("*").over(month))
            .withColumn("amount_mean_30d", F.avg(amt).over(month))
            .withColumn("amount_std_30d", F.stddev_samp(amt).over(month))
            .withColumn("amount_zscore_30d", F.when(
                (F.col("amount_n_30d") >= 5) & (F.col("amount_std_30d") > 0),
                (amt - F.col("amount_mean_30d")) / F.col("amount_std_30d")))
            .withColumn("distinct_products_24h", F.size(F.collect_set("product_code").over(day)))
            .withColumn("product_sent_count_24h", F.count("*").over(history(DAY, *product)))
            .withColumn("product_sent_amount_24h", F.coalesce(F.sum("amount_value").over(
                history(DAY, *product, "payment_ccy")), F.lit(0)))
            .withColumn("_total", F.count("*").over(history(30 * DAY, sender)))
            .withColumn("_uses", F.count("*").over(by_product))
            .withColumn("product_usage_ratio_30d", F.when(F.col("_total") > 0,
                                                         F.col("_uses") / F.col("_total")))
            .withColumn("new_product_flag_30d", F.col("_uses") == 0)
            .withColumn("product_amount_mean_30d", F.avg(amt).over(by_currency))
            .withColumn("_sd", F.stddev_samp(amt).over(by_currency))
            .withColumn("product_amount_zscore_30d", F.when(
                (F.count("*").over(by_currency) >= 5) & (F.col("_sd") > 0),
                (amt - F.col("product_amount_mean_30d")) / F.col("_sd")))
            .drop("_epoch", "eligible", "_sd", "_total", "_uses"))


def run(spark, folder):
    gold = folder / "gold"
    gold.mkdir(exist_ok=False)
    data = prepare(spark.read.parquet(str(folder / "silver")))
    for name, frame in [("review", data.where("NOT eligible")),
                        ("features", features(data.where("eligible")))]:
        frame.write.parquet(str(gold / name))
    counts = {name: spark.read.parquet(str(gold / name)).count()
              for name in ("review", "features")}
    counts["silver"] = data.count()
    if counts["silver"] != counts["review"] + counts["features"]:
        raise RuntimeError(f"Row count mismatch: {counts}")
    spark.createDataFrame([counts]).coalesce(1).write.json(str(gold / "audit"))
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_folder", type=Path)
    args = parser.parse_args()
    spark = (SparkSession.builder.master("local[2]").appName("AML behavior")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "16").getOrCreate())
    try:
        run(spark, args.run_folder.resolve())
    finally:
        spark.stop()
