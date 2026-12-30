"""Recover the same upstream information for both sides of the matched comparison."""
from pyspark.sql import functions as F
from aml import behavior, geography, monitor_v2
from aml.products import index_csv

EXTRA = ["prior_incoming", "prior_deposit", "reverse_transfer", "same_amount_count",
         "outward_transfer", "destination_score", "destination_unmapped"]


def recover(spark, source, tmp, cfg, v3=False, holdout=False, evidence=False):
    indexed = tmp / "indexed.csv"
    index_csv(source / "SAML-D.csv", indexed, 1)
    raw = spark.read.csv(str(indexed), header=True, escape='"', mode="FAILFAST")
    clean = behavior.prepare(raw.withColumn("needs_review", F.lit(False))).where(
        "event_time < '2023-09-01'" if holdout else "event_time < '2023-07-01'").select(
        "transaction_id", "event_time", "product_code", "Receiver_bank_location",
        "Sender_account", "Receiver_account", "payment_ccy", "amount_value",
        *(["Sender_bank_location","Received_currency"] if evidence else []))
    dim = geography.dimension(spark.read.csv(str(source / "country_risk.csv"), header=True))
    risk = dim.select("country_key", "overall_risk_score")
    enriched = monitor_v2.with_flow_history(clean, cfg).join(
        F.broadcast(risk), geography.key("Receiver_bank_location") == F.col("country_key"), "left")
    target = str(tmp / "signals")
    enriched.where("event_time >= '2022-11-01'").selectExpr(
        "transaction_id", "event_time", "product_code", "payment_ccy", "log1p(amount_value) as check_amount",
        "prior_incoming", "prior_deposit", "reverse_transfer", "same_amount_count",
        "cast(product_code not in ('CD','CW') and Sender_account <> Receiver_account as int) as outward_transfer",
        "overall_risk_score as destination_score",
        "cast(overall_risk_score is null as int) as destination_unmapped",
        *(["Sender_account as sender_account","Receiver_account as receiver_account",
           "Sender_bank_location as origin","Receiver_bank_location as destination",
           "Received_currency as received_currency","amount_value"] if evidence else [])).write.parquet(target)
    if v3:
        from aml.features_v3 import build
        print("Building V3 histories", flush=True)
        history = str(tmp / "v3")
        build(clean).write.parquet(history)
        indexed.unlink()
        return spark.read.parquet(target).join(spark.read.parquet(history), "transaction_id")
    indexed.unlink()
    return spark.read.parquet(target)


def attach(data, extra, n):
    keys = ["transaction_id", "event_time", "product_code", "payment_ccy"]
    result = data.join(extra, keys).where(F.abs(F.col("log_amount")-F.col("check_amount")) < 1e-8)
    rows, ids = result.selectExpr("count(*)", "count(distinct transaction_id)").first()
    if rows != n or ids != n:
        raise ValueError("Source differs from batch 1. Verify ordering, IDs, timestamps and amounts.")
    return result.drop("check_amount")
