"""Local research rules. No labels enter the screening stage."""
import argparse
import json
import os
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from aml.diagnose import latest
from aml.behavior import history

CONFIG = (Path(__file__).resolve().parents[1] / "config" / "scenarios_v2.json")
C = F.col


def with_flow_history(df, cfg):
    s, r = "Sender_account", "Receiver_account"
    # Incoming transfers and outgoing transactions share an account timeline.
    base = df.withColumn("_epoch", C("event_time").cast("long"))
    transfer = ~C("product_code").isin("CD", "CW")
    incoming = base.where(transfer & (C(s) != C(r))).select(
        "_epoch", C(r).alias("account"), C(s).alias("party"),
        F.lit(None).cast("string").alias("transaction_id"), F.lit(1).alias("incoming"))
    timeline = base.select("_epoch", C(s).alias("account"), C(r).alias("party"),
                           "transaction_id", F.lit(0).alias("incoming")).unionByName(incoming)
    flow = history(3600 * cfg["flow_hours"], "account")
    reverse = history(3600 * cfg["reverse_hours"], "account", "party")
    events = (timeline.withColumn("prior_incoming", F.max("incoming").over(flow))
              .withColumn("reverse_transfer", F.max("incoming").over(reverse))
              .where("transaction_id is not null")
              .select("transaction_id", "prior_incoming", "reverse_transfer").fillna(0))
    sent = history(3600 * cfg["flow_hours"], s)
    same = history(3600 * cfg["repeat_hours"], s, "payment_ccy", "amount_value")
    d = (base.withColumn("same_amount_count", F.count("*").over(same) + 1)
         .withColumn("prior_deposit", F.coalesce(F.max((C("product_code") == "CD").cast("int"))
                     .over(sent), F.lit(0))).join(events, "transaction_id"))
    return d


def screen(df, cfg):
    s, r = "Sender_account", "Receiver_account"
    transfer = ~C("product_code").isin("CD", "CW")
    d = with_flow_history(df, cfg)
    pair = C("first_pair_ever")
    mature = C("sender_count_lifetime") >= cfg["min_prior"]
    large = C("amount_percentile") >= cfg["amount_percentile"]
    moved = C("prior_incoming") == 1
    outward = transfer & (C(s) != C(r))
    rules = [
        (C("sent_count_1h") + 1 >= cfg["velocity"]) & pair,
        (C("same_amount_count") >= cfg["repeat_count"]) & pair,
        pair & (C("receiver_overall_risk_score") >= cfg["country_score"]),
        large & pair,
        (C("distinct_senders_24h") >= cfg["fan_count"]) & pair,
        (C("distinct_receivers_24h") >= cfg["fan_count"]) & pair,
        outward & moved & pair & C("currency_conversion_flag"),
        outward & (C("reverse_transfer") == 1),
        pair & ((mature & ~C("first_receiver_ever")) | (C("product_code") == "CD")),
        mature & C("first_product_ever") & large,
        outward & (C("prior_deposit") == 1),
        (C("product_code") == "CW") & moved
    ]
    codes = [f"AML{i:03}" for i in range(1, len(rules)+1)]
    tiers = cfg["tiers"]
    if sorted(tiers["high"] + tiers["medium"]) != codes:
        raise ValueError("Each scenario needs exactly one tier")
    flags = d.select("transaction_id", "event_time", s, r, "product_code", "amount_value",
                     "payment_ccy", "same_amount_count", "prior_incoming", "prior_deposit",
                     "reverse_transfer", *[v.alias(k) for k, v in zip(codes, rules)])
    hits = F.filter(F.array(*[F.when(C(k), k) for k in codes]), lambda x: x.isNotNull())
    high = F.arrays_overlap(hits, F.array(*[F.lit(k) for k in tiers["high"]]))
    return (flags.withColumn("hits", hits).withColumn("rules_triggered_count", F.size("hits"))
            .withColumn("priority", F.when(high, "high").when(F.size("hits") > 0, "medium")
                        .otherwise("none")).withColumn("version", F.lit(cfg["version"])))


def run(spark, folder, config):
    out = folder / "monitoring_v2"
    out.mkdir(exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    def read(path):
        return spark.read.parquet(str(folder / path))
    src = read("gold_v2/features")
    screen(src, config).write.parquet(str(out / "decisions"))
    saved = read("monitoring_v2/decisions")
    saved.where("rules_triggered_count > 0").write.parquet(str(out / "alerts"))
    labels = read("transaction_labels").selectExpr("transaction_id", "cast(Is_laundering as int) y")
    old = read("monitoring/decisions").selectExpr("transaction_id",
                                                 "exists(checks, x -> x.status='hit') V1")
    data = (saved.join(labels, "transaction_id").join(old, "transaction_id")
            .withColumn("V2", C("rules_triggered_count") > 0))
    codes = ["V1", "V2"] + sorted(k for k in saved.columns if k.startswith("AML"))
    stats = data.agg(F.count("*"), F.countDistinct("transaction_id"), F.sum("y"),
                     F.count_if(C("y").isin(0, 1)),
                     *[expr for k in codes for expr in
                       (F.count_if(C(k)), F.count_if(C(k) & (C("y")==1)),
                        F.count_if(C(k).isNull()))]).first()
    n, unique, positives, valid = stats[:4]
    if not n or n != unique or valid != n or src.count() != n or saved.count() != n:
        raise ValueError("Check label and decision reconciliation")
    lines = ["rule,alerts,tp,fp,fn,missing,precision,recall"]
    for i, code in enumerate(codes):
        count, tp, missing = stats[4+i*3:7+i*3]
        p = round(tp/count, 6) if count else "NA"
        rec = round(tp/positives, 6) if positives else "NA"
        lines.append(f"{code},{count},{tp},{count-tp},{positives-tp},{missing},{p},{rec}")
    result = "\n".join(lines)
    (out / "metrics.csv").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    folder = args.folder or latest()
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[2]").appName("AML V2")
             .config("spark.sql.shuffle.partitions", "24").getOrCreate())
    try:
        spark.sparkContext.setLogLevel("ERROR")
        print("Reading", folder, flush=True)
        run(spark, folder, json.loads(args.config.read_text()))
    finally:
        spark.stop()
