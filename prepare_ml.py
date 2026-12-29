"""Prepare a compact, shared A/B/C dataset. Default is a local sample check."""
import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from pyspark.sql import SparkSession, functions as F
from aml import behavior
from aml import features_v2
from aml import geography
from aml import monitor
from aml import monitor_v2
from aml.diagnose import latest

ROOT = Path(__file__).resolve().parent
ID = "transaction_id"
C = F.col
CATS = ["product_code", "payment_ccy"]
BASE = CATS + """
log_amount sent_count_1h sent_count_24h distinct_receivers_24h received_count_24h
distinct_senders_24h pair_count_30d unseen_pair_30d sent_amount_24h amount_n_30d
amount_mean_30d amount_std_30d amount_zscore_30d distinct_products_24h
product_sent_count_24h product_sent_amount_24h product_usage_ratio_30d new_product_flag_30d
product_amount_mean_30d product_amount_zscore_30d sender_count_lifetime sender_age_days
time_since_last_transaction first_sender_ever established_sender_flag receiver_count_lifetime
receiver_age_days first_receiver_ever pair_count_lifetime first_pair_ever days_since_last_pair
first_product_ever product_usage_ratio_lifetime first_currency_ever first_destination_ever
currency_conversion_flag cross_border_flag amount_percentile amount_to_median_ratio
""".split()
CODES = [f"AML{i:03}" for i in range(1, 13)]
RULES = CODES + [k + "_missing" for k in CODES] + [
    "rules_triggered_count", "high_priority_rules_count", "medium_priority_rules_count"]


def period():
    return (F.when(C("event_time") < "2022-11-01", "warmup")
            .when(C("event_time") < "2023-06-01", "train")
            .when(C("event_time") < "2023-07-01", "validation").otherwise("test"))


def rule_matrix(decisions, cfg):
    tiers = cfg["tiers"]
    if sorted(tiers["high"] + tiers["medium"]) != CODES:
        raise ValueError("Unexpected rule configuration")
    def hit(k):
        return F.coalesce(C(k).cast("int"), F.lit(0))
    return decisions.select(ID, *[hit(k).alias(k) for k in CODES],
        *[C(k).isNull().cast("int").alias(k + "_missing") for k in CODES],
        sum(map(hit, CODES)).alias("rules_triggered_count"),
        *[sum(map(hit, tiers[t])).alias(t + "_priority_rules_count") for t in ("high", "medium")])


def assemble(gold, old, new, labels, cfg, sample):
    v1 = old.selectExpr(ID, "exists(checks, x -> x.status='hit') as v1_alert")
    y = labels.select(ID, F.when(C("Is_laundering").isin("0", "1"),
                                  C("Is_laundering").cast("int")).alias("target"))
    base = gold.select(ID, "event_time", *[C(k) if k in CATS else C(k).cast("double").alias(k)
                                           for k in BASE])
    return (base.join(rule_matrix(new, cfg), ID).join(v1, ID).join(y, ID)
            .withColumn("split", F.lit("sample") if sample else period()))


def full_inputs(spark, source, tmp):
    print("1/4 Indexing and reconciling source", flush=True)
    stage = tmp / "snapshot"
    geography.run(spark, source, stage, batch_id=1)
    def read(name):
        return spark.read.parquet(str(stage / name))
    def save(frame, name):
        frame.write.parquet(str(stage / name))
        return read(name)
    clean = behavior.prepare(read("silver"))
    if clean.where("NOT eligible").take(1):
        raise ValueError("Ineligible Silver records. Resolve data quality issues before modeling.")
    clean = clean.select(ID, "event_time", "Sender_account", "Receiver_account", "product_code",
                         "payment_ccy", "Received_currency", "Receiver_bank_location",
                         "amount_value", "is_cross_border", "receiver_overall_risk_score",
                         "max_country_risk")
    print("2/4 Computing all features before splitting", flush=True)
    v1 = save(behavior.features(clean), "v1")
    gold = save(features_v2.build(v1), "v2")
    print("3/4 Screening all transactions with both engines", flush=True)
    cfg = json.loads(monitor_v2.CONFIG.read_text())
    old = save(monitor.screen(gold, json.loads(monitor.DEFAULT.read_text())).select(ID, "checks"), "old")
    new = save(monitor_v2.screen(gold, cfg).select(ID, *CODES), "new")
    return gold, old, new, read("transaction_labels"), cfg


def sample_inputs(spark, folder):
    print("Sample:", folder, flush=True)
    def read(name):
        return spark.read.parquet(str(folder / name))
    return (read("gold_v2/features"), read("monitoring/decisions"),
            read("monitoring_v2/decisions"), read("transaction_labels"),
            json.loads((folder / "monitoring_v2/config.json").read_text()))


def export(spark, inputs, output, sample):
    print("4/4 Writing Parquet and checking IDs", flush=True)
    dataset = assemble(*inputs, sample)
    dest = str(output / "parquet")
    dataset.write.partitionBy("split").parquet(dest)
    saved = spark.read.parquet(dest)
    n, ids, valid = saved.selectExpr("count(*)", "count(distinct transaction_id)",
                                    "count(target)").first()
    if not n or n != ids or n != valid or n != inputs[0].count():
        raise ValueError(f"Reconciliation failed: rows={n}, ids={ids}, valid={valid}")
    counts = {r.split: r.n for r in saved.groupBy("split").agg(F.count("*").alias("n")).collect()}
    if not sample and set(counts) != {"warmup", "train", "validation", "test"}:
        raise ValueError(f"Unexpected periods: {counts}")
    check = saved.where(C("split") == ("sample" if sample else "validation"))
    results = {}
    for name, flag in [("V1", C("v1_alert")), ("V2", C("rules_triggered_count") > 0)]:
        rows, pos, alerts, tp = check.agg(F.count("*"), F.sum("target"), F.count_if(flag),
                                         F.count_if(flag & (C("target") == 1))).first()
        results[name] = dict(rows=rows, positives=pos, alerts=alerts, tp=tp, fp=alerts-tp,
                             fn=pos-tp, precision=tp/alerts if alerts else None,
                             recall=tp/pos if pos else None)
    manifest = dict(rows=counts, benchmark=results, categorical=CATS, A=BASE, B=RULES,
                    C=BASE+RULES, config=inputs[-1])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Reconciled:", counts, "A/B/C widths:", len(BASE), len(RULES), len(BASE+RULES))
    print(json.dumps(results, indent=2))
    print("ML ready:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Data")
    args = parser.parse_args()
    root = ROOT / "data"
    root.mkdir(exist_ok=True)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    print(f"Free disk: {shutil.disk_usage(root).free / 2**30:.1f} GiB", flush=True)
    spark = (SparkSession.builder.master("local[2]").appName("AML dataset preparation")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "96" if args.full else "8").getOrCreate())
    try:
        spark.sparkContext.setLogLevel("ERROR")
        with TemporaryDirectory(dir=root) as tmp:
            inputs = (full_inputs(spark, args.source.resolve(), Path(tmp)) if args.full
                      else sample_inputs(spark, latest()))
            out = Path(mkdtemp(prefix="ml-full-" if args.full else "ml-sample-", dir=root))
            export(spark, inputs, out, not args.full)
    finally:
        spark.stop()
