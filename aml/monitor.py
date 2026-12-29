"""Screen eligible Gold transactions with versioned research scenarios."""
import argparse
import json
from pathlib import Path
from pyspark.sql import SparkSession, Window, functions as F

DEFAULT = (Path(__file__).resolve().parents[1] / "config" / "scenarios.json")


def screen(data, config):
    sender, receiver = "Sender_account", "Receiver_account"
    df = data.select("transaction_id", "event_time", sender, receiver, "payment_ccy",
                     "product_code", "amount_value", "max_country_risk")
    entries = []
    for code, rule in config["rules"].items():
        products = rule["products"]
        scope = F.lit(True) if products == ["ALL"] else F.col("product_code").isin(products)
        if not products or rule["threshold"] <= 0:
            raise ValueError(code)

        def prior(*keys):
            seconds = rule["hours"] * 3600
            if not isinstance(seconds, int) or seconds < 1:
                raise ValueError(code)
            return Window.partitionBy(*keys).orderBy(
                F.col("event_time").cast("long")).rangeBetween(-seconds, -1)

        if code == "AML001":
            value = F.count(F.when(scope, 1)).over(prior(sender)) + 1
        elif code == "AML002":
            band = F.lit(None).cast("boolean")
            for currency, (low, high) in rule["bands"].items():
                if not 0 < low < high:
                    raise ValueError(currency)
                amount = F.col("amount_value")
                band = F.when(F.col("payment_ccy") == currency,
                              (amount >= low) & (amount < high)).otherwise(band)
            previous = F.count(F.when(band, 1)).over(prior(sender, "payment_ccy", "product_code"))
            value = F.when(band, previous + 1).when(~band, 0)
        elif code == "AML003":
            value = F.col("max_country_risk")
        elif code == "AML004":
            w = prior(sender, "payment_ccy", "product_code")
            amt = F.col("amount_value").cast("double")
            std = F.stddev_samp(amt).over(w)
            value = F.when((F.count("*").over(w) >= rule["minimum_history"]) & (std > 0),
                           (amt - F.avg(amt).over(w)) / std)
        elif code in ("AML005", "AML006"):
            account, party = (receiver, sender) if code == "AML005" else (sender, receiver)
            parties = F.collect_set(F.when(scope, F.col(party))).over(prior(account))
            value = F.size(F.array_union(parties, F.array(F.col(party))))
        else:
            raise ValueError(code)
        df = df.withColumn(code, F.when(scope, value.cast("double")))
        status = (F.when(~scope, "excluded").when(F.col(code).isNull(), "missing")
                  .when(F.col(code) >= rule["threshold"], "hit").otherwise("clear"))
        entries.append(F.struct(F.lit(code).alias("scenario"), status.alias("status"),
                                F.col(code).alias("observed"),
                                F.lit(float(rule["threshold"])).alias("threshold"),
                                F.lit(rule.get("hours")).cast("int").alias("hours"),
                                F.lit(rule["severity"]).alias("severity")))
    return df.select("transaction_id", "event_time", sender, receiver, "product_code",
                     "payment_ccy", "amount_value", F.lit(config["version"]).alias("version"),
                     F.array(*entries).alias("checks"))


def run(spark, folder, config):
    out = folder / "monitoring"
    out.mkdir(exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    source = spark.read.parquet(str(folder / "gold/features"))
    screen(source, config).write.parquet(str(out / "decisions"))
    saved = spark.read.parquet(str(out / "decisions"))
    if saved.count() != source.count():
        raise RuntimeError("Decision count mismatch")
    hits = saved.withColumn("hits", F.filter("checks", lambda x: x.status == "hit")).drop("checks")
    alerts = hits.where(F.size("hits") > 0)
    alerts.write.parquet(str(out / "alerts"))
    alerts.select("transaction_id", "version", F.explode("hits").alias("hit")).select(
        "transaction_id", "version", "hit.*").write.parquet(str(out / "rule_hits"))
    saved.select(F.explode("checks").alias("c")).groupBy(
        "c.scenario", "c.status").count().coalesce(1).write.csv(str(out / "summary"), header=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    args = parser.parse_args()
    session = (SparkSession.builder.master("local[2]").appName("AML screening")
               .config("spark.sql.shuffle.partitions", "16").getOrCreate())
    try:
        run(session, args.folder.resolve(), json.loads(args.config.read_text()))
    finally:
        session.stop()
