"""Enrich SAML-D transactions with a local country risk snapshot."""
import argparse
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from aml.ingest import ingest
from aml.products import LABELS


ALIASES = {
    "uk": "united kingdom", "gb": "united kingdom", "gbr": "united kingdom",
    "uae": "united arab emirates", "ae": "united arab emirates",
    "usa": "united states", "us": "united states",
    "russia": "russian federation", "syria": "syrian arab republic",
    "vietnam": "viet nam", "united states of america": "united states",
}


def key(column):
    name = F.trim(F.lower(F.regexp_replace(column, r"[\s_]+", " ")))
    name = F.regexp_replace(name, r"\.", "")
    aliases = F.create_map(*[F.lit(v) for pair in ALIASES.items() for v in pair])
    return F.coalesce(aliases[name], name)


def dimension(raw):
    dim = raw.select(
        key("Country").alias("country_key"),
        F.upper(F.trim("ISO Code")).alias("country_code"),
        F.trim("Country").alias("country"),
        F.trim("Region").alias("region"),
        F.trim("Income").alias("income_group"),
        F.trim("Sanction").alias("sanction_description"),
        F.trim("Availability").alias("availability_note"),
        *[F.expr(f"try_cast(`{src}` as double)").alias(dst) for src, dst in [
            ("Overall Score", "overall_risk_score"), ("ML/TF Risk", "ml_tf_risk"),
            ("Corruption Risk", "corruption_risk"),
            ("Political & Legal Risk", "political_legal_risk")]]
    )
    for field in ("country_key", "country_code"):
        if dim.groupBy(field).count().where(
            F.col(field).isNull() | (F.col(field) == "") | (F.col("count") > 1)
        ).take(1):
            raise ValueError(f"Missing or duplicate {field}")
    return dim


def enrich(tx, dim):
    for side in ("sender", "receiver"):
        location = side.capitalize() + "_bank_location"
        lookup = dim.select(*[F.col(c).alias(side + "_" + c) for c in dim.columns])
        join_key = side + "_country_key"
        tx = tx.join(F.broadcast(lookup), key(location) == F.col(join_key),
                     "left").drop(join_key)
    a, b = F.col("sender_overall_risk_score"), F.col("receiver_overall_risk_score")
    return (tx.withColumn("country_risk_difference", b - a)
            .withColumn("max_country_risk", F.when(a.isNotNull() & b.isNotNull(),
                                                  F.greatest(a, b)))
            .withColumn("is_cross_border",
                        F.col("sender_country_code") != F.col("receiver_country_code")))


def run(spark, folder, output, batch_id=0):
    output.mkdir(parents=True, exist_ok=False)
    dim = dimension(spark.read.csv(str(folder / "country_risk.csv"),
                                   header=True, mode="FAILFAST"))
    bronze = str(output / "bronze")
    stats = ingest(spark, str(folder / "SAML-D.csv"), bronze, batch_id)
    raw = spark.read.parquet(bronze)
    raw.select("transaction_id", *LABELS).write.parquet(str(output / "transaction_labels"))
    raw.groupBy("Payment_type", "product_code").count().orderBy(
        "product_code").coalesce(1).write.csv(str(output / "product_counts"), header=True)
    silver = str(output / "silver")
    enrich(raw.drop(*LABELS), dim).write.parquet(silver)
    saved = spark.read.parquet(silver)
    stats["silver_rows"] = saved.count()
    if stats["silver_rows"] != stats["source_rows"]:
        raise RuntimeError(f"Reconciliation failed: {stats}")
    for side in ("sender", "receiver"):
        missing = saved.where(F.col(side + "_country_code").isNull())
        stats[side + "_unmatched"] = missing.count()
        missing.groupBy(side.capitalize() + "_bank_location").count().orderBy(
            F.desc("count")).coalesce(1).write.csv(str(output / (side + "_unmatched")),
                                                   header=True)
    spark.createDataFrame([stats]).coalesce(1).write.json(str(output / "audit"))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-id", type=int, default=0)
    args = parser.parse_args()
    session = SparkSession.builder.master("local[2]").appName("AML geography").getOrCreate()
    try:
        run(session, args.folder.resolve(), args.output.resolve(), args.batch_id)
    finally:
        session.stop()
