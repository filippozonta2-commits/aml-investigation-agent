"""Full SAML-D exploration. Run python -m aml.eda from the checkout."""
import argparse
import csv
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

from pyspark import StorageLevel
from pyspark.sql import SparkSession, Window, functions as F
from aml.geography import key

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("Date Time Sender_account Receiver_account Payment_type Amount "
           "Payment_currency Received_currency Sender_bank_location "
           "Receiver_bank_location Is_laundering Laundering_type").split()


def load_data(spark, path):
    raw = spark.read.csv(str(path), header=True, mode="FAILFAST")
    missing = set(COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    def clean(field):
        text = F.trim(field)
        return F.when(F.length(text) > 0, text)

    return raw.select(
        F.try_to_timestamp(F.concat(clean("Date"), F.lit(" "), clean("Time")),
                           F.lit("yyyy-MM-dd HH:mm:ss")).alias("ts"),
        clean("Sender_account").alias("src"), clean("Receiver_account").alias("dst"),
        clean("Payment_type").alias("product"),
        F.upper(clean("Payment_currency")).alias("currency"),
        F.upper(clean("Received_currency")).alias("received_currency"),
        key(clean("Sender_bank_location")).alias("origin"),
        key(clean("Receiver_bank_location")).alias("destination"),
        F.expr("try_cast(Amount as decimal(24,8))").alias("amount"),
        F.when(clean("Is_laundering").isin("0", "1"),
               clean("Is_laundering").cast("int")).alias("y"),
        clean("Laundering_type").alias("typology"))


def rates(df, *keys):
    return df.groupBy(*keys).agg(
        F.count("*").alias("transactions"), F.sum("y").alias("positives"),
        F.round(F.avg("y") * 100, 6).alias("positive_pct")).orderBy(*keys)


def first_seen(df, keys):
    # All events tied at the earliest timestamp have no strictly earlier record.
    valid = df.where("ts is not null")
    for k in keys:
        valid = valid.where(F.col(k).isNotNull())
    start = F.min("ts").over(Window.partitionBy(*keys))
    return (valid.select("y", (F.col("ts") == start).cast("int").alias("first"))
            .groupBy("y").agg(F.count("*").alias("eligible"), F.sum("first").alias("first_rows"),
                              F.round(100 * F.avg("first"), 3).alias("first_pct")).orderBy("y"))


def quantiles(column):
    return [F.percentile_approx(column, q, 10000).alias(label)
            for q, label in [(0.5, "p50"), (0.95, "p95"), (0.99, "p99")]]


def report(df, folder):
    def save(name, table, preview=False):
        print(f"Computing {name} ...", flush=True)
        with (folder / (name + ".csv")).open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(table.columns)
            if preview:
                print(*table.columns)
            for i, row in enumerate(table.toLocalIterator()):
                writer.writerow(row)
                if preview and i < 12:
                    print(*row, flush=True)

    quality = df.agg(F.count("*").alias("rows"), F.min("ts").alias("start"),
                     F.max("ts").alias("end"), F.sum("y").alias("positives"),
                     F.count_if(F.col("amount") <= 0).alias("nonpositive_amount"),
                     *[F.count_if(F.col(k).isNull()).alias("missing_" + k) for k in df.columns])
    row = quality.first()
    save("overview", quality, True)
    if not row.rows or row.missing_y:
        raise ValueError("Empty data or invalid labels. Inspect overview.csv")
    for col in ["product", "currency", "received_currency", "origin", "destination"]:
        save(col, rates(df, col), col == "product")
    save("daily", rates(df.withColumn("day", F.to_date("ts")), "day"))
    save("typologies", rates(df.where("y=1"), "typology", "product"))
    save("amounts", df.where("amount > 0").groupBy("product", "currency", "y").agg(
        F.count("*").alias("rows"), *quantiles("amount"), F.max("amount").alias("maximum"))
        .orderBy("product", "currency", "y"))
    pairs = df.where("src is not null and dst is not null").select("src", "dst")
    for role, account, party in [("sender", "src", "dst"), ("receiver", "dst", "src")]:
        stats = pairs.groupBy(account).agg(F.count("*").alias("frequency"),
                                           F.countDistinct(party).alias("counterparties"))
        for metric in ("frequency", "counterparties"):
            save(role + "_" + metric, stats.agg(F.count("*").alias("accounts"),
                 *quantiles(metric), F.max(metric).alias("maximum")), True)
    accounts = df.select(F.explode(F.array("src", "dst")).alias("account"))
    save("accounts", accounts.agg(F.countDistinct("account").alias("unique_accounts")), True)
    for name, keys in [("sender", ["src"]), ("receiver", ["dst"]),
                       ("pair", ["src", "dst"]), ("product", ["src", "product"])]:
        save("first_" + name, first_seen(df, keys), True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Data" / "SAML-D.csv")
    path = parser.parse_args().source.resolve(strict=True)
    root = ROOT / "data"
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="eda-", dir=root))
    print(f"Input: {path}\nReports: {folder}\nFree: {shutil.disk_usage(root).free/2**30:.1f} GiB",
          flush=True)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    start = monotonic()
    spark = (SparkSession.builder.master("local[2]").appName("SAML-D EDA")
             .config("spark.sql.shuffle.partitions", "48")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    try:
        spark.sparkContext.setLogLevel("ERROR")
        df = load_data(spark, path).persist(StorageLevel.DISK_ONLY)
        report(df, folder)
    finally:
        spark.stop()
    archive = folder.with_suffix(".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED) as z:
        for file in sorted(folder.glob("*.csv")):
            z.write(file, file.name)
    print(f"Finished in {monotonic()-start:.1f}s. Reports: {archive}")


if __name__ == "__main__":
    main()
