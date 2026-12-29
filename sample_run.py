"""Run the local AML pipeline on the first 100,000 CSV records."""
import argparse
import csv
import json
import os
import shutil
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("../Data"))
    args = parser.parse_args()
    source = args.source.resolve()
    root = Path(__file__).resolve().parent / "data"
    root.mkdir(exist_ok=True)
    free = shutil.disk_usage(root).free / 2**30
    print(f"Available disk: {free:.1f} GiB", flush=True)
    if free < 2:
        sys.exit("Sample safety check: free at least 2 GiB on the project disk.")
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from aml import geography
    from aml import behavior
    from aml import monitor
    from pyspark.sql import SparkSession

    start = monotonic()
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        shutil.copyfile(source / "country_risk.csv", folder / "country_risk.csv")
        with (source / "SAML-D.csv").open(encoding="utf-8-sig", newline="") as src, (
                folder / "SAML-D.csv").open("w", encoding="utf8", newline="") as dst:
            reader = csv.reader(src, strict=True)
            writer = csv.writer(dst)
            writer.writerow(next(reader))
            writer.writerows(islice(reader, 100000))
        out = Path(mkdtemp(prefix="sample-", dir=root)) / "run"
        print(f"Sample output: {out}", flush=True)
        spark = (SparkSession.builder.master("local[2]").appName("AML sample")
                 .config("spark.sql.session.timeZone", "UTC")
                 .config("spark.sql.shuffle.partitions", "16").getOrCreate())
        try:
            spark.sparkContext.setLogLevel("ERROR")
            print("1/3 Ingestion and geography", flush=True)
            geography.run(spark, folder, out, batch_id=0)
            print("2/3 Behavioral features", flush=True)
            behavior.run(spark, out)
            print("3/3 Monitoring", flush=True)
            monitor.run(spark, out, json.loads(monitor.DEFAULT.read_text()))
            for report in ("sender_unmatched", "receiver_unmatched", "product_counts", "monitoring/summary"):
                for part in sorted((out / report).glob("part-*.csv")):
                    print(part.read_text().strip())
            from pyspark.sql import functions as F
            decisions = spark.read.parquet(str(out / "monitoring/decisions"))
            labels = spark.read.parquet(str(out / "transaction_labels"))
            evaluation = decisions.join(labels, "transaction_id", "left").selectExpr(
                "exists(checks, x -> x.status = 'hit') as alerted",
                "try_cast(Is_laundering as int) as label")
            counts = evaluation.agg(
                F.count("*"), F.count_if("alerted"), F.count_if(F.col("label") == 1),
                F.count_if(F.col("alerted") & (F.col("label") == 1)),
                F.count_if(F.col("label").isin(0, 1))).first()
            total, alerts, positives, tp, labeled = counts
            if labeled == total:
                precision = f"{tp / alerts:.2%}" if alerts else "undefined"
                recall = f"{tp / positives:.2%}" if positives else "undefined"
                print(f"Screened={total} positives={positives} TP={tp} FP={alerts-tp} "
                      f"FN={positives-tp} precision={precision} recall={recall}")
            else:
                print(f"Metrics skipped: {total-labeled} invalid labels")
            print(f"Sample completed: {alerts} alerts in {monotonic()-start:.1f}s")
        finally:
            spark.stop()


if __name__ == "__main__":
    main()
