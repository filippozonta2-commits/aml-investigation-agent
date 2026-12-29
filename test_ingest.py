from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from ingest import SparkSession, ingest


class BatchTest(TestCase):
    def test_reconciliation(self):
        spark = SparkSession.builder.master("local[2]").getOrCreate()
        self.addCleanup(spark.stop)
        with TemporaryDirectory() as folder:
            src = Path(folder) / "sample.csv"
            dst = folder + "/bronze"
            src.write_text("Sender_account,Receiver_account,Amount,Date,Time\n"
                           "001,002,15.20,2023-01-01,12:00:00\n"
                           "003,002,bad,2023-01-01,12:01:00\n"
                           "004,,12,2023-01-01,12:02:00\n")
            self.assertEqual(ingest(spark, str(src), dst),
                             dict(source_rows=3, bronze_rows=3, needs_review=2))
            self.assertEqual(spark.read.parquet(dst).filter("NOT needs_review")
                             .first().Sender_account, "001")
