from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from aml.ingest import SparkSession, ingest


class BatchTest(TestCase):
    def test_reconciliation(self):
        spark = SparkSession.builder.master("local[2]").getOrCreate()
        self.addCleanup(spark.stop)
        with TemporaryDirectory() as folder:
            src = Path(folder) / "sample.csv"
            dst = folder + "/bronze"
            src.write_text("Sender_account,Receiver_account,Amount,Date,Time,Payment_type,Is_laundering\n"
                           "001,002,15.20,2023-01-01,12:00:00,ACH,1\n"
                           "001,002,15.20,2023-01-01,12:00:00,ACH,0\n"
                           "001,002,15.20,2023-01-01,12:00:00,Other,0\n"
                           "003,002,bad,2023-01-01,12:01:00,ACH,0\n"
                           "004,,12,2023-01-01,12:02:00,ACH,0\n")
            self.assertEqual(ingest(spark, str(src), dst),
                             dict(source_rows=5, bronze_rows=5, needs_review=3))
            rows = spark.read.parquet(dst).orderBy("source_record").collect()
            self.assertEqual(rows[0].Sender_account, "001")
            self.assertEqual(rows[0].transaction_hash, rows[1].transaction_hash)
            self.assertTrue(rows[0].is_potential_duplicate)
            self.assertEqual(rows[0].transaction_id, "AC0000000000000001")
            self.assertEqual(rows[1].transaction_id, "AC0000000000000002")
            self.assertTrue(rows[2].needs_review)
            self.assertEqual(rows[2].product_code, "UN")
