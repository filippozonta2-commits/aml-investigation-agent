import unittest
from datetime import datetime, timedelta
from pyspark.sql import SparkSession
from aml.features_v3 import build, designs
from aml.ml.transaction_inputs import feature_sets


class V3Test(unittest.TestCase):
    def test_windows(self):
        self.assertEqual([len(x) for x in designs(feature_sets()["A"]).values()],
                         [34,40,48,54,60,70])
        spark = (SparkSession.builder.master("local[1]").config("spark.sql.shuffle.partitions",2)
                 .config("spark.sql.session.timeZone","UTC").getOrCreate())
        self.addCleanup(spark.stop)
        t = datetime(2023,6,1)
        rows = [(str(i),t+timedelta(seconds=offset),a,b,100.0,cc,prod)
                for i,(offset,a,b,cc,prod) in enumerate([
                    (-100*86400,"X","Y","USD","AC"),(-7*86400,"A","B","USD","AC"),
                    (-100,"B","A","USD","AC"),(-60,"A","A","EUR","CW"),
                    (0,"A","B","USD","AC"),(0,"A","B","USD","AC"),
                    (1,"A","C","USD","AC")])]
        df = spark.createDataFrame(rows, ["transaction_id","event_time","Sender_account",
                                          "Receiver_account","amount_value","payment_ccy","product_code"])
        r = {x.transaction_id:x for x in build(df).collect()}
        self.assertIsNone(r["0"].pair_90d)
        for k in ("4","5"):
            self.assertEqual([r[k][n] for n in ("pair_7d","reverse_7d","fanout_7d","fanin_7d",
                "mutual_30d","out_after_in_1h","equal_7d","cw_count_7d","sent_sum_7d")],
                [1,1,1,1,1,1,1,1,100])
        self.assertEqual(r["6"].equal_7d,2)
