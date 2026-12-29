import json
from datetime import datetime
from unittest import TestCase
from aml.monitor_v2 import CONFIG, SparkSession, screen


class RuleTest(TestCase):
    def test_sequence(self):
        spark = SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", "2").getOrCreate()
        self.addCleanup(spark.stop)
        rows = [("A","B","AC",1), ("B","A","AC",1), ("B","A","AC",2),
                ("B","B","CW",3), ("C","C","CD",3), ("C","D","AC",4)]
        raw = spark.createDataFrame([(str(i),s,r,p,datetime(2023,1,1,h))
                                     for i,(s,r,p,h) in enumerate(rows)],
                                    ["transaction_id","Sender_account","Receiver_account",
                                     "product_code","event_time"])
        data = raw.selectExpr("*","1 amount_value","'GBP' payment_ccy","true first_pair_ever",
                              "5 sender_count_lifetime","0.999 amount_percentile","14 sent_count_1h",
                              "6 receiver_overall_risk_score","10 distinct_senders_24h",
                              "10 distinct_receivers_24h","true currency_conversion_flag",
                              "false first_receiver_ever","true first_product_ever","1 Is_laundering")
        result = screen(data, json.loads(CONFIG.read_text()))
        self.assertNotIn("Is_laundering", result.columns)
        out = {r.transaction_id:r for r in result.collect()}
        self.assertEqual(len(out), 6)
        self.assertFalse(out["1"].AML008)
        self.assertTrue(out["2"].AML008 and out["2"].AML007)
        self.assertTrue(out["3"].AML012 and out["3"].AML002)
        self.assertTrue(out["5"].AML011)
        self.assertEqual(out["2"].priority, "high")
        self.assertEqual(len(set(k for row in out.values() for k in row.hits)), 12)
