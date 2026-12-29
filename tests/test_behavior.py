from unittest import TestCase
from aml.behavior import SparkSession, prepare, features


class BehaviorTest(TestCase):
    def test_history(self):
        spark = (SparkSession.builder.master("local[2]")
                 .config("spark.sql.session.timeZone", "UTC")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        self.addCleanup(spark.stop)
        rows = [("A", "B", "USD", f"0{i}:00:00", str(i)) for i in range(1, 6)]
        rows += [("A", "C", "EUR", "05:30:00", "999"),
                 ("D", "B", "USD", "05:35:00", "1"),
                 ("A", "B", "USD", "06:00:00", "9"),
                 ("A", "X", "USD", "06:00:00", "888"),
                 ("A", "B", "USD", "bad", "7")]
        raw = spark.createDataFrame(rows, "Sender_account string, Receiver_account string, "
                                    "Payment_currency string, Time string, Amount string")
        data = prepare(raw.selectExpr("*", "if(Amount='999','CC','BT') as product_code", "'2023-01-02' as Date", "false as needs_review",
                                      "1 as Is_laundering", "'test' as Laundering_type"))
        self.assertEqual(data.where("NOT eligible").count(), 1)
        result = features(data.where("eligible"))
        self.assertFalse({"Is_laundering", "Laundering_type"} & set(result.columns))
        out = result.collect()
        self.assertEqual(len(out), 9)
        r = next(x for x in out if x.Amount == "9")
        self.assertEqual((r.sent_count_1h, r.sent_count_24h, r.distinct_receivers_24h), (2, 6, 2))
        self.assertEqual((r.received_count_24h, r.distinct_senders_24h), (6, 2))
        self.assertEqual((r.pair_count_30d, r.amount_n_30d, r.sent_amount_24h), (5, 5, 15))
        self.assertEqual((r.distinct_products_24h, r.product_sent_count_24h), (2, 5))
        self.assertEqual(r.product_sent_amount_24h, 15)
        self.assertAlmostEqual(r.product_usage_ratio_30d, 5/6)
        self.assertAlmostEqual(r.product_amount_zscore_30d, 6 / 2.5**0.5)
        self.assertAlmostEqual(r.amount_zscore_30d, 6 / 2.5**0.5)
        self.assertTrue(next(x for x in out if x.Amount == "888").unseen_pair_30d)
        self.assertIsNone(next(x for x in out if x.Amount == "999").amount_zscore_30d)
