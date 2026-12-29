from datetime import datetime
from unittest import TestCase
from aml.features_v2 import SparkSession, build


class PointInTimeTest(TestCase):
    def test_history_and_reference(self):
        spark = (SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", "2")
                 .config("spark.sql.session.timeZone", "UTC").getOrCreate())
        self.addCleanup(spark.stop)
        first, second = datetime(2023, 6, 1), datetime(2023, 6, 2)
        rows = [(str(i), first, "B", "CC", "GBP", "UK", 10.0) for i in range(100)]
        rows += [("x", second, "B", "CC", "GBP", "UK", 20.0),
                 ("y", second, "C", "AC", "USD", "US", 55.0),
                 ("z", second, "C", "AC", "USD", "US", 60.0)]
        df = spark.createDataFrame(rows, ["transaction_id", "event_time", "Receiver_account",
                                   "product_code", "payment_ccy", "Receiver_bank_location",
                                   "amount_value"]).selectExpr("*", "'A' Sender_account",
                                   "'GBP' Received_currency", "false is_cross_border",
                                   "1 Is_laundering", "'test' Laundering_type")
        result = build(df)
        self.assertFalse({"Is_laundering", "Laundering_type"} & set(result.columns))
        by_id = {r.transaction_id: r for r in result.collect()}
        self.assertEqual(len(by_id), 103)
        self.assertTrue(by_id["0"].first_sender_ever)
        self.assertIsNone(by_id["0"].amount_percentile)
        x = by_id["x"]
        self.assertEqual((x.sender_count_lifetime, x.pair_count_lifetime), (100, 100))
        self.assertEqual((x.days_since_last_pair, x.time_since_last_transaction), (1, 86400))
        self.assertEqual((x.amount_to_median_ratio, x.amount_percentile), (2, 1))
        self.assertFalse(x.first_destination_ever)
        for k in ("y", "z"):
            y = by_id[k]
            self.assertTrue(all([y.first_pair_ever, y.first_product_ever, y.first_currency_ever,
                                 y.first_destination_ever, y.first_receiver_ever,
                                 y.currency_conversion_flag, y.established_sender_flag]))
            self.assertEqual(y.product_usage_ratio_lifetime, 0)
            self.assertIsNone(y.amount_to_median_ratio)
