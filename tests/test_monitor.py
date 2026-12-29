import json
from datetime import datetime, timedelta
from unittest import TestCase
from aml.monitor import DEFAULT, SparkSession, screen


class MonitoringTest(TestCase):
    def test_scenarios(self):
        spark = (SparkSession.builder.master("local[2]")
                 .config("spark.sql.shuffle.partitions", "2").getOrCreate())
        self.addCleanup(spark.stop)
        now = datetime(2023, 1, 2)
        rows = [(str(i), now - timedelta(minutes=i), "A", str(i), "USD", "CD",
                 9000 + i, 2.0) for i in range(1, 16)]
        rows += [("in"+str(i), now - timedelta(minutes=i), str(i), "B", "USD", "CD",
                  1, 3.0) for i in range(1, 10)]
        rows += [("all", now, "A", "B", "USD", "CD", 9999, 7.5),
                 ("upper", now, "A", "C", "USD", "CD", 10000, None),
                 ("other", now, "A", "B", "EUR", "CW", 9000, None),
                 ("card", now, "Z", "B", "USD", "CC", 100, None)]
        frame = spark.createDataFrame(rows, ["transaction_id", "event_time", "Sender_account",
                                            "Receiver_account", "payment_ccy", "product_code",
                                            "amount_value", "max_country_risk"])
        out = screen(frame, json.loads(DEFAULT.read_text())).collect()
        checks = {r.transaction_id: {c.scenario: c for c in r.checks} for r in out}
        self.assertEqual(len(checks["all"]), 6)
        self.assertTrue(all(c.status == "hit" for c in checks["all"].values()))
        self.assertEqual(checks["all"]["AML001"].observed, 16)
        self.assertEqual(checks["all"]["AML005"].observed, 10)
        self.assertEqual(checks["upper"]["AML002"].status, "clear")
        self.assertEqual(checks["upper"]["AML003"].status, "missing")
        self.assertEqual(checks["other"]["AML002"].status, "missing")
        self.assertEqual(checks["card"]["AML002"].status, "excluded")
        self.assertEqual(checks["card"]["AML004"].status, "missing")
