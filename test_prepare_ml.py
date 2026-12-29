import json
from unittest import TestCase
from prepare_ml import BASE, RULES, CODES, SparkSession, monitor_v2, period, rule_matrix


class DatasetTest(TestCase):
    def test_splits_and_flags(self):
        spark = SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC").getOrCreate()
        self.addCleanup(spark.stop)
        df = spark.createDataFrame([(i, d) for i, d in enumerate(
            ["2022-10-31", "2022-11-01", "2023-05-31", "2023-06-01", "2023-07-01"])],
            ["transaction_id", "day"]).selectExpr("*", "cast(day as timestamp) event_time")
        self.assertEqual([r.split for r in df.withColumn("split", period()).orderBy("day").collect()],
                         ["warmup", "train", "train", "validation", "test"])
        flags = df.selectExpr("transaction_id", "transaction_id=1 AML001",
                              "cast(null as boolean) AML002", *["false "+k for k in CODES[2:]])
        rows = rule_matrix(flags, json.loads(monitor_v2.CONFIG.read_text())).orderBy("transaction_id").collect()
        self.assertEqual(len(rows), 5)
        self.assertEqual((rows[0].AML002, rows[0].AML002_missing), (0, 1))
        self.assertEqual(rows[0].rules_triggered_count, 0)
        self.assertEqual(rows[1].medium_priority_rules_count, 1)
        self.assertFalse(set(BASE+RULES) & {"target","transaction_id","Laundering_type",
                                          "Is_laundering","event_time","v1_alert"})
