import json
from unittest import TestCase
import numpy as np
from aml.ml.audit import rank_metrics
from aml.ml.logistic import SETS
from aml import behavior, features_v2, monitor_v2
from prepare_ml import rule_matrix
from pyspark.sql import SparkSession


class AuditTest(TestCase):
    def test_score_ties(self):
        summary = rank_metrics(np.array([.9,.3,.3,.1]), np.array([1,1,0,0]))
        self.assertEqual(summary["alerts"], 3)
        self.assertAlmostEqual(summary["ap"], (1+2/3)/2)

    def test_label_and_future_invariance(self):
        spark = (SparkSession.builder.master("local[1]").config("spark.sql.shuffle.partitions","2")
                 .config("spark.sql.session.timeZone","UTC").getOrCreate())
        self.addCleanup(spark.stop)
        cfg = json.loads(monitor_v2.CONFIG.read_text())

        def extract(label, future):
            rows = [(str(i), f"{i:02}:00:00", "10", label) for i in range(7)]
            if future:
                rows.append(("future","08:00:00","99000",1))
            source = spark.createDataFrame(rows, ["transaction_id","Time","Amount","Is_laundering"]).selectExpr(
                "*", "'2023-06-05' Date", "'A' Sender_account", "'B' Receiver_account",
                "'GBP' Payment_currency", "'EUR' Received_currency", "'Italy' Receiver_bank_location",
                "'AC' product_code", "true is_cross_border", "4.0 receiver_overall_risk_score",
                "false needs_review", "cast(Is_laundering as string) Laundering_type")
            gold = features_v2.build(behavior.features(behavior.prepare(source))).cache()
            try:
                flags = rule_matrix(monitor_v2.screen(gold, cfg), cfg)
                return gold.join(flags,"transaction_id").where("transaction_id='6'").select(*SETS["C"]).first()
            finally:
                gold.unpersist()
        original = extract(0, False)
        self.assertEqual(len(original), 68)
        self.assertEqual(original, extract(1, True))
