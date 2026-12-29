from unittest import TestCase
from aml.geography import SparkSession, dimension, enrich


class GeographyTest(TestCase):
    def test_country_matches(self):
        spark = SparkSession.builder.master("local[2]").getOrCreate()
        self.addCleanup(spark.stop)
        raw = spark.createDataFrame(
            [("A", "AA", "2"), ("B", "BB", "5"),
             ("United Kingdom", "GB", "4"), ("United Arab Emirates", "AE", "6"), ("United States", "US", "3")],
            ["Country", "ISO Code", "Overall Score"])
        for column in ["Region", "Income", "Sanction", "Availability", "ML/TF Risk",
                       "Corruption Risk", "Political & Legal Risk"]:
            raw = raw.withColumn(column, raw["Country"])
        with self.assertRaises(ValueError):
            dimension(raw.union(raw))
        tx = spark.createDataFrame([(" a ", "B"), ("A", "a"), ("?", "B"), (" UK ", "U.A.E."), ("GB", "United_Kingdom"), ("US", "USA"), ("U.S.", "United States")],
                                   ["Sender_bank_location", "Receiver_bank_location"])
        rows = enrich(tx, dimension(raw)).collect()
        self.assertEqual(len(rows), 7)
        by_sender = {row.Sender_bank_location: row for row in rows}
        self.assertEqual(by_sender[" a "].country_risk_difference, 3)
        self.assertTrue(by_sender[" a "].is_cross_border)
        self.assertFalse(by_sender["A"].is_cross_border)
        self.assertIsNone(by_sender["?"].is_cross_border)
        self.assertIsNone(by_sender["?"].max_country_risk)
        self.assertEqual(by_sender[" UK "].max_country_risk, 6)
        self.assertTrue(by_sender[" UK "].is_cross_border)
        self.assertFalse(by_sender["GB"].is_cross_border)
        for alias in ("US", "U.S."):
            self.assertEqual(by_sender[alias].sender_country_code, "US")
            self.assertEqual(by_sender[alias].receiver_country_code, "US")
            self.assertFalse(by_sender[alias].is_cross_border)
