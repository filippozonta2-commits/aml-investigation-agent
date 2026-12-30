import unittest
from aml.ml.transaction_inputs import feature_sets


class TransactionInputs(unittest.TestCase):
    def test_no_unbounded_profile_or_indirect_flags(self):
        sets = feature_sets()
        self.assertEqual(sets["C"], sets["A"] + sets["B"])
        self.assertEqual(len(set(sets["A"])), 34)
        self.assertEqual(len(sets["C"]), 40)
        self.assertEqual(set(sets["B"]), {k + suffix for k in ("AML008","AML011","AML012")
                                           for suffix in ("","_missing")})
        for col in sets["A"]:
            self.assertNotRegex(col, "age_days|_ever|lifetime|established|last_pair|AML|rules_count|target")
        for col in ("time_since_last_transaction","unseen_pair_30d","new_product_flag_30d"):
            self.assertIn(col, sets["A"])
