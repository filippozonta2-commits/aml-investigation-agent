import json
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path


class FrozenTest(unittest.TestCase):
    def test_freeze_and_score(self):
        try:
            import lightgbm, pyarrow
        except ImportError:
            self.skipTest("optional boosting dependencies")
        import pandas as pd
        from aml.ml import holdout as h
        self.assertEqual(len(h.COLS),68)
        self.assertFalse({"target","destination_score","destination_unmapped","v2"} & set(h.COLS))
        with TemporaryDirectory() as d, patch.object(h,"TRAIN_POSITIVES",40), patch.object(
                h,"SIZES",dict(train=300,validation=100,test=400)):
            root = Path(d)
            (root/"rows").mkdir()
            manifest = root/"manifest.json"
            manifest.write_text("{}")
            (root/"cats.json").write_text(json.dumps(dict(product_code=["AC"],payment_ccy=["USD"])))
            df = pd.DataFrame({c:range(400) for c in h.COLS})
            df["transaction_id"] = list(map(str,range(400)))
            df["target"] = [int(i%10==0) for i in range(400)]
            df["v2"] = False
            df["product_code"],df["payment_ccy"] = "AC","USD"
            df["event_time"] = pd.Timestamp("2023-04-01")
            file = root/"rows"/"data.parquet"
            df.to_parquet(file,index=False)
            h.freeze(root,root,manifest)
            df["event_time"] = pd.to_datetime(["2023-07-01"]*200+["2023-08-01"]*200)
            df.to_parquet(file,index=False)
            h.evaluate(root,root,manifest)
            self.assertNotIn("target",pd.read_parquet(root/"scores.parquet"))
            self.assertEqual(len(pd.read_csv(root/"summary.csv")),9)
            manifest.write_text("changed")
            with self.assertRaises(ValueError):
                h.evaluate(root,root,manifest)
