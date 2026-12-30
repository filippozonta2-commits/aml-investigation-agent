from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest


class RobustnessTest(unittest.TestCase):
    def test_seven_refits(self):
        try:
            import lightgbm, pyarrow
        except ImportError:
            self.skipTest("optional boosting dependencies")
        from aml.ml.robustness import FULL, CASH, encode, study, census
        import pandas as pd
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"reports"
            out.mkdir()
            for part,months in [("train",["202303","202304","202305"]),("validation",["202306"])]:
                (root/part).mkdir()
                for i,m in enumerate(months):
                    df = pd.DataFrame({c:list(range(400)) for c in FULL})
                    df["target"] = [int(j%20==0) for j in range(400)]
                    df["transaction_id"] = list(map(str,range(400)))
                    df["_month"] = m
                    df["product_code"] = ["CW","AC"]*200
                    df["payment_ccy"] = "USD" if m=="202303" else "GBP"
                    df.to_parquet(root/part/(m+".parquet"),index=False)
            tr,cats = census(root,"202306",True)
            self.assertEqual(census(root,"202304",True),([400,20],
                             {"payment_ccy":["USD"],"product_code":["AC","CW"]}))
            encode(df,cats,True)
            self.assertTrue(df.loc[0,CASH].isna().all())
            self.assertFalse(df.loc[1,CASH].isna().any())
            info = dict(sets={"v3E":FULL},train=tr,validation=[400,20],cats=cats,
                        types={str(j):"Cycle" for j in range(0,400,20)})
            (root/"info.json").write_text(json.dumps(info))
            study(root,out,["202306","202304","202305"])
            result = pd.read_csv(out/"summary.csv")
            self.assertEqual(result.train.tolist(),[1200]*5+[400,800])
            self.assertEqual(result.features.tolist(),[70,59,59,68,70,70,70])

            study(root,out,["202304","202305","202306"],country=True)
            fixed = pd.read_csv(out/"fixed_april.csv")
            self.assertEqual(len(fixed),12)
            for _, block in fixed.groupby([fixed.run.str[7:], "policy"]):
                self.assertEqual(block.threshold.nunique(),1)
                self.assertEqual(len(block),3)
            self.assertTrue((fixed.tp+fixed.fp == fixed.alerts).all())
            self.assertTrue((fixed.tp+fixed.fn == 20).all())
            self.assertEqual(pd.read_csv(out/"summary.csv").features.tolist(),[70,68]*3)
