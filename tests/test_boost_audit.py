from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np


class AuditTest(unittest.TestCase):
    def test_cash_without_observations(self):
        import warnings
        try:
            import lightgbm
        except ImportError:
            self.skipTest("optional LightGBM")
        import pandas as pd
        from aml.ml.boost_audit import cash_stats
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for rows in ([], [float("nan")]):
                self.assertEqual(cash_stats(pd.Series(rows, dtype=float)),
                                 dict(median=None, mean=None))
            self.assertEqual(cash_stats(pd.Series([0., float("nan"), 4.])),
                             dict(median=2., mean=2.))

    def test_saved_categories(self):
        try:
            import lightgbm
        except ImportError:
            self.skipTest("optional LightGBM")
        from aml.ml.boost_audit import check_metadata
        info = dict(cats={"product_code": ["AC", "CW"]}, train=[20, 2], validation=[10, 1])
        meta = dict(categories=info["cats"], train=[20, 2], validation=[10, 1])
        check_metadata(info, meta)
        for change in (dict(categories={"product_code": ["CW", "AC"]}),
                       dict(validation=[10, 2]), dict(categories=None)):
            with self.assertRaises(ValueError):
                check_metadata(info, {**meta, **change})

    def test_replay(self):
        try:
            import lightgbm as lgb
        except ImportError:
            self.skipTest("optional LightGBM")
        from aml.ml.boost_audit import analyze
        from aml.ml.operating import report
        x = np.random.default_rng(3).normal(size=(500,3))
        y = (x[:,0] > 1).astype("uint8")
        kinds = np.where(y,"Cash_Withdrawal","")
        model = lgb.train(dict(objective="binary",num_threads=2,verbosity=-1),
                          lgb.Dataset(x,label=y),num_boost_round=5)
        ap,points,_,_ = report(y,model.predict(x),kinds)
        with TemporaryDirectory() as d:
            args = model,x,y,kinds,y==1,points,ap,Path(d)
            analyze(*args)
            self.assertTrue((Path(d)/"shap.csv").exists())
            points.loc["best_f2","tp"] += 1
            with self.assertRaisesRegex(ValueError,"Replay mismatch"):
                analyze(*args)

    def test_v3_saved_replay(self):
        try:
            import lightgbm
            import pyarrow
        except ImportError:
            self.skipTest("optional boosting dependencies")
        import json
        import pandas as pd
        from unittest.mock import patch
        from aml.ml.boost import fit
        from aml.ml.boost_audit import run, designs, feature_sets

        def export(folder,source,tmp,v3):
            self.assertTrue(v3)
            sets = designs(feature_sets()["A"])
            info = dict(sets=sets,v3=True,types={"0":"Cycle"},cats={"product_code":["CW"],
                        "payment_ccy":["USD"]})
            for split,n in (("train",500),("validation",50)):
                (tmp/split).mkdir()
                y = [int(i%50==0) for i in range(n)]
                info[split] = [n,sum(y)]
                df = pd.DataFrame({c:list(range(n)) for c in sets["v3E"]})
                df["product_code"], df["payment_ccy"] = "CW","USD"
                df["transaction_id"], df["target"] = list(map(str,range(n))),y
                df.to_parquet(tmp/split/"data.parquet",index=False)
            (tmp/"info.json").write_text(json.dumps(info))

        with TemporaryDirectory() as d:
            root = Path(d)
            saved = root/"saved"
            saved.mkdir()
            export(root,root,root,True)
            fit(root,saved,"v3E")
            with patch("aml.ml.boost_audit.prepare",side_effect=export):
                run(root,root,saved,v3=True)
            family = pd.read_csv(next(root.glob("audit-v3-*/families.csv")))
            self.assertEqual(family.query("group == 'population'").features.sum(),70)
