from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np


class AuditTest(unittest.TestCase):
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
