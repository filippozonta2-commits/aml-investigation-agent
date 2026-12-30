import unittest
from tempfile import TemporaryDirectory
from pathlib import Path


class StabilityTest(unittest.TestCase):
    def test_saved_checkpoint(self):
        try:
            import lightgbm as lgb
        except ImportError:
            self.skipTest("optional LightGBM")
        import numpy as np
        from aml.ml.stability import trajectory
        x = np.random.default_rng(4).normal(size=(600,3))
        y = (x[:,0]+x[:,1] > 1).astype("uint8")
        model = lgb.train(dict(objective="binary",num_threads=2,verbosity=-1,max_delta_step=1),
                          lgb.Dataset(x,label=y),num_boost_round=12)
        with TemporaryDirectory() as d:
            rows = trajectory(model,x,y,np.where(y,"case",""),"test",Path(d))
            self.assertEqual([r["trees"] for r in rows],[1,5,10,12])
            saved = lgb.Booster(model_file=str(Path(d)/"test.txt"))
            self.assertEqual(saved.current_iteration(),max(rows,key=lambda r:r["ap"])["trees"])
            self.assertTrue(all(np.isfinite(r["logloss"]) for r in rows))
