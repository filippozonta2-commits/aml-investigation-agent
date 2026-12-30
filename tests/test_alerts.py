import unittest

try:
    import lightgbm as lgb
    import pyarrow
except ImportError:
    lgb = None
else:
    import numpy as np
    import pandas as pd
    from aml.alerts import build as b


@unittest.skipIf(lgb is None, "Requires boost dependencies")
class Alerts(unittest.TestCase):
    def test_queue(self):
        scores = pd.DataFrame(dict(transaction_id=["a","b","c"],
                                   score=[b.HIGH,b.MEDIUM,0.0],priority=["High","Medium","Low"]))
        self.assertEqual(b.queue(scores).transaction_id.tolist(),["a","b"])
        scores.loc[1,"priority"] = "High"
        with self.assertRaises(ValueError):
            b.queue(scores)
        self.assertEqual(b.safe(" =1"),"' =1")

    def test_replay(self):
        df = pd.DataFrame(np.random.default_rng(42).normal(size=(500,len(b.COLS))),columns=b.COLS)
        cats = {"product_code":["AC"],"payment_ccy":["USD"]}
        for key in b.DETAIL:
            df[key] = cats.get(key,["sample"])[0]
        lock = dict(features=b.COLS,cats=cats,model_hash="test")
        x = df[b.COLS].copy()
        b.encode(x,cats,False)
        data = x.to_numpy(dtype="float32")
        train = lgb.Dataset(data,label=(df.log_amount>0).astype(int),feature_name=b.COLS,
                            categorical_feature=list(cats))
        model = lgb.train(dict(objective="binary",num_threads=2,verbosity=-1),train,10)
        df[b.ID] = "AC"+df.index.astype(str)
        df["event_time"] = pd.Timestamp("2023-07-01")
        df["target"] = 1
        for r in b.RULES:
            df[r] = int(r=="AML007")
            df[r+"_missing"] = 0
        alerts = df[[b.ID,"event_time"]].assign(score=model.predict(data,num_threads=2),
                                               priority="High",v2=True)
        fact,drivers = b.assemble(alerts,df,model,lock)
        self.assertNotIn("target",fact)
        self.assertEqual(drivers.shape,(500,len(b.COLS)+1))
        self.assertTrue(fact.triggered_scenarios.eq("AML007").all())
        with self.assertRaises(ValueError):
            b.assemble(alerts,df.assign(AML007=0),model,lock)
