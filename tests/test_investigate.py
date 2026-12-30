import tempfile
import unittest
import sqlite3
from pathlib import Path

try:
    import pyarrow
except ImportError:
    pyarrow = None
else:
    import pandas as pd
    from aml.agent import investigate as agent
    from aml.alerts.cases import initialize, review


@unittest.skipIf(pyarrow is None,"Requires pyarrow")
class Investigation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        rows = pd.DataFrame({k:["X","X"] for k in agent.FIELDS})
        rows = rows.assign(alert_id=["A","B"],transaction_id=["1","2"],event_time=[2,1],
                           amount_value=[10,20],payment_ccy=["USD","EUR"],priority="High",
                           score=.5,base_margin=-1.,triggered_scenarios=["AML007",""],
                           missing_scenarios="",target=1,alert_status="Open")
        self.path = self.folder/"fact_alert.parquet"
        rows.to_parquet(self.path,index=False)
        pd.DataFrame(dict(alert_id=["B","A"],pair_7d=[1.,1.])).to_parquet(self.folder/"shap.parquet")

    def test_case(self):
        db = sqlite3.connect(self.folder/"cases.sqlite")
        self.addCleanup(db.close)
        initialize(db,self.path)
        case = review(db,"open","F","linked",ids=["A","B"])
        out = agent.run(self.folder,case=case)
        report = (out/"draft.txt").read_text()
        self.assertLess(report.index("[B]"),report.index("[A]"))
        for item in ["USD 10","EUR 20","AML007","pair_7d","Repeated sender_account"]:
            self.assertIn(item,report)
        self.assertNotIn("target",pd.read_csv(out/"evidence.csv").columns)
        self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0],1)
        with self.assertRaises(ValueError):
            agent.run(self.folder,case=99)
        pd.read_parquet(self.path).assign(origin="changed").to_parquet(self.path)
        with self.assertRaisesRegex(ValueError,"Queue differs"):
            agent.run(self.folder,case=case)

    def test_preview(self):
        out = agent.run(self.folder)
        self.assertEqual(len(pd.read_csv(out/"evidence.csv")),1)
        with self.assertRaises(ValueError):
            agent.run(self.folder,alert="unknown")
        title,rows = agent.select(self.folder,alert="B")
        with self.assertRaises(AssertionError):
            agent.explain(self.folder,rows.assign(score=.8))

    def test_prepare_queue(self):
        folder = self.folder/"frozen-ml-full-test"/"alerts"
        with self.assertRaisesRegex(ValueError,"--prepare"):
            agent.prepare_queue(folder)
        folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            agent.prepare_queue(folder,True)
        agent.prepare_queue(self.folder,True)
