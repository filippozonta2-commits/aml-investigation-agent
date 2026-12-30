import sqlite3
import tempfile
import unittest
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None
else:
    from aml.alerts.cases import initialize, review, export


@unittest.skipIf(pa is None,"Requires pyarrow")
class Cases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder/"fact_alert.parquet"
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.data = pa.table(dict(alert_id=["A","B","C"],priority=["High","Medium","Medium"],
                                  score=[.9,.12,.1],alert_status=["Open"]*3))
        pq.write_table(self.data,self.path)
        initialize(self.db,self.path)

    def test_history(self):
        db = self.db
        case = review(db,"open","F","Related transfers",ids=["A","B"])
        initialize(db,self.path)
        review(db,"note","F","=unsafe",case=case)
        review(db,"escalate","F","Review evidence",case=case)
        review(db,"assign","F","Second review",case=case,owner="R")
        with self.assertRaises(ValueError):
            review(db,"close","F","No longer owner",case=case)
        review(db,"close","R","Explanation verified",case=case)
        with self.assertRaises(ValueError):
            review(db,"note","R","Late",case=case)
        self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0],5)
        self.assertEqual(db.execute("SELECT count(*) FROM queue WHERE status='Closed'").fetchone()[0],2)
        export(db,self.folder)
        self.assertIn("'=unsafe",(self.folder/"events.csv").read_text())

    def test_rollback(self):
        review(self.db,"open","F","Review",ids=["A"])
        with self.assertRaises(ValueError):
            review(self.db,"open","F","Conflict",ids=["B","A"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM cases").fetchone()[0],1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM queue WHERE status='Open'").fetchone()[0],2)
        pq.write_table(self.data.slice(1),self.path)
        with self.assertRaises(ValueError):
            initialize(self.db,self.path)
