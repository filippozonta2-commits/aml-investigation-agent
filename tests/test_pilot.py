import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aml.agent import pilot as p


@patch.dict("os.environ",OPENAI_API_KEY="fake")
class Pilot(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.jobs=[(self.root/f"item-{i:03}",str(i)) for i in (1,2)]
        (self.root/"audit.csv").write_text("alert_id\nA\nB\n")
        (self.root/"reconciliation.csv").write_text("item,alert_id,status\n1,A,matched\n2,B,matched\n")

    def fake(self,item,**kwargs):
        item.mkdir()
        (item/"metrics.json").write_text(json.dumps(dict(seconds=1,tool_coverage=1,selected=[],
            added_by_policy=[],estimated_usd=.002,narrative="source bound",usage=[{}])))
        (item/"narrative.txt").write_text("Suggested disposition: Further investigation required")
        return item

    def test_resume(self):
        with patch.object(p,"inputs",return_value=self.jobs),patch.object(p,"run",side_effect=self.fake) as api:
            p.pilot(self.root,2)
            api.assert_not_called()
            with self.assertRaises(SystemExit):
                p.pilot(self.root,2,budget=.05,execute=True)
            self.assertEqual(api.call_count,1)
            p.pilot(self.root,2,execute=True)
            p.pilot(self.root,2,execute=True)
            self.assertEqual(api.call_count,2)

    def test_interruption(self):
        with patch.object(p,"inputs",return_value=self.jobs),patch.object(p,"run",side_effect=KeyboardInterrupt) as api:
            with self.assertRaises(KeyboardInterrupt):
                p.pilot(self.root,2,execute=True)
            api.side_effect=self.fake
            with self.assertRaises(SystemExit):
                p.pilot(self.root,2,execute=True)
            self.assertEqual(api.call_count,2)
            self.assertEqual(api.call_args.args[0],self.jobs[1][0])

    def test_cohort(self):
        (self.root/"reconciliation.csv").write_text("item,alert_id,status\n1,B,matched\n2,A,matched\n")
        self.assertRaises(ValueError,p.cohort,self.root,2)
