import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
from aml.ml.operating import report
from aml.ml.boost import fit


class BoostTest(unittest.TestCase):
    def test_ties(self):
        ap, points, groups, _ = report([1,0,1,0], [.9,.9,.8,.1], ["a","","b",""])
        self.assertAlmostEqual(ap, .25+1/3)
        self.assertEqual(points.loc["recall_90","alerts"], 3)
        self.assertEqual(points.loc["budget_10_per_mille","alerts"], 0)
        self.assertEqual(groups.loc["a","recall_90"], 1)
        self.assertEqual(points.loc["cost_10","loss_10"], 1)

    def test_native(self):
        try:
            import lightgbm, pyarrow
        except ImportError:
            self.skipTest("optional boosting dependencies")
        with TemporaryDirectory() as d:
            root = Path(d)
            info = dict(sets=dict(A=["cat","x"], B=["flag"], C=["cat","x","flag"]),
                        cats={"cat":["a","b"]}, types={"0":"case"})
            for part,n in (("train",500), ("validation",20)):
                (root/part).mkdir()
                y = [int(i%20==0) for i in range(n)]
                info[part] = [n,sum(y)]
                pd.DataFrame(dict(transaction_id=list(map(str,range(n))),target=y,
                    cat=["a","b"]*(n//2), x=list(range(n)), flag=y)).to_parquet(
                        root/part/"data.parquet", index=False)
            (root/"info.json").write_text(json.dumps(info))
            for key in "ABC":
                fit(root,root,key)
                self.assertTrue((root/(key+"_points.csv")).exists())
