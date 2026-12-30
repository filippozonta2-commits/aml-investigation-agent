import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import pandas as pd

from aml.agent import evidence as e
from aml.agent.investigate import draft


class Evidence(unittest.TestCase):
    def test_replay(self):
        now = pd.Timestamp("2023-07-01 17:18:52")
        records = []
        for days,a,b,amt,ccy in [(2,"9","8",1,"GBP"),(90,"01","3",10,"GBP"),
                                 (7,"01","4",500,"USD"),(1,"5","01",40,"GBP"),
                                 (0,"01","2",100,"GBP"),(0,"01","2",6,"GBP"),
                                 (-1,"01","2",7,"GBP"),(91,"01","2",8,"GBP")]:
            records.append([(now-pd.Timedelta(days=days)).date(),now.time(),a,b,"ACH",
                            ccy,ccy,amt,"UK","UK"])
        source = pd.DataFrame(records,columns=e.SOURCE).assign(Is_laundering=1)
        rows = pd.DataFrame([dict(transaction_id="AC0000010000000005",sender_account="01",
            receiver_account="2",amount_value=Decimal("100"),event_time=now,product_code="AC",
            payment_ccy="GBP",received_currency="GBP",origin="UK",destination="UK",
            priority="High",model_version="test",score=.95,triggered_scenarios="AML009",
            missing_scenarios="")],index=["ALT"])
        values = pd.DataFrame([dict(pair_7d=1,pair_count_30d=2,pair_90d=3)],index=["ALT"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"source.csv"
            source.to_csv(path,index=False)
            data = e.scan(path,rows,2)
            prior = e.history(data,rows.iloc[0])
            self.assertEqual(len(prior),3)
            self.assertNotIn("Is_laundering",prior)
            with self.assertRaises(ValueError):
                e.history(data,rows.assign(amount_value=99).iloc[0])
            context,ledger = e.collect(path,rows,values)
            report = draft("Preview",rows,values,context)
            for item in ["pair_90d=0","10.00x","payment currency = 1","First observed pair","+6.0000"]:
                self.assertIn(item,report)
            self.assertNotIn("cash deposit",report)
            self.assertEqual(len(ledger),3)
            self.assertIn("No prior",e.amounts(prior.iloc[:0],rows.iloc[0]))
