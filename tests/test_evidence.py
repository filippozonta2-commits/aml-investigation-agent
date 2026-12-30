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
            enriched,before,(notes,after) = e.collect(path,rows,values,24)
            self.assertEqual(context,enriched)
            pd.testing.assert_frame_equal(ledger,before)
            self.assertEqual(after.transaction_id.tolist(),["AC0000010000000007"])
            self.assertNotIn("Partial window",notes)
            _,_,(partial,_) = e.collect(path,rows,values,72)
            self.assertIn("Partial window",partial)
            report = draft("Preview",rows,values,context)
            for item in ["pair_90d=0","10.00x","payment currency = 1","First observed pair","+6.0000"]:
                self.assertIn(item,report)
            self.assertNotIn("cash deposit",report)
            self.assertEqual(len(ledger),3)
            self.assertIn("No prior",e.amounts(prior.iloc[:0],rows.iloc[0]))

    def test_profiles(self):
        from aml.agent.profiles import profile
        frame = pd.DataFrame(dict(Sender_account=["B","B","B","A","C"],
            Receiver_account=["C","C","D","B","B"],product_code=["AC","AC","CC","CD","AC"],
            payment_ccy=["GBP","GBP","USD","GBP","USD"],amount=[10,20,3,4,5]))
        alert = pd.Series(dict(sender_account="A",receiver_account="B"))
        lines = profile(frame,alert)
        self.assertIn("2/3 (66.7%)",lines[2])
        self.assertIn("GBP 30.000000, USD 3.000000",lines[2])
        self.assertIn("records 2 | distinct opposite IDs 2 | transfer counterparties 1",lines[3])

    def test_decimal_boundary(self):
        self.assertEqual(e.spark_amount("45.12000000000001"),Decimal("45.12"))
        self.assertEqual(e.spark_amount("45.120000005"),Decimal("45.12000001"))
        self.assertNotEqual(e.spark_amount("45.12000001"),Decimal("45.12"))

    def test_anchor_after_unrelated_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"source.csv"
            record = ["2023-07-01","00:00:00","01","02","Debit card","GBP","GBP",
                      "45.12000000000001","UK","UK"]
            pd.DataFrame([record]*3,columns=e.SOURCE).to_csv(path,index=False)
            r = pd.Series(dict(transaction_id="DC0000010000000003",event_time=pd.Timestamp("2023-07-01"),
                        sender_account="X",receiver_account="Y",product_code="DC",payment_ccy="GBP",
                        amount_value=Decimal("45.12"),received_currency="GBP",origin="UK",destination="UK"))
            data = e.scan(path,r.to_frame().T,2)
            with self.assertRaisesRegex(e.SourceMismatch,"Sender_account, Receiver_account"):
                e.history(data,r)
            r.sender_account,r.receiver_account="01","02"
            self.assertTrue(e.history(data,r).empty)
            r.amount_value=Decimal("45.13")
            with self.assertRaisesRegex(e.SourceMismatch,"fields amount"):
                e.history(data,r)
