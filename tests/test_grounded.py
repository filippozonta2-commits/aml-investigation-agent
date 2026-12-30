import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from aml.agent.grounded import write_v3
from aml.agent.narrative import NarrativeError
from aml.agent.sample import batch, select


class Grounded(unittest.TestCase):
    def test_strata(self):
        rows = pd.DataFrame(dict(alert_id=range(200),v2=[False]*199+[True],
                                 priority="High",product_code="AC"))
        result = select(rows)
        self.assertEqual(len(result),100)
        self.assertEqual(result.v2.sum(),1)
        self.assertTrue(result.equals(select(rows.iloc[::-1])))

    def test_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder/"source.csv"
            data = pd.DataFrame(dict(Date=["2023-01-01","2023-01-02","2023-01-03"],
                Time="00:00:00",Sender_account=["2","1","9"],Receiver_account=["3","2","8"],
                Amount=[10,20,30],Payment_type="ACH",Payment_currency="GBP",Received_currency="GBP",
                Sender_bank_location="UK",Receiver_bank_location="UK"))
            data.to_csv(src,index=False)
            r = pd.DataFrame([dict(alert_id="A",transaction_id="AC0000010000000002",
                event_time=pd.Timestamp("2023-01-02"),sender_account="1",receiver_account="2",
                origin="UK",destination="UK",amount_value=20,payment_ccy="GBP",received_currency="GBP",
                score=.9,triggered_scenarios="AML009",product_code="AC",priority="High",v2=True)])
            r.to_parquet(folder/"fact_alert.parquet")
            out = batch(folder,src,1)
            review = next((out/"item-001").glob("review-*"))
            report = (review/"narrative.txt").read_text()
            for bad in ["unrelated entities","layering","lack of coverage","multiple isolated"]:
                self.assertNotIn(bad,report.lower())
            claims = json.loads((review/"claims.json").read_text())
            self.assertEqual(claims["profile.recipient.out"]["values"]["records"],1)
            self.assertEqual(claims["relationships"]["values"]["count"],0)
            self.assertIn("Observed records 0",report)
            from aml.agent.review import load
            alert,h,_ = load(out/"item-001",24)
            chat = Mock()
            chat.request.return_value = ("recommend",dict(reference="unknown",advice="Recommend closure"))
            with self.assertRaises(NarrativeError):
                write_v3(folder,alert,h,{},"profile",chat)

    def test_partial_batch(self):
        from unittest.mock import patch
        from aml.agent.evidence import SourceMismatch
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = pd.DataFrame(dict(alert_id=["A","B"],product_code="DC",priority="High",v2=True))
            import aml.agent.sample as sample
            for field in sample.FIELDS:
                if field not in rows:
                    rows[field]="test"
            data=pd.DataFrame()
            data.attrs["last"]=pd.Timestamp("2023-07-01")
            with patch.object(sample.pd,"read_parquet",return_value=rows), \
                 patch.object(sample.e,"scan",return_value=data), \
                 patch.object(sample.e,"history",side_effect=[SourceMismatch("fields amount"),pd.DataFrame()]), \
                 patch.object(sample,"followup",return_value=("",pd.DataFrame())), \
                 patch.object(sample,"run") as review:
                with self.assertRaisesRegex(SystemExit,"Incomplete batch"):
                    batch(folder,"source",2)
                review.assert_called_once()
            dest=next(folder.glob("validation-*"))
            self.assertFalse((dest/"item-001").exists())
            self.assertEqual(pd.read_csv(dest/"reconciliation.csv").status.tolist(),["blocked","matched"])
