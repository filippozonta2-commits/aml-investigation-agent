import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from aml.products import index_csv


class ProductIds(TestCase):
    def test_replay_and_batches(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "raw.csv"
            dst = folder / "indexed.csv"
            src.write_text("Payment_type\nCredit Card\nACH\n credit  CARD \n")

            def ids(batch):
                index_csv(src, dst, batch)
                with dst.open() as f:
                    return [row["transaction_id"] for row in csv.DictReader(f)]

            expected = ["CC0000070000000001", "AC0000070000000001", "CC0000070000000002"]
            self.assertEqual(ids(7), expected)
            self.assertEqual(ids(7), expected)
            self.assertTrue(set(ids(8)).isdisjoint(expected))
