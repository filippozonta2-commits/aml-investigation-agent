"""Stable local CSV indexing before Spark partitioning."""
import csv
import json
import re
from collections import Counter
from glob import glob
from pathlib import Path

LABELS = ["Is_laundering", "Laundering_type"]
META = ["transaction_id", "product_code", "batch_id", "source_file", "source_record"]


def normalize(value):
    return " ".join(value.casefold().split())


def mapping():
    lookup = {}
    for code, names in json.loads((Path(__file__).resolve().parents[1] / "config" / "dim_product.json").read_text()).items():
        if not re.fullmatch("[A-Z]{2}", code) or code == "UN":
            raise ValueError(code)
        for name in names:
            key = normalize(name)
            if not key or key in lookup:
                raise ValueError(f"Ambiguous product: {name}")
            lookup[key] = code
    return lookup


def index_csv(source, target, batch_id):
    if not 0 <= batch_id < 10**6:
        raise ValueError("Batch number must be between 0 and 999999")
    lookup, counts, header = mapping(), Counter(), None
    with open(target, "w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        for filename in sorted(glob(str(source))):
            with open(filename, newline="", encoding="utf-8-sig") as stream:
                rows = csv.reader(stream, strict=True)
                cols = next(rows, None)
                if not cols or "Payment_type" not in cols or len(set(cols)) != len(cols):
                    raise ValueError(f"Invalid header: {filename}")
                if header is None:
                    header = cols
                    writer.writerow(cols + META)
                if cols != header or set(cols).intersection(META):
                    raise ValueError(f"Inconsistent or reserved columns: {filename}")
                pos = cols.index("Payment_type")
                name = Path(filename).name
                for n, row in enumerate(rows, 1):
                    if len(row) != len(cols) or any("\n" in v or "\r" in v for v in row):
                        raise ValueError(f"Invalid single-line record: {name} {n}")
                    code = lookup.get(normalize(row[pos]), "UN")
                    counts[code] += 1
                    if counts[code] >= 10**10:
                        raise OverflowError(code)
                    tid = f"{code}{batch_id:06d}{counts[code]:010d}"
                    writer.writerow(row + [tid, code, batch_id, name, n])
    if not counts:
        raise ValueError("Empty input")
    return sum(counts.values())
