"""Aggregate completed reviews. Human audit is required for factual accuracy."""
import argparse
import json
from pathlib import Path
from statistics import mean


def evaluate(folder):
    groups = {}
    for path in folder.rglob("review-*/metrics.json"):
        row = json.loads(path.read_text())
        key = row.get("version",2),row["provider"],row["model"],row["narrative"]!="not requested"
        groups.setdefault(key,[]).append(row)
    for key,rows in groups.items():
        costs = [r["estimated_usd"] for r in rows if r["estimated_usd"] is not None]
        print(key,dict(runs=len(rows),mean_seconds=mean(r["seconds"] for r in rows),
                       mean_tool_coverage=mean(r["tool_coverage"] for r in rows),
                       withheld=sum(r["narrative"]=="withheld" for r in rows),
                       priced_runs=len(costs),mean_usd=mean(costs) if costs else None))
    if not groups:
        raise ValueError("No V2 metrics found")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    evaluate(parser.parse_args().folder)
