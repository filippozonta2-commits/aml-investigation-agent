"""Validate a reconciled cohort and optionally run paid V3 reviews on macOS/Linux."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

import pandas as pd

from aml.agent.review import load, read, run
from aml.agent.narrative import ADVICE

RESERVE = 0.05


def cohort(folder,limit):
    a,b = read(folder/"audit.csv"),read(folder/"reconciliation.csv")
    if (not 1<=limit<=len(a) or not a.alert_id.is_unique or not a.alert_id.equals(b.alert_id)
            or not b.status.eq("matched").all() or list(b["item"].astype(int))!=list(range(1,len(a)+1))):
        raise ValueError("Invalid limit, unmatched IDs or incomplete reconciliation")
    return a.head(limit)


def inputs(folder,rows):
    jobs = []
    for i,row in rows.iterrows():
        item = folder/f"item-{i+1:03}"
        r,_,_ = load(item,24)
        if (r.alert_id,r.product_code,r.priority,r.v2)!=(row.alert_id,row.product_code,row.priority,row.v2):
            raise ValueError(f"Audit mismatch at item {i+1}")
        digest = hashlib.sha256()
        for filename in ("evidence.csv","history.csv","followup.csv","followup.txt"):
            digest.update(hashlib.sha256((item/filename).read_bytes()).digest())
        jobs.append((item,digest.hexdigest()))
    return jobs


def save(folder,state):
    path = folder/"pilot.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(path)
    if state["jobs"]:
        pd.DataFrame.from_dict(state["jobs"],orient="index").to_csv(folder/"pilot.csv",index_label="item")


def pilot(folder,limit=10,budget=0.50,model="gpt-4.1-mini",rates=(0.40,1.60),execute=False):
    if not all(math.isfinite(x) and x>0 for x in [budget,*rates]):
        raise ValueError("Invalid budget or rates")
    rows = cohort(folder,limit)
    jobs = inputs(folder,rows)
    print("Preflight OK",len(jobs),"alerts")
    if not execute:
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY locally")
    with (folder/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder/"pilot.json"
        config = dict(model=model,rates=list(rates),version=3)
        state = json.loads(path.read_text()) if path.exists() else dict(config=config,jobs={})
        if state["config"]!=config:
            raise ValueError("Model or rates changed")
        records = state["jobs"]
        for item,digest in jobs:
            if item.name in records and records[item.name]["digest"]!=digest:
                raise ValueError("Inputs changed for "+item.name)
        for item,digest in jobs:
            if item.name in records:
                continue
            if sum(x["charge"] for x in records.values())+RESERVE>budget+1e-10:
                print("Stopped before next reservation")
                break
            record = dict(digest=digest,status="pending",charge=RESERVE)
            records[item.name] = record
            save(folder,state)
            try:
                out = run(item,provider="openai",model=model,budget=RESERVE,rates=rates,later=24,v3=True)
                metrics = json.loads((out/"metrics.json").read_text())
                record.update(output=out.name,seconds=metrics["seconds"],coverage=metrics["tool_coverage"],
                              selected="|".join(metrics["selected"]),added="|".join(metrics["added_by_policy"]),
                              estimated_usd=metrics["estimated_usd"])
                if metrics["narrative"]!="source bound":
                    record.update(status="withheld",reason=metrics["narrative_reason"])
                    break
                narrative = (out/"narrative.txt").read_text().splitlines()
                advice, = [x for x in ADVICE if "Suggested disposition: "+x in narrative]
                cost = metrics["estimated_usd"]
                if cost is None or not metrics["usage"] or not math.isfinite(cost) or cost<=0:
                    raise ValueError("Usage unavailable")
                record.update(status="complete",charge=cost,advice=advice)
            except Exception as exc:
                record.update(status="failed",reason=type(exc).__name__)
                raise
            finally:
                save(folder,state)
        done = [records[item.name] for item,_ in jobs if item.name in records and records[item.name]["status"]=="complete"]
        print("Completed",len(done),"of",len(jobs),"| cumulative estimate including reserves",
              round(sum(x["charge"] for x in records.values()),6))
        if done:
            print(pd.Series([x["advice"] for x in done]).value_counts().to_string())
        print(folder/"pilot.csv")
        if len(done)!=len(jobs):
            raise SystemExit("Incomplete pilot. Inspect checkpoint before continuing.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--budget",type=float,default=.50)
    p.add_argument("--model",default="gpt-4.1-mini")
    p.add_argument("--rates",type=float,nargs=2,default=(.40,1.60))
    p.add_argument("--execute",action="store_true")
    pilot(**vars(p.parse_args()))
