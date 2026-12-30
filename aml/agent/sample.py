"""Reproducible stratified offline review. Never calls a model."""
import argparse
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from aml.agent import evidence as e
from aml.agent.profiles import followup
from aml.agent.review import run
from aml.alerts.export import safe

STRATA = ["product_code","priority","v2"]
FIELDS = ["alert_id","transaction_id","event_time","sender_account","receiver_account",
          "origin","destination","amount_value","payment_ccy","received_currency",
          "score","triggered_scenarios",*STRATA]


def select(frame,n=100,seed=42):
    if not frame.alert_id.is_unique or frame[STRATA].isna().any().any():
        raise ValueError("Invalid population")
    shuffled = frame.sort_values("alert_id").sample(frac=1,random_state=seed)
    groups = shuffled.groupby(STRATA,observed=True)
    if not groups.ngroups<=n<=len(frame):
        raise ValueError("Sample must cover every observed stratum and fit the queue")
    return shuffled.assign(rank_in_group=groups.cumcount(),population=groups.alert_id.transform("size")
        ).sort_values("rank_in_group",kind="stable").head(n).reset_index(drop=True)


def export(frame,path):
    frame.apply(lambda c:c.map(safe)).to_csv(path,index=False,encoding="utf-8-sig")


def batch(folder,source=None,n=100,seed=42):
    selected = select(pd.read_parquet(folder/"fact_alert.parquet",columns=FIELDS),n,seed)
    out = Path(mkdtemp(dir=folder,prefix="validation-"))
    sheet = selected[["alert_id",*STRATA,"population"]].copy()
    sheet["sample_size"] = sheet.groupby(STRATA,observed=True).alert_id.transform("size")
    for col in ["reviewer","facts_checked","unsupported_claims","recommendation_supported","notes"]:
        sheet[col] = ""
    export(sheet,out/"audit.csv")
    print("Independent review sheet",out/"audit.csv",flush=True)
    if source is None:
        return out
    data = e.scan(source,selected,track_end=True)
    checks = []
    for i,r in selected.iterrows():
        try:
            prior = e.history(data,r)
        except e.SourceMismatch as exc:
            checks.append((i+1,r.alert_id,"blocked",str(exc)))
            continue
        checks.append((i+1,r.alert_id,"matched",""))
        dest = out/f"item-{i+1:03}"
        dest.mkdir()
        one = selected.iloc[[i]].set_index("alert_id")
        prior.insert(0,"alert_id",r.alert_id)
        notes,later = followup(data,one,24,data.attrs["last"])
        export(one.reset_index()[FIELDS],dest/"evidence.csv")
        export(prior,dest/"history.csv")
        export(later,dest/"followup.csv")
        (dest/"followup.txt").write_text(notes,encoding="utf-8")
        run(dest,later=24,v3=True)
    report = pd.DataFrame(checks,columns=["item","alert_id","status","reason"])
    export(report,out/"reconciliation.csv")
    blocked = report[report.status=="blocked"]
    print("Offline reviews",len(report)-len(blocked),"of",len(report),out)
    if not blocked.empty:
        print(blocked.reason.value_counts().head(10).to_string())
        raise SystemExit(f"Incomplete batch. See {out/'reconciliation.csv'}")
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--n",type=int,default=100)
    parser.add_argument("--seed",type=int,default=42)
    batch(**vars(parser.parse_args()))
