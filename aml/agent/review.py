"""Read a single exported investigation and create a separate evidence brief."""
import argparse
import csv
import json
import sqlite3
import time
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from aml.agent import evidence as e
from aml.agent.planner import Chat, QUESTIONS, plan
from aml.agent.profiles import prior_review
from aml.alerts.export import safe


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False,encoding="utf-8-sig")


def validate(frame,r):
    frame["event_time"] = pd.to_datetime(frame.event_time)
    parties = [r.sender_account,r.receiver_account]
    if (not frame.alert_id.eq(r.alert_id).all() or not frame.transaction_id.is_unique
            or frame.transaction_id.eq(r.transaction_id).any()
            or not (frame.Sender_account.isin(parties)|frame.Receiver_account.isin(parties)).all()):
        raise ValueError("Unrelated or duplicate evidence")


def load(folder,later):
    rows = read(folder/"evidence.csv")
    if len(rows)!=1:
        raise ValueError("Export a single alert for this review")
    r = rows.iloc[0].copy()
    r.event_time = pd.Timestamp(r.event_time)
    r.amount_value = Decimal(r.amount_value)
    h = read(folder/"history.csv")
    validate(h,r)
    if not ((h.event_time<r.event_time)&(h.event_time>=r.event_time-pd.Timedelta(days=90))).all():
        raise ValueError("Outside the prior 90-day window")
    h["amount"] = h.amount.map(Decimal)
    h = h.sort_values("event_time")
    def incoming():
        # Keep transaction references local.
        return [e.flows(h,r).split("Latest references")[0].strip()]
    readers = {"relationships":lambda:e.counterparties(h,r),"profile":lambda:prior_review(h,r),
               "benchmark":lambda:[e.amounts(h,r)],"incoming":incoming}
    if later:
        f = read(folder/"followup.csv")
        validate(f,r)
        if not ((f.event_time>r.event_time)&(f.event_time<=r.event_time+pd.Timedelta(hours=later))).all():
            raise ValueError("Invalid retrospective period")
        notes = (folder/"followup.txt").read_text(encoding="utf-8")
        marker = f"[{r.alert_id}] Next {later}h through {r.event_time+pd.Timedelta(hours=later)} UTC | {len(f)} observed records"
        if marker not in notes.splitlines():
            raise ValueError("Retrospective export mismatch")
        readers["later"] = lambda:[f"Retrospective only, next {later}h. Observed records {len(f)}. "
            f"Recipient outgoing records {int(f.Sender_account.eq(r.receiver_account).sum())}. "
            + ("Partial window." if "Partial window" in notes else "Coverage not guaranteed.")]
    return r,h,readers


def run(folder,provider="offline",model=None,budget=None,rates=None,later=None,narrative=False,v3=False):
    start = time.monotonic()
    if narrative and provider=="offline":
        raise ValueError("Narrative requires an explicit model provider")
    r,h,readers = load(folder,later)
    summary = {k:r[k] for k in ("product_code","payment_ccy","priority","score","triggered_scenarios")}
    chooser = None if provider=="offline" else Chat(provider,model,budget,rates)
    facts,focus = plan(summary,readers,chooser)
    selected = list(facts)
    if v3:
        for tool,reader in readers.items():
            if tool not in facts:
                facts[tool] = reader()
    if narrative and later and "later" not in facts:
        facts["later"] = readers["later"]()
    missing = [k for k in readers if k not in facts]
    label = "Offline checklist" if chooser is None else f"{provider} / {model}"
    lines = [f"Analyst brief | {label}",f"{r.alert_id} | {r.event_time} UTC | {r.priority}",
             f"{r.product_code} {r.amount_value:f} {r.payment_ccy} | score {r.score} | V2 {r.triggered_scenarios or 'none'}",
             f"Suggested check [{focus}] {QUESTIONS[focus]}",""]
    for name in [focus]+[k for k in facts if k!=focus]:
        lines.extend([f"[{name}]"]+facts[name]+[""])
    lines.append("Checks not run: "+(", ".join(k for k in readers if k not in facts) or "none"))
    lines.append("Human review required. No disposition recorded.")
    out = Path(mkdtemp(dir=folder,prefix="review-"))
    (out/"brief.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (out/"findings.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.writer(stream,quoting=csv.QUOTE_ALL)
        writer.writerow(["alert_id","tool","finding","source"])
        for name,items in facts.items():
            for item in items:
                writer.writerow([safe(r.alert_id),name,safe(item),"followup.csv" if name=="later" else "history.csv"])
    with closing(sqlite3.connect(folder/"reviews.sqlite")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(at_utc TEXT,alert TEXT,planner TEXT,tools TEXT,focus TEXT,output TEXT)")
        db.execute("INSERT INTO runs VALUES(CURRENT_TIMESTAMP,?,?,?,?,?)",
                   (r.alert_id,label,json.dumps(list(facts)),focus,out.name))
    reason = None
    status = "not requested"
    if narrative or v3:
        from aml.agent.narrative import generate, NarrativeError
        try:
            if v3:
                from aml.agent.grounded import write_v3
                report = write_v3(out,r,h,facts,focus,chooser)
            else:
                report = generate(chooser,summary,facts,focus,missing)
        except (ValueError,KeyError,TypeError,IndexError,OSError) as exc:
            status = "withheld"
            reason = str(exc) if isinstance(exc,NarrativeError) else "unexpected "+type(exc).__name__
            print("Narrative withheld:",reason,"| Use the evidence brief.")
        else:
            status = "source bound" if v3 else "model checked"
            (out/"narrative.txt").write_text(report,encoding="utf-8")
    usage = chooser.usage if chooser else []
    cost = (sum(x["estimated_usd"] for x in usage)
            if all("estimated_usd" in x for x in usage) else None)
    metrics = dict(version=3 if v3 else 2,provider=provider,model=model,seconds=round(time.monotonic()-start,3),
                   selected=selected,added_by_policy=[k for k in facts if k not in selected],
                   skipped=missing,tool_coverage=len(facts)/len(readers),narrative=status,
                   narrative_reason=reason,usage=usage,estimated_usd=cost)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    if cost is not None:
        print(f"Estimated cost of recorded responses USD {cost:.6f}")
    print(label,"->",selected,"->",focus)
    print(out)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--provider",choices=["offline","openai","ollama"],default="offline")
    parser.add_argument("--model")
    parser.add_argument("--budget",type=float)
    parser.add_argument("--rates",type=float,nargs=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--narrative",action="store_true")
    mode.add_argument("--v3",action="store_true")
    parser.add_argument("--later",type=int,choices=[24,72,168])
    try:
        run(**vars(parser.parse_args()))
    except (OSError,ValueError,KeyError) as exc:
        parser.error(str(exc))
