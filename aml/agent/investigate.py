"""Build an evidence-based investigation draft without changing case state."""
import argparse
import csv
import hashlib
import io
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from aml.alerts.export import safe

FIELDS = """alert_id transaction_id event_time sender_account receiver_account origin
destination amount_value payment_ccy received_currency product_code priority score
triggered_scenarios missing_scenarios base_margin model_version""".split()

CHECKS = {
    "AML001": "Compare sending velocity with prior payment batches.",
    "AML002": "Check repeated amounts against invoices and scheduled payments.",
    "AML003": "Verify destination and the country score effective date.",
    "AML004": "Check the amount against comparable transactions.",
    "AML005": "Review the recipient's distinct incoming counterparties.",
    "AML006": "Review the sender's distinct outgoing counterparties.",
    "AML007": "Check the incoming transfer and purpose of currency conversion.",
    "AML008": "Check whether the reverse payment represents a refund.",
    "AML009": "Check prior pair activity and whether this is a cash deposit.",
    "AML010": "Verify product history and the amount benchmark.",
    "AML011": "Check the timing of deposits and subsequent transfers.",
    "AML012": "Check incoming transfers before the withdrawal."
}


def select(folder, case=None, alert=None):
    raw = (folder/"fact_alert.parquet").read_bytes()
    facts = pd.read_parquet(io.BytesIO(raw),columns=FIELDS).set_index("alert_id",verify_integrity=True)
    if case is not None:
        uri = (folder/"cases.sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            db.execute("BEGIN")
            if db.execute("SELECT digest FROM source").fetchone() != (hashlib.sha256(raw).hexdigest(),):
                raise ValueError("Queue differs from case source")
            ids = [r[0] for r in db.execute("SELECT alert_id FROM alerts WHERE case_id=?",(case,))]
        title = f"Case {case}"
    else:
        ids = [alert] if alert else facts.sort_values("score",ascending=False).index[:1].tolist()
        title = "Alert preview"
    if not ids or not set(ids).issubset(facts.index):
        raise ValueError("Unknown case or alert")
    rows = facts.loc[ids].sort_values(["event_time","transaction_id"])
    if rows.model_version.nunique(dropna=False)!=1 or rows.transaction_id.duplicated().any():
        raise ValueError("Inconsistent case evidence")
    return title,rows


def explain(folder, rows):
    values = pd.read_parquet(folder/"shap.parquet").set_index("alert_id",verify_integrity=True).loc[rows.index]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Invalid contributions")
    margin = values.sum(axis=1)+rows.base_margin
    np.testing.assert_allclose(np.exp(-np.logaddexp(0,-margin)),rows.score,rtol=1e-6,atol=1e-9)
    return values


def draft(title, rows, values, context=None):
    lines = [title+" | Analyst draft",datetime.now(timezone.utc).isoformat(),
             f"Model {rows.model_version.iloc[0]}",
             f"{len(rows)} selected alerts, {rows.sender_account.nunique()} distinct sender IDs "
             f"and {rows.receiver_account.nunique()} distinct receiver IDs.",
             "Selected payment totals by currency"]
    for ccy,group in rows.groupby("payment_ccy"):
        lines.append(f"  {ccy} {sum(group.amount_value):f}")
    for key,r in rows.iterrows():
        top = values.loc[key].sort_values(ascending=False)
        positive = [f"{k} {v:+.4g}" for k,v in top.items() if v>0][:3]
        lines.extend(["",f"[{key}] {r.transaction_id} | {r.event_time} UTC | {r.priority} | score {r.score:.6g}",
                      f"{r.product_code} {r.amount_value} {r.payment_ccy} | received currency {r.received_currency}",
                      f"Sender {r.sender_account} ({r.origin}) to receiver {r.receiver_account} ({r.destination})",
                      "Largest upward contributions in log-odds: "+(", ".join(positive) or "none"),
                      "Unavailable rules: "+(r.missing_scenarios or "none")])
        if r.triggered_scenarios:
            for code in r.triggered_scenarios.split("|"):
                check = CHECKS[code]
                if code=="AML009":
                    check = ("First observed pair on a cash deposit." if r.product_code=="CD" else
                             "First observed pair, sender met the prior activity threshold and "
                             "recipient was seen before. Verify the new payment relationship.")
                lines.append(f"{code} fired. {check}")
        else:
            lines.append("No V2 hit. Check the model drivers against the original payment records.")
        if context:
            lines.extend(["Prior activity from the source CSV", *context[key]])
    lines.append("\nLinks among the selected alerts")
    links = []
    for field in ["sender_account","receiver_account"]:
        for account,group in rows.groupby(field):
            if len(group)>1:
                links.append(f"Repeated {field} {account} in "+", ".join(group.index))
    lines.extend(links or ["No repeated IDs within the same role."])
    lines.extend(["","Analysis anchored on selected alerts. Full account history and payment purpose remain unverified.",
                  "Contributions explain model output. Timing alone cannot establish a flow of funds.",
                  "Analyst review required. No disposition recorded."])
    return "\n".join(lines)+"\n"


def prepare_queue(folder, prepare=False):
    missing = [f for f in ("fact_alert.parquet", "shap.parquet") if not (folder/f).is_file()]
    if not missing:
        return
    if folder.exists():
        raise ValueError(f"Incomplete queue at {folder}. Missing {missing}. Existing files preserved.")
    frozen = folder.resolve().parent
    if folder.name != "alerts" or not frozen.name.startswith("frozen-ml-full-"):
        raise ValueError(f"Check the alert directory: {folder}")
    if not prepare:
        raise ValueError("Queue missing. Repeat with --prepare to build alerts from frozen scores.")
    from aml.alerts.build import ROOT, run as build
    if frozen.parent != (ROOT/"artifacts").resolve():
        raise ValueError("Expected the repository artifacts directory")
    data = ROOT/"data"/frozen.name.removeprefix("frozen-")
    required = [frozen/f for f in ("model.txt","scores.parquet","frozen.json")]
    required += [data/"manifest.json", data/"parquet/split=test",
                 ROOT.parent/"Data/SAML-D.csv", ROOT.parent/"Data/country_risk.csv"]
    absent = [str(f) for f in required if not f.exists()]
    if absent:
        raise ValueError("Missing local inputs. Verify paths: " + ", ".join(absent))
    build(data)


def run(folder, case=None, alert=None, history=None, followup_hours=0):
    if followup_hours and (not history or followup_hours not in (24,72,168)):
        raise ValueError('Follow-up requires history and a supported window')
    title,rows = select(folder,case,alert)
    values = explain(folder,rows)
    context = None
    if history:
        from aml.agent.evidence import collect
        context,ledger,*extra = collect(history,rows,values,followup_hours)
    report = draft(title,rows,values,context)
    out = Path(mkdtemp(prefix="investigation-",dir=folder))
    (out/"draft.txt").write_text(report,encoding="utf-8")
    rows.reset_index().apply(lambda c:c.map(safe)).to_csv(
        out/"evidence.csv",index=False,encoding="utf-8-sig",quoting=csv.QUOTE_ALL)
    if context:
        ledger.apply(lambda c:c.map(safe)).to_csv(out/"history.csv",index=False,
                                                  encoding="utf-8-sig",quoting=csv.QUOTE_ALL)
    if followup_hours:
        notes,later = extra[0]
        (out/"followup.txt").write_text(notes,encoding="utf-8")
        later.apply(lambda c:c.map(safe)).to_csv(out/"followup.csv",index=False,
                                                 encoding="utf-8-sig",quoting=csv.QUOTE_ALL)
    print(title,len(rows),"alerts")
    print("Draft and evidence",out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--case",type=int)
    choice.add_argument("--alert")
    parser.add_argument("--prepare",action="store_true",help="Build a missing queue from frozen scores")
    parser.add_argument("--history",type=Path,help="Original batch 1 SAML-D.csv")
    parser.add_argument("--followup-hours",type=int,choices=[24,72,168],default=0)
    args = parser.parse_args()
    if args.followup_hours and not args.history:
        parser.error("--followup-hours requires --history")
    try:
        prepare_queue(args.folder,args.prepare)
        if args.case is not None and not (args.folder/"cases.sqlite").is_file():
            parser.error("Initialize cases and open a case first")
    except (ValueError,FileNotFoundError) as exc:
        parser.error(str(exc))
    run(args.folder,args.case,args.alert,args.history,args.followup_hours)
