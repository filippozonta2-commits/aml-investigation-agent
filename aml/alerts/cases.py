"""Local human review of a frozen alert queue."""
import argparse
import csv
import hashlib
from io import BytesIO
import sqlite3
from contextlib import closing
from pathlib import Path

import pyarrow.parquet as pq
from aml.alerts.export import safe

SCHEMA = """
CREATE TABLE IF NOT EXISTS source (id INTEGER PRIMARY KEY CHECK(id=1), digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cases (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('Review','Escalated','Closed')));
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY NOT NULL, priority TEXT NOT NULL, score REAL NOT NULL,
    case_id INTEGER REFERENCES cases(id));
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY, case_id INTEGER NOT NULL REFERENCES cases(id),
    at_utc TEXT DEFAULT CURRENT_TIMESTAMP, actor TEXT NOT NULL,
    action TEXT NOT NULL, reason TEXT NOT NULL, owner TEXT NOT NULL, status TEXT NOT NULL);
CREATE VIEW IF NOT EXISTS queue AS
    SELECT alert_id,priority,score,case_id,owner,coalesce(status,'Open') AS status
    FROM alerts LEFT JOIN cases ON cases.id=alerts.case_id;
"""


def initialize(db, path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    frame = pq.read_table(BytesIO(data), columns=[
        "alert_id","priority","score","alert_status"]).to_pandas()
    if (frame.empty or frame.isna().any().any() or not frame.alert_id.is_unique
            or not frame.alert_id.str.strip().ne("").all()
            or not frame.priority.isin(["High","Medium"]).all()
            or not frame.score.between(0,1).all() or not frame.alert_status.eq("Open").all()):
        raise ValueError("Invalid initial queue")
    db.executescript(SCHEMA)
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT digest FROM source").fetchone()
        if current:
            if current[0] != digest:
                raise ValueError("Queue changed. Existing reviews preserved.")
            return
        db.execute("INSERT INTO source VALUES(1,?)",(digest,))
        db.executemany("INSERT INTO alerts VALUES(?,?,?,NULL)",
                       frame.iloc[:,:3].itertuples(index=False,name=None))


def review(db, action, actor, reason, ids=(), case=None, owner=None):
    actor, reason = actor.strip(), reason.strip()
    if not actor or not reason:
        raise ValueError("Actor and rationale required")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if action == "open":
            if not ids:
                raise ValueError("Select at least one alert")
            owner, status = actor, "Review"
            case = db.execute("INSERT INTO cases(owner,status) VALUES(?,?)",
                              (owner,status)).lastrowid
            for key in ids:
                changed = db.execute("UPDATE alerts SET case_id=? WHERE alert_id=? AND case_id IS NULL",
                                     (case,key)).rowcount
                if changed != 1:
                    raise ValueError("Unknown or already linked alert: "+key)
        else:
            row = db.execute("SELECT owner,status FROM cases WHERE id=?",(case,)).fetchone()
            if not row or row[0] != actor or row[1] == "Closed":
                raise ValueError("An active case and its current owner are required")
            status = row[1]
            if action == "assign":
                owner = (owner or "").strip()
                if not owner or owner == actor:
                    raise ValueError("Specify a different owner")
            else:
                owner = actor
                if action == "escalate" and status == "Review":
                    status = "Escalated"
                elif action == "close":
                    status = "Closed"
                elif action != "note":
                    raise ValueError("Invalid transition")
            db.execute("UPDATE cases SET owner=?,status=? WHERE id=?",(owner,status,case))
        db.execute("INSERT INTO events(case_id,actor,action,reason,owner,status) VALUES(?,?,?,?,?,?)",
                   (case,actor,action,reason,owner,status))
    return case


def export(db, folder):
    with db:
        db.execute("BEGIN")
        for name, order in [("queue","score DESC,alert_id"),("events","seq")]:
            rows = db.execute(f"SELECT * FROM {name} ORDER BY {order}")
            with (folder/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
                writer = csv.writer(f,quoting=csv.QUOTE_ALL)
                writer.writerow([c[0] for c in rows.description])
                writer.writerows([safe(v) for v in row] for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="Directory containing fact_alert.parquet")
    commands = parser.add_subparsers(dest="action",required=True)
    for action in ("init","list","export","open","note","assign","escalate","close"):
        p = commands.add_parser(action)
        if action in ("init","list","export"):
            continue
        p.add_argument("--actor",required=True)
        p.add_argument("--reason",required=True)
        if action == "open":
            p.add_argument("ids",nargs="+")
        else:
            p.add_argument("case",type=int)
        if action == "assign":
            p.add_argument("--owner",required=True)
    args = vars(parser.parse_args())
    folder = args.pop("folder")
    path = folder/"cases.sqlite"
    if args["action"] != "init" and not path.is_file():
        parser.error("Run init first")
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        if args["action"] == "init":
            initialize(db,folder/"fact_alert.parquet")
        elif args["action"] == "export":
            export(db,folder)
        elif args["action"] != "list":
            print("Case",review(db,**args))
        for row in db.execute("SELECT priority,status,count(*) FROM queue GROUP BY priority,status"):
            print(*row)
        print("Top 10 open alerts")
        for row in db.execute("SELECT alert_id,priority,score FROM queue WHERE status='Open' "
                              "ORDER BY score DESC,alert_id LIMIT 10"):
            print(*row)


if __name__ == "__main__":
    main()
