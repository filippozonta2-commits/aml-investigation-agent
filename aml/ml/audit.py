"""Replay LR-A and LR-C on June validation. Only aggregated diagnostics leave the temp directory."""
import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from aml.products import mapping, normalize
from aml.ml.logistic import SETS, ROOT, population
from prepare_ml import CODES, RULES

ID = "transaction_id"


def rank_metrics(scores, y):
    """Exact average precision and highest threshold reaching 75% recall with intact ties."""
    order = np.argsort(-scores)
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ranked)), len(y)-1]
    tp = np.cumsum(y[order])[ends]
    precision = tp / (ends + 1)
    ap = np.dot(np.diff(np.r_[0, tp]), precision) / tp[-1]
    i = np.searchsorted(tp * 4, 3 * tp[-1])
    return dict(ap=float(ap), alerts=int(ends[i]+1), tp=int(tp[i]),
                fp=int(ends[i]+1-tp[i]), precision=float(precision[i]))


def positive_types(path):
    # Reproduce full_inputs batch 1 numbering in original CSV order. No test outcomes used.
    codes, sequence, result = mapping(), Counter(), {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        product, day, label, kind = [header.index(k) for k in
                                     ("Payment_type","Date","Is_laundering","Laundering_type")]
        for row in reader:
            code = codes.get(normalize(row[product]), "UN")
            sequence[code] += 1
            if row[day].strip().startswith("2023-06-") and row[label].strip() == "1":
                result[f"{code}000001{sequence[code]:010d}"] = row[kind].strip()
    return result


def replay(spark, folder, runs, temp, out):
    manifest = json.loads((folder / "manifest.json").read_text())
    valid = spark.read.parquet(str(folder / "parquet/split=validation"))
    n, p = population(valid, manifest["rows"]["validation"], "2023-06-01", "2023-07-01")
    tables, coefficients, reports = [], {}, {}
    for name, run in runs.items():
        print("Scoring LR-" + name, flush=True)
        cols = SETS[name]
        report = json.loads((run / (name + ".json")).read_text())
        if (manifest[name] != cols or report["inputs"] != cols or report["validation_rows"] != n
                or report["validation_positives"] != p or report["train_rows"] != manifest["rows"]["train"]):
            raise ValueError(f"Wrong feature list or population for {name}")
        reports[name] = report
        model = PipelineModel.load(str(run / ("model_" + name)))
        # Model gets only allowlisted features plus the key for joining, never target.
        transformed = model.transform(valid.select(ID, *cols))
        attrs = transformed.schema["features"].metadata["ml_attr"]["attrs"]
        names = {a["idx"]:a["name"] for group in attrs.values() for a in group}
        beta = model.stages[-1].coefficients.toArray()
        weights = {names[i]:float(b) for i,b in enumerate(beta)}
        if len(weights) != len(beta):
            raise ValueError("Ambiguous vector metadata")
        coefficients[name] = weights
        fields = [ID, vector_to_array("probability")[1].alias(name)]
        if name == "C":
            fields += [vector_to_array("rawPrediction")[1].alias("margin"), *RULES]
        tables.append(transformed.select(*fields))
    joined = (valid.select(ID, "target", "product_code", F.to_date("event_time").alias("day"))
              .join(tables[0], ID).join(tables[1], ID))
    joined.write.option("header", True).csv(str(temp / "scores"))
    return manifest, coefficients, reports


def analyse(temp, out, metadata, raw):
    manifest, coefs, reports = metadata
    df = pd.concat([pd.read_csv(f, dtype={k:"int8" for k in RULES}, float_precision="round_trip")
                    for f in sorted((temp / "scores").glob("part-*.csv"))], ignore_index=True)
    if len(df) != manifest["rows"]["validation"] or df[ID].nunique() != len(df):
        raise ValueError("Score join did not reconcile")
    y = df.target.to_numpy(dtype=int)
    if y.sum() != reports["C"]["validation_positives"]:
        raise ValueError("Positive count mismatch")
    rows = []
    for k, report in reports.items():
        scores = df[k].to_numpy()
        summary = rank_metrics(scores, y)
        cut = report["recall_75"]
        df[k+"_hit"] = scores >= cut["threshold"]
        if (not np.isclose(summary["ap"], report["average_precision"], atol=1e-7)
                or df[k+"_hit"].sum() != cut["alerts"] or y[df[k+"_hit"]].sum() != cut["tp"]):
            raise ValueError(f"Saved LR-{k} results did not reproduce")
        rows.append(dict(model=k, iterations=report["iterations"], **summary))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(out/"replay.csv", index=False)
    pd.DataFrame(coefs).rename_axis("term").to_csv(out/"coefficients.csv")
    overlap = df.groupby(["target","A_hit","C_hit"]).size().reset_index(name="rows")
    print(overlap.to_string(index=False))
    overlap.to_csv(out/"overlap.csv", index=False)
    for k in ("A", "C"):
        df[k+"_tp"] = df[k+"_hit"] & (df.target == 1)
    for col in ("day","product_code"):
        df.groupby(col).agg(rows=("target","size"), positives=("target","sum"),
            alerts_A=("A_hit","sum"), alerts_C=("C_hit","sum"), tp_A=("A_tp","sum"),
            tp_C=("C_tp","sum")).to_csv(out/(col+".csv"))
    b = coefs["C"]
    tiers = manifest["config"]["tiers"]
    impact = []
    for code in CODES:
        tier = next(t for t in tiers if code in tiers[t])
        # One hit changes its flag, the overall count and the corresponding tier count.
        slope = b["x_"+code] + b["x_rules_triggered_count"] + b["x_"+tier+"_priority_rules_count"]
        missing = b["x_"+code+"_missing"]
        delta = df[code].to_numpy(dtype=float)*slope + df[code+"_missing"].to_numpy(dtype=float)*missing
        impact.append(dict(rule=code, hit_log_odds=slope, missing_log_odds=missing,
                           hits=int(df[code].sum()), positives=int(df.loc[df[code]==1,"target"].sum()),
                           **rank_metrics(df.margin.to_numpy()-delta, y)))
    sensitivity = pd.DataFrame(impact).sort_values("ap")
    sensitivity.to_csv(out/"sensitivity.csv", index=False)
    print("LR-C with one rule contribution removed at a time (no refit)")
    print(sensitivity.head(4).to_string(index=False))
    print("Reconciling June typologies from original CSV ...", flush=True)
    types = positive_types(raw)
    pos = df.loc[df.target==1, [ID,"A_hit","C_hit"]].copy()
    if set(types) != set(pos[ID]):
        raise ValueError("June positive IDs differ from source. Check source order and batch 1.")
    pos["typology"] = pos[ID].map(types)
    pos.groupby("typology").agg(positives=(ID,"size"),tp_A=("A_hit","sum"),tp_C=("C_hit","sum"),
        recall_A=("A_hit","mean"),recall_C=("C_hit","mean")).to_csv(out/"typologies.csv")
    archive = out.with_suffix(".zip")
    with ZipFile(archive,"x",ZIP_DEFLATED) as z:
        for f in out.glob("*.csv"):
            z.write(f, f.name)
    print("Aggregate audit:", archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["dataset","run_a","run_c"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent/"Data/SAML-D.csv")
    args = parser.parse_args()
    os.environ.setdefault("SPARK_LOCAL_IP","127.0.0.1")
    raw = args.source.resolve(strict=True)
    out = Path(mkdtemp(prefix="audit-", dir=ROOT/"artifacts"))
    with TemporaryDirectory(dir=out) as tmp:
        spark = (SparkSession.builder.master("local[1]").appName("LR audit")
                 .config("spark.driver.memory","2g").config("spark.sql.session.timeZone","UTC")
                 .config("spark.sql.shuffle.partitions","16")
                 .config("spark.sql.parquet.columnarReaderBatchSize","512").getOrCreate())
        try:
            spark.sparkContext.setLogLevel("ERROR")
            metadata = replay(spark, args.dataset, {"A":args.run_a,"C":args.run_c}, Path(tmp), out)
        finally:
            spark.stop()
        analyse(Path(tmp), out, metadata, raw)
