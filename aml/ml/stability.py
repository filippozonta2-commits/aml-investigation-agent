"""Compare LightGBM update sizes with a fixed transaction-only design."""
import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

import lightgbm as lgb
import numpy as np
import pandas as pd

from aml.ml.boost import ROOT, matrix
from aml.ml.operating import report
from aml.ml.transaction_inputs import feature_sets


def trajectory(model, x, y, kinds, name, out):
    rows = []
    best = -1
    last = model.current_iteration()
    for t in sorted({last} | {i for i in (1, 5, 10, 25, 50, 100, 150, 200, 300, 500, 750) if i < last}):
        raw = model.predict(x, raw_score=True, num_iteration=t, num_threads=2)
        if not np.isfinite(raw).all():
            raise ValueError(f"Non-finite margin at {name} round {t}")
        score = model.predict(x, num_iteration=t, num_threads=2)
        ap, pts, typ, curve = report(y, score, kinds)
        del curve
        point = pts.loc["recall_90"]
        row = dict(model=name, trees=t, ap=ap,
                   logloss=np.logaddexp(0, np.where(y == 1, -raw, raw)).mean(),
                   brier=np.mean((score-y)**2), max_margin=np.max(np.abs(raw)),
                   p99_margin=np.quantile(np.abs(raw), .99),
                   zeros=(score == 0).sum(), ones=(score == 1).sum(),
                   precision90=point.precision, fp90=int(point.fp), recall=point.recall,
                   recall_at_0_1_pct=pts.loc["budget_1_per_mille","recall"])
        rows.append(row)
        print(f"{name} trees={t} AP={ap:.6f} P@90={point.precision:.4f} "
              f"max|margin|={row['max_margin']:.2f}", flush=True)
        if ap > best:
            best = ap
            model.save_model(str(out/(name+".txt")), num_iteration=t)
            pts.to_csv(out/(name+"_points.csv"))
            typ.to_csv(out/(name+"_typologies.csv"))
    return rows


def run(folder, original, source):
    meta = json.loads((original/"A.json").read_text())
    cols = feature_sets()["A"]
    if meta["features"] != cols:
        raise ValueError("Use the transaction-only 34-input A run")
    out = Path(mkdtemp(prefix="stability-", dir=original.parent))
    print("Reports", out, flush=True)
    configs = {"original": meta["params"],
               "capped": dict(meta["params"], max_delta_step=1),
               "regularized": dict(meta["params"], max_delta_step=1, lambda_l2=1,
                                   learning_rate=.02, num_leaves=15, max_depth=6,
                                   min_data_in_leaf=500)}
    rows = []
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run([sys.executable, "-m", "aml.ml.boost", str(folder.resolve()),
                        "--source", str(source.resolve()), "--export", tmp], check=True)
        work = Path(tmp)
        info = json.loads((work/"info.json").read_text())
        if (info["cats"] != meta["categories"] or info["sets"]["A"] != cols
                or any(info[k] != meta[k] for k in ("train","validation"))):
            raise ValueError("Population or schema mismatch")
        val, y, kinds = matrix(work, "validation", cols, info)
        model = lgb.Booster(model_file=str(original/"A.txt"))
        if model.feature_name() != cols:
            raise ValueError("Feature order mismatch")
        rows.extend(trajectory(model,val,y,kinds,"original",out))
        if abs(rows[-1]["ap"]-meta["ap"]) > 1e-8:
            raise ValueError("Original June AP did not reproduce")
        train, labels, _ = matrix(work,"train",cols,info)
        for name, rounds in (("capped",200),("regularized",1000)):
            print("Training", name, flush=True)
            data = lgb.Dataset(train, label=labels, feature_name=cols,
                               categorical_feature=list(info["cats"]))
            model = lgb.train(configs[name], data, num_boost_round=rounds,
                              callbacks=[lgb.log_evaluation(100)], valid_sets=[data])
            del data
            gc.collect()
            rows.extend(trajectory(model,val,y,kinds,name,out))
    table = pd.DataFrame(rows)
    table.to_csv(out/"trajectory.csv",index=False)
    winners = table.loc[table.groupby("model").ap.idxmax()]
    winners.to_csv(out/"best.csv",index=False)
    print(winners[["model","trees","ap","precision90","fp90","brier"]].to_string(index=False))
    (out/"design.json").write_text(json.dumps(dict(features=cols,categories=info["cats"],
        train=info["train"],validation=info["validation"],configs=configs),indent=2))
    with ZipFile(out.with_suffix(".zip"),"w",ZIP_DEFLATED) as z:
        for path in out.iterdir():
            if path.suffix in (".csv",".json"):
                z.write(path,path.name)
    print("Aggregate reports",out.with_suffix(".zip"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT.parent/"Data")
    run(**vars(parser.parse_args()))
