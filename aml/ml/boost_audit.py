"""Replay saved model A or V3-E on June, without fitting or changing the decision policy."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile, ZIP_DEFLATED

import lightgbm as lgb
import numpy as np
import pandas as pd

from aml.features_v3 import designs, GROUPS
from aml.ml.transaction_inputs import feature_sets
from aml.ml.boost import ROOT, matrix, prepare


def cash_stats(values):
    observed = values.dropna()
    if observed.empty:
        return dict(median=None, mean=None)
    return dict(median=observed.median(), mean=observed.mean())


def analyze(model, x, y, kinds, cw, saved, ap, out):
    score = model.predict(x, num_threads=2)
    order = np.argsort(-score)
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    tp = y[order].cumsum()[ends]
    actual = np.diff(np.r_[0, tp]) @ (tp/(ends+1)) / y.sum()
    if not np.isfinite(score).all() or abs(actual-ap) > 1e-8:
        raise ValueError("June average precision mismatch")
    for policy in ("best_f2", "recall_90", "recall_95"):
        row = saved.loc[policy]
        flagged = score >= row.threshold
        if flagged.sum() != row.alerts or y[flagged].sum() != row.tp:
            raise ValueError("Replay mismatch for "+policy)
    hit = score >= saved.loc["best_f2","threshold"]
    pos = y == 1
    cash = np.asarray(kinds) == "Cash_Withdrawal"
    groups = dict(population=np.ones(len(y), bool), TP=pos & hit, FP=~pos & hit,
                  FN=pos & ~hit, CW_product=cw, cash_TP=cash & hit, cash_FN=cash & ~hit)
    bins = [0,1e-6,.0001,.001,.01,.05,.1,.25,.5,.75,.9,.99,.999999,1]
    frame = pd.DataFrame(dict(score=score, target=y, alert=hit))
    frame.groupby(pd.cut(score,bins,include_lowest=True,precision=8), observed=True).agg(
        rows=("target","size"), positives=("target","sum"), mean_score=("score","mean"),
        rate=("target","mean"), alerts=("alert","sum")).to_csv(out/"calibration.csv")
    summary = dict(ap=float(actual), brier=float(np.mean((score-y)**2)),
                   prevalence=float(y.mean()), distinct_scores=len(ends),
                   largest_tie=int(np.diff(np.r_[-1,ends]).max()),
                   exact_zero=int(sum(score==0)), exact_one=int(sum(score==1)),
                   cash_label_outside_CW=int(sum(cash & ~cw)))
    families = {col: family for family, cols in zip(
        ["counterparty","network","flow","structuring","cash","behavior"], GROUPS)
        for col in cols}
    family_rows = []
    relaxed = score >= saved.loc["recall_90","threshold"]
    extra = relaxed & ~hit
    groups.update(extra_TP=extra & pos, extra_FP=extra & ~pos)
    pd.DataFrame(dict(typology=np.asarray(kinds)[pos], best_f2=hit[pos],
                      recall_90=relaxed[pos], additional=extra[pos])).groupby("typology").agg(
        positives=("best_f2","size"), tp_f2=("best_f2","sum"), tp_90=("recall_90","sum"),
        additional=("additional","sum")).to_csv(out/"typologies.csv")
    rng = np.random.default_rng(42)
    names = model.feature_name()
    importance = pd.DataFrame(dict(feature=names, gain=model.feature_importance("gain"),
                                   splits=model.feature_importance("split")))
    importance["family"] = [families.get(n,"baseline") for n in names]
    for key, mask in groups.items():
        ids = np.flatnonzero(mask)
        summary[key] = dict(rows=len(ids), positives=int(y[mask].sum()), alerts=int(hit[mask].sum()))
        if not len(ids):
            continue
        sample = rng.choice(ids, min(len(ids),2000), replace=False)
        values = model.predict(x[sample], pred_contrib=True, num_threads=2)
        raw = model.predict(x[sample], raw_score=True, num_threads=2)
        np.testing.assert_allclose(values.sum(axis=1),raw,atol=1e-6,rtol=1e-6)
        for family, indices in importance.groupby("family").groups.items():
            net = values[:,list(indices)].sum(axis=1)
            family_rows.append(dict(group=key, family=family, sampled=len(sample),
                                    features=len(indices), mean_abs_net=np.abs(net).mean(),
                                    mean_signed=net.mean()))
        importance[key+"_abs"] = np.abs(values[:,:-1]).mean(axis=0)
        importance[key+"_signed"] = values[:,:-1].mean(axis=0)
    pd.DataFrame(family_rows).to_csv(out/"families.csv",index=False)
    importance.sort_values("population_abs",ascending=False).to_csv(out/"shap.csv",index=False)
    profiles = []
    for name, col in zip(names, x.T):
        if name in ("product_code","payment_ccy"):
            continue
        for key in ("cash_FN","cash_TP","CW_negative"):
            mask = cw & ~pos if key == "CW_negative" else groups[key]
            v = pd.Series(col[mask])
            profiles.append(dict(feature=name,group=key,rows=len(v),missing=v.isna().sum(),
                                 **cash_stats(v)))
    pd.DataFrame(profiles).to_csv(out/"cash.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)


def check_metadata(info, meta):
    if (not info.get("cats") or info["cats"] != meta.get("categories")
            or any(info[k] != meta.get(k) for k in ("train", "validation"))):
        raise ValueError("Category or population drift")


def run(folder, source, run_dir, v3=False):
    key = "v3E" if v3 else "A"
    expected = designs(feature_sets()["A"])[key] if v3 else feature_sets()["A"]
    meta = json.loads((run_dir/(key+".json")).read_text())
    if meta["features"] != expected:
        raise ValueError("Incompatible feature list. Check run folder and --v3 option.")
    model = lgb.Booster(model_file=str(run_dir/(key+".txt")))
    points = pd.read_csv(run_dir/(key+"_points.csv"),index_col=0,float_precision="round_trip")
    out = Path(mkdtemp(dir=run_dir.parent,prefix="audit-v3-" if v3 else "audit-boost-"))
    with TemporaryDirectory(dir=out) as work:
        tmp = Path(work)
        prepare(folder.resolve(),source.resolve(),tmp,v3=v3)
        info = json.loads((tmp/"info.json").read_text())
        cols = info["sets"][key]
        check_metadata(info, meta)
        if cols != meta["features"] or cols != model.feature_name():
            raise ValueError("Feature, category or population drift")
        x,y,kinds = matrix(tmp,"validation",cols,info)
        cw = x[:,cols.index("product_code")] == info["cats"]["product_code"].index("CW")
        analyze(model,x,y,kinds,cw,points,meta["ap"],out)
    with ZipFile(out.with_suffix(".zip"),"w",ZIP_DEFLATED) as z:
        for path in out.iterdir():
            z.write(path,path.name)
    print("Aggregate reports",out.with_suffix(".zip"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--v3", action="store_true", help="Replay saved v3E")
    parser.add_argument("--source",type=Path,default=ROOT.parent/"Data")
    run(**vars(parser.parse_args()))
