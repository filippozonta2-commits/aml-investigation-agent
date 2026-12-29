"""Validation operating points. Ties enter together at score >= threshold."""
import numpy as np
import pandas as pd


def report(y, scores, kinds):
    y, scores, kinds = map(np.asarray, (y, scores, kinds))
    if (y.ndim != 1 or y.shape != scores.shape or kinds.shape != y.shape
            or not np.isfinite(scores).all() or set(np.unique(y)) != {0, 1}):
        raise ValueError("Expected aligned binary validation data and finite scores")
    order = np.argsort(-scores)
    s = scores[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    n = len(y)
    alerts = np.r_[0, ends + 1]
    tp = np.r_[0, y[order].astype(np.int64).cumsum()[ends]]
    p = tp[-1]
    fp, fn = alerts - tp, p - tp
    precision = tp / np.maximum(alerts, 1)
    recall = tp / p
    curve = pd.DataFrame(dict(threshold=np.r_[np.nan, s[ends]], alerts=alerts,
                              tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                              alert_rate=alerts/n, f1=2*tp/(alerts+p), f2=5*tp/(alerts+4*p)))
    curve.loc[0, "precision"] = np.nan
    points = {}
    for r in (75, 80, 85, 90, 95):
        points[f"recall_{r}"] = np.searchsorted(tp*100, r*p)
    for b in (1, 5, 10, 20):
        points[f"budget_{b}_per_mille"] = np.searchsorted(alerts*1000, b*n, side="right")-1
    for k in ("f1", "f2"):
        points["best_"+k] = curve[k].idxmax()
    for cost in (10, 50, 100):
        points[f"cost_{cost}"] = np.argmin(fp + cost*fn)
    selected = curve.iloc[list(points.values())].copy()
    selected.index = list(points)
    selected.index.name = "policy"
    for cost in (10, 50, 100):
        selected[f"loss_{cost}"] = selected.fp + cost*selected.fn
    pos = y == 1
    detail = pd.DataFrame({"typology": kinds[pos], "score": scores[pos]})
    summary = detail.groupby("typology").size().to_frame("positives")
    for key, threshold in selected.threshold.items():
        summary[key] = (detail.score >= threshold).groupby(detail.typology).mean()
    return float(np.diff(recall) @ precision[1:]), selected, summary, curve
