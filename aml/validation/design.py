"""Training-only design diagnostics, after the original LR encoding."""
import numpy as np
from prepare_ml import RULES, CODES, CATS

DROP = {"no007": ["AML007"], "no009": ["AML009"],
        "no_both": ["AML007", "AML009"], "no003": ["AML003"], "base": CODES}
PENALTY = {"ridge_001": .001, "ridge_01": .01}
GROUPS = {"check": ["full40","full150","reduced"],
          "ablation": ["reduced", *DROP], "ridge": ["reduced", *PENALTY],
          "matched": ["base", "reduced"]}


def diagnose(names, std, corr):
    constants = [n for n, s in zip(names, std) if s == 0]
    correlated = []
    for i, name in enumerate(names):
        for j in range(i):
            if std[i] and std[j] and abs(corr[i,j]) >= .95:
                correlated.append([names[j], name, float(corr[i,j])])
    return dict(constants=constants, high_correlation=correlated)


def select(names, std, corr, experiment):
    if experiment in ("full40", "full150"):
        return list(range(len(names))), {}
    omitted = DROP.get(experiment, [])
    exclude = {"x_"+c for c in RULES[-3:]}
    exclude.update("x_"+c+suffix for c in omitted for suffix in ("", "_missing"))
    refs = {next((n for n in names if n.startswith(c+"_vec_")), None) for c in CATS}
    # Prefer original numerical fields to equivalent missingness indicators.
    order = sorted(range(len(names)), key=lambda i: names[i].startswith("na_"))
    keep, dropped = [], {}
    for i in order:
        name = names[i]
        if name in exclude:
            dropped[name] = "aggregate or excluded rule"
        elif std[i] == 0:
            dropped[name] = "constant"
        elif name in refs:
            dropped[name] = "reference category"
        elif keep:
            block = corr[np.ix_(keep, keep)]
            v = corr[keep, i]
            if not np.isfinite(v).all():
                raise ValueError(f"Invalid correlation for {name}")
            residual = 1 - v @ np.linalg.lstsq(block, v, rcond=1e-12)[0]
            if residual <= 1e-10:
                dropped[name] = "linear dependency"
            else:
                keep.append(i)
        else:
            keep.append(i)
    if not keep:
        raise ValueError("No independent columns")
    return sorted(keep), dropped
