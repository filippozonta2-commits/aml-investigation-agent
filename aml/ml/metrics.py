"""Threshold metrics over descending, distinct score groups."""
from math import isfinite


def evaluate(groups, rows, positives, reference_alerts):
    if not 0 < positives < rows:
        raise ValueError("Validation requires both classes")
    budgets = {"one_percent": rows // 100, "v2_budget": reference_alerts}
    best = {}
    alerts = tp = 0
    ap, previous = 0.0, float("inf")

    def point(score):
        return dict(threshold=score, alerts=alerts, tp=tp, fp=alerts-tp,
                    fn=positives-tp, alert_rate=alerts/rows,
                    precision=tp/alerts if alerts else None, recall=tp/positives)

    for score, count, hits in groups:
        if not isfinite(score) or score >= previous or not 0 <= hits <= count or count <= 0:
            raise ValueError("Invalid score group")
        for key, budget in budgets.items():
            if key not in best and alerts + count > budget:
                best[key] = point(previous if alerts else None)
        alerts += count
        tp += hits
        ap += hits / positives * (tp / alerts)
        if "recall_75" not in best and tp * 4 >= positives * 3:
            best["recall_75"] = point(score)
        previous = score
    if (alerts, tp) != (rows, positives):
        raise ValueError("Validation population mismatch")
    for key in budgets:
        best.setdefault(key, point(previous))
    return dict(average_precision=ap, **best)
