"""Describe observed transaction roles without inferring ownership or balances."""
import pandas as pd


def profile(frame, alert):
    lines = []
    for role, account in [("Sender",alert.sender_account),("Recipient",alert.receiver_account)]:
        for direction, field, other in [("out","Sender_account","Receiver_account"),
                                        ("in","Receiver_account","Sender_account")]:
            subset = frame[frame[field]==account]
            edges = subset[(subset[other]!=account) & ~subset.product_code.isin(["CD","CW"])]
            counts = edges[other].value_counts()
            concentration = (f"{counts.iloc[0]}/{len(edges)} ({counts.iloc[0]/len(edges):.1%})"
                             if len(edges) else "unavailable")
            volumes = ", ".join(f"{ccy} {sum(group.amount):f}"
                                for ccy,group in subset.groupby("payment_ccy"))
            lines.append(f"{role} {direction} | records {len(subset)} | "
                         f"distinct opposite IDs {subset[other].nunique()} | transfer counterparties {len(counts)} | "
                         f"top transfer share by count {concentration} | payment totals {volumes or 'none'}")
    return lines


def prior_review(prior, alert):
    lines = ["90-day profile by recorded role. Totals use payment currency, including cash records.",
             *profile(prior,alert)]
    sent = prior[prior.Sender_account==alert.sender_account]
    pair = sent[sent.Receiver_account==alert.receiver_account]
    if pair.empty:
        lines.append("Review the purpose of this payment. No prior directed pair in the 90-day window.")
    n = ((sent.product_code==alert.product_code) & (sent.payment_ccy==alert.payment_ccy)).sum()
    if n < 5:
        lines.append(f"Limited comparison sample (n={n}, below 5). Avoid inferring an amount anomaly.")
    if alert.origin==alert.destination and alert.payment_ccy==alert.received_currency.strip().upper():
        lines.append("No cross-border or currency change signal observed. This does not establish legitimacy.")
    lines.append("Role totals cannot establish balances or trace individual funds.")
    return lines


def followup(data, rows, hours, last):
    notes = ["Retrospective review only. Excluded from scoring and the original draft."]
    ledgers = []
    for key,r in rows.iterrows():
        end = r.event_time+pd.Timedelta(hours=hours)
        accounts = [r.sender_account,r.receiver_account]
        mask = data.Sender_account.isin(accounts) | data.Receiver_account.isin(accounts)
        later = data[mask & (data.event_time>r.event_time) & (data.event_time<=end)].copy()
        notes.append(f"[{key}] Next {hours}h through {end} UTC | {len(later)} observed records")
        if last < end:
            notes.append(f"Partial window. Source ends at {last} UTC.")
        notes.extend(profile(later,r))
        later.insert(0,"alert_id",key)
        ledgers.append(later)
    return "\n".join(notes)+"\n",pd.concat(ledgers,ignore_index=True)
