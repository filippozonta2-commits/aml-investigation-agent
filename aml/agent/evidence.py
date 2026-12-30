"""Reconstruct selected SAML-D evidence using bounded CSV chunks."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from statistics import median

import pandas as pd

from aml.agent.profiles import prior_review, followup
from aml.products import mapping, normalize

SOURCE = ["Date","Time","Sender_account","Receiver_account","Payment_type",
          "Payment_currency","Received_currency","Amount","Sender_bank_location","Receiver_bank_location"]


class SourceMismatch(ValueError):
    """A selected alert cannot be reconciled to its source row."""


def spark_amount(raw):
    # Match behavior.prepare's DECIMAL(24,8), without converting through float.
    value = Decimal(raw).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
    if not value.is_finite() or value <= 0 or value >= Decimal("1e16"):
        raise ValueError("Amount outside eligible Spark decimal range")
    return value


def scan(path, rows, chunksize=100000, track_end=False):
    last = pd.Timestamp.min
    accounts = set(rows.sender_account) | set(rows.receiver_account)
    targets = {}
    for tid in rows.transaction_id:
        if len(tid)==18 and tid[2:8]=="000001" and tid[8:].isdigit():
            targets.setdefault(tid[:2],set()).add(int(tid[8:]))
    counts, lookup, parts = Counter(), mapping(), []
    with pd.read_csv(path,usecols=SOURCE,dtype=str,keep_default_na=False,chunksize=chunksize) as chunks:
        for chunk in chunks:
            if track_end:
                day = chunk.Date.max()
                clock = chunk.loc[chunk.Date==day,"Time"].max()
                last = max(last,pd.Timestamp(day+" "+clock))
            kinds = chunk.Payment_type
            codes = kinds.map({k:lookup.get(normalize(k),"UN") for k in kinds.unique()})
            keep = chunk.Sender_account.isin(accounts) | chunk.Receiver_account.isin(accounts)
            totals = codes.value_counts().to_dict()
            # Include anchors even when both account fields disagree.
            for code,positions in targets.items():
                offsets = [n-counts[code]-1 for n in positions
                           if counts[code]<n<=counts[code]+totals.get(code,0)]
                if offsets:
                    keep.loc[codes.index[codes==code][offsets]] = True
            if keep.any():
                sub = chunk.loc[keep].copy()
                sub["product_code"] = codes[keep]
                seq = codes.groupby(codes).cumcount()[keep]+1
                sub["transaction_id"] = [f"{c}000001{counts[c]+n:010d}"
                                         for c,n in zip(codes[keep],seq)]
                parts.append(sub)
            counts.update(totals)
    if not parts:
        raise ValueError("No matching accounts in source")
    data = pd.concat(parts,ignore_index=True)
    data["event_time"] = pd.to_datetime(data.Date.str.strip()+" "+data.Time.str.strip(),
                                        format="%Y-%m-%d %H:%M:%S")
    data["payment_ccy"] = data.Payment_currency.str.strip().str.upper()
    data["amount"] = data.Amount.map(spark_amount)
    data.attrs["last"] = last
    return data.sort_values(["event_time","transaction_id"])


def history(data, r):
    match = data[data.transaction_id==r.transaction_id]
    keys = ["event_time","Sender_account","Receiver_account","product_code","payment_ccy",
            "amount","Received_currency","Sender_bank_location","Receiver_bank_location"]
    expected = [r.event_time,r.sender_account,r.receiver_account,r.product_code,r.payment_ccy,
                Decimal(str(r.amount_value)),r.received_currency,r.origin,r.destination]
    if len(match)!=1:
        raise SourceMismatch(f"{r.transaction_id}: expected one source record, found {len(match)}")
    actual = match.iloc[0]
    fields = [k for k,v in zip(keys,expected)
              if pd.isna(actual[k]) or pd.isna(v) or actual[k]!=v]
    if fields:
        raise SourceMismatch(f"{r.transaction_id}: mismatched fields {', '.join(fields)}")
    related = data.Sender_account.isin([r.sender_account,r.receiver_account]) | (
        data.Receiver_account.isin([r.sender_account,r.receiver_account]))
    return data[related & (data.event_time<r.event_time) &
                (data.event_time>=r.event_time-pd.Timedelta(days=90))].copy()


def transfers(h):
    return ~h.product_code.isin(["CD","CW"]) & (h.Sender_account!=h.Receiver_account)


def counterparties(h,r):
    lines = []
    for days in (7,30,90):
        window = h[h.event_time>=r.event_time-pd.Timedelta(days=days)]
        sent = window.Sender_account==r.sender_account
        received = window.Receiver_account==r.receiver_account
        pair = sent & received
        edges = transfers(window)
        feature = "pair_count_30d" if days==30 else f"pair_{days}d"
        count = pair.sum() if days==30 else (pair & edges).sum()
        lines.append(f"{days}d | {feature}={count} | sender records {sent.sum()} | "
                     f"recipient records {received.sum()} | distinct transfer recipients "
                     f"{window.loc[sent & edges,'Receiver_account'].nunique()} | distinct transfer "
                     f"senders to recipient {window.loc[received & edges,'Sender_account'].nunique()}")
    return lines


def amounts(h,r):
    sample = h.loc[(h.Sender_account==r.sender_account) & (h.product_code==r.product_code)
                   & (h.payment_ccy==r.payment_ccy),"amount"].tolist()
    if not sample:
        return "No prior same-product, same-currency sender benchmark in 90 days."
    middle = median(sample)
    return (f"90d sender benchmark for {r.product_code} in {r.payment_ccy} "
            f"(n={len(sample)}) | median {middle:f} | current / median {r.amount_value/middle:.2f}x")


def flows(h,r):
    if r.product_code in ("CD","CW") or r.sender_account==r.receiver_account:
        return "Transfer chain check omitted for cash or same-account entries."
    incoming = h[transfers(h) & (h.Receiver_account==r.sender_account) &
                 (h.Received_currency.str.upper().str.strip()==r.payment_ccy) &
                 (h.event_time>=r.event_time-pd.Timedelta(hours=24))]
    refs = ", ".join(incoming.transaction_id.tail(3))
    return (f"Prior 24h | transfers to the sender in the payment currency = {len(incoming)}. "
            + (f"Latest references {refs}. " if refs else "")+"Funding link unverified.")


def risk(r, contributions):
    pair = ["pair_7d","pair_count_30d","pair_90d"]
    lines = []
    if set(pair).issubset(contributions.index):
        lines.append(f"Overlapping pair counts contribute {contributions[pair].sum():+.4f} "
                     "log-odds in total. Treat as one relationship signal.")
    return lines


def collect(path, rows, values, hours=0):
    data = scan(path,rows,track_end=bool(hours))
    context, ledgers = {}, []
    for key,r in rows.iterrows():
        prior = history(data,r)
        context[key] = counterparties(prior,r)+[amounts(prior,r),flows(prior,r)]+risk(r,values.loc[key])
        context[key].extend(prior_review(prior,r))
        prior.insert(0,"alert_id",key)
        ledgers.append(prior)
    result = context,pd.concat(ledgers,ignore_index=True)
    if hours:
        return (*result,followup(data,rows,hours,data.attrs["last"]))
    return result
