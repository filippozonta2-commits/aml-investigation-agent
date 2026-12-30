"""Bounded history only. Exclude every peer in the current second."""
GROUPS = [
    "pair_7d pair_90d unseen_pair_90d pair_gap_90d pair_share_7d pair_share_90d",
    "fanout_7d fanout_30d fanin_7d fanin_30d reverse_7d reverse_30d mutual_30d shared_sources_30d",
    "in_1h in_7d out_7d in_gap_7d in_share_7d out_after_in_1h",
    "equal_7d equal_30d band_24h band_7d sent_sum_7d sent_max_7d",
    "cw_count_7d cw_count_30d cd_count_7d cw_sum_30d cd_sum_30d",
    "sent_7d sent_30d received_7d received_30d product_count_30d",
]
GROUPS = [g.split() for g in GROUPS]
NAMES = sum(GROUPS, [])


def designs(base):
    result = {"baseline": list(base)}
    cols = list(base)
    for key, group in zip("ABCDE", GROUPS[:4] + [GROUPS[4]+GROUPS[5]]):
        cols = cols + group
        result["v3"+key] = cols
    return result


def build(clean):
    from pyspark.sql import functions as f, Window
    c = f.col
    day = 86400
    first = clean.agg(f.min(c("event_time").cast("long"))).first()[0]
    base = clean.select("transaction_id", c("event_time").cast("long").alias("t"),
                        c("Sender_account").alias("a"), c("Receiver_account").alias("b"),
                        c("amount_value").alias("amt"), "payment_ccy", "product_code")
    transfer = (~c("product_code").isin("CD","CW")) & (c("a") != c("b"))
    base = base.withColumn("edge", transfer)
    # One row per endpoint. Incoming copies contribute history but never become predictions.
    timeline = base.withColumn("incoming", f.lit(False)).unionByName(
        base.select("transaction_id","t",c("b").alias("a"),c("a").alias("b"),
                    "amt","payment_ccy","product_code","edge",f.lit(True).alias("incoming")))
    inc = c("incoming")
    out = ~inc & c("edge")
    received = inc & c("edge")

    def w(days, *keys):
        return Window.partitionBy("a", *keys).orderBy("t").rangeBetween(-int(day*days), -1)

    def count(cond, days, *keys):
        return f.count(f.when(cond, 1)).over(w(days,*keys))

    def parties(cond, days):
        return f.collect_set(f.when(cond,c("b"))).over(w(days))

    def ratio(x, y):
        return f.when(c(y)>0,c(x)/c(y))

    d = timeline.select("*", *[
        count(out, n, "b").alias(f"pair_{n}d") for n in (7,90)],
        f.max(f.when(out,c("t"))).over(w(90,"b")).alias("last_pair"),
        count(received,7,"b").alias("reverse_7d"),count(received,30,"b").alias("reverse_30d"),
        parties(out,7).alias("o7"), parties(out,30).alias("o30"),
        parties(received,7).alias("i7"),parties(received,30).alias("i30"),
        count(received,1/24).alias("in_1h"),count(received,7).alias("in_7d"),
        count(out,7).alias("out_7d"),count(out,90).alias("out_90d"),
        f.max(f.when(received,c("t"))).over(w(7)).alias("last_in"),
        count(~inc,7).alias("sent_7d"),count(~inc,30).alias("sent_30d"),
        count(inc,7).alias("rx7"),count(inc,30).alias("rx30"))
    # Bring the recipient's pre-event neighborhood back to the outgoing row.
    same = Window.partitionBy("transaction_id")
    for name, source in [("received_7d","rx7"),("received_30d","rx30"),
                         ("dest7","i7"),("dest30","i30")]:
        d = d.withColumn(name,f.first(f.when(inc,c(source)),ignorenulls=True).over(same))
    d = d.where(~inc).select("*",
        (c("pair_90d")==0).cast("int").alias("unseen_pair_90d"),
        (c("t")-c("last_pair")).alias("pair_gap_90d"),
        ratio("pair_7d","out_7d").alias("pair_share_7d"),
        ratio("pair_90d","out_90d").alias("pair_share_90d"),
        f.size("o7").alias("fanout_7d"),f.size("o30").alias("fanout_30d"),
        f.size("dest7").alias("fanin_7d"),f.size("dest30").alias("fanin_30d"),
        f.size(f.array_intersect("o30","i30")).alias("mutual_30d"),
        f.size(f.array_intersect("i30","dest30")).alias("shared_sources_30d"),
        (c("t")-c("last_in")).alias("in_gap_7d"),
        f.when(c("in_7d")+c("out_7d")>0,c("in_7d")/(c("in_7d")+c("out_7d"))).alias("in_share_7d"),
        (c("edge") & (c("in_1h")>0)).cast("int").alias("out_after_in_1h"),
        f.floor(f.log10(c("amt"))*20).alias("band"))
    cc = "payment_ccy"
    cw, cd = c("product_code")=="CW", c("product_code")=="CD"
    d = d.select("*", f.count("*").over(w(7,cc,"amt")).alias("equal_7d"),
        f.count("*").over(w(30,cc,"amt")).alias("equal_30d"),
        f.count("*").over(w(1,cc,"band")).alias("band_24h"),
        f.count("*").over(w(7,cc,"band")).alias("band_7d"),
        f.sum("amt").over(w(7,cc)).alias("sent_sum_7d"),
        f.max("amt").over(w(7,cc)).alias("sent_max_7d"),
        count(cw,7).alias("cw_count_7d"),count(cw,30).alias("cw_count_30d"),
        count(cd,7).alias("cd_count_7d"),
        f.sum(f.when(cw,c("amt")).otherwise(0)).over(w(30,cc)).alias("cw_sum_30d"),
        f.sum(f.when(cd,c("amt")).otherwise(0)).over(w(30,cc)).alias("cd_sum_30d"),
        f.count("*").over(w(30,"product_code")).alias("product_count_30d"))
    return d.select("transaction_id", *[
        f.when((c("t") >= first + day*(90 if "90d" in name else 30 if "30d" in name
                                      else 7 if "7d" in name else 1 if "24h" in name else 1/24))
               & (c("edge") if name in GROUPS[0] or name.startswith("reverse_") else f.lit(True)),
               c(name)).alias(name) for name in NAMES])
