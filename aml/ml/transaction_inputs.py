"""Explicit model inputs for the transaction-only LightGBM experiment."""
VERSION = "transaction-v1"
BEHAVIOR = """
product_code payment_ccy log_amount sent_count_1h sent_count_24h distinct_receivers_24h
received_count_24h distinct_senders_24h pair_count_30d unseen_pair_30d sent_amount_24h
amount_n_30d amount_mean_30d amount_std_30d amount_zscore_30d distinct_products_24h
product_sent_count_24h product_sent_amount_24h product_usage_ratio_30d new_product_flag_30d
product_amount_mean_30d product_amount_zscore_30d time_since_last_transaction
currency_conversion_flag cross_border_flag amount_percentile amount_to_median_ratio
""".split()
FLOW = """prior_incoming prior_deposit reverse_transfer same_amount_count
outward_transfer destination_score destination_unmapped""".split()
# Other V2 flags depend on first-ever or cumulative history. Totals mix all rules.
FLAGS = ["AML008", "AML011", "AML012"]
RULES = FLAGS + [k + "_missing" for k in FLAGS]


def feature_sets():
    a = BEHAVIOR + FLOW
    return {"A": a, "B": RULES.copy(), "C": a + RULES}
