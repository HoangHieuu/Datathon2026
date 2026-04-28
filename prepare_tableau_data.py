"""
prepare_tableau_data.py
=======================
Datathon 2026 — Data Preprocessing Pipeline for Tableau Dashboards

This script reads all 15 raw CSV files from the dataset/ folder, applies
14 enrichment/transformation steps, and writes 13 CSV files to
tableau_data/ — ready to be connected directly in Tableau Desktop,
Tableau Server, or Tableau Cloud.

Each output file is a "tidy" fact or dimension table designed for
self-service visualization without additional SQL joins.

Output directory: tableau_data/
Runtime: ~1–2 minutes on a modern laptop (total ~277 MB across 13 files)

Author: Datathon 2026 Team
"""

import pandas as pd
import numpy as np
import os
import time

# ── Configuration ──────────────────────────────────────────────────────────────
DATA_DIR  = "data"
OUT_DIR   = "tableau_data"
SEED      = 42

os.makedirs(OUT_DIR, exist_ok=True)

np.random.seed(SEED)

# ── Helper Functions ───────────────────────────────────────────────────────────
def load(name: str, **kw) -> pd.DataFrame:
    """Load a CSV with optional parse_dates, print row/col count."""
    path = os.path.join(DATA_DIR, name)
    df   = pd.read_csv(path, **kw)
    print(f"  [load] {name:<30} {df.shape[0]:>10,} rows  x {df.shape[1]:>2} cols")
    return df


def save(df: pd.DataFrame, name: str) -> None:
    """Write DataFrame to OUT_DIR, print size."""
    path     = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False)
    size_mb  = os.path.getsize(path) / 1024 / 1024
    print(f"  [save] {name:<35} {df.shape[0]:>10,} rows   {size_mb:>6.1f} MB")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load all 15 raw tables
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("STEP 1 — Loading raw data")
print("=" * 65)

orders      = load("orders.csv",       parse_dates=["order_date"])
order_items = load("order_items.csv")
payments    = load("payments.csv")
products    = load("products.csv")
customers   = load("customers.csv",    parse_dates=["signup_date"])
geography   = load("geography.csv")
promotions  = load("promotions.csv",   parse_dates=["start_date", "end_date"])
shipments   = load("shipments.csv",    parse_dates=["ship_date", "delivery_date"])
returns     = load("returns.csv",      parse_dates=["return_date"])
reviews     = load("reviews.csv",      parse_dates=["review_date"])
inventory   = load("inventory.csv",    parse_dates=["snapshot_date"])
web_traffic = load("web_traffic.csv",  parse_dates=["date"])
sales       = load("sales.csv",        parse_dates=["Date"])

print("  [OK] All 13 source files loaded.\n")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — dim_products  (enriched products dimension)
#   Joins: products + reviews (avg rating) + returns (return stats)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 2 — Building dim_products")
print("=" * 65)

dim_products = products.copy()

# a) Margin metrics at product level
dim_products["gross_margin_pct"] = (
    (dim_products["price"] - dim_products["cogs"]) / dim_products["price"] * 100
).round(2)
dim_products["profit_per_unit"] = (dim_products["price"] - dim_products["cogs"]).round(2)

# b) Average rating from reviews (left join — keep all products)
avg_rating = (
    reviews
    .groupby("product_id")["rating"]
    .agg(mean="mean", count="count")
    .reset_index()
)
avg_rating.columns = ["product_id", "avg_rating", "review_count"]

# c) Return statistics (left join)
ret_stats = (
    returns
    .groupby("product_id")
    .agg(
        total_returns    = ("return_id",        "count"),
        total_return_qty = ("return_quantity",  "sum"),
        total_refund     = ("refund_amount",     "sum"),
    )
    .reset_index()
)

dim_products = dim_products.merge(avg_rating,  on="product_id", how="left")
dim_products = dim_products.merge(ret_stats,  on="product_id", how="left")

# d) Fill NaN for products with no reviews / returns
for col in ["review_count", "total_returns", "total_return_qty"]:
    dim_products[col] = dim_products[col].fillna(0).astype(int)
dim_products["total_refund"] = dim_products["total_refund"].fillna(0)
dim_products["avg_rating"]   = dim_products["avg_rating"].fillna(0).round(2)

save(dim_products, "dim_products.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — dim_geography  (plain copy, used for filtering)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 3 — Saving dim_geography")
print("=" * 65)
save(geography, "dim_geography.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — dim_promotions  (plain copy)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 4 — Saving dim_promotions")
print("=" * 65)
save(promotions, "dim_promotions.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — fact_orders_enriched  (central fact table, grain = line item)
#   Joins 5 tables: order_items → orders → products → payments → geography
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 5 — Building fact_orders_enriched  (JOIN 5 tables)")
print("=" * 65)

# Root: order_items
fact = order_items.copy()

# Join orders
fact = fact.merge(
    orders[["order_id", "order_date", "customer_id", "zip",
            "order_status", "payment_method", "device_type", "order_source"]],
    on="order_id", how="left"
)

# Join products
fact = fact.merge(
    products[["product_id", "product_name", "category", "segment",
              "size", "color", "price", "cogs"]],
    on="product_id", how="left"
)

# Join payments
fact = fact.merge(
    payments[["order_id", "payment_value", "installments"]],
    on="order_id", how="left"
)

# Join geography (deduplicated on zip)
fact = fact.merge(
    geography[["zip", "city", "region"]].drop_duplicates(subset="zip"),
    on="zip", how="left"
)

# ── Computed fields ────────────────────────────────────────────────────────────
# Line-level revenue / cost / margin
fact["line_revenue"]       = (fact["quantity"] * fact["unit_price"]).round(2)
fact["line_cost"]          = (fact["quantity"] * fact["cogs"]).round(2)
fact["line_gross_profit"]  = (fact["line_revenue"] - fact["line_cost"]).round(2)
fact["line_margin_pct"]    = np.where(
    fact["line_revenue"] > 0,
    (fact["line_gross_profit"] / fact["line_revenue"] * 100).round(2),
    0.0
)

# Promotion flag
fact["has_promo"] = (
    fact["promo_id"].notna() & (fact["promo_id"].astype(str).str.strip() != "")
).astype(int)

# Discount percentage of original price
original_price = fact["unit_price"] + fact["discount_amount"] / fact["quantity"].replace(0, 1)
fact["discount_pct"] = np.where(
    original_price > 0,
    (fact["discount_amount"] / (original_price * fact["quantity"]) * 100).round(2),
    0.0
)

# ── Date dimensions ────────────────────────────────────────────────────────────
fact["order_year"]     = fact["order_date"].dt.year
fact["order_month"]    = fact["order_date"].dt.month
fact["order_quarter"]  = fact["order_date"].dt.quarter
fact["order_dow"]      = fact["order_date"].dt.dayofweek          # 0=Monday
fact["order_dow_name"] = fact["order_date"].dt.day_name()
fact["order_ym"]       = fact["order_date"].dt.to_period("M").astype(str)

save(fact, "fact_orders_enriched.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — fact_returns_enriched
#   Returns + Products + Orders  →  days_to_return
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 6 — Building fact_returns_enriched")
print("=" * 65)

fact_ret = returns.copy()
fact_ret = fact_ret.merge(
    products[["product_id", "product_name", "category", "segment",
              "size", "color", "price", "cogs"]],
    on="product_id", how="left"
)
fact_ret = fact_ret.merge(
    orders[["order_id", "order_date", "customer_id", "order_source", "device_type"]],
    on="order_id", how="left"
)
fact_ret["days_to_return"] = (
    fact_ret["return_date"] - fact_ret["order_date"]
).dt.days

# Classify return speed
fact_ret["return_speed"] = pd.cut(
    fact_ret["days_to_return"],
    bins=[-1, 7, 14, 30, 90, 9999],
    labels=["<=7 days", "8-14 days", "15-30 days", "31-90 days", "90+ days"]
)

save(fact_ret, "fact_returns_enriched.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — dim_customers_rfm  (RFM Segmentation)
#   Reference date = max order_date + 1 day
#   R_score / F_score / M_score → quintile labels (1–5)
#   8-segment customer classification
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 7 — Building dim_customers_rfm  (RFM Segmentation)")
print("=" * 65)

ref_date = orders["order_date"].max() + pd.Timedelta(days=1)

# Aggregate per customer (exclude cancelled orders)
rfm = orders[orders["order_status"] != "cancelled"].merge(
    payments[["order_id", "payment_value"]], on="order_id", how="left"
)

rfm_agg = (
    rfm
    .groupby("customer_id")
    .agg(
        last_order_date  = ("order_date",       "max"),
        first_order_date = ("order_date",       "min"),
        frequency        = ("order_id",         "nunique"),
        monetary         = ("payment_value",     "sum"),
        avg_order_value  = ("payment_value",    "mean"),
    )
    .reset_index()
)
rfm_agg["recency_days"] = (ref_date - rfm_agg["last_order_date"]).dt.days
rfm_agg["tenure_days"]  = (ref_date - rfm_agg["first_order_date"]).dt.days

# Quintile scores (1–5), handling ties with rank(method="first")
rfm_agg["R_score"] = pd.qcut(rfm_agg["recency_days"],  q=5, labels=[5,4,3,2,1]).astype(int)
rfm_agg["F_score"] = pd.qcut(rfm_agg["frequency"].rank(method="first"), q=5, labels=[1,2,3,4,5]).astype(int)
rfm_agg["M_score"] = pd.qcut(rfm_agg["monetary"].rank(method="first"),  q=5, labels=[1,2,3,4,5]).astype(int)
rfm_agg["RFM_score"] = rfm_agg["R_score"] * 100 + rfm_agg["F_score"] * 10 + rfm_agg["M_score"]

# ── Segment assignment ────────────────────────────────────────────────────────
def rfm_segment(row):
    r, f, m = row["R_score"], row["F_score"], row["M_score"]
    if   r >= 4 and f >= 4:                  return "Champions"
    elif r >= 3 and f >= 3:                  return "Loyal Customers"
    elif r >= 4 and f <= 2:                  return "New Customers"
    elif r >= 3 and m >= 3:                  return "Potential Loyalists"
    elif r <= 2 and f >= 3:                  return "At Risk"
    elif r <= 2 and f >= 4 and m >= 4:       return "Cant Lose Them"
    elif r <= 2 and f <= 2:                   return "Lost"
    elif r == 3 and f <= 2:                  return "About To Sleep"
    else:                                    return "Need Attention"

rfm_agg["rfm_segment"] = rfm_agg.apply(rfm_segment, axis=1)

# Merge demographics onto RFM
dim_cust = customers.merge(rfm_agg, on="customer_id", how="left")
dim_cust = dim_cust.merge(
    geography[["zip", "region"]].drop_duplicates(subset="zip"),
    on="zip", how="left"
)
dim_cust["frequency"]    = dim_cust["frequency"].fillna(0).astype(int)
dim_cust["monetary"]     = dim_cust["monetary"].fillna(0)
dim_cust["rfm_segment"]   = dim_cust["rfm_segment"].fillna("Never Purchased")

# Ref date column (useful in Tableau as a parameter)
dim_cust["analysis_date"] = ref_date

save(dim_cust, "dim_customers_rfm.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8 — fact_shipments  (enriched shipments)
#   delivery_days, processing_days, total_lead_time, delivery_bucket
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 8 — Building fact_shipments")
print("=" * 65)

fact_ship = shipments.copy()
fact_ship["delivery_days"]   = (fact_ship["delivery_date"] - fact_ship["ship_date"]).dt.days

fact_ship = fact_ship.merge(
    orders[["order_id", "order_date", "zip", "order_status"]],
    on="order_id", how="left"
)
fact_ship["processing_days"]  = (fact_ship["ship_date"] - fact_ship["order_date"]).dt.days
fact_ship["total_lead_time"]  = (fact_ship["delivery_date"] - fact_ship["order_date"]).dt.days

fact_ship["delivery_bucket"] = pd.cut(
    fact_ship["delivery_days"],
    bins=[-1, 2, 5, 7, 14, 999],
    labels=["1-2 days", "3-5 days", "6-7 days", "8-14 days", "15+ days"]
)

# Delivery performance flag
fact_ship["on_time_3d"]  = (fact_ship["delivery_days"] <= 3).astype(int)
fact_ship["on_time_5d"]  = (fact_ship["delivery_days"] <= 5).astype(int)
fact_ship["free_ship"]   = (fact_ship["shipping_fee"] == 0).astype(int)

save(fact_ship, "fact_shipments.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9 — fact_sales_daily  (daily revenue, rolling averages, YoY growth)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 9 — Building fact_sales_daily")
print("=" * 65)

fact_sales = sales.copy()
fact_sales.columns = ["date", "revenue", "cogs"]

fact_sales["gross_profit"]     = (fact_sales["revenue"] - fact_sales["cogs"]).round(2)
fact_sales["gross_margin_pct"] = (
    fact_sales["gross_profit"] / fact_sales["revenue"] * 100
).round(2)
fact_sales["year_month"] = fact_sales["date"].dt.to_period("M").astype(str)

# Rolling averages (sort first to ensure chronological order)
fact_sales = fact_sales.sort_values("date").reset_index(drop=True)
fact_sales["revenue_ma7"]  = fact_sales["revenue"].rolling(7,  min_periods=1).mean().round(2)
fact_sales["revenue_ma30"] = fact_sales["revenue"].rolling(30, min_periods=1).mean().round(2)
fact_sales["revenue_ma90"] = fact_sales["revenue"].rolling(90, min_periods=1).mean().round(2)

# Year-over-year growth (same day last year)
fact_sales["revenue_ly"] = fact_sales["revenue"].shift(365)
fact_sales["yoy_growth_pct"] = np.where(
    fact_sales["revenue_ly"] > 0,
    ((fact_sales["revenue"] - fact_sales["revenue_ly"])
     / fact_sales["revenue_ly"] * 100).round(2),
    np.nan
)
fact_sales.drop(columns=["revenue_ly"], inplace=True)

# Calendar date parts
fact_sales["year"]        = fact_sales["date"].dt.year
fact_sales["month"]       = fact_sales["date"].dt.month
fact_sales["quarter"]     = fact_sales["date"].dt.quarter
fact_sales["day_of_year"] = fact_sales["date"].dt.dayofyear
fact_sales["dow"]         = fact_sales["date"].dt.dayofweek
fact_sales["dow_name"]    = fact_sales["date"].dt.day_name()

# Month-on-month (MoM) growth using year_month grouping
fact_sales_sorted = fact_sales.sort_values("date")
monthly_rev = fact_sales_sorted.groupby("year_month")["revenue"].sum().reset_index()
monthly_rev.columns = ["year_month", "monthly_revenue"]
monthly_rev["revenue_prev"] = monthly_rev["monthly_revenue"].shift(1)
monthly_rev["mom_growth_pct"] = np.where(
    monthly_rev["revenue_prev"] > 0,
    ((monthly_rev["monthly_revenue"] - monthly_rev["revenue_prev"])
     / monthly_rev["revenue_prev"] * 100).round(2),
    np.nan
)
fact_sales = fact_sales.merge(monthly_rev[["year_month", "monthly_revenue", "mom_growth_pct"]],
                               on="year_month", how="left")

save(fact_sales, "fact_sales_daily.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10 — fact_inventory  (inventory health labels)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 10 — Building fact_inventory")
print("=" * 65)

fact_inv = inventory.copy()

# Pull price and cogs from products table
fact_inv = fact_inv.merge(
    products[["product_id", "price", "cogs"]],
    on="product_id", how="left"
)

# Inventory value (retail and cost, in VND)
fact_inv["inventory_value_retail"] = (fact_inv["stock_on_hand"] * fact_inv["price"]).round(2)
fact_inv["inventory_value_cost"]   = (fact_inv["stock_on_hand"] * fact_inv["cogs"]).round(2)

# Gross margin per unit for inventory analysis
fact_inv["gross_margin_per_unit"] = (
    (fact_inv["price"] - fact_inv["cogs"])
    / fact_inv["price"].replace(0, np.nan) * 100
).round(2)

# Inventory health classification
def inv_health(row):
    if row["stockout_flag"]  == 1: return "Stockout"
    elif row["overstock_flag"] == 1: return "Overstock"
    elif row["reorder_flag"]  == 1: return "Reorder Needed"
    else:                           return "Healthy"

fact_inv["inventory_health"] = fact_inv.apply(inv_health, axis=1)

# Average daily units sold
fact_inv["avg_daily_units_sold"] = (
    fact_inv["units_sold"] / fact_inv["snapshot_date"].dt.days_in_month
).round(2)

# Inventory days of supply
fact_inv["inv_days_supply"] = (
    fact_inv["stock_on_hand"] / fact_inv["avg_daily_units_sold"].replace(0, np.nan)
).round(1)

# Snapshot date parts
fact_inv["year"]  = fact_inv["snapshot_date"].dt.year
fact_inv["month"] = fact_inv["snapshot_date"].dt.month

save(fact_inv, "fact_inventory.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11 — fact_web_traffic  (enriched web traffic)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 11 — Building fact_web_traffic")
print("=" * 65)

fact_web = web_traffic.copy()

# Rename date column to avoid reserved-word conflicts in Tableau/SQL
fact_web.rename(columns={"date": "traffic_date"}, inplace=True)

# Derived engagement metrics
fact_web["pages_per_session"]    = (fact_web["page_views"] / fact_web["sessions"]).round(2)
fact_web["sessions_per_visitor"] = (fact_web["sessions"] / fact_web["unique_visitors"].replace(0, np.nan)).round(2)
fact_web["bounce_rate_pct"]     = (fact_web["bounce_rate"] * 100).round(4)

# Date parts
fact_web["year"]    = fact_web["traffic_date"].dt.year
fact_web["month"]   = fact_web["traffic_date"].dt.month
fact_web["quarter"] = fact_web["traffic_date"].dt.quarter

# Traffic source grouping (online vs offline channels)
fact_web["channel_type"] = fact_web["traffic_source"].replace({
    "email_campaign": "Owned",
    "social_media":  "Social",
    "paid_search":   "Paid",
    "organic_search":"Organic",
    "referral":      "Referral",
    "direct":        "Direct",
})

save(fact_web, "fact_web_traffic.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 12 — agg_cohort_retention  (24-month cohort retention matrix)
#   Cohort = first purchase month (year-month)
#   Period number = months since first purchase
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 12 — Building agg_cohort_retention")
print("=" * 65)

# 1. Identify cohort = first purchase month per customer (exclude cancelled)
first_order = (
    orders[orders["order_status"] != "cancelled"]
    .groupby("customer_id")["order_date"]
    .min()
    .reset_index()
)
first_order.columns = ["customer_id", "cohort_date"]
first_order["cohort_month"] = first_order["cohort_date"].dt.to_period("M")

# 2. Attach cohort month to all orders
orders_cohort = (
    orders[orders["order_status"] != "cancelled"]
    [["customer_id", "order_date"]]
    .copy()
)
orders_cohort["order_month"] = orders_cohort["order_date"].dt.to_period("M")
orders_cohort = orders_cohort.merge(
    first_order[["customer_id", "cohort_month"]], on="customer_id"
)

# 3. Period number (months since first purchase)
orders_cohort["period_number"] = (
    (orders_cohort["order_month"].dt.year  - orders_cohort["cohort_month"].dt.year) * 12
    +
    (orders_cohort["order_month"].dt.month - orders_cohort["cohort_month"].dt.month)
)

# 4. Retention matrix: cohort × period
cohort_sizes = (
    orders_cohort
    .groupby("cohort_month")["customer_id"]
    .nunique()
    .reset_index()
)
cohort_sizes.columns = ["cohort_month", "cohort_size"]

retention = (
    orders_cohort
    .groupby(["cohort_month", "period_number"])["customer_id"]
    .nunique()
    .reset_index()
)
retention.columns = ["cohort_month", "period_number", "active_customers"]
retention = retention.merge(cohort_sizes, on="cohort_month")
retention["retention_rate"] = (
    retention["active_customers"] / retention["cohort_size"] * 100
).round(2)
retention["cohort_month_str"] = retention["cohort_month"].astype(str)

# Keep only 0–24 months (2-year window)
retention = retention[retention["period_number"] <= 24]

# Pivot to wide format: rows = cohort_month, cols = period_number
retention_wide = retention.pivot(
    index="cohort_month_str",
    columns="period_number",
    values="retention_rate"
)
retention_wide.columns = [f"period_{c}" for c in retention_wide.columns]
retention_wide = retention_wide.reset_index().rename(columns={"cohort_month_str": "cohort_month"})

# Cohort size lookup table
cohort_size_df = cohort_sizes.copy()
cohort_size_df["cohort_month"] = cohort_size_df["cohort_month"].astype(str)
cohort_size_df.columns = ["cohort_month", "cohort_size"]

retention_wide = retention_wide.merge(cohort_size_df, on="cohort_month", how="left")

save(retention,     "agg_cohort_retention.csv")
save(retention_wide, "agg_cohort_retention_wide.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 13 — agg_monthly_summary  (monthly KPI rollup)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 13 — Building agg_monthly_summary")
print("=" * 65)

monthly = (
    fact_sales
    .groupby("year_month")
    .agg(
        revenue        = ("revenue",        "sum"),
        cogs           = ("cogs",           "sum"),
        gross_profit   = ("gross_profit",    "sum"),
        avg_daily_rev  = ("revenue",         "mean"),
        days_in_month  = ("revenue",         "count"),
        yoy_growth_avg = ("yoy_growth_pct", "mean"),
        mom_growth_avg = ("mom_growth_pct", "mean"),
    )
    .reset_index()
)
monthly["revenue_prev"] = monthly["revenue"].shift(1)
monthly["mom_growth_pct"] = np.where(
    monthly["revenue_prev"] > 0,
    ((monthly["revenue"] - monthly["revenue_prev"])
     / monthly["revenue_prev"] * 100).round(2),
    np.nan
)
monthly.drop(columns=["revenue_prev"], inplace=True)
monthly["gross_margin_pct"] = (
    monthly["gross_profit"] / monthly["revenue"] * 100
).round(2)

# Parse year/month for sorting
monthly["year"]  = monthly["year_month"].str[:4].astype(int)
monthly["month"] = monthly["year_month"].str[5:7].astype(int)

save(monthly, "agg_monthly_summary.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 14 — agg_reviews_summary  (rating by month × category)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("STEP 14 — Building agg_reviews_summary")
print("=" * 65)

reviews_enriched = reviews.merge(
    products[["product_id", "category", "segment"]],
    on="product_id", how="left"
)
reviews_enriched["review_ym"] = reviews_enriched["review_date"].dt.to_period("M").astype(str)
reviews_enriched["review_year"]  = reviews_enriched["review_date"].dt.year
reviews_enriched["review_month"] = reviews_enriched["review_date"].dt.month

rev_summary = (
    reviews_enriched
    .groupby(["review_ym", "category"])
    .agg(
        avg_rating   = ("rating",              "mean"),
        review_count = ("review_id",            "count"),
        pct_5_star   = ("rating", lambda x: (x == 5).mean() * 100),
        pct_4_star   = ("rating", lambda x: (x == 4).mean() * 100),
        pct_1_star   = ("rating", lambda x: (x == 1).mean() * 100),
        avg_rating_r = ("rating",              "mean"),   # duplicate name for rename below
    )
    .reset_index()
    .rename(columns={"avg_rating_r": "avg_rating_rounded"})
)
rev_summary["avg_rating_rounded"] = rev_summary["avg_rating"].round(2)

save(reviews_enriched, "fact_reviews_enriched.csv")
save(rev_summary,      "agg_reviews_summary.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# BONUS — fact_orders_daily_agg  (daily order-level aggregation for Tableau)
#   A pre-aggregated daily summary that Tableau can consume without joins
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("BONUS — Building fact_orders_daily_agg")
print("=" * 65)

# Daily order-level: orders + payments joined, then aggregated by date
daily_orders = (
    orders[orders["order_status"] != "cancelled"]
    .merge(payments[["order_id", "payment_value"]], on="order_id", how="left")
    .merge(geography[["zip", "region"]].drop_duplicates(subset="zip"),
           on="zip", how="left")
)
daily_agg = (
    daily_orders
    .groupby(["order_date", "region"])
    .agg(
        orders_count  = ("order_id",       "nunique"),
        customers_cnt = ("customer_id",    "nunique"),
        total_revenue = ("payment_value", "sum"),
        avg_order_val = ("payment_value", "mean"),
    )
    .reset_index()
)
daily_agg.columns = [
    "date", "region", "orders_count", "customers_count", "total_revenue", "avg_order_value"
]
daily_agg["year"]     = daily_agg["date"].dt.year
daily_agg["month"]    = daily_agg["date"].dt.month
daily_agg["quarter"] = daily_agg["date"].dt.quarter
daily_agg["year_month"] = daily_agg["date"].dt.to_period("M").astype(str)

save(daily_agg, "fact_orders_daily_agg.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# BONUS — fact_returns_daily_agg  (daily returns aggregation)
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("BONUS — Building fact_returns_daily_agg")
print("=" * 65)

daily_returns = (
    returns
    .merge(orders[["order_id", "order_date"]], on="order_id", how="left")
    .merge(products[["product_id", "category", "segment"]], on="product_id", how="left")
)
daily_ret_agg = (
    daily_returns
    .groupby(["return_date", "category"])
    .agg(
        return_count   = ("return_id",        "count"),
        return_qty     = ("return_quantity",  "sum"),
        refund_total   = ("refund_amount",     "sum"),
    )
    .reset_index()
)
daily_ret_agg.columns = [
    "date", "category", "return_count", "return_qty", "refund_total"
]
daily_ret_agg["year"]  = daily_ret_agg["date"].dt.year
daily_ret_agg["month"] = daily_ret_agg["date"].dt.month

save(daily_ret_agg, "fact_returns_daily_agg.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("PIPELINE COMPLETE")
print("=" * 65)

files = sorted(os.listdir(OUT_DIR))
total_size = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in files) / 1024 / 1024

print(f"\nOutput directory : {OUT_DIR}/")
print(f"Total files     : {len(files)}")
print(f"Total size      : {total_size:.1f} MB")
print("\nFiles produced:")
for f in files:
    size = os.path.getsize(os.path.join(OUT_DIR, f)) / 1024 / 1024
    rows = pd.read_csv(os.path.join(OUT_DIR, f)).shape[0]
    print(f"  {f:<45} {rows:>10,} rows   {size:>6.1f} MB")

print(f"\nPipeline finished in {time.time():.1f}s (wall clock)")
print("\nNext step: Open Tableau, connect to the 'tableau_data/' folder,")
print("and start building your 4–5 dashboards.")
