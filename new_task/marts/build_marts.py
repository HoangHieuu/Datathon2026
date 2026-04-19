"""Datathon 2026 — Build New Analytical Marts.

This module constructs the 4 new fact tables specified in data_requirements_datathon_en.md:

    1. fact_daily_business        — daily commercial + traffic KPIs
    2. fact_customer_summary     — customer-level profitability + segmentation
    3. fact_product_monthly      — SKU-level inventory + product health KPIs
    4. fact_promotion_performance — campaign-level promo ROI + discount metrics
"""

import pandas as pd
import numpy as np
from .config import (
    ORDERS_FILE, ORDER_ITEMS_FILE, PAYMENTS_FILE, SHIPMENTS_FILE,
    RETURNS_FILE, CUSTOMERS_FILE, PRODUCTS_FILE, PROMOTIONS_FILE,
    INVENTORY_FILE, WEB_TRAFFIC_FILE, REVIEWS_FILE, GEOGRAPHY_FILE, MART_DIR,
)


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def _load_raw():
    """Load all raw source tables once."""
    return {
        "orders":      pd.read_csv(ORDERS_FILE,      parse_dates=["order_date"]),
        "order_items": pd.read_csv(ORDER_ITEMS_FILE),
        "payments":    pd.read_csv(PAYMENTS_FILE),
        "shipments":   pd.read_csv(SHIPMENTS_FILE,   parse_dates=["ship_date", "delivery_date"]),
        "returns":     pd.read_csv(RETURNS_FILE,    parse_dates=["return_date"]),
        "customers":   pd.read_csv(CUSTOMERS_FILE,    parse_dates=["signup_date"]),
        "products":    pd.read_csv(PRODUCTS_FILE),
        "promotions":  pd.read_csv(PROMOTIONS_FILE,  parse_dates=["start_date", "end_date"]),
        "inventory":   pd.read_csv(INVENTORY_FILE,    parse_dates=["snapshot_date"]),
        "web_traffic": pd.read_csv(WEB_TRAFFIC_FILE, parse_dates=["date"]),
        "reviews":     pd.read_csv(REVIEWS_FILE,      parse_dates=["review_date"]),
        "geography":   pd.read_csv(GEOGRAPHY_FILE),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. fact_daily_business
# ─────────────────────────────────────────────────────────────────────────────
# Grain: 1 row = 1 calendar date
# KPIs:  gross_profit, gross_margin_pct, net_revenue, AOV,
#        conversion_proxy, pages_per_session, page_depth, revenue_per_session

def build_fact_daily_business(raw: dict) -> pd.DataFrame:
    orders      = raw["orders"]
    order_items = raw["order_items"]
    payments    = raw["payments"]
    returns     = raw["returns"]
    products    = raw["products"]
    promotions  = raw["promotions"]
    web_traffic = raw["web_traffic"]

    # ── Line-level revenue / COGS / discount ──────────────────────────────────
    items = order_items.merge(
        products[["product_id", "price", "cogs"]], on="product_id", how="left"
    )
    items["line_revenue"]   = items["quantity"] * items["price"]
    items["line_cogs"]      = items["quantity"] * items["cogs"]
    items["line_discount"]  = items["discount_amount"]

    order_rev = (
        items.groupby("order_id")
        .agg(revenue=("line_revenue", "sum"),
             cogs=("line_cogs", "sum"),
             discount_amount=("line_discount", "sum"))
        .reset_index()
    )

    # Join order date
    order_rev = order_rev.merge(
        orders[["order_id", "order_date"]], on="order_id", how="left"
    )
    order_rev["order_date"] = pd.to_datetime(order_rev["order_date"])

    # ── Daily revenue / orders ────────────────────────────────────────────────
    daily = (
        order_rev.groupby("order_date")
        .agg(
            Revenue        =("revenue",         "sum"),
            COGS           =("cogs",            "sum"),
            discount_amount=("discount_amount", "sum"),
            orders_count   =("order_id",        "nunique"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    # ── Daily refunds ──────────────────────────────────────────────────────────
    daily_refunds = (
        returns.groupby("return_date")["refund_amount"]
        .sum()
        .reset_index()
        .rename(columns={"return_date": "date"})
    )
    daily_refunds["date"] = pd.to_datetime(daily_refunds["date"])

    # ── Daily AOV (payment value / orders) ────────────────────────────────────
    daily_payments = (
        payments.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
    )
    daily_payments["order_date"] = pd.to_datetime(daily_payments["order_date"])
    daily_aov = (
        daily_payments.groupby("order_date")
        .agg(
            payment_value=("payment_value", "sum"),
            aov_denom    =("order_id",     "nunique"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )
    daily_aov["date"] = pd.to_datetime(daily_aov["date"])

    # ── Web traffic ───────────────────────────────────────────────────────────
    traffic = web_traffic.copy()
    traffic["date"] = pd.to_datetime(traffic["date"])
    traffic_grouped = (
        traffic.groupby("date")
        .agg(
            sessions      =("sessions",       "sum"),
            unique_visitors=("unique_visitors","sum"),
            page_views    =("page_views",     "sum"),
            bounce_rate   =("bounce_rate",    "mean"),
        )
        .reset_index()
    )

    # ── Promo active flag (date falls inside any promo window) ────────────────
    promo_rows = []
    for _, promo in promotions.iterrows():
        for d in pd.date_range(promo["start_date"], promo["end_date"], freq="D"):
            promo_rows.append({"date": d})
    promo_flags = pd.DataFrame(promo_rows).drop_duplicates("date")
    promo_flags["promo_active_flag"] = 1
    promo_flags["date"] = pd.to_datetime(promo_flags["date"])

    # ── Assemble ───────────────────────────────────────────────────────────────
    df = daily.copy()
    df = df.merge(daily_refunds,   on="date", how="left")
    df = df.merge(daily_aov,       on="date", how="left")
    df = df.merge(traffic_grouped, on="date", how="left")
    df = df.merge(promo_flags[["date", "promo_active_flag"]], on="date", how="left")
    df["promo_active_flag"] = df["promo_active_flag"].fillna(0).astype(int)

    # ── Embedded KPIs ─────────────────────────────────────────────────────────
    df["average_discount"]      = df["discount_amount"] / df["orders_count"].replace(0, np.nan)
    df["gross_profit"]          = df["Revenue"] - df["COGS"]
    df["gross_margin_pct"]      = df["gross_profit"] / df["Revenue"].replace(0, np.nan)
    df["net_revenue"]           = df["Revenue"] - df["refund_amount"].fillna(0)
    df["AOV"]                   = df["payment_value"] / df["aov_denom"].replace(0, np.nan)
    df["conversion_proxy"]      = df["orders_count"] / df["sessions"].replace(0, np.nan)
    df["pages_per_session"]    = df["page_views"] / df["sessions"].replace(0, np.nan)
    df["page_depth"]            = df["page_views"] / df["sessions"].replace(0, np.nan)
    df["revenue_per_session"]   = df["Revenue"] / df["sessions"].replace(0, np.nan)

    base_cols = [
        "date", "Revenue", "COGS", "orders_count", "sessions", "unique_visitors",
        "page_views", "bounce_rate", "promo_active_flag", "average_discount",
    ]
    kpi_cols = [
        "gross_profit", "gross_margin_pct", "net_revenue", "AOV",
        "conversion_proxy", "pages_per_session", "page_depth", "revenue_per_session",
    ]
    df = df[[c for c in base_cols if c in df.columns] +
            [c for c in kpi_cols  if c in df.columns]]
    return df.sort_values("date").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 2. fact_customer_summary
# ─────────────────────────────────────────────────────────────────────────────
# Grain: 1 row = 1 customer_id
# KPIs:  first_order_date, last_order_date, orders_count, gross_spend,
#        refund_total, net_spend, average_order_value, return_rate,
#        customer_tenure_days, net_clv, returner_flag, high_value_flag,
#        promo_dependency_customer

def build_fact_customer_summary(raw: dict) -> pd.DataFrame:
    orders      = raw["orders"]
    order_items = raw["order_items"]
    payments    = raw["payments"]
    returns     = raw["returns"]
    customers   = raw["customers"]
    products    = raw["products"]
    geography   = raw["geography"]

    # Payment per order
    order_pay = (
        payments.groupby("order_id")["payment_value"]
        .sum()
        .reset_index()
    )

    # Revenue per order
    items = order_items.merge(
        products[["product_id", "price", "cogs"]], on="product_id", how="left"
    )
    items["line_revenue"] = items["quantity"] * items["price"]
    order_rev = (
        items.groupby("order_id")["line_revenue"]
        .sum()
        .reset_index()
        .rename(columns={"line_revenue": "order_revenue"})
    )

    # Refund per order
    order_refund = (
        returns.groupby("order_id")["refund_amount"]
        .sum()
        .reset_index()
        .rename(columns={"refund_amount": "order_refund"})
    )

    # Promo flag per order (any line with a promo_id)
    order_promo = (
        order_items.assign(is_promo=lambda x: x["promo_id"].notna().astype(int))
        .groupby("order_id")["is_promo"]
        .max()
        .reset_index()
    )

    # Assemble order-level view
    o = orders[["order_id", "order_date", "customer_id"]].copy()
    o = o.merge(order_pay,    on="order_id", how="left")
    o = o.merge(order_rev,    on="order_id", how="left")
    o = o.merge(order_refund, on="order_id", how="left")
    o = o.merge(order_promo,  on="order_id", how="left")
    o["order_revenue"] = o["order_revenue"].fillna(0)
    o["order_refund"]  = o["order_refund"].fillna(0)
    o["is_promo"]      = o["is_promo"].fillna(0).astype(int)
    o["order_date"]    = pd.to_datetime(o["order_date"])

    # Customer base attributes — customers has zip; geography maps zip → region
    geo_region = (
        geography[["zip", "region"]]
        .drop_duplicates("zip")
    )
    cust = (
        customers[["customer_id", "gender", "age_group", "city", "signup_date", "zip"]]
        .merge(geo_region, on="zip", how="left")
        .drop(columns=["zip"])
    )

    # Customer-level aggregations
    agg = (
        o.groupby("customer_id")
        .agg(
            first_order_date=("order_date",  "min"),
            last_order_date =("order_date",  "max"),
            orders_count    =("order_id",    "nunique"),
            gross_spend     =("payment_value","sum"),
            promo_orders    =("is_promo",    "sum"),
        )
        .reset_index()
    )
    refund_agg = (
        o.groupby("customer_id")["order_refund"]
        .sum()
        .reset_index()
        .rename(columns={"order_refund": "refund_total"})
    )

    # Purchased units per customer
    purchased = (
        order_items.merge(orders[["order_id", "customer_id"]], on="order_id", how="left")
        .groupby("customer_id")["quantity"]
        .sum()
        .reset_index()
        .rename(columns={"quantity": "purchased_units"})
    )

    # Returned units per customer
    returned = (
        returns.merge(orders[["order_id", "customer_id"]], on="order_id", how="left")
        .groupby("customer_id")["return_quantity"]
        .sum()
        .reset_index()
        .rename(columns={"return_quantity": "returned_units"})
    )

    # Combine
    df = cust.merge(agg,        on="customer_id", how="inner")
    df = df.merge(refund_agg,  on="customer_id", how="left")
    df = df.merge(purchased,   on="customer_id", how="left")
    df = df.merge(returned,    on="customer_id", how="left")
    df["refund_total"]    = df["refund_total"].fillna(0)
    df["purchased_units"] = df["purchased_units"].fillna(0)
    df["returned_units"]  = df["returned_units"].fillna(0)

    # ── Embedded KPIs ─────────────────────────────────────────────────────────
    df["net_spend"]              = df["gross_spend"] - df["refund_total"]
    df["average_order_value"]    = df["gross_spend"] / df["orders_count"].replace(0, np.nan)
    df["return_rate"]            = df["returned_units"] / df["purchased_units"].replace(0, np.nan)
    df["customer_tenure_days"]   = (df["last_order_date"] - df["first_order_date"]).dt.days
    df["net_clv"]                = df["net_spend"]
    df["returner_flag"]         = (df["return_rate"] > 0.10).astype(int)
    df["high_value_flag"]        = (df["net_spend"] > df["net_spend"].quantile(0.80)).astype(int)
    df["promo_dependency_customer"] = df["promo_orders"] / df["orders_count"].replace(0, np.nan)

    drop_cols = ["purchased_units", "returned_units", "promo_orders"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    return df.sort_values("customer_id").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 3. fact_product_monthly
# ─────────────────────────────────────────────────────────────────────────────
# Grain: 1 row = (product_id, month)
# KPIs:  gross_margin_per_unit, stockout_rate, inventory_turnover,
#        sell_through_rate, sell_through_gap, return_ratio,
#        overstock_flag, reorder_flag

def build_fact_product_monthly(raw: dict) -> pd.DataFrame:
    inventory   = raw["inventory"]
    products    = raw["products"]
    returns     = raw["returns"]
    order_items = raw["order_items"]
    orders      = raw["orders"]

    inv = inventory.copy()
    inv["snapshot_date"] = pd.to_datetime(inv["snapshot_date"])
    inv["year"]  = inv["snapshot_date"].dt.year
    inv["month"] = inv["snapshot_date"].dt.month
    # product_name, category, segment already in inventory; merge price & cogs from products
    inv = inv.merge(
        products[["product_id", "price", "cogs"]],
        on="product_id", how="left"
    )

    # Days in month (for stockout_rate denominator)
    days_in_month = pd.PeriodIndex(inv["snapshot_date"], freq="D").days_in_month
    inv["days_in_month"] = days_in_month

    # Monthly units_sold from order_items
    monthly_sold = (
        order_items.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
        .assign(order_date=lambda x: pd.to_datetime(x["order_date"]))
        .assign(year =lambda x: x["order_date"].dt.year,
                month=lambda x: x["order_date"].dt.month)
        .groupby(["product_id", "year", "month"])["quantity"]
        .sum()
        .reset_index()
        .rename(columns={"quantity": "monthly_units_sold"})
    )
    inv = inv.merge(monthly_sold, on=["product_id", "year", "month"], how="left")
    inv["monthly_units_sold"] = inv["monthly_units_sold"].fillna(0)

    # Monthly returns
    monthly_ret = (
        returns.merge(orders[["order_id", "order_date"]], on="order_id", how="left")
        .assign(order_date=lambda x: pd.to_datetime(x["order_date"]))
        .assign(year =lambda x: x["order_date"].dt.year,
                month=lambda x: x["order_date"].dt.month)
        .groupby(["product_id", "year", "month"])["return_quantity"]
        .sum()
        .reset_index()
        .rename(columns={"return_quantity": "return_quantity_monthly"})
    )
    inv = inv.merge(monthly_ret, on=["product_id", "year", "month"], how="left")
    inv["return_quantity_monthly"] = inv["return_quantity_monthly"].fillna(0)

    # ── Embedded KPIs ─────────────────────────────────────────────────────────
    inv["gross_margin_per_unit"] = inv["price"] - inv["cogs"]
    inv["stockout_rate"]          = inv["stockout_days"] / inv["days_in_month"].replace(0, np.nan)
    inv["inventory_turnover"]     = inv["monthly_units_sold"] / inv["stock_on_hand"].replace(0, np.nan)
    inv["sell_through_gap"]       = inv["sell_through_rate"] - 0.20
    inv["return_ratio"]           = inv["return_quantity_monthly"] / inv["monthly_units_sold"].replace(0, np.nan)

    cols = [
        "snapshot_date", "year", "month", "product_id", "product_name",
        "category", "segment", "price", "cogs", "stock_on_hand",
        "units_received", "monthly_units_sold", "stockout_days", "fill_rate",
        "gross_margin_per_unit", "stockout_rate", "inventory_turnover",
        "sell_through_rate", "sell_through_gap", "return_ratio",
        "overstock_flag", "reorder_flag",
    ]
    df = inv[inv.columns.intersection(cols)].copy()
    missing = set(cols) - set(df.columns)
    if missing:
        for c in missing:
            df[c] = np.nan
    df = df[cols]
    return df.sort_values(["product_id", "snapshot_date"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 4. fact_promotion_performance
# ─────────────────────────────────────────────────────────────────────────────
# Grain: 1 row = (promo_id, date)
# KPIs:  discount_rate_avg, conversion_proxy, promo_lift, promo_roi,
#        discount_efficiency, margin_after_discount, traffic_conversion_lift

def build_fact_promotion_performance(raw: dict) -> pd.DataFrame:
    orders      = raw["orders"]
    order_items = raw["order_items"]
    products    = raw["products"]
    promotions  = raw["promotions"]
    web_traffic = raw["web_traffic"]

    # Expand each promo window to every calendar date
    promo_day_rows = []
    for _, promo in promotions.iterrows():
        for d in pd.date_range(promo["start_date"], promo["end_date"], freq="D"):
            promo_day_rows.append({
                "promo_id":        promo["promo_id"],
                "promo_name":      promo["promo_name"],
                "promo_type":      promo["promo_type"],
                "discount_value":  promo["discount_value"],
                "promo_channel":   promo["promo_channel"],
                "date":            d,
            })
    promo_day_map = pd.DataFrame(promo_day_rows)
    promo_day_map["date"] = pd.to_datetime(promo_day_map["date"])

    # Promo orders per day
    promo_oi = (
        order_items[order_items["promo_id"].notna()]
        .merge(orders[["order_id", "order_date"]], on="order_id", how="left")
        .assign(order_date=lambda x: pd.to_datetime(x["order_date"]))
    )
    promo_daily = (
        promo_oi.groupby(["promo_id", "order_date"])
        .agg(
            promo_orders_count  =("order_id",          "nunique"),
            promo_discount_total=("discount_amount",   "sum"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )

    # Join promo daily to promo window dates
    promo_expanded = promo_day_map.merge(
        promo_daily, on=["promo_id", "date"], how="left"
    )
    promo_expanded["promo_orders_count"]   = promo_expanded["promo_orders_count"].fillna(0)
    promo_expanded["promo_discount_total"] = promo_expanded["promo_discount_total"].fillna(0)

    # Traffic on promo days
    web_traffic["date"] = pd.to_datetime(web_traffic["date"])
    promo_expanded = promo_expanded.merge(
        web_traffic[["date", "sessions", "page_views"]],
        on="date", how="left"
    )
    promo_expanded["promo_sessions"] = promo_expanded["sessions"].fillna(0)

    # Promo revenue + COGS per day
    items = (
        order_items[order_items["promo_id"].notna()]
        .merge(products[["product_id", "price", "cogs"]], on="product_id", how="left")
        .assign(
            line_revenue=lambda x: x["quantity"] * x["price"],
            line_cogs   =lambda x: x["quantity"] * x["cogs"],
        )
        .merge(orders[["order_id", "order_date"]], on="order_id", how="left")
        .assign(order_date=lambda x: pd.to_datetime(x["order_date"]))
    )
    promo_rev = (
        items.groupby("order_date")
        .agg(
            promo_revenue=("line_revenue", "sum"),
            promo_cogs   =("line_cogs",    "sum"),
        )
        .reset_index()
        .rename(columns={"order_date": "date"})
    )
    promo_expanded = promo_expanded.merge(promo_rev, on="date", how="left")
    promo_expanded["promo_revenue"] = promo_expanded["promo_revenue"].fillna(0)
    promo_expanded["promo_cogs"]    = promo_expanded["promo_cogs"].fillna(0)

    # Baseline revenue: mean daily revenue on non-promo days for the same day-of-week
    all_items = (
        order_items
        .merge(products[["product_id", "price"]], on="product_id", how="left")
        .assign(line_revenue=lambda x: x["quantity"] * x["price"])
        .merge(orders[["order_id", "order_date"]], on="order_id", how="left")
        .assign(
            order_date  =lambda x: pd.to_datetime(x["order_date"]),
            is_promo    =lambda x: x["promo_id"].notna().astype(int),
        )
    )
    daily_all = (
        all_items.groupby(["order_date", "is_promo"])["line_revenue"]
        .sum()
        .reset_index()
    )
    daily_all["dow"] = pd.to_datetime(daily_all["order_date"]).dt.dayofweek
    dow_baseline = (
        daily_all[daily_all["is_promo"] == 0]
        .groupby("dow")["line_revenue"]
        .mean()
        .reset_index()
        .rename(columns={"line_revenue": "baseline_revenue"})
    )

    promo_expanded["dow"] = pd.to_datetime(promo_expanded["date"]).dt.dayofweek
    promo_expanded = promo_expanded.merge(dow_baseline, on="dow", how="left")

    # ── Embedded KPIs ─────────────────────────────────────────────────────────
    promo_expanded["discount_rate_avg"]      = (
        promo_expanded["promo_discount_total"] /
        promo_expanded["promo_revenue"].replace(0, np.nan)
    )
    promo_expanded["conversion_proxy"]       = (
        promo_expanded["promo_orders_count"] /
        promo_expanded["promo_sessions"].replace(0, np.nan)
    )
    promo_expanded["promo_lift"]            = (
        promo_expanded["promo_revenue"] - promo_expanded["baseline_revenue"].fillna(0)
    )
    promo_expanded["promo_roi"]             = (
        promo_expanded["promo_lift"] /
        promo_expanded["promo_discount_total"].replace(0, np.nan)
    )
    promo_expanded["discount_efficiency"]   = (
        promo_expanded["promo_revenue"] /
        promo_expanded["promo_discount_total"].replace(0, np.nan)
    )
    promo_expanded["margin_after_discount"]  = (
        promo_expanded["promo_revenue"] -
        promo_expanded["promo_cogs"] -
        promo_expanded["promo_discount_total"]
    )
    promo_expanded["traffic_conversion_lift"] = promo_expanded["conversion_proxy"] - 0.02

    cols = [
        "promo_id", "promo_name", "promo_type", "discount_value", "promo_channel",
        "date", "promo_orders_count", "promo_sessions", "promo_revenue",
        "promo_discount_total",
        "discount_rate_avg", "conversion_proxy", "promo_lift", "promo_roi",
        "discount_efficiency", "margin_after_discount", "traffic_conversion_lift",
    ]
    return (
        promo_expanded[[c for c in cols if c in promo_expanded.columns]]
        .sort_values(["promo_id", "date"])
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────
# Public API — build all marts and save to disk
# ─────────────────────────────────────────────

def build_all():
    """Load raw data, build all 4 fact tables, save CSVs, return dict."""
    print("Loading raw source tables …")
    raw = _load_raw()

    print("Building fact_daily_business …")
    fd = build_fact_daily_business(raw)
    fd.to_csv(f"{MART_DIR}/fact_daily_business.csv", index=False)
    print(f"  → {MART_DIR}/fact_daily_business.csv  "
          f"({len(fd):,} rows × {fd.shape[1]} cols)")

    print("Building fact_customer_summary …")
    fc = build_fact_customer_summary(raw)
    fc.to_csv(f"{MART_DIR}/fact_customer_summary.csv", index=False)
    print(f"  → {MART_DIR}/fact_customer_summary.csv  "
          f"({len(fc):,} rows × {fc.shape[1]} cols)")

    print("Building fact_product_monthly …")
    fp = build_fact_product_monthly(raw)
    fp.to_csv(f"{MART_DIR}/fact_product_monthly.csv", index=False)
    print(f"  → {MART_DIR}/fact_product_monthly.csv  "
          f"({len(fp):,} rows × {fp.shape[1]} cols)")

    print("Building fact_promotion_performance …")
    fpp = build_fact_promotion_performance(raw)
    fpp.to_csv(f"{MART_DIR}/fact_promotion_performance.csv", index=False)
    print(f"  → {MART_DIR}/fact_promotion_performance.csv  "
          f"({len(fpp):,} rows × {fpp.shape[1]} cols)")

    print("\nAll 4 marts saved successfully.")
    return dict(
        fact_daily_business        =fd,
        fact_customer_summary     =fc,
        fact_product_monthly      =fp,
        fact_promotion_performance=fpp,
    )
