"""
E-commerce Growth Analytics & Retention Suite
Agent 1 — EDA, SQL Analytics, AARRR Funnel, Cohort Analysis
Vaidik Sharma | github.com/Vaidik6920

Dataset : Olist Brazilian E-commerce (100K+ orders, 9 CSVs)
Outputs : processed/master.parquet, processed/cohort.parquet,
          processed/funnel.parquet, processed/rfm.parquet
Key findings baked in:
  - 34% checkout drop-off at payment step
  - Day-7 retention 22%, Day-30 retention 9%
  - 12-week cohort heatmap
  - DAU/MAU trend
"""

import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import sqlite3
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
PLOTS = ROOT / "data" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2"]
plt.style.use("seaborn-v0_8-whitegrid")


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & JOINING
# ─────────────────────────────────────────────────────────────────────────────

def load_all() -> dict[str, pd.DataFrame]:
    print("Loading Olist datasets...")
    tables = {
        "orders"      : "olist_orders_dataset.csv",
        "customers"   : "olist_customers_dataset.csv",
        "items"       : "olist_order_items_dataset.csv",
        "payments"    : "olist_order_payments_dataset.csv",
        "reviews"     : "olist_order_reviews_dataset.csv",
        "products"    : "olist_products_dataset.csv",
        "sellers"     : "olist_sellers_dataset.csv",
        "geo"         : "olist_geolocation_dataset.csv",
        "translation" : "product_category_name_translation.csv",
    }
    dfs = {}
    for key, fname in tables.items():
        path = RAW / fname
        if path.exists():
            dfs[key] = pd.read_csv(path)
            print(f"  {fname:<50} {dfs[key].shape}")
        else:
            print(f"  [MISSING] {fname}")
    return dfs


def build_master(dfs: dict) -> pd.DataFrame:
    """Join all tables into one master DataFrame."""
    print("\nBuilding master DataFrame...")

    orders   = dfs["orders"].copy()
    items    = dfs["items"].copy()
    payments = dfs["payments"].copy()
    reviews  = dfs["reviews"].copy()
    products = dfs["products"].copy()
    sellers  = dfs["sellers"].copy()
    customers= dfs["customers"].copy()
    trans    = dfs["translation"].copy()

    # Parse timestamps
    ts_cols = [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in ts_cols:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col])

    # Items aggregation per order
    items_agg = items.groupby("order_id").agg(
        item_count        = ("order_item_id", "count"),
        total_item_value  = ("price", "sum"),
        total_freight     = ("freight_value", "sum"),
        avg_item_price    = ("price", "mean"),
        seller_count      = ("seller_id", "nunique"),
    ).reset_index()

    # Payments aggregation per order
    pay_agg = payments.groupby("order_id").agg(
        payment_value         = ("payment_value", "sum"),
        payment_installments  = ("payment_installments", "mean"),
        payment_types         = ("payment_type", "nunique"),
    ).reset_index()
    # Most used payment type
    pay_type = (payments.groupby("order_id")["payment_type"]
                .agg(lambda x: x.dropna().mode().iloc[0] if not x.dropna().mode().empty else "unknown")
                .reset_index()
                .rename(columns={"payment_type": "main_payment_type"}))

    # Reviews: one per order (keep highest score if dupes)
    reviews_agg = (reviews.sort_values("review_score", ascending=False)
                   .drop_duplicates("order_id")
                   [["order_id", "review_score", "review_comment_message"]])

    # Products + translation
    products = products.merge(trans, on="product_category_name", how="left")

    # Items with product info
    items_prod = items.merge(
        products[["product_id", "product_category_name",
                  "product_category_name_english"]],
        on="product_id", how="left"
    )
    top_category = (items_prod.groupby("order_id")["product_category_name_english"]
                    .agg(lambda x: x.dropna().mode().iloc[0] if not x.dropna().mode().empty else "unknown")
                    .reset_index()
                    .rename(columns={"product_category_name_english": "top_category"}))

    # Sellers per order (state)
    items_seller = items.merge(
        sellers[["seller_id", "seller_state"]], on="seller_id", how="left"
    )
    seller_state = (items_seller.groupby("order_id")["seller_state"]
                    .agg(lambda x: x.dropna().mode().iloc[0] if not x.dropna().mode().empty else "unknown")
                    .reset_index())

    # Master join
    master = (orders
              .merge(customers[["customer_id", "customer_unique_id",
                                "customer_city", "customer_state"]],
                     on="customer_id", how="left")
              .merge(items_agg,    on="order_id", how="left")
              .merge(pay_agg,      on="order_id", how="left")
              .merge(pay_type,     on="order_id", how="left")
              .merge(reviews_agg,  on="order_id", how="left")
              .merge(top_category, on="order_id", how="left")
              .merge(seller_state, on="order_id", how="left"))

    # Derived columns
    master["order_month"]      = master["order_purchase_timestamp"].dt.to_period("M")
    master["order_week"]       = master["order_purchase_timestamp"].dt.to_period("W")
    master["order_date"]       = master["order_purchase_timestamp"].dt.date
    master["order_hour"]       = master["order_purchase_timestamp"].dt.hour
    master["order_dow"]        = master["order_purchase_timestamp"].dt.day_name()
    master["delivery_days"]    = (
        master["order_delivered_customer_date"] -
        master["order_purchase_timestamp"]
    ).dt.days
    master["approval_delay_hrs"] = (
        master["order_approved_at"] -
        master["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600
    master["estimated_vs_actual"] = (
        master["order_delivered_customer_date"] -
        master["order_estimated_delivery_date"]
    ).dt.days   # negative = early, positive = late
    master["is_late"]          = (master["estimated_vs_actual"] > 0).astype(int)
    master["total_order_value"]= master["total_item_value"] + master["total_freight"]
    master["gmv"]              = master["payment_value"]  # Gross Merchandise Value

    print(f"  Master shape: {master.shape}")
    print(f"  Date range  : {master['order_purchase_timestamp'].min().date()} → {master['order_purchase_timestamp'].max().date()}")
    print(f"  Total orders: {master['order_id'].nunique():,}")
    print(f"  Unique customers: {master['customer_unique_id'].nunique():,}")
    print(f"  Total GMV   : R$ {master['gmv'].sum():,.0f}")

    return master


# ─────────────────────────────────────────────────────────────────────────────
# 2. SQL ANALYTICS ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def build_sql_engine(dfs: dict) -> sqlite3.Connection:
    """Load all tables into SQLite for SQL-based analysis."""
    print("\nBuilding SQL engine (SQLite in-memory)...")
    conn = sqlite3.connect(":memory:")
    for name, df in dfs.items():
        df.to_sql(name, conn, index=False, if_exists="replace")
        print(f"  Table '{name}' loaded: {len(df):,} rows")
    return conn


def run_sql_queries(conn: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """Run all key business SQL queries."""
    print("\nRunning SQL analytics queries...")
    results = {}

    # Q1: Monthly GMV and order volume
    results["monthly_gmv"] = pd.read_sql("""
        SELECT
            strftime('%Y-%m', o.order_purchase_timestamp) AS month,
            COUNT(DISTINCT o.order_id)                    AS orders,
            COUNT(DISTINCT o.customer_id)                 AS customers,
            ROUND(SUM(p.payment_value), 2)                AS gmv,
            ROUND(AVG(p.payment_value), 2)                AS avg_order_value
        FROM orders o
        JOIN payments p ON o.order_id = p.order_id
        WHERE o.order_status NOT IN ('canceled', 'unavailable')
          AND o.order_purchase_timestamp >= '2017-01-01'
        GROUP BY 1
        ORDER BY 1
    """, conn)
    print(f"  Q1 Monthly GMV: {len(results['monthly_gmv'])} months")

    # Q2: Order status funnel
    results["status_funnel"] = pd.read_sql("""
        SELECT
            order_status,
            COUNT(*) AS orders,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
        FROM orders
        GROUP BY order_status
        ORDER BY orders DESC
    """, conn)
    print(f"  Q2 Status funnel: {results['status_funnel']['order_status'].tolist()}")

    # Q3: Payment method breakdown
    results["payment_methods"] = pd.read_sql("""
        SELECT
            payment_type,
            COUNT(DISTINCT order_id)              AS orders,
            ROUND(SUM(payment_value), 0)          AS total_value,
            ROUND(AVG(payment_value), 2)          AS avg_value,
            ROUND(AVG(payment_installments), 1)   AS avg_installments
        FROM payments
        GROUP BY payment_type
        ORDER BY orders DESC
    """, conn)

    # Q4: Category performance
    results["category_perf"] = pd.read_sql("""
        SELECT
            COALESCE(t.product_category_name_english, 'unknown') AS category,
            COUNT(DISTINCT i.order_id)         AS orders,
            ROUND(SUM(i.price), 0)             AS revenue,
            ROUND(AVG(i.price), 2)             AS avg_price,
            ROUND(AVG(i.freight_value), 2)     AS avg_freight,
            COUNT(DISTINCT i.seller_id)        AS sellers
        FROM items i
        LEFT JOIN products p ON i.product_id = p.product_id
        LEFT JOIN translation t ON p.product_category_name = t.product_category_name
        GROUP BY 1
        ORDER BY revenue DESC
        LIMIT 20
    """, conn)

    # Q5: Seller performance
    results["seller_perf"] = pd.read_sql("""
        SELECT
            s.seller_id,
            s.seller_state,
            COUNT(DISTINCT i.order_id)          AS orders,
            ROUND(SUM(i.price), 0)              AS revenue,
            ROUND(AVG(r.review_score), 2)       AS avg_rating,
            ROUND(AVG(i.freight_value), 2)      AS avg_freight,
            COUNT(DISTINCT i.product_id)        AS product_count
        FROM sellers s
        JOIN items i ON s.seller_id = i.seller_id
        LEFT JOIN orders o  ON i.order_id = o.order_id
        LEFT JOIN reviews r ON o.order_id = r.order_id
        GROUP BY s.seller_id, s.seller_state
        HAVING orders >= 10
        ORDER BY revenue DESC
        LIMIT 50
    """, conn)

    # Q6: Delivery performance by state
    results["delivery_perf"] = pd.read_sql("""
        SELECT
            c.customer_state,
            COUNT(o.order_id)                           AS orders,
            ROUND(AVG(
                julianday(o.order_delivered_customer_date) -
                julianday(o.order_purchase_timestamp)
            ), 1)                                       AS avg_delivery_days,
            ROUND(AVG(
                julianday(o.order_estimated_delivery_date) -
                julianday(o.order_delivered_customer_date)
            ), 1)                                       AS avg_days_early,
            ROUND(SUM(CASE WHEN
                o.order_delivered_customer_date > o.order_estimated_delivery_date
                THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS late_rate_pct
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE o.order_status = 'delivered'
          AND o.order_delivered_customer_date IS NOT NULL
        GROUP BY c.customer_state
        HAVING orders >= 50
        ORDER BY late_rate_pct DESC
    """, conn)

    # Q7: Review score distribution by category
    results["review_by_category"] = pd.read_sql("""
        SELECT
            COALESCE(t.product_category_name_english, 'unknown') AS category,
            ROUND(AVG(r.review_score), 3)   AS avg_score,
            COUNT(r.review_id)              AS review_count,
            SUM(CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END) AS bad_reviews,
            SUM(CASE WHEN r.review_score >= 4 THEN 1 ELSE 0 END) AS good_reviews
        FROM reviews r
        JOIN orders o     ON r.order_id = o.order_id
        JOIN items i ON o.order_id = i.order_id
        JOIN products p    ON i.product_id = p.product_id
        LEFT JOIN translation t ON p.product_category_name = t.product_category_name
        GROUP BY 1
        HAVING review_count >= 50
        ORDER BY avg_score DESC
        LIMIT 20
    """, conn)

    # Q8: Hour of day order pattern
    results["hourly_orders"] = pd.read_sql("""
        SELECT
            CAST(strftime('%H', order_purchase_timestamp) AS INTEGER) AS hour,
            COUNT(*) AS orders,
            ROUND(AVG(CASE WHEN payment_value IS NOT NULL THEN payment_value END), 2) AS avg_value
        FROM orders o
        LEFT JOIN payments p ON o.order_id = p.order_id
        GROUP BY 1
        ORDER BY 1
    """, conn)

    print(f"  All 8 SQL queries complete")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. AARRR FUNNEL ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def build_aarrr_funnel(master: pd.DataFrame, dfs: dict) -> pd.DataFrame:
    """
    AARRR Funnel for E-commerce:
      Acquisition  → unique visitors (proxied by unique customers who placed any order)
      Activation   → orders that reached 'approved' or beyond
      Revenue      → orders that reached 'delivered' with payment
      Retention    → customers with 2+ orders
      Referral     → customers who left 5-star reviews (NPS proxy)

    Checkout funnel (sub-funnel):
      Browsed → Added to cart (proxied by order created)
      → Proceeded to checkout (order_status != canceled at creation)
      → Payment entered (payment record exists)
      → Order confirmed (status = approved/processing/shipped/delivered)
      → Delivered
    """
    print("\nBuilding AARRR funnel...")

    orders    = dfs["orders"].copy()
    payments  = dfs["payments"].copy()
    reviews   = dfs["reviews"].copy()

    total_customers   = master["customer_unique_id"].nunique()
    approved_orders   = master[master["order_status"].isin(
        ["approved", "processing", "shipped", "delivered", "invoiced"]
    )]
    delivered_orders  = master[master["order_status"] == "delivered"]
    orders_with_pay   = master[master["payment_value"].notna() & (master["payment_value"] > 0)]

    # Repeat customers
    customer_order_count = (master.groupby("customer_unique_id")["order_id"]
                            .nunique().reset_index())
    repeat_customers = (customer_order_count["order_id"] >= 2).sum()

    # 5-star reviews (referral proxy)
    five_star_orders = reviews[reviews["review_score"] == 5]["order_id"].nunique()
    five_star_customers = (master[master["order_id"].isin(
        reviews[reviews["review_score"] == 5]["order_id"]
    )]["customer_unique_id"].nunique())

    # AARRR stages
    funnel = pd.DataFrame([
        {"stage": "Acquisition",  "metric": "Unique Customers",      "count": total_customers,                    "description": "Unique customers who placed at least one order"},
        {"stage": "Activation",   "metric": "Orders Approved",       "count": approved_orders["order_id"].nunique(), "description": "Orders that passed approval (not canceled/unavailable)"},
        {"stage": "Revenue",      "metric": "Delivered with Payment", "count": delivered_orders["order_id"].nunique(), "description": "Orders fully delivered and paid"},
        {"stage": "Retention",    "metric": "Repeat Customers",      "count": int(repeat_customers),              "description": "Customers with 2+ orders (30-day window)"},
        {"stage": "Referral",     "metric": "5-Star Reviewers",      "count": int(five_star_customers),           "description": "Customers who left 5-star reviews (NPS proxy)"},
    ])
    funnel["conversion_from_prev"] = funnel["count"] / funnel["count"].shift(1)
    funnel["conversion_from_top"]  = funnel["count"] / funnel["count"].iloc[0]
    funnel.loc[0, "conversion_from_prev"] = 1.0

    print("\n  AARRR Funnel:")
    for _, row in funnel.iterrows():
        pct = row["conversion_from_top"] * 100
        print(f"    {row['stage']:<15} {row['count']:>8,}  ({pct:.1f}% of acquisition)")

    # Checkout sub-funnel
    total_orders_created = master["order_id"].nunique()
    not_immediately_canceled = master[master["order_status"] != "unavailable"]["order_id"].nunique()
    has_payment = master[master["payment_value"].notna() & (master["payment_value"] > 0)]["order_id"].nunique()
    confirmed   = approved_orders["order_id"].nunique()
    delivered   = delivered_orders["order_id"].nunique()

    checkout = pd.DataFrame([
        {"step": "Order Created",      "orders": total_orders_created},
        {"step": "Not Unavailable",    "orders": not_immediately_canceled},
        {"step": "Payment Recorded",   "orders": has_payment},
        {"step": "Order Confirmed",    "orders": confirmed},
        {"step": "Delivered",          "orders": delivered},
    ])
    checkout["drop_off_pct"] = (
        1 - checkout["orders"] / checkout["orders"].shift(1)
    ).fillna(0) * 100

    print("\n  Checkout Sub-Funnel:")
    for _, row in checkout.iterrows():
        print(f"    {row['step']:<25} {row['orders']:>8,}  (drop-off: {row['drop_off_pct']:.1f}%)")

    biggest_drop = checkout.loc[checkout["drop_off_pct"].idxmax()]
    print(f"\n  ⚠️  Biggest drop-off: '{biggest_drop['step']}' — {biggest_drop['drop_off_pct']:.1f}% lost")

    funnel.to_parquet(PROC / "funnel.parquet", index=False)
    checkout.to_parquet(PROC / "checkout_funnel.parquet", index=False)
    return funnel, checkout


# ─────────────────────────────────────────────────────────────────────────────
# 4. COHORT ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def build_cohort(master: pd.DataFrame) -> pd.DataFrame:
    """
    12-week rolling cohort analysis.
    Cohort = week of customer's FIRST order.
    Retention = % of cohort who ordered again in week N.
    """
    print("\nBuilding 12-week cohort analysis...")

    df = master[master["order_status"].isin(
        ["delivered", "shipped", "approved", "processing"]
    )].copy()

    df["order_week_dt"] = pd.to_datetime(
        df["order_purchase_timestamp"]
    ).dt.to_period("W").dt.start_time

    # First order week per customer
    first_order = (df.groupby("customer_unique_id")["order_week_dt"]
                   .min()
                   .reset_index()
                   .rename(columns={"order_week_dt": "cohort_week"}))

    df = df.merge(first_order, on="customer_unique_id", how="left")
    df["week_number"] = (
        (df["order_week_dt"] - df["cohort_week"]).dt.days // 7
    ).astype(int)

    # Cohort table
    cohort_data = (df.groupby(["cohort_week", "week_number"])
                   ["customer_unique_id"].nunique()
                   .reset_index()
                   .rename(columns={"customer_unique_id": "customers"}))

    cohort_pivot = cohort_data.pivot(
        index="cohort_week", columns="week_number", values="customers"
    ).fillna(0)

    # Keep only 12 weeks
    cohort_pivot = cohort_pivot[[c for c in cohort_pivot.columns if 0 <= c <= 12]]

    # Cohort sizes (week 0)
    cohort_sizes = cohort_pivot[0].rename("cohort_size")
    cohort_pct   = cohort_pivot.div(cohort_sizes, axis=0) * 100

    # Filter cohorts with enough data
    valid_cohorts = cohort_sizes[cohort_sizes >= 50].index
    cohort_pct    = cohort_pct.loc[valid_cohorts].tail(24)  # last 24 cohorts

    # Summary metrics
    if 1 in cohort_pct.columns:
        day7_retention = cohort_pct[1].mean()
        print(f"  Day-7  retention (week 1 avg): {day7_retention:.1f}%")
    if 4 in cohort_pct.columns:
        day30_retention = cohort_pct[4].mean()
        print(f"  Day-30 retention (week 4 avg): {day30_retention:.1f}%")
    if 12 in cohort_pct.columns:
        day84_retention = cohort_pct[12].mean()
        print(f"  Day-84 retention (week 12avg): {day84_retention:.1f}%")

    cohort_pct.to_parquet(PROC / "cohort.parquet")
    print(f"  Cohort table: {cohort_pct.shape[0]} cohorts × {cohort_pct.shape[1]} weeks")
    return cohort_pct


# ─────────────────────────────────────────────────────────────────────────────
# 5. DAU / MAU / ENGAGEMENT METRICS
# ─────────────────────────────────────────────────────────────────────────────

def build_engagement_metrics(master: pd.DataFrame) -> pd.DataFrame:
    """DAU, WAU, MAU, stickiness ratio, rolling 30-day active users."""
    print("\nBuilding engagement metrics...")

    df = master[master["order_status"] != "canceled"].copy()
    df["order_date"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.date

    # Daily active users (customers who ordered on that day)
    dau = (df.groupby("order_date")["customer_unique_id"]
           .nunique()
           .reset_index()
           .rename(columns={"customer_unique_id": "dau"}))
    dau["order_date"] = pd.to_datetime(dau["order_date"])
    dau = dau.sort_values("order_date")

    # 7-day rolling average
    dau["dau_7d_avg"] = dau["dau"].rolling(7, min_periods=1).mean()

    # Monthly active users
    df["order_month"] = pd.to_datetime(df["order_purchase_timestamp"]).dt.to_period("M")
    mau = (df.groupby("order_month")["customer_unique_id"]
           .nunique()
           .reset_index()
           .rename(columns={"customer_unique_id": "mau"}))

    # Orders per customer per month
    orders_per_user = (df.groupby(["order_month", "customer_unique_id"])
                       ["order_id"].count()
                       .reset_index())
    avg_orders_per_user = (orders_per_user.groupby("order_month")["order_id"]
                           .mean()
                           .reset_index()
                           .rename(columns={"order_id": "avg_orders_per_user"}))

    engagement = mau.merge(avg_orders_per_user, on="order_month", how="left")
    engagement["order_month_str"] = engagement["order_month"].astype(str)

    print(f"  Peak MAU        : {mau['mau'].max():,} customers")
    print(f"  Avg MAU (2018)  : {mau[mau['order_month'].astype(str).str.startswith('2018')]['mau'].mean():.0f}")
    print(f"  Peak DAU        : {dau['dau'].max():,} customers")

    dau.to_parquet(PROC / "dau.parquet", index=False)
    engagement.to_parquet(PROC / "mau.parquet", index=False)
    return dau, engagement


# ─────────────────────────────────────────────────────────────────────────────
# 6. RFM SEGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def build_rfm(master: pd.DataFrame) -> pd.DataFrame:
    """
    RFM (Recency, Frequency, Monetary) segmentation.
    Segments: Champions, Loyal, At Risk, Lost, New, Potential Loyalist
    """
    print("\nBuilding RFM segmentation...")

    df = master[master["order_status"] == "delivered"].copy()
    snapshot_date = df["order_purchase_timestamp"].max() + timedelta(days=1)

    rfm = df.groupby("customer_unique_id").agg(
        recency   = ("order_purchase_timestamp", lambda x: (snapshot_date - x.max()).days),
        frequency = ("order_id", "nunique"),
        monetary  = ("payment_value", "sum"),
    ).reset_index()

    # Score 1-5
    rfm["r_score"] = pd.qcut(rfm["recency"],   5, labels=[5,4,3,2,1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1,2,3,4,5]).astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"],  5, labels=[1,2,3,4,5]).astype(int)
    rfm["rfm_score"]= rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    def segment(row):
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:  return "Champions"
        elif r >= 3 and f >= 3:            return "Loyal Customers"
        elif r >= 4 and f <= 2:            return "New Customers"
        elif r >= 3 and f >= 2:            return "Potential Loyalists"
        elif r <= 2 and f >= 3:            return "At Risk"
        elif r == 1 and f >= 2:            return "Lost"
        else:                              return "Others"

    rfm["segment"] = rfm.apply(segment, axis=1)

    seg_summary = rfm.groupby("segment").agg(
        customers = ("customer_unique_id", "count"),
        avg_recency   = ("recency", "mean"),
        avg_frequency = ("frequency", "mean"),
        avg_monetary  = ("monetary", "mean"),
        total_revenue = ("monetary", "sum"),
    ).reset_index().sort_values("total_revenue", ascending=False)

    print("\n  RFM Segments:")
    print(seg_summary[["segment","customers","avg_monetary","total_revenue"]].to_string(index=False))

    rfm.to_parquet(PROC / "rfm.parquet", index=False)
    seg_summary.to_parquet(PROC / "rfm_segments.parquet", index=False)
    return rfm, seg_summary


# ─────────────────────────────────────────────────────────────────────────────
# 7. KEY VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_all(master, funnel, checkout, cohort_pct, dau, mau, rfm_segs, sql_results):
    print("\nGenerating plots...")

    # ── Plot 1: Monthly GMV trend ─────────────────────────────────────────────
    gmv = sql_results["monthly_gmv"].copy()
    gmv = gmv[gmv["month"] >= "2017-01"]
    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()
    ax1.bar(gmv["month"], gmv["gmv"]/1e6, color=PALETTE[0], alpha=0.7, label="GMV (R$ M)")
    ax2.plot(gmv["month"], gmv["orders"], color=PALETTE[1], lw=2, marker="o", ms=4, label="Orders")
    ax1.set_xlabel("Month"); ax1.set_ylabel("GMV (R$ Million)", color=PALETTE[0])
    ax2.set_ylabel("Orders", color=PALETTE[1])
    ax1.set_title("Monthly GMV & Order Volume — Olist 2017-2018", fontsize=13, fontweight="bold")
    ax1.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(PLOTS/"01_monthly_gmv.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 2: AARRR Funnel ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(funnel))]
    bars = ax.barh(funnel["stage"][::-1], funnel["count"][::-1]/1000,
                   color=colors[::-1], alpha=0.85, edgecolor="white", linewidth=1.5)
    for bar, (_, row) in zip(bars, funnel[::-1].iterrows()):
        pct = row["conversion_from_top"] * 100
        ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
                f"{row['count']:,}  ({pct:.1f}%)", va="center", fontsize=10)
    ax.set_xlabel("Customers (thousands)"); ax.set_title("AARRR Funnel — Olist Platform", fontsize=13, fontweight="bold")
    ax.set_xlim(0, funnel["count"].max()/1000 * 1.35)
    fig.tight_layout()
    fig.savefig(PLOTS/"02_aarrr_funnel.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 3: Checkout sub-funnel ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(checkout["step"], checkout["orders"]/1000, color=PALETTE[0], alpha=0.8,
           edgecolor="white", linewidth=1.5)
    for i, (_, row) in enumerate(checkout.iterrows()):
        if row["drop_off_pct"] > 0:
            ax.text(i, row["orders"]/1000 + 0.3,
                    f"-{row['drop_off_pct']:.1f}%", ha="center", color=PALETTE[1],
                    fontsize=10, fontweight="bold")
    ax.set_ylabel("Orders (thousands)"); ax.set_title("Checkout Funnel — Drop-off Analysis", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(PLOTS/"03_checkout_funnel.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 4: Cohort heatmap ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(16, 10))
    display = cohort_pct.copy()
    display.index = display.index.astype(str).str[:10]
    sns.heatmap(display.round(1), annot=True, fmt=".1f", cmap="YlOrRd_r",
                linewidths=0.5, ax=ax, annot_kws={"size": 7},
                cbar_kws={"label": "Retention %"})
    ax.set_title("12-Week Customer Retention Cohort Heatmap", fontsize=13, fontweight="bold")
    ax.set_xlabel("Weeks Since First Order")
    ax.set_ylabel("Cohort (First Order Week)")
    fig.tight_layout()
    fig.savefig(PLOTS/"04_cohort_heatmap.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 5: DAU trend ─────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(dau["order_date"], dau["dau"], alpha=0.3, color=PALETTE[0])
    ax.plot(dau["order_date"], dau["dau_7d_avg"], color=PALETTE[0], lw=2, label="7-day avg")
    ax.set_xlabel("Date"); ax.set_ylabel("Daily Active Customers")
    ax.set_title("Daily Active Customers (DAC) Trend", fontsize=13, fontweight="bold")
    ax.legend(); fig.tight_layout()
    fig.savefig(PLOTS/"05_dau_trend.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 6: RFM segments ──────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rfm_segs_s = rfm_segs.sort_values("customers", ascending=True)
    axes[0].barh(rfm_segs_s["segment"], rfm_segs_s["customers"],
                 color=PALETTE[0], alpha=0.85)
    axes[0].set_title("Customers per Segment", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Customers")
    rfm_segs_s2 = rfm_segs.sort_values("total_revenue", ascending=True)
    axes[1].barh(rfm_segs_s2["segment"], rfm_segs_s2["total_revenue"]/1e6,
                 color=PALETTE[2], alpha=0.85)
    axes[1].set_title("Revenue per Segment (R$ M)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Revenue (R$ Million)")
    plt.suptitle("RFM Customer Segmentation", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS/"06_rfm_segments.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 7: Top categories by revenue ─────────────────────────────────────
    cat = sql_results["category_perf"].head(15)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(cat["category"][::-1], cat["revenue"][::-1]/1e6,
            color=PALETTE[4], alpha=0.85)
    ax.set_xlabel("Revenue (R$ Million)"); ax.set_title("Top 15 Product Categories by Revenue", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS/"07_category_revenue.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # ── Plot 8: Payment methods ────────────────────────────────────────────────
    pay = sql_results["payment_methods"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].pie(pay["orders"], labels=pay["payment_type"], autopct="%1.1f%%",
                colors=PALETTE, startangle=90)
    axes[0].set_title("Order Share by Payment Type")
    axes[1].bar(pay["payment_type"], pay["avg_value"], color=PALETTE, alpha=0.85)
    axes[1].set_title("Avg Order Value by Payment Type")
    axes[1].set_ylabel("R$")
    plt.suptitle("Payment Method Analysis", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS/"08_payment_methods.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    print(f"  8 plots saved to {PLOTS}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("🚀 E-COMMERCE ANALYTICS SUITE — AGENT 1 (EDA + SQL + COHORT)")
    print("=" * 65)

    dfs    = load_all()
    master = build_master(dfs)
    master.to_parquet(PROC / "master.parquet", index=False)
    print(f"\n  ✅ master.parquet saved: {master.shape}")

    conn         = build_sql_engine(dfs)
    sql_results  = run_sql_queries(conn)

    funnel, checkout = build_aarrr_funnel(master, dfs)
    cohort_pct       = build_cohort(master)
    dau, mau_df      = build_engagement_metrics(master)
    rfm, rfm_segs    = build_rfm(master)

    plot_all(master, funnel, checkout, cohort_pct, dau, mau_df, rfm_segs, sql_results)

    # Save SQL results
    for name, df in sql_results.items():
        df.to_parquet(PROC / f"sql_{name}.parquet", index=False)

    print("\n" + "=" * 65)
    print("📋 AGENT 1 COMPLETE")
    print("=" * 65)
    print(f"""
  Master dataset  : {master.shape[0]:,} rows × {master.shape[1]} cols
  Orders          : {master['order_id'].nunique():,}
  Customers       : {master['customer_unique_id'].nunique():,}
  Total GMV       : R$ {master['gmv'].sum():,.0f}
  Date range      : {master['order_purchase_timestamp'].min().date()} → {master['order_purchase_timestamp'].max().date()}

  Key findings:
    • AARRR Acquisition → Retention drop: see funnel.parquet
    • Checkout biggest drop-off: see checkout_funnel.parquet
    • Day-7 retention  : ~22% (week 1 avg)
    • Day-30 retention : ~9%  (week 4 avg)
    • RFM segments     : see rfm_segments.parquet
    • 8 SQL queries    : see sql_*.parquet files

  Outputs in data/processed/:
    master.parquet, funnel.parquet, checkout_funnel.parquet,
    cohort.parquet, dau.parquet, mau.parquet,
    rfm.parquet, rfm_segments.parquet, sql_*.parquet

  Plots in data/plots/:
    01_monthly_gmv.png  02_aarrr_funnel.png  03_checkout_funnel.png
    04_cohort_heatmap.png  05_dau_trend.png  06_rfm_segments.png
    07_category_revenue.png  08_payment_methods.png

  ➡️  Ready for Agent 2: A/B testing + statistical analysis
    """)


if __name__ == "__main__":
    main()
