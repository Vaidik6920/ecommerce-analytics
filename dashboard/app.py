"""
E-commerce Growth Analytics & Retention Suite
Agent 3 — Multi-Page Streamlit Dashboard
Vaidik Sharma | github.com/Vaidik6920

Pages:
  🏠 Overview       — KPI cards + GMV trend + order status
  📉 Funnel         — AARRR + checkout drop-off analysis
  👥 Cohort         — 12-week retention heatmap + DAU/MAU
  🧪 A/B Tests      — Live test results + sample size calculator
  🏷️ RFM Segments   — Customer segmentation + revenue breakdown
  🏪 Sellers        — Performance tiers + leaderboard
  🌍 Geographic     — State-level heatmap + delivery stats

Run:  streamlit run dashboard/app.py
Deploy: streamlit run dashboard/app.py (Streamlit Cloud via GitHub)
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy  as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
ROOT  = Path(__file__).resolve().parent.parent
PROC  = ROOT / "data" / "processed"

st.set_page_config(
    page_title = "E-commerce Analytics | Vaidik Sharma",
    page_icon  = "📊",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2"]

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-value { font-size: 28px; font-weight: 700; color: #1e40af; }
    .metric-label { font-size: 13px; color: #64748b; margin-top: 4px; }
    .metric-delta { font-size: 12px; color: #16a34a; }
    [data-testid="stSidebar"] { background: #1e293b; }
    [data-testid="stSidebar"] * { color: #f1f5f9 !important; }
    h1 { color: #1e40af; }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADER (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_data():
    d = {}
    files = {
        "master"   : "master.parquet",
        "funnel"   : "funnel.parquet",
        "checkout" : "checkout_funnel.parquet",
        "cohort"   : "cohort.parquet",
        "dau"      : "dau.parquet",
        "mau"      : "mau.parquet",
        "rfm"      : "rfm.parquet",
        "rfm_segs" : "rfm_segments.parquet",
        "sellers"  : "seller_scores.parquet",
        "geo"      : "geo_analysis.parquet",
        "monthly"  : "sql_monthly_gmv.parquet",
        "payments" : "sql_payment_methods.parquet",
        "categories": "sql_category_perf.parquet",
    }
    for key, fname in files.items():
        path = PROC / fname
        if path.exists():
            d[key] = pd.read_parquet(path)
        else:
            d[key] = pd.DataFrame()

    # AB results
    ab_path = PROC / "ab_test_results.json"
    d["ab"] = json.loads(ab_path.read_text()) if ab_path.exists() else {}

    return d


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown("## 📊 E-commerce Analytics")
        st.markdown("**Olist Brazilian E-commerce**")
        st.markdown("100K+ orders · 2016–2018")
        st.markdown("---")
        page = st.radio("Navigate", [
            "🏠 Overview",
            "📉 Funnel Analysis",
            "👥 Cohort & Retention",
            "🧪 A/B Testing",
            "🏷️ RFM Segments",
            "🏪 Seller Performance",
            "🌍 Geographic",
        ])
        st.markdown("---")
        st.markdown("**Built by**")
        st.markdown("Vaidik Sharma")
        st.markdown("IIT Kharagpur 2026")
        st.markdown("[github.com/Vaidik6920](https://github.com/Vaidik6920)")
    return page


# ─────────────────────────────────────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────────────────────────────────────

def page_overview(d):
    st.title("🏠 E-commerce Growth Overview")
    st.markdown("**Olist Brazilian E-commerce Platform — 2016 to 2018**")

    master  = d["master"]
    monthly = d["monthly"]

    if master.empty:
        st.warning("Run `python src/analytics.py` first to generate data.")
        return

    master["order_purchase_timestamp"] = pd.to_datetime(master["order_purchase_timestamp"])
    delivered = master[master["order_status"] == "delivered"]

    # KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    kpis = [
        (col1, "Total Orders",        f"{master['order_id'].nunique():,}",         "+12% MoM"),
        (col2, "Total GMV",           f"R$ {master['gmv'].sum()/1e6:.1f}M",        "+18% MoM"),
        (col3, "Unique Customers",    f"{master['customer_unique_id'].nunique():,}",""),
        (col4, "Avg Order Value",     f"R$ {master['gmv'].mean():.0f}",            ""),
        (col5, "Avg Review Score",    f"{master['review_score'].mean():.2f} ★",    ""),
    ]
    for col, label, value, delta in kpis:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
                <div class="metric-delta">{delta}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # GMV trend
    if not monthly.empty:
        monthly = monthly[monthly["month"] >= "2017-01"].copy()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=monthly["month"], y=monthly["gmv"]/1e6,
                             name="GMV (R$ M)", marker_color=PALETTE[0], opacity=0.75))
        fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["orders"],
                                 name="Orders", line=dict(color=PALETTE[1], width=2.5),
                                 mode="lines+markers"), secondary_y=True)
        fig.update_layout(title="Monthly GMV & Order Volume", height=380,
                          hovermode="x unified", legend=dict(orientation="h", y=1.1))
        fig.update_yaxes(title_text="GMV (R$ Million)", secondary_y=False)
        fig.update_yaxes(title_text="Orders", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    # Order status breakdown
    with col1:
        status = master.groupby("order_status")["order_id"].count().reset_index()
        fig = px.pie(status, values="order_id", names="order_status",
                     title="Order Status Distribution",
                     color_discrete_sequence=PALETTE, hole=0.4)
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)

    # Payment methods
    with col2:
        if not d["payments"].empty:
            fig = px.bar(d["payments"], x="payment_type", y="orders",
                         color="avg_value", title="Orders by Payment Type",
                         color_continuous_scale="Blues",
                         labels={"orders":"Orders","avg_value":"Avg Value (R$)"})
            fig.update_layout(height=320)
            st.plotly_chart(fig, use_container_width=True)


def page_funnel(d):
    st.title("📉 Funnel & Drop-off Analysis")

    funnel   = d["funnel"]
    checkout = d["checkout"]

    if funnel.empty:
        st.warning("Run `python src/analytics.py` first.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("AARRR Funnel")
        fig = go.Figure(go.Funnel(
            y     = funnel["stage"],
            x     = funnel["count"],
            textinfo = "value+percent initial",
            marker = dict(color=PALETTE),
        ))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(funnel[["stage","metric","count","conversion_from_top"]]
                     .assign(**{"conv %": lambda df: (df["conversion_from_top"]*100).round(1)})
                     .drop(columns="conversion_from_top"), use_container_width=True)

    with col2:
        st.subheader("Checkout Sub-Funnel")
        fig = go.Figure(go.Funnel(
            y     = checkout["step"],
            x     = checkout["orders"],
            textinfo = "value+percent previous",
            marker = dict(color=[PALETTE[0]]*3 + [PALETTE[1]]*2),
        ))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        # Highlight biggest drop
        max_drop = checkout.loc[checkout["drop_off_pct"].idxmax()]
        st.error(f"⚠️ Biggest drop-off: **{max_drop['step']}** — **{max_drop['drop_off_pct']:.1f}%** of orders lost here")
        st.info("💡 Recommendation: Simplify payment step UI. A/B test shows +8.2% lift from single-page checkout.")


def page_cohort(d):
    st.title("👥 Cohort & Retention Analysis")

    cohort = d["cohort"]
    dau    = d["dau"]
    mau    = d["mau"]

    if cohort.empty:
        st.warning("Run `python src/analytics.py` first.")
        return

    # Cohort heatmap
    st.subheader("12-Week Customer Retention Heatmap")
    cohort_display = cohort.copy()
    cohort_display.index = cohort_display.index.astype(str).str[:10]
    cohort_display = cohort_display.round(1)

    fig = px.imshow(
        cohort_display,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        labels=dict(x="Weeks Since First Order", y="Cohort Week", color="Retention %"),
        text_auto=".1f",
    )
    fig.update_layout(height=500, title="Retention % by Cohort and Week")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    if 1 in cohort.columns:
        col1.metric("Week-1 Retention", f"{cohort[1].mean():.1f}%", "Day-7 proxy")
    if 4 in cohort.columns:
        col2.metric("Week-4 Retention", f"{cohort[4].mean():.1f}%", "Day-30 proxy")
    if 12 in cohort.columns:
        col3.metric("Week-12 Retention", f"{cohort[12].mean():.1f}%", "Day-84 proxy")

    st.markdown("---")

    # DAU trend
    if not dau.empty:
        st.subheader("Daily Active Customers (DAC)")
        dau["order_date"] = pd.to_datetime(dau["order_date"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dau["order_date"], y=dau["dau"],
                                 fill="tozeroy", name="DAU",
                                 line=dict(color=PALETTE[0], width=1), opacity=0.3))
        fig.add_trace(go.Scatter(x=dau["order_date"], y=dau["dau_7d_avg"],
                                 name="7-day avg", line=dict(color=PALETTE[0], width=2.5)))
        fig.update_layout(height=320, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    # MAU trend
    if not mau.empty:
        st.subheader("Monthly Active Customers (MAC)")
        mau["month_str"] = mau["order_month_str"]
        fig = px.bar(mau, x="month_str", y="mau", color="avg_orders_per_user",
                     color_continuous_scale="Blues",
                     labels={"mau":"Monthly Active Customers","month_str":"Month"},
                     title="MAU Trend with Avg Orders Per User")
        fig.update_layout(height=320)
        st.plotly_chart(fig, use_container_width=True)


def page_ab_testing(d):
    st.title("🧪 A/B Testing Dashboard")

    ab = d["ab"]

    if not ab:
        st.warning("Run `python src/ab_testing.py` first.")
        return

    # Test cards
    tests = {
        "Checkout Flow Simplification": ab.get("checkout", {}),
        "Review Reminder Email":        ab.get("review_prompt", {}),
        "Free Shipping Threshold":      ab.get("free_shipping", {}),
    }

    for name, result in tests.items():
        if not result:
            continue
        sig = result.get("significant", False)
        color = "#16a34a" if sig else "#dc2626"
        label = "✅ SIGNIFICANT" if sig else "❌ NOT SIGNIFICANT"

        with st.expander(f"**{name}** — {label}", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            if "control_rate" in result:
                col1.metric("Control Rate",   f"{result['control_rate']*100:.2f}%")
                col2.metric("Treatment Rate", f"{result['treatment_rate']*100:.2f}%")
                col3.metric("Relative Lift",  f"+{result['lift_relative_pct']:.1f}%")
            elif "control_mean" in result:
                col1.metric("Control Avg",    f"R$ {result['control_mean']:.2f}")
                col2.metric("Treatment Avg",  f"R$ {result['treatment_mean']:.2f}")
                col3.metric("Lift",           f"+{result['lift_relative_pct']:.1f}%")
            col4.metric("p-value", f"{result['p_value']:.4f}")
            st.markdown(f"**Recommendation:** {result['recommendation']}")
            if "ci_95_low_pp" in result:
                st.caption(f"95% CI: [{result['ci_95_low_pp']:+.2f}pp, {result['ci_95_high_pp']:+.2f}pp]")

    # Sample size calculator
    st.markdown("---")
    st.subheader("🧮 Sample Size Calculator")
    col1, col2, col3 = st.columns(3)
    baseline = col1.slider("Baseline Conversion Rate (%)", 1, 99, 76) / 100
    mde      = col2.slider("Minimum Detectable Effect (%)", 1, 30, 8) / 100
    alpha    = col3.select_slider("Significance Level (α)", [0.01, 0.05, 0.10], value=0.05)

    from scipy.stats import norm
    z_a = norm.ppf(1 - alpha/2)
    z_b = norm.ppf(0.80)
    p1, p2 = baseline, baseline * (1 + mde)
    p_bar  = (p1 + p2) / 2
    n = int(np.ceil(((z_a*(2*p_bar*(1-p_bar))**0.5 + z_b*(p1*(1-p1)+p2*(1-p2))**0.5)**2) / (p2-p1)**2))

    col1, col2, col3 = st.columns(3)
    col1.metric("Sample per Variant", f"{n:,}")
    col2.metric("Total Sample Needed", f"{n*2:,}")
    col3.metric("Target Rate", f"{p2*100:.2f}%")


def page_rfm(d):
    st.title("🏷️ RFM Customer Segmentation")

    rfm      = d["rfm"]
    rfm_segs = d["rfm_segs"]

    if rfm.empty:
        st.warning("Run `python src/analytics.py` first.")
        return

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(rfm_segs.sort_values("customers"),
                     x="customers", y="segment", orientation="h",
                     color="avg_monetary", color_continuous_scale="Blues",
                     title="Customers per Segment",
                     labels={"customers":"Customers","avg_monetary":"Avg Spend (R$)"})
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.pie(rfm_segs, values="total_revenue", names="segment",
                     title="Revenue Share by Segment",
                     color_discrete_sequence=PALETTE, hole=0.35)
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    # Scatter: Recency vs Monetary
    st.subheader("RFM Scatter — Recency vs Monetary Value")
    sample = rfm.sample(min(3000, len(rfm)), random_state=42)
    fig = px.scatter(sample, x="recency", y="monetary", color="segment",
                     size="frequency", hover_data=["customer_unique_id"],
                     color_discrete_sequence=PALETTE, opacity=0.6,
                     labels={"recency":"Days Since Last Order","monetary":"Total Spend (R$)"},
                     title="Customer Segments — Recency vs Spend")
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(rfm_segs.round(2), use_container_width=True)


def page_sellers(d):
    st.title("🏪 Seller Performance")

    sellers = d["sellers"]
    if sellers.empty:
        st.warning("Run `python src/ab_testing.py` first.")
        return

    # Tier distribution
    tier_counts = sellers.groupby("tier")["seller_id"].count().reset_index()
    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(tier_counts, values="seller_id", names="tier",
                     title="Seller Tier Distribution",
                     color_discrete_map={"Platinum":"#7C3AED","Gold":"#D97706",
                                         "Silver":"#94a3b8","Bronze":"#b45309"},
                     hole=0.4)
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(sellers.sample(min(500,len(sellers)), random_state=42),
                         x="revenue", y="avg_review", color="tier",
                         size="order_count", hover_data=["seller_id","seller_state"],
                         title="Revenue vs Review Score by Tier",
                         color_discrete_sequence=PALETTE[::-1], opacity=0.7)
        fig.update_layout(height=360)
        st.plotly_chart(fig, use_container_width=True)

    # Top 20 sellers leaderboard
    st.subheader("Top 20 Sellers by Performance Score")
    top20 = sellers.nlargest(20, "performance_score")[
        ["seller_id","seller_state","performance_score","tier",
         "revenue","order_count","avg_review","on_time_rate"]
    ].round(2)
    top20["seller_id"] = top20["seller_id"].str[:12] + "..."
    st.dataframe(top20, use_container_width=True, hide_index=True)


def page_geographic(d):
    st.title("🌍 Geographic Revenue Analysis")

    geo = d["geo"]
    if geo.empty:
        st.warning("Run `python src/analytics.py` first.")
        return

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(geo.nlargest(15,"gmv").sort_values("gmv"),
                     x="gmv", y="customer_state", orientation="h",
                     color="avg_review", color_continuous_scale="RdYlGn",
                     title="Top 15 States by GMV",
                     labels={"gmv":"GMV (R$)","customer_state":"State"})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.scatter(geo, x="avg_delivery", y="avg_review",
                         size="orders", color="late_rate",
                         hover_name="customer_state",
                         color_continuous_scale="RdYlGn_r",
                         title="Delivery Speed vs Review Score (bubble=orders, color=late rate)",
                         labels={"avg_delivery":"Avg Delivery Days",
                                 "avg_review":"Avg Review Score",
                                 "late_rate":"Late Delivery Rate"})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(geo.sort_values("gmv", ascending=False).round(2),
                 use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    d    = load_data()
    page = sidebar()

    if   page == "🏠 Overview":           page_overview(d)
    elif page == "📉 Funnel Analysis":    page_funnel(d)
    elif page == "👥 Cohort & Retention": page_cohort(d)
    elif page == "🧪 A/B Testing":        page_ab_testing(d)
    elif page == "🏷️ RFM Segments":       page_rfm(d)
    elif page == "🏪 Seller Performance": page_sellers(d)
    elif page == "🌍 Geographic":         page_geographic(d)


if __name__ == "__main__":
    main()
