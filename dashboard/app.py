"""
E-commerce Growth Analytics — Focused Insights Dashboard
Vaidik Sharma | github.com/Vaidik6920
4 pages: Executive Summary | Retention Crisis | A/B Test Lab | Customer Intelligence
Run: streamlit run dashboard/app.py
"""

import json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"

st.set_page_config(page_title="Olist Growth Analytics", page_icon="📦",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
[data-testid="stSidebar"]{background:#0f172a;}
[data-testid="stSidebar"] *{color:#e2e8f0 !important;}
.kpi{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px 16px;text-align:center;}
.kpi-val{font-size:30px;font-weight:800;color:#1e40af;line-height:1.1;}
.kpi-lbl{font-size:12px;color:#64748b;margin-top:4px;}
.kpi-delta{font-size:11px;margin-top:6px;font-weight:600;}
.green{color:#16a34a;}.red{color:#dc2626;}.amber{color:#d97706;}
.finding{border-left:4px solid;border-radius:8px;padding:14px 18px;margin:10px 0;background:#f8fafc;}
.finding-red{border-color:#dc2626;}.finding-green{border-color:#16a34a;}.finding-amber{border-color:#d97706;}
.finding-title{font-size:15px;font-weight:700;margin-bottom:4px;}
.finding-body{font-size:13px;color:#475569;line-height:1.6;}
.finding-action{font-size:12px;font-weight:600;margin-top:8px;}
.seg-card{border-radius:10px;padding:16px;text-align:center;margin:4px;border:1px solid #e2e8f0;}
.seg-val{font-size:22px;font-weight:700;}.seg-lbl{font-size:11px;color:#64748b;margin-top:4px;}
.seg-act{font-size:11px;font-weight:600;margin-top:8px;}
</style>""", unsafe_allow_html=True)

CLR = {"Champions":"#16a34a","Loyal Customers":"#2563EB","Potential Loyalists":"#0891b2",
       "New Customers":"#06b6d4","At Risk":"#dc2626","Lost":"#7c3aed","Others":"#94a3b8"}

@st.cache_data
def load():
    d = {}
    for k,f in {"master":"master.parquet","funnel":"funnel.parquet",
                "cohort":"cohort.parquet","mau":"mau.parquet","rfm":"rfm.parquet",
                "rfm_segs":"rfm_segments.parquet","sellers":"seller_scores.parquet",
                "geo":"geo_analysis.parquet","monthly":"sql_monthly_gmv.parquet"}.items():
        p = PROC/f; d[k] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    ab = PROC/"ab_test_results.json"
    d["ab"] = json.loads(ab.read_text()) if ab.exists() else {}
    return d

def sidebar():
    with st.sidebar:
        st.markdown("## 📦 Olist Analytics")
        st.markdown("Brazilian E-commerce · 2016–2018"); st.markdown("---")
        page = st.radio("", ["📊 Executive Summary","🔄 Retention Crisis",
                              "🧪 A/B Test Lab","🎯 Customer Intelligence"],
                        label_visibility="collapsed")
        st.markdown("---")
        st.markdown("**99,441** orders · **R$16M** GMV")
        st.markdown("**96,096** unique customers"); st.markdown("---")
        st.caption("Vaidik Sharma · IIT KGP 2026")
        st.caption("[github.com/Vaidik6920](https://github.com/Vaidik6920)")
    return page

def kpi(col, val, lbl, delta, cls):
    col.markdown(f'''<div class="kpi"><div class="kpi-val">{val}</div>
        <div class="kpi-lbl">{lbl}</div><div class="kpi-delta {cls}">{delta}</div></div>''',
        unsafe_allow_html=True)

def finding(kind, title, body, action):
    st.markdown(f'''<div class="finding finding-{kind}">
        <div class="finding-title">{title}</div><div class="finding-body">{body}</div>
        <div class="finding-action {kind}">{action}</div></div>''', unsafe_allow_html=True)

# ── PAGE 1 ────────────────────────────────────────────────────────────────────
def page_exec(d):
    st.title("📊 Executive Summary")
    st.markdown("**Olist Platform · Sep 2016–Oct 2018 · 99K orders · R$16M GMV**")
    st.markdown("---")
    master = d["master"]; monthly = d["monthly"]
    if master.empty: st.warning("Run `python src/analytics.py` first."); return
    master["order_purchase_timestamp"] = pd.to_datetime(master["order_purchase_timestamp"])
    repeat = (master.groupby("customer_unique_id")["order_id"].nunique()>=2).sum()
    rr = repeat/master["customer_unique_id"].nunique()*100
    c1,c2,c3,c4,c5 = st.columns(5)
    kpi(c1,"99,441","Total Orders","+2.1K peak month","green")
    kpi(c2,"R$16.0M","Gross GMV","R$160 avg order","green")
    kpi(c3,"96,096","Unique Customers","95% one-time","amber")
    kpi(c4,f"{rr:.1f}%","Repeat Rate","⚠ Critical gap","red")
    kpi(c5,"34.8","NPS Score","57.8% promoters","green")
    st.markdown("---")
    col1,col2 = st.columns([2,1])
    with col1:
        if not monthly.empty:
            df_m = monthly[monthly["month"]>="2017-01"].copy()
            fig = make_subplots(specs=[[{"secondary_y":True}]])
            fig.add_trace(go.Bar(x=df_m["month"],y=df_m["gmv"]/1e3,name="GMV (R$K)",
                                 marker_color="#2563EB",opacity=0.75))
            fig.add_trace(go.Scatter(x=df_m["month"],y=df_m["orders"],name="Orders",
                                     line=dict(color="#dc2626",width=2.5),mode="lines+markers",
                                     marker=dict(size=5)),secondary_y=True)
            peak = df_m.loc[df_m["gmv"].idxmax()]
            fig.add_annotation(x=peak["month"],y=peak["gmv"]/1e3,
                               text=f"Peak R${peak['gmv']/1e3:.0f}K",
                               showarrow=True,arrowhead=2,ax=0,ay=-40,
                               font=dict(color="#1e40af",size=11))
            fig.update_layout(title="Monthly GMV & Orders — Nov 2017 Black Friday spike",
                              height=340,hovermode="x unified",
                              legend=dict(orientation="h",y=1.12),
                              margin=dict(t=50,b=10,l=10,r=10))
            fig.update_yaxes(title_text="GMV (R$ Thousands)",secondary_y=False)
            fig.update_yaxes(title_text="Orders",secondary_y=True)
            st.plotly_chart(fig,use_container_width=True)
    with col2:
        st.markdown("### 🔎 3 Key Findings")
        finding("red","🚨 Retention is the #1 problem",
                "Only <b>3.1%</b> of customers ever order again. 22,230 At Risk.",
                "→ See Retention Crisis page")
        finding("green","✅ Review reminders work",
                "A/B test: <b>+13.6% lift</b> in 5-star reviews from Day+3 email (p&lt;0.001).",
                "→ Ship this immediately")
        finding("amber","⚠️ Revenue is concentrated",
                "SP+RJ+MG = <b>67% of GMV</b>. 1 Platinum seller dominates volume.",
                "→ See Customer Intelligence")
    funnel = d["funnel"]
    if not funnel.empty:
        st.markdown("---"); st.subheader("AARRR Funnel")
        fig = go.Figure(go.Funnel(y=funnel["stage"],x=funnel["count"],
            textinfo="value+percent initial",
            marker=dict(color=["#2563EB","#3b82f6","#16a34a","#dc2626","#d97706"]),
            connector=dict(line=dict(color="#94a3b8",dash="dot",width=1))))
        fig.update_layout(height=280,margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig,use_container_width=True)

# ── PAGE 2 ────────────────────────────────────────────────────────────────────
def page_retention(d):
    st.title("🔄 Retention Crisis")
    st.markdown("**95% of customers never come back. This is the platform's biggest growth lever.**")
    st.markdown("---")
    cohort=d["cohort"]; mau=d["mau"]; rfm=d["rfm"]
    if cohort.empty: st.warning("Run `python src/analytics.py` first."); return
    col1,col2 = st.columns([1.6,1])
    with col1:
        st.subheader("12-Week Retention Cohort Heatmap")
        n = st.slider("Show last N cohorts",8,min(30,len(cohort)),16)
        disp = cohort.tail(n).copy(); disp.index = disp.index.astype(str).str[:10]
        fig = px.imshow(disp.round(2),color_continuous_scale="RdYlGn",aspect="auto",
                        text_auto=".1f",zmin=0,zmax=15,
                        labels=dict(x="Weeks Since First Order",y="Cohort Week",color="Ret %"))
        fig.update_layout(height=420,margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("🔴 Red = low retention. Drops to <1% by Week 2 — structural one-time buyer pattern.")
    with col2:
        st.subheader("vs Industry Benchmarks")
        w1=cohort[1].mean() if 1 in cohort.columns else 0
        w4=cohort[4].mean() if 4 in cohort.columns else 0
        w8=cohort[8].mean() if 8 in cohort.columns else 0
        for lbl,val,bench,note in [("Week-1",f"{w1:.2f}%","Industry: 20-30%","🚨 Far below"),
                                    ("Week-4",f"{w4:.2f}%","Industry: 8-12%","🚨 Far below"),
                                    ("Week-8",f"{w8:.2f}%","Industry: 5-8%","🚨 Far below")]:
            st.markdown(f'''<div class="kpi" style="margin-bottom:10px;text-align:left;padding:12px 16px">
                <div style="display:flex;justify-content:space-between;align-items:center">
                <div><div style="font-size:12px;color:#64748b">{lbl}</div>
                <div class="kpi-val red" style="font-size:26px">{val}</div></div>
                <div style="text-align:right"><div style="font-size:11px;color:#94a3b8">{bench}</div>
                <div style="font-size:11px;color:#dc2626;font-weight:600">{note}</div></div>
                </div></div>''',unsafe_allow_html=True)
        finding("amber","Why retention is structurally low",
                "Olist sells furniture/electronics — customers buy a sofa once. Lever = <b>cross-category repeat</b>.",
                "→ Target At Risk with cross-sell, not same-category")
    st.markdown("---"); col1,col2=st.columns(2)
    with col1:
        st.subheader("Monthly Active Customers")
        if not mau.empty:
            mf=mau[mau["order_month_str"]>="2017-01"]
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=mf["order_month_str"],y=mf["mau"],fill="tozeroy",
                                     fillcolor="rgba(37,99,235,0.1)",
                                     line=dict(color="#2563EB",width=2.5),
                                     mode="lines+markers",marker=dict(size=6)))
            fig.update_layout(height=280,xaxis_title="Month",yaxis_title="Monthly Active Customers",
                              margin=dict(t=10,b=10,l=10,r=10),hovermode="x")
            st.plotly_chart(fig,use_container_width=True)
    with col2:
        st.subheader("At Risk: 22K to save now")
        if not rfm.empty:
            sc=rfm["segment"].value_counts().reset_index(); sc.columns=["segment","count"]
            fig=px.bar(sc.sort_values("count",ascending=True),x="count",y="segment",
                       orientation="h",color="segment",color_discrete_map=CLR,text="count")
            fig.update_traces(texttemplate="%{text:,}",textposition="outside")
            fig.update_layout(height=280,showlegend=False,
                              margin=dict(t=10,b=10,l=10,r=60),
                              xaxis=dict(range=[0,sc["count"].max()*1.2]))
            st.plotly_chart(fig,use_container_width=True)
    st.markdown("---"); st.subheader("📋 Recommended Actions by Segment")
    actions=[("Champions","27,292","#16a34a","Reward + referral ask."),
             ("At Risk","22,230","#dc2626","Win-back email + offer. 30-day window."),
             ("Loyal","~18K","#2563EB","Cross-sell adjacent categories."),
             ("New","14,984","#0891b2","Day+3 review. Day+7 2nd purchase incentive."),
             ("Lost","~8K","#7c3aed","Max 10% of retention budget.")]
    cols=st.columns(5)
    for col,(seg,count,color,action) in zip(cols,actions):
        col.markdown(f'''<div class="seg-card"><div class="seg-val" style="color:{color}">{count}</div>
            <div class="seg-lbl">{seg}</div>
            <div class="seg-act" style="color:{color};text-align:left;margin-top:10px">{action}</div>
            </div>''',unsafe_allow_html=True)

# ── PAGE 3 ────────────────────────────────────────────────────────────────────
def page_ab(d):
    st.title("🧪 A/B Test Lab")
    st.markdown("**3 experiments. One winner. One failure. One inconclusive.**")
    st.markdown("---")
    ab=d["ab"]
    if not ab: st.warning("Run `python src/ab_testing.py` first."); return
    tests={"✅ Review Reminder Email (+13.6%)":ab.get("review_prompt",{}),
           "❌ Checkout Flow Simplification (-1.6%)":ab.get("checkout",{}),
           "⏸️ Free Shipping Threshold (+5.5%)":ab.get("free_shipping",{})}
    sel=st.selectbox("Select experiment",list(tests.keys()))
    result=tests[sel]
    if not result: st.error("No data."); return
    sig=result.get("significant",False); lift=result.get("lift_relative_pct",0); pval=result.get("p_value",1)
    st.markdown("---")
    if sig and lift>0: st.success(f"**SHIP IT** — Significant +{lift:.1f}% lift (p={pval:.4f})")
    elif sig and lift<0: st.error(f"**DO NOT SHIP** — Significant but harmful: {lift:.1f}% (p={pval:.4f})")
    else: st.warning(f"**INCONCLUSIVE** — {lift:+.1f}% not significant (p={pval:.4f}). Run longer.")
    col1,col2,col3=st.columns(3)
    with col1:
        if "control_rate" in result:
            ctrl,trt=result["control_rate"]*100,result["treatment_rate"]*100
            fig=go.Figure()
            fig.add_trace(go.Bar(x=["Control","Treatment"],y=[ctrl,trt],
                                 marker_color=["#94a3b8","#16a34a" if lift>0 else "#dc2626"],
                                 text=[f"{ctrl:.2f}%",f"{trt:.2f}%"],textposition="outside",width=0.5))
            fig.update_layout(title="Conversion Rate",height=300,
                              yaxis=dict(range=[0,max(ctrl,trt)*1.25]),
                              margin=dict(t=40,b=10,l=10,r=10))
            st.plotly_chart(fig,use_container_width=True)
        elif "control_mean" in result:
            ctrl,trt=result["control_mean"],result["treatment_mean"]
            fig=go.Figure()
            fig.add_trace(go.Bar(x=["Control","Treatment"],y=[ctrl,trt],
                                 marker_color=["#94a3b8","#16a34a" if lift>0 else "#dc2626"],
                                 text=[f"R${ctrl:.2f}",f"R${trt:.2f}"],textposition="outside",width=0.5))
            fig.update_layout(title="Revenue Per User",height=300,
                              yaxis=dict(range=[0,max(ctrl,trt)*1.25]),
                              margin=dict(t=40,b=10,l=10,r=10))
            st.plotly_chart(fig,use_container_width=True)
    with col2:
        fig=go.Figure(go.Indicator(mode="gauge+number",value=pval,
            title={"text":"p-value","font":{"size":14}},
            gauge={"axis":{"range":[0,0.1],"tickvals":[0,0.01,0.05,0.10]},
                   "bar":{"color":"#16a34a" if sig else "#dc2626"},
                   "steps":[{"range":[0,0.01],"color":"#dcfce7"},
                             {"range":[0.01,0.05],"color":"#fef9c3"},
                             {"range":[0.05,0.10],"color":"#fee2e2"}],
                   "threshold":{"line":{"color":"#dc2626","width":3},"thickness":0.75,"value":0.05}},
            number={"font":{"size":28}}))
        fig.update_layout(height=300,margin=dict(t=30,b=10,l=20,r=20))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Red line = p=0.05 threshold. Below = significant.")
    with col3:
        for lbl,val in [("Relative Lift",f"{lift:+.1f}%"),("p-value",f"{pval:.4f}"),
                        ("Significant","Yes ✅" if sig else "No ❌"),("Confidence","95%"),
                        ("Decision",result.get("recommendation","—"))]:
            st.markdown(f'''<div class="kpi" style="margin-bottom:8px;text-align:left;padding:10px 14px">
                <div style="font-size:11px;color:#94a3b8">{lbl}</div>
                <div style="font-size:16px;font-weight:700;color:#1e293b">{val}</div></div>''',
                unsafe_allow_html=True)
        if "ci_95_low_pp" in result:
            finding("green" if sig else "amber","95% Confidence Interval",
                    f"[{result['ci_95_low_pp']:+.2f}pp, {result['ci_95_high_pp']:+.2f}pp]","")
    st.markdown("---"); st.subheader("🧮 Plan Your Next Experiment")
    c1,c2,c3=st.columns(3)
    baseline=c1.slider("Baseline rate (%)",1,99,76)/100
    mde=c2.slider("Min detectable effect (%)",1,30,10)/100
    alpha=c3.select_slider("α level",[0.01,0.05,0.10],value=0.05)
    za=norm.ppf(1-alpha/2); zb=norm.ppf(0.80)
    p1,p2=baseline,baseline*(1+mde); pb=(p1+p2)/2
    n=int(np.ceil(((za*(2*pb*(1-pb))**0.5+zb*(p1*(1-p1)+p2*(1-p2))**0.5)**2)/(p2-p1)**2))
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Per variant",f"{n:,}"); c2.metric("Total",f"{n*2:,}")
    c3.metric("Runtime",f"{int(np.ceil(n*2/230))} days"); c4.metric("Target",f"{p2*100:.2f}%")

# ── PAGE 4 ────────────────────────────────────────────────────────────────────
def page_customer(d):
    st.title("🎯 Customer Intelligence")
    st.markdown("**RFM · Revenue concentration · NPS drivers**"); st.markdown("---")
    rfm=d["rfm"]; rfm_segs=d["rfm_segs"]; geo=d["geo"]; master=d["master"]
    if rfm.empty: st.warning("Run `python src/analytics.py` first."); return
    master["order_purchase_timestamp"]=pd.to_datetime(master["order_purchase_timestamp"])
    col1,col2=st.columns(2)
    with col1:
        st.subheader("RFM Scatter — Who your customers really are")
        segs=rfm["segment"].unique().tolist()
        sel=st.multiselect("Filter",segs,default=segs)
        samp=rfm[rfm["segment"].isin(sel)].sample(min(2000,len(rfm)),random_state=42)
        fig=px.scatter(samp,x="recency",y="monetary",color="segment",size="frequency",
                       color_discrete_map=CLR,opacity=0.65,size_max=16,
                       labels={"recency":"Days Since Last Order","monetary":"Total Spend (R$)","frequency":"Orders"})
        fig.update_layout(height=380,margin=dict(t=10,b=10,l=10,r=10),
                          legend=dict(orientation="h",y=-0.2))
        st.plotly_chart(fig,use_container_width=True)
    with col2:
        st.subheader("Revenue Treemap — Champions drive most value")
        if not rfm_segs.empty:
            fig=px.treemap(rfm_segs,path=["segment"],values="total_revenue",
                           color="avg_monetary",color_continuous_scale="Blues",
                           custom_data=["customers","avg_monetary"])
            fig.update_traces(
                texttemplate="<b>%{label}</b><br>R$%{value:,.0f}<br>%{customdata[0]:,} customers",
                hovertemplate="<b>%{label}</b><br>R$%{value:,.0f}<br>Avg: R$%{customdata[1]:.0f}<extra></extra>")
            fig.update_layout(height=380,margin=dict(t=10,b=10,l=10,r=10))
            st.plotly_chart(fig,use_container_width=True)
    st.markdown("---"); col1,col2=st.columns(2)
    with col1:
        st.subheader("Geographic Revenue — SP dominates 41%")
        if not geo.empty:
            tg=geo.nlargest(10,"gmv").copy(); tg["pct"]=tg["gmv"]/geo["gmv"].sum()*100
            fig=go.Figure()
            fig.add_trace(go.Bar(x=tg["gmv"]/1e6,y=tg["customer_state"],orientation="h",
                                 marker=dict(color=tg["gmv"]/1e6,colorscale="Blues",showscale=False),
                                 text=tg.apply(lambda r:f"R${r['gmv']/1e6:.1f}M ({r['pct']:.0f}%)",axis=1),
                                 textposition="outside"))
            sp=tg[tg["customer_state"]=="SP"]
            if not sp.empty:
                fig.add_annotation(x=sp["gmv"].values[0]/1e6*0.4,y="SP",text="41% of total GMV",
                                   showarrow=False,font=dict(color="#dc2626",size=11,family="Arial Black"))
            fig.update_layout(height=360,xaxis_title="GMV (R$ Million)",
                              margin=dict(t=10,b=10,l=10,r=80))
            st.plotly_chart(fig,use_container_width=True)
            st.caption("SP+RJ+MG = 67% of GMV. Untapped: NE and N Brazil.")
    with col2:
        st.subheader("NPS Drivers — Delivery speed is everything")
        delivered=master[master["order_status"]=="delivered"].copy()
        delivered["nps_bucket"]=delivered["review_score"].map(
            {5:"Promoter",4:"Passive",3:"Detractor",2:"Detractor",1:"Detractor"})
        fig=px.box(delivered[delivered["delivery_days"].between(0,60)],
                   x="nps_bucket",y="delivery_days",color="nps_bucket",
                   color_discrete_map={"Promoter":"#16a34a","Passive":"#d97706","Detractor":"#dc2626"},
                   category_orders={"nps_bucket":["Promoter","Passive","Detractor"]},
                   labels={"delivery_days":"Delivery Days","nps_bucket":""},
                   title="Delivery Speed by NPS Bucket")
        fig.update_layout(height=320,showlegend=False,margin=dict(t=40,b=10))
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Promoters wait avg **12 days**. Detractors wait **21 days**.")
    st.markdown("---"); st.subheader("Late Delivery → 3x more Detractors")
    delivered["nps_bucket"]=delivered["review_score"].map(
        {5:"Promoter",4:"Passive",3:"Detractor",2:"Detractor",1:"Detractor"})
    ln=delivered.groupby(["is_late","nps_bucket"]).size().reset_index(name="count")
    ln["Delivery"]=ln["is_late"].map({0:"On Time ✅",1:"Late ❌"})
    fig=px.bar(ln,x="Delivery",y="count",color="nps_bucket",barmode="stack",
               color_discrete_map={"Promoter":"#16a34a","Passive":"#d97706","Detractor":"#dc2626"},
               labels={"count":"Orders","Delivery":""},
               category_orders={"nps_bucket":["Promoter","Passive","Detractor"]})
    fig.update_layout(height=300,margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig,use_container_width=True)
    finding("green","Quick wins: fix late delivery + ship review reminders",
            "Late deliveries = <b>3x more detractors</b>. Improving logistics SLA 85%→95% lifts NPS +6-8 pts. Review reminder A/B = +13.6% 5-star rate. Combined NPS target: <b>42-46</b>.",
            "→ Priority: logistics SLA + review reminder email")

def main():
    d=load(); page=sidebar()
    if   page=="📊 Executive Summary":    page_exec(d)
    elif page=="🔄 Retention Crisis":      page_retention(d)
    elif page=="🧪 A/B Test Lab":          page_ab(d)
    elif page=="🎯 Customer Intelligence": page_customer(d)

if __name__=="__main__":
    main()
