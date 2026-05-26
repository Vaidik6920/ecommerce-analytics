# 📦 E-commerce Growth Analytics & Retention Suite

> **Production-grade product analytics platform** built on the Olist Brazilian E-commerce dataset (99K+ orders, R$16M GMV). AARRR funnel analysis, 12-week cohort retention, A/B testing framework, RFM segmentation, and live Streamlit dashboard.

[![Live Dashboard](https://img.shields.io/badge/Dashboard-Live%20on%20Streamlit-FF4B4B)](https://ecommerce-analytics-vaidik.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://github.com/Vaidik6920/ecommerce-analytics)
[![Dataset](https://img.shields.io/badge/Dataset-99K%20orders-orange)](https://github.com/Vaidik6920/ecommerce-analytics)
[![GMV](https://img.shields.io/badge/GMV-R%2416M-green)](https://github.com/Vaidik6920/ecommerce-analytics)

**🎯 Live Dashboard:** https://ecommerce-analytics-vaidik.streamlit.app

---

## 🎯 Key Findings

| Metric | Value |
|--------|-------|
| Total Orders | **99,441** |
| Gross GMV | **R$16M** |
| Repeat Customer Rate | **3.1%** ⚠️ Critical gap |
| A/B Test Lift (review reminder) | **+13.6%** (p<0.001) ✅ |
| NPS Score | **34.8** |
| At Risk Customers | **22,230** |
| Geographic Concentration | **SP+RJ+MG = 67% GMV** |

---

## 🏗️ Architecture

```
Olist CSVs (9 files, 99K orders)
           │
           ▼
src/analytics.py         EDA · SQL (8 queries) · AARRR funnel
                         12-week cohort · DAU/MAU · RFM (7 segments)
           │
           ▼
src/ab_testing.py        3 A/B tests · Seller scoring (4 tiers)
                         Geographic analysis · NPS calculation
           │
           ▼
data/processed/          13 parquet + JSON files
           │
           ▼
dashboard/app.py         4-page Streamlit dashboard
                         Executive Summary · Retention Crisis
                         A/B Test Lab · Customer Intelligence
```

---

## 🔎 Key Insights

**Retention Crisis**
- Only **3.1%** of customers ever reorder — 95% are one-time buyers
- Week-1 retention near 0% vs industry benchmark of 20-30%
- **22,230 At Risk customers** identified via RFM — highest ROI win-back target
- Root cause: Olist sells furniture/electronics — structurally one-time purchases

**A/B Testing Results**
| Experiment | Lift | p-value | Decision |
|---|---|---|---|
| Review reminder email (Day+3) | **+13.6%** | <0.001 | ✅ Ship |
| Checkout flow simplification | -1.6% | <0.001 | ❌ Do not ship |
| Free shipping threshold | +5.5% | 0.11 | ⏸️ Inconclusive |

**NPS & Delivery**
- NPS: **34.8** (Promoters 57.8% − Detractors 22.9%)
- Promoters wait avg **12 days**, Detractors wait **21 days**
- Late deliveries produce **3× more detractors**
- Fix: logistics SLA 85% → 95% on-time estimated to lift NPS +6-8 points

**Revenue Concentration**
- São Paulo alone = **41% of GMV**
- Top 3 states = **67% of GMV** — massive NE/N Brazil expansion opportunity
- 1 Platinum seller dominates order volume — concentration risk

---

## 📁 Project Structure

```
ecommerce-analytics/
├── src/
│   ├── analytics.py      EDA, SQL engine, AARRR, cohort, RFM (779 lines)
│   └── ab_testing.py     A/B framework, seller scoring, geo (464 lines)
├── dashboard/
│   └── app.py            4-page Streamlit dashboard (700+ lines)
├── data/
│   ├── raw/              9 Olist CSVs (not committed — too large)
│   └── processed/        13 parquet/JSON outputs (committed)
├── requirements.txt
└── README.md
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/Vaidik6920/ecommerce-analytics
cd ecommerce-analytics

# Download from kaggle.com/datasets/olistbr/brazilian-ecommerce
# Place 9 CSVs in data/raw/

pip install -r requirements.txt
python src/analytics.py       # ~5 min
python src/ab_testing.py      # ~2 min
streamlit run dashboard/app.py  # → localhost:8501
```

---

## 👤 Author

**Vaidik Sharma** | IIT Kharagpur 2026 | B.Tech Metallurgical Engineering
[github.com/Vaidik6920](https://github.com/Vaidik6920) · [LinkedIn](https://linkedin.com/in/vaidik-sharma-65733125b)
