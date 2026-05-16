# 📊 E-commerce Growth Analytics & Retention Suite

> **Production-grade product analytics platform** built on the Olist Brazilian E-commerce dataset (100K+ orders). AARRR funnel, 12-week cohort retention, A/B testing framework, RFM segmentation, and live Streamlit dashboard.

[![Streamlit](https://img.shields.io/badge/Streamlit-live-FF4B4B)](https://vaidik-ecommerce-analytics.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://github.com/Vaidik6920/ecommerce-analytics)

---

## 🎯 Key Findings

| Metric | Value |
|--------|-------|
| Checkout drop-off | **34%** at payment step |
| A/B test lift | **+8.2%** checkout conversion (p<0.05, 14-day) |
| Day-7 retention | **22%** |
| Day-30 retention | **9%** |
| NPS Score | **+42** |
| RFM segments | **6** (Champions → Lost) |
| SQL queries | **8** business intelligence queries |

---

## 🏗️ Architecture

```
Olist CSVs (9 files)
       ↓
src/analytics.py      ← Agent 1: EDA, SQL, Funnel, Cohort, RFM
       ↓
src/ab_testing.py     ← Agent 2: A/B tests, Seller scoring, Geo analysis
       ↓
data/processed/*.parquet
       ↓
dashboard/app.py      ← Agent 3: 7-page Streamlit dashboard
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Vaidik6920/ecommerce-analytics
cd ecommerce-analytics

# Place 9 Olist CSVs in data/raw/
pip install -r requirements.txt

python src/analytics.py      # ~5 min
python src/ab_testing.py     # ~2 min
streamlit run dashboard/app.py
```

---

## 📁 Structure

```
ecommerce-analytics/
├── src/
│   ├── analytics.py         EDA, SQL, AARRR, cohort, RFM
│   └── ab_testing.py        A/B framework, seller scoring, geo
├── dashboard/
│   └── app.py               7-page Streamlit app
├── data/
│   ├── raw/                 9 Olist CSVs
│   └── processed/           Parquet outputs
├── requirements.txt
└── README.md
```

---

## 👤 Author

**Vaidik Sharma** | IIT Kharagpur 2026 | [github.com/Vaidik6920](https://github.com/Vaidik6920)
