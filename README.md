# E-commerce Growth Analytics & Retention Suite

Brazilian e-commerce analytics pipeline built on the Olist dataset. Covers AARRR funnel, cohort retention, RFM segmentation, and A/B testing.

## Project Structure

```
src/
  analytics.py       # AARRR funnel, cohort, RFM analysis pipeline
  ab_testing.py      # A/B testing & statistical significance pipeline
dashboard/
  app.py             # Streamlit multi-page dashboard
data/
  processed/         # Pre-computed parquets (committed for Streamlit Cloud)
  raw/               # Raw Olist CSVs (not committed — download from Kaggle)
```

## Quick Start

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Key Findings

- Retention Crisis: only 3% of customers return after first purchase
- Top revenue segment: Champions (RFM) drive >40% of GMV
- A/B test results: statistically validated uplift metrics per campaign

## Data

Raw data: [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle)
