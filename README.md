# Customer Analytics & Repeat-Purchase Prediction

Analysis of a year of real UK online retail transactions — customer segmentation, seasonality, cohort retention, and a leak-free machine learning model predicting repeat purchases.

## Dataset

[UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) — ~530,000 line items from a UK-based online gift retailer, December 2010 to December 2011. ~4,340 customers, ~20,725 invoices.

## What's in this notebook

1. **Data quality investigation** — identifying and removing non-sale rows (internal stock adjustments mixed into the transaction log) using two independent signals rather than a single assumption.
2. **Order-level aggregation** — collapsing line-item data into one row per invoice.
3. **RFM analysis** — scoring every customer on Recency, Frequency, and Monetary value, then splitting into quartiles.
4. **Customer segmentation** — translating RFM scores into business-readable segments (Champions, Loyal, At Risk, Lost), and identifying which segment actually drives revenue.
5. **Time-based analysis** — monthly seasonality, day-of-week patterns, and a full cohort retention heatmap.
6. **Predictive modeling** — a logistic regression (and Random Forest comparison) predicting whether a customer will make another purchase within 90 days, built with a strict train/test time split to avoid data leakage.

## Key findings

- **~11% of customers (Champions) generate roughly half of total revenue** — a clear Pareto pattern.
- **Zero transactions occur on any Saturday** across the full year — a real operational fact about the business, not a data gap.
- **The earliest customer cohort (Dec 2010) retains far better long-term** than any later cohort.
- **Purchase frequency is the strongest predictor of repeat purchases** — about 6x stronger than recency in the logistic regression model, though this ranking shifts under a Random Forest, since frequency and monetary value are correlated with each other.
- A leak-free repeat-purchase classifier reaches **~66% accuracy** against a 57% majority-class baseline.

## Tools

`pandas` · `matplotlib` / `seaborn` · `scikit-learn`

## Notes

This was completed as a self-directed analytics practice project, applying the same core techniques (RFM, segmentation, cohort analysis, leak-free ML evaluation) used in real customer analytics work.
