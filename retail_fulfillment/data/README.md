# Olist Brazilian E-Commerce Dataset

## Download Instructions

1. Visit: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Sign in to Kaggle (free account required)
3. Click the **Download** button to get `archive.zip`
4. Extract the following CSV files into this `data/` directory:

## Required Files

| File | Description |
|------|-------------|
| `olist_orders_dataset.csv` | Order headers: status, purchase/approval/delivery timestamps |
| `olist_order_items_dataset.csv` | Line items: product, seller, price, freight_value |
| `olist_order_reviews_dataset.csv` | Customer review scores (1-5) |
| `olist_customers_dataset.csv` | Customer location (city, state, zip) |
| `olist_sellers_dataset.csv` | Seller location (city, state, zip) |

## Optional Files (not used by this app)

- `olist_products_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_geolocation_dataset.csv`
- `product_category_name_translation.csv`

## Synthetic Data Fallback

If any of the required files are missing, the app automatically generates
**realistic synthetic data** with 100,000 orders using a fixed random seed (42).

The synthetic dataset mirrors the statistical properties of the real Olist data:
- ~25% late delivery rate
- Mean delivery time of ~12 days
- CSAT scores 1-5 correlated with delivery performance
- 5 Brazilian states: SP, RJ, MG, RS, PR
- 200 simulated sellers

A banner in the app indicates whether real or synthetic data is in use.
