# Home Credit Default Risk Dataset

## Download Instructions

1. Go to: https://www.kaggle.com/competitions/home-credit-default-risk/data
2. Sign in to your Kaggle account (or create one — it's free)
3. Accept the competition rules to gain data access
4. Download the following files and place them in **this `data/` folder**:

### Required Files

| File | Size (approx) | Description |
|------|--------------|-------------|
| `application_train.csv` | ~166 MB | Main training set — one row per loan application with TARGET label |
| `bureau.csv` | ~210 MB | Credit bureau data for previous credits |
| `previous_application.csv` | ~600 MB | Previous loan applications at Home Credit |

### Optional Files (not used by this app)
- `application_test.csv`
- `bureau_balance.csv`
- `credit_card_balance.csv`
- `installments_payments.csv`
- `POS_CASH_balance.csv`

## Kaggle CLI (Recommended)

```bash
pip install kaggle
# Place your kaggle.json API token in ~/.kaggle/kaggle.json
kaggle competitions download -c home-credit-default-risk -f application_train.csv
kaggle competitions download -c home-credit-default-risk -f bureau.csv
kaggle competitions download -c home-credit-default-risk -f previous_application.csv
```

## Synthetic Data Fallback

If the CSV files are not present in this folder, the app automatically generates
**50,000 realistic synthetic loan applications** that mirror the statistical
properties of the real dataset. All analytics, models, and visualizations are
fully functional with synthetic data.

The synthetic generator uses `seed=42` for reproducibility and produces:
- ~10% default rate (matching real-world Home Credit default frequency)
- Log-normal distributions for loan and income amounts
- Realistic correlation structure between external credit scores and default
- Bureau and previous application summary statistics

## Data Dictionary (Key Fields)

| Column | Description |
|--------|-------------|
| `TARGET` | 1 = client with payment difficulties (default), 0 = performing loan |
| `AMT_CREDIT` | Credit amount of the loan |
| `AMT_INCOME_TOTAL` | Annual income of the client |
| `AMT_ANNUITY` | Loan annuity (periodic payment) |
| `DAYS_BIRTH` | Client age in days (negative — days before application) |
| `DAYS_EMPLOYED` | Days employed (negative); 365243 = unemployed/pensioner |
| `EXT_SOURCE_1/2/3` | Normalized scores from external data sources (0–1, higher = better) |
| `CODE_GENDER` | M / F |
| `REGION_RATING_CLIENT` | Region risk rating 1–3 (3 = highest risk) |
