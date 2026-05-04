# Setup Guide

## Step 1 — Install Python 3.12
1. Download: https://www.python.org/downloads/
2. Run installer — check **"Add Python to PATH"**
3. Verify: open a new terminal and run `python --version`

## Step 2 — Install GitHub CLI
1. Download: https://cli.github.com/
2. Run installer
3. Authenticate: `gh auth login` (choose GitHub.com → HTTPS → browser)

## Step 3 — Install dependencies
```powershell
cd C:\Users\matth\projects\dataplus-analytics
pip install -r requirements.txt
```

## Step 4 — Create GitHub repo and push
```powershell
cd C:\Users\matth\projects\dataplus-analytics

# Initialize git (already done if you see a .git folder)
git init
git add .
git commit -m "Initial commit: DataPulse Analytics Platform scaffold"

# Create GitHub repo and push
gh repo create dataplus-analytics --public --source=. --remote=origin --push
```

## Step 5 — Download datasets (optional — apps work without them)

### Retail Fulfillment (Olist)
1. Go to: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Download the zip, extract all CSVs to: `retail_fulfillment/data/`

### Credit Risk (Home Credit)
1. Go to: https://www.kaggle.com/competitions/home-credit-default-risk/data
2. Download: `application_train.csv`, `bureau.csv`, `previous_application.csv`
3. Place in: `credit_risk/data/`

### NFL Analytics
No download needed — data loads automatically.

## Step 6 — Run the apps

```powershell
# Terminal 1 - Retail
cd C:\Users\matth\projects\dataplus-analytics\retail_fulfillment
streamlit run app.py

# Terminal 2 - NFL
cd C:\Users\matth\projects\dataplus-analytics\nfl_analytics
streamlit run app.py

# Terminal 3 - Credit Risk
cd C:\Users\matth\projects\dataplus-analytics\credit_risk
streamlit run app.py
```

Each app opens at http://localhost:8501 (use different ports with `--server.port 8502` etc.)

## Deploying to Streamlit Cloud (share with recruiters)
1. Push repo to GitHub (Step 4)
2. Go to: https://share.streamlit.io
3. Connect your GitHub account
4. Deploy each app separately:
   - Main file: `retail_fulfillment/app.py`
   - Main file: `nfl_analytics/app.py`
   - Main file: `credit_risk/app.py`
5. Each gets a public URL like `https://your-app.streamlit.app`
