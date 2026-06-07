# EthioHomes — House Selling Web App
### Arba Minch University | Fundamentals of Machine Learning

A full-featured Ethiopian property marketplace with AI price prediction.

## Features
- 🏠 Browse 12 property listings across 15 Ethiopian cities
- 🔍 Search & filter by city, type, price, bedrooms
- ❤️  Save favourite properties (requires account)
- 🤖 AI Price Estimator (XGBoost · R²=0.8948)
- 👤 User registration & login
- 📊 Personal dashboard with market insights
- 📱 Fully responsive, modern UI

## Project Structure
```
flask_app/
├── app.py                  ← Flask server (all routes)
├── model_bundle.pkl        ← Trained XGBoost model
├── house_prices.csv        ← Ethiopian housing dataset
├── requirements.txt        ← Python dependencies
├── README.md
└── templates/
    ├── base.html           ← Shared layout (navbar, footer)
    ├── index.html          ← Homepage + AI estimator
    ├── listings.html       ← Browse & filter properties
    ├── listing_detail.html ← Single property page
    ├── dashboard.html      ← User dashboard
    └── auth.html           ← Login & signup
```

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Start Flask
```bash
python app.py
```

### Step 3 — Open browser
```
http://127.0.0.1:5000
```

## Pages
| URL | Description |
|---|---|
| / | Homepage with hero, listings, city map, AI estimator |
| /listings | Browse all properties with search & filter |
| /listing/L001 | Individual property detail page |
| /login | Sign in page |
| /signup | Create account page |
| /dashboard | User dashboard (requires login) |
| /predict | POST endpoint for AI price prediction |

## Model Info
| Metric | Value |
|---|---|
| Algorithm | XGBoost Regressor |
| R² Score | 0.8948 |
| RMSE | ETB 1,227,739 |
| Training Samples | 1,168 |
| Cities | 15 Ethiopian cities |
| Features | 21 |
