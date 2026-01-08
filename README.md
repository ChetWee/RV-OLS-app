# Rolling OLS RV Streamlit App

A simple Streamlit app to run rolling OLS between two assets (from yfinance), across short (21D), medium (63D), and long (252D) windows. It shows:

1. OLS fit scatter (last window) with beta and R².
2. Cumulative sum of residuals from rolling OLS, with rolling mean and ±1σ/±2σ bands, and latest z-score.

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app_streamlit.py
```

Enter two tickers (e.g., GC=F and SI=F), pick a model window, and the app will render both plots.
