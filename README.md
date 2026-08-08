# 💰 Smart AI Expense Tracker

A beginner data science project that turns raw, messy transaction data into
automatically categorized, visualized, and forecasted spending insights —
using an ML text classifier as the "AI" core.

## Problem Statement

Most people struggle to track and understand their spending because manually
recording and categorizing every expense is tedious and easy to abandon.
Raw transaction data (bank/card exports) usually just lists a date, amount,
and vague description (e.g. `"AMZN*MKTP US*2K3JD"`), with no automatic
breakdown of where money is going, no way to spot unusual spending, and no
insight into future trends.

**This project** builds a Smart Expense Tracker that automatically makes
sense of that raw data — turning it into clear categories, trends, and
insights — without requiring manual tagging of every purchase.

## Features

- **Automatic categorization** — a TF-IDF + Logistic Regression model reads
  each transaction's description and predicts a spending category
- **Anomaly detection** — flags unusual transactions using both a per-category
  z-score check and an Isolation Forest model
- **Spending forecast** — a simple linear trend forecast for next month's
  total spend
- **Interactive dashboard** — a Streamlit app to upload transactions and
  explore everything visually

## Tech Stack

- Python, pandas, numpy
- scikit-learn (TF-IDF, Logistic Regression, Naive Bayes, Isolation Forest,
  Linear Regression)
- matplotlib, seaborn
- Streamlit (dashboard)
- Jupyter Notebook

## Project Structure

```
├── expense_data_raw.csv              # Synthetic sample transaction data (messy, for demo)
├── expense_data_cleaned.csv          # Output of notebook 1
├── expense_data_with_anomalies.csv   # Output of notebook 4
├── expense_categorizer_model.pkl     # Trained ML model (output of notebook 3)
├── 01_data_cleaning.ipynb            # Step 1: clean raw transaction data
├── 02_eda.ipynb                      # Step 2: exploratory data analysis
├── 03_ai_categorizer.ipynb           # Step 3: train the ML categorizer
├── 04_anomaly_and_forecast.ipynb     # Step 4: anomaly detection + forecasting
├── app.py                            # Step 5: interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

## How It Works

1. **Data Cleaning** (`01_data_cleaning.ipynb`) — handles missing values,
   duplicate transactions, inconsistent date formats, inconsistent text
   casing, and amounts stored as currency strings.
2. **EDA** (`02_eda.ipynb`) — visualizes spending by category, over time,
   by merchant, and by day of week to understand the data before modeling.
3. **AI Categorizer** (`03_ai_categorizer.ipynb`) — trains a TF-IDF +
   Logistic Regression classifier on transaction descriptions to predict
   category, evaluates it with a confusion matrix and classification report,
   and saves the trained pipeline.
4. **Smart Features** (`04_anomaly_and_forecast.ipynb`) — flags anomalies
   with a z-score method and Isolation Forest, and forecasts next month's
   spend with a linear trend model.
5. **Dashboard** (`app.py`) — a Streamlit app that ties everything together:
   upload a CSV, get it auto-categorized, see charts, flagged anomalies, and
   a forecast.

## Running Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

To run the notebooks, open them in Jupyter Notebook, JupyterLab, or
Google Colab (upload the `.ipynb` and the relevant `.csv`/`.pkl` files).

## Scope & Limitations

- **No real bank integration** — uses uploaded CSV files or synthetic/sample
  data, not a live connection to actual bank accounts
- **Categorization accuracy is not perfect** on real-world data — the model
  here scores very highly because the sample dataset's merchant-to-category
  mapping is fairly consistent; messier real data will see lower accuracy
- **Forecasting is simplified** — a straight-line trend, not accounting for
  seasonality, income changes, or one-time large purchases
- **Not a financial advisory tool** — descriptive/predictive insights only,
  not certified financial advice
- **Single-user, offline focus** — no accounts, authentication, or database;
  data is processed locally or within the Streamlit session
- **English-only, single-currency assumption**

## Future Improvements

- Add seasonality-aware forecasting (e.g. Prophet or ARIMA) with more
  historical data
- Support multiple currencies and languages
- Add budget-setting and alerting features
- Real bank/card integration via a service like Plaid

## License

This is a personal learning project. Feel free to fork and adapt it.
