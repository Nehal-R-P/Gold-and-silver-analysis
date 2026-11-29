# Gold-and-silver-analysis
# Gold and Silver Price Analysis & Forecasting

## Project Overview

This project focuses on analysing historical Gold and Silver prices and forecasting their potential future movements using statistical modelling and Monte Carlo simulation.

The project includes an interactive Streamlit dashboard that allows users to explore historical price trends, generate long-term price projections for up to **20 years**, and examine different investment allocation strategies based on risk preferences.

## Objectives

- Analyse historical Gold and Silver price trends.
- Understand the relationship and correlation between Gold and Silver returns.
- Forecast potential future prices using historical market behaviour.
- Generate long-term projections for different time horizons (up to 20 years).
- Explore investment allocation between Gold and Silver based on risk levels.
- Evaluate model performance by comparing forecasts with historical actual prices.

## Dataset

The project uses historical Gold and Silver price data from 1960 to 2026.

- Dataset: `Gold_Silver_price_1960-2026.xlsx`
- Variables: Date, Gold Price and Silver Price.
- Users can also upload their own CSV or Excel datasets through the dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Streamlit
- Plotly
- Monte Carlo Simulation
- Statistical Analysis

## Methodology

1. **Data Preprocessing:** Loading, cleaning and preparing historical price data.
2. **Exploratory Analysis:** Studying historical trends, returns, volatility and correlation.
3. **Statistical Modelling:** Estimating historical log-return distributions and covariance.
4. **Monte Carlo Simulation:** Generating multiple possible future price scenarios using correlated returns.
5. **Risk-Based Allocation:** Exploring Gold and Silver portfolio allocations based on selected risk levels.
6. **Backtesting:** Comparing simulated forecasts with actual historical prices using evaluation metrics such as MAPE.

## Key Features

- Interactive historical price analysis.
- Individual Gold and Silver price forecasts.
- Long-term forecasting for up to 20 years.
- Pessimistic, median and optimistic prediction scenarios.
- Customizable investment amount and risk level.
- Gold–Silver portfolio allocation.
- Year-wise projected investment values.
- Historical forecast accuracy evaluation.

## Limitations

The forecasting model is based primarily on historical price movements, returns and volatility. It cannot reliably anticipate unexpected real-world events or structural changes in financial markets.

Some important limitations include:

- Unexpected geopolitical events such as wars and international conflicts.
- Economic crises and financial market crashes.
- Pandemics such as COVID-19.
- Sudden changes in inflation, interest rates and government policies.
- Changes in global demand, supply and currency exchange rates.
- Long-term uncertainty, which increases with the forecasting horizon.

Therefore, the 20-year projections should be treated as **possible statistical scenarios rather than guaranteed future prices**.

## How to Run

Clone the repository:

```bash
git clone https://github.com/Nehal-R-P/Gold-and-silver-analysis.git
```

Navigate to the project folder:

```bash
cd Gold-and-silver-analysis
```

Install the required libraries:

```bash
pip install streamlit pandas numpy plotly openpyxl
```

Run the dashboard:

```bash
streamlit run gold_silver_dashboard.py
```

Upload the historical dataset or use the built-in demo data to explore the dashboard.

## Project Structure

```text
Gold-and-silver-analysis/
│
├── Gold_Silver_price_1960-2026.xlsx
├── gold_silver_dashboard.py
└── README.md
```

## Project Link

[GitHub Repository – Gold and Silver Analysis](https://github.com/Nehal-R-P/Gold-and-silver-analysis)

## Author

**Nehal R. P.**

Data Science Student

[GitHub Profile](https://github.com/Nehal-R-P)
