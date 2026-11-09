# Macro Data and FOMC Sentiment for Multi-Asset Portfolios

Do macroeconomic indicators and the tone of Federal Reserve statements help predict cross-asset returns? This project builds monthly return predictors for a universe of ETFs (equities, bonds, credit, commodities, real estate, currencies) and turns them into portfolios that are backtested against an equal-risk benchmark.

Course project for *Machine Learning for Portfolio Management and Trading* (ENSAE Paris, 2025), taught by Sylvain Champonnois, using his [skfin](https://github.com/schampon/skfin) library.
**Authors:** Clément Gadeau, Antoine Gilson.

## Pipeline

All of it is in [`main.ipynb`](main.ipynb).

1. **Data**
   - Monthly and quarterly macro series from the [FRED API](https://fred.stlouisfed.org/docs/api/fred/), grouped by theme (labour, inflation, housing, monetary policy, financial conditions), aligned to the first business day after release to avoid look-ahead
   - ETF prices from Yahoo Finance; ETFs rather than single stocks to avoid survivorship bias
   - FOMC statements, scored on a hawkish–dovish scale with a TF-IDF model, and aligned with returns according to the 14:00 ET release time
2. **Features**: asset momentum, volatility and short-term Sharpe ratios, volatility-regime flag, macro returns and sentiment scores; features correlated above 0.9 are removed
3. **Models**: Ridge, Lasso, ElasticNet and LightGBM, each trained on four feature sets (assets only, + FRED, + sentiment, + both)
4. **Portfolios**: model-based and mean-variance portfolios, backtested against an equal-risk benchmark (Sharpe ratio 1.12 over the period)
5. **Interpretation**: LightGBM feature importance and SHAP values

## Main findings

- Adding FRED macro features gives the largest improvement in Sharpe ratio; FOMC sentiment adds a smaller gain on top.
- With all features, every model beats the benchmark's Sharpe ratio in our backtest. Regularised linear models (ElasticNet in particular) are the most robust; LightGBM tends to overfit the in-sample period.
- Feature importance is asset-specific and economically sensible, e.g. the commodity price index drives the oil and commodity ETF predictions.

These conclusions come from a single historical backtest, without formal tests of the Sharpe ratio differences, and should be read with that in mind.

## Run

A free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html) is required. Dependencies: `skfin`, `scikit-learn`, `lightgbm`, `shap`, `yfinance`, `pandas`, `matplotlib`. The TF-IDF cell can be slow.
