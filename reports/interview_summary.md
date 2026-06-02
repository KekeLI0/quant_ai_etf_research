# Interview Summary

## Project Pitch

This project is an end-to-end ETF rotation research system built on free data sources. It separates historical daily research data from realtime market snapshots, turns the historical panel into factors and next-period labels, compares rule and machine-learning signals, tests Top-K rotation after trading costs, and connects the outputs to a paper-trading state machine and interactive dashboard.

## What It Demonstrates

- Data engineering with AkShare, Tushare free/basic interfaces, BaoStock fallback, parquet outputs, code mapping, and data quality checks.
- Quant research discipline with point-in-time features, next-day labels, time-based train/validation/test splits, IC/Rank IC, layered returns, cost modeling, and execution lag.
- Financial AI workflows with Logistic Regression, Random Forest, LightGBM, prediction panels, feature importance, and model reports.
- Product thinking with realtime snapshots, paper holdings, order/trade logs, exports, and Streamlit controls for research scenarios.

## Interview Talking Points

1. The project does not forecast sixty future prices. It generates next-period signals and evaluates them with historical out-of-sample windows and future paper trading.
2. The project avoids future leakage by building t-day factors from current and historical observations, shifting returns forward for labels, and applying backtest signals to the next return interval.
3. The research starts with a rule baseline before ML models, so model lift and strategy fragility can be discussed honestly.
4. Trading costs are first-class: commission, slippage, turnover, and a parameter sensitivity matrix are all visible.
5. Mac handles online collection. HPC2 is optional and only consumes synced offline parquet data for larger research runs.

## Current Demo Flow

1. Show the ETF universe and free source design.
2. Run data collection and open the data quality report.
3. Show factor IC and layered return outputs.
4. Compare model metrics and feature importance.
5. Open the dashboard Backtest Lab and vary `top_k`, cost, and rebalance frequency.
6. Open Paper Trading and show positions, orders, trades, PnL, and the latest realtime signal table.

## Current Smoke Test Snapshot

- Universe: 32 enabled ETFs.
- Clean historical daily panel: 41,600 rows.
- Model dataset: 41,568 rows after label alignment.
- Prediction panel: 166,272 rows across four models/signals.
- Latest default backtest: test split only, net cumulative return 28.99%, Sharpe 1.01, max drawdown -15.76%.
- Data quality check: 0 row-level anomalies in the current full-universe run.

## Honest Limits

- Free realtime snapshots are not a paid tick or Level-2 feed.
- Historical minute data is intentionally outside the MVP.
- Paper trading records future observation only after the system keeps running across trading days.
- Strategy metrics depend on the selected ETF universe, cost assumptions, and source availability.
