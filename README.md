# Interactive AI Quant Research System for ETF Rotation with Free Real-time Market Snapshots

中文名称：免费数据源驱动的交互式 ETF 轮动 AI 量化投研系统

## 项目背景

本项目目标是搭建一个完整的 ETF 轮动量化投研 pipeline，而不是一个静态 notebook。系统最终会覆盖免费数据采集、数据清洗、因子构造、标签构造、机器学习预测、因子检验、Top-K 轮动回测、交易成本建模、准实时快照、paper trading 和交互式 Streamlit dashboard。

当前版本完成到 Milestone 7，并额外补充了 live operation 脚本：项目骨架、环境、配置、代码格式映射、交易日历采集、历史日线采集、实时快照采集、清洗、数据质量检查、因子构造、标签构造、model dataset 生成、baseline/LightGBM 训练、预测输出、单因子分析、Top-K 轮动回测、成本敏感性实验、paper trading、交互式 Streamlit dashboard、一键 live loop 和 live signal 事后评估。

## 为什么选择 ETF 轮动

ETF 天然适合实习面试展示：标的数量适中、流动性通常优于单个小票、行业和主题覆盖丰富，并且可以把截面选券、时间序列特征、机器学习预测和组合回测统一到一个清晰的问题中。第一版优先使用 20-40 只 A 股 ETF，既能完整展示研究流程，又不会把 MVP 拖进全市场股票池的复杂度。

## 为什么适合量化研究 / 金融 AI 实习面试

这个项目最终会展示一条真实投研链路：免费数据源获取、字段标准化、代码格式统一、数据质量检查、因子工程、未来收益标签、时间序列切分、规则 baseline、Logistic Regression、Random Forest、LightGBM、IC/Rank IC、分层收益、交易成本、滑点、回测、模拟盘和交互式看板。面试时可以重点说明如何避免未来函数，以及如何把模型分数转化成可执行的 ETF 轮动组合。

## 免费数据源设计

项目只使用免费数据源：

- AkShare：ETF 历史日线、准实时行情快照、部分市场基础数据。
- Tushare 免费基础接口：交易日历、基础信息、日线辅助校验。Token 必须从环境变量 `TUSHARE_TOKEN` 读取。
- BaoStock：历史行情备份源。
- yfinance：可选扩展，第一版不依赖。

禁止使用 Wind、Choice、同花顺商业数据、券商实盘接口、Level-2 订单簿和任何付费行情源。

## Historical Daily Data vs Realtime Snapshot Data

历史日线数据用于研究和回测，默认窗口为 2021-01-01 至当前最新可用交易日，每只 ETF 每个交易日一行。它用于因子构造、标签构造、模型训练、因子分析、历史回测和样本外测试。

实时快照数据从采集器启动当天开始记录，交易时段内默认每 5 分钟采样一次，每只 ETF 每个快照时间戳一行。它用于准实时信号、paper trading 和 dashboard 展示。项目不会尝试下载多年历史分钟级数据，也不会依赖付费分钟数据。

## Historical Backtest vs Real Future Performance

历史回测可以在拿到日线数据后马上得到。最近 60 个交易日样本外测试也可以马上展示。明天可以看到模型基于最新可见数据生成的下一期信号。

但真实未来 20/60 个交易日表现必须等待系统持续运行后才能观察。这个项目不承诺预测未来价格，只展示严谨的量化研究流程、模型信号生成方式和可复现的信号评估方法。

离线 `prediction_panel.parquet` 基于带标签的监督学习数据集，因此最后一个没有未来收益标签的交易日不会进入离线预测面板。live operation 使用 `src.modeling.score_live_signals` 直接对最新无标签因子行打分，并把信号写入 `data/realtime/signal_history.csv`，后续等真实日线数据出现后再用 `src.paper_trading.evaluate_live_signals` 做事后对比。

## 实验设计

Experiment 1：数据质量与可用性实验。验证免费数据源覆盖率、缺失日期、OHLC 异常、成交量/成交额异常、字段标准化和实时快照覆盖。

Experiment 2：单因子有效性分析实验。计算 IC、Rank IC、ICIR、分层收益、方向稳定性和覆盖率。

Experiment 3：规则策略 baseline 实验。按动量或排名因子买入 Top-K ETF，支持不同调仓频率、手续费和滑点。

Experiment 4：机器学习预测实验。训练 Logistic Regression、Random Forest 和 LightGBM，主标签为 `label_outperform`。

Experiment 5：交易成本与滑点敏感性实验。评估成本前后收益、Sharpe、最大回撤、换手率和成本敏感度。

Experiment 6：实时模拟盘实验。用实时快照和最新信号维护虚拟账户、订单、成交、持仓、现金、收益和回撤。

## 如何避免未来函数

特征只能使用 t 日及 t 日以前可见的数据。标签通过未来收益 shift 构造，例如 `future_return_1d` 表示 t 到 t+1 的未来收益。信号生成和成交时间会错开，回测中默认使用下一交易日成交，避免用当天不可见信息做当天交易。

## 交易成本和滑点

默认手续费为 `0.0003`，默认滑点为 `0.0005`。后续回测会输出成本前后收益，并通过参数矩阵测试不同 `commission`、`slippage`、`top_k` 和 `rebalance_freq` 下的策略稳健性。

## Mac 本地环境

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda env create -f environment.yml
conda activate ai_quant
python -m src.utils.project_check
```

## Milestone 2 数据采集命令

交易日历默认优先使用 Tushare。如果没有配置 `TUSHARE_TOKEN`，会自动回退到 AkShare 的公开交易日历：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.data_collector.fetch_trade_calendar
```

ETF 历史日线默认读取 `configs/universe.yaml` 中启用的 ETF，优先使用 AkShare，失败后尝试 BaoStock 和 Tushare：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.data_collector.fetch_daily_data --start 20210101 --end auto
```

如果本地已有覆盖足够的 `data/raw/daily/daily_panel.parquet`，命令会优先复用缓存，避免免费源短时限流影响演示。需要强制重新联网采集时加：

```bash
python -m src.data_collector.fetch_daily_data --start 20210101 --end auto --force
```

调试时可以只拉少量标的：

```bash
python -m src.data_collector.fetch_daily_data --start 20210101 --end auto --limit 3
```

实时快照默认使用 AkShare ETF 实时行情接口，抓取一次后退出：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.data_collector.fetch_realtime_snapshot --once
```

也可以运行 Mac 采集脚本：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
bash scripts/run_mac_collect.sh
```

Milestone 2 输出路径：

- `data/raw/trade_calendar.parquet`
- `data/raw/trade_calendar.csv`
- `data/raw/daily/daily_panel.parquet`
- `data/raw/daily/by_code/*.parquet`
- `data/raw/daily/fetch_summary.csv`
- `data/realtime/snapshots/YYYYMMDD/snapshot_HHMMSS.parquet`
- `data/realtime/latest_quotes.csv`

## Milestone 3 离线处理命令

清洗历史日线数据：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.data_cleaning.build_clean_panel
```

生成数据质量报告：

```bash
python -m src.data_cleaning.validate_data_quality
```

构造因子：

```bash
python -m src.feature_engineering.build_factors
```

构造未来收益和是否跑赢基准的标签：

```bash
python -m src.labeling.build_labels
```

合并特征和标签，生成模型训练数据集：

```bash
python -m src.modeling.build_dataset
```

Milestone 3 输出路径：

- `data/clean/daily_clean_panel.parquet`
- `data/clean/daily_clean_summary.csv`
- `reports/data_quality_report.md`
- `reports/data_missing_summary.csv`
- `reports/realtime_snapshot_coverage.csv`
- `reports/factor_coverage.csv`
- `data/features/factor_panel.parquet`
- `data/labels/label_panel.parquet`
- `data/model/model_dataset.parquet`
- `data/model/model_dataset_summary.csv`

## Milestone 4 模型和因子分析命令

训练 Logistic Regression 和 Random Forest：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.modeling.train_baselines
```

训练 LightGBM：

```bash
python -m src.modeling.train_lightgbm
```

生成模型预测分数：

```bash
python -m src.modeling.predict
```

运行单因子 IC / Rank IC / 分层收益分析：

```bash
python -m src.factor_analysis.run_factor_analysis
```

Milestone 4 输出路径：

- `models/logistic_model.pkl`
- `models/random_forest_model.pkl`
- `models/lightgbm_model.pkl`
- `reports/model_report.md`
- `reports/model_metrics.csv`
- `reports/feature_importance.csv`
- `data/predictions/prediction_panel.parquet`
- `data/predictions/latest_prediction_scores.csv`
- `reports/factor_report.md`
- `reports/factor_ic_summary.csv`
- `reports/factor_ic_timeseries.csv`
- `reports/factor_layered_returns.csv`

## Milestone 5 回测、成本敏感性和模拟盘命令

运行 Top-K ETF 轮动回测：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
python -m src.backtest.run_backtest
```

默认回测使用 `test` split，避免把模型训练期指标混进展示结果。需要查看全历史信号回测时显式使用：

```bash
python -m src.backtest.run_backtest --split all
```

运行交易成本和滑点敏感性实验：

```bash
python -m src.backtest.cost_sensitivity
```

运行一次 paper trading 更新：

```bash
python -m src.paper_trading.run_paper_trading --once
```

重置虚拟账户并立即调仓：

```bash
python -m src.paper_trading.run_paper_trading --once --reset
```

## Live Operation 一键运行

直接在当前终端持续运行实时系统：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
bash scripts/run_live_system.sh
```

这个命令会在 A 股交易时段内循环执行：采集 AkShare 实时快照、用最新无标签日线因子生成 live signal、更新 paper trading 持仓和 PnL。停止方式是在终端按 `Ctrl+C`。

推荐用 `tmux` 后台运行，避免关闭终端窗口导致进程退出：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
bash scripts/start_live_tmux.sh
```

查看状态、进入后台会话和停止：

```bash
bash scripts/live_status.sh
tmux attach -t quant_live
bash scripts/stop_live_tmux.sh
```

`tmux` 只能防止关闭终端窗口造成中断，不能在 Mac 关机、睡眠、断网后继续采集。脚本里使用 `caffeinate` 尽量阻止系统睡眠；如果需要关机后仍持续运行，必须把 Online Mode 部署到一台不会关机且能联网的机器上。

收盘后或下一个交易日更新历史日线，并把历史真实收益与 live signal 对比：

```bash
bash scripts/run_daily_refresh.sh
```

主要输出：

- `data/realtime/latest_quotes.csv`
- `data/realtime/latest_signals.csv`
- `data/realtime/signal_history.csv`
- `data/paper_trading/portfolio_state.json`
- `data/paper_trading/daily_pnl.csv`
- `data/paper_trading/live_signal_realized.csv`
- `reports/live_signal_realized_report.md`

Milestone 5 输出路径：

- `data/backtest/baseline_equity_curve.csv`
- `data/backtest/baseline_trade_records.csv`
- `data/backtest/baseline_metrics.csv`
- `reports/baseline_strategy_report.md`
- `reports/cost_sensitivity_matrix.csv`
- `reports/cost_sensitivity_report.md`
- `data/realtime/latest_signals.csv`
- `data/realtime/signal_history.csv`
- `data/paper_trading/portfolio_state.json`
- `data/paper_trading/orders.csv`
- `data/paper_trading/trades.csv`
- `data/paper_trading/daily_pnl.csv`
- `data/paper_trading/live_signal_realized.csv`
- `reports/paper_trading_report.md`
- `reports/live_signal_realized_report.md`

也可以使用：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda create -n ai_quant python=3.10 -y
conda activate ai_quant
pip install -r requirements.txt
python -m src.utils.project_check
```

## HPC2 可选离线运行

HPC2 不作为第一版必要依赖。Mac 负责联网数据采集和 dashboard，HPC2 后续只负责读取已同步的 parquet/csv 数据并进行离线训练、回测和报告生成。

```bash
ssh kli800@hpc2login.hpc.hkust-gz.edu.cn
cd /hpc2hdd/home/kli800/projects/quant_ai_etf_research
conda activate ai_quant
bash scripts/run_train_backtest.sh
```

## Streamlit Dashboard

Dashboard 启动命令：

```bash
cd /Users/keke/coding/HPC/projects/quant_ai_etf_research
conda activate ai_quant
streamlit run dashboard/app.py
```

Dashboard 当前包含：

- Sidebar ETF 类别、ETF 多选、窗口、模型、`top_k`、调仓频率、手续费、滑点、初始资金和单标的最大权重。
- `Market Overview` 实时行情、涨跌幅排行、成交额排行和搜索。
- `Model Signals` Top-K 分数、排名、信号、reason 和特征重要性。
- `Backtest Lab` 动态回测、收益曲线、回撤、指标、交易记录和导出。
- `Paper Trading` 启停、重平衡、重置、持仓、订单、成交和导出。
- `Factor Analysis` IC 摘要、分层收益和因子覆盖率。
- `Data Quality` 缺失统计、实时覆盖率和异常记录。

## 面试介绍方式

可以这样概括：这个项目不是简单预测价格，而是把 ETF 轮动拆成可验证的量化研究任务。先用免费数据源构建历史日线和实时快照数据层，再做因子、标签、模型和回测，最后用 paper trading 观察真实未来窗口里的信号表现。重点展示数据可信度、时间切分、未来函数控制、交易成本敏感性和交互式研究工具。

## 当前 MVP 已完成内容

- Milestone 1 项目目录结构。
- Conda 环境文件，环境名固定为 `ai_quant`。
- `requirements.txt`。
- `.env.example`，只包含 `TUSHARE_TOKEN=your_token_here`。
- `.gitignore`，排除 `.env`、缓存、原始数据、实时数据和日志。
- ETF universe 示例配置。
- 数据源、路径和策略配置。
- `src/utils` 下的配置加载、路径、日期和项目检查工具。
- 所有 Python 包目录的 `__init__.py`。
- Milestone 2 数据采集层。
- ETF 代码格式映射：AkShare 数字代码、Tushare `510300.SH`、BaoStock `sh.510300`。
- 交易日历采集：Tushare 优先，AkShare 回退。
- 历史 ETF 日线采集：AkShare 优先，BaoStock/Tushare 回退。
- 实时 ETF 快照采集：AkShare `fund_etf_spot_em`。
- Milestone 3 离线数据处理链路。
- 历史日线清洗和数据质量报告。
- 18 个量价/截面排名因子。
- `future_return_1d`、`future_excess_return_1d`、`label_outperform` 标签。
- 时间序列 train/validation/test 切分的 `model_dataset`。
- Milestone 4 模型训练和预测链路。
- Logistic Regression、Random Forest、LightGBM 模型文件。
- `prediction_panel.parquet` 长格式预测面板。
- IC、Rank IC、ICIR、方向稳定性和分层收益分析报告。
- Milestone 5 Top-K 轮动回测。
- 手续费和滑点成本敏感性矩阵。
- 本地状态文件驱动的 paper trading：虚拟持仓、订单、成交、现金、总资产、PnL。
- Milestone 6 交互式 Streamlit dashboard。
- 多 Tab 研究视图和 Sidebar 参数联动。
- 页面内动态回测与 paper trading 状态按钮。
- Milestone 7 全流程 smoke test 和面试总结报告。
- Live operation：一键实时采集、无标签最新因子打分、信号留痕、paper trading 循环和事后真实收益对比。

## 后续可扩展方向

Milestone 7 会做全流程 smoke test、修 bug 和面试总结报告。
