# PortfolioOptimizationBacktest

A Markowitz mean-variance research engine built from scratch on 13 years of daily
multi-asset ETF data. It estimates covariance with Ledoit-Wolf shrinkage, solves
long-only capped portfolios with SLSQP, walks them forward with monthly or quarterly
rebalancing and realistic transaction costs, decomposes realised returns with a
daily factor model, and benchmarks everything against SPY and a 60/40 portfolio.
There are no ML frameworks and no deep learning anywhere in the stack: Python 3.11,
NumPy, Pandas, SciPy, Matplotlib, pytest and ruff.

**Universe (12 investable ETFs):** SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG,
GLD, DBC, VNQ. BIL is downloaded as the risk-free proxy but is not investable.

**Data:** the committed snapshot `data/raw/prices.csv` contains **3,270 daily price
rows × 13 tickers from 2012-01-03 to 2024-12-31**. After converting to returns and
dropping the first date plus any incomplete rows, the estimation panel is
**3,269 rows × 13 assets, 2012-01-04 to 2024-12-31**. The walk-forward evaluation runs
from **2015-01-30 to 2024-12-31 (9.91 years)**, because every rebalance needs a
756-trading-day lookback.

All numbers in this README were produced by running the code in this repository
(`make run`) and reading `results/summary.md`, `results/backtest_metrics.csv` and
`results/summary.json`.

## Methodology

### Covariance estimation

`posb.covariance.ledoit_wolf_shrinkage` implements the Ledoit-Wolf
constant-correlation estimator directly in NumPy. The target `F` keeps sample
variances on the diagonal and replaces every off-diagonal with
`rbar * sqrt(s_ii * s_jj)`, where `rbar` is the average sample correlation. The
intensity is the standard `kappa / T` estimate, clipped to `(0, 1)`, and the estimate
is `(1 - delta) S + delta F`. On the full sample the estimated intensity is
**0.0125**. `nearest_psd` clips negative eigenvalues before any matrix reaches the
solver, so SLSQP never sees an indefinite covariance.

### Optimisers

Every optimiser returns a pandas Series of weights indexed by ticker, is fully
invested (`sum(w) = 1`), long-only (`w >= 0`) and capped at `w <= 0.40`, and is solved
with `scipy.optimize.minimize(method="SLSQP")`:

| Portfolio | Objective / constraint |
| --- | --- |
| Minimum variance | minimise `w' Cov w` |
| Max Sharpe (tangency) | maximise `(w'mu - rf) / sqrt(w'Cov w)` |
| Risk parity | minimise dispersion of `w_i (Cov w)_i`, the risk contributions |
| Equal weight | `w_i = 1/N` |
| Target-return | minimise `w'Cov w` subject to `w'mu = target` |
| Efficient frontier | 50 target-return solves from min-variance to the capped max-return portfolio |

The numerical min-variance solver is validated against the closed-form
`inv(Cov) 1 / (1' inv(Cov) 1)` solution in the test suite.

### Walk-forward protocol

* **Lookback:** 756 trading days (~3 years) of daily returns per rebalance.
* **Rebalancing:** last trading day of each month or quarter. The first live date is
  2015-01-30; 120 monthly rebalances and 41 quarterly rebalances follow.
* **No lookahead:** at rebalance date `t` the strategy receives only rows strictly
  before `t` (`returns.iloc[t-756:t]`). The signal day's own return is never used.
* **Drift:** between rebalances weights evolve as
  `w_t = w_{t-1} (1 + r_t) / (1 + w_{t-1}' r_t)`.
* **Costs:** 10 bps one-way. At each rebalance the traded fraction is
  `sum(|w_new - w_drifted|)`; one-way turnover is half of that, and the cost charged
  is `2 * turnover * 10bps`, i.e. both sides of every trade. The cost is deducted from
  that rebalance day's return.
* **Risk-free rate:** the walk-forward max-Sharpe optimiser sets `rf = 0` so it cannot
  peek at future cash rates. Reported Sharpe/Sortino ratios use the realised average
  BIL return over the backtest, **1.62% annualised**, applied as an ex-post evaluation
  constant to every strategy.

`assert_no_lookahead` re-runs each strategy's rebalance with 100 synthetic future
rows appended and requires byte-identical weights. A pytest parameterisation runs it
for min-variance, max-Sharpe, risk-parity and equal-weight.

### Factor model

The daily factor model is built from the same ETF panel:

| Factor | Definition | Interpretation |
| --- | --- | --- |
| MKT | SPY - BIL | US equity excess return |
| SIZE | IWM - SPY | Small minus large cap |
| INTL | EFA - SPY | International minus US |
| DURATION | TLT - IEF | Long minus intermediate Treasuries |
| CREDIT | HYG - LQD | High yield minus investment grade |
| COMMOD | DBC - BIL | Commodity excess return |
| MOM | 12-1 cross-sectional momentum | Long top third / short bottom third of the 12 ETFs, monthly |

MOM ranks trailing 12-month returns skipping the most recent month at each month end,
then applies the resulting long/short weights only from the next trading day onward.
Each portfolio is regressed on the seven factors with an intercept via
`numpy.linalg.lstsq`; alpha is annualised by multiplying the daily intercept by 252,
and Newey-West t-statistics use 5 lags. The variance decomposition is
`systematic = b' Cov(F) b`, `idiosyncratic = Var(residual)`, with shares summing to one
by construction.

## Architecture

| Module | Responsibility |
| --- | --- |
| `posb/config.py` | Frozen dataclass with universe, dates, lookback, costs, cap, seed |
| `posb/data.py` | yfinance download with Stooq fallback, committed cache, return cleaning, coverage report |
| `posb/stats.py` | CAGR, volatility, Sharpe, Sortino, drawdown, Calmar, turnover, beta, Newey-West |
| `posb/covariance.py` | Sample covariance, constant-correlation Ledoit-Wolf shrinkage, nearest PSD |
| `posb/optimize.py` | SLSQP min-variance, max-Sharpe, risk-parity, equal-weight, target-return, frontier |
| `posb/backtest.py` | Rebalance calendar, drift, transaction costs, benchmarks, lookahead guard |
| `posb/factors.py` | Seven daily factors, OLS regression, rolling betas, variance decomposition |
| `posb/frontier.py` | Full-sample frontier and static portfolios (`python -m posb.frontier`) |
| `posb/run_backtests.py` | Monthly/quarterly grid and benchmarks (`python -m posb.run_backtests`) |
| `posb/run_risk.py` | Factor decomposition outputs (`python -m posb.run_risk`) |
| `posb/plots.py` | Six Matplotlib figures at 150 dpi |
| `posb/cli.py` | `run-all` pipeline, consolidated markdown/JSON summary |

```
 yfinance / Stooq
       |
       v
 data/raw/prices.csv  (committed snapshot)
       |
       v
 daily returns + coverage report
       |
       +---------------------+----------------------+
       v                     v                      v
 shrinkage covariance   full-sample frontier   walk-forward backtests
       |                     |                      |
       +-------> SLSQP optimisers <-----------------+
                             |
                   factor model / risk decomposition
                             |
                 figures/ + results/summary.md/json
```

## How to run

```bash
make install     # creates .venv with Python 3.11 and pinned requirements
make run         # data -> frontier -> backtests -> risk -> plots -> summary
make test        # pytest with coverage (fails below 85%)
make lint        # ruff
```

`make run` is equivalent to:

```bash
python -m posb.cli run-all --seed 7 --cost-bps 10
```

The engine is deterministic; `--seed` is recorded in the summary and reserved for
stochastic extensions, while `--cost-bps` changes the transaction-cost assumption for
the whole backtest and risk pipeline.

Outputs land in:

* `results/backtest_metrics.csv`, `results/equity_curves.csv`, `results/turnover.csv`,
  `results/weights_<strategy>.csv`
* `results/factor_loadings.csv`, `results/risk_decomposition.csv`,
  `results/rolling_betas.csv`
* `results/frontier.csv`, `results/static_portfolios.csv`, `results/data_coverage.csv`
* `results/summary.md`, `results/summary.json`
* `figures/*.png`

The measured wall-clock runtime of the full `make run` pipeline on the build machine
(macOS, Python 3.11.14) is **13.63 seconds**.

## Results

### Headline table (net of costs, 2015-01-30 to 2024-12-31)

| Strategy | CAGR | Ann. vol | Sharpe | Sortino | Max drawdown | Calmar | Ann. turnover | Cost drag (bps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Min variance, monthly | 0.0253 | 0.0582 | 0.1574 | 0.2217 | -0.1596 | 0.1586 | 0.2377 | 4.7533 |
| Max Sharpe, monthly | 0.0476 | 0.0935 | 0.3363 | 0.4683 | -0.2201 | 0.2163 | 1.4094 | 28.1879 |
| Risk parity, monthly | 0.0388 | 0.0757 | 0.2999 | 0.4165 | -0.2057 | 0.1889 | 0.1937 | 3.8746 |
| Equal weight, monthly | 0.0611 | 0.1057 | 0.4246 | 0.5846 | -0.2207 | 0.2766 | 0.1958 | 3.9166 |
| Min variance, quarterly | 0.0254 | 0.0582 | 0.1587 | 0.2235 | -0.1592 | 0.1595 | 0.1958 | 3.9170 |
| Max Sharpe, quarterly | 0.0496 | 0.0949 | 0.3522 | 0.4897 | -0.2274 | 0.2180 | 0.8275 | 16.5503 |
| Risk parity, quarterly | 0.0395 | 0.0757 | 0.3089 | 0.4293 | -0.2046 | 0.1932 | 0.1495 | 2.9901 |
| Equal weight, quarterly | 0.0622 | 0.1051 | 0.4378 | 0.6041 | -0.2178 | 0.2854 | 0.1391 | 2.7822 |
| SPY buy & hold | 0.1331 | 0.1762 | 0.6637 | 0.9266 | -0.3372 | 0.3948 | 0.0505 | 1.0092 |
| 60/40 SPY-IEF, quarterly | 0.0834 | 0.1025 | 0.6558 | 0.9199 | -0.2133 | 0.3910 | 0.1186 | 2.3724 |

**Which strategy won.** Among the eight systematic strategies, **equal weight,
quarterly, won on Sharpe (0.4378)**. It also produced the highest CAGR (0.0622) and
the highest Sortino (0.6041) in that group. **Min variance, quarterly, won on
drawdown: -0.1592 (-15.92%)**, compared with -0.3372 (-33.72%) for SPY and -0.2133
(-21.33%) for 60/40. No optimised strategy beat the benchmarks on Sharpe in this
window: SPY buy-and-hold had the highest Sharpe overall (0.6637) and 60/40 was close
(0.6558). The optimisers earned their keep through lower volatility and shallower
drawdowns, not through higher risk-adjusted return.

Cost drag is strictly positive for every strategy and is larger at monthly than at
quarterly frequency for all four families (e.g. max-Sharpe 28.19 bps vs 16.55 bps),
which is the expected signature of more frequent trading.

### Alpha and factor exposure of the best strategy

Equal weight, quarterly, regressed on the seven daily factors:

| Strategy | Annualised alpha | Newey-West t-stat (5 lags) | R² |
| --- | --- | --- | --- |
| Equal weight, quarterly | 0.0157 | 1.8352 | 0.9380 |

The 1.57% annualised alpha is not statistically distinguishable from zero at the 5%
level (t = 1.84 < 1.96). Its R² of 0.938 means almost all of its return variance is
explained by the systematic factors, chiefly MKT, DURATION, INTL and COMMOD
exposure.

### Systematic vs idiosyncratic variance

| Strategy | Systematic | Idiosyncratic |
| --- | --- | --- |
| Min variance, monthly | 63.22% | 36.78% |
| Max Sharpe, monthly | 67.85% | 32.15% |
| Risk parity, monthly | 84.97% | 15.03% |
| Equal weight, monthly | 93.99% | 6.01% |
| Min variance, quarterly | 63.21% | 36.79% |
| Max Sharpe, quarterly | 69.29% | 30.71% |
| Risk parity, quarterly | 84.91% | 15.09% |
| Equal weight, quarterly | 93.80% | 6.20% |
| SPY buy & hold | 99.98% | 0.02% |
| 60/40 SPY-IEF, quarterly | 97.04% | 2.96% |

All rows sum to 100% within 1e-6 (the maximum error written by the pipeline was
1.11e-16). Concentrated optimised portfolios carry materially more idiosyncratic risk:
minimum variance is roughly one-third idiosyncratic, versus 6% for equal weight and
essentially zero for SPY.

### Full-sample static portfolios (illustrative, in-sample)

| Strategy | IEF | LQD | HYG | GLD | DBC | TLT | SPY | QQQ | EEM | IWM | EFA | VNQ | Expected return | Vol | Sharpe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Min variance | 0.4000 | 0.1044 | 0.4000 | 0.0277 | 0.0678 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0287 | 0.0541 | 0.3052 |
| Max Sharpe | 0.0043 | 0.0000 | 0.0000 | 0.1334 | 0.0000 | 0.1653 | 0.2970 | 0.4000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1321 | 0.1286 | 0.9324 |
| Risk parity | 0.2200 | 0.1112 | 0.1014 | 0.0867 | 0.0810 | 0.1133 | 0.0533 | 0.0461 | 0.0454 | 0.0434 | 0.0524 | 0.0458 | 0.0493 | 0.0745 | 0.4982 |

The in-sample max-Sharpe portfolio has a Sharpe of 0.9324, far above its realised
walk-forward Sharpe of 0.3522. That gap is estimation error, not a bug, and is the
reason the frontier is labelled illustrative rather than investable.

### Tests

`make test` runs **67 tests with 92.42% coverage** over `posb/` (the configured
`--cov-fail-under` is 85%). Tests use a seeded synthetic panel plus a 500-row slice of
the committed real data, and CI reads `data/raw/prices.csv`, so no network access is
required.

### Figures

![Efficient frontier](figures/efficient_frontier.png)

![Equity curves](figures/equity_curves.png)

![Drawdowns](figures/drawdowns.png)

![Weights over time](figures/weights_over_time.png)

![Risk decomposition](figures/risk_decomposition.png)

![Turnover versus cost](figures/turnover_vs_cost.png)

## Limitations

* **ETF proxies are not factors.** MKT, SIZE, INTL, DURATION, CREDIT, COMMOD and MOM
  are tradable long/short ETF spreads, not the academic Fama-French or momentum
  factors. The decomposition describes this panel, not a structural risk model.
* **Survivorship and selection bias.** The universe is a hand-picked set of liquid
  ETFs that survived and grew over 2012-2024. Results would look worse with delisted
  or newly launched funds included.
* **One cost assumption.** A flat 10 bps one-way charge ignores market impact,
  spreads that widen in stress, borrow costs and taxes. The `--cost-bps` flag exists
  precisely because this is a sensitivity, not a fact.
* **In-sample frontier.** `results/frontier.csv` and the static portfolios use the
  entire sample and are illustrative only. The walk-forward results are the
  out-of-sample evidence.
* **Estimation error dominates.** Three-year lookbacks produce unstable max-Sharpe
  weights (annual turnover 140.9%) and a large in-sample-versus-realised Sharpe gap.
  The optimisers are not a free lunch.
* **Risk-free convention.** Walk-forward max-Sharpe uses `rf = 0` to avoid lookahead;
  reported ratios use a single ex-post BIL rate (1.62%). Different conventions shift
  Sharpe levels but not the ranking of drawdowns.

## What I'd do next

* Add Black-Litterman views to stabilise expected returns and shrink max-Sharpe
  turnover.
* Replace variance with CVaR as the risk objective and compare the tail behaviour.
* Run a walk-forward cost sensitivity sweep (0, 5, 10, 25, 50 bps) and chart the
  breakeven cost at which each strategy loses to 60/40.
* Add a resampling or bootstrap frontier to quantify estimation error around the
  in-sample weights.
