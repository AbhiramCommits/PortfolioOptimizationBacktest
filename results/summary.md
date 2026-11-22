# PortfolioOptimizationBacktest - generated results

Generated 2026-11-22 07:03 UTC in 13.63 s (seed=7, cost_bps=10.0).

## Data coverage

Panel: **3269 daily rows x 13 assets** from **2012-01-04** to **2024-12-31**.
Investable universe: SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD, DBC, VNQ; risk-free proxy: BIL.

## Backtest metrics (net of costs)

| strategy | cagr | ann_vol | sharpe | sortino | max_drawdown | calmar | avg_annual_turnover | annual_cost_drag_bps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| min_variance_M | 0.0253 | 0.0582 | 0.1574 | 0.2217 | -0.1596 | 0.1586 | 0.2377 | 4.7533 |
| max_sharpe_M | 0.0476 | 0.0935 | 0.3363 | 0.4683 | -0.2201 | 0.2163 | 1.4094 | 28.1879 |
| risk_parity_M | 0.0388 | 0.0757 | 0.2999 | 0.4165 | -0.2057 | 0.1889 | 0.1937 | 3.8746 |
| equal_weight_M | 0.0611 | 0.1057 | 0.4246 | 0.5846 | -0.2207 | 0.2766 | 0.1958 | 3.9166 |
| min_variance_Q | 0.0254 | 0.0582 | 0.1587 | 0.2235 | -0.1592 | 0.1595 | 0.1958 | 3.9170 |
| max_sharpe_Q | 0.0496 | 0.0949 | 0.3522 | 0.4897 | -0.2274 | 0.2180 | 0.8275 | 16.5503 |
| risk_parity_Q | 0.0395 | 0.0757 | 0.3089 | 0.4293 | -0.2046 | 0.1932 | 0.1495 | 2.9901 |
| equal_weight_Q | 0.0622 | 0.1051 | 0.4378 | 0.6041 | -0.2178 | 0.2854 | 0.1391 | 2.7822 |
| spy_buy_hold | 0.1331 | 0.1762 | 0.6637 | 0.9266 | -0.3372 | 0.3948 | 0.0505 | 1.0092 |
| sixty_forty | 0.0834 | 0.1025 | 0.6558 | 0.9199 | -0.2133 | 0.3910 | 0.1186 | 2.3724 |

Best realised Sharpe: **spy_buy_hold** (0.6637); shallowest maximum drawdown: **min_variance_Q** (-0.1592).

## Factor loadings (daily OLS, Newey-West lags=5)

| strategy | alpha_annual | alpha_tstat | r2 | beta_MKT | beta_SIZE | beta_INTL | beta_DURATION | beta_CREDIT | beta_COMMOD | beta_MOM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| min_variance_M | 0.0126 | 1.0633 | 0.6322 | 0.1909 | 0.0112 | 0.0698 | 0.3448 | -0.0706 | 0.0808 | -0.0387 |
| max_sharpe_M | 0.0054 | 0.3257 | 0.6785 | 0.3846 | -0.0440 | 0.0741 | 0.2719 | -0.2310 | 0.1550 | 0.1417 |
| risk_parity_M | 0.0134 | 1.3926 | 0.8497 | 0.3564 | 0.0519 | 0.1372 | 0.3646 | -0.1591 | 0.1018 | -0.0091 |
| equal_weight_M | 0.0141 | 1.6494 | 0.9399 | 0.5680 | 0.1057 | 0.1858 | 0.2614 | -0.1045 | 0.1101 | -0.0115 |
| min_variance_Q | 0.0127 | 1.0848 | 0.6321 | 0.1899 | 0.0120 | 0.0698 | 0.3460 | -0.0681 | 0.0816 | -0.0390 |
| max_sharpe_Q | 0.0049 | 0.3010 | 0.6929 | 0.4120 | -0.0496 | 0.0760 | 0.2604 | -0.2520 | 0.1472 | 0.1226 |
| risk_parity_Q | 0.0142 | 1.4777 | 0.8491 | 0.3552 | 0.0541 | 0.1356 | 0.3638 | -0.1625 | 0.1034 | -0.0102 |
| equal_weight_Q | 0.0157 | 1.8352 | 0.9380 | 0.5615 | 0.1091 | 0.1826 | 0.2631 | -0.1080 | 0.1128 | -0.0092 |
| spy_buy_hold | 0.0161 | 15.8822 | 0.9998 | 1.0003 | -7.5526e-04 | 8.3922e-04 | -3.4061e-04 | 1.8882e-04 | -8.4376e-04 | -1.6969e-04 |
| sixty_forty | 0.0155 | 2.7670 | 0.9704 | 0.6047 | 0.0098 | 0.0107 | 0.1730 | -0.1077 | 0.0049 | -0.0071 |

Largest annualised alpha: **spy_buy_hold** (0.0161, t = 15.88).

## Risk decomposition

| strategy | alpha_annual | alpha_tstat | r2 | systematic_var | idio_var | systematic_share | idio_share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| min_variance_M | 0.0126 | 1.0633 | 0.6322 | 8.4957e-06 | 4.9421e-06 | 0.6322 | 0.3678 |
| max_sharpe_M | 0.0054 | 0.3257 | 0.6785 | 2.3524e-05 | 1.1146e-05 | 0.6785 | 0.3215 |
| risk_parity_M | 0.0134 | 1.3926 | 0.8497 | 1.9291e-05 | 3.4120e-06 | 0.8497 | 0.1503 |
| equal_weight_M | 0.0141 | 1.6494 | 0.9399 | 4.1691e-05 | 2.6673e-06 | 0.9399 | 0.0601 |
| min_variance_Q | 0.0127 | 1.0848 | 0.6321 | 8.5040e-06 | 4.9488e-06 | 0.6321 | 0.3679 |
| max_sharpe_Q | 0.0049 | 0.3010 | 0.6929 | 2.4746e-05 | 1.0966e-05 | 0.6929 | 0.3071 |
| risk_parity_Q | 0.0142 | 1.4777 | 0.8491 | 1.9290e-05 | 3.4286e-06 | 0.8491 | 0.1509 |
| equal_weight_Q | 0.0157 | 1.8352 | 0.9380 | 4.1082e-05 | 2.7156e-06 | 0.9380 | 0.0620 |
| spy_buy_hold | 0.0161 | 15.8822 | 0.9998 | 1.2319e-04 | 2.8385e-08 | 0.9998 | 2.3036e-04 |
| sixty_forty | 0.0155 | 2.7670 | 0.9704 | 4.0442e-05 | 1.2331e-06 | 0.9704 | 0.0296 |

Risk-free proxy annualised return used for Sharpe ratios: 0.0162.

## Static full-sample portfolios

| strategy | SPY | QQQ | IWM | EFA | EEM | TLT | IEF | LQD | HYG | GLD | DBC | VNQ | ann_return | ann_vol | sharpe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| min_variance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 0.1044 | 0.4000 | 0.0277 | 0.0678 | 0.0000 | 0.0287 | 0.0541 | 0.3052 |
| max_sharpe | 0.2970 | 0.4000 | 0.0000 | 0.0000 | 0.0000 | 0.1653 | 0.0043 | 0.0000 | 0.0000 | 0.1334 | 0.0000 | 0.0000 | 0.1321 | 0.1286 | 0.9324 |
| risk_parity | 0.0533 | 0.0461 | 0.0434 | 0.0524 | 0.0454 | 0.1133 | 0.2200 | 0.1112 | 0.1014 | 0.0867 | 0.0810 | 0.0458 | 0.0493 | 0.0745 | 0.4982 |
| equal_weight | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0833 | 0.0696 | 0.1004 | 0.5715 |

## Figures

- `figures/efficient_frontier.png`
- `figures/equity_curves.png`
- `figures/drawdowns.png`
- `figures/weights_over_time.png`
- `figures/risk_decomposition.png`
- `figures/turnover_vs_cost.png`
