"""One-command research pipeline.

``python -m posb.cli run-all`` executes data -> frontier -> backtests -> risk
decomposition -> plots, writes ``results/summary.md`` and
``results/summary.json``, and prints the wall-clock runtime.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .config import CONFIG, Config
from .data import load_returns
from .frontier import build_static_portfolios
from .plots import generate_all_plots
from .run_backtests import run_all
from .run_risk import decompose_all

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def _format_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return ""
        if number != 0.0 and abs(number) < 1e-3:
            return f"{number:.4e}"
        return f"{number:.4f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def dataframe_to_markdown(df: pd.DataFrame, index_name: str = "") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no tabulate)."""
    columns = [index_name] + [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for index, row in df.iterrows():
        cells = [str(index)] + [_format_value(v) for v in row.to_numpy()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _display_path(path: Path) -> str:
    """Repository-relative path when possible, absolute otherwise."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _sanitize(obj: Any) -> Any:
    """Convert numpy/pandas scalars into JSON-safe Python values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def build_summary(
    returns: pd.DataFrame,
    static: pd.DataFrame,
    metrics: pd.DataFrame,
    loadings: pd.DataFrame,
    decomposition: pd.DataFrame,
    results: dict[str, BacktestResult],
    rf: float,
    runtime_seconds: float,
    seed: int,
    cost_bps: float,
    figure_paths: list[Path],
) -> tuple[str, dict[str, Any]]:
    """Compose the markdown and JSON summary documents."""
    coverage = pd.read_csv(RESULTS / "data_coverage.csv")
    panel = coverage[coverage["ticker"] == "PANEL"].iloc[0]
    strategy_names = list(metrics.index)
    display_metrics = metrics.loc[
        strategy_names,
        [
            "cagr",
            "ann_vol",
            "sharpe",
            "sortino",
            "max_drawdown",
            "calmar",
            "avg_annual_turnover",
            "annual_cost_drag_bps",
        ],
    ].astype(float)
    display_metrics.index.name = "strategy"

    factor_cols = [
        "alpha_annual",
        "alpha_tstat",
        "r2",
        "beta_MKT",
        "beta_SIZE",
        "beta_INTL",
        "beta_DURATION",
        "beta_CREDIT",
        "beta_COMMOD",
        "beta_MOM",
    ]
    display_loadings = loadings[factor_cols].astype(float)
    display_loadings.index.name = "strategy"

    strategy_decomp = decomposition[decomposition["category"] == "strategy"].copy()
    asset_decomp = decomposition[decomposition["category"] == "asset"].copy()
    decomp_cols = [
        "alpha_annual",
        "alpha_tstat",
        "r2",
        "systematic_var",
        "idio_var",
        "systematic_share",
        "idio_share",
    ]
    display_decomp = strategy_decomp[decomp_cols].astype(float)
    display_decomp.index.name = "strategy"

    weights = static[[*CONFIG.universe, "ann_return", "ann_vol", "sharpe"]].astype(float)
    weights.index.name = "strategy"

    best_sharpe = display_metrics["sharpe"].idxmax()
    best_drawdown = display_metrics["max_drawdown"].idxmax()
    best_alpha = display_loadings["alpha_annual"].idxmax()

    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    md = [
        "# PortfolioOptimizationBacktest - generated results",
        "",
        f"Generated {generated} in {runtime_seconds:.2f} s "
        f"(seed={seed}, cost_bps={cost_bps:.1f}).",
        "",
        "## Data coverage",
        "",
        f"Panel: **{int(panel['rows'])} daily rows x {len(returns.columns)} assets** "
        f"from **{panel['first_date']}** to **{panel['last_date']}**.",
        f"Investable universe: {', '.join(CONFIG.universe)}; "
        f"risk-free proxy: {CONFIG.risk_free_proxy}.",
        "",
        "## Backtest metrics (net of costs)",
        "",
        dataframe_to_markdown(display_metrics, "strategy"),
        "",
        f"Best realised Sharpe: **{best_sharpe}** "
        f"({display_metrics.loc[best_sharpe, 'sharpe']:.4f}); "
        f"shallowest maximum drawdown: **{best_drawdown}** "
        f"({display_metrics.loc[best_drawdown, 'max_drawdown']:.4f}).",
        "",
        "## Factor loadings (daily OLS, Newey-West lags=5)",
        "",
        dataframe_to_markdown(display_loadings, "strategy"),
        "",
        f"Largest annualised alpha: **{best_alpha}** "
        f"({display_loadings.loc[best_alpha, 'alpha_annual']:.4f}, "
        f"t = {display_loadings.loc[best_alpha, 'alpha_tstat']:.2f}).",
        "",
        "## Risk decomposition",
        "",
        dataframe_to_markdown(display_decomp, "strategy"),
        "",
        f"Risk-free proxy annualised return used for Sharpe ratios: {rf:.4f}.",
        "",
        "## Static full-sample portfolios",
        "",
        dataframe_to_markdown(weights, "strategy"),
        "",
        "## Figures",
        "",
        *[f"- `{_display_path(p)}`" for p in figure_paths],
        "",
    ]
    markdown = "\n".join(md)

    payload = {
        "meta": {
            "generated_utc": generated,
            "runtime_seconds": runtime_seconds,
            "seed": seed,
            "cost_bps": cost_bps,
            "risk_free_rate": rf,
            "python": "3.11",
        },
        "config": _sanitize(asdict(Config())),
        "data_coverage": _sanitize(coverage.to_dict(orient="records")),
        "backtest_metrics": _sanitize(metrics.reset_index().to_dict(orient="records")),
        "factor_loadings": _sanitize(loadings.reset_index().to_dict(orient="records")),
        "risk_decomposition": _sanitize(
            decomposition.reset_index().to_dict(orient="records")
        ),
        "asset_decomposition": _sanitize(
            asset_decomp.reset_index().to_dict(orient="records")
        ),
        "static_portfolios": _sanitize(static.reset_index().to_dict(orient="records")),
        "figures": [_display_path(p) for p in figure_paths],
    }
    return markdown, payload


def run_pipeline(seed: int = CONFIG.seed, cost_bps: float = CONFIG.cost_bps) -> dict[str, Any]:
    """Execute the full pipeline and return the JSON summary payload."""
    start_clock = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    print("== data ==")
    returns = load_returns()

    print("\n== static frontier ==")
    frontier, static, rf = build_static_portfolios(returns, rf=None)
    frontier.to_csv(RESULTS / "frontier.csv", index=False)
    static.to_csv(RESULTS / "static_portfolios.csv")
    print(f"Shrinkage intensity: {float(static['cov_shrinkage'].iloc[0]):.4f}")

    print("\n== walk-forward backtests ==")
    results = run_all(returns, cost_bps=cost_bps, seed=seed, write=True)
    metrics = pd.read_csv(RESULTS / "backtest_metrics.csv", index_col=0)
    rf = float(metrics["rf"].iloc[0])

    print("\n== factor risk decomposition ==")
    loadings, decomposition, _ = decompose_all(
        returns, write=True, cost_bps=cost_bps, seed=seed, results=results
    )
    print(f"Decomposed {int((decomposition['category'] == 'strategy').sum())} strategies "
          f"and {int((decomposition['category'] == 'asset').sum())} assets.")

    print("\n== figures ==")
    figure_paths = generate_all_plots(
        returns, rf, results_dir=RESULTS, figures_dir=FIGURES
    )

    runtime = time.perf_counter() - start_clock
    markdown, payload = build_summary(
        returns,
        static,
        metrics,
        loadings,
        decomposition,
        results,
        rf,
        runtime,
        seed,
        cost_bps,
        figure_paths,
    )
    (RESULTS / "summary.md").write_text(markdown, encoding="utf-8")
    (RESULTS / "summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nWrote {RESULTS / 'summary.md'} and {RESULTS / 'summary.json'}")
    print(f"Total wall-clock runtime: {runtime:.2f} s")
    return payload


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="PortfolioOptimizationBacktest pipeline")
    parser.add_argument("command", nargs="?", default="run-all", choices=["run-all"])
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    parser.add_argument("--cost-bps", type=float, default=CONFIG.cost_bps)
    args = parser.parse_args(argv)
    run_pipeline(seed=args.seed, cost_bps=args.cost_bps)


if __name__ == "__main__":
    main()
