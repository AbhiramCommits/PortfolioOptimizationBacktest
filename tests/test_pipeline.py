"""End-to-end pipeline test on synthetic data and report-formatting tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import posb.cli as cli
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_dataframe_to_markdown_and_sanitize() -> None:
    frame = pd.DataFrame(
        {"alpha": [1.23456, np.nan], "label": ["x", "y"]}, index=["one", "two"]
    )
    markdown = cli.dataframe_to_markdown(frame, "row")
    assert "| row | alpha | label |" in markdown
    assert "| one | 1.2346 | x |" in markdown
    cleaned = cli._sanitize(
        {
            "nan": np.float64("nan"),
            "integer": np.int64(4),
            "stamp": pd.Timestamp("2024-01-01"),
            "flag": np.bool_(True),
            "tuple": (1, 2),
            "none": None,
        }
    )
    assert cleaned["nan"] is None
    assert cleaned["integer"] == 4
    assert cleaned["stamp"] == "2024-01-01T00:00:00"
    assert cleaned["flag"] is True
    assert cleaned["tuple"] == [1, 2]


def test_cli_main_parses_flags(monkeypatch) -> None:
    captured = {}

    def fake_pipeline(seed: int, cost_bps: float):
        captured["seed"] = seed
        captured["cost_bps"] = cost_bps
        return {}

    monkeypatch.setattr(cli, "run_pipeline", fake_pipeline)
    cli.main(["run-all", "--seed", "3", "--cost-bps", "7.5"])
    assert captured == {"seed": 3, "cost_bps": 7.5}


def test_frontier_main_writes_tables(monkeypatch, tmp_path, synthetic_returns) -> None:
    import posb.frontier as frontier

    monkeypatch.setattr(frontier, "RESULTS", tmp_path)
    monkeypatch.setattr(frontier, "load_returns", lambda: synthetic_returns)
    frontier.main()
    assert (tmp_path / "frontier.csv").exists()
    assert (tmp_path / "static_portfolios.csv").exists()


def test_full_pipeline_writes_figures_and_summary(
    monkeypatch, tmp_path, synthetic_returns
) -> None:
    import posb.plots as plots
    import posb.run_backtests as run_backtests
    import posb.run_risk as run_risk

    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    results_dir.mkdir()
    figures_dir.mkdir()
    pd.read_csv(ROOT / "results/data_coverage.csv").to_csv(
        results_dir / "data_coverage.csv", index=False
    )

    monkeypatch.setattr(cli, "load_returns", lambda: synthetic_returns)
    monkeypatch.setattr(cli, "RESULTS", results_dir)
    monkeypatch.setattr(cli, "FIGURES", figures_dir)
    monkeypatch.setattr(run_backtests, "RESULTS", results_dir)
    monkeypatch.setattr(run_risk, "RESULTS", results_dir)
    monkeypatch.setattr(plots, "RESULTS", results_dir)
    monkeypatch.setattr(plots, "FIGURES", figures_dir)

    payload = cli.run_pipeline(seed=3, cost_bps=10.0)

    expected_figures = {
        "efficient_frontier.png",
        "equity_curves.png",
        "drawdowns.png",
        "weights_over_time.png",
        "risk_decomposition.png",
        "turnover_vs_cost.png",
    }
    assert {p.name for p in figures_dir.glob("*.png")} == expected_figures
    summary_text = (results_dir / "summary.md").read_text()
    assert "## Backtest metrics" in summary_text
    assert "## Factor loadings" in summary_text
    assert "## Risk decomposition" in summary_text
    assert "spy_buy_hold" in summary_text

    summary = json.loads((results_dir / "summary.json").read_text())
    assert summary["meta"]["seed"] == 3
    assert summary["meta"]["runtime_seconds"] > 0
    assert len(summary["backtest_metrics"]) == 10
    assert payload["config"]["max_weight"] == pytest.approx(0.40)

    decomposition = pd.read_csv(results_dir / "risk_decomposition.csv", index_col=0)
    shares = decomposition["systematic_share"] + decomposition["idio_share"]
    assert np.allclose(shares, 1.0, atol=1e-6)
    metrics = pd.read_csv(results_dir / "backtest_metrics.csv", index_col=0)
    assert len(metrics) == 10
    assert (metrics["annual_cost_drag_bps"] > 0).all()
