"""Shared helpers for the 2026-12-02 feedback analyses (fixed 2% risk-free rate).

Run every script from the project root ('최종' folder):  python 02_code/feedback_20261202/<script>.py
Set QUANT_ROOT to read inputs from another copy of the folder, QUANT_OUT to write elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("QUANT_ROOT", Path(__file__).resolve().parents[2]))
OUTROOT = Path(os.environ.get("QUANT_OUT", ROOT))
LEDGER = ROOT / "04_results/kospi_pair_optimized_trend_20261124"
RF = 0.02                      # fixed annual risk-free rate (ACT/365)
OOS_START, OOS_END = "2023-01-02", "2026-11-20"
BUDGET = {"KOSPI200": 1e10, "KOSPI100": 1e10, "COMBINED": 2e10}
LABEL = {"KOSPI200": "KOSPI200 단독", "KOSPI100": "KOSPI100 단독", "COMBINED": "통합계좌", "BENCH": "KOSPI200 지수"}


def rf_interval(dates) -> np.ndarray:
    """Risk-free return earned between consecutive closes: 2% x calendar days / 365 (engine convention)."""
    dates = pd.DatetimeIndex(dates)
    starts = dates.insert(0, dates[0] - pd.Timedelta(days=1))[:-1]
    return RF * (dates - starts).days.to_numpy() / 365


def perf(ret: pd.Series, nav: pd.Series | None = None) -> dict:
    """Same definitions as engine_selected_checkpoint.metrics, with rf fixed at 2%."""
    ret = ret.sort_index()
    nav = (1 + ret).cumprod() if nav is None else nav.sort_index()
    years = (ret.index[-1] - ret.index[0]).days / 365.25
    sd = ret.std(ddof=1)
    ex = ret.to_numpy() - rf_interval(ret.index)
    return dict(start=str(ret.index[0].date()), end=str(ret.index[-1].date()), sessions=len(ret),
                total_return=nav.iloc[-1] - 1, cagr=nav.iloc[-1] ** (1 / years) - 1,
                volatility=sd * np.sqrt(252), sharpe_rf2=ex.mean() / ex.std(ddof=1) * np.sqrt(252),
                mdd=(nav / np.maximum.accumulate(np.r_[1.0, nav.to_numpy()])[1:] - 1).min())


def ledger(index_id: str, phase: str, standalone: bool = True) -> pd.DataFrame:
    """Daily account ledger. Standalone files hold the longest IS (KOSPI200 from 2004)."""
    if index_id == "COMBINED" or not standalone:
        f = LEDGER / f"{phase}_daily.parquet"
    else:
        f = LEDGER / f"{index_id}_{phase}_daily.parquet"
    d = pd.read_parquet(f).query("index_id == @index_id").sort_values("date").set_index("date")
    d["nav"] = d.equity / BUDGET[index_id]
    d["exposure"] = d.held_value / d.equity
    return d


def kospi200_price() -> pd.Series:
    """KOSPI200 price index: FnGuide close to 2026-10-29, then a float-cap reconstruction to 2026-11-20.

    The reconstruction uses daily KOSPI200 membership, FnGuide close, listed shares and float ratio.
    On 2026-06-01~10-29 its daily returns track the official index with correlation 0.99998 and
    mean absolute error 2.3bp (see benchmark_reconstruction_check.csv).
    """
    cached = OUTROOT / "04_results/benchmark_rf2_20261202/kospi200_price_spliced.csv"
    src = ROOT / "01_data/processed/calendar_main/benchmark_fnguide_2000_20261029/kospi200_price.parquet"
    if not src.exists() and cached.exists():
        return pd.read_csv(cached, index_col=0, parse_dates=True)["kospi200"]
    official = pd.read_parquet(src).price
    upd = ROOT / "01_data/processed/kospi_pair_fnguide_update_20261122"
    close = pd.read_parquet(ROOT / "04_results/kospi_pair_fnguide_20261123/close.parquet")
    dates = close.loc["2026-06-01":].index
    mem = pd.read_parquet(upd / "KOSPI200.parquet").reindex(index=dates, columns=close.columns).ffill().fillna(False).astype(bool)
    shares = pd.read_parquet(upd / "shares.parquet").reindex(index=dates, columns=close.columns)
    flt = pd.read_parquet(upd / "float_ratio.parquet").reindex(index=dates, columns=close.columns).ffill() / 100
    w = (close.reindex(dates) * shares * flt).shift(1).where(mem.shift(1, fill_value=False))
    r = close.reindex(dates).pct_change()
    recon = (w * r).sum(axis=1) / w.where(r.notna()).sum(axis=1)
    check = pd.DataFrame({"official": official.pct_change().reindex(dates), "reconstructed": recon}).dropna()
    out = OUTROOT / "04_results/benchmark_rf2_20261202"
    out.mkdir(parents=True, exist_ok=True)
    check.assign(abs_error=(check.official - check.reconstructed).abs()).to_csv(out / "benchmark_reconstruction_check.csv")
    tail = recon.loc[official.index[-1]:].iloc[1:]
    level = pd.concat([official, official.iloc[-1] * (1 + tail).cumprod()])
    pd.DataFrame({"kospi200": level, "source": ["FnGuide"] * len(official) + ["reconstructed"] * len(tail)}).to_csv(cached)
    return level
