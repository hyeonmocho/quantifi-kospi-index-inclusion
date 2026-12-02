"""Restate the saved Sharpe ratios of kospi_pair_optimized_trend_20261124 with a fixed 2% risk-free rate.

* metrics.csv: exact, recomputed from the daily account ledgers.
* standalone_splits.csv, cost_sensitivity_oos.csv, IS_grid.csv (no daily series saved):
  Sharpe_rf2 = (mean daily return - mean per-session rf) / sd(daily return) x sqrt(252),
  with mean daily return recovered from the saved zero-rf Sharpe and volatility and the per-session rf
  from the same window's trading calendar. On the four settings that also have ledgers this matches the
  exact value within 0.0002.
Also writes factor_inputs_rf2.csv (RF = 1.02^(days/365)-1) and copies the spliced KOSPI200 series to
01_data/processed/kospi200_benchmark_20261202 (run benchmark_rf2.py first).
The CD91 values are kept in a `sharpe_cd91` column. Ledgers, returns, NAV and MDD do not change.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import LEDGER, OUTROOT, RF, ROOT, ledger, perf

DEST = OUTROOT / "04_results/kospi_pair_optimized_trend_20261124"
DEST.mkdir(parents=True, exist_ok=True)


def session_rf(start, end):
    d = ledger("KOSPI200", "IS" if pd.Timestamp(start) < pd.Timestamp("2023-01-01") else "OOS")
    dates = d.loc[start:end].index.to_series()
    return RF * dates.diff().dt.days.fillna(1).mean() / 365


def from_summary(df, start_col="period_start", end_col="period_end"):
    df = df.copy()
    if "sharpe_cd91" not in df:
        df.insert(df.columns.get_loc("sharpe"), "sharpe_cd91", df.sharpe)
    rf = [session_rf(s, e) for s, e in zip(df[start_col], df[end_col])] if start_col in df else df.pop("_rf")
    mean = df.sharpe_zero_rf * df.volatility / 252
    df["sharpe"] = (mean - np.asarray(rf)) / (df.volatility / np.sqrt(252)) * np.sqrt(252)
    return df


def main():
    m = pd.read_csv(LEDGER / "metrics.csv")
    if "sharpe_cd91" not in m:
        m.insert(m.columns.get_loc("sharpe"), "sharpe_cd91", m.sharpe)
    for i, r in m.iterrows():
        m.at[i, "sharpe"] = perf(ledger(r.index_id, r.phase, standalone=False).return_daily)["sharpe_rf2"]
    m.to_csv(DEST / "metrics.csv", index=False)
    for name in ("standalone_splits.csv", "cost_sensitivity_oos.csv"):
        from_summary(pd.read_csv(LEDGER / name)).to_csv(DEST / name, index=False)
    g = pd.read_csv(LEDGER / "IS_grid.csv")
    g["period_start"] = g.index_id.map({"KOSPI200": "2004-01-02", "KOSPI100": "2006-01-02"})
    g["period_end"] = "2022-12-29"
    g = from_summary(g).drop(columns=["period_start", "period_end"])
    g.to_csv(DEST / "IS_grid.csv", index=False)
    s = json.loads((LEDGER / "presentation_summary.json").read_text(encoding="utf-8"))
    for r in m.itertuples():
        key = f"{r.index_id}_{r.phase}"
        s["metrics"][key]["sharpe_cd91"] = s["metrics"][key].get("sharpe_cd91", s["metrics"][key]["sharpe"])
        s["metrics"][key]["sharpe"] = r.sharpe
    s["risk_free"] = "fixed 2% p.a., ACT/365 (restated 2026-12-02); event-level excess returns still use CD91 interest"
    (DEST / "presentation_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    p = json.loads((LEDGER / "protocol.json").read_text(encoding="utf-8"))
    p["risk_free"] = "fixed 2% p.a., ACT/365 for every Sharpe ratio (restated 2026-12-02); CD91 values kept as sharpe_cd91"
    p["rf2_parameter_check"] = ("With rf 2% the IS grid ranks KOSPI100 alpha=1.0/limit 0.2 (0.5216) just above "
                                "alpha=1.0/unbounded (0.5200). Saved ledgers are the unbounded run; a +-0.2 replay "
                                "needs the full engine in the original project (rf2_rerun_20261127.py --select --replay).")
    (DEST / "protocol.json").write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
    f = pd.read_csv(ROOT / "04_results/kospi_pair_full_oos_factor_20261123/factor_inputs.csv")
    f["RF"] = (1 + RF) ** (f.calendar_days / 365) - 1
    f["MKT_RF"] = f.MKT - f.RF
    f.drop(columns=["rate_date", "annual_percent"]).to_csv(DEST / "factor_inputs_rf2.csv", index=False, encoding="utf-8-sig")
    data = OUTROOT / "01_data/processed/kospi200_benchmark_20261202"
    data.mkdir(parents=True, exist_ok=True)
    pd.read_csv(OUTROOT / "04_results/benchmark_rf2_20261202/kospi200_price_spliced.csv").to_csv(
        data / "kospi200_price_20261120.csv", index=False, encoding="utf-8-sig")
    print(m[["index_id", "phase", "cagr", "sharpe_cd91", "sharpe", "mdd"]].round(4).to_string(index=False))
    print(pd.read_csv(DEST / "standalone_splits.csv")[["index_id", "phase", "n_splits", "cagr", "volatility", "sharpe_cd91", "sharpe", "mdd"]].round(4).to_string(index=False))
    print(pd.read_csv(DEST / "cost_sensitivity_oos.csv")[["index_id", "cagr", "sharpe_cd91", "sharpe"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
