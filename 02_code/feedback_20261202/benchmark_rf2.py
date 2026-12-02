"""Strategy vs KOSPI200 index, IS and OOS, Sharpe with a fixed 2% risk-free rate.

Outputs (04_results/benchmark_rf2_20261202):
  metrics_rf2.csv            account metrics recomputed from the saved daily ledgers (rf 2%)
  benchmark_comparison.csv   strategy vs KOSPI200 on identical windows
  relative_stats.csv         beta, CAPM alpha, correlation, tracking error, IR, capture ratios
  annual_returns.csv         calendar-year returns (strategy, KOSPI200, difference)
  nav_vs_kospi200_IS.png / _OOS.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import LABEL, OUTROOT, kospi200_price, ledger, perf, rf_interval

OUT = OUTROOT / "04_results/benchmark_rf2_20261202"
OUT.mkdir(parents=True, exist_ok=True)
ACCOUNTS = ["KOSPI200", "KOSPI100", "COMBINED"]
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({"font.family": ["Malgun Gothic", "Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False})


def windows():
    for acc in ACCOUNTS:
        for phase in ("IS", "OOS"):
            d = ledger(acc, phase)
            yield acc, phase, d


def main():
    k200 = kospi200_price()
    kret = k200.pct_change()
    rows, rel, annual, series = [], [], [], {}
    for acc, phase, d in windows():
        s = d.return_daily
        b = kret.reindex(s.index)
        assert b.notna().all(), (acc, phase, b[b.isna()].index[:3])
        ps, pb = perf(s, d.nav), perf(b)
        rows += [dict(account=acc, phase=phase, series="strategy", **ps, mean_exposure=d.exposure.mean()),
                 dict(account=acc, phase=phase, series="KOSPI200", **pb, mean_exposure=1.0)]
        # exposure-matched benchmark: hold KOSPI200 with yesterday's stock weight, rest in 0% cash (same as strategy)
        matched = d.exposure.shift(1).fillna(0) * b
        pm = perf(matched)
        rows.append(dict(account=acc, phase=phase, series="KOSPI200_same_exposure", **pm, mean_exposure=d.exposure.mean()))
        rf = rf_interval(s.index)
        y, x = s - rf, sm.add_constant(pd.Series(b.to_numpy() - rf, index=s.index, name="MKT_RF"))
        fit = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 20}, use_t=True)
        active = s - b
        te = active.std(ddof=1) * np.sqrt(252)
        up, dn = b > 0, b < 0
        rel.append(dict(account=acc, phase=phase, start=ps["start"], end=ps["end"],
                        excess_cagr=ps["cagr"] - pb["cagr"], excess_total_return=ps["total_return"] - pb["total_return"],
                        sharpe_diff=ps["sharpe_rf2"] - pb["sharpe_rf2"], beta=fit.params["MKT_RF"],
                        capm_alpha_ann=fit.params["const"] * 252, alpha_t_hac20=fit.tvalues["const"],
                        alpha_p_hac20=fit.pvalues["const"], correlation=s.corr(b), tracking_error=te,
                        information_ratio=active.mean() * 252 / te,
                        up_capture=s[up].mean() / b[up].mean(), down_capture=s[dn].mean() / b[dn].mean(),
                        excess_vs_same_exposure_cagr=ps["cagr"] - pm["cagr"]))
        yr = pd.DataFrame({"strategy": s, "KOSPI200": b}).groupby(s.index.year).apply(lambda g: (1 + g).prod() - 1)
        annual.append(yr.assign(account=acc, phase=phase, difference=yr.strategy - yr.KOSPI200))
        series[(acc, phase)] = pd.DataFrame({"strategy": d.nav, "KOSPI200": (1 + b).cumprod()})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "benchmark_comparison.csv", index=False, encoding="utf-8-sig")
    met[met.series.eq("strategy")].drop(columns="series").to_csv(OUT / "metrics_rf2.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rel).to_csv(OUT / "relative_stats.csv", index=False, encoding="utf-8-sig")
    pd.concat(annual).rename_axis("year").reset_index().to_csv(OUT / "annual_returns.csv", index=False, encoding="utf-8-sig")
    for phase in ("IS", "OOS"):
        plot(series, phase)
    print(met.round(4).to_string(index=False))
    print(pd.DataFrame(rel).round(3).to_string(index=False))


def plot(series, phase):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150, sharey=False)
    for ax, acc in zip(axes, ACCOUNTS):
        df = series[(acc, phase)]
        ax.plot(df.index, df.strategy, color=BLUE, lw=1.6, label="전략")
        ax.plot(df.index, df.KOSPI200, color=ORANGE, lw=1.6, label="KOSPI200 지수")
        for col, c in (("strategy", BLUE), ("KOSPI200", ORANGE)):
            ax.annotate(f"{df[col].iloc[-1]:.2f}", (df.index[-1], df[col].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", color=INK, fontsize=9, va="center")
        ax.axhline(1, color=GRAY, lw=0.6)
        ax.set_title(f"{LABEL[acc]} · {df.index[0]:%Y.%m}~{df.index[-1]:%Y.%m}", fontsize=11, color=INK, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb"); ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, labelsize=9)
    axes[0].set_ylabel("NAV (시작일 직전 종가 = 1)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"{phase}: 전략 NAV와 KOSPI200 가격지수", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"nav_vs_kospi200_{phase}.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
