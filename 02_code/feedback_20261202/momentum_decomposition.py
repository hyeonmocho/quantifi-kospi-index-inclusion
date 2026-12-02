"""Is the strategy an index-inclusion strategy or a momentum strategy?  (feedback 2026-11-27)

Four tests, all with a fixed 2% risk-free rate:
 1. Forecast side  - IS grid: trend coefficient alpha=0 (no 20-day return in the forecast) vs selected values.
 2. Factor side    - FF3 vs FF3+MOM (Carhart) regressions of the daily account returns, IS and OOS.
 3. Stock side     - every predicted stock vs 5 non-predicted, non-added stocks of the same review that are
                     nearest in 20-day return, 60-day return and size (same entry and exit dates).
                     Split into hits/misses and into pre-announcement / post-announcement windows.
 4. Cross-section  - within each review's eligible non-member universe, regress the entry->rebalance
                     return on predicted / actually-added dummies and momentum + size, review fixed effects,
                     standard errors clustered by review.
Outputs go to 04_results/feedback_momentum_20261202.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from common import LEDGER, OUTROOT, ROOT, RF, ledger

OUT = OUTROOT / "04_results/feedback_momentum_20261202"
OUT.mkdir(parents=True, exist_ok=True)
ACCOUNTS = ["KOSPI200", "KOSPI100", "COMBINED"]
K = 5                    # matched controls per predicted stock
COST_RT = 0.005          # 25bp each side, as in the account ledgers


# --------------------------------------------------------------------------- 1. forecast side
def forecast_side():
    g = pd.read_csv(LEDGER / "IS_grid.csv")
    rows = []
    for idx, grp in g.groupby("index_id", sort=False):
        d = ledger(idx, "IS")
        days = pd.DatetimeIndex(d.index).to_series().diff().dt.days.fillna(1)
        mean_rf = RF * days.mean() / 365                                   # mean per-session rf
        sel = ("1.0", "unbounded") if idx == "KOSPI100" else None
        for r in grp.itertuples():
            mean_r = r.sharpe_zero_rf * r.volatility / 252                 # mean daily return
            sd = r.volatility / np.sqrt(252)
            rows.append(dict(index_id=idx, alpha=r.alpha, limit=r.limit, cagr=r.cagr, volatility=r.volatility,
                             sharpe_rf2=(mean_r - mean_rf) / sd * np.sqrt(252), sharpe_cd91=r.sharpe, mdd=r.mdd))
    out = pd.DataFrame(rows)
    # calibration: the approximation reproduces the exact ledger Sharpe of the traded settings
    out["sharpe_rf2_rank"] = out.groupby("index_id").sharpe_rf2.rank(ascending=False, method="min")
    out.to_csv(OUT / "1_forecast_trend_grid_rf2.csv", index=False, encoding="utf-8-sig")
    summary = []
    for idx, grp in out.groupby("index_id", sort=False):
        base = grp[grp.alpha.eq(0)].iloc[0]
        best = grp.sort_values(["sharpe_rf2", "mdd"], ascending=[False, False]).iloc[0]
        summary.append(dict(index_id=idx, no_trend_sharpe=base.sharpe_rf2, no_trend_cagr=base.cagr,
                            best_alpha=best.alpha, best_limit=best.limit, best_sharpe=best.sharpe_rf2,
                            best_cagr=best.cagr, sharpe_gain_from_trend=best.sharpe_rf2 - base.sharpe_rf2,
                            cagr_gain_from_trend=best.cagr - base.cagr))
    pd.DataFrame(summary).to_csv(OUT / "1_forecast_trend_summary.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(summary)


# --------------------------------------------------------------------------- 2. factor side
def factor_side():
    f = pd.read_csv(ROOT / "04_results/kospi_pair_full_oos_factor_20261123/factor_inputs.csv", parse_dates=["date"])
    f["RF"] = (1 + RF) ** (f.calendar_days / 365) - 1
    f["MKT_RF"] = f.MKT - f.RF
    f = f.set_index("date")
    rows = []
    for acc in ACCOUNTS:
        for phase in ("IS", "OOS"):
            d = ledger(acc, phase).join(f[["RF", "MKT_RF", "SMB", "HML", "MOM"]], how="inner")
            y = d.return_daily - d.RF
            for model, cols in (("FF3", ["MKT_RF", "SMB", "HML"]), ("FF3+MOM", ["MKT_RF", "SMB", "HML", "MOM"]),
                                ("MKT+MOM", ["MKT_RF", "MOM"])):
                fit = sm.OLS(y, sm.add_constant(d[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 20}, use_t=True)
                row = dict(account=acc, phase=phase, model=model, sessions=len(d), r2=fit.rsquared,
                           alpha_ann=fit.params["const"] * 252, alpha_t=fit.tvalues["const"], alpha_p=fit.pvalues["const"])
                for c in cols:
                    row[f"b_{c}"], row[f"t_{c}"] = fit.params[c], fit.tvalues[c]
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "2_factor_regressions_hac20.csv", index=False, encoding="utf-8-sig")
    return out


# --------------------------------------------------------------------------- 3/4. stock side
def load_prices():
    px = pd.read_parquet(ROOT / "01_data/processed/calendar_main/data_v2_csv_20261029/adjusted_close.parquet")
    return px.sort_index()


def stock_panel(px):
    cols = ["case_id", "index_id", "event", "lead", "code", "entry_date", "exit_date", "current_member",
            "eligibility", "actual_addition", "momentum20", "momentum60", "current_cap"]
    p = pd.read_parquet(ROOT / "04_results/two_axis_literal_20261119/model_panel.parquet", columns=cols)
    p = p[p.index_id.isin(["KOSPI200", "KOSPI100"]) & ~p.current_member & p.eligibility.eq("pass")].copy()
    targets = pd.read_csv(LEDGER / "all_targets.csv")[["case_id", "code"]].assign(predicted=True)
    p = p.merge(targets, on=["case_id", "code"], how="left")
    p["predicted"] = p.predicted.eq(True)
    ann = (pd.read_csv(LEDGER / "announcement_decisions.csv", parse_dates=["first_sale_date"])
           .groupby(["index_id", "event"]).first_sale_date.min().rename("first_session_after_ann"))
    p = p.join(ann, on=["index_id", "event"])
    p = p[p.case_id.isin(targets.case_id) & p.first_session_after_ann.notna()]
    sessions = px.index
    pos = lambda s: sessions.searchsorted(s)
    p["ann_close"] = sessions[np.maximum(pos(p.first_session_after_ann) - 1, 0)]   # last close before reaction
    p["entry_close"] = sessions[np.minimum(pos(p.entry_date), len(sessions) - 1)]
    p["exit_close"] = sessions[np.minimum(pos(p.exit_date), len(sessions) - 1)]
    stack = px.stack().rename("price")
    def price_at(dates, codes):
        idx = pd.MultiIndex.from_arrays([dates, codes])
        return stack.reindex(idx).to_numpy()
    e, a, x = (price_at(p[c], p.code) for c in ("entry_close", "ann_close", "exit_close"))
    p["ret_total"], p["ret_pre"], p["ret_post"] = x / e - 1, a / e - 1, x / a - 1
    p = p.dropna(subset=["ret_total", "ret_pre", "ret_post", "momentum20", "momentum60", "current_cap"])
    p["log_cap"] = np.log(p.current_cap)
    p["phase"] = np.where(p.event < "2023", "IS", "OOS")
    p["added"] = p.actual_addition.eq(1)
    return p


def matched_controls(p, exclude_added=True, tag=""):
    rows = []
    for cid, g in p.groupby("case_id"):
        z = g[["momentum20", "momentum60", "log_cap"]].rank(pct=True)          # within-review percentile ranks
        pool = g.index[~g.predicted & ~g.added] if exclude_added else g.index[~g.predicted]
        if len(pool) < K:
            continue
        for i in g.index[g.predicted]:
            dist = ((z.loc[pool] - z.loc[i]) ** 2).sum(axis=1)
            ctrl = g.loc[dist.nsmallest(K).index]
            rows.append(dict(case_id=cid, index_id=g.at[i, "index_id"], event=g.at[i, "event"], lead=g.at[i, "lead"],
                             phase=g.at[i, "phase"], code=g.at[i, "code"], hit=bool(g.at[i, "added"]),
                             mom20=g.at[i, "momentum20"], ctrl_mom20=ctrl.momentum20.mean(),
                             mom60=g.at[i, "momentum60"], ctrl_mom60=ctrl.momentum60.mean(),
                             log_cap=g.at[i, "log_cap"], ctrl_log_cap=ctrl.log_cap.mean(),
                             **{f"{w}": g.at[i, f"ret_{w}"] for w in ("pre", "post", "total")},
                             **{f"ctrl_{w}": ctrl[f"ret_{w}"].mean() for w in ("pre", "post", "total")}))
    m = pd.DataFrame(rows)
    for w in ("pre", "post", "total"):
        m[f"abn_{w}"] = m[w] - m[f"ctrl_{w}"]
    m.to_csv(OUT / f"3_matched_control_stock_level{tag}.csv", index=False, encoding="utf-8-sig")
    return m


def cluster_mean(x, cluster):
    """Mean with a t-stat clustered by review (event)."""
    fit = sm.OLS(x.to_numpy(), np.ones(len(x))).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(cluster)[0]})
    return fit.params[0], fit.tvalues[0], len(x), cluster.nunique()


def summarize_matched(m, tag=""):
    rows = []
    groups = {"전체": m, "적중(실제 편입)": m[m.hit], "미적중(편입 실패)": m[~m.hit]}
    for phase in ("IS", "OOS", "ALL"):
        for name, g in groups.items():
            g = g if phase == "ALL" else g[g.phase.eq(phase)]
            if g.empty:
                continue
            ev = g.index_id + g.event
            row = dict(phase=phase, group=name, n_stock_reviews=len(g), n_reviews=ev.nunique(),
                       mom20_target=g.mom20.mean(), mom20_control=g.ctrl_mom20.mean(),
                       mom60_target=g.mom60.mean(), mom60_control=g.ctrl_mom60.mean())
            for w in ("pre", "post", "total"):
                row[f"target_{w}"] = g[w].mean()
                row[f"control_{w}"] = g[f"ctrl_{w}"].mean()
                row[f"abnormal_{w}"], row[f"t_{w}"], *_ = cluster_mean(g[f"abn_{w}"], ev)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"3_matched_control_summary{tag}.csv", index=False, encoding="utf-8-sig")
    return out


def cross_section(p):
    d = p.assign(review=p.index_id + "_" + p.event, predicted=p.predicted.astype(int), added=p.added.astype(int),
                 m20=p.momentum20.clip(-.5, 1.5), m60=p.momentum60.clip(-.7, 3))
    d = d[d.lead.eq(80)]                       # one observation per stock and review (first entry date)
    rows = []
    specs = {"(a) 모멘텀만": "ret_total ~ m20 + m60 + log_cap + C(review)",
             "(b) 예측 + 모멘텀": "ret_total ~ predicted + m20 + m60 + log_cap + C(review)",
             "(c) 예측 × 편입 + 모멘텀": "ret_total ~ predicted + added + m20 + m60 + log_cap + C(review)"}
    for phase in ("IS", "OOS", "ALL"):
        g = d if phase == "ALL" else d[d.phase.eq(phase)]
        for name, f in specs.items():
            fit = smf.ols(f, g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.review)[0]})
            for term in [t for t in ("predicted", "added", "m20", "m60", "log_cap") if t in fit.params]:
                rows.append(dict(phase=phase, spec=name, term=term, coef=fit.params[term], t=fit.tvalues[term],
                                 p=fit.pvalues[term], n=int(fit.nobs), reviews=g.review.nunique()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "4_cross_section_regressions.csv", index=False, encoding="utf-8-sig")
    return out


def strategy_variants(m, p):
    """Event-level equal-weight returns of momentum-free variants (no liquidity cap; 50bp round trip)."""
    m = m.assign(review=m.index_id + "_" + m.event)
    ev = lambda df, col: df.groupby(["index_id", "event", "phase"])[col].mean()   # all leads pooled per review
    var = pd.DataFrame({
        "A_예측종목_롱": ev(m, "total") - COST_RT,
        "B_모멘텀매칭_대조군": ev(m, "ctrl_total") - COST_RT,
        "C_예측−대조군_스프레드": ev(m, "abn_total") - 2 * COST_RT,
        "D_예측종목_공표전_구간": ev(m, "pre") - COST_RT,
    })
    # E: buy every announced addition at the announcement close and sell at the rebalance close (no forecast)
    adds = p[p.added & p.lead.eq(80)]
    var["E_공표후_확정편입_롱"] = adds.groupby(["index_id", "event", "phase"]).ret_post.mean() - COST_RT
    # F: predicted stocks whose 20-day return is below the review median of predicted stocks
    low = m[m.mom20 <= m.groupby("case_id").mom20.transform("median")]
    var["F_예측종목_중_저모멘텀"] = ev(low, "total") - COST_RT
    var = var.reset_index()
    var.to_csv(OUT / "5_variant_event_returns.csv", index=False, encoding="utf-8-sig")
    rows = []
    for phase in ("IS", "OOS"):
        g = var[var.phase.eq(phase)]
        for c in var.columns[3:]:
            x = g[c].dropna()
            rows.append(dict(phase=phase, variant=c, reviews=len(x), mean=x.mean(), median=x.median(),
                             t=x.mean() / x.std(ddof=1) * np.sqrt(len(x)), win_rate=(x > 0).mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "5_variant_summary.csv", index=False, encoding="utf-8-sig")
    return out


def main():
    pd.set_option("display.width", 250)
    print(forecast_side().round(4).to_string(index=False))
    fac = factor_side()
    print(fac[["account", "phase", "model", "alpha_ann", "alpha_t", "b_MKT_RF", "b_MOM", "t_MOM", "r2"]].round(3).to_string(index=False))
    px = load_prices()
    p = stock_panel(px)
    p.to_parquet(OUT / "stock_review_panel.parquet")
    m = matched_controls(p)
    print(summarize_matched(m).round(4).T.to_string())
    # robustness: controls may include stocks that were actually added (no look-ahead in the control pool)
    m2 = matched_controls(p, exclude_added=False, tag="_controls_incl_added")
    print(summarize_matched(m2, tag="_controls_incl_added")[["phase", "group", "abnormal_pre", "t_pre", "abnormal_post", "t_post", "abnormal_total", "t_total"]].round(4).to_string(index=False))
    print(cross_section(p).round(4).to_string(index=False))
    print(strategy_variants(m, p).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
