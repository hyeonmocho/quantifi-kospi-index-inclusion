"""Re-select and replay the KOSPI200/KOSPI100 strategy with a fixed 2% risk-free rate.

Run from the ORIGINAL project root (C:\\chm26y\\quantifi\\개인프로젝트), e.g.

    python 02_code/modules/rf2_rerun_20261127.py --all

or step by step:  --backup  --select  --replay  --factor  --package  --notebook

What changes versus the CD91 run
  * Every Sharpe ratio (IS grid used for parameter selection, standalone/combined
    accounts, entry-count and cost sensitivities, holding-period variants) and the
    per-event interest benchmark use rf = 2% p.a. (ACT/365), not CD91.
  * The OOS Fama-French 3-factor regression uses RF = 1.02^(days/365) - 1 and
    MKT-RF = MKT - RF (same calendar-day convention as before).
  * Trend parameters are re-selected on IS with that Sharpe (same tie-break rule).
  * Entry-count rule (4 splits) and all execution rules are unchanged.
  * Adds combined-account OOS 1~3 entry runs and an 80bp round-trip cost run so the
    presentation's robustness slide can be refreshed from files.

No source file is edited: modules are loaded with small in-memory text patches.
Existing result folders are copied to *_cd91_backup_20261127 before anything is overwritten.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

RF = 0.02
MOD = Path(__file__).resolve().parent
ROOT = MOD.parents[1]
for p in (MOD, MOD / "index_engine_v8_revalidation_20261118"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "04_results/kospi_pair_optimized_trend_20261124"
RESEARCH = ROOT / "04_results/kospi_pair_trend_parameter_selection"
PACKAGE = ROOT / "최종"
NOTEBOOK = PACKAGE / "03_notebooks/KOSPI200_KOSPI100_전략_제출용.ipynb"
FACTOR_SOURCE = ROOT / "04_results/kospi_pair_full_oos_factor_20261123/factor_inputs.csv"
BACKUP_TAG = "_cd91_backup_20261127"
RF_LABEL = "무위험수익률 연 2%"


# --------------------------------------------------------------------------- fixed rf
def install_fixed_rf():
    """Make the order engine use a constant 2% rate, even if callers reassign cd91_rates."""
    from index_three_portfolio_20261117 import engine_selected_checkpoint as engine
    if getattr(engine, "_fixed_rf", None) == RF:
        return engine
    fixed = pd.Series(RF, index=pd.date_range("1999-01-01", "2027-12-31"))
    engine.cd91_rates = lambda: fixed

    class FixedRateModule(types.ModuleType):
        def __setattr__(self, name, value):
            if name == "cd91_rates":   # update_pair_submission / compare reassign CD_91 here
                return
            super().__setattr__(name, value)

    engine.__class__ = FixedRateModule
    engine._fixed_rf = RF
    return engine


def patched_module(name, file, replacements):
    """Load file as module `name` after exact text replacements (each must match once)."""
    text = (MOD / file).read_text(encoding="utf-8")
    for old, new in replacements:
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"{file}: expected one match, found {count}: {old[:80]!r}")
        text = text.replace(old, new)
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(MOD / file))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(MOD / file)
    sys.modules[name] = module
    exec(compile(text, str(MOD / file), "exec"), module.__dict__)
    return module


def load_pipeline():
    install_fixed_rf()
    if "update_pair_submission_20261122" not in sys.modules or not getattr(
            sys.modules["update_pair_submission_20261122"], "_rf2", False):
        accounts = patched_module("update_pair_submission_20261122", "update_pair_submission_20261122.py", [
            ("            for cost in [40,50,60]:", "            for cost in [40,50,60,80]:"),
            ("    pd.concat(comparisons).to_csv(OUT/'standalone_splits.csv',index=False)",
             "    combined_splits=[]\n"
             "    for n in (1,2,3,4):\n"
             "        m=simulate(list(policy.IDS),'OOS','2023-01-01','2026-11-20',n)\n"
             "        combined_splits.append(m[m.index_id.eq('COMBINED')].assign(phase='OOS',n_splits=n))\n"
             "    pd.concat(combined_splits).to_csv(OUT/'combined_splits_oos.csv',index=False)\n"
             "    pd.concat(comparisons).to_csv(OUT/'standalone_splits.csv',index=False)"),
        ])
        accounts._rf2 = True
    compare = patched_module("compare_kospi_trend_parameters", "compare_kospi_trend_parameters.py", [
        # Old benchmarks were computed with CD91; compare everything except Sharpe.
        ("np.testing.assert_allclose(list(memo[key].values()), benchmark[METRICS].astype(float), rtol=1e-10, atol=.01)",
         "np.testing.assert_allclose([memo[key][k] for k in METRICS if k != 'sharpe'], "
         "benchmark[[k for k in METRICS if k != 'sharpe']].astype(float), rtol=1e-10, atol=.01)"),
        ("np.testing.assert_allclose(summary[METRICS].astype(float), benchmark[METRICS].astype(float),",
         "np.testing.assert_allclose(summary[[k for k in METRICS if k != 'sharpe']].astype(float), "
         "benchmark[[k for k in METRICS if k != 'sharpe']].astype(float),"),
        ('"criterion": "standalone IS CD91-adjusted daily Sharpe; MDD then distance to baseline break ties",',
         '"criterion": "standalone IS daily Sharpe with fixed 2% risk-free rate (ACT/365); MDD then distance to baseline break ties",'),
    ])
    publish = patched_module("publish_kospi_trend_optimization", "publish_kospi_trend_optimization.py", [
        ('PARAMS = {"KOSPI200": (0.25, 0.2), "KOSPI100": (1.0, np.inf)}',
         'PARAMS = {k: (float(v[0]), np.inf if v[1] == "unbounded" else float(v[1])) for k, v in '
         'json.loads((ROOT / "04_results/kospi_pair_trend_parameter_selection/IS_selection.json").read_text())["parameters"].items()}'),
        ('    assert locked == {"KOSPI200": [0.25, 0.2], "KOSPI100": [1.0, "unbounded"]}',
         '    assert {k: tuple(PARAMS[k]) for k in PARAMS} == {k: (float(v[0]), np.inf if v[1] == "unbounded" else float(v[1])) for k, v in locked.items()}'),
        ('parameter_selection="Standalone IS CD91-adjusted Sharpe, applied unchanged to OOS; four entries fixed")',
         'parameter_selection="Standalone IS Sharpe with fixed 2% risk-free rate, applied unchanged to OOS; four entries fixed",\n'
         '                    risk_free="fixed 2% p.a., ACT/365 (Sharpe); (1.02)^(days/365)-1 (factor regression)")'),
    ])
    return compare, publish


# --------------------------------------------------------------------------- steps
def backup():
    for folder in (OUT, RESEARCH, PACKAGE / "04_results" / OUT.name):
        dest = folder.with_name(folder.name + BACKUP_TAG)
        if folder.exists() and not dest.exists():
            shutil.copytree(folder, dest)
            print("backup", dest, flush=True)
    for f in (NOTEBOOK, PACKAGE / "README_제출안내.md", PACKAGE / "포트폴리오_일별수익률.csv"):
        dest = f.with_name(f.stem + BACKUP_TAG + f.suffix)
        if f.exists() and not dest.exists():
            shutil.copy2(f, dest)
            print("backup", dest, flush=True)


def select():
    compare, _ = load_pipeline()
    compare.main()
    picked = json.loads((RESEARCH / "IS_selection.json").read_text())
    print("IS selection with rf=2%:", picked["parameters"], flush=True)


def replay():
    _, publish = load_pipeline()
    publish.replay()
    m = pd.read_csv(OUT / "metrics.csv")
    print(m[["index_id", "phase", "total_return", "cagr", "volatility", "sharpe", "mdd"]].to_string(index=False))


def factor():
    """OOS 3-factor inputs with RF fixed at 2% and plain-OLS / HAC(20) fits for all accounts."""
    import statsmodels.api as sm
    f = pd.read_csv(FACTOR_SOURCE, parse_dates=["date"])
    f["RF"] = (1 + RF) ** (f.calendar_days / 365) - 1
    f["MKT_RF"] = f.MKT - f.RF
    f.to_csv(OUT / "factor_inputs_rf2.csv", index=False, encoding="utf-8-sig")
    rows, ols_rows = [], []
    names = {"KOSPI200": "KOSPI200 단독", "KOSPI100": "KOSPI100 단독", "COMBINED": "두 전략 통합"}
    for idx, label in names.items():
        key = "OOS" if idx == "COMBINED" else f"{idx}_OOS"
        d = pd.read_parquet(OUT / f"{key}_daily.parquet").query("index_id == @idx").sort_values("date")
        d = d.merge(f[["date", "RF", "MKT_RF", "SMB", "HML"]], on="date", how="left", validate="one_to_one")
        assert len(d) == 948 and d[["RF", "MKT_RF", "SMB", "HML"]].notna().all().all()
        if idx == "COMBINED":
            d[["date", "RF", "MKT_RF", "SMB", "HML"]].to_csv(OUT / "oos_ff3_factor_inputs.csv", index=False, encoding="utf-8-sig")
        y = d.return_daily - d.RF
        x = sm.add_constant(d[["MKT_RF", "SMB", "HML"]], has_constant="add")
        for cov, kw in (("OLS", {}), ("HAC20", dict(cov_type="HAC", cov_kwds={"maxlags": 20}, use_t=True))):
            fit = sm.OLS(y, x, missing="raise").fit(**kw)
            ci = fit.conf_int()
            for term in fit.params.index:
                scale = 252 if term == "const" else 1
                ols_rows.append(dict(전략=label, 표준오차=cov, 항목=term, 계수=fit.params[term] * scale,
                                     t값=fit.tvalues[term], p값=fit.pvalues[term],
                                     **{"95% 하한": ci.loc[term, 0] * scale, "95% 상한": ci.loc[term, 1] * scale},
                                     결정계수=fit.rsquared))
            if cov == "HAC20":
                rows.append({"전략": label, "시작일": str(d.date.min().date()), "종료일": str(d.date.max().date()),
                             "거래일 수": len(d), "연율 알파": fit.params["const"] * 252, "t값": fit.tvalues["const"],
                             "p값": fit.pvalues["const"], "95% 하한": ci.loc["const", 0] * 252,
                             "95% 상한": ci.loc["const", 1] * 252})
    pd.DataFrame(rows).to_csv(OUT / "oos_ff3_robustness.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ols_rows).to_csv(OUT / "oos_ff3_regression_rf2.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(ols_rows).query("표준오차 == 'OLS'").round(4).to_string(index=False), flush=True)


def daily_returns_csv():
    """최종/포트폴리오_일별수익률.csv: daily return and NAV of the three accounts, IS and OOS."""
    frames = []
    specs = {"KOSPI200단독": ("KOSPI200", 1e10), "KOSPI100단독": ("KOSPI100", 1e10), "통합계좌": ("COMBINED", 2e10)}
    for label, (idx, budget) in specs.items():
        for phase in ("IS", "OOS"):
            file = OUT / (f"{phase}_daily.parquet" if idx == "COMBINED" else f"{idx}_{phase}_daily.parquet")
            d = pd.read_parquet(file).query("index_id == @idx").sort_values("date")
            frames.append(pd.DataFrame({"날짜": d.date, "구간": phase, "포트폴리오": label,
                                        "일수익률": d.return_daily.to_numpy(), "NAV": (d.equity / budget).to_numpy()}))
    long = pd.concat(frames)
    wide = long.pivot_table(index=["날짜", "구간"], columns="포트폴리오", values=["일수익률", "NAV"]).sort_index()
    wide.columns = [f"{p}_{v}" for v, p in wide.columns]
    wide = wide[[f"{p}_{v}" for p in specs for v in ("일수익률", "NAV")]].reset_index()
    wide["날짜"] = wide.날짜.dt.strftime("%Y-%m-%d")
    wide.to_csv(PACKAGE / "포트폴리오_일별수익률.csv", index=False, encoding="utf-8-sig", float_format="%.10f")
    print("daily returns", wide.shape, flush=True)


def package():
    import package_pair_update_20261122 as pkg
    pkg.OUT = OUT
    pkg.DEST = PACKAGE / "04_results" / OUT.name
    pkg.FNGUIDE_MARKET = True
    pkg.export(verify_previous_snapshot=False)
    daily_returns_csv()


# --------------------------------------------------------------------------- notebook
def fmt_limit(v):
    return "한도 없음" if not np.isfinite(v) else f"±{v:g}"


def notebook():
    import nbformat
    from nbclient import NotebookClient
    import statsmodels.api as sm

    sel = json.loads((OUT / "IS_selection.json").read_text())["parameters"]
    params = {k: (float(v[0]), np.inf if v[1] == "unbounded" else float(v[1])) for k, v in sel.items()}
    (a200, l200), (a100, l100) = params["KOSPI200"], params["KOSPI100"]
    alpha_txt = lambda a: "¼" if a == .25 else f"{a:g}"
    grid = pd.read_csv(OUT / "IS_grid.csv")
    pick = lambda idx, a, l: grid.query("index_id == @idx and alpha == @a and limit == @l").iloc[0]
    k100_new = pick("KOSPI100", a100, l100)
    k100_old = pick("KOSPI100", 0.25, 0.4)
    metrics = pd.read_csv(OUT / "metrics.csv").query("phase == 'OOS'").set_index("index_id")

    factors = pd.read_csv(OUT / "oos_ff3_factor_inputs.csv", parse_dates=["date"]).set_index("date")
    oos = pd.read_parquet(OUT / "OOS_daily.parquet").query("index_id == 'COMBINED'").set_index("date")
    s = oos[["return_daily"]].join(factors, how="inner")
    fit = sm.OLS(s.return_daily - s.RF, sm.add_constant(s[["MKT_RF", "SMB", "HML"]])).fit()
    ci = fit.conf_int()

    book = nbformat.read(NOTEBOOK, 4)
    def sub(old, new, required=True):
        hits = [c for c in book.cells if old in c.source]
        if required and len(hits) != 1:
            raise RuntimeError(f"notebook: expected one cell containing {old[:60]!r}, found {len(hits)}")
        for c in hits:
            c.source = c.source.replace(old, new)

    k100_formula = ("$\\alpha=1.0$과 $g=g_0$" if a100 == 1 and not np.isfinite(l100) else
                    f"$\\alpha={a100:g}$와 " + ("$g=g_0$" if not np.isfinite(l100) else
                                               f"$g=\\operatorname{{clip}}(g_0,-{l100:g},{l100:g})$"))
    sub("인샘플 샤프로 고른 시총 추세보정 값은 코스피200 ¼·±0.2, 코스피100 1.0·한도 없음입니다.",
        f"인샘플 샤프({RF_LABEL} 차감)로 고른 시총 추세보정 값은 코스피200 {alpha_txt(a200)}·{fmt_limit(l200)}, "
        f"코스피100 {alpha_txt(a100)}·{fmt_limit(l100)}입니다.")
    sub("KOSPI100은 $\\alpha=1.0$과 $g=g_0$를 사용합니다.", f"KOSPI100은 {k100_formula}를 사용합니다.")
    sub("지수당 26개 조합 중 CD91 차감 샤프로 값을 고른 뒤", f"지수당 26개 조합 중 {RF_LABEL}를 차감한 샤프로 값을 고른 뒤")
    sub("코스피100 2006~2022년 단독 IS는 기존 샤프 0.4383에서 0.4507로 올랐습니다.",
        f"코스피100 2006~2022년 단독 IS 샤프({RF_LABEL} 기준)는 기본값 α=0.25·±0.4의 {k100_old.sharpe:.4f}에서 "
        f"선택값 {alpha_txt(a100)}·{fmt_limit(l100)}의 {k100_new.sharpe:.4f}입니다. "
        "CD91을 차감하던 이전 기준에서는 1.0·한도 없음이 선택됐습니다.")
    # OOS account table in the markdown cell
    cell = next(c for c in book.cells if c.cell_type == "markdown" and "| OOS · 2023-01-02~2026-11-20 |" in c.source)
    first = cell.source.index("| OOS")
    last = cell.source.index("\n\n과거", first)
    table = ["| OOS · 2023-01-02~2026-11-20 | KOSPI200 계정 | KOSPI100 계정 | 통합계좌 |", "|---|---:|---:|---:|"]
    for title, key, scale, f in [("종료 자산(억원)", "ending_equity_krw", 1e8, ".2f"), ("순이익(억원)", "profit_krw", 1e8, ".2f"),
                                 ("누적 순수익률", "total_return", 1, ".2%"), ("CAGR", "cagr", 1, ".2%"),
                                 ("연율 변동성", "volatility", 1, ".2%"), ("샤프(rf 2%)", "sharpe", 1, ".3f"), ("MDD", "mdd", 1, ".2%")]:
        table.append("| " + title + " | " + " | ".join(format(metrics.at[i, key] / scale, f)
                                                        for i in ("KOSPI200", "KOSPI100", "COMBINED")) + " |")
    cell.source = cell.source[:first] + "\n".join(table) + cell.source[last:]
    # grid cell: selected parameters from file instead of hard-coded values
    sub("grid['선택'] = ((grid.index_id.eq('KOSPI200') & grid.alpha.eq(.25) & grid.limit.eq(.2)) |\n"
        "              (grid.index_id.eq('KOSPI100') & grid.alpha.eq(1) & grid.limit.eq(float('inf'))))",
        "import json\nsel = {k: (v[0], float('inf') if v[1] == 'unbounded' else v[1]) for k, v in "
        "json.loads((OUT/'IS_selection.json').read_text())['parameters'].items()}\n"
        "grid['선택'] = [(r.alpha, r.limit) == sel[r.index_id] for r in grid.itertuples()]")
    sub("샤프 기본값은 전체 계좌 일별 수익률에서 CD 91일물 수익률을 뺀 뒤 연율화한 값입니다.",
        f"샤프 기본값은 전체 계좌 일별 수익률에서 {RF_LABEL}(경과일/365 환산)를 뺀 뒤 연율화한 값입니다.")
    sub("보유일 기준은 직전 종가에 주식이 있으면 계좌 전체에 CD 이자를 적용합니다.",
        f"보유일 기준은 직전 종가에 주식이 있으면 계좌 전체에 {RF_LABEL} 이자를 적용합니다. 열 이름의 _cd는 이전 파일 형식을 유지한 것입니다.")
    sub("실제 청산 종가까지의 CD 이자를 계산했습니다. 회차 초과수익률은 (비용 차감 순손익 − CD 이자) ÷ 매수 원가입니다.",
        f"실제 청산 종가까지의 {RF_LABEL} 이자를 계산했습니다. 회차 초과수익률은 (비용 차감 순손익 − 무위험 이자) ÷ 매수 원가입니다.")
    sub("무위험수익률은 CD91을 수익률 관측 기간에 맞게 환산해 사용했습니다.",
        "무위험수익률은 연 2%로 고정하고 수익률 관측 기간의 경과일수에 맞게 (1.02)^(일수/365)−1로 환산했습니다. 시장 팩터도 같은 무위험수익률을 차감했습니다.")
    sub("CD91(CD_91.csv 및 기존 CD91_일별.csv)", "무위험수익률 연 2% 고정")
    sig = lambda p: "유의" if p < .05 else "유의하지 않음"
    cell = next(c for c in book.cells if c.source.startswith("### 회귀 결과 해석"))
    cell.source = (
        "### 회귀 결과 해석\n\n"
        f"OOS 통합계좌의 연율 알파는 **{fit.params['const']*252:+.4f}**이며, 양측 **p={fit.pvalues['const']:.4f}**, "
        f"95% 신뢰구간은 **{ci.loc['const',0]*252:+.4f}~{ci.loc['const',1]*252:+.4f}**입니다. "
        + ("5% 기준에서 알파가 0과 다르다는 통계적 근거가 있습니다." if fit.pvalues['const'] < .05 else
           "5% 기준에서는 알파가 0과 다르다는 통계적 근거가 부족합니다.") + "\n\n"
        f"시장 초과수익률(MKT) 계수 **{fit.params['MKT_RF']:+.4f}**는 다른 팩터가 같을 때 시장 초과수익률이 1%p 높은 날 "
        f"계좌 초과수익률이 평균적으로 약 {fit.params['MKT_RF']:.2f}%p 높게 관측됐다는 뜻입니다. "
        f"5% 기준으로 시장 {sig(fit.pvalues['MKT_RF'])}, 규모(SMB) {sig(fit.pvalues['SMB'])}, 가치(HML) {sig(fit.pvalues['HML'])}입니다. "
        f"회귀의 결정계수는 **{fit.rsquared:.2%}**입니다. 무위험수익률은 연 2%로 고정했습니다.")
    # show the combined-account entry and cost sensitivity next to the standalone tables
    cell = next(c for c in book.cells if c.cell_type == "code" and "for phase in ('IS','OOS'):\n    show(perf[perf.phase.eq(phase)]" in c.source)
    if "combined_splits_oos.csv" not in cell.source:
        cell.source += "\nshow(pd.read_csv(OUT/'combined_splits_oos.csv')[['index_id','phase','n_splits','total_return','cagr','volatility','sharpe','mdd']])"
    NotebookClient(book, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.validate(book)
    nbformat.write(book, NOTEBOOK)
    readme = PACKAGE / "README_제출안내.md"
    text = readme.read_text(encoding="utf-8")
    text = text.replace("주전략은 인샘플 CD91 차감 샤프 기준으로 선택한 코스피200 ¼·±0.2, 코스피100 1.0·한도 없음입니다.",
                        f"주전략은 인샘플 샤프({RF_LABEL} 차감) 기준으로 선택한 코스피200 {alpha_txt(a200)}·{fmt_limit(l200)}, "
                        f"코스피100 {alpha_txt(a100)}·{fmt_limit(l100)}입니다.")
    if RF_LABEL not in text:
        text += f"\n샤프·회차 초과수익·OOS 3팩터 회귀의 무위험수익률은 연 2%로 고정했습니다(2026-11-27 재실행).\n"
    readme.write_text(text, encoding="utf-8")
    print("notebook executed and saved", NOTEBOOK, flush=True)


def summary():
    rows = {"metrics": pd.read_csv(OUT / "metrics.csv"),
            "standalone_splits": pd.read_csv(OUT / "standalone_splits.csv"),
            "combined_splits_oos": pd.read_csv(OUT / "combined_splits_oos.csv"),
            "cost_sensitivity_oos": pd.read_csv(OUT / "cost_sensitivity_oos.csv")}
    for k, v in rows.items():
        cols = [c for c in ["index_id", "phase", "n_splits", "roundtrip_bp", "total_return", "cagr", "volatility", "sharpe", "mdd"] if c in v]
        print("==", k); print(v[cols].to_string(index=False))


def manifest():
    import hashlib
    rows = []
    for p in sorted(PACKAGE.rglob("*")):
        if p.is_file() and p.name != "파일목록_SHA256.csv" and not p.name.startswith("~$") and "__pycache__" not in p.parts:
            with p.open("rb") as f:
                rows.append({"file": str(p.relative_to(PACKAGE)), "bytes": p.stat().st_size,
                             "sha256": hashlib.file_digest(f, "sha256").hexdigest()})
    pd.DataFrame(rows).to_csv(PACKAGE / "파일목록_SHA256.csv", index=False, encoding="utf-8-sig")
    print("manifest", len(rows), flush=True)


STEPS = {"--backup": backup, "--select": select, "--replay": replay, "--factor": factor,
         "--package": package, "--notebook": notebook, "--manifest": manifest, "--summary": summary}

if __name__ == "__main__":
    args = sys.argv[1:] or ["--all"]
    order = list(STEPS) if "--all" in args else [a for a in STEPS if a in args]
    for step in order:
        print(f"\n######## {step}", flush=True)
        STEPS[step]()
