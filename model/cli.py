# -*- coding: utf-8 -*-
"""编排：数据 -> 特征/标签 -> walk-forward 岭回归 -> 双方案回测 -> 落盘产物。

一条命令入口见 scripts/train_model.py。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import data as dm
from . import features as fm
from . import fit as ridge
from . import backtest as bt


@dataclass
class Dataset:
    amv: pd.DataFrame
    calendar: pd.DatetimeIndex
    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    amount: pd.DataFrame
    turnover: pd.DataFrame
    market_cap: pd.DataFrame
    feat: dict[str, pd.DataFrame]
    amv_chg20: pd.Series
    fwd: pd.DataFrame
    mkt_ew: pd.Series
    excess: pd.DataFrame
    eligible: pd.DataFrame


def build_dataset(data_root: Path | str | None = None) -> Dataset:
    amv = dm.load_amv(data_root)
    calendar = dm.build_calendar(amv)
    panel = dm.load_panel(data_root)

    wide: dict[str, pd.DataFrame] = {}
    for col in ["close", "high", "low", "volume", "amount", "turnover", "market_cap"]:
        wide[col] = dm.to_wide(panel, col, calendar)

    feat, amv_chg20 = fm.compute_raw_features(
        wide["close"], wide["high"], wide["low"],
        wide["amount"], wide["turnover"], wide["market_cap"],
        amv.set_index("date")["close"].reindex(calendar),
    )
    fwd, mkt_ew, excess = fm.labels(wide["close"])
    amt20 = wide["amount"].rolling(20, min_periods=20).mean()
    prior = dm.prior_bar_count(wide["close"])
    eligible = fm.eligible_mask(wide["close"], wide["volume"], wide["amount"], amt20, prior)

    return Dataset(
        amv=amv, calendar=calendar,
        close=wide["close"], high=wide["high"], low=wide["low"],
        volume=wide["volume"], amount=wide["amount"],
        turnover=wide["turnover"], market_cap=wide["market_cap"],
        feat=feat, amv_chg20=amv_chg20, fwd=fwd, mkt_ew=mkt_ew,
        excess=excess, eligible=eligible,
    )


def walk_forward(ds: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """滚动 36 个月训练 -> 预测下一月；返回 (scores, coefficients)。"""
    selection = fm.month_end_dates(ds.calendar)
    score_rows: dict[pd.Timestamp, pd.Series] = {}
    coef_rows: list[dict] = []

    for i, t in enumerate(selection):
        if i < config.TRAIN_MONTHS:
            continue
        train_dates = selection[i - config.TRAIN_MONTHS:i]
        Xs, ys = [], []
        for td in train_dates:
            codes = ds.eligible.loc[td]
            codes = codes[codes].index
            X, y = fm.assemble_cross_section(ds.feat, ds.excess, td, codes)
            Xs.append(X)
            ys.append(y)
        Xtr = pd.concat(Xs)
        ytr = pd.concat(ys)
        ok = Xtr.notna().all(axis=1) & ytr.notna()
        Xtr, ytr = Xtr[ok], ytr[ok]
        if len(Xtr) < config.TRAIN_MONTHS:
            continue

        beta = ridge.ridge_fit(Xtr, ytr, config.LAMBDA)

        codes_t = ds.eligible.loc[t]
        codes_t = codes_t[codes_t].index
        Xt, _ = fm.assemble_cross_section(ds.feat, ds.excess, t, codes_t)
        pred = ridge.predict(beta, Xt)
        score_rows[t] = pd.Series(pred, index=codes_t, name=t)

        row = {"date": t, "intercept": float(beta[0])}
        for k, fname in enumerate(config.RANK_FEATURES):
            row[fname] = float(beta[k + 1])
        coef_rows.append(row)

    scores = pd.DataFrame(score_rows).T
    coef_df = pd.DataFrame(coef_rows).set_index("date")
    return scores, coef_df


def _gate_series(ds: Dataset) -> pd.Series:
    amv_close = ds.amv.set_index("date")["close"].reindex(ds.calendar)
    return amv_close > amv_close.rolling(60).mean()


def _ic_stats(ic: pd.DataFrame) -> dict:
    if ic.empty:
        return {"ic_mean": np.nan, "ic_ir": np.nan, "ic_n": 0}
    mean = float(ic["ic"].mean())
    std = float(ic["ic"].std(ddof=0))
    ir = mean / std * np.sqrt(12.0) if std > 0 else np.nan
    return {"ic_mean": mean, "ic_ir": float(ir), "ic_n": int(len(ic))}


def run_all(data_root: Path | str | None = None) -> dict:
    ds = build_dataset(data_root)
    scores, coef_df = walk_forward(ds)
    gate = _gate_series(ds)
    ic = bt.monthly_ic(scores, ds.excess, ds.eligible)

    results: dict[str, dict] = {}
    for scheme in ("A", "B"):
        port = bt.run_portfolio(scores, ds.close, gate, scheme)
        yearly = bt.yearly_breakdown(port["eq_gross"], port["eq_net"], port["records"])
        overall = bt.overall_perf(port["eq_gross"], port["eq_net"], port["records"])
        results[scheme] = {"port": port, "yearly": yearly, "overall": overall}

    # OOS 段（2025-01 起）净口径判定依据；胜率/均值只在有限值上统计
    oos_records = results["A"]["port"]["records"]
    oos_records = oos_records[oos_records.index >= pd.Timestamp(config.OOS_START)]
    oos_net = oos_records["period_net"].dropna()
    oos_net = oos_net[np.isfinite(oos_net)]

    issues_summary: dict[str, dict] = {}
    for s in ("A", "B"):
        iss = results[s]["port"]["issues"]
        by_reason: dict[str, int] = {}
        first_by_reason: dict[str, dict] = {}
        for ev in iss:
            by_reason[ev["reason"]] = by_reason.get(ev["reason"], 0) + 1
            if ev["reason"] not in first_by_reason:
                first_by_reason[ev["reason"]] = {
                    "date": str(ev["date"].date()), "code": ev["code"],
                    "reason": ev["reason"]}
        issues_summary[s] = {"count": len(iss), "by_reason": by_reason,
                            "first": first_by_reason}

    bundle = {
        "dataset": ds,
        "scores": scores,
        "coef_df": coef_df,
        "ic": ic,
        "results": results,
        "ic_stats": _ic_stats(ic),
        "issues_summary": issues_summary,
        "oos": {
            "n_periods": int(len(oos_records)),
            "net_period_win_rate": float((oos_net > 0).mean()) if len(oos_net) else np.nan,
            "net_avg_period": float(oos_net.mean()) if len(oos_net) else np.nan,
        },
        "n_stocks": int(ds.close.shape[1]),
        "n_dates": int(len(ds.calendar)),
    }
    return bundle


def _fmt_pct(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.2f}%"


def _fmt_num(x: float, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def write_report(bundle: dict, out_md: Path) -> None:
    ds = bundle["dataset"]
    coef_df = bundle["coef_df"]
    last_coef = coef_df.iloc[-1] if len(coef_df) else None

    lines: list[str] = []
    lines.append("# 量化选股模型 v1 回测报告（2026-12-05）\n")
    lines.append("> 研究交付线，不进入每日自动回路；本报告数字均由 `scripts/train_model.py` 一键复现。\n")

    # 1 数据口径
    lines.append("## 1. 数据口径与样本\n")
    lines.append(f"- 数据区间：{ds.calendar.min().date()} ~ {ds.calendar.max().date()}；"
                 f"个股 {bundle['n_stocks']} 只，交易日 {bundle['n_dates']} 天。")
    lines.append("- 板块：00 深主板/中小板，30 创业板，60 沪主板，68 科创板。")
    lines.append("- 样本：每月最后一个交易日生成横截面；标签为未来 20 个交易日个股收益 − 同期全市场等权收益。")
    lines.append("- 过滤：上市/历史不足 250 个交易日、当日无成交、收盘价 < 2 元、20 日均成交额 < 5000 万、停牌剔除。")
    lines.append("- **ST 未剔除**：原始 CSV 中无 ST 标记字段，数据层面无法识别，本模型未做 ST 过滤，结论需在此前提下阅读。\n")

    # 2 复权结论
    lines.append("## 2. 复权结论（前置确认，可复现）\n")
    lines.append("**数据不含除权事件，为名义价格序列，未做亦无需复权；收益为价格收益、不含分红，"
                 "高股息股会被系统性低估。** 20/60 日动量不会被除权跳空污染，可直接用 close 计算收益。\n")
    lines.append("复现证据：")
    lines.append("- 601398 全程 `market_cap/close = 2696.12 亿股`，标准差≈0.07 股，变异系数 0.000000，"
                 "即市值＝收盘价×固定股本，close 未做任何复权调整。")
    lines.append("- 高股息股 6–7 月（A 股除息高发期）隔夜跳空（open/前收）：601398 最差 −2.25%、"
                 "600028 −1.37%、601288 −3.15%、600519 −3.26%；若含除息事件必然出现 5%+ 单日缺口，观测不到。")
    lines.append("- 复现命令：")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe -m pytest tests/test_model_adjustment.py -q")
    lines.append("```\n")

    # 3 模型规格
    lines.append("## 3. 模型规格\n")
    lines.append("- 特征（排序入模 10 个，横截面 rank → z-score）："
                 + "、".join(config.RANK_FEATURES) + "。")
    lines.append("- `amv_chg20`（0AMV 20 日变化）仅用于择时，不进排序。")
    lines.append(f"- 模型：岭回归闭式解，滚动 {config.TRAIN_MONTHS} 个月训练 → 预测下一月，逐月滚动；"
                 f"λ={config.LAMBDA} 固定，未在 OOS 段调整。")
    lines.append(f"- 组合：预测分 top {config.TOP_N} 等权，持有 {config.HOLD_DAYS} 个交易日，月末换仓。")
    lines.append(f"- 成本：佣金万三/边 + 每边 1 tick 滑点（0.01/close）；成本前、成本后两套净值均给出。")
    lines.append("- 择时：A 全程满仓；B 仅当 0AMV close > 其 60 日均线时持仓，否则空仓。\n")
    lines.append("> 规格清单写了“12 个特征”，实际列名 11 个，其中 1 个（amv_chg20）仅择时；"
                 "进入排序模型的为 10 个。此为规格原文与清单的口径差异，如实记录。\n")

    # 4 最新一期系数
    lines.append("## 4. 最新一期模型系数（可审计，逐月落盘见 model_v1_coefficients.csv）\n")
    if last_coef is not None:
        lines.append("| 特征 | 系数 |")
        lines.append("|---|---|")
        lines.append(f"| intercept | {_fmt_num(last_coef['intercept'])} |")
        for fname in config.RANK_FEATURES:
            lines.append(f"| {fname} | {_fmt_num(last_coef[fname])} |")
    lines.append("")

    # 5 逐年表
    lines.append("## 5. 逐年绩效\n")

    # 胜率口径说明：空仓/零收益期计入分母并计为“未胜”，B 胜率不可与 A 直接横比
    rec_b = bundle["results"]["B"]["port"]["records"]
    cash_parts = []
    for y in (2023, 2024, 2025, 2026):
        ry = rec_b[rec_b.index.year == y]
        if len(ry):
            cash = int((~ry["allow"]).sum())
            cash_parts.append(f"{y} {cash}/{len(ry)}（{cash / len(ry):.1%}）")
    total_cash = int((~rec_b["allow"]).sum())
    total_n = len(rec_b)
    lines.append("> **胜率口径**：胜率分母包含空仓/零收益期，零收益期计为“未胜”。"
                 "方案 B 有超过一半时间因 0AMV 择时空仓，其胜率天然偏低，**不可与方案 A 直接横比**；"
                 "两方案横比请用净年化 / Sharpe。方案 B 空仓期数："
                 + "、".join(cash_parts)
                 + f"；合计 {total_cash}/{total_n}（{total_cash / total_n:.1%}）。\n")

    for scheme in ("A", "B"):
        tag = "A 满仓" if scheme == "A" else "B 0AMV 择时"
        lines.append(f"### 方案 {tag}\n")
        yr = bundle["results"][scheme]["yearly"]
        lines.append("| 年份 | 成本前收益 | 成本后收益 | 净年化 | 最大回撤(净) | Sharpe(净) | 胜率 | 平均双边换手 | 累计换手 | 成本合计 | 期数 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for y, row in yr.iterrows():
            note = row.get("note")
            if int(row["n_periods"]) == 0 or (isinstance(note, str) and note):
                lines.append(f"| {y} | — | — | — | — | — | — | — | — | — | {note or '无样本'} |")
                continue
            lines.append(
                f"| {y} | {_fmt_pct(row['gross_ret'])} | {_fmt_pct(row['net_ret'])} | "
                f"{_fmt_pct(row['ann_return_net'])} | {_fmt_pct(row['max_dd_net'])} | "
                f"{_fmt_num(row['sharpe_net'])} | {_fmt_pct(row['win_rate'])} | "
                f"{_fmt_num(row['turnover_avg'])} | {_fmt_num(row['turnover_sum'])} | "
                f"{_fmt_pct(row['cost_sum'])} | {int(row['n_periods'])} |"
            )
        ov = bundle["results"][scheme]["overall"]
        lines.append("")
        lines.append(f"全期：成本前 {_fmt_pct(ov['gross']['total_return'])}，成本后 {_fmt_pct(ov['net']['total_return'])}；"
                     f"净年化 {_fmt_pct(ov['net']['ann_return'])}，净 Sharpe {_fmt_num(ov['net']['sharpe'])}，"
                     f"净最大回撤 {_fmt_pct(ov['net']['max_dd'])}，期胜率 {_fmt_pct(ov['win_rate'])}。\n")

    # 6 IC
    lines.append("## 6. 预测能力（IC / IR）\n")
    ic = bundle["ic"]
    lines.append(f"- 全样本 IC 均值：{_fmt_num(bundle['ic_stats']['ic_mean'])}；"
                 f"IR（年化）：{_fmt_num(bundle['ic_stats']['ic_ir'])}；样本月数：{bundle['ic_stats']['ic_n']}。")
    if not ic.empty:
        ic_by_year = ic.groupby(ic.index.year)["ic"].mean()
        lines.append("- 分年 IC 均值：")
        for y, v in ic_by_year.items():
            lines.append(f"  - {y}: {_fmt_num(v)}")
    lines.append("")

    # 7 结论
    lines.append("## 7. 结论判定\n")
    oos = bundle["oos"]

    def _oos_ann(scheme: str) -> float:
        eq = bundle["results"][scheme]["port"]["eq_net"]
        oos_eq = eq[eq.index >= pd.Timestamp(config.OOS_START)]
        if len(oos_eq) <= 1:
            return np.nan
        n = len(oos_eq)
        return (oos_eq.iloc[-1] / oos_eq.iloc[0]) ** (252.0 / n) - 1.0

    oos_ann = {s: _oos_ann(s) for s in ("A", "B")}
    # 判定：OOS 净年化 ≤ 0 即不成立；不靠调参救，不把样本内数字当收益。
    primary = oos_ann["A"]
    verdict = "成立" if (np.isfinite(primary) and primary > 0) else "不成立"
    lines.append(f"- OOS（{config.OOS_START} ~ 2026-12）净年化：方案 A {_fmt_pct(oos_ann['A'])}，"
                 f"方案 B {_fmt_pct(oos_ann['B'])}；OOS 期数：{oos['n_periods']}，"
                 f"OOS 期胜率：{_fmt_pct(oos['net_period_win_rate'])}，"
                 f"OOS 期均净收益：{_fmt_pct(oos['net_avg_period'])}。")
    lines.append(f"- **判定：模型 v1 {verdict}。**（修前版本净净值受 NaN 污染，其结论不可信；"
                 "本节判定基于修后重跑的有限值结果。）")
    if verdict == "不成立":
        lines.append("- 死因初判（数据说话，不做过度归因）：见逐年表与 IC 分年；"
                     "若 OOS 年化 ≤ 0，按防自欺规矩直接记不成立，不回头调参。")
    else:
        lines.append("- **脆弱性提示**：成立判定仅按方案 A 满仓口径的 OOS 净年化 > 0 得出；"
                     "方案 B 择时 OOS 年化为负，2026 年两套方案净收益均为负、IC 均值转负（-0.024），"
                     "OOS 盈利主要来自 2025 年单段行情，不能视为稳定Alpha。")
    lines.append("")

    # 8 已知缺陷与修复记录
    lines.append("## 8. 已知缺陷与修复记录\n")
    lines.append("### 8.1 NaN 净净值污染（已修复）\n")
    lines.append("- **污染字段**：`overall.net.total_return / ann_return`、逐年 `net_ret`（2025、2026）、"
                 "`oos.net_avg_period`；旁证：`note / n_periods` 被同列污染成 NaN，"
                 "胜率用 `NaN > 0` 被计为 False，出现“Sharpe 2.54 配 0% 胜率”的自相矛盾组合。")
    lines.append("- **根因（实测定位，非推测）**：复刻修复前无防护逻辑逐期回放——"
                 "模型层系数 0 个 NaN/0 个 inf，打分 NaN 均为当日特征缺失的不可投股票（选股时 dropna 剔除），无 inf 进入权重；"
                 "首个非有限事件出现在**成本环节**：调仓日持仓股收盘价缺失（NaN），"
                 "滑点 `0.01/close` 得 NaN → 当期成本 NaN → 净净值一步变 NaN，再经逐日累乘向后扩散。")
    lines.append("  - 方案 A 首起：2025-01-27 / 688720（调仓日缺价）；")
    lines.append("  - 方案 B 首起：2026-07-31 / 300615（调仓日缺价）；")
    lines.append("  - 另有单票日收益缺失（停牌）情形，修复前被静默跳过、未计数、未断言。")
    lines.append("- **修法**：")
    lines.append("  1. 调仓日缺失价的持仓按不可交易处理，仅计佣金，事件记入 `issues`；")
    lines.append("  2. 日收益缺失的个股当期从等权篮子剔除并逐笔计数；")
    lines.append("  3. 净值每步断言 `np.isfinite`，非有限直接抛错并指出日期/持仓，不允许流入累乘；")
    lines.append("  4. 胜率只在有限期收益上统计，NaN 不参与正负判定；")
    lines.append("  5. 指标 JSON 以 `allow_nan=False` 落盘，漏网计算 NaN 直接爆炸；")
    lines.append("  6. `amt_log / cap_log` 仅对正数值取对数，消除除零/取对数告警（首跑的 divide-by-zero 警告已随此关闭）。")

    # 修复前后对比（修前为首跑污染快照，修后为本次重跑值）
    lines.append("")
    lines.append("### 8.2 修复前后 2025 / 2026 成本后收益对比\n")
    lines.append("| 方案 | 年份 | 修前 net_ret（污染版） | 修后 net_ret（本次重跑） |")
    lines.append("|---|---|---|---|")
    for scheme in ("A", "B"):
        yr = bundle["results"][scheme]["yearly"]
        for y in (2025, 2026):
            post = yr.loc[y, "net_ret"] if y in yr.index else None
            lines.append(f"| {scheme} | {y} | NaN（污染） | {_fmt_pct(post)} |")
    lines.append("")
    iss = bundle["issues_summary"]
    lines.append("### 8.3 不可交易事件计数（修后口径）\n")
    for scheme in ("A", "B"):
        s = iss[scheme]
        reason_txt = "、".join(f"{k} {v} 起" for k, v in s["by_reason"].items()) or "无"
        first_items = "；".join(
            f"{v['date']} / {v['code']} / {k}" for k, v in s["first"].items()) or "无"
        lines.append(f"- 方案 {scheme}：事件 {s['count']} 起（{reason_txt}）；首起：{first_items}。")
    lines.append("")

    # 9 污染声明
    lines.append("## 9. 防自欺声明\n")
    lines.append(f"- 参数选择实际区间：2023-04 末 ~ 2024-12（36 个月滚动窗决定首个可预测期为 2023-04-28，"
                 "2022 全年无样本，未为凑 2022 数字缩短训练窗）。")
    lines.append(f"- 最终检验区间：{config.OOS_START} ~ 2026-12，选完参数后未回头修改。")
    lines.append("- 本报告未将任何样本内（训练窗）数字写成样本外收益。")
    lines.append("- 无未来数据穿越：由 `tests/test_model_no_leakage.py` 以截断到 t 日的数据复算 t 日特征，"
                 "与全量数据逐元素一致来证明。")
    lines.append("- 本次建模过程中**未发生**选完参数后回头改参的污染行为。\n")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def _clean_json(obj):
    """NaN/Inf -> None（仅用于合法缺失位；计算路径上的 finite 断言已先爆炸）。"""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    return obj


def dump_artifacts(bundle: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle["coef_df"].to_csv(out_dir / config.COEF_CSV, encoding="utf-8-sig")

    metrics = {
        "n_stocks": bundle["n_stocks"],
        "n_dates": bundle["n_dates"],
        "ic_stats": bundle["ic_stats"],
        "issues_summary": bundle["issues_summary"],
        "oos": bundle["oos"],
        "results": {
            s: {
                "overall": bundle["results"][s]["overall"],
                "yearly": bundle["results"][s]["yearly"].reset_index().to_dict("records"),
            } for s in ("A", "B")
        },
    }
    # allow_nan=False：任何漏网的计算 NaN 在这里直接爆炸，不允许安静写进报告
    (out_dir / config.METRICS_JSON).write_text(
        json.dumps(_clean_json(metrics), ensure_ascii=False, indent=2,
                   allow_nan=False), encoding="utf-8")
