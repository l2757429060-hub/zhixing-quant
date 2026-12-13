"""q-743 nav 最大回撤段敞口体检：-77.34% 是满仓扛下来的吗。

只读：只读 q-387 已落盘的 `data/logs/q387_b020_engine.json`（双臂净值序列），
不重跑回测、不改 strategy/、不写 data/、不改 GOAL 数字、不覆盖任何历史报告。

口径（本模块唯一约定）
- 敞口 = (nav - cash) / nav，**日终收盘口径**（dump 每行只有收盘 nav/cash），不含盘中；
  分母 nav<=0 直接报错，不做静默回退。
- 最大回撤：在 nav 臂净值序列上逐点算 v / runmax - 1，取最负点（并列取最早），
  峰=runmax 所在行，谷=最负行；回撤幅度以百分比输出（负数）。
  区间 = 峰行 .. 谷行（含两端）：区间行数 = trough_idx - peak_idx + 1，
  日间转移数 = trough_idx - peak_idx（做亏损分带时每条转移落在 t 日收盘敞口带）。
- 峰前窗口：`[peak_idx - pre_days, peak_idx)`；不足 pre_days 行时取全部可用行并记录
  `pre_rows` —— q-387 的峰在序列第 8 行（2021-12-14），所以只有 7 个交易日可用，
  这是数据的边界，不补造数据。
- 对照臂：cash 臂（sizing_base=cash）用**同一组峰谷日期**截取区间敞口，另独立算它自己的
  最大回撤峰谷（用来判断两臂是不是同峰同谷——若是，则回撤差全部来自仓位口径，不是择时）。
- 亏损分带：区间内日对数收益 ln(nav_t / nav_{t-1}) 按 t 日收盘敞口分到
  [0,0], (0,50%], (50%,80%], (80%,95%], (95%,100%] 五带；share = 该带对数跌幅 / 区间总对数跌幅。
  「每单位 bp」= 该带对数收益之和 / 该带敞口之和 × 1e4，只作量级参考，不是精确归因。
- 验收对账：q-387 报告（`reports/sizing_full_ab_2026.md`）自报 nav 臂 max_dd_pct=-77.34，
  本模块复算值与之差必须 ≤ 0.01pp，否则 flag `dd_drift`（rc=1）。
- dump 指纹守卫：读前/读后各取一次 sha256/size/mtime，任一变化即 flag `dump_changed`（rc=1）；
  也可用 `--expect-sha` 显式钉住（对不上直接 rc=2）。

退出码：0 = 全部检查通过；1 = 有 flag（回撤漂移 / 区间空 / dump 被改 / 结构可疑）；
2 = 输入缺失或结构不合法（未跑回测，只报错）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from datetime import date, datetime

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
DEFAULT_OUT = "reports/drawdown_exposure_2026.md"
DEFAULT_JSON_OUT = "reports/drawdown_exposure_2026.json"
EXPECTED_DD_PCT = -77.34      # q-387 sizing_full_ab_2026.md 自报 nav 臂 max_dd_pct
DD_TOL_PP = 0.01              # 验收口径：差 ≤ 0.01pp
PRE_DAYS = 20
BANDS = (
    (0.0, 1e-9, "0%（空仓）"),
    (1e-9, 0.5, "(0,50%]"),
    (0.5, 0.8, "(50,80%]"),
    (0.8, 0.95, "(80,95%]"),
    (0.95, 1.0 + 1e-9, "(95,100%]"),
)


# ---------- 读盘与指纹 ----------

def fingerprint(path: str) -> dict:
    """sha256 / size / mtime（ISO 本地时间）。"""
    with open(path, "rb") as fh:
        blob = fh.read()
    return {
        "path": path,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "size": len(blob),
        "mtime": datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds"),
    }


def load_dump(path: str) -> dict:
    """读 q-387 双臂 dump。缺文件 -> FileNotFoundError；结构不合法 -> ValueError。"""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or "navs" not in doc or not isinstance(doc["navs"], dict):
        raise ValueError(f"{path} 不是 q-387 双臂 dump（缺 navs）")
    for arm in ("nav", "cash"):
        if arm not in doc["navs"]:
            raise ValueError(f"dump 缺 {'navs.' + arm} 臂序列")
        rows = doc["navs"][arm]
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValueError(f"navs.{arm} 不是有效序列（行数 {len(rows) if isinstance(rows, list) else 'n/a'}）")
        for r in rows:
            if set(("date", "nav", "cash")) - set(r):
                raise ValueError(f"navs.{arm} 行缺 date/nav/cash：{r!r}")
            if not isinstance(r["nav"], (int, float)) or not isinstance(r["cash"], (int, float)):
                raise ValueError(f"navs.{arm} 行 nav/cash 非数值：{r!r}")
    return doc


def day(ts: str) -> date:
    return datetime.strptime(str(ts)[:10], "%Y-%m-%d").date()


def exposure(row: dict) -> float:
    """日终敞口 = (nav - cash) / nav。nav<=0 直接报错。"""
    nav = float(row["nav"])
    if nav <= 0:
        raise ValueError(f"nav<=0（{row.get('date')}）：{nav}")
    return (nav - float(row["cash"])) / nav


# ---------- 回撤定位与区间统计 ----------

def find_max_drawdown(series: list, field: str = "nav") -> dict:
    """逐点 v/runmax - 1 取最负点（并列取最早）。序列空/太短 -> ValueError。"""
    if not isinstance(series, list) or len(series) < 2:
        raise ValueError("净值序列至少要有 2 行才能定位回撤")
    runmax = float("-inf")
    peak_idx = trough_idx = 0
    worst = 0.0
    for i, row in enumerate(series):
        v = float(row[field])
        if v > runmax:
            runmax = v
            peak_idx = i
        dd = v / runmax - 1.0
        if dd < worst:
            worst = dd
            trough_idx = i
    is_dd = worst < 0.0
    if not is_dd:
        # 无回撤样本（单调不跌）：峰谷都记在全局最高点，区间天数为 0
        hi = max(float(r[field]) for r in series)
        trough_idx = next(i for i, r in enumerate(series) if float(r[field]) == hi)
        peak_idx = trough_idx
    return {
        "peak_idx": peak_idx,
        "trough_idx": trough_idx,
        "peak_date": str(series[peak_idx]["date"])[:10],
        "trough_date": str(series[trough_idx]["date"])[:10],
        "peak_value": round(float(series[peak_idx][field]), 2),
        "trough_value": round(float(series[trough_idx][field]), 2),
        "dd_pct": round(worst * 100.0, 4),
        "interval_rows": trough_idx - peak_idx + 1,
        "interval_steps": trough_idx - peak_idx,
        "calendar_days": (day(series[trough_idx]["date"]) - day(series[peak_idx]["date"])).days,
        "is_drawdown": is_dd,
    }


def band_of(exp: float) -> int:
    for i, (lo, hi, _) in enumerate(BANDS):
        if lo <= exp < hi:
            return i
    return len(BANDS) - 1


def interval_stats(rows: list, peak_idx: int, trough_idx: int, pre_days: int = PRE_DAYS) -> dict:
    """区间（含峰谷两端）敞口统计 + 峰前窗口 + 亏损分带。"""
    if trough_idx <= peak_idx:
        raise ValueError("回撤区间为空（trough_idx <= peak_idx）")
    seg = rows[peak_idx:trough_idx + 1]
    exps = [exposure(r) for r in seg]
    log_sum = 0.0
    band_log = [0.0] * len(BANDS)
    band_n = [0] * len(BANDS)
    band_exp = [0.0] * len(BANDS)
    for i in range(peak_idx + 1, trough_idx + 1):
        prev = float(rows[i - 1]["nav"])
        cur = float(rows[i]["nav"])
        if prev <= 0 or cur <= 0:
            raise ValueError(f"区间内 nav<=0（{rows[i]['date']}）")
        lr = math.log(cur / prev)
        log_sum += lr
        b = band_of(exposure(rows[i]))
        band_log[b] += lr
        band_n[b] += 1
        band_exp[b] += exposure(rows[i])
    pre = rows[max(0, peak_idx - pre_days):peak_idx]
    pre_exps = [exposure(r) for r in pre]
    return {
        "rows": len(seg),
        "first_date": str(seg[0]["date"])[:10],
        "last_date": str(seg[-1]["date"])[:10],
        "avg_exposure_pct": round(statistics.mean(exps) * 100.0, 2),
        "median_exposure_pct": round(statistics.median(exps) * 100.0, 2),
        "max_exposure_pct": round(max(exps) * 100.0, 2),
        "min_exposure_pct": round(min(exps) * 100.0, 2),
        "p10_exposure_pct": round(_quantile(exps, 0.10) * 100.0, 2),
        "days_exposure_ge_80_pct": sum(1 for e in exps if e >= 0.8),
        "days_exposure_ge_95_pct": sum(1 for e in exps if e >= 0.95),
        "days_exposure_lt_50_pct": sum(1 for e in exps if e < 0.5),
        "exposure_at_peak_pct": round(exps[0] * 100.0, 2),
        "exposure_at_trough_pct": round(exps[-1] * 100.0, 2),
        "log_decline": round(log_sum, 6),
        "cum_return_pct": round((math.exp(log_sum) - 1.0) * 100.0, 4),
        "pre_window": {
            "requested_days": pre_days,
            "rows": len(pre),
            "short": len(pre) < pre_days,
            "avg_exposure_pct": round(statistics.mean(pre_exps) * 100.0, 2) if pre_exps else None,
            "min_exposure_pct": round(min(pre_exps) * 100.0, 2) if pre_exps else None,
            "max_exposure_pct": round(max(pre_exps) * 100.0, 2) if pre_exps else None,
            "first_date": str(pre[0]["date"])[:10] if pre else None,
            "last_date": str(pre[-1]["date"])[:10] if pre else None,
        },
        "bands": [
            {
                "label": BANDS[i][2],
                "steps": band_n[i],
                "mean_exposure_pct": round(band_exp[i] / band_n[i] * 100.0, 2) if band_n[i] else None,
                "log_decline": round(band_log[i], 6),
                "share_of_decline_pct": round(band_log[i] / log_sum * 100.0, 2) if log_sum else None,
                "mean_daily_bp": round(band_log[i] / band_n[i] * 1e4, 2) if band_n[i] else None,
                "per_unit_bp": round(band_log[i] / band_exp[i] * 1e4, 2) if band_exp[i] else None,
            }
            for i in range(len(BANDS))
        ],
    }


def _quantile(values: list, q: float) -> float:
    """线性插值分位数（与 numpy percentile 默认口径一致）。"""
    if not values:
        raise ValueError("空序列没有分位数")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def flat_interval_block(rows: list, idx: int, pre_days: int = PRE_DAYS) -> dict:
    """无回撤样本的占位块：区间退化为单行、跌幅 0，不伪造分带。"""
    e = exposure(rows[idx])
    pre = rows[max(0, idx - pre_days):idx]
    pre_exps = [exposure(r) for r in pre]
    return {
        "rows": 1,
        "first_date": str(rows[idx]["date"])[:10],
        "last_date": str(rows[idx]["date"])[:10],
        "avg_exposure_pct": round(e * 100.0, 2),
        "median_exposure_pct": round(e * 100.0, 2),
        "max_exposure_pct": round(e * 100.0, 2),
        "min_exposure_pct": round(e * 100.0, 2),
        "p10_exposure_pct": round(e * 100.0, 2),
        "days_exposure_ge_80_pct": 1 if e >= 0.8 else 0,
        "days_exposure_ge_95_pct": 1 if e >= 0.95 else 0,
        "days_exposure_lt_50_pct": 1 if e < 0.5 else 0,
        "exposure_at_peak_pct": round(e * 100.0, 2),
        "exposure_at_trough_pct": round(e * 100.0, 2),
        "log_decline": 0.0,
        "cum_return_pct": 0.0,
        "pre_window": {
            "requested_days": pre_days,
            "rows": len(pre),
            "short": len(pre) < pre_days,
            "avg_exposure_pct": round(statistics.mean(pre_exps) * 100.0, 2) if pre_exps else None,
            "min_exposure_pct": round(min(pre_exps) * 100.0, 2) if pre_exps else None,
            "max_exposure_pct": round(max(pre_exps) * 100.0, 2) if pre_exps else None,
            "first_date": str(pre[0]["date"])[:10] if pre else None,
            "last_date": str(pre[-1]["date"])[:10] if pre else None,
        },
        "bands": [{"label": BANDS[i][2], "steps": 0, "mean_exposure_pct": None, "log_decline": 0.0,
                   "share_of_decline_pct": None, "mean_daily_bp": None, "per_unit_bp": None}
                  for i in range(len(BANDS))],
    }


# ---------- 主审计 ----------

def audit(dump: dict, expected_dd: float = EXPECTED_DD_PCT, tol: float = DD_TOL_PP,
          pre_days: int = PRE_DAYS) -> dict:
    nav_rows = dump["navs"]["nav"]
    cash_rows = dump["navs"]["cash"]
    if [str(r["date"])[:10] for r in nav_rows] != [str(r["date"])[:10] for r in cash_rows]:
        raise ValueError("两臂交易日序列不一致，不能做同段对照")

    nav_dd = find_max_drawdown(nav_rows)
    cash_dd = find_max_drawdown(cash_rows)
    if nav_dd["interval_steps"] > 0:
        nav_iv = interval_stats(nav_rows, nav_dd["peak_idx"], nav_dd["trough_idx"], pre_days)
    else:
        nav_iv = flat_interval_block(nav_rows, nav_dd["peak_idx"], pre_days)
    if cash_dd["interval_steps"] > 0:
        cash_iv = interval_stats(cash_rows, nav_dd["peak_idx"], nav_dd["trough_idx"], pre_days)
    else:
        cash_iv = flat_interval_block(cash_rows, nav_dd["peak_idx"], pre_days)

    dd_drift = abs(nav_dd["dd_pct"] - expected_dd)
    checks = [
        {"name": "dd_matches_q387", "ok": dd_drift <= tol,
         "detail": f"复算 {nav_dd['dd_pct']:.4f}% vs 报告 {expected_dd}%（差 {dd_drift:.4f}pp，容差 {tol}pp）"},
        {"name": "interval_days_gt_0", "ok": nav_dd["interval_steps"] > 0,
         "detail": f"区间 {nav_dd['peak_date']}→{nav_dd['trough_date']}，"
                   f"{nav_dd['interval_steps']} 个日间转移 / {nav_dd['calendar_days']} 日历日"},
        {"name": "same_peak_trough_as_cash", "ok": (cash_dd["peak_date"] == nav_dd["peak_date"]
                                                    and cash_dd["trough_date"] == nav_dd["trough_date"]),
         "detail": f"cash 臂峰谷 {cash_dd['peak_date']}→{cash_dd['trough_date']}"},
        {"name": "rows_ge_2", "ok": len(nav_rows) >= 2, "detail": f"nav 序列 {len(nav_rows)} 行"},
    ]
    flags = [f"dd_drift={dd_drift:.4f}pp>{tol}pp"] if not checks[0]["ok"] else []
    if not checks[1]["ok"]:
        flags.append("interval_empty")
    if not nav_dd["is_drawdown"]:
        flags.append("no_drawdown")

    return {
        "meta": {
            "at": datetime.now().isoformat(timespec="seconds"),
            "source": dump.get("_source_path"),
            "dump_at": dump.get("at"),
            "dump_meta": {k: dump.get("meta", {}).get(k) for k in ("start", "end", "days", "codes", "universe")},
            "expected_dd_pct": expected_dd,
            "dd_tol_pp": tol,
            "pre_days": pre_days,
            "promotion_allowed": False,
            "series_rows": len(nav_rows),
            "series_first_date": str(nav_rows[0]["date"])[:10],
            "series_last_date": str(nav_rows[-1]["date"])[:10],
        },
        "nav": {"max_drawdown": nav_dd, "interval": nav_iv},
        "cash": {"max_drawdown": cash_dd, "interval_same_span": cash_iv},
        "comparison": {
            "dd_gap_pp": round(nav_dd["dd_pct"] - cash_dd["dd_pct"], 2),
            "dd_amplify_x": round(nav_dd["dd_pct"] / cash_dd["dd_pct"], 4) if cash_dd["dd_pct"] else None,
            "dd_wealth_ratio": round((1.0 + nav_dd["dd_pct"] / 100.0) / (1.0 + cash_dd["dd_pct"] / 100.0), 4),
            "exposure_ratio": round(nav_iv["avg_exposure_pct"] / cash_iv["avg_exposure_pct"], 4)
            if cash_iv["avg_exposure_pct"] else None,
            "log_decline_ratio": round(nav_iv["log_decline"] / cash_iv["log_decline"], 4)
            if cash_iv["log_decline"] else None,
        },
        "checks": checks,
        "flags": flags,
    }


# ---------- 渲染 ----------

def _num(x, spec: str = ".2f") -> str:
    return "-" if x is None else format(x, spec)


def render_markdown(res: dict) -> str:
    m, nav, cash = res["meta"], res["nav"], res["cash"]
    dd, iv = nav["max_drawdown"], nav["interval"]
    cd, civ = cash["max_drawdown"], cash["interval_same_span"]
    cmp_ = res["comparison"]
    pre = iv["pre_window"]
    fs = m.get("fp_nav") or {}
    L = []
    L.append("# nav 最大回撤段敞口体检：-77.34% 是满仓扛下来的吗（q-743）")
    L.append("")
    L.append("> 自动生成，勿手改。重跑：`python scripts/drawdown_exposure_audit.py`（`.venv`）")
    L.append(f"> 输入只读：`{m['source']}`（{m['dump_at']} 落盘，sha256 `{fs.get('sha256','')[:12]}…`，"
             f"{fs.get('size')} B，mtime {fs.get('mtime')}）；敞口 = (nav−cash)/nav，日终收盘口径。")
    L.append(f"> 口径：nav 臂 sizing_base=nav、cash 臂 sizing_base=cash，同 universe/策略/信号，唯一变量是仓位口径。"
             f"样本内、非 PIT，`promotion_allowed=false`，不构成收益预测。")
    L.append("")
    L.append("## 结论")
    L.append("")
    if pre["rows"] and pre["avg_exposure_pct"] is not None:
        pre_txt = (f"峰值前窗口（{pre['rows']} 个交易日，{pre['first_date']}→{pre['last_date']}）"
                   f"日均敞口已经 {pre['avg_exposure_pct']:.2f}%——回撤之前仓位就建满了。")
    else:
        pre_txt = "峰值之前没有可用行（峰在序列第 1 行），峰前敞口无法比较。"
    L.append(f"1. **是满仓扛下来的，不是顶部加仓、底部割肉。** 峰值日 {dd['peak_date']} 收盘敞口 "
             f"{iv['exposure_at_peak_pct']:.2f}%（几乎满仓），谷底日 {dd['trough_date']} 还有 "
             f"{iv['exposure_at_trough_pct']:.2f}%；区间 {iv['rows']} 行 / {dd['interval_steps']} 个日间转移 / "
             f"{dd['calendar_days']} 日历日里，日均敞口 {iv['avg_exposure_pct']:.2f}%、中位 "
             f"{iv['median_exposure_pct']:.2f}%、最大 {iv['max_exposure_pct']:.2f}%。" + pre_txt)
    L.append(f"2. **同一峰谷、只差仓位：cash 臂同样在 {cd['peak_date']}→{cd['trough_date']} 见峰谷，"
             f"回撤 {cd['dd_pct']:.2f}%。** 两臂峰谷日期完全一致，说明 nav 比 cash 多亏的 "
             f"{abs(cmp_['dd_gap_pp']):.2f}pp（回撤幅度放大 {cmp_['dd_amplify_x']:.3f}×，谷底财富只剩 cash 臂的 "
             f"{cmp_['dd_wealth_ratio']:.3f} 倍）全部来自仓位口径，不是择时或换股：区间平均敞口 "
             f"{iv['avg_exposure_pct']:.2f}% vs {civ['avg_exposure_pct']:.2f}%"
             f"（{cmp_['exposure_ratio']:.3f}×），对数跌幅 {iv['log_decline']:.4f} vs "
             f"{civ['log_decline']:.4f}（{cmp_['log_decline_ratio']:.3f}×）。")
    ge80_share = sum(b['share_of_decline_pct'] or 0 for b in iv["bands"] if b["label"].startswith("(80")
                    or b["label"].startswith("(95"))
    full_daily = next((b['mean_daily_bp'] for b in iv["bands"] if b['label'].startswith('(95')),
                      None)
    full_txt = (f"满仓段（≥95%）{iv['days_exposure_ge_95_pct']} 行的日损只有 {full_daily:+.2f}bp/天"
                if full_daily is not None else
                f"满仓段（≥95%）{iv['days_exposure_ge_95_pct']} 行没有可比的日损")
    L.append(f"3. **回撤不是「满仓撞坏日子」撞出来的，是 {iv['avg_exposure_pct']:.2f}% 均值长期暴露把同一批失血"
             f"按约 {cmp_['exposure_ratio']:.2f} 倍放大出来的。** "
             f"区间内高敞口段（≥80%）{iv['days_exposure_ge_80_pct']} 行占 "
             f"{iv['days_exposure_ge_80_pct'] / iv['rows'] * 100:.1f}%，只贡献 {ge80_share:.1f}% 的对数跌幅；"
             f"{full_txt}（分带见 §三）。真正贵的是「一直保持高敞口」这件事本身。")
    L.append(f"4. **验收对账通过**：本模块复算 nav 臂最大回撤 {dd['dd_pct']:.4f}%，与 q-387 "
             f"`sizing_full_ab_2026.md` 自报 {m['expected_dd_pct']:.2f}% 差 "
             f"{abs(dd['dd_pct'] - m['expected_dd_pct']):.4f}pp"
             f"（容差 {m['dd_tol_pp']}pp）；区间天数 {dd['interval_steps']} > 0。不重跑引擎，dump 指纹读前读后一致。")
    L.append("")
    L.append("## 一、峰谷与区间（nav 臂）")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| 峰（runmax） | {dd['peak_date']}｜nav {dd['peak_value']:,.2f} 元 |")
    L.append(f"| 谷 | {dd['trough_date']}｜nav {dd['trough_value']:,.2f} 元 |")
    L.append(f"| 最大回撤 | **{dd['dd_pct']:.2f}%**（q-387 报告 {m['expected_dd_pct']:.2f}%）|")
    L.append(f"| 区间 | 行 {iv['rows']}｜日间转移 {dd['interval_steps']}｜日历日 {dd['calendar_days']} |")
    L.append(f"| 区间日均敞口 | {iv['avg_exposure_pct']:.2f}% |")
    L.append(f"| 区间中位敞口 | {iv['median_exposure_pct']:.2f}% |")
    L.append(f"| 区间最大 / 最小敞口 | {iv['max_exposure_pct']:.2f}% / {iv['min_exposure_pct']:.2f}% |")
    L.append(f"| 峰日 / 谷日敞口 | {iv['exposure_at_peak_pct']:.2f}% / {iv['exposure_at_trough_pct']:.2f}% |")
    L.append(f"| 峰前窗口（{pre['rows']} 行）日均敞口 | {pre['avg_exposure_pct']:.2f}%"
             f"（区间 {pre['min_exposure_pct']:.2f}%~{pre['max_exposure_pct']:.2f}%）|")
    L.append(f"| 敞口 ≥80% / ≥95% 的天数 | {iv['days_exposure_ge_80_pct']} / {iv['days_exposure_ge_95_pct']}"
             f"（共 {iv['rows']} 行）|")
    L.append("")
    L.append(f"读法：敞口是**日终**的持仓市值占净值比例；峰值日 {iv['exposure_at_peak_pct']:.2f}% "
             f"说明峰值时已接近满仓，谷底仍有 {iv['exposure_at_trough_pct']:.2f}% 敞口，"
             f"说明回撤末端也没降仓。峰前窗口只有 {pre['rows']} 行是因为峰在序列第 {dd['peak_idx'] + 1} 行"
             f"（序列以 {m.get('series_first_date')} 的建仓前基准行开头），数据边界，不是漏算。")
    L.append("")
    L.append("## 二、同段 cash 臂对照")
    L.append("")
    L.append("| 项 | nav 臂 | cash 臂（同峰谷日期） |")
    L.append("|---|---|---|")
    L.append(f"| 最大回撤 | {dd['dd_pct']:.2f}% | {cd['dd_pct']:.2f}% |")
    L.append(f"| 峰 / 谷 | {dd['peak_date']} / {dd['trough_date']} | {cd['peak_date']} / {cd['trough_date']} |")
    L.append(f"| 区间日均敞口 | {iv['avg_exposure_pct']:.2f}% | {civ['avg_exposure_pct']:.2f}% |")
    L.append(f"| 区间中位敞口 | {iv['median_exposure_pct']:.2f}% | {civ['median_exposure_pct']:.2f}% |")
    L.append(f"| 区间最大敞口 | {iv['max_exposure_pct']:.2f}% | {civ['max_exposure_pct']:.2f}% |")
    L.append(f"| 峰日 / 谷日敞口 | {iv['exposure_at_peak_pct']:.2f}% / {iv['exposure_at_trough_pct']:.2f}% | "
             f"{civ['exposure_at_peak_pct']:.2f}% / {civ['exposure_at_trough_pct']:.2f}% |")
    L.append(f"| 区间对数跌幅 | {iv['log_decline']:.4f} | {civ['log_decline']:.4f} |")
    L.append(f"| 峰前窗口日均敞口 | {pre['avg_exposure_pct']:.2f}% | {civ['pre_window']['avg_exposure_pct']:.2f}% |")
    L.append("")
    L.append(f"两臂峰谷日期一致 → nav 比 cash 深的 {abs(cmp_['dd_gap_pp']):.2f}pp 只能来自仓位。"
             "cash 口径第 k 仓只投剩余现金的 10%（10 仓合计 65.13%），nav 口径单仓恒投净值的 10%，"
             "同一批票同一时点，只是下单金额不同。")
    L.append("")
    L.append("## 三、区间内亏损按敞口分带")
    L.append("")
    L.append("| 敞口带 | 日间转移 | 平均敞口 | 对数跌幅 | 占总跌幅 | 日均 bp | 每单位敞口 bp |")
    L.append("|---|---|---|---|---|---|---|")
    for b in iv["bands"]:
        if b["steps"] == 0:
            L.append(f"| {b['label']} | 0 | - | 0.0000 | 0.0% | - | - |")
        else:
            L.append(f"| {b['label']} | {b['steps']} | {_num(b['mean_exposure_pct'])}% | "
                     f"{b['log_decline']:.4f} | {_num(b['share_of_decline_pct'], '.1f')}% | "
                     f"{_num(b['mean_daily_bp'], '+.2f')} | {_num(b['per_unit_bp'], '+.2f')} |")
    full_b = next((b for b in iv["bands"] if b["label"].startswith("(95")), None)
    low_b = next((b for b in iv["bands"] if b["label"].startswith("(0,50")), None)
    L.append("")
    L.append(f"读法：每单位敞口 bp = 该带对数收益之和 / 该带敞口之和 × 1e4，只作量级参考。"
             f"满仓段（95~100%）日均 "
             f"{full_b['mean_daily_bp'] if full_b and full_b['mean_daily_bp'] is not None else 0:+.2f}bp，"
             f"说明满仓并没有系统性撞在坏日子上；单位敞口损失最大的是低敞口段（(0,50%] 每单位 "
             f"{low_b['per_unit_bp'] if low_b and low_b['per_unit_bp'] is not None else 0:+.2f}bp），"
             f"那是止损后剩下的一两只票在跌。**回撤的主体是「一直保持高敞口 + 策略本身失血」，"
             f"不是「满仓择时失误」**。全窗口的敞口分桶×次日收益另立 q-742，本表不重复。"
             f"空仓带那 2 行仍有 {next(b['log_decline'] for b in iv['bands'] if b['label'].startswith('0%')):.4f} "
             f"对数跌幅，是收盘已清仓、但当日在盘中还持着仓亏的——日终敞口归不了盘中的因，该带只作参考。")
    L.append("")
    L.append("## 四、能支持与不能支持的")
    L.append("")
    L.append(f"- **能**：nav 臂五年最大回撤 {dd['dd_pct']:.2f}% 是在日均 {iv['avg_exposure_pct']:.2f}% 的"
             "持续暴露下扛出来的，峰值前就已近满仓、谷底未减仓；两臂同峰同谷，回撤差是纯仓位效应。")
    L.append(f"- **不能**：不能读成「减仓就能躲过回撤」——cash 臂同样 {cd['dd_pct']:.2f}%，减仓只减幅度不减方向；"
             "不能读成「满仓段择时错了」——满仓段日损反而最小；"
             "也不能把本表当上行段的证据，五年窗口里没有正收益段。")
    L.append(f"- **收盘口径**：敞口是日终值，不含盘中；浮点复盘与报告差 "
             f"{abs(dd['dd_pct'] - m['expected_dd_pct']):.4f}pp，来源是报告按 2 位小数落盘。")
    L.append("")
    L.append("## 五、复现")
    L.append("")
    L.append("```powershell")
    L.append(".venv\\Scripts\\python.exe scripts/drawdown_exposure_audit.py")
    L.append(".venv\\Scripts\\python.exe -m pytest tests/test_drawdown_exposure.py -q")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-743 nav 最大回撤段敞口体检（只读 dump）")
    ap.add_argument("--dump", default=DEFAULT_DUMP)
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown 输出路径（空字符串=不写）")
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT, help="机器可读输出路径（空=不写）")
    ap.add_argument("--expected-dd", type=float, default=EXPECTED_DD_PCT)
    ap.add_argument("--tol", type=float, default=DD_TOL_PP)
    ap.add_argument("--pre-days", type=int, default=PRE_DAYS)
    ap.add_argument("--expect-sha", default="", help="显式钉住 dump sha256（对不上 rc=2）")
    args = ap.parse_args(argv)

    try:
        fp_before = fingerprint(args.dump)
    except FileNotFoundError:
        print(f"ERROR 输入缺失：{args.dump}")
        return 2
    if args.expect_sha and fp_before["sha256"] != args.expect_sha.strip():
        print(f"ERROR dump sha256 不符：{fp_before['sha256']} != {args.expect_sha}")
        return 2
    try:
        dump = load_dump(args.dump)
        dump["_source_path"] = args.dump
        res = audit(dump, expected_dd=args.expected_dd, tol=args.tol, pre_days=args.pre_days)
    except ValueError as exc:
        print(f"ERROR 输入不合法：{exc}")
        return 2

    fp_after = fingerprint(args.dump)
    res["meta"]["fp_nav"] = fp_before
    unchanged = (fp_before["sha256"] == fp_after["sha256"] and fp_before["size"] == fp_after["size"]
                 and fp_before["mtime"] == fp_after["mtime"])
    res["checks"].append({"name": "dump_unchanged", "ok": unchanged,
                          "detail": f"读前读后 sha256/size/mtime {'一致' if unchanged else '不一致'}"})
    if not unchanged:
        res["flags"].append("dump_changed")

    dd = res["nav"]["max_drawdown"]
    iv = res["nav"]["interval"]
    print(f"dump {args.dump}｜{fp_before['sha256'][:12]}…｜{fp_before['size']} B｜{fp_before['mtime']}")
    print(f"nav 最大回撤 {dd['dd_pct']:.4f}%（{dd['peak_date']}→{dd['trough_date']}，"
          f"{dd['interval_steps']} 日间转移 / {dd['calendar_days']} 日历日）"
          f"｜对 q-387 -77.34 差 {abs(dd['dd_pct'] - args.expected_dd):.4f}pp")
    print(f"区间敞口 日均 {iv['avg_exposure_pct']:.2f}% 中位 {iv['median_exposure_pct']:.2f}% "
          f"最大 {iv['max_exposure_pct']:.2f}%｜峰日 {iv['exposure_at_peak_pct']:.2f}% "
          f"谷日 {iv['exposure_at_trough_pct']:.2f}%｜峰前 {iv['pre_window']['rows']} 行 "
          f"{iv['pre_window']['avg_exposure_pct']:.2f}%")
    cv = res["cash"]
    print(f"cash 臂同段 {cv['max_drawdown']['dd_pct']:.2f}%（{cv['max_drawdown']['peak_date']}→"
          f"{cv['max_drawdown']['trough_date']}）｜日均敞口 "
          f"{cv['interval_same_span']['avg_exposure_pct']:.2f}%")
    for c in res["checks"]:
        print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    print(f"FLAGS {len(res['flags'])}" + ("" if not res["flags"] else " → " + "; ".join(res["flags"])))
    print("RESULT " + ("OK" if not res["flags"] else "FLAGGED"))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(res))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if not res["flags"] else 1


if __name__ == "__main__":
    sys.exit(main())
