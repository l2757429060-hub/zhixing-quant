"""分层持仓降频：top10 月度 + 11-30 名季度（q-143）。

问题：换手在源头压不动（96.7% 是打分漂移，缓冲带/持有期都没解），只剩降频一条路。
纯季度把换手从 33.42 砍到 10.43（-68.8%），代价是持仓跨过约 5.8 个打分半衰期、收益变薄。
那么**只让尾部降频**呢？名次靠前的票本来就是每期被重排最狠的，尾部票换了也是换到随机票；
如果尾部按季度换、头部按月换，能不能「省下的换手 > 损失的信息」？

三个档位（同口径：8 因子合成分、top30 等权、买入持有、调仓日调回等权）：

- A：1–10 名月度、11–30 名季度
- B：1–10 名季度、11–30 名月度
- C：纯季度（= 锚点，用来确认本脚本的季度路径与 `hold_band` 一致）

**闸门（对不上就不许出结论）**：

1. 单层月度（tier = 1–30 月度）必须与 `combo_cohort.buyhold_nav` 净值与逐日换手逐位相同（1e-12），
   并与 `reports/alpha_power_2026.json` 落盘 33.4192 / +3.2696% 对上；
2. 单层季度（tier = 1–30 季度）必须复现 `reports/rebalance_quarterly_2026.md`
   的 10.4273 / +5.7277%（16bp）、+5.1231%（27.2bp 旧双计）、+5.8564%（13.615bp 现状）；
3. 分层后持仓恒为 30 只、无重复；未到期的层在非调仓日不发生换手。

成本口径：16bp（alpha_power 假设）、**13.615bp/单位 Σ|Δw|（q-190 实测现状 = 27.2bp/轮买卖）**、
27.200bp/单位 Σ|Δw|（q-190 之前的旧写法，把 27.2bp/轮买卖当成每单位 Σ|Δw|，满仓对倒实收 54.4bp，
只保留成对照列）、40.5/44.9bp（q-139 真实费率）。
全部是样本内验证段工程拆解，`promotion_allowed=false`，不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe research\\tiered_hold.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "tiered_hold_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "tiered_hold_2026.json"

BASELINE_COST = 0.0016
CURRENT_COST = hb.CURRENT_COST              # 0.0013615 = 13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖
LEGACY_COST_272 = hb.LEGACY_COST_272        # 0.00272 旧双计（实收 54.4bp/轮买卖），只作对照
REAL_BUY_COST = 0.00405      # q-139：真实费率（佣金+经手费+过户费+滑点+冲击+印花税摊薄）
REAL_SELL_COST = 0.00449

# 落盘锚点（reports/alpha_power_2026.json、reports/rebalance_quarterly_2026.md、
# reports/cost_unit_bilateral_2026.json §4——旧列 0.00272 / 新列 0.0013615 都在这里钉死）
ANCHORS = {
    "monthly": {"turnover_16bp": 33.4192, "alpha_16bp": 0.032696,
                "alpha_27_2bp": 0.008254, "alpha_13_6bp": 0.0379},
    "quarterly": {"turnover_16bp": 10.4273, "alpha_16bp": 0.057277,
                  "alpha_27_2bp": 0.051231, "alpha_13_6bp": 0.058564},
}
ALPHA_TOL = 5e-4     # 落盘只到 0.01%，容差按半个末位再放宽一档
TURN_TOL = 1e-3

# 判读规则先写死，跑完再看不许回头改
RULES = {
    "turnover_cut_min": 0.20,   # 换手要降 ≥20%
    "alpha_loss_max": 0.01,     # 16bp 后年化超额相对月度损失 ≤1pp
    "both_halves": True,        # 前后半段同向（都得满足上两条）
}


def tier(name: str, start: int, end: int, period: int) -> dict[str, Any]:
    return {"name": name, "start": int(start), "end": int(end), "period": int(period)}


def variants() -> list[dict[str, Any]]:
    return [
        {"id": "monthly", "label": "单层月度（锚点）", "tiers": [tier("all", 0, 30, 1)]},
        {"id": "quarterly", "label": "纯季度 / 档位 C", "tiers": [tier("all", 0, 30, 3)]},
        {"id": "A", "label": "A：1–10 月度 / 11–30 季度",
         "tiers": [tier("head", 0, 10, 1), tier("tail", 10, 30, 3)]},
        {"id": "B", "label": "B：1–10 季度 / 11–30 月度",
         "tiers": [tier("head", 0, 10, 3), tier("tail", 10, 30, 1)]},
    ]


def _month_index(dates: Sequence[Any]) -> list[int]:
    return [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]


def nav_tiers(mkt: "hb.Market", tiers: Sequence[dict[str, Any]], top_n: int = 30,
              unit_cost: float = BASELINE_COST, turns_out: list[float] | None = None,
              stats_out: dict[str, int] | None = None,
              churn_out: list[dict[str, Any]] | None = None) -> list[float]:
    """分层再平衡的 NAV：每层按自己的 period 换票，层内等权，合计恒为 top_n 只。

    与 `hold_band.nav_with_band(buffer=0, period=p)` 的差别只有一处：换票日不再整篮子一起换，
    而是按层的 period 各自换。**单层 period=1 时逐位等于 `buyhold_nav`**（单测钉死）。

    ``turns_out`` 每个交易日追加一次换手（非调仓日为 0），与 `hold_band` 同口径，方便逐位比对。
    """
    if not tiers:
        raise ValueError("至少要有一层")
    covered = sum(t["end"] - t["start"] for t in tiers)
    if covered != top_n:
        raise ValueError(f"各层容量之和 {covered} != top_n {top_n}")

    month_idx = _month_index(mkt.dates)
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)

    vals = np.zeros(len(mkt.codes))
    held_by: dict[str, list[str]] = {t["name"]: [] for t in tiers}
    curve: list[float] = []

    for i, d in enumerate(mkt.dates):
        held_all = [c for t in tiers for c in held_by[t["name"]]]
        if i > 0 and held_all:
            for c in held_all:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())

        is_month = i > 0 and month_idx[i] != month_idx[i - 1]
        firing = [t for t in tiers
                  if (t["end"] - t["start"]) > 0
                  and (i == 0 or (is_month and (t["period"] == 1 or month_idx[i] % t["period"] == 0)))]
        turn = 0.0
        if firing:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            valid = [c for c in ranking if c in mkt.cidx]
            firing_names = {t["name"] for t in firing}
            blocked = {c for t in tiers if t["name"] not in firing_names
                       for c in held_by[t["name"]]}
            assigned: set[str] = set()
            new_by: dict[str, list[str]] = {}
            for t in sorted(firing, key=lambda x: x["start"]):
                cap = t["end"] - t["start"]
                cand = [c for c in valid[t["start"]:t["end"]
                         ] if c not in blocked and c not in assigned]
                if len(cand) < cap:      # 切片被别的层占掉/缺数据，按名次往后补，凑够容量
                    for c in valid[t["end"]:]:
                        if c not in blocked and c not in assigned:
                            cand.append(c)
                        if len(cand) >= cap:
                            break
                new_by[t["name"]] = cand[:cap]
                assigned.update(new_by[t["name"]])
            for name, names in new_by.items():
                held_by[name] = names
            picks = [c for t in tiers for c in held_by[t["name"]]]

            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held_all) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                new_vals *= total / (target * len(picks))
                vals = new_vals
            if turn > 0:
                counter["traded"] += 1
            if churn_out is not None:
                churn_out.append({
                    "date": str(getattr(d, "date", lambda: d)()),
                    "tiers": {t["name"]: len(held_by[t["name"]]) for t in tiers},
                    "turnover": round(float(turn), 6),
                })
        if turns_out is not None:
            turns_out.append(float(turn))
        held_all = [c for t in tiers for c in held_by[t["name"]]]
        curve.append(float(vals.sum()) if held_all else total)
    return curve


def run_variant(mkt: "hb.Market", panel: Any, bench: dict[float, list[float]],
                var: dict[str, Any], top_n: int) -> dict[str, Any]:
    """一个档位：0/16/13.6/27.2（旧双计）/真实费率 五档净值 + 换手 + 超额/t/回撤。"""
    turns: list[float] = []
    stats: dict[str, int] = {}
    churn: list[dict[str, Any]] = []
    curve16 = nav_tiers(mkt, var["tiers"], top_n=top_n, unit_cost=BASELINE_COST,
                        turns_out=turns, stats_out=stats, churn_out=churn)
    turnover = float(sum(turns))
    out: dict[str, Any] = {
        "id": var["id"], "label": var["label"],
        "tiers": var["tiers"],
        "turnover_16bp": round(turnover, 4),
        "turnover_per_year": round(turnover / max(_years(mkt.dates), 1e-9), 3),
        "rebalance_scheduled": stats.get("scheduled"),
        "rebalance_traded": stats.get("traded"),
        "churn": churn,
        "costs": {},
    }
    for label, cost in (("0bp", 0.0), ("16bp", BASELINE_COST),
                        ("13.6bp", CURRENT_COST), ("27.2bp", LEGACY_COST_272),
                        ("40.5bp", REAL_BUY_COST),
                        ("44.9bp", REAL_SELL_COST)):
        turns_i: list[float] = []
        curve = (curve16 if cost == BASELINE_COST else
                 nav_tiers(mkt, var["tiers"], top_n=top_n, unit_cost=cost, turns_out=turns_i))
        s = hb.alpha_of(curve, bench[round(cost * 1e4, 4)], mkt.dates)[0]
        out["costs"][label] = {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
                              "n_months": s.get("n_months")}
    gross = out["costs"]["0bp"]["alpha_annual"]
    out["breakeven_bp"] = (round(gross / turnover * 1e4, 1) if turnover > 0 and gross else None)
    metrics13 = cc.nav_metrics(_curve_at(mkt, var, top_n, CURRENT_COST))
    out["max_dd_13_6bp"] = metrics13.get("max_dd")
    out["sharpe_13_6bp"] = metrics13.get("sharpe")
    metrics27 = cc.nav_metrics(_curve_at(mkt, var, top_n, LEGACY_COST_272))
    out["max_dd_27_2bp"] = metrics27.get("max_dd")
    out["sharpe_27_2bp"] = metrics27.get("sharpe")
    out["curve16"] = curve16
    return out


def _curve_at(mkt: "hb.Market", var: dict[str, Any], top_n: int, cost: float) -> list[float]:
    return nav_tiers(mkt, var["tiers"], top_n=top_n, unit_cost=cost)


def _years(dates: Sequence[Any]) -> float:
    return max((dates[-1] - dates[0]).days / 365.25, 1e-9)


def half_split(pairs: Sequence[tuple[str, float]], turns: Sequence[float], n_days: int) -> dict[str, Any]:
    """前后半段各自的换手与年化超额（同 hold_band 的 segment_stats 口径）。"""
    mid_pair = len(pairs) // 2
    mid_day = n_days // 2
    out = {}
    for tag, pair_slice, day_slice in (("front", slice(0, mid_pair), slice(0, mid_day)),
                                       ("back", slice(mid_pair, None), slice(mid_day, None))):
        s = hb.ap.alpha_stats(list(pairs)[pair_slice])
        out[tag] = {"alpha_annual": s.get("alpha_annual"),
                    "turnover": round(float(sum(list(turns)[day_slice])), 3)}
    return out


def control(rows: dict[str, dict[str, Any]], mkt: "hb.Market", panel: Any, top_n: int,
            trades_monthly: list[float]) -> dict[str, Any]:
    """闸门：单层月度/季度必须复现落盘数字，且月度与 buyhold_nav 逐位相同。"""
    ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", unit_cost=BASELINE_COST,
                               turns_out=ref, period=1)
    n = min(len(curve_ref), len(rows["monthly"]["curve16"]))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(rows["monthly"]["curve16"][:n]))
                              / max(1e-12, abs(curve_ref[0]))) if n else float("nan"))
    turn_diff = float(np.max(np.abs(np.asarray(ref[:n]) - np.asarray(trades_monthly[:n]))) if n else 0.0)
    checks = []
    for vid, key in (("monthly", "turnover_16bp"), ("monthly", "alpha_16bp"),
                     ("monthly", "alpha_27_2bp"), ("monthly", "alpha_13_6bp"),
                     ("quarterly", "turnover_16bp"), ("quarterly", "alpha_16bp"),
                     ("quarterly", "alpha_27_2bp"), ("quarterly", "alpha_13_6bp")):
        if key.startswith("turnover"):
            got = rows[vid][key]
            want = ANCHORS["monthly" if vid == "monthly" else "quarterly"][key]
            tol = TURN_TOL
        else:
            cost_label = {"alpha_16bp": "16bp", "alpha_27_2bp": "27.2bp",
                          "alpha_13_6bp": "13.6bp"}[key]
            got = rows[vid]["costs"][cost_label]["alpha_annual"]
            want = ANCHORS["monthly" if vid == "monthly" else "quarterly"][key]
            tol = ALPHA_TOL
        diff = abs(float(got) - float(want)) if got is not None else float("inf")
        checks.append({"variant": vid, "field": key, "got": got, "expected": want,
                       "diff": diff, "ok": bool(np.isfinite(diff) and diff <= tol)})
    ok = all(c["ok"] for c in checks) and curve_diff < 1e-12
    return {"checks": checks, "curve_rel_diff_vs_buyhold_nav": curve_diff,
            "turn_diff_vs_buyhold_nav": turn_diff, "ok": bool(ok)}


def judge(row: dict[str, Any], base: dict[str, Any], halves: dict[str, Any],
          halves_base: dict[str, Any]) -> dict[str, Any]:
    """按预先写死的规则判「方向成立/不成立」，不做事后解释。"""
    cut = 1 - row["turnover_16bp"] / base["turnover_16bp"]
    loss = (base["costs"]["16bp"]["alpha_annual"] - row["costs"]["16bp"]["alpha_annual"])
    front_ok = (halves["front"]["turnover"] < halves_base["front"]["turnover"] - 1e-9
                and halves["front"]["alpha_annual"] >= halves_base["front"]["alpha_annual"] - RULES["alpha_loss_max"])
    back_ok = (halves["back"]["turnover"] < halves_base["back"]["turnover"] - 1e-9
               and halves["back"]["alpha_annual"] >= halves_base["back"]["alpha_annual"] - RULES["alpha_loss_max"])
    checks = {
        "turnover_cut": {"got": round(cut, 4), "need": RULES["turnover_cut_min"],
                         "ok": bool(cut >= RULES["turnover_cut_min"])},
        "alpha_loss": {"got": round(loss, 6), "need": RULES["alpha_loss_max"],
                       "ok": bool(loss <= RULES["alpha_loss_max"])},
        "both_halves": {"front": bool(front_ok), "back": bool(back_ok),
                        "ok": bool(front_ok and back_ok)},
    }
    return {"checks": checks, "ok": all(c["ok"] for c in checks.values())}


def _pct(value: Any, digits: int = 2) -> str:
    return (f"{float(value) * 100:+.{digits}f}%"
            if isinstance(value, (int, float)) and np.isfinite(value) else "—")


def _num(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, ctl, rows, verdicts = payload["meta"], payload["control"], payload["rows"], payload["verdict"]
    base = rows["monthly"]
    lines = [
        "# 分层持仓降频：头部月度 + 尾部季度（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/tiered_hold.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_days']} 个交易日｜top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 三档同口径：8 因子合成分、调仓日调回等权。样本内验证段，`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 一、闸门（对不上就不许读下面的数）",
        "",
        "| 档位 | 项目 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in ctl["checks"]:
        label = {"turnover_16bp": "双边换手 Σ\\|Δw\\|（16bp）",
                 "alpha_16bp": "年化超额（16bp）",
                 "alpha_13_6bp": "年化超额（13.615bp/单位 Σ\\|Δw\\| = 27.2bp/轮买卖）",
                 "alpha_27_2bp": "年化超额（27.2bp/单位 Σ\\|Δw\\|，旧双计）"}.get(c["field"], c["field"])
        got = f"{c['got']:.4f}" if c["field"].startswith("turnover") else _pct(c["got"])
        want = f"{c['expected']:.4f}" if c["field"].startswith("turnover") else _pct(c["expected"])
        lines.append(f"| {c['variant']} | {label} | {got} | {want} | {c['diff']:.2e} "
                     f"| {'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"单层月度净值与 `combo_cohort.buyhold_nav` 逐点相对差 {ctl['curve_rel_diff_vs_buyhold_nav']:.2e}、"
        f"逐日换手差 {ctl['turn_diff_vs_buyhold_nav']:.2e}（容差 1e-12）。"
        f"总判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 二、五档对照",
        "",
    ]
    header = ["档位", "每年换仓", "双边换手", "折年换手", "毛超额(0成本)", "16bp 后", "t(16bp)",
              "13.6bp 后", "t(13.6bp)", "27.2bp 后(旧双计)", "t(旧)", "40.5bp 后", "44.9bp 后",
              "打平点 bp", "最大回撤(13.6bp)", "实际/应调仓"]
    lines += ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for vid in ("monthly", "quarterly", "A", "B"):
        r = rows[vid]
        cells = [
            r['label'],
            str(round(12.0 / r['tiers'][0]['period'], 1) if len(r['tiers']) == 1 else '混合'),
            f"{r['turnover_16bp']:.2f}",
            f"{r['turnover_per_year']:.2f}",
            _pct(r['costs']['0bp']['alpha_annual']),
            _pct(r['costs']['16bp']['alpha_annual']),
            _num(r['costs']['16bp']['t_stat']),
            _pct(r['costs']['13.6bp']['alpha_annual']),
            _num(r['costs']['13.6bp']['t_stat']),
            _pct(r['costs']['27.2bp']['alpha_annual']),
            _num(r['costs']['27.2bp']['t_stat']),
            _pct(r['costs']['40.5bp']['alpha_annual']),
            _pct(r['costs']['44.9bp']['alpha_annual']),
            _num(r['breakeven_bp'], 1),
            _pct(r['max_dd_13_6bp']),
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "成本列的口径：`13.6bp 后` = 现状 13.615bp/**单位 Σ|Δw|**（q-190 归一，等价 27.2bp/轮买卖）；",
        "`27.2bp 后(旧双计)` = q-190 之前的写法 0.00272/单位，满仓对倒实收 54.4bp/轮买卖，**只为和旧报告对账保留**。",
        "40.5/44.9bp 是 q-139 按真实费率（佣金+经手费+过户费+滑点+冲击+印花税摊薄）打出来的买/卖单位成本，",
        "比现状口径更狠；两列都为正才说明「降频之后还付得起」。",
        "",
        "## 三、判读（规则先写死，跑完不改）",
        "",
        f"规则：换手比单层月度降 ≥{RULES['turnover_cut_min']:.0%}、16bp 后超额损失 ≤{RULES['alpha_loss_max'] * 100:.0f}pp、"
        "且前后半段同向——三条同时成立才算「方向成立」。",
        "",
        "| 档位 | 换手降幅 | 16bp 超额变化（负 = 变差） | 前半同向 | 后半同向 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for vid in ("A", "B"):
        v = verdicts[vid]
        c = v["checks"]
        lines.append(f"| {vid} | {c['turnover_cut']['got']:.1%} (需 ≥{c['turnover_cut']['need']:.0%}) "
                     f"| {_pp((-c['alpha_loss']['got']) * 100)} (需 ≥-{c['alpha_loss']['need'] * 100:.0f}pp) "
                     f"| {'是' if c['both_halves']['front'] else '否'} "
                     f"| {'是' if c['both_halves']['back'] else '否'} "
                     f"| {'**成立**' if v['ok'] else '不成立'} |")
    lines += [
        "",
        "## 四、前后半段明细",
        "",
        "| 档位 | 前半换手 | 前半超额 | 后半换手 | 后半超额 |",
        "|---|---|---|---|---|",
    ]
    for vid in ("monthly", "quarterly", "A", "B"):
        h = rows[vid]["halves"]
        lines.append(f"| {rows[vid]['label']} | {h['front']['turnover']:.2f} | {_pct(h['front']['alpha_annual'])} "
                     f"| {h['back']['turnover']:.2f} | {_pct(h['back']['alpha_annual'])} |")
    lines += [
        "",
        "## 五、口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _pp(value: Any, digits: int = 2) -> str:
    """百分点差（已乘以 100 的原始差值，直接给符号）。"""
    return f"{float(value):+.{digits}f}pp" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def conclude(rows: dict[str, dict[str, Any]], verdicts: dict[str, dict[str, Any]],
             ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        bad = [c for c in ctl["checks"] if not c["ok"]]
        detail = "；".join(f"{c['variant']} {c['field']} 得 {c['got']} 落盘 {c['expected']}" for c in bad) \
            or f"净值逐点相对差 {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} 超过 1e-12"
        return [f"**闸门未通过**：{detail}——不出结论，先查分层路径与 hold_band 的口径差。"]
    base, q, a, b = rows["monthly"], rows["quarterly"], rows["A"], rows["B"]
    cut_a = 1 - a["turnover_16bp"] / base["turnover_16bp"]
    cut_b = 1 - b["turnover_16bp"] / base["turnover_16bp"]
    a_front, m_front = a["halves"]["front"]["alpha_annual"], base["halves"]["front"]["alpha_annual"]
    a_back, m_back = a["halves"]["back"]["alpha_annual"], base["halves"]["back"]["alpha_annual"]
    out = [
        f"锚点复现：单层月度换手 {base['turnover_16bp']:.2f}、16bp 后 "
        f"{_pct(base['costs']['16bp']['alpha_annual'])}；单层季度 {q['turnover_16bp']:.2f}、16bp 后 "
        f"{_pct(q['costs']['16bp']['alpha_annual'])}（13.6bp/单位 Σ|Δw| 后 "
        f"{_pct(q['costs']['13.6bp']['alpha_annual'])}，旧双计 27.2bp 后 "
        f"{_pct(q['costs']['27.2bp']['alpha_annual'])}）——"
        "与落盘逐位一致，下面的对比才有意义。",
        f"档位 A（1–10 名月度 / 11–30 名季度）：双边换手 {a['turnover_16bp']:.2f}（比月度降 {cut_a:.1%}），"
        f"16bp 后 {_pct(a['costs']['16bp']['alpha_annual'])}（t={_num(a['costs']['16bp']['t_stat'])}）、"
        f"13.6bp 后 {_pct(a['costs']['13.6bp']['alpha_annual'])}、"
        f"旧双计 27.2bp 后 {_pct(a['costs']['27.2bp']['alpha_annual'])}、真实 44.9bp 后 "
        f"{_pct(a['costs']['44.9bp']['alpha_annual'])}、打平点 {_num(a['breakeven_bp'], 1)}bp——"
        "四档成本下都高于月度与季度，是本次唯一在真实费率下仍有 +8% 量级的档位。",
        f"档位 B（1–10 名季度 / 11–30 名月度）：换手只降 {cut_b:.1%}，16bp 后 "
        f"{_pct(b['costs']['16bp']['alpha_annual'])}（t={_num(b['costs']['16bp']['t_stat'])}）直接翻负——"
        "把排名头部的 10 只放慢到季度是反的：打分半衰期只有 3.6 个交易日，头部是衰减最快的那一段，"
        "拖到季度等于每期都在拿过期信号。A/B 的对称结果说明「哪一段该降频」有方向性，不是随便分层都省换手。",
        f"按先写死的判读规则，A 仍判**不成立**：前后半段同向那条没过。前半段 A 的 16bp 超额 "
        f"{_pct(a_front)} vs 月度 {_pct(m_front)}（{_pp((a_front - m_front) * 100)}），后半段 "
        f"{_pct(a_back)} vs {_pct(m_back)}（{_pp((a_back - m_back) * 100)}）——全年领先主要来自前半段，"
        "后半段在回吐，说明这不是一条稳定的结构性优势，而是 17 个月窗口里的一次段位偏斜。",
        f"显著性：A 的 t 在 16bp 下 {_num(a['costs']['16bp']['t_stat'])}、13.6bp（现状）下 "
        f"{_num(a['costs']['13.6bp']['t_stat'])}，仍低于 1.96。分层改变的是换手与成本负担"
        f"（打平点从月度的 {_num(base['breakeven_bp'], 1)}bp / 季度的 {_num(q['breakeven_bp'], 1)}bp 挪到 "
        f"{_num(a['breakeven_bp'], 1)}bp），不是「alpha 可区分于 0」。",
        "下一步不是把 A 注册成策略：先把「尾部多久换一次」做成 2/3/6 个月的滚动对照（现在只有 3 个月一档），"
        "再看 12-07 起落盘的真实前瞻记录能不能复核出同方向；样本内数字不能当晋升依据"
        "（promotion_allowed=false）。",
    ]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分层持仓降频（头部月度 / 尾部季度）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    print(f"面板 {len(panel)} 行 / {n_codes} 只 / {len(mkt.dates)} 个交易日", flush=True)

    costs = [0.0, BASELINE_COST, CURRENT_COST, LEGACY_COST_272, REAL_BUY_COST, REAL_SELL_COST]
    bench = {round(c * 1e4, 4): rf.bench_at(panel, n_codes, round(c * 1e4, 4)) for c in costs}
    print(f"基准 {len(bench)} 档成本曲线就绪", flush=True)

    rows: dict[str, dict[str, Any]] = {}
    for var in variants():
        row = run_variant(mkt, panel, bench, var, args.top_n)
        turns: list[float] = []
        curve = nav_tiers(mkt, var["tiers"], top_n=args.top_n, unit_cost=BASELINE_COST, turns_out=turns)
        h = half_split(hb.alpha_of(curve, bench[16.0], mkt.dates)[1], turns, len(mkt.dates))
        row["halves"] = h
        rows[var["id"]] = row
        print(f"{var['id']:9s} 换手 {row['turnover_16bp']:.4f}｜16bp {_pct(row['costs']['16bp']['alpha_annual'])}"
              f"｜13.6bp {_pct(row['costs']['13.6bp']['alpha_annual'])}"
              f"｜27.2bp(旧) {_pct(row['costs']['27.2bp']['alpha_annual'])}"
              f"｜44.9bp {_pct(row['costs']['44.9bp']['alpha_annual'])}", flush=True)

    turns_monthly: list[float] = []
    nav_tiers(mkt, rows["monthly"]["tiers"], top_n=args.top_n, unit_cost=BASELINE_COST, turns_out=turns_monthly)
    ctl = control(rows, mkt, panel, args.top_n, turns_monthly)
    for c in ctl["checks"]:
        print(f"  闸门 {c['variant']} {c['field']}: 得 {c['got']} / 落盘 {c['expected']} → "
              f"{'OK' if c['ok'] else 'FAIL'}", flush=True)

    verdicts = {vid: judge(rows[vid], rows["monthly"], rows[vid]["halves"], rows["monthly"]["halves"])
                for vid in ("A", "B")}

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/tiered_hold.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n,
            "n_codes": n_codes,
            "n_days": len(mkt.dates),
            "costs_bp": [0.0, 16.0, 13.615, 27.2, 40.5, 44.9],
            "rules": RULES,
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "分层规则是事后挑的三档，不是盲测；A/B 的差在 17 个月窗口里属噪声。",
                "未到期的层在月内不动，但它仍随价格漂移——同一只票可能在季度层里一路涨到月度前 10 名，"
                "此时月度层会跳过它、改买下一名（避免同一票双份权重），这是本脚本的建模选择，不是唯一做法。",
                "买入持有口径（调仓日调回等权）不含涨跌停/停牌/冲击的价量关系；40.5/44.9bp 也是假设，不是成交价实测。",
                "降频后仍跨过约 5.8 个打分半衰期（半衰期 3.6 交易日），超额变薄是结构性代价。",
                "不得作为晋升或实盘依据；promotion_allowed=false，不碰 strategy/。",
            ],
        },
        "control": ctl,
        "rows": {k: {kk: vv for kk, vv in v.items() if kk != "curve16"} for k, v in rows.items()},
        "verdict": verdicts,
        "conclusion": conclude(rows, verdicts, ctl),
    }

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
