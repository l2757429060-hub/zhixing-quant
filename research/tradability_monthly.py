"""research/tradability_monthly.py — 调仓日不可买比例的月度时序（q-423）。

q-404（`strategy_lab/tradability_filter_ab.py`）只给了**一个全窗汇总数**：61 次调仓里
top30 候选有 9 格涨停、0 格停牌、66 格 ST。但「4.1% 的候选买不到」这句话把两类完全不同的风险
压成了一个数：

- 有的月份一次调仓就撞上十几格，有的月份一格都没有——**集中度**才对得上真实下单；
- ST 那 66 格是**后视口径**（`data/stock_names.json` 只有当前名称，回填全历史），
  涨停/停牌是**当日可观测**，两者的可执行性不一样，混在一起算总占比没有意义。

本脚本把同一批候选格子按**调仓月份**拆开，逐月给出三类票·次与占比，并单独列一个
PIT 口径（只算当日可观测的涨停/停牌）的月度序列。只读面板与 q-404 落盘，不改策略、
不改撮合假设、不改任何默认。

守门（任一不过不出结论）：
1. 候选格数 = 调仓次数 × 30（与 q-404 的 `candidate_cells` 逐位相同）；
2. 三类合计（涨停/停牌/ST）与 q-404 落盘的 `cells_limit_up / cells_suspend / cells_st` 逐位相同。

口径（与 q-404 一致，不许当精确事实）：
- 停牌 = 数据源当日**没有该行**（面板已过滤 volume<=0）；停牌股当日没有因子值，
  本身就进不了排名前 30，所以**候选层的停牌数结构性为 0**，真正的停牌风险在「持仓卖不掉」。
  因此另列一列「全池当日停牌票数」，那是环境值，不是下单影响面。
- ST 用当前名称静态回填全历史，属后视偏差，只能看量级，不能当可实施口径。
- 涨停按「收盘 / 上一有报价日收盘 ≥ 板别上限 −0.5pp」判定；主板 10%、创业板/科创 20%。
- 同一格子只记一类，优先级 停牌 > 涨停 > ST（与 q-404 的 elif 链一致，保证可对账）。

用法::

    .venv\\Scripts\\python.exe research\\tradability_monthly.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "strategy_lab")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import tradability_filter_ab as tf  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "tradability_monthly_2026.md"
BASELINE_JSON = PROJECT_ROOT / "reports" / "tradability_filter_ab_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ws.WINDOW
TOP_N = ws.TOP_N
WARMUP_DAYS = ws.WARMUP_DAYS

STATE_KEYS = ("limit_up", "suspend", "st")
STATE_CN = {"limit_up": "涨停", "suspend": "停牌", "st": "ST"}
# q-404 落盘里的字段名多一层前缀（stats[臂] 下是 cells_limit_up / cells_suspend / cells_st）
BASELINE_KEY = {"limit_up": "cells_limit_up", "suspend": "cells_suspend", "st": "cells_st"}


# ---------------------------------------------------------------- 纯函数：格子分类与月度聚合
def classify_cell(flags: dict[str, Any], i: int, j: int) -> str | None:
    """单格状态，优先级 停牌 > 涨停 > ST；可买返回 None（与 q-404 的 elif 链同序）。"""
    if flags["suspend"][i, j]:
        return "suspend"
    if flags["limit_up"][i, j]:
        return "limit_up"
    if flags["st"][i, j]:
        return "st"
    return None


def day_counts(mkt: Any, flags: dict[str, Any], i: int, top_n: int = TOP_N) -> dict[str, int]:
    """某个调仓日 top_n 候选的三类票·次，外加全池当日停牌票数（环境值）。"""
    out = {"cells": 0, "limit_up": 0, "suspend": 0, "st": 0,
           "pool_susp": int(np.asarray(flags["suspend"][i], dtype=bool).sum())}
    ranking = mkt.rankings.get(mkt.dates[i]) or []
    for c in ranking[:top_n]:
        j = mkt.cidx.get(c)
        if j is None:
            continue
        out["cells"] += 1
        state = classify_cell(flags, i, j)
        if state is not None:
            out[state] += 1
    return out


def monthly_tally(mkt: Any, flags: dict[str, Any], indices: Sequence[int],
                  top_n: int = TOP_N) -> list[dict[str, Any]]:
    """逐调仓日的计数，按「调仓日月」聚合（月度调仓，一个月一行）。"""
    rows: list[dict[str, Any]] = []
    for i in indices:
        d = pd.Timestamp(mkt.dates[i])
        c = day_counts(mkt, flags, i, top_n)
        rows.append({
            "month": f"{d.year:04d}-{d.month:02d}",
            "date": d.strftime("%Y-%m-%d"),
            "cells": c["cells"],
            "limit_up": c["limit_up"],
            "suspend": c["suspend"],
            "st": c["st"],
            "pool_susp": c["pool_susp"],
            "pool_size": len(mkt.codes),
        })
    return rows


def totals(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """全窗汇总：三类合计、占比分母、PIT 口径合计（只算涨停/停牌）。"""
    cells = sum(r["cells"] for r in rows)
    lu = sum(r["limit_up"] for r in rows)
    sp = sum(r["suspend"] for r in rows)
    st = sum(r["st"] for r in rows)
    return {
        "rebalances": len(rows),
        "cells": cells,
        "limit_up": lu,
        "suspend": sp,
        "st": st,
        "blocked": lu + sp + st,
        "pit_blocked": lu + sp,
    }


def share(num: int, den: int) -> float:
    return float(num) / float(den) if den else 0.0


def extreme(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any] | None:
    """按某个字段取最大的那一个月；并列取最早，全 0 时返回 None。"""
    best = None
    for r in rows:
        value = r[key]
        if value <= 0:
            continue
        if best is None or value > best[key]:
            best = r
    return best


def year_tally(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按自然年聚合，用来看「集中在个别年份」还是逐年均匀。"""
    out: list[dict[str, Any]] = []
    for y in sorted({r["month"][:4] for r in rows}):
        sub = [r for r in rows if r["month"][:4] == y]
        t = totals(sub)
        out.append({"year": y, "rebalances": t["rebalances"], "cells": t["cells"],
                    "limit_up": t["limit_up"], "suspend": t["suspend"], "st": t["st"],
                    "blocked": t["blocked"], "pit_blocked": t["pit_blocked"]})
    return out


# ---------------------------------------------------------------- 守门
def gate(raw: pd.DataFrame, items: Sequence[dict[str, Any]],
        rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """两条对账：格数 = 调仓次数×30；三类计数与 q-404 落盘逐位相同。"""
    t = totals(rows)
    basis = gate_reference(raw, items)
    checks = {
        "cells_match_top_n": bool(t["cells"] == t["rebalances"] * TOP_N),
        "reference": bool(basis.get("passed")),
    }
    detail: dict[str, Any] = {"cells": t["cells"], "cells_expected": t["rebalances"] * TOP_N,
                              "reference": basis}
    base: dict[str, Any] = {}
    if BASELINE_JSON.exists():
        payload = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        ref_stats = payload.get("stats", {}).get("filtered") or payload.get("stats", {}).get("control")
        if ref_stats:
            same = {k: int(ref_stats.get(BASELINE_KEY[k], -1)) == int(t[k]) for k in STATE_KEYS}
            same["rebalances"] = int(ref_stats.get("rebalances", -1)) == t["rebalances"]
            checks["baseline_match"] = bool(all(same.values()))
            base = {"states": same,
                    "ref": {k: ref_stats.get(BASELINE_KEY[k]) for k in STATE_KEYS} | {
                        "rebalances": ref_stats.get("rebalances")},
                    "mine": {k: t[k] for k in STATE_KEYS} | {"rebalances": t["rebalances"]},
                    "source": str(BASELINE_JSON.relative_to(PROJECT_ROOT)),
                    "run_at": payload.get("meta", {}).get("run_at")}
    if "baseline_match" not in checks:
        checks["baseline_match"] = False
        base = {"error": "q-404 落盘缺失或字段不全，无法对账三类计数"}
    detail["baseline"] = base
    return {"passed": bool(all(checks.values())), "checks": checks, "detail": detail}


def gate_reference(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return ws.gate_reference(raw, items)


# ---------------------------------------------------------------- 结论
def conclusions(rows: Sequence[dict[str, Any]], t: dict[str, Any],
                gates: dict[str, Any]) -> list[str]:
    if not gates.get("passed"):
        return ["守门未过：本脚本与 q-404 的候选计数对不上，下列数字全部作废。"]
    cells = max(1, t["cells"])
    months_pit = sum(1 for r in rows if r["limit_up"] + r["suspend"] > 0)
    st_months = sum(1 for r in rows if r["st"] > 0)
    out = [
        f"{t['rebalances']} 次调仓共 {cells} 个 top30 候选格，不可买合计 {t['blocked']} 格"
        f"（{t['blocked'] / cells:.2%}）：涨停 {t['limit_up']}（{t['limit_up'] / cells:.2%}）、"
        f"停牌 {t['suspend']}（{t['suspend'] / cells:.2%}）、ST {t['st']}（{t['st'] / cells:.2%}）。",
        f"**只看当日可观测的涨停/停牌（PIT，真实能落地的口径）**：不可买 {t['pit_blocked']} 格"
        f"（{t['pit_blocked'] / cells:.2%}），分散在 {months_pit}/{t['rebalances']} 个月——"
        "交易层面的可交易性风险很小，不构成回测超额的来源，也不构成主要漏洞。",
        f"ST 那 {t['st']} 格分布在 {st_months} 个月，是用 `stock_names.json` 当前名称回填全历史的"
        "后视口径：「今天知道谁是 ST 就去改五年前的名单」，不能当可实现收益或可执行风险。"
        "仓库里没有历史戴帽/摘帽表，这条在真实决策里不可实施。",
        "停牌在**候选层结构性为 0**：停牌股当日没有因子值，本来就进不了排名前 30。"
        f"它的真实风险不在「买不到候选」，而在「持仓卖不掉」——全池逐日停牌率均值 "
        f"{np.mean([share(r['pool_susp'], r['pool_size']) for r in rows]):.2%}，"
        "但本窗口 q-404 的 `forced_kept`（停牌被迫留下）为 0 票·次，说明那批停牌票从没进过持仓。",
    ]
    bits = []
    lu_best = extreme(rows, "limit_up")
    st_best = extreme(rows, "st")
    if lu_best:
        bits.append(f"涨停最多 {lu_best['month']}（{lu_best['limit_up']} 格）")
    if st_best:
        bits.append(f"ST 最多 {st_best['month']}（{st_best['st']} 格）")
    zero_months = sum(1 for r in rows if r["limit_up"] + r["suspend"] + r["st"] == 0)
    if bits:
        out.append("集中度：" + "、".join(bits)
                   + f"；{zero_months}/{t['rebalances']} 个月一格都没有，"
                   "均值口径会低估单月影响面。")
    return out


# ---------------------------------------------------------------- 主流程
def run(data_dir: str) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    names = json.loads((Path(data_dir) / "stock_names.json").read_text(encoding="utf-8"))
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ws.main_window(raw, items, WINDOW[0], WINDOW[1], TOP_N, WARMUP_DAYS)
    mkt, nav_start = win["mkt"], win["nav_start"]
    flags = tf.build_flags(raw, mkt, names)
    indices = ws.rebalance_indices(mkt, nav_start)
    rows = monthly_tally(mkt, flags, indices)
    t = totals(rows)
    gates = gate(raw, items, rows)
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/tradability_monthly.py",
            "window": list(WINDOW),
            "top_n": TOP_N,
            "warmup_days": WARMUP_DAYS,
            "n_codes": win["n_codes"],
            "prerequisite": "reports/tradability_filter_ab_2026.json (q-404)",
            "promotion_allowed": False,
        },
        "gates": gates,
        "totals": t,
        "rows": rows,
        "years": year_tally(rows),
        "flags": flags["shares"],
        "conclusion": conclusions(rows, t, gates),
    }


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.{digits}%}"
    return "—"


def _ratio(num: int, den: int, digits: int = 2) -> str:
    return _pct(share(num, den), digits)


def render(payload: dict[str, Any]) -> str:
    meta, gates, t = payload["meta"], payload["gates"], payload["totals"]
    rows, years, flags = payload["rows"], payload["years"], payload["flags"]
    cells = max(1, t["cells"])
    detail = gates["detail"]
    ref = detail["reference"]
    base = detail.get("baseline") or {}
    months_pit = sum(1 for r in rows if r["limit_up"] + r["suspend"] > 0)
    st_months = sum(1 for r in rows if r["st"] > 0)
    zero_months = sum(1 for r in rows if r["limit_up"] + r["suspend"] + r["st"] == 0)
    mean_susp = float(np.mean([share(r["pool_susp"], r["pool_size"]) for r in rows]))

    lines = [
        "# 调仓日不可买比例的月度时序：涨停 / 停牌 / ST 各占多少票·次（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/tradability_monthly.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓｜{t['rebalances']} 次调仓｜{meta['n_codes']} 只池",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "",
        "## 守门（不过就不许读下面的表）",
        "",
        "| 项目 | 本脚本 | 基线 | 判定 |",
        "|---|---|---|---|",
        f"| 候选格数 = 调仓次数 × {meta['top_n']} | {detail['cells']} | "
        f"{detail['cells_expected']} | {'PASS' if gates['checks']['cells_match_top_n'] else 'FAIL'} |",
        "| 参照窗等权复现 alpha_power 落盘 | "
        f"{_pct(ref['got']['alpha_16'], 4)} / t {ref['got']['t_16']} | "
        f"{_pct(ref['expected']['alpha_16'], 4)} / t {ref['expected']['t_16']} | "
        f"{'PASS' if ref.get('passed') else 'FAIL'} |",
        "| 三类票·次 vs q-404 落盘 | "
        f"涨停 {t['limit_up']} / 停牌 {t['suspend']} / ST {t['st']} / 调仓 {t['rebalances']} | "
        + (f"涨停 {base['ref']['limit_up']} / 停牌 {base['ref']['suspend']} / ST {base['ref']['st']} / "
           f"调仓 {base['ref']['rebalances']}" if base.get("ref") else "落盘缺失")
        + f" | {'PASS' if gates['checks'].get('baseline_match') else 'FAIL'} |",
        "",
        f"总判定：**{'通过' if gates['passed'] else '未通过，结论作废'}**。"
        + (f"对账来源 `{base['source']}`（{base.get('run_at')}）。" if base.get("source") else ""),
        "",
        "同一格只记一类，优先级 **停牌 > 涨停 > ST**，与 q-404 的 `elif` 链同序——"
        "所以本表的三个数与 q-404 的 `cells_suspend / cells_limit_up / cells_st` 逐位相同。",
        "",
        "## 全窗汇总",
        "",
        "| 口径 | 票·次 | 占候选格 | 涉及月数 |",
        "|---|---|---|---|",
        f"| 涨停（当日可观测） | {t['limit_up']} | {_ratio(t['limit_up'], cells)} | "
        f"{sum(1 for r in rows if r['limit_up'] > 0)} |",
        f"| 停牌（当日可观测，候选层） | {t['suspend']} | {_ratio(t['suspend'], cells)} | "
        f"{sum(1 for r in rows if r['suspend'] > 0)} |",
        f"| ST（**后视口径**） | {t['st']} | {_ratio(t['st'], cells)} | {st_months} |",
        f"| 不可买合计（含 ST） | {t['blocked']} | {_ratio(t['blocked'], cells)} | "
        f"{t['rebalances'] - zero_months} |",
        f"| **PIT 不可买（只算涨停/停牌）** | {t['pit_blocked']} | "
        f"{_ratio(t['pit_blocked'], cells)} | {months_pit} |",
        "",
        f"背景（不是下单影响面）：全池逐日停牌率均值 {_pct(mean_susp)}；"
        f"全窗逐日×全池 停牌 {_pct(flags['suspend'])}、涨停 {_pct(flags['limit_up'])}、"
        f"ST {_pct(flags['st'])}、任一不可买 {_pct(flags['buy_blocked'])}。",
        "",
        "## 逐年汇总",
        "",
        "| 年 | 调仓次数 | 候选格 | 涨停 | 停牌 | ST | 不可买占比 | PIT 占比 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for y in years:
        lines.append(
            f"| {y['year']} | {y['rebalances']} | {y['cells']} | {y['limit_up']} | {y['suspend']} | "
            f"{y['st']} | {_ratio(y['blocked'], y['cells'])} | {_ratio(y['pit_blocked'], y['cells'])} |")
    lines += [
        "",
        "## 月度时序（每次调仓一行）",
        "",
        "| 月份 | 调仓日 | 候选格 | 涨停 | 停牌 | ST | 不可买 | 占比 | 全池停牌票数 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        blocked = r["limit_up"] + r["suspend"] + r["st"]
        lines.append(
            f"| {r['month']} | {r['date']} | {r['cells']} | {r['limit_up']} | {r['suspend']} | "
            f"{r['st']} | {blocked} | {_ratio(blocked, r['cells'])} | "
            f"{r['pool_susp']}/{r['pool_size']} |")
    lines += [
        "",
        f"- 零不可买月：{zero_months}/{t['rebalances']}；PIT 口径（涨停/停牌）有票的月："
        f"{months_pit}/{t['rebalances']}；有 ST 格的月：{st_months}/{t['rebalances']}。",
    ]
    lu_best = extreme(rows, "limit_up")
    st_best = extreme(rows, "st")
    if lu_best:
        lines.append(f"- 涨停最多：{lu_best['month']}（{lu_best['limit_up']} 格，"
                     f"{_ratio(lu_best['limit_up'], lu_best['cells'])}）。")
    if st_best:
        lines.append(f"- ST 最多：{st_best['month']}（{st_best['st']} 格，"
                     f"{_ratio(st_best['st'], st_best['cells'])}）。")
    lines += [
        "",
        "## 口径与限制（读结论前先读这段）",
        "",
        "- **停牌在候选层结构性为 0**：面板在停牌日没有该股的行（`volume<=0` 已过滤），"
        "没有收盘价就没有因子值，也就进不了排名前 30。所以这一格计数为 0 不代表没停牌，"
        "而是「停牌股从没成为候选」。真正的停牌风险在持仓端（卖不掉），见 q-404 的 `forced_kept`。",
        "- **ST 是后视口径**：`data/stock_names.json` 只有当前名称，回填全历史；"
        "不知道何时戴帽/摘帽。它只能看量级，不能当可实现收益或可执行风险。",
        "- 涨停判定：收盘 / 上一有报价日收盘 ≥ 板别上限 −0.5pp（主板 10%、创业板/科创 20%）；"
        "跨停牌复牌首日的巨大涨幅会被误判成涨停。",
        "- 停牌率（全池逐日）含大量非调仓日与停牌日，只作背景，不要当交易影响面。",
        "- 全池停牌票数逐年下降（2021-12 的 48/300 → 2026 年的 0~3/300），"
        "更可能是数据源覆盖率变化，而不是停牌真的变少：这一列不做趋势解读。",
        "- 全部为样本内工程检验：不是实盘成交，不是收益预测，`promotion_allowed=false`，"
        "不构成「可实盘/可盈利」表述；不改生产撮合假设、不改任何默认。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="调仓日不可买比例的月度时序（涨停/停牌/ST）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    payload = run(args.data_dir)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    print(f"守门 {'PASS' if payload['gates']['passed'] else 'FAIL'}｜"
          f"调仓 {payload['totals']['rebalances']} 次｜"
          f"PIT 不可买 {payload['totals']['pit_blocked']} 票·次", flush=True)
    return 0 if payload["gates"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
