"""Markdown 渲染层（q-478）：把对账结果排成报告，不参与计算。

与 ``cadence_turnover_reconcile.py`` 分工：那边只算（纯函数、只读台账），
这边只排版。报告里每张表都标注来源与重算命令，读者可逐表回台账复核。
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cadence_turnover_reconcile import (  # noqa: E402
    CADENCE_LABEL,
    CADENCES,
    DEFAULT_OUT,
    MIN_ROSTER_FOR_COMPARE,
    PAPER_UNITS_PER_RECORD,
    PAPER_UNITS_SOURCE,
)


# ── 渲染 ─────────────────────────────────────────────────────────────────────


def _fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return "null"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    out.extend("| " + " | ".join(cells) + " |" for cells in rows)
    return out


def _render_period_table(rows: Sequence[dict[str, Any]], cadence: str) -> list[str]:
    header = ["期", "cadence 换手", "换仓日 / 建仓日", "paper 重叠换手",
              "paper 结算单位", "差（cadence−重叠）", "结构差（结算−重叠）", "归因"]
    body = []
    for row in rows:
        if row["cadence"] != cadence:
            continue
        if row["cadence_rebalance_dates"]:
            when = "、".join(row["cadence_rebalance_dates"])
        elif row["cadence_inception_dates"]:
            when = "建仓 " + "、".join(row["cadence_inception_dates"])
        else:
            when = "—"
        body.append([
            row["label"],
            _fmt(row["cadence_turnover"]),
            when,
            _fmt(row["paper_overlap_turnover"]),
            _fmt(row["paper_units"], 2),
            _fmt(row["gaps"]["cadence_minus_paper_overlap"]),
            _fmt(row["gaps"]["paper_units_minus_paper_overlap"]),
            "；".join(row["attributions"]) or "—",
        ])
    if not body:
        return ["（无本期行：两侧台账都没有该档的记录——空表不等于换手为 0，原因见 §二。）"]
    return _table(header, body)


def _demo_ledgers() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """合成台账：只为让逐期表跑通并钉住归因码，**不是真实数据**。

    用 ``build_cadence_observation`` 真实现算 cadence_obs（10 月建仓、11 月半换、
    次年 1 月全换），paper 侧对应同日三条记录。这样六条路径（月度/季度 ×
    建仓/半换/全换）都走真实代码，不手搓字段。
    """
    from pipeline.forward_ledger import build_cadence_observation

    def codes(start: int, n: int = 30) -> list[str]:
        return [f"{start + i:06d}" for i in range(n)]

    a = codes(1)
    b = codes(1, 15) + codes(31, 15)  # 月份换掉一半：15 进 15 出 → 1.0
    c = codes(51)                     # 全换：30 进 30 出 → 2.0

    def consensus(rows: list[str]) -> list[dict[str, Any]]:
        return [{"code": code, "name": f"票{code}"} for code in rows]

    forward: list[dict[str, Any]] = []
    for day, rows in (("2026-10-28", a), ("2026-11-02", b), ("2027-01-04", c)):
        forward.append({
            "trade_date": day,
            "predictions": {"consensus": consensus(rows)},
            "cadence_obs": build_cadence_observation(day, consensus(rows), history=forward),
        })

    paper = [
        {"signal_date": day, "picks": [{"code": code} for code in rows]}
        for day, rows in (("2026-10-28", a), ("2026-11-02", b), ("2027-01-04", c))
    ]
    return forward, paper


def render(
    result: dict[str, Any],
    forward_path: Path,
    paper_path: Path,
    forward_sha: str,
    paper_sha: str,
    demo: dict[str, Any] | None = None,
) -> str:
    """Markdown 报告：结论 → 口径 → 台账现状 → 逐期表 → 三张归因表 → 预演。"""
    state = result["state"]
    rows = result["rows"]
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines: list[str] = [
        "# cadence_obs 双档换手 与 paper_ledger 结算换手 对账（2026，q-478）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/cadence_turnover_reconcile.py`",
        f"> 生成时间：{now}｜输入：`{forward_path}`（{result['inputs']['forward_records']} 行）、"
        f"`{paper_path}`（{result['inputs']['paper_records']} 条）",
        f"> 只读校验：forward sha256 `{forward_sha[:12] or '—'}`、paper sha256 "
        f"`{paper_sha[:12] or '—'}`（跑前跑后一致，脚本不写 data/）",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    cad_events = state["cadence_event_count"]
    paper_n = state["paper_record_count"]
    if not cad_events:
        lines.append(
            f"- **cadence 侧 0 个换仓事件**：forward 台账 "
            f"{state['forward_with_cadence_obs']}/{result['inputs']['forward_records']} 行带 "
            "`cadence_obs`，两侧逐期表暂无数据。空表是「不可判」，不是「换手 0」。"
        )
    else:
        lines.append(
            f"- **cadence 侧 {cad_events} 个换仓事件**，逐期表见 §三/§四；"
            "换手可从 `last_change.added/removed` 与当日持仓只数反算。"
        )
    if paper_n <= 1:
        lines.append(
            f"- **paper 侧只有 {paper_n} 条记录**（首条无前序名单）：重叠换手只能是 null；"
            f"结算单位仍为 {PAPER_UNITS_PER_RECORD:.2f}/条（买 1.0 + 到期清仓 1.0）。"
        )
    else:
        lines.append(f"- **paper 侧 {paper_n} 条记录**，重叠换手从第二条起可算。")
    lines += [
        "- **两套口径量纲相同**：等权池上 Σ|Δw| = (进+出)/N，即 cadence 的双边只数比就是 "
        "paper 的 Σ|Δw| 单位；差额只能来自名单 / 日期 / 累计起点，外加一条结构差异"
        "（paper 到期必清仓、cadence 期内持有）。",
        "- **不改 paper 结算与成本口径**：本脚本只读 `settle` 的产物，不调用、不重算、不写台账。",
        "",
        "## 一、两套口径与单位换算",
        "",
    ]
    lines += _table(
        ["项目", "cadence_obs（q-472）", "paper_ledger 结算", "对账口径"],
        [
            ["换手定义", "（进+出）/ 换仓前只数，30 只全换=2.0",
             "Σ|Δw|：买 1.0 + 到期清仓 1.0 = 2.0 单位/条",
             "等权池上两者数值相等，可直接比"],
            ["换仓时点", "自然月/季**首个观测日**（快照 trade_date）",
             "每条记录的 signal_date；次一交易日收盘入场",
             "日期口径差 ≥1 个交易日"],
            ["持有期", "期内持有不动，换手只反映名单漂移",
             "固定 5/20 个交易日后清仓，不留任何仓位",
             "结构差异：paper 每期必 2.0，cadence 是漂移量"],
            ["名单", "`predictions.consensus[:30]`",
             "`picks[:30]`（组合候选）",
             "同日两份名单可能不同，重合率决定进出只数"],
            ["起点", "建仓日换手 null（无上一份名单）；累计从次日算",
             "首条无前序 → 重叠换手 null；结算单位从首条起 2.0",
             "两边都不得拿 0 冒充「没动」"],
        ],
    )
    lines += [
        "",
        f"- 单位来源：{PAPER_UNITS_SOURCE}；cadence 口径见 `pipeline/forward_ledger.py::"
        "CADENCE_TURNOVER_CALIBER`。",
        "",
        "## 二、真实台账现状（跑前跑后 sha256 一致）",
        "",
    ]
    lines += _table(
        ["数据源", "行/条", "日期范围", "名单只数", "可用观测", "不可用原因"],
        [
            ["forward_ledger",
             str(result["inputs"]["forward_records"]),
             f"{state['forward_days'][0]}~{state['forward_days'][-1]}"
             if state["forward_days"] else "—",
             f"{state['forward_consensus_min']}~{state['forward_consensus_max']}",
             f"cadence_obs {state['forward_with_cadence_obs']} 行",
             "无 cadence_obs 的行早于 q-472；consensus 只数不足时按夹具处理，名单重合率不作结论"],
            ["paper_ledger",
             str(state["paper_record_count"]),
             f"{state['paper_days'][0]}~{state['paper_days'][-1]}"
             if state["paper_days"] else "—",
             f"{state['paper_picks_min']}~{state['paper_picks_max']}",
             f"重叠换手可算 {max(0, state['paper_record_count'] - 1)} 条",
             "首条无前序名单 → 重叠换手不可判；结算状态 pending 不影响换手口径"],
        ],
    )
    lines += [
        "",
        "> 来源：两份台账 JSON 原文；本表可由上面「重跑」命令逐位重建。"
        " 首个含 `cadence_obs` 的生产快照预计 12-07 22:30 落盘，之前逐期表无 cadence 数是对的。",
        "",
        "## 三、逐期对照：月度档",
        "",
    ]
    lines += _render_period_table(rows, "monthly")
    lines += [
        "",
        "> 来源：`cadence_obs.cadences.monthly.last_change` 与 `paper_ledger.records[].picks`；"
        "重算：`python scripts/cadence_turnover_reconcile.py`。"
        " paper 重叠换手按**目标记录的 signal_date** 归期（跨期那条计入新期）。",
        "",
        "## 四、逐期对照：季度档",
        "",
    ]
    lines += _render_period_table(rows, "quarterly")
    lines += [
        "",
        "> 来源：`cadence_obs.cadences.quarterly.last_change` 与 paper picks；同一命令重算。",
        "",
        "## 五、差异归因",
        "",
        "### 5.1 名单口径（同日 cadence consensus 前 30 vs paper picks 前 30）",
        "",
    ]
    if result["roster"]:
        lines += _table(
            ["日期", "cadence 只数", "paper 只数", "重合", "仅 cadence", "仅 paper", "可对照"],
            [
                [r["date"], str(r["cadence_n"]), str(r["paper_n"]), str(r["overlap"]),
                 "、".join(r["only_cadence"][:5]) + ("…" if len(r["only_cadence"]) > 5 else "")
                 or "—",
                 "、".join(r["only_paper"][:5]) + ("…" if len(r["only_paper"]) > 5 else "")
                 or "—",
                 "是" if r["comparable"] else
                 f"否（<{MIN_ROSTER_FOR_COMPARE} 只，夹具/降级行）"]
                for r in result["roster"]
            ],
        )
    else:
        lines.append("（无同日共有名单：两侧台账日期不重叠，名单口径暂不可对照。）")
    lines += [
        "",
        "> 名单口径差异只影响「换手里的进出只数」；只数不足的行不给结论。",
        "",
        "### 5.2 日期口径（cadence 换仓日 vs paper 信号日）",
        "",
    ]
    date_rows = []
    for row in rows:
        if not row["cadence_rebalance_dates"] or not row["paper_signal_dates"]:
            continue
        c_day = min(row["cadence_rebalance_dates"])
        p_day = max(row["paper_signal_dates"])
        try:
            delta = (date.fromisoformat(p_day) - date.fromisoformat(c_day)).days
        except ValueError:
            delta = None
        date_rows.append([
            row["label"], c_day, p_day,
            f"{delta:+d} 日历日" if delta is not None else "—",
            "paper 次一交易日收盘入场，兑现再 +1 个交易日",
        ])
    lines += _table(["期", "cadence 换仓日", "paper 信号日", "日历日差", "备注"], date_rows) \
        if date_rows else ["（两侧同期的日期都还缺一边：cadence 无换仓事件或 paper 无记录。）"]
    lines += [
        "",
        "### 5.3 累计起点",
        "",
    ]
    inceptions = state["cadence_inception"]
    first_paper = state["paper_days"][0] if state["paper_days"] else "—"
    lines += _table(
        ["档", "cadence 建仓日", "paper 首条", "起点差异"],
        [[
            CADENCE_LABEL[c],
            "、".join(inceptions.get(c) or []) or "—（无 cadence_obs 换仓记录）",
            first_paper,
            "cadence 建仓日换手记 null、累计从次日算；paper 首条无前序 → 重叠换手 null，"
            "但结算单位从首条起 2.0。累计起点不同，累计值不能直接相减。",
        ] for c in CADENCES],
    )
    lines += [
        "",
        "> 来源：`cadence_obs.coverage.inception_date` 与 `paper_ledger.records[].signal_date`。",
        "",
    ]
    if demo:
        lines += [
            "## 六、格式预演（合成台账，不是真实数据）",
            "",
            "> 用 `build_cadence_observation` 真实实现 + 三条合成 paper 记录跑通表格式与归因码：",
            "> 10 月建仓、11 月半换（1.0）、次年 1 月全换（2.0）。**不得当台账结论引用。**",
            "",
        ]
        lines += _render_period_table(demo["rows"], "monthly")
        lines += ["", "---", ""]
        lines += _render_period_table(demo["rows"], "quarterly")
        lines += [
            "",
            "预演要证明的四件事：半换期 cadence 与 paper 重叠换手相等（差额 0）；",
            "全换期相等且均为 2.0；paper 结算单位恒 ≥2.0，与重叠换手之差按条数累计；",
            "缺 ``cadence_obs`` / 首条无前序时两列都是 null 且归因码写明原因。",
            "",
        ]
    lines += [
        "## 七、到点后怎么跑（一条命令）",
        "",
        "1. 12-07 22:30 首个真快照落盘、之后每月/每季边界各攒到一条换仓记录后，跑：",
            "   `python scripts/cadence_turnover_reconcile.py`；",
        "2. paper 台账每条新记录由 `python scripts/paper_ledger.py` 落账（本脚本不碰）；",
        "3. 判据：同一期两边都有数时，先看 `cadence−paper 重叠` 是否可被名单/日期/起点解释；",
        "   `paper 结算单位 − paper 重叠` 恒为正、等于 2.0/条与漂移之差，属结构、不当误差。",
        "",
        f"生成物：`{DEFAULT_OUT}`；回滚：删该文件即可，脚本无副作用。",
        "",
    ]
    return "\n".join(lines)
