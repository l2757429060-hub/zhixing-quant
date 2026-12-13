"""cadence_obs 双档换手 与 paper_ledger 结算换手 对账（q-478，只读）。

两套换手口径（都写在台账里，谁也不改谁）：

1. ``cadence_obs``（``pipeline/forward_ledger.py``，q-472）
   月度 / 季度两套纸面组合：自然月（季）的**首个观测日**换仓，其余日子持有。
   双边换手 = (进 + 出) / 换仓前只数，30 只全换一遍 = 2.0。

2. ``paper_ledger``（``pipeline/paper_ledger.py``）
   每条信号落一条 30 只等权记录，次一交易日收盘入场、5/20 个交易日到期清仓。
   结算成本按 Σ|Δw| 扣：一轮 = 买 1.0 + 卖 1.0 = 2.0 单位（``ROUND_TRIP_UNITS``）。

两者的**单位在等权池上等价**：每只权重 1/N，Σ|Δw| = (进 + 出)/N，
也就是 cadence 的「双边只数 / 换仓前只数」恰好就是 paper 的 Σ|Δw| 单位。
所以两边的差额不来自单位换算，只来自三处口径：

* 名单口径 —— cadence 用 ``predictions.consensus`` 前 30；paper 用 ``picks``（组合候选）。
  同一交易日两份名单可能不同，重合率决定「换手」里的进出只数。
* 日期口径 —— cadence 落在**观测日**（快照 trade_date）；paper 落在**信号日**，
  且入场是信号日之后的第一个交易日收盘。两边即使同日，兑现日也差 ≥1 个交易日。
* 累计起点 —— cadence 建仓日（inception）换手记 ``null``（没有上一份名单，不是 0），
  累计从第二天起算、缺名单日累计是下界；paper 首条记录同样没有前序 → 重叠换手不可判，
  但它的结算单位从第一条起就是 2.0（建仓 1.0 + 到期清仓 1.0）。

结构性差异（最容易被误当成「口径不一致」的一条）：paper 每条记录**必然清仓**，
所以每期至少 2.0 单位；cadence 只在月初换仓、期内持有，换手只反映名单漂移。
所以先比「cadence 双边换手 vs paper 名单重叠换手」（同量纲），再看
「paper 结算单位（≥2.0/条）」——后者与前者之差是结构造成的，不该记成数据错误。

只读：只读两份台账、只写一份报告；不改 paper 结算与成本口径、不改台账 schema、
不写 ``data/``。两份台账跑前跑后 sha256 必须一致（报告里会自报）。

用法::

    python scripts/cadence_turnover_reconcile.py                    # 写报告
    python scripts/cadence_turnover_reconcile.py --print            # 只打印到 stdout
    python scripts/cadence_turnover_reconcile.py --json out.json    # 机器读
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # 供 --demo 与 pipeline 纯函数同一条代码路径
    sys.path.insert(0, str(PROJECT_ROOT))

CADENCES: tuple[str, ...] = ("monthly", "quarterly")
CADENCE_LABEL = {"monthly": "月度", "quarterly": "季度"}

DEFAULT_FORWARD = PROJECT_ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_PAPER = PROJECT_ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "cadence_turnover_reconcile_2026.md"

#: paper 每条记录的结算换手（Σ|Δw| 单位）：买 1.0 + 到期清仓 1.0。
#: 与 ``pipeline/paper_ledger.ROUND_TRIP_UNITS`` 同源；这里不 import 重模块，
#: 报告里会打印该常量并在单测里断言两者一致。
PAPER_UNITS_PER_RECORD = 2.0
PAPER_UNITS_SOURCE = "pipeline/paper_ledger.py ROUND_TRIP_UNITS=2.0（买 1.0 + 卖 1.0，Σ|Δw| 单位）"

#: 名单对照的最小只数：低于这个只数的名单（夹具/降级行）不参与重合率结论。
MIN_ROSTER_FOR_COMPARE = 10

EXIT_OK = 0
EXIT_BAD_INPUT = 2


class InputError(ValueError):
    """台账不存在 / 不是合法 JSON / 缺 records 列表。"""


# ── 读盘与纯函数工具 ─────────────────────────────────────────────────────────


def load_records(path: Path, label: str) -> list[dict[str, Any]]:
    """读台账 records；结构不对抛 :class:`InputError`，不猜、不补。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"{label}台账不存在: {p}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"{label}台账不是合法 JSON: {p}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise InputError(f"{label}台账缺 records 列表: {p}")
    return [r for r in data["records"] if isinstance(r, dict)]


def sha256_of(path: Path) -> str:
    """整文件 sha256（只读校验用；文件不在盘上记空串）。"""
    p = Path(path)
    if not p.exists():
        return ""
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def _period_key(day: str | None, cadence: str) -> tuple[int, int] | None:
    """换仓周期键：月度=(年,月)，季度=(年,季)；日期非法返回 None。"""
    try:
        d = date.fromisoformat(str(day))
    except (TypeError, ValueError):
        return None
    if cadence == "monthly":
        return d.year, d.month
    return d.year, (d.month - 1) // 3 + 1


def period_label(key: tuple[int, int], cadence: str) -> str:
    return f"{key[0]}-{key[1]:02d}" if cadence == "monthly" else f"{key[0]}Q{key[1]}"


def _dedup_codes(items: Iterable[Any]) -> list[str]:
    """代码去重保序（空串/None 丢弃），与 ``_cadence_basket`` 同口径。"""
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        code = str(item or "").strip()
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(code)
    return out


def _consensus_codes(record: dict[str, Any]) -> list[str]:
    consensus = (record.get("predictions") or {}).get("consensus") or []
    return _dedup_codes(
        item.get("code") for item in consensus if isinstance(item, dict)
    )


def _paper_codes(record: dict[str, Any]) -> list[str]:
    picks = record.get("picks") or []
    return _dedup_codes(p.get("code") for p in picks if isinstance(p, dict))


# ── cadence 侧：换仓事件 ─────────────────────────────────────────────────────


def cadence_events(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """从台账 ``cadence_obs`` 抽换仓事件；同一交易日多行取最后一行。

    「同一日多行取最后一行」与 ``forward_ledger._cadence_history`` 的语义一致：
    幂等键是 ``(trade_date, model_fingerprint)``，同日后写的才是当天最终口径。
    换仓前只数不直接落盘，用「本次持仓只数 + 卖出 − 买入」反算，并用落盘换手交叉核对。
    """
    by_day: dict[str, dict[str, Any]] = {}
    for record in records or []:
        day = str(record.get("trade_date") or "")
        if day:
            by_day[day] = record

    events: list[dict[str, Any]] = []
    for day in sorted(by_day):
        block = by_day[day].get("cadence_obs")
        if not isinstance(block, dict):
            continue
        for cadence in CADENCES:
            arm = (block.get("cadences") or {}).get(cadence)
            if not isinstance(arm, dict):
                continue
            change = arm.get("last_change")
            if not isinstance(change, dict):
                continue
            held = _dedup_codes(arm.get("basket_codes") or [])
            added = _dedup_codes(change.get("added") or [])
            removed = _dedup_codes(change.get("removed") or [])
            prev_n = len(held) + len(removed) - len(added) if held else None
            stored = change.get("turnover_two_sided")
            recomputed = (
                round((len(added) + len(removed)) / prev_n, 4) if prev_n else None
            )
            consistent = True
            if isinstance(stored, (int, float)) and recomputed is not None:
                consistent = abs(float(stored) - recomputed) <= 1e-6
            turnover = recomputed if recomputed is not None else (
                float(stored) if isinstance(stored, (int, float)) else None
            )
            coverage = arm.get("coverage") or {}
            events.append({
                "cadence": cadence,
                "trade_date": day,
                "rebalance_date": str(change.get("date") or "") or None,
                "added": added,
                "removed": removed,
                "prev_n": prev_n,
                "new_n": len(held),
                "turnover": turnover,
                "stored_turnover": stored,
                "consistent": consistent,
                "inception_date": coverage.get("inception_date"),
                "cumulative": (arm.get("turnover_two_sided") or {}).get("cumulative"),
                "cumulative_is_lower_bound": (
                    arm.get("turnover_two_sided") or {}
                ).get("cumulative_is_lower_bound"),
            })
    return events


def cadence_inceptions(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """每档的建仓记录：``coverage.inception_date`` 当天落盘的第一次名单。

    建仓日没有「上一份名单」，换手只能记 null——它不是 0，也不是一次换仓。
    逐期表要把「本期只有建仓」和「本期根本没有 cadence_obs」分成两种归因，
    否则首月会被误判成缺数据。
    """
    by_day: dict[str, dict[str, Any]] = {}
    for record in records or []:
        day = str(record.get("trade_date") or "")
        if day:
            by_day[day] = record

    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for day in sorted(by_day):
        block = by_day[day].get("cadence_obs")
        if not isinstance(block, dict):
            continue
        for cadence in CADENCES:
            arm = (block.get("cadences") or {}).get(cadence)
            if not isinstance(arm, dict):
                continue
            inception = str((arm.get("coverage") or {}).get("inception_date") or "")
            if not inception or (cadence, inception) in seen:
                continue
            seen.add((cadence, inception))
            # 建仓当天的持仓只数：优先取 inception 那行，缺失时退回当前行。
            at = by_day.get(inception) or by_day[day]
            arm_at = ((at.get("cadence_obs") or {}).get("cadences") or {}).get(cadence) or arm
            out.append({
                "cadence": cadence,
                "inception_date": inception,
                "observed_on": day,
                "basket_n": len(_dedup_codes(arm_at.get("basket_codes") or [])),
            })
    return out



# ── paper 侧：记录间重叠换手 + 结算单位 ──────────────────────────────────────


def paper_events(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """paper 台账逐条：与上一条名单的重叠换手（同口径）+ 结算单位（2.0/条）。

    首条没有前序名单：``turnover=None``（不可判，不拿 0 冒充「没换」），
    但结算单位仍是 2.0（建仓 + 到期清仓各 1.0）。同信号日多条取最后一条
    （paper_ledger 的幂等键是 ``(kind, signal_date)``）。
    """
    by_day: dict[str, dict[str, Any]] = {}
    for record in records or []:
        day = str(record.get("signal_date") or "")
        if day:
            by_day[day] = record

    ordered = [by_day[d] for d in sorted(by_day)]
    out: list[dict[str, Any]] = []
    for i, record in enumerate(ordered):
        codes = _paper_codes(record)
        prev = _paper_codes(ordered[i - 1]) if i > 0 else []
        prev_set = set(prev)
        code_set = set(codes)
        added = [c for c in codes if c not in prev_set]
        removed = [c for c in prev if c not in code_set]
        turnover = round((len(added) + len(removed)) / len(prev), 4) if prev else None
        settlements = record.get("settlements") or {}
        out.append({
            "signal_date": str(record.get("signal_date")),
            "n_picks": len(codes),
            "codes": codes,
            "added": added,
            "removed": removed,
            "prev_n": len(prev) or None,
            "turnover": turnover,
            "units": PAPER_UNITS_PER_RECORD if codes else 0.0,
            "settlement_status": {
                k: (v or {}).get("status")
                for k, v in settlements.items() if isinstance(v, dict)
            },
        })
    return out


# ── 名单口径对照（只在两边同日都有名单时才出结论）───────────────────────────


def roster_comparison(
    forward_records: Sequence[dict[str, Any]],
    paper_records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """同日名单对照：cadence 用的 consensus 前 30 vs paper picks 前 30。

    只数低于 ``MIN_ROSTER_FOR_COMPARE`` 的一侧标 ``comparable=False``：
    夹具/降级行能算出重合率，但那不是名单口径的结论，不能当证据。
    """
    by_day: dict[str, dict[str, Any]] = {}
    for record in forward_records or []:
        day = str(record.get("trade_date") or "")
        if day:
            by_day[day] = record
    paper_by_day = {e["signal_date"]: e["codes"] for e in paper_events(paper_records)}

    rows: list[dict[str, Any]] = []
    for day in sorted(set(by_day) & set(paper_by_day)):
        cons = _consensus_codes(by_day[day])[:30]
        paper = paper_by_day[day][:30]
        cons_set, paper_set = set(cons), set(paper)
        overlap = cons_set & paper_set
        rows.append({
            "date": day,
            "cadence_n": len(cons),
            "cadence_source": "predictions.consensus[:30]",
            "paper_n": len(paper),
            "overlap": len(overlap),
            "only_cadence": sorted(cons_set - paper_set),
            "only_paper": sorted(paper_set - cons_set),
            "comparable": (
                len(cons) >= MIN_ROSTER_FOR_COMPARE
                and len(paper) >= MIN_ROSTER_FOR_COMPARE
            ),
        })
    return rows


# ── 主对账 ───────────────────────────────────────────────────────────────────


def _attributions(
    evs: list[dict[str, Any]],
    incs: list[dict[str, Any]],
    pevs: list[dict[str, Any]],
    c_turn: float | None,
    p_turn: float | None,
    p_units: float | None,
    roster_rows: Sequence[dict[str, Any]],
) -> list[str]:
    """逐期归因码（稳定顺序，一条一行；无差异就不写）。"""
    codes: list[str] = []
    if incs and not evs:
        inc_dates = "、".join(i["inception_date"] for i in incs)
        codes.append(
            f"INCEPTION_ONLY_IN_PERIOD：本期只有建仓（{inc_dates}），期内无换仓 → "
            "换手 0.0000（建仓日 null 不计）"
        )
    if not evs and not incs:
        codes.append("MISSING_CADENCE_OBS：本期台账无 cadence_obs 记录（不是换手 0）")
    if pevs and p_turn is None:
        codes.append("PAPER_NO_PRIOR：本期首条 paper 记录无前序名单，重叠换手不可判")
    if not pevs:
        codes.append("MISSING_PAPER_RECORD：本期 paper 台账无记录")
    if len(evs) > 1:
        codes.append(f"MULTI_REBALANCE_IN_PERIOD：本期 {len(evs)} 次换仓，换手为合计")
    if evs and pevs:
        c_dates = [e["rebalance_date"] or e["trade_date"] for e in evs]
        p_dates = [p["signal_date"] for p in pevs]
        try:
            offset = (
                date.fromisoformat(max(p_dates)) - date.fromisoformat(min(c_dates))
            ).days
        except ValueError:
            offset = None
        if offset:
            codes.append(
                f"DATE_OFFSET_{abs(offset)}D：cadence 换仓 {min(c_dates)} vs "
                f"paper 信号 {max(p_dates)}（paper 还要等次一交易日收盘入场）"
            )
    if c_turn is not None and p_turn is not None and abs(c_turn - p_turn) > 1e-9:
        diff = round(c_turn - p_turn, 4)
        if c_turn == 0 and p_turn > 0:
            codes.append(
                f"STRUCTURE_PAPER_RERANKS_CADENCE_HOLDS：cadence 期内持有（0），"
                f"paper 期内仍在换名单（{p_turn:.4f}）——每条新信号都重选，cadence 按规则按住"
            )
        else:
            codes.append(
                f"DIFF_{diff:+.4f}：名单/日期口径未尽消，按 §5.1/§5.2 逐条核（差额照记，不摊平）"
            )
    if p_units is not None:
        if p_turn is None:
            codes.append(
                f"PAPER_UNITS_WITHOUT_OVERLAP：{int(len(pevs))} 条各 2.00 单位（含首条），"
                "无前序可比重叠换手，结构差无法按条分摊"
            )
        elif p_units - p_turn > 1e-9:
            first_n = sum(1 for p in pevs if p["turnover"] is None)
            excess = round(p_units - p_turn, 4)
            rest = round(excess - PAPER_UNITS_PER_RECORD * first_n, 4)
            codes.append(
                f"STRUCTURE_SETTLE_FULL_LIQUIDATION：paper 结算 {p_units:.2f} 单位 "
                f"= 2.00×{len(pevs)} 条；首条 {first_n} 条无前序占 "
                f"{PAPER_UNITS_PER_RECORD * first_n:.2f}，其余 {len(pevs) - first_n} 条"
                f"共比重叠换手多 {rest:+.4f}（到期必清仓，cadence 是持有）"
            )
    if evs and pevs:
        relevant = [r for r in roster_rows if r["comparable"]]
        if roster_rows and not relevant:
            codes.append(
                "ROSTER_NOT_COMPARABLE：同日名单只数不足"
                f" {MIN_ROSTER_FOR_COMPARE} 只（夹具/降级行），重合率不作结论"
            )
    if any(not e["consistent"] for e in evs):
        codes.append("CADENCE_TURNOVER_INCONSISTENT：落盘换手与名单进出一致性校验不符")
    return codes


def reconcile(
    forward_records: Sequence[dict[str, Any]],
    paper_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """把两份台账拼成逐期对照行 + 名单/日期/起点三张归因表。"""
    ce = cadence_events(forward_records)
    ci = cadence_inceptions(forward_records)
    pe = paper_events(paper_records)
    roster = roster_comparison(forward_records, paper_records)

    rows: list[dict[str, Any]] = []
    for cadence in CADENCES:
        c_by_period: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for ev in ce:
            if ev["cadence"] != cadence:
                continue
            key = _period_key(ev["rebalance_date"] or ev["trade_date"], cadence)
            if key:
                c_by_period.setdefault(key, []).append(ev)
        i_by_period: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for inc in ci:
            if inc["cadence"] != cadence:
                continue
            key = _period_key(inc["inception_date"], cadence)
            if key:
                i_by_period.setdefault(key, []).append(inc)
        p_by_period: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for p in pe:
            key = _period_key(p["signal_date"], cadence)
            if key:
                p_by_period.setdefault(key, []).append(p)

        for key in sorted(set(c_by_period) | set(i_by_period) | set(p_by_period)):
            evs = c_by_period.get(key, [])
            incs = i_by_period.get(key, [])
            pevs = p_by_period.get(key, [])
            c_turn: float | None = None
            if evs and all(isinstance(e["turnover"], (int, float)) for e in evs):
                c_turn = round(sum(float(e["turnover"]) for e in evs), 4)
            elif incs:
                # 本期只有建仓、期内无换仓：持有期换手是 0；建仓日 null 不摊进来。
                c_turn = 0.0
            p_turn: float | None = None
            if any(isinstance(p["turnover"], (int, float)) for p in pevs):
                p_turn = round(
                    sum(float(p["turnover"]) for p in pevs
                        if isinstance(p["turnover"], (int, float))),
                    4,
                )
            p_units: float | None = round(sum(float(p["units"]) for p in pevs), 4) if pevs else None
            gaps = {
                "cadence_minus_paper_overlap": (
                    round(c_turn - p_turn, 4)
                    if c_turn is not None and p_turn is not None else None
                ),
                "paper_units_minus_paper_overlap": (
                    round(p_units - p_turn, 4)
                    if p_units is not None and p_turn is not None else None
                ),
            }
            rows.append({
                "cadence": cadence,
                "label": period_label(key, cadence),
                "cadence_turnover": c_turn,
                "cadence_rebalance_dates": [
                    e["rebalance_date"] or e["trade_date"] for e in evs
                ],
                "cadence_inception_dates": [i["inception_date"] for i in incs],
                "cadence_inception_basket_n": [i["basket_n"] for i in incs],
                "cadence_prev_n": evs[0]["prev_n"] if evs else None,
                "cadence_new_n": evs[0]["new_n"] if evs else None,
                "paper_overlap_turnover": p_turn,
                "paper_units": p_units,
                "paper_records": len(pevs),
                "paper_signal_dates": [p["signal_date"] for p in pevs],
                "gaps": gaps,
                "attributions": _attributions(
                    evs, incs, pevs, c_turn, p_turn, p_units, roster,
                ),
            })

    return {
        "cadence_events": ce,
        "cadence_inceptions": ci,
        "paper_events": pe,
        "rows": rows,
        "roster": roster,
        "state": _state(forward_records, paper_records, ce, ci, pe),
        "inputs": {
            "forward_records": len(forward_records),
            "paper_records": len(paper_records),
            "forward_with_cadence_obs": sum(
                1 for r in forward_records if isinstance(r.get("cadence_obs"), dict)
            ),
        },
    }


def _state(
    forward_records: Sequence[dict[str, Any]],
    paper_records: Sequence[dict[str, Any]],
    ce: Sequence[dict[str, Any]],
    ci: Sequence[dict[str, Any]],
    pe: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """两侧台账现状摘要（日期范围、只数、缺口原因）。"""
    f_days = sorted({str(r.get("trade_date")) for r in forward_records
                     if r.get("trade_date")})
    p_days = sorted({str(r.get("signal_date")) for r in paper_records
                     if r.get("signal_date")})
    cons_ns = [len(_consensus_codes(r)) for r in forward_records]
    picks_ns = [len(_paper_codes(r)) for r in paper_records]
    return {
        "forward_days": f_days,
        "paper_days": p_days,
        "forward_consensus_min": min(cons_ns) if cons_ns else None,
        "forward_consensus_max": max(cons_ns) if cons_ns else None,
        "paper_picks_min": min(picks_ns) if picks_ns else None,
        "paper_picks_max": max(picks_ns) if picks_ns else None,
        "forward_with_cadence_obs": sum(
            1 for r in forward_records if isinstance(r.get("cadence_obs"), dict)
        ),
        "cadence_event_count": len(ce),
        "paper_record_count": len(pe),
        "cadence_inception": {
            cadence: sorted({
                str(i["inception_date"]) for i in ci if i["cadence"] == cadence
            })
            for cadence in CADENCES
        },
    }


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cadence 双档换手 vs paper 结算换手对账（只读）")
    parser.add_argument("--forward", default=str(DEFAULT_FORWARD))
    parser.add_argument("--paper", default=str(DEFAULT_PAPER))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--json", default="", help="另存机器读 JSON（可选）")
    parser.add_argument("--print", dest="to_stdout", action="store_true")
    parser.add_argument("--no-demo", action="store_true", help="不渲染合成样本预演")
    args = parser.parse_args(argv)

    forward_path, paper_path = Path(args.forward), Path(args.paper)
    forward_sha, paper_sha = sha256_of(forward_path), sha256_of(paper_path)
    try:
        forward = load_records(forward_path, "forward")
        paper = load_records(paper_path, "paper")
    except InputError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    result = reconcile(forward, paper)
    from scripts.cadence_turnover_report import _demo_ledgers, render

    demo = None if args.no_demo else reconcile(*_demo_ledgers())
    if demo:
        result["demo"] = {"rows": demo["rows"], "state": demo["state"]}

    report = render(result, forward_path, paper_path, forward_sha, paper_sha, demo)
    if args.to_stdout:
        print(report)
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"写入 {out}")
    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        print(f"写入 {out_json}")
    print(
        f"对账：forward {len(forward)} 行（cadence_obs "
        f"{result['inputs']['forward_with_cadence_obs']} 行）、paper {len(paper)} 条、"
        f"换仓事件 {result['state']['cadence_event_count']} 个、逐期行 {len(result['rows'])} 条"
    )
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
