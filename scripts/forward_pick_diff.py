"""前瞻快照「名单 + 分数」逐位比对器（只读，q-626 准备件）。

用途：22:30 首条 forward 快照落盘后，用一条命令回答「台账里的名单和分数，
跟存档里的 selection 是不是同一份」——只比对，不重算，不写任何文件。

判定口径（写死，运行时不许放宽）：
- 名单：集合必须相等（少一只/多一只都 FAIL）；集合相等时顺序必须逐位相同
  （rank 顺序错位 = 消费方拿到的 top-N 排序变了）。
- 分数：composite_score 相对差 |a-b|/max(|a|,1e-9) 必须 < 1e-6；
  超过即 FAIL，并列出 code / 两侧分数 / 相对差。
- 输入：selection 文件、快照记录、predictions.consensus 任一缺失或为空
  → NOT_READY（rc=3），不拿「0 条重合」冒充「全部一致」。
- 任一 pick 缺 composite_score → NOT_READY：分数缺了就无法验证，不编造。

退出码：0 PASS / 1 FAIL / 3 NOT_READY

用法：
    python scripts/forward_pick_diff.py --selection <selection.json> \
        --snapshot data/reports/forward_ledger/daily_snapshots.json [--record-index 0]
    python scripts/forward_pick_diff.py --selection ... --snapshot ... --trade-date 2026-12-07
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

TOL_DEFAULT = 1e-6
NOT_READY = 3
LEDGER_DEFAULT = "data/reports/forward_ledger/daily_snapshots.json"
SELECTION_ROOT = "data/reports/selections"


class NotReady(Exception):
    """输入不可用（缺文件/缺段/空名单），不是「比对失败」。"""


@dataclass
class Pick:
    code: str
    name: str = ""
    score: Optional[float] = None


@dataclass
class DiffResult:
    selection_path: str
    snapshot_path: str
    record_meta: dict
    selection_meta: dict
    picks_sel: List[Pick]
    picks_snap: List[Pick]
    missing: List[str] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)
    order_issues: List[str] = field(default_factory=list)
    score_issues: List[str] = field(default_factory=list)
    score_missing: List[str] = field(default_factory=list)
    duplicates: List[str] = field(default_factory=list)
    date_issue: str = ""
    ready_error: str = ""

    @property
    def verdict(self) -> str:
        if self.ready_error:
            return "NOT_READY"
        if self.missing or self.extra or self.order_issues or self.score_issues \
                or self.score_missing or self.duplicates or self.date_issue:
            return "FAIL"
        return "PASS"

    @property
    def rc(self) -> int:
        return {"PASS": 0, "FAIL": 1, "NOT_READY": NOT_READY}[self.verdict]


def _entry_from_selection(item: dict) -> Pick:
    score = item.get("composite_score", item.get("score"))
    return Pick(code=str(item.get("code", "")).zfill(6), name=str(item.get("name", "")),
                score=float(score) if score is not None else None)


def load_selection(path: str) -> tuple:
    p = Path(path)
    if not p.is_file():
        raise NotReady(f"selection 文件不存在：{path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NotReady(f"selection 读取失败：{type(exc).__name__}: {exc}") from exc
    rows = data.get("consensus") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise NotReady("selection 缺 consensus 或为空")
    meta = {
        "timestamp": data.get("timestamp", ""),
        "signal_date": (data.get("evaluation_metadata") or {}).get("signal_date", ""),
    }
    return meta, [_entry_from_selection(x) for x in rows]


def _iter_records(data) -> List[dict]:
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return data["records"]
    if isinstance(data, dict) and data.get("record_type"):
        return [data]
    return []


def load_snapshot(path: str, record_index: int = -1,
                  trade_date: str = "") -> tuple:
    p = Path(path)
    if not p.is_file():
        raise NotReady(f"快照文件不存在：{path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise NotReady(f"快照读取失败：{type(exc).__name__}: {exc}") from exc
    records = _iter_records(data)
    if not records:
        raise NotReady("快照文件里没有任何 daily_forecast_snapshot 记录")
    if trade_date:
        records = [r for r in records if r.get("trade_date") == trade_date]
        if not records:
            raise NotReady(f"台账无 trade_date={trade_date} 的记录（22:30 前属正常）")
        if len(records) > 1:
            raise NotReady(f"trade_date={trade_date} 命中 {len(records)} 条，无法唯一定位，请用 --record-index")
        record = records[0]
    else:
        record = records[record_index]
    rows = (record.get("predictions") or {}).get("consensus")
    if not isinstance(rows, list) or not rows:
        raise NotReady("快照记录的 predictions.consensus 缺失或为空")
    meta = {
        "trade_date": record.get("trade_date", ""),
        "backfill": record.get("backfill"),
        "source_archive": record.get("source_archive", ""),
        "run_id": record.get("run_id", ""),
        "record_index": records.index(record),
    }
    picks = [Pick(code=str(x.get("code", "")).zfill(6), name=str(x.get("name", "")),
                  score=(float(x["composite_score"]) if x.get("composite_score") is not None else None))
             for x in rows]
    return meta, picks


def diff(selection_path: str, snapshot_path: str, record_index: int = -1,
         trade_date: str = "", tol: float = TOL_DEFAULT) -> DiffResult:
    try:
        sel_meta, sel_picks = load_selection(selection_path)
        snap_meta, snap_picks = load_snapshot(snapshot_path, record_index, trade_date)
    except NotReady as exc:
        return DiffResult(selection_path, snapshot_path, {}, {}, [], [],
                          ready_error=str(exc))
    res = DiffResult(selection_path, snapshot_path, snap_meta, sel_meta,
                     sel_picks, snap_picks)

    sd = (sel_meta.get("signal_date") or "").strip()
    td = (snap_meta.get("trade_date") or "").strip()
    if sd and td and sd != td:
        res.date_issue = f"交易日不一致：selection signal_date={sd} 快照 trade_date={td}"

    for label, picks in (("selection", sel_picks), ("snapshot", snap_picks)):
        seen = {}
        for pick in picks:
            seen[pick.code] = seen.get(pick.code, 0) + 1
        dup = [c for c, n in seen.items() if n > 1]
        if dup:
            res.duplicates.append(f"{label} 重复代码：{','.join(sorted(dup))}")

    sel_codes = [p.code for p in sel_picks]
    snap_codes = [p.code for p in snap_picks]
    only_sel = [c for c in sel_codes if c not in snap_codes]
    only_snap = [c for c in snap_codes if c not in sel_codes]
    if only_sel:
        res.missing.append(f"少 {len(only_sel)} 只（selection 有、快照无）：{','.join(only_sel)}")
    if only_snap:
        res.extra.append(f"多 {len(only_snap)} 只（快照有、selection 无）：{','.join(only_snap)}")

    common = min(len(sel_codes), len(snap_codes))
    if not only_sel and not only_snap:
        # 集合一致才逐位判顺序；集合不同时顺序差是缺/多的副产物，不重复报
        for i in range(common):
            if sel_codes[i] != snap_codes[i]:
                res.order_issues.append(
                    f"第 {i + 1} 位：selection={sel_codes[i]} 快照={snap_codes[i]}")

    for i, pick in enumerate(sel_picks):
        if pick.score is None:
            res.score_missing.append(f"{pick.code}（selection 无 composite_score）")
            continue
        if i >= len(snap_picks):
            continue
        other = snap_picks[i]
        if other.code != pick.code:
            continue  # 顺序问题已单列
        if other.score is None:
            res.score_missing.append(f"{other.code}（快照无 composite_score）")
            continue
        rel = abs(pick.score - other.score) / max(abs(pick.score), 1e-9)
        if rel > tol:
            res.score_issues.append(
                f"{pick.code} selection={pick.score:g} 快照={other.score:g} 相对差={rel:.3g}")
    return res


def render(res: DiffResult) -> str:
    lines = ["# 名单/分数逐位比对（只读）", ""]
    lines.append(f"- selection：`{res.selection_path}`"
                 + (f"（timestamp={res.selection_meta.get('timestamp')}，"
                    f"signal_date={res.selection_meta.get('signal_date')}）"
                    if res.selection_meta else ""))
    lines.append(f"- snapshot：`{res.snapshot_path}`"
                 + (f"（trade_date={res.record_meta['trade_date']}，"
                    f"backfill={res.record_meta['backfill']}，"
                    f"run_id={res.record_meta['run_id']}）" if res.record_meta else ""))
    if res.ready_error:
        lines.append(f"- NOT_READY：{res.ready_error}")
        lines.append("")
        lines.append("VERDICT NOT_READY｜输入不可用，未做任何比对，不编造重合率。")
        return "\n".join(lines)
    lines.append(f"- 名单条数：selection={len(res.picks_sel)} 快照={len(res.picks_snap)}")
    lines.append("")
    lines.append("| # | code | name | selection 分 | 快照分 | 相对差 | 状态 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for i in range(max(len(res.picks_sel), len(res.picks_snap))):
        a = res.picks_sel[i] if i < len(res.picks_sel) else None
        b = res.picks_snap[i] if i < len(res.picks_snap) else None
        code = (a or b).code
        name = (a or b).name
        a_s = f"{a.score:g}" if a and a.score is not None else "—"
        b_s = f"{b.score:g}" if b and b.score is not None else "—"
        if a and b and a.score is not None and b.score is not None:
            rel = abs(a.score - b.score) / max(abs(a.score), 1e-9)
            rel_s = f"{rel:.3g}"
            state = "PASS" if rel <= TOL_DEFAULT else "FAIL"
        else:
            rel_s = "—"
            state = "NOT_READY" if (a is None or b is None) else "FAIL"
        if a is None or b is None:
            code += "（单侧缺失）"
        lines.append(f"| {i + 1} | {code} | {name} | {a_s} | {b_s} | {rel_s} | {state} |")
    lines.append("")
    lines.append(f"VERDICT {res.verdict}")
    for group in ([res.date_issue] if res.date_issue else [], res.missing, res.extra,
                  res.order_issues, res.score_issues, res.score_missing, res.duplicates):
        lines.extend(f"- {msg}" for msg in group)
    return "\n".join(lines)


def latest_selection(root: str = SELECTION_ROOT) -> str:
    """取最新一份存档 selection（目录名即时间戳），找不到就抛 NotReady。"""
    base = Path(root)
    dirs = sorted([p for p in base.glob("*/selection.json") if p.is_file()],
                  key=lambda p: p.parent.name)
    if not dirs:
        raise NotReady(f"{root} 下没有可用的 selection.json")
    return str(dirs[-1])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="名单/分数逐位比对（只读）")
    ap.add_argument("--selection", default="", help="存档 selection.json；缺省配合 --latest")
    ap.add_argument("--latest", action="store_true", help="取 data/reports/selections 下最新一份")
    ap.add_argument("--snapshot", default=LEDGER_DEFAULT)
    ap.add_argument("--record-index", type=int, default=-1)
    ap.add_argument("--trade-date", default="")
    ap.add_argument("--tol", type=float, default=TOL_DEFAULT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    selection = args.selection
    if not selection and args.latest:
        try:
            selection = latest_selection()
        except NotReady as exc:
            payload = {"verdict": "NOT_READY", "rc": NOT_READY, "ready_error": str(exc)}
            print(json.dumps(payload, ensure_ascii=False) if args.json
                  else f"VERDICT NOT_READY｜{exc}")
            return NOT_READY
    if not selection:
        ap.error("需要 --selection <path> 或 --latest")
    res = diff(selection, args.snapshot, args.record_index, args.trade_date, args.tol)
    if args.json:
        print(json.dumps({
            "verdict": res.verdict, "rc": res.rc,
            "record": res.record_meta, "selection": res.selection_meta,
            "counts": {"selection": len(res.picks_sel), "snapshot": len(res.picks_snap)},
            "missing": res.missing, "extra": res.extra,
            "order_issues": res.order_issues, "score_issues": res.score_issues,
            "score_missing": res.score_missing, "duplicates": res.duplicates,
            "ready_error": res.ready_error,
        }, ensure_ascii=False, indent=2))
    else:
        print(render(res))
    return res.rc


if __name__ == "__main__":
    raise SystemExit(main())
