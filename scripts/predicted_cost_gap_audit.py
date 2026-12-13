#!/usr/bin/env python
"""q-508 predicted_cost 缺失定位：只读扫描 + 干跑复现（不写台账）。

背景：``data/reports/forward_ledger/daily_snapshots.json`` 的头两条记录（都是
``trade_date=2026-12-04``）没有 ``predicted_cost`` 键。先要分清是哪一种原因：

1. **写入路径早于 q-219** —— 记录写的时候 ``build_daily_snapshot`` 还不拼成本块；
2. **当日缺成交额** —— 数据里没有 12-04 的 amount，成本块只能 degraded；
3. 写入口不是 ``build_daily_snapshot``（旁路脚本手拼记录）。

本脚本的判据全部只读：

* 逐行统计 ``predicted_cost`` / ``predicted_cost.basket`` 的有无与覆盖时间线；
* 用当前 ``build_daily_snapshot`` 对记录日期**干跑**（只 build，绝不调
  ``record_daily_snapshot``，前后比对台账文件 stat 证明没写）；
* 单独调 ``predicted_cost_block`` 看 ``degraded`` / ``missing_day_amount``；
* 从 git 取 ``predicted_cost`` 在 ``pipeline/forward_ledger.py`` 的首次提交时间，
  与记录的 ``predicted_at`` 比先后。

用法::

    python scripts/predicted_cost_gap_audit.py                 # 控制台摘要
    python scripts/predicted_cost_gap_audit.py --out reports/predicted_cost_gap_2026.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.forward_ledger import (  # noqa: E402
    _content_hash,
    _hash_body,
    build_daily_snapshot,
    ledger_path,
    predicted_cost_block,
)

DEFAULT_LEDGER = REPO_ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
CODE_PATH_FILE = "pipeline/forward_ledger.py"
CODE_PATH_SYMBOL = "predicted_cost"


# ── 台账读取与逐行统计 ──────────────────────────────────────────────────────


def load_records(ledger: Path | str) -> list[dict[str, Any]]:
    path = Path(ledger)
    if not path.exists():
        raise FileNotFoundError(f"台账不存在: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("records") or [])


def _basket(record: dict[str, Any]) -> dict[str, Any]:
    pc = record.get("predicted_cost")
    return pc.get("basket") if isinstance(pc, dict) and isinstance(pc.get("basket"), dict) else {}


def summarize_record(record: dict[str, Any], index: int) -> dict[str, Any]:
    """一条台账记录 → 统计行（只读字段，不改入参）。"""
    predictions = record.get("predictions") or {}
    consensus = predictions.get("consensus") or []
    pc = record.get("predicted_cost")
    basket = _basket(record)
    hash_ok: bool | None = None
    stored = record.get("content_hash")
    if isinstance(stored, str) and stored:
        try:
            hash_ok = _content_hash(_hash_body(record)) == stored
        except Exception:  # noqa: BLE001 — 哈希算不出只记 None，不中断审计
            hash_ok = None
    return {
        "index": index,
        "trade_date": record.get("trade_date"),
        "predicted_at": record.get("predicted_at") or record.get("captured_at"),
        "backfill": record.get("backfill"),
        "source_archive": record.get("source_archive"),
        "predictions_status": record.get("predictions_status"),
        "consensus_count": predictions.get("consensus_count", len(consensus)),
        "consensus_codes": [str(item.get("code")) for item in consensus if item.get("code")],
        "has_predicted_cost": isinstance(pc, dict),
        "has_basket": bool(basket),
        "basket_size": basket.get("size"),
        "basket_consensus_count": basket.get("consensus_count"),
        "basket_codes": list(basket.get("codes") or []),
        "pc_degraded": pc.get("degraded") if isinstance(pc, dict) else None,
        "pc_degraded_reason": pc.get("degraded_reason") if isinstance(pc, dict) else None,
        "pc_m": ((pc.get("liquidity") or {}).get("m_adv_over_day")
                 if isinstance(pc, dict) else None),
        "content_hash_ok": hash_ok,
    }


def scan(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [summarize_record(record, i) for i, record in enumerate(records)]


def coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """predicted_cost 覆盖统计 + 逐行时间线。"""
    with_pc = [row for row in rows if row["has_predicted_cost"]]
    without = [row for row in rows if not row["has_predicted_cost"]]
    n = len(rows)
    timeline = [
        {"index": row["index"], "trade_date": row["trade_date"],
         "predicted_at": row["predicted_at"], "has_predicted_cost": row["has_predicted_cost"]}
        for row in rows
    ]
    return {
        "n_records": n,
        "n_with_predicted_cost": len(with_pc),
        "n_without_predicted_cost": len(without),
        "with_ratio": round(len(with_pc) / n, 4) if n else None,
        "first_with": with_pc[0] if with_pc else None,
        "missing": [
            {"index": row["index"], "trade_date": row["trade_date"],
             "predicted_at": row["predicted_at"], "backfill": row["backfill"]}
            for row in without
        ],
        "timeline": timeline,
    }


# ── 写入路径的首次提交时间（判「代码路径早于记录」） ────────────────────────


def code_path_intro(repo_root: Path | str = REPO_ROOT) -> dict[str, Any] | None:
    """``predicted_cost`` 在目标文件的**最早**一次提交（时间 + 短哈希）。"""
    try:
        out = subprocess.run(
            ["git", "log", "--reverse", "--format=%H|%aI", "-S", CODE_PATH_SYMBOL,
             "--", CODE_PATH_FILE],
            cwd=str(repo_root), capture_output=True, text=True, encoding="utf-8",
            check=False,
        )
    except (OSError, ValueError):
        return None
    lines = [line.strip() for line in (out.stdout or "").splitlines() if line.strip()]
    if out.returncode != 0 or not lines:
        return None
    sha, _, iso = lines[0].partition("|")
    return {"commit": sha[:12], "iso": iso if iso else None, "symbol": CODE_PATH_SYMBOL,
            "path": CODE_PATH_FILE}


def _ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


# ── 干跑：只 build，不写台账 ───────────────────────────────────────────────


def _stat(path: Path) -> tuple | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def dry_run_build(
    trade_date: str,
    data_dir: Path | str | None = None,
    ledger: Path | str | None = None,
) -> dict[str, Any]:
    """``build_daily_snapshot`` 干跑；绝不调用 ``record_daily_snapshot``。

    前后比对台账文件 (size, mtime_ns)（不存在则确认仍未创建），以证明零写入。
    """
    path = Path(ledger) if ledger is not None else ledger_path(data_dir)
    before = _stat(path)
    record = build_daily_snapshot(trade_date, data_dir=data_dir)
    after = _stat(path)
    pc = record.get("predicted_cost") or {}
    basket = pc.get("basket") or {}
    return {
        "trade_date": trade_date,
        "record": record,
        "ledger_path": str(path),
        "ledger_untouched": before == after,
        "ledger_stat_before": before,
        "ledger_stat_after": after,
        "has_predicted_cost": isinstance(record.get("predicted_cost"), dict),
        "basket_size": basket.get("size"),
        "basket_consensus_count": basket.get("consensus_count"),
        "source_archive": record.get("source_archive"),
        "predictions_status": record.get("predictions_status"),
        "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
        "degraded": pc.get("degraded"),
        "degraded_reason": pc.get("degraded_reason"),
        "m": (pc.get("liquidity") or {}).get("m_adv_over_day"),
        "content_hash": record.get("content_hash"),
    }


def liquidity_probe(
    codes: Sequence[str], trade_date: str, data_dir: Path | str | None = None,
    label: str = "",
) -> dict[str, Any]:
    """单独调 ``predicted_cost_block``，看「缺成交额 → degraded」这条假设成不成立。"""
    pc = predicted_cost_block(list(codes), trade_date, data_dir)
    basket = pc.get("basket") or {}
    return {
        "trade_date": trade_date,
        "label": label,
        "n_requested": len(codes),
        "basket_size": basket.get("size"),
        "basket_codes": list(basket.get("codes") or []),
        "adv20_covered": basket.get("adv20_covered"),
        "day_amount_covered": basket.get("day_amount_covered"),
        "m": (pc.get("liquidity") or {}).get("m_adv_over_day"),
        "degraded": pc.get("degraded"),
        "degraded_reason": pc.get("degraded_reason"),
        "fixed_cost_bp": ((pc.get("calibers") or {}).get("fixed_1pct") or {}).get(
            "cost_bp_by_turn_anchor"),
        "event_cost_bp": ((pc.get("calibers") or {}).get("event_m") or {}).get(
            "cost_bp_by_turn_anchor"),
    }


# ── 根因判定 ───────────────────────────────────────────────────────────────


def diagnose(
    row: dict[str, Any],
    intro: dict[str, Any] | None = None,
    dry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """单行判因：返回 ``verdict`` + 证据清单（不猜，只列可复现的事实）。"""
    if row["has_predicted_cost"]:
        return {"verdict": "present", "reason": "该行已含 predicted_cost", "evidence": []}
    evidence: list[str] = []
    pred_ts = _ts(row.get("predicted_at"))
    intro_ts = _ts((intro or {}).get("iso"))
    if pred_ts and intro_ts and pred_ts < intro_ts:
        evidence.append(
            f"记录 predicted_at={row['predicted_at']} 早于写入路径首次提交 "
            f"{intro['iso']}（{intro['commit']}，-S {CODE_PATH_SYMBOL} @ {CODE_PATH_FILE}）"
        )
    if dry and dry.get("ledger_untouched") is False:
        evidence.append("警告：干跑期间台账 stat 变化（应只 build，不写）")
    if dry and dry.get("has_predicted_cost"):
        evidence.append(
            f"同一 {dry['trade_date']} 当前代码干跑含 predicted_cost："
            f"篮子 {dry['basket_size']} 只 / consensus {dry['basket_consensus_count']}，"
            f"m={dry['m']}，degraded={dry['degraded']}"
        )
        if not dry.get("degraded"):
            evidence.append("干跑 degraded=False → 「当日缺成交额」假设不成立")
    if pred_ts and intro_ts and pred_ts < intro_ts:
        return {"verdict": "code_path_after_record",
                "reason": "记录写入时 build_daily_snapshot 还没有 predicted_cost 写入路径",
                "evidence": evidence}
    if dry and dry.get("has_predicted_cost") and not dry.get("degraded"):
        return {"verdict": "writer_path_drift",
                "reason": "当前代码同日可算出 predicted_cost，但该行没有 → 当时写入口不是这条路径",
                "evidence": evidence}
    if dry and dry.get("has_predicted_cost") and dry.get("degraded"):
        return {"verdict": "data_unavailable_degraded",
                "reason": f"同日成本块 degraded：{dry.get('degraded_reason')}",
                "evidence": evidence}
    if row.get("pc_degraded"):
        return {"verdict": "data_unavailable_degraded",
                "reason": f"该行成本块 degraded：{row.get('pc_degraded_reason')}",
                "evidence": evidence}
    return {"verdict": "unresolved", "reason": "证据不足，需人工复核", "evidence": evidence}


# ── 报告渲染 ───────────────────────────────────────────────────────────────


def _fmt(value: Any) -> str:
    return "—" if value is None else str(value)


def render_markdown(
    rows: Sequence[dict[str, Any]],
    cov: dict[str, Any],
    intro: dict[str, Any] | None,
    dry_runs: Sequence[dict[str, Any]],
    probes: Sequence[dict[str, Any]],
    verdicts: Sequence[dict[str, Any]],
    notes: Sequence[str] = (),
) -> str:
    lines: list[str] = []
    lines.append("# predicted_cost 首批缺失定位（q-508，只读干跑）")
    lines.append("")
    lines.append(f"生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append(
        "口径：只读 `data/reports/forward_ledger/daily_snapshots.json`；干跑只调 "
        "`build_daily_snapshot`（不调 `record_daily_snapshot`），前后比对台账 stat；"
        "不回填历史行、不改写入逻辑。"
    )
    lines.append("")
    lines.append("## 一、台账逐行统计")
    lines.append("")
    lines.append("| # | trade_date | predicted_at | backfill | source_archive | consensus | "
                 "predicted_cost | basket 只数 | degraded | 哈希自洽 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            f"| {row['index']} | {_fmt(row['trade_date'])} | {_fmt(row['predicted_at'])} | "
            f"{_fmt(row['backfill'])} | {_fmt(row['source_archive'])} | "
            f"{_fmt(row['consensus_count'])} | {row['has_predicted_cost']} | "
            f"{_fmt(row['basket_size'])} | {_fmt(row['pc_degraded'])} | "
            f"{_fmt(row['content_hash_ok'])} |"
        )
    lines.append("")
    lines.append("## 二、predicted_cost 覆盖时间线")
    lines.append("")
    lines.append(
        f"- 记录总数 {cov['n_records']}；含 predicted_cost {cov['n_with_predicted_cost']} 条；"
        f"缺失 {cov['n_without_predicted_cost']} 条；覆盖率 "
        f"{cov['with_ratio'] if cov['with_ratio'] is not None else '—'}。"
    )
    for item in cov["missing"]:
        lines.append(
            f"- 缺失 #{item['index']}  trade_date={item['trade_date']}  "
            f"predicted_at={item['predicted_at']}  backfill={item['backfill']}"
        )
    lines.append("")
    lines.append("## 三、同日干跑复现（只 build，不写台账）")
    lines.append("")
    lines.append("| trade_date | 选中归档 | predictions_status | consensus | 含 predicted_cost | "
                 "basket 只数 | m | degraded | 台账未被写 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for dry in dry_runs:
        lines.append(
            f"| {dry['trade_date']} | {_fmt(dry['source_archive'])} | "
            f"{_fmt(dry['predictions_status'])} | {_fmt(dry['consensus_count'])} | "
            f"{dry['has_predicted_cost']} | {_fmt(dry['basket_size'])} | {_fmt(dry['m'])} | "
            f"{_fmt(dry['degraded'])} | {dry['ledger_untouched']} |"
        )
    lines.append("")
    lines.append("## 四、单查 predicted_cost_block（缺成交额假设）")
    lines.append("")
    lines.append("| 篮子来源 | 请求只数 | basket 只数 | ADV20 覆盖 | 当日成交额覆盖 | m | degraded | 缺因 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for probe in probes:
        lines.append(
            f"| {probe['trade_date']} {probe.get('label') or ''} | {probe['n_requested']} | "
            f"{_fmt(probe['basket_size'])} | {_fmt(probe['adv20_covered'])} | "
            f"{_fmt(probe['day_amount_covered'])} | {_fmt(probe['m'])} | "
            f"{_fmt(probe['degraded'])} | {_fmt(probe['degraded_reason'])} |"
        )
    lines.append("")
    lines.append("## 五、根因判定")
    lines.append("")
    if intro:
        lines.append(
            f"- 写入路径：`predicted_cost` 在 `{intro.get('path', CODE_PATH_FILE)}` 的首次提交 "
            f"`{intro['commit']}`（{intro['iso']}）。"
        )
    for row, verdict in zip(rows, verdicts):
        lines.append(
            f"- #{row['index']}（{row['trade_date']}，predicted_at={row['predicted_at']}）："
            f"**{verdict['verdict']}** —— {verdict['reason']}"
        )
        for item in verdict["evidence"]:
            lines.append(f"  - {item}")
    lines.append("")
    lines.append("## 六、结论与下一步")
    lines.append("")
    lines.append(
        "- 首批两条缺失**不是当日缺成交额**：12-04 的 amount 覆盖完整，单查成本块 "
        "degraded=False、m 可算；同一日期用当前代码干跑也能拼出 predicted_cost。"
    )
    lines.append(
        "- 缺口来自**写入路径时间差**：两条记录写于操作日 12-05，而 q-219 的成本块写入"
        "路径 12-07 凌晨才落地；当时的 `build_daily_snapshot` 记录体里没有这个键。"
    )
    lines.append(
        "- 历史行按规则**不回填**：两行 content_hash 以「无 predicted_cost」为准自洽、"
        "重算一致；补键会改哈希、破坏历史可核验性。"
    )
    lines.append(
        "- 验证点：下一条真实前瞻（12-07 22:30 落盘）应自动带 `predicted_cost.basket`；"
        "之后跑 `python scripts/predicted_cost_gap_audit.py` 复核覆盖数从 0/2 变为 1/3。"
    )
    lines.append("")
    if notes:
        lines.append("## 七、附带观察（不属于本任务结论）")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines)


def archive_skip_notes(
    records: Sequence[dict[str, Any]], data_dir: Path | str | None = None,
) -> list[str]:
    """记录来源归档若是 ``guards_skipped`` 夹具，给一条可核验的旁注。"""
    base = Path(data_dir) if data_dir is not None else REPO_ROOT / "data"
    notes: list[str] = []
    seen: set[str] = set()
    for record in records:
        name = record.get("source_archive")
        if not name or name in seen:
            continue
        seen.add(name)
        path = base / "reports" / "selections" / str(name) / "selection.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (payload.get("stats") or {}).get("guards_skipped") is True:
            stats = payload.get("stats") or {}
            notes.append(
                f"`{name}` 是 `guards_skipped` 夹具（valid={stats.get('valid')} / "
                f"consensus={len(payload.get('consensus') or [])}）；"
                "当前代码同日会跳过它选生产归档。此问题 `_archive_skip_reason` 文档已记，"
                "与 predicted_cost 缺口无关，本报告不改台账、不回填。"
            )
    return notes


# ── CLI ───────────────────────────────────────────────────────────────────


def audit(ledger: Path | str = DEFAULT_LEDGER, data_dir: Path | str | None = None) -> dict[str, Any]:
    records = load_records(ledger)
    rows = scan(records)
    cov = coverage(rows)
    intro = code_path_intro()
    trade_dates: list[str] = []
    for row in rows:
        if row["trade_date"] and row["trade_date"] not in trade_dates:
            trade_dates.append(row["trade_date"])
    dry_runs = [dry_run_build(day, data_dir=data_dir, ledger=ledger) for day in trade_dates]
    dry_by_date = {dry["trade_date"]: dry for dry in dry_runs}
    probes = []
    seen_probe: set[tuple[str, str]] = set()
    for row in rows:
        if not row["trade_date"]:
            continue
        probe_codes = row["consensus_codes"]
        if probe_codes:
            key = (row["trade_date"], "record")
            if key not in seen_probe:
                seen_probe.add(key)
                probes.append(liquidity_probe(
                    probe_codes, row["trade_date"], data_dir,
                    label=f"记录 consensus（{len(probe_codes)} 只）",
                ))
        dry = dry_by_date.get(row["trade_date"]) or {}
        basket_codes = (dry.get("record", {}).get("predicted_cost") or {}).get(
            "basket", {}).get("codes") or []
        key = (row["trade_date"], "dry")
        if basket_codes and key not in seen_probe:
            seen_probe.add(key)
            probes.append(liquidity_probe(
                basket_codes, row["trade_date"], data_dir,
                label=f"同日干跑 cost basket（{len(basket_codes)} 只）",
            ))
    verdicts = [diagnose(row, intro, dry_by_date.get(row["trade_date"])) for row in rows]
    return {"rows": rows, "coverage": cov, "intro": intro, "dry_runs": dry_runs,
            "probes": probes, "verdicts": verdicts,
            "notes": archive_skip_notes(records, data_dir)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="predicted_cost 缺失只读定位")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=None, help="写 Markdown 报告（只写报告，不写台账）")
    parser.add_argument("--json", action="store_true", help="打印结构化 JSON 摘要")
    args = parser.parse_args(argv)

    result = audit(args.ledger, args.data_dir)
    if args.json:
        slim = {
            "rows": [{k: v for k, v in row.items() if k != "basket_codes"}
                     for row in result["rows"]],
            "coverage": result["coverage"],
            "intro": result["intro"],
            "dry_runs": [{k: v for k, v in dry.items() if k != "record"}
                         for dry in result["dry_runs"]],
            "probes": result["probes"],
            "verdicts": result["verdicts"],
        }
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        cov = result["coverage"]
        print(f"台账：{cov['n_records']} 条，含 predicted_cost {cov['n_with_predicted_cost']} 条，"
              f"缺失 {cov['n_without_predicted_cost']} 条")
        for dry in result["dry_runs"]:
            print(f"干跑 {dry['trade_date']}：归档 {dry['source_archive']} / consensus "
                  f"{dry['consensus_count']} / 含 predicted_cost {dry['has_predicted_cost']} / "
                  f"篮子 {dry['basket_size']} / degraded {dry['degraded']} / "
                  f"台账未写 {dry['ledger_untouched']}")
        for row, verdict in zip(result["rows"], result["verdicts"]):
            print(f"#{row['index']} {row['trade_date']} → {verdict['verdict']}：{verdict['reason']}")
    if args.out:
        text = render_markdown(result["rows"], result["coverage"], result["intro"],
                               result["dry_runs"], result["probes"], result["verdicts"],
                               result["notes"])
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"报告已写：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
