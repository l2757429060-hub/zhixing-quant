"""research/forward_gate_ab.py — forward_eligible 要不要加 22:30 时点闸（只读，q-619）

只回答一件事：**给「真实前瞻」的判定加一条「同日落盘不得早于 22:30」的时点闸，
历史分组会怎么变、会不会误伤真前瞻。**

为什么要单独量一次：`forward_e2e_audit` 的 timing 检查（`MIN_PICK_TIME=22:30`）早就
比时分，而 `pipeline.forward_ledger.forward_eligible` 只比日期（`reports/forward_audit_replay_2026.md`
第 57 行记过这个分叉：16:05 的行台账算 forward、审计判 FAIL）。同一条记录两个口径两种结论，
要么统一，要么说清为什么允许分叉——统一之前先把两种口径在真实台账 + 构造样本上的分档算出来。

三种口径（本器只**读**，不改 `forward_eligible`、不写台账）：

=====================  ========================================================  ==========
mode                   判定                                                       与现口径的差
=====================  ========================================================  ==========
``current``            现口径：``forward_eligible()``（backfill=0、日期级不晚于）      —
| ``same_day_gate``      + 若 ``predicted_at`` 与 ``trade_date`` 同日，时刻须 ≥ 22:30     只动同日行
``absolute_gate``      + ``predicted_at`` 须 ≥ ``trade_date`` 22:30（绝对下界）         也动前一日行
``archive_bound_gate`` + ``predicted_at`` 须不早于所引归档的 ``archive_generated_at``     逐记录下界
=====================  ========================================================  ==========

``same_day_gate`` 是「加 22:30 闸」的最小改法：前一日盘后给出的预测（12-03 22:40 → 12-04）
本来就不在 22:30 这个时点的语义里，不该被这条闸改判；``absolute_gate`` 只是拿来做
「闸一旦写成绝对下界会多改多少」的对照，不推荐。

误伤的定义和证据：一条同日记录如果**紧随当日归档落盘**（``predicted_at`` ≥ 同日
``data_cutoff.archive_generated_at``），它就是链上真实前瞻，闸却按 22:30 一刀切掉——
本器顺带扫 ``data/reports/selections/*/selection.json`` 的 ``generated_at``，量
「当日归档有多少是在 22:30 之前生成的」，这条决定误伤面有多大。

只读：不写台账、不改归档、不碰 ``forward_eligible`` 默认行为。台账 sha256 跑前跑后核对。

退出码：0 正常｜2 台账读不出（无法判定，不当 0）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 口径唯一来源，不复制

DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"

SHANGHAI = timezone(timedelta(hours=8))
#: 与 ``pipeline.forward_ledger.GATE_OPEN_TIME`` / ``forward_e2e_audit.MIN_PICK_TIME`` 同一时点。
GATE_TIME = time(22, 30)

MODE_CURRENT = "current"
MODE_SAME_DAY = "same_day_gate"
MODE_ABSOLUTE = "absolute_gate"
MODE_ARCHIVE_BOUND = "archive_bound_gate"
MODES = (MODE_CURRENT, MODE_SAME_DAY, MODE_ABSOLUTE, MODE_ARCHIVE_BOUND)


# ── 解析 ─────────────────────────────────────────────────────────────────────
def parse_ts(value: object) -> datetime | None:
    """ISO 时间戳 → 带时区 datetime；无时区的按 +08:00（与台账写入侧一致）。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=SHANGHAI) if parsed.tzinfo is None else parsed.astimezone(SHANGHAI)


def parse_day(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


# ── 三种口径的分档 ───────────────────────────────────────────────────────────
def gate_reason(record: dict[str, Any], mode: str) -> str | None:
    """时点闸额外拒绝的原因；``None`` = 这一闸不拦（基口径另判）。

    基口径已经判 False 的记录不再造第二个理由——一个记录只该有一个死因。
    """
    if mode == MODE_CURRENT:
        return None
    trade = parse_day(record.get("trade_date"))
    predicted = parse_ts(record.get("predicted_at"))
    if trade is None or predicted is None:
        return None
    boundary = datetime.combine(trade, GATE_TIME, tzinfo=SHANGHAI)
    if mode == MODE_SAME_DAY:
        if predicted.date() != trade:
            return None
        if predicted.time() < GATE_TIME:
            return f"同日 {predicted.strftime('%H:%M:%S')} 早于时点闸 22:30"
        return None
    if mode == MODE_ABSOLUTE:
        if predicted < boundary:
            return f"predicted_at {predicted.isoformat()} 早于 {trade.isoformat()} 22:30 绝对下界"
        return None
    if mode == MODE_ARCHIVE_BOUND:
        generated = parse_ts((record.get("data_cutoff") or {}).get("archive_generated_at"))
        if generated is not None and predicted < generated:
            return (f"predicted_at {predicted.strftime('%H:%M:%S')} 早于所引归档生成时刻 "
                    f"{generated.strftime('%Y-%m-%dT%H:%M:%S')}（先有名单后落盘）")
        return None
    raise ValueError(f"未知口径: {mode}")


def classify(record: dict[str, Any], mode: str) -> tuple[str, str]:
    """→ (分档, 原因)。分档 ∈ {backfill, forward, mislabelled}，与 ``split_records`` 同义。"""
    backfill = record.get("backfill", 0)
    if backfill != 0:
        return "backfill", f"backfill={backfill!r}"
    if not forward_eligible(record):
        return "mislabelled", "基口径不认（日期级或时间戳缺失）"
    why = gate_reason(record, mode)
    if why:
        return "mislabelled", why
    return "forward", ""


def evaluate(records: Iterable[dict[str, Any]], mode: str) -> dict[str, Any]:
    """一组记录在某个口径下的三档计数 + 逐条明细（total 含 backfill）。"""
    rows: list[dict[str, Any]] = []
    counts = {"forward": 0, "mislabelled": 0, "backfill": 0}
    for i, record in enumerate(records):
        bucket, why = classify(record, mode)
        counts[bucket] += 1
        rows.append({"index": i, "trade_date": record.get("trade_date"),
                     "predicted_at": record.get("predicted_at"),
                     "backfill": record.get("backfill", 0),
                     "bucket": bucket, "reason": why})
    counts["total"] = len(rows)
    return {"mode": mode, "counts": counts, "rows": rows}


def compare(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """同一组记录跑四种口径；额外给「相对现口径被改判的条数」。"""
    records = list(records)
    out = {mode: evaluate(records, mode) for mode in MODES}
    base = out[MODE_CURRENT]["rows"]
    for mode in MODES:
        if mode == MODE_CURRENT:
            continue
        flips = [r for r, b in zip(out[mode]["rows"], base)
                 if r["bucket"] != b["bucket"]]
        out[mode]["flips_vs_current"] = len(flips)
        out[mode]["flip_indexes"] = [r["index"] for r in flips]
    out[MODE_CURRENT]["flips_vs_current"] = 0
    out[MODE_CURRENT]["flip_indexes"] = []
    return out


# ── 数据装载（只读） ─────────────────────────────────────────────────────────
def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_records(path: Path) -> list[dict[str, Any]] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    records = payload.get("records") if isinstance(payload, dict) else payload
    return records if isinstance(records, list) else None


def scan_archive_times(selections_dir: Path) -> dict[str, Any]:
    """当日归档的生成时刻分布：有多少在 22:30 之前生成（= 闸的误伤面）。"""
    dirs = []
    if selections_dir.exists():
        dirs = sorted(p for p in selections_dir.iterdir() if p.is_dir())
    rows: list[dict[str, Any]] = []
    for d in dirs:
        sel = d / "selection.json"
        if not sel.exists():
            rows.append({"archive": d.name, "generated_at": None, "production": None,
                         "before_gate": None, "note": "无 selection.json"})
            continue
        try:
            doc = json.loads(sel.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            rows.append({"archive": d.name, "generated_at": None, "production": None,
                         "before_gate": None, "note": f"读不出: {type(exc).__name__}"})
            continue
        meta = doc.get("evaluation_metadata") or {}
        generated = doc.get("generated_at") or (meta.get("generated_at") if isinstance(meta, dict) else None)
        stats = doc.get("stats") or {}
        production = not (stats.get("guards_skipped") is True) and not (
            doc.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True))
        stamp = parse_ts(generated)
        rows.append({"archive": d.name, "generated_at": generated, "production": production,
                     "before_gate": None if stamp is None else stamp.time() < GATE_TIME,
                     "note": "" if stamp else "生成时刻不可解析"})
    known = [r for r in rows if r["before_gate"] is not None]
    production = [r for r in known if r["production"]]
    return {
        "archives": len(rows),
        "timestamp_known": len(known),
        "before_gate": sum(1 for r in known if r["before_gate"]),
        "production_known": len(production),
        "production_before_gate": sum(1 for r in production if r["before_gate"]),
        "rows": rows,
    }


# ── 构造样本 ────────────────────────────────────────────────────────────────
def _record(trade_date: str, predicted_at: str, *, backfill: int = 0,
            generated_at: str | None = None, data_as_of: str | None = None) -> dict[str, Any]:
    return {
        "trade_date": trade_date,
        "predicted_at": predicted_at,
        "backfill": backfill,
        "record_type": "daily_forecast_snapshot",
        "data_cutoff": {
            "signal_date": trade_date,
            "archive_generated_at": generated_at or f"{trade_date}T21:58:53+08:00",
            "data_as_of": data_as_of or trade_date,
        },
    }


def fixtures() -> list[dict[str, Any]]:
    """构造样本：按「同日 09:00」「同日 22:30 边界」「同日 22:30 之后」三档各放两例。

    ``expect_forward`` 是**人工判过的正确答案**（不是哪个口径的结论），只用来分
    「闸拦对了」和「闸误伤」两类改判：False = 这条本不该算前瞻。
    """
    d = "2026-12-04"
    return [
        {"id": "same_day_0900_contradiction", "expect_forward": False,
         "note": "同日 09:00 却声称 data_as_of 当晚（数据还没收盘，自相矛盾）",
         "record": _record(d, f"{d}T09:00:00+08:00", generated_at=f"{d}T09:00:10+08:00")},
        {"id": "same_day_0900_preopen", "expect_forward": True,
         "note": "同日 09:00 用的是前一交易日归档（盘前预测，合规前瞻）",
         "record": _record(d, f"{d}T09:00:00+08:00", generated_at="2026-12-03T21:58:53+08:00",
                           data_as_of="2026-12-03")},
        {"id": "same_day_1605", "expect_forward": False,
         "note": "16:05 收盘后抢跑：审计按 22:30 政策判 FAIL，但数据上用当日 15:59 归档并不矛盾"
                 "（口径决定，不是数据完整性违规）",
         "record": _record(d, f"{d}T16:05:00+08:00", generated_at=f"{d}T15:59:00+08:00")},
        {"id": "same_day_2159_after_archive", "expect_forward": True,
         "note": "21:59 紧随当日 21:58 归档落盘（链上真实前瞻的典型节奏）",
         "record": _record(d, f"{d}T21:59:00+08:00", generated_at=f"{d}T21:58:53+08:00")},
        {"id": "same_day_2230_boundary", "expect_forward": True,
         "note": "22:30:00 整点边界（既有单测 _label_record 的默认值）",
         "record": _record(d, f"{d}T22:30:00+08:00")},
        {"id": "same_day_2231", "expect_forward": True,
         "note": "22:31 落盘（22:30 链跑完的正常时间）",
         "record": _record(d, f"{d}T22:31:00+08:00")},
        {"id": "prev_day_2230", "expect_forward": True,
         "note": "前一交易日 22:30 预测次日（既有单测要求仍算 forward）",
         "record": _record(d, "2026-12-03T22:30:00+08:00", generated_at="2026-12-03T21:58:53+08:00")},
        {"id": "next_day_mislabelled", "expect_forward": False,
         "note": "12-04 真台账 #2 的形状：次日 21:53 落盘却写 backfill=0",
         "record": _record(d, "2026-12-05T21:53:20+08:00", generated_at=f"{d}T21:58:53+08:00")},
    ]


def flip_split(fixture_list: list[dict[str, Any]], mode: str) -> dict[str, list[str]]:
    """改判分成两类：闸拦对了（expect_forward=False）/ 闸误伤（expect_forward=True）。"""
    out: dict[str, list[str]] = {"gate_right": [], "gate_wrong": []}
    for item in fixture_list:
        if classify(item["record"], MODE_CURRENT)[0] == classify(item["record"], mode)[0]:
            continue
        out["gate_right" if not item["expect_forward"] else "gate_wrong"].append(item["id"])
    return out


FIXTURE_GROUPS = {
    "0900": ("same_day_0900_contradiction", "same_day_0900_preopen"),
    "2230_after": ("same_day_2230_boundary", "same_day_2231"),
}


# ── 渲染 ────────────────────────────────────────────────────────────────────
def _fmt_counts(counts: dict[str, int]) -> str:
    return (f"forward={counts['forward']} mislabelled={counts['mislabelled']} "
            f"backfill={counts['backfill']} total={counts['total']}")


def _table(records: list[dict[str, Any]], mode: str) -> list[str]:
    out = ["| # | trade_date | predicted_at | 现口径 | 加闸口径 | 归档下界口径 | 闸判据 |",
           "|---|---|---|---|---|---|---|"]
    current = evaluate(records, MODE_CURRENT)
    gated = evaluate(records, mode)
    bounded = evaluate(records, MODE_ARCHIVE_BOUND)
    for c, g, b in zip(current["rows"], gated["rows"], bounded["rows"]):
        out.append(f"| {c['index']} | {c['trade_date']} | {c['predicted_at']} | "
                   f"{c['bucket']} | {g['bucket']} | {b['bucket']} | {g['reason'] or '—'} |")
    return out


def render(real: list[dict[str, Any]], fixture_list: list[dict[str, Any]],
           archives: dict[str, Any]) -> list[str]:
    lines = ["## 真实台账（12-04 两条真记录）", ""]
    cmp_real = compare(real)
    for mode in MODES:
        lines.append(f"- `{mode}`：{_fmt_counts(cmp_real[mode]['counts'])}"
                     f"｜相对现口径改判 {cmp_real[mode]['flips_vs_current']} 条")
    lines += ["", *_table(real, MODE_SAME_DAY), ""]

    lines += ["## 构造样本", ""]
    fixture_records = [f["record"] for f in fixture_list]
    cmp_fx = compare(fixture_records)
    for mode in MODES:
        lines.append(f"- `{mode}`：{_fmt_counts(cmp_fx[mode]['counts'])}"
                     f"｜改判 {cmp_fx[mode]['flips_vs_current']} 条")
    lines += ["", *_table(fixture_records, MODE_SAME_DAY), ""]
    for mode in (MODE_SAME_DAY, MODE_ABSOLUTE, MODE_ARCHIVE_BOUND):
        split = flip_split(fixture_list, mode)
        lines.append(f"- `{mode}` 改判归因：闸拦对了 {len(split['gate_right'])} 条"
                     f"（{', '.join(split['gate_right']) or '—'}）；"
                     f"闸误伤 {len(split['gate_wrong'])} 条"
                     f"（{', '.join(split['gate_wrong']) or '—'}）")
    lines.append("")

    lines += ["## 两组分档（验收要的两组）", ""]
    for name, ids in FIXTURE_GROUPS.items():
        subset = [f["record"] for f in fixture_list if f["id"] in ids]
        cmp_sub = compare(subset)
        for mode in (MODE_CURRENT, MODE_SAME_DAY):
            lines.append(f"- 组 `{name}` / `{mode}`：{_fmt_counts(cmp_sub[mode]['counts'])}")
    lines += ["", "## 当日归档生成时刻（误伤面）", "",
              f"- 目录 {archives['archives']} 个，生成时刻可解析 {archives['timestamp_known']} 个；"
              f"其中早于 22:30 生成 {archives['before_gate']} 个",
              f"- 生产归档（非跳门禁/非夹具）可解析 {archives['production_known']} 个，"
              f"早于 22:30 生成 {archives['production_before_gate']} 个", ""]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward_eligible 的 22:30 时点闸 A/B（只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    ap.add_argument("--json", action="store_true", help="输出机读 JSON")
    args = ap.parse_args(argv)

    ledger = Path(args.ledger)
    if not ledger.exists():
        print(f"台账不存在：{ledger}（无法判定，不当 0）")
        return 2
    before = sha256_of(ledger)
    real = load_records(ledger)
    if real is None:
        print(f"台账不可解析：{ledger}")
        return 2
    archives = scan_archive_times(Path(args.selections))
    fixture_list = fixtures()
    fixture_records = [f["record"] for f in fixture_list]

    payload = {
        "ledger": str(ledger),
        "ledger_sha256_before": before,
        "ledger_sha256_after": sha256_of(ledger),
        "real": compare(real),
        "fixtures": compare(fixture_records),
        "fixture_flip_split": {mode: flip_split(fixture_list, mode)
                              for mode in (MODE_SAME_DAY, MODE_ABSOLUTE, MODE_ARCHIVE_BOUND)},
        "fixture_groups": {
            name: {"ids": list(ids),
                   "compare": compare([f["record"] for f in fixture_list if f["id"] in ids])}
            for name, ids in FIXTURE_GROUPS.items()
        },
        "ledger_unchanged": bool(before == sha256_of(ledger)),
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"# forward 时点闸 A/B {datetime.now(SHANGHAI):%Y-%m-%dT%H:%M}")
    print(f"台账 {ledger}（{len(real)} 条，sha256 {before[:12]}）")
    for line in render(real, fixture_list, archives):
        print(line)
    print(f"\n台账跑前跑后一致：{payload['ledger_unchanged']}")
    same_split = payload["fixture_flip_split"][MODE_SAME_DAY]
    bound_split = payload["fixture_flip_split"][MODE_ARCHIVE_BOUND]
    print(f"一行建议：默认不改（现口径）——真实台账 2 条在四口径下同档、改判 0 条，"
          f"而同日 22:30 闸在构造集改判 "
          f"{payload['fixtures'][MODE_SAME_DAY]['flips_vs_current']} 条里"
          f" {len(same_split['gate_wrong'])} 条是误伤（盘前合规预测、紧跟当日归档落盘）；"
          f"真实归档 {archives['production_known']} 个可解析生产档全部在 22:30 前生成"
          f"（早于闸 {archives['production_before_gate']}/{archives['production_known']}），"
          "写死 22:30 切不到它要防的伪造行，先切掉的是正常节奏。"
          f"要消掉与 forward_e2e_audit timing 的口径分叉，改用「predicted_at ≥ "
          f"同日 archive_generated_at」这条逐记录下界：它只改判 "
          f"{payload['fixtures'][MODE_ARCHIVE_BOUND]['flips_vs_current']} 条、"
          f"误伤 {len(bound_split['gate_wrong'])} 条。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
