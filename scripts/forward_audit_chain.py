#!/usr/bin/env python3
"""scripts/forward_audit_chain.py — A 级证据防回填审计器（q-399）。

为什么还要一个审计器：``forward_eligible``（``pipeline/forward_ledger.py``）只把
``predicted_at`` 判到**日期级**——同一天 09:30 之后补跑的记录，也照样能进 ``forward`` 组。
12-07 实测就踩在这条缝上：台账第 2 条 ``trade_date=2026-12-04`` 而
``predicted_at=2026-12-05T21:53``，按日期级只算「标签异常」，按**开盘时刻级**就是
「事后补录冒充前瞻」。两者差一天，结论差一条 A 级证据。

本脚本对台账**全历史**逐条回放，只判三件事（全部只读，不写台账、不改归档）：

1. **时间先后**：``predicted_at`` 是否早于 ``trade_date`` 开盘（09:30，Asia/Shanghai）。
   - 前一交易日及更早 → ``pre_open``（合格）
   - 同日 09:30 之后 → ``same_day_after_open``（**硬伤**：收盘后/盘中补写）
   - ``predicted_at`` 日期晚于 ``trade_date`` → ``after_trade_date``（**硬伤**：隔天回填）
   - 解析不了 / 缺时区 → ``unparsable``（**硬伤**）
2. **hash 链**：逐条重算 ``content_hash = sha256(canonical(_hash_body(record)))`` 与写入值比对；
   再把全部写入值按追加顺序串成链 ``h_i = sha256(h_{i-1} + hash_i)``，链头落
   ``data/logs/forward_audit_head.json``。下次跑时比链头：
   - 条数不变但链头变了 → 历史被改写（**硬伤**）
   - 条数变少 → 记录被删除（**硬伤**）
   - 条数变多但旧前缀链头对不上 → 追加前历史被改写（**硬伤**）
   只在该次无硬伤时更新链头——否则等于给被改写的历史盖章。
3. **backfill 标记**：``backfill != 0`` 的行单列为「已标记补录」，不计 A 级证据但不判 FAIL；
   取其它非法值（非 0/1）算**硬伤**。

结论口径：**硬伤 0 条 = PASS（rc=0）**；任一硬伤 = FAIL（rc=1）并输出可疑条目清单。
空台账不算失败（首次落盘前本来就是 0 条），但要在报告里写明「0 条，无证据可判」，
不拿「没数据」冒充「通过」。

用法::

    .venv\\Scripts\\python.exe scripts/forward_audit_chain.py
    .venv\\Scripts\\python.exe scripts/forward_audit_chain.py --json
    .venv\\Scripts\\python.exe scripts/forward_audit_chain.py --no-head   # 只审计，不更新链头
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHANGHAI = timezone(timedelta(hours=8))
OPEN_TIME = dtime(9, 30)                     # A 股开盘，开盘后写的不算事前前瞻
HEAD_FILE = ROOT / "data" / "logs" / "forward_audit_head.json"
DEFAULT_REPORT = ROOT / "reports" / "forward_audit_chain_2026.md"

PASS, FAIL = "PASS", "FAIL"

#: 单条记录的判定
OK, HARD = "ok", "hard"


def _parse_dt(value: object) -> datetime | None:
    """ISO 时间戳 → 带时区 datetime；不带时区按 +8 解释（台账写入端就是 +8）。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=SHANGHAI)


def trade_open(trade_date: str) -> datetime:
    """``trade_date`` 当天 09:30（+8）。"""
    return datetime.combine(date.fromisoformat(trade_date), OPEN_TIME, tzinfo=SHANGHAI)


def audit_timing(record: dict[str, Any]) -> dict[str, Any]:
    """时间先后：predicted_at 是否早于 trade_date 开盘。

    返回 ``{kind, severity, delta_minutes, detail}``；``kind`` 是机器可读的分类，
    报告与单测都只认它，不靠文案匹配。
    """
    trade_date = str(record.get("trade_date") or "")
    try:
        opened = trade_open(trade_date)
    except ValueError:
        return {"kind": "bad_trade_date", "severity": HARD, "delta_minutes": None,
                "detail": f"trade_date 解析不了：{trade_date!r}"}

    predicted_at = _parse_dt(record.get("predicted_at"))
    if predicted_at is None:
        return {"kind": "unparsable", "severity": HARD, "delta_minutes": None,
                "detail": f"predicted_at 缺失或不是合法 ISO 时间：{record.get('predicted_at')!r}"}

    delta = (opened - predicted_at).total_seconds() / 60.0
    if predicted_at >= opened:
        same_day = predicted_at.date() == opened.date()
        kind = "same_day_after_open" if same_day else "after_trade_date"
        return {"kind": kind, "severity": HARD, "delta_minutes": round(delta, 1),
                "detail": (f"写入 {predicted_at.isoformat(timespec='minutes')} 晚于 "
                           f"{trade_date} 开盘 09:30（差 {-delta:.0f} 分钟）")}
    return {"kind": "pre_open", "severity": OK, "delta_minutes": round(delta, 1),
            "detail": f"写入早于 {trade_date} 开盘 {delta:.0f} 分钟"}


def audit_backfill(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("backfill", 0)
    if value in (0, False):
        return {"kind": "forward", "severity": OK, "detail": "backfill=0"}
    if value in (1, True):
        return {"kind": "labelled_backfill", "severity": OK,
                "detail": "backfill=1（已标记补录，不计 A 级证据）"}
    return {"kind": "bad_backfill", "severity": HARD,
            "detail": f"backfill 取值非法：{value!r}"}


def audit_hash(record: dict[str, Any]) -> dict[str, Any]:
    """重算内容哈希。函数内 import，避免仅做 CLI 时把 pandas 拖进来。"""
    from pipeline.forward_ledger import _content_hash, _hash_body

    stored = record.get("content_hash")
    if not stored:
        return {"kind": "missing_hash", "severity": HARD, "stored": None, "recomputed": None,
                "detail": "content_hash 缺失"}
    recomputed = _content_hash(_hash_body(record))
    if str(stored) != recomputed:
        return {"kind": "hash_mismatch", "severity": HARD, "stored": str(stored),
                "recomputed": recomputed,
                "detail": f"哈希不一致：写入 {str(stored)[:12]}… 重算 {recomputed[:12]}…"}
    return {"kind": "hash_ok", "severity": OK, "stored": str(stored), "recomputed": recomputed,
            "detail": f"哈希一致 {recomputed[:12]}…"}


def chain_digest(assets: Sequence[str]) -> str:
    """把一串内容哈希按顺序串成 sha256 链，返回链头（64 hex）。"""
    head = ""
    for item in assets:
        head = hashlib.sha256((head + str(item)).encode("utf-8")).hexdigest()
    return head


def chain_compare(previous: dict[str, Any] | None,
                  hashes: Sequence[str]) -> dict[str, Any]:
    """与上次链头比对：只能追加，不能改写、不能删。

    ``previous`` 是 ``{"count": int, "head": str}``；``None`` 表示首次建立基线。
    """
    now_count = len(hashes)
    now_head = chain_digest(hashes)
    base = {"count": now_count, "head": now_head, "previous": previous}
    if previous is None:
        base.update(status="BASELINE", severity=OK,
                    detail=f"首次建立基线：{now_count} 条，链头 {now_head[:12]}…")
        return base

    prev_count = int(previous.get("count") or 0)
    prev_head = str(previous.get("head") or "")
    if prev_count > now_count:
        base.update(status="RECORDS_DELETED", severity=HARD,
                    detail=f"记录数从 {prev_count} 降到 {now_count}——台账少了行，历史被删")
        return base
    if prev_count == now_count:
        if prev_head == now_head:
            base.update(status="UNCHANGED", severity=OK,
                        detail=f"{now_count} 条未变，链头一致 {now_head[:12]}…")
        else:
            base.update(status="REWRITTEN", severity=HARD,
                        detail=(f"{now_count} 条但链头变了：上次 {prev_head[:12]}… → "
                                f"现在 {now_head[:12]}…，历史被改写"))
        return base
    # 追加：旧前缀必须还能串出旧链头
    if chain_digest(hashes[:prev_count]) != prev_head:
        base.update(status="REWRITTEN_PREFIX", severity=HARD,
                    detail=(f"新增了 {now_count - prev_count} 条，但旧 {prev_count} 条的链头"
                            f"对不上基线（{prev_head[:12]}…），追加前历史被改写"))
        return base
    base.update(status="APPENDED", severity=OK,
                detail=f"追加 {now_count - prev_count} 条，旧 {prev_count} 条链头一致")
    return base


def audit_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """逐条审计 + 重复交易日判定，返回逐条结果与计数。"""
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        timing = audit_timing(record)
        backfill = audit_backfill(record)
        hashes = audit_hash(record)
        if backfill["kind"] == "labelled_backfill":
            # 已标记补录的行本来就不是当日观测，时序不适用；不能因为「补录当然晚于开盘」
            # 把它算成可疑，否则可疑清单永远被合法补录行淹没。
            timing = {"kind": "na_backfill", "severity": OK, "delta_minutes": None,
                      "detail": "backfill=1，时序不适用"}
        problems = [c["detail"] for c in (timing, backfill, hashes) if c["severity"] == HARD]
        rows.append({
            "index": index,
            "trade_date": record.get("trade_date"),
            "predicted_at": record.get("predicted_at"),
            "backfill": record.get("backfill", 0),
            "timing": timing,
            "backfill_check": backfill,
            "hash": hashes,
            "severity": HARD if problems else OK,
            "problems": problems,
        })

    # 同一交易日出现超过 1 条「前瞻口径」记录 → 幂等键被绕过，属硬伤
    by_day: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["backfill_check"]["kind"] == "forward" and row["timing"]["kind"] == "pre_open":
            by_day.setdefault(str(row["trade_date"]), []).append(row)
    for trade_date, group in by_day.items():
        if len(group) > 1:
            message = (f"同一交易日 {trade_date} 有 {len(group)} 条事前前瞻记录"
                       f"（序号 {', '.join(str(r['index']) for r in group)}），幂等键被绕过")
            for row in group:
                row["problems"].append(message)
                row["severity"] = HARD

    forward = [r for r in rows if r["backfill_check"]["kind"] == "forward"
               and r["timing"]["kind"] == "pre_open"]
    backfill = [r for r in rows if r["backfill_check"]["kind"] == "labelled_backfill"]
    suspicious = [r for r in rows if r["severity"] == HARD]
    return {
        "rows": rows,
        "count": len(rows),
        "a_level": len(forward),
        "backfill": len(backfill),
        "suspicious": suspicious,
    }


def load_head(path: Path = HEAD_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("head") else None


def save_head(path: Path, count: int, head: str, verdict: str,
              chain: dict[str, Any], now: datetime | None = None) -> None:
    """原子写链头基线；只在该次无硬伤时由调用方调用。"""
    if not head:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "count": count,
        "head": head,
        "verdict": verdict,
        "chain_status": chain.get("status"),
        "updated_at": (now or datetime.now(SHANGHAI)).isoformat(timespec="seconds"),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def audit_ledger(data_dir: Any = None, head_path: Path = HEAD_FILE) -> dict[str, Any]:
    """读真实台账做全历史审计。台账整文件损坏抛错，由调用方决定怎么红。"""
    from pipeline.forward_ledger import _load_ledger, ledger_path

    path = ledger_path(data_dir)
    if not path.exists():
        records: list[dict[str, Any]] = []
        corrupt: list[dict[str, Any]] = []
    else:
        loaded = _load_ledger(path)
        records = list(loaded.get("records") or [])
        corrupt = list(loaded.get("_corrupt_records") or [])

    audited = audit_records(records)
    hashes = [str(r["hash"]["stored"] or "") for r in audited["rows"]]
    chain = chain_compare(load_head(head_path), hashes)
    hard = list(audited["suspicious"])
    if chain["severity"] == HARD:
        hard.append({"index": None, "trade_date": "—", "predicted_at": "—",
                     "problems": [chain["detail"]], "severity": HARD})
    return {
        "ledger": str(path),
        "exists": path.exists(),
        "corrupt": corrupt,
        "audit": audited,
        "chain": chain,
        "hard": hard,
        # 链头只在「哈希全对 + 链未断 + 无损坏行」时更新：时序硬伤是历史事实（补录晚于开盘
        # 这种不可逆），不该因此永远不建基线，否则下次跑永远停在 BASELINE、链比对形同虚设。
        "head_safe": (not corrupt
                      and chain["severity"] == OK
                      and all(r["hash"]["severity"] == OK for r in audited["rows"])),
        "ok": not hard and not corrupt,
        "rc": 0 if (not hard and not corrupt) else 1,
    }


def check_ledger_chain(data_dir: Any = None,
                       head_path: Path = HEAD_FILE) -> dict[str, Any]:
    """给 ``forward_preflight`` 用的第⑥项：返回一项 PASS/FAIL 检查结果。"""
    try:
        result = audit_ledger(data_dir, head_path)
    except Exception as exc:  # noqa: BLE001 — 台账读不了必须红，不能当通过
        return {"id": "⑥", "title": "证据防回填审计", "status": FAIL,
                "detail": f"台账审计跑不起来：{type(exc).__name__}: {exc}",
                "action": "先修台账可读性（data/reports/forward_ledger/daily_snapshots.json）"}
    audit = result["audit"]
    if result["ok"]:
        status = PASS
        detail = (f"{audit['count']} 条回放：A 级 {audit['a_level']}、"
                  f"已标记补录 {audit['backfill']}、可疑 0；hash 链 {result['chain']['status']}")
        action = "无需处理"
    else:
        status = FAIL
        detail = (f"{audit['count']} 条回放：A 级 {audit['a_level']}、可疑 {len(result['hard'])} 条；"
                  f"首条 {result['hard'][0]['problems'][0] if result['hard'] else '台账损坏行'}")
        action = ("按 reports/forward_audit_chain_2026.md 的可疑清单核对；"
                  "回填行不许计入 A 级证据，历史改写需人工核查")
    return {"id": "⑥", "title": "证据防回填审计", "status": status,
            "detail": detail, "action": action}


def render(result: dict[str, Any], now: datetime) -> str:
    audit = result["audit"]
    chain = result["chain"]
    hard = result["hard"]
    verdict = PASS if result["ok"] else FAIL
    lines = [
        "# A 级证据防回填审计（全历史回放）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/forward_audit_chain.py`",
        f"> 生成时间：{now.isoformat(timespec='seconds')}｜台账 `{result['ledger']}`",
        "> 只读：不写台账、不改归档；唯一写操作是把本次链头落到 "
        "`data/logs/forward_audit_head.json`（哈希或链受损时不落）。",
        "",
        f"## 结论：{verdict}（rc={result['rc']}）",
        "",
        f"- 回放 {audit['count']} 条；判为事前前瞻（A 级可用）**{audit['a_level']}** 条；"
        f"已标记补录 {audit['backfill']} 条；可疑 **{len(hard)}** 条。",
        f"- hash 链：{chain['status']}｜{chain['detail']}",
    ]
    if result["corrupt"]:
        lines.append(f"- 损坏行 **{len(result['corrupt'])}** 条（`_record_problems` 判不过，"
                     "不进回放，见文末清单）。")
    lines += ["", "## 逐条回放", "",
              "| # | trade_date | predicted_at | 距开盘 | backfill | 内容哈希 | 判定 |",
              "|---|---|---|---|---|---|---|"]
    for row in audit["rows"]:
        timing = row["timing"]
        delta = "—" if timing["delta_minutes"] is None else f"{timing['delta_minutes']:.0f} 分钟"
        mark = "**可疑**" if row["severity"] == HARD else "ok"
        lines.append(
            f"| {row['index']} | {row['trade_date']} | {row['predicted_at']} | {delta} | "
            f"{row['backfill']} | {str(row['hash']['recomputed'])[:12]}… | {mark} |")
    lines += ["", "## 可疑条目清单", ""]
    if not hard:
        lines.append("无。全历史逐条通过三条判据（时间先后 / hash 链 / backfill 标记），"
                     "证据见上表与链头。")
    else:
        for item in hard:
            prefix = (f"#{item['index']} {item['trade_date']}｜{item['predicted_at']}"
                      if item.get("index") is not None else "hash 链")
            lines.append(f"- **{prefix}**：" + "；".join(item["problems"]))
    if not audit["count"]:
        lines += ["", "台账 0 条：落盘前本来就是空的，**无证据可判**，不作为通过口径。"]
    if result["corrupt"]:
        lines += ["", "## 损坏行（未进回放）", ""]
        for item in result["corrupt"]:
            lines.append(f"- 序号 {item.get('index')}：{item.get('reason')}")
    lines += [
        "",
        "## 口径说明",
        "",
        "- 判据是**开盘时刻级**，比 `forward_eligible` 的日期级更严：同日 09:30 之后写入"
        "按日期级仍算 `forward`，这里判可疑。两者不矛盾，前者是统计口径，后者是取证口径。",
        "- 时间统一按 Asia/Shanghai（+8）；`predicted_at` 不带时区时按 +8 解释。",
        "- hash 链 = ``h_i = sha256(h_{i-1} + content_hash_i)``，链头只许追加；"
        "条数变少、同条数链头变化、追加后旧前缀对不上，三种都判可疑。",
        "- 唯一写操作是 `data/logs/forward_audit_head.json`：只在**哈希全对 + 链未断 + 无损坏行**"
        "时更新链头，避免给被改写的历史盖章；时序硬伤（如补录晚于开盘）不阻断链头更新，"
        "因为那是不可逆的历史事实，不是台账被动的痕迹。`--no-head` 可完全只读。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 台账全历史防回填审计")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--head", default=str(HEAD_FILE), help="链头基线文件")
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--json", action="store_true", help="把机读结果打到 stdout")
    parser.add_argument("--no-head", action="store_true", help="只审计，不更新链头基线")
    parser.add_argument("--no-report", action="store_true", help="不写报告")
    args = parser.parse_args(argv)

    now = datetime.now(SHANGHAI)
    head_path = Path(args.head)
    try:
        result = audit_ledger(Path(args.data_dir), head_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 台账读不了：{type(exc).__name__}: {exc}")
        return 1

    if not args.json:
        audit = result["audit"]
        print(f"[{PASS if result['ok'] else FAIL}] 回放 {audit['count']} 条｜"
              f"A 级 {audit['a_level']}｜补录 {audit['backfill']}｜可疑 {len(result['hard'])}")
        print(f"  hash 链：{result['chain']['status']}｜{result['chain']['detail']}")
        for item in result["hard"]:
            mark = f"#{item['index']} {item['trade_date']}" if item.get("index") is not None else "hash 链"
            print(f"  ! {mark}：" + "；".join(item["problems"]))

    if not args.no_report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render(result, now), encoding="utf-8")
        if not args.json:
            print(f"写入 {report}")

    # 链头只在哈希与链本身无损时落；时序硬伤不阻断（那是历史事实，不该让基线永远建不起来）
    if not args.no_head and result["head_safe"] and result["audit"]["count"]:
        save_head(head_path, result["chain"]["count"], result["chain"]["head"],
                  PASS if result["ok"] else FAIL, result["chain"], now)

    if args.json:
        print(json.dumps({k: result[k] for k in ("ok", "rc", "ledger", "exists", "chain")}
                         | {"a_level": result["audit"]["a_level"],
                            "count": result["audit"]["count"],
                            "suspicious": [{"index": i["index"], "problems": i["problems"]}
                                           for i in result["hard"]]},
                         ensure_ascii=False))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
