#!/usr/bin/env python
"""scripts/journal_torn_audit.py — ops 流水（journal.jsonl）撕裂行审计（只读，q-551）

背景：`ops/journal.py` 是全队唯一的「谁、什么时候、干了什么」账本（`data/logs/journal.jsonl`），
多个 tick 并发 append。并发 append 的经典失效是**一次 write 被切成两段**：
前半截落在一行、后半截（`t": "DESKTOP-…"}`）落在下一行——前半截是合法 JSON 时看不出来，
后半截则变成一行坏 JSON。所以「坏 JSON 行数」既会**低报**（前半截合法）也会**高报**
（同一事件被数成两条）。本脚本按物理行切开后逐个分类，区分：

  ok            能 json.loads 的完整记录
  merge_head    以 '{' 开头但解析失败（缺收尾）→ 尾巴丢了
  merge_tail    不以 '{' 开头、是 JSON 片段 → 头丢了
  bad_utf8      解不成 UTF-8 的行（另一个写者的编码问题）
  dup_prefix    一行里出现两次 '{"ts"' → 两条记录写进同一物理行（合并脏行）

判定口径：
  0  全部可解释（撕裂的 head+tail 成对相邻 → 拼接即完整，半行可忽略）
  2  有不可解释的残缺（孤立尾巴/孤立头/合并行）→ 可能整条事件丢失，需人看

两层证据（qc-551 补第二层）：
  - 行级：坏 JSON 行只能抓到「看得见的残缺」；
  - 旁证：`--queue ops/queue.json` 拿队列的 claimed_at/closed_at 当第二条账本，
    逐条到 journal 找 claim / done / failed / drop。整行被覆盖（q-376 那种
    「没有坏行、字节正好差一行」）只有这一层能发现。对不上 → 也 rc=2。

用法：
  python scripts/journal_torn_audit.py                     # 摘要（不跑旁证）
  python scripts/journal_torn_audit.py --queue              # 摘要 + queue 旁证
  python scripts/journal_torn_audit.py --json              # 机器可读
  python scripts/journal_torn_audit.py --path <file>       # 审别的流水文件
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "data/logs/journal.jsonl"

RS = {"ok": 0, "merge_head": 1, "merge_tail": 2, "bad_utf8": 3, "dup_prefix": 4, "evt_line": 5}


def _load_journal_mod():
    """复用 ops/journal.py 的坏行指纹表口径（scan_bad_entries / load_known_bad / split_known_bad），
    不另立第二套「已知残片」定义。导入失败（缺依赖/路径）返回 None，审计降级为只看现状。"""
    try:
        spec = importlib.util.spec_from_file_location("ops_journal_mod", ROOT / "ops" / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["ops_journal_mod"] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception:  # pragma: no cover - 环境缺依赖时不让审计整体崩
        return None


def classify(line: bytes) -> str:
    if not line.strip():
        return "blank"
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError:
        return "bad_utf8"
    # 认领协议线：ops/board.py 读的冻结契约 plaintext 行（`EVT=<action> by=.. id=.. rc=.. at=..`）。
    # 它不是坏 JSON，而是**并行存在的合法格式**——不认它，每次 claim 都会伪报成「撕裂」。
    if text.startswith("EVT=") and " by=" in text and " at=" in text:
        return "evt_line"
    if text.count('{"ts"') > 1:
        return "dup_prefix"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return "merge_head" if text.lstrip().startswith("{") else "merge_tail"
    return "ok" if isinstance(payload, dict) else "bad_utf8"


def _parse_evt(text: str) -> tuple:
    """`EVT=claim by=tick:x id=q-1 rc=0 at=2026-12-07T14:34:07` → (ts, actor)。"""
    actor = ts = None
    for token in text.split():
        if token.startswith("by="):
            actor = token[3:]
        elif token.startswith("at="):
            ts = token[3:]
    return ts, actor


def _ts_of(line: bytes):
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError:
        return None
    head = text[:40]
    for key in ('"ts": "', '"ts":"'):
        if key in head:
            frag = head.split(key, 1)[1][:19]
            try:
                datetime.strptime(frag, "%Y-%m-%dT%H:%M:%S")
                return frag
            except ValueError:
                return None
    return None


def _line_meta(line: bytes, kind: str) -> tuple:
    """取一行的时间与 actor；evt_line 走 plaintext 解析，ok 走 JSON。"""
    text = line.decode("utf-8", "replace")
    if kind == "evt_line":
        return _parse_evt(text)
    try:
        payload = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _ts_of(line), None
    return payload.get("ts"), payload.get("actor")


CLOSE_ACTIONS = {  # queue 收口状态 → journal 里对应的收口动作名（failed/dropped 不是 done）
    "done": {"done"},
    "failed": {"failed", "fail"},
    "dropped": {"drop"},
}
QUEUE_DEFAULT = "ops/queue.json"


def crosscheck(queue_path: Path, records: list) -> dict:
    """独立反证「整条事件是否真丢」：拿 queue.json 的认领/收口时间戳当第二条账本，
    逐条到 journal 里找对应事件（claim / done / failed / drop）。

    为什么需要这一层：坏 JSON 行只能抓到「看见的残缺」；q-376 实测过另一种失效——
    整条记录被覆盖，文件里**没有任何坏行**，字节数正好差一行。那种丢失只能靠旁证发现。
    口径：
      - 只比 journal 时间跨度内的任务（跨度外是 journal 还没开始记，不冤枉）；
      - 认领看 `action=claim` 且 `target=任务号`；
      - 收口按 queue 的终态映射动作名（done→done，failed→failed/fail，dropped→drop）；
      - 找不到就进 missing 列表，交人看，不自动补写。
    """
    items = []
    try:
        data = json.loads(queue_path.read_text(encoding="utf-8"))
        items = data.get("items") or []
    except (OSError, ValueError):
        return {"queue": str(queue_path), "error": "queue 读不了，跳过旁证"}

    stamps = [str(r.get("ts") or "") for r in records if r.get("ts")]
    if not stamps:
        return {"queue": str(queue_path), "error": "journal 无有效时间戳，跳过旁证"}
    first, last = min(stamps), max(stamps)

    claims, closes = {}, set()
    for r in records:
        target = str(r.get("target") or "").strip()
        action = str(r.get("action") or "")
        if not target:
            continue
        if action == "claim":
            claims.setdefault(target, []).append(r.get("ts"))
        if action in ("done", "failed", "fail", "drop"):
            closes.add((target, action))

    checked_claims, checked_closes = 0, 0
    missing_claims, missing_closes = [], []
    for it in items:
        tid = str(it.get("id") or "")
        if not tid:
            continue
        claimed_at = str(it.get("claimed_at") or "")
        closed_at = str(it.get("closed_at") or "")
        if claimed_at and first <= claimed_at <= last:
            checked_claims += 1
            if tid not in claims:
                missing_claims.append({"id": tid, "claimed_at": claimed_at})
        if closed_at and first <= closed_at <= last:
            checked_closes += 1
            status = str(it.get("status") or "")
            wanted = CLOSE_ACTIONS.get(status, {"done"})
            if not any((tid, a) in closes for a in wanted):
                missing_closes.append({"id": tid, "closed_at": closed_at, "status": status})

    return {
        "queue": str(queue_path),
        "journal_span": [first, last],
        "checked_claims": checked_claims, "missing_claims": missing_claims,
        "checked_closes": checked_closes, "missing_closes": missing_closes,
        "silent_lost": len(missing_claims) + len(missing_closes),
    }


def audit(path: Path, queue: Path | None = None) -> dict:
    raw = path.read_bytes() if path.is_file() else b""
    lines = raw.split(b"\n")
    rows = [(i, classify(l)) for i, l in enumerate(lines)]
    counts = {k: 0 for k in RS}
    counts["blank"] = 0
    for _, kind in rows:
        counts[kind] = counts.get(kind, 0) + 1

    jmod = _load_journal_mod()
    registry = {}
    if jmod is not None:
        try:
            registry = jmod.load_known_bad(jmod.known_bad_path(path))
        except Exception:  # pragma: no cover
            registry = {}

    last_content = max((i for i, k in rows if k != "blank"), default=-1)
    torn = []
    for idx, kind in rows:
        if kind not in ("merge_head", "merge_tail", "bad_utf8", "dup_prefix"):
            continue
        prev_ts = next_ts = prev_actor = next_actor = None
        for j in range(idx - 1, -1, -1):
            if rows[j][1] in ("ok", "evt_line"):
                prev_ts, prev_actor = _line_meta(lines[j], rows[j][1])
                break
        for j in range(idx + 1, len(lines)):
            if rows[j][1] in ("ok", "evt_line"):
                next_ts, next_actor = _line_meta(lines[j], rows[j][1])
                break
        kind_next = rows[idx + 1][1] if idx + 1 < len(lines) else None
        kind_prev = rows[idx - 1][1] if idx > 0 else None
        # 一对撕裂的半行：head 的下一行是 tail，tail 的上一行是 head —— 两边都算「可拼接」
        jointed_next = (kind == "merge_head" and kind_next == "merge_tail")
        jointed_prev = (kind == "merge_tail" and kind_prev == "merge_head")
        recoverable = jointed_next or jointed_prev
        raw_line = lines[idx]
        # 指纹口径必须与 ops/journal.py 的 line_sha256 一致：按解码后的行算，
        # 且 splitlines 会把行尾 \r 吃掉——这里同样 rstrip("\r")，否则登记表比对恒失败。
        decoded = raw_line.decode("utf-8", "replace").rstrip("\r")
        if jmod is not None:
            digest = jmod.line_sha256(decoded)
        else:  # pragma: no cover
            digest = hashlib.sha256(decoded.encode("utf-8")).hexdigest()
        known = digest in registry
        torn.append({
            "line_no": idx + 1,          # 1-based，和编辑器一致
            "kind": kind, "bytes": len(lines[idx]),
            "fragment": lines[idx][:60].decode("utf-8", "replace"),
            "cr_suffix": lines[idx].endswith(b"\r"),
            "window": [prev_ts, next_ts],
            "neighbor_actor": prev_actor,
            "next_actor": next_actor,
            "hour": (prev_ts or next_ts or "?")[:13],   # 按小时归档，回答「坏行落在哪个时段」
            "jointed_with_next": recoverable,
            "known_bad": known,
            "at_eof": idx == last_content,   # 最后一行：可能是「边写边读」的半截，重跑一次再判
        })

    merged_lines = [t for t in torn if t["kind"] == "dup_prefix"]
    unexplained = [t for t in torn if t["kind"] in ("merge_tail", "merge_head", "dup_prefix")
                   and not t["known_bad"] and not t["jointed_with_next"]
                   and not t["at_eof"] and not t["known_bad"]]
    eof_only = [t for t in torn if t["at_eof"] and not t["known_bad"] and not t["jointed_with_next"]]
    bad_utf8 = [t for t in torn if t["kind"] == "bad_utf8" and not t["at_eof"]]
    known = [t for t in torn if t["known_bad"]]

    if not torn:
        verdict, exit_code = "全部完整：无撕裂行", 0
    elif bad_utf8 or merged_lines or unexplained:
        verdict, exit_code = "有不可解释的残缺：同一条事件可能整条丢失，需人看", 2
    elif eof_only:
        verdict, exit_code = (
            f"{len(eof_only)} 处残缺落在文件末尾：多半是「边写边读」的半截（重跑一次通常消失）；"
            "若重跑仍在，才是真撕裂", 0)
    elif known:
        verdict, exit_code = (
            f"{len(known)} 处残缺已在 ops/journal.known_bad.json 登记为历史残片：可忽略，"
            "但那条事件的 actor/action 已不可恢复（不是本次并发造成的）", 0)
    else:
        verdict, exit_code = "撕裂成对（head+tail 相邻）：拼接即完整，半行可忽略", 0

    # 旁证：queue.json 的认领/收口时间戳对上 journal 事件；找不到 = 整条事件可能静默丢失
    records = []
    for idx, kind in rows:
        if kind == "ok":
            try:
                payload = json.loads(lines[idx].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                records.append(payload)
    cc = crosscheck(queue, records) if queue is not None else None
    if cc and cc.get("silent_lost"):
        verdict += f"；另有 {cc['silent_lost']} 条任务事件在 journal 里找不到（旁证对不上，需人看）"
        exit_code = 2

    hourly = {}
    for t in torn:
        hourly[t["hour"]] = hourly.get(t["hour"], 0) + 1

    return {
        "path": str(path), "bytes": len(raw),
        "physical_lines": len(lines), "ok": counts["ok"], "blank": counts["blank"],
        "counts": counts, "torn_total": len(torn),
        "lost_candidates": len(unexplained) + len(bad_utf8) + len(merged_lines),
        "known_bad": len(known), "registry_entries": len(registry),
        "verdict": verdict, "exit_code": exit_code, "torn": torn,
        "hourly": hourly, "crosscheck": cc,
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
    }


def render(r: dict) -> str:
    lines = [f"journal 撕裂行审计（只读）｜{r['path']}",
             f"{r['bytes']} 字节｜{r['physical_lines']} 物理行｜完整 {r['ok']}"
             f"（另有契约 plaintext 行 {r['counts'].get('evt_line', 0)}）｜坏/残缺 {r['torn_total']}"
             f"（head {r['counts'].get('merge_head', 0)}｜tail {r['counts'].get('merge_tail', 0)}"
             f"｜bad_utf8 {r['counts'].get('bad_utf8', 0)}｜合并 {r['counts'].get('dup_prefix', 0)}）"]
    for t in r["torn"]:
        tag = ("可拼接" if t["jointed_with_next"] else "已知残片" if t["known_bad"]
               else "EOF半截" if t["at_eof"] else "不可拼接")
        lines.append(f"  L{t['line_no']} {t['kind']}({tag},{t['bytes']}B) 窗口 {t['window'][0]}→{t['window'][1]}"
                     f" 前后actor={t['neighbor_actor']}→{t['next_actor']}{' CR' if t['cr_suffix'] else ''}：{t['fragment']}")
    if r.get("hourly"):
        lines.append("按小时分布："
                     + "｜".join(f"{h}×{n}" for h, n in sorted(r["hourly"].items())))
    cc = r.get("crosscheck")
    if cc and not cc.get("error"):
        lines.append(f"旁证（queue.json）：认领 {cc['checked_claims']} 条缺 {len(cc['missing_claims'])}｜"
                     f"收口 {cc['checked_closes']} 条缺 {len(cc['missing_closes'])}｜"
                     f"journal 跨度 {cc['journal_span'][0]}→{cc['journal_span'][1]}")
        for m in (cc["missing_claims"] + cc["missing_closes"])[:10]:
            lines.append(f"  对不上：{m}")
    elif cc:
        lines.append(f"旁证：{cc['error']}")
    lines.append(f"结论：{r['verdict']}｜登记表 {r['registry_entries']} 条")
    lines.append("退出码 0=全部可解释｜2=有需人看的残缺")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="journal 撕裂行审计（只读）")
    ap.add_argument("--path", default=str(ROOT / DEFAULT))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", default=None, help="把 JSON 写到文件")
    ap.add_argument("--queue", nargs="?", const=str(ROOT / QUEUE_DEFAULT), default=None,
                    help="旁证用的 queue.json（不给默认值就不跑旁证）")
    ap.add_argument("--no-crosscheck", action="store_true", help="关掉 queue 旁证")
    args = ap.parse_args(argv)
    queue = None if args.no_crosscheck else (Path(args.queue) if args.queue else None)
    result = audit(Path(args.path), queue=queue)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
