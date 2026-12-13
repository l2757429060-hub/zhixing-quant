#!/usr/bin/env python
"""scripts/journal_parse_coverage.py — journal 解析覆盖率哨兵（只读，q-766）

背景：`data/logs/journal.jsonl` 是全队「谁、什么时候、干了什么」的唯一账本，多路并发 append，
里面混着三种物理形态：JSONL 老记录、协议 v2 的 `EVT=` 明文行（board.py 的冰冻契约）、以及
并发写撕裂产生的半截行。任何「按 journal 统计 claim / fail / gitlock / push」的审计，
只要解析器只认 JSON 一种形态，就会把另两种**静默跳过**——跳过的多少、丢没丢事件，
一直没人量过。本哨兵只回答三个数：

  1 四类各占多少（json / legacy_evt / torn_fragment / empty），按日、按小时怎么分布；
  2 撕裂残片能不能配对（前半截行号 + 后半截行号 + 字节长度 + 拼回去能否 json.loads）；
     只报证据，**不写回、不修补、不改任何字节**；
  3 若审计只读 JSON（或只读 EVT），在 claim / fail / gitlock / push 四个域上
     静默漏数的上界是多少——用「EVT 行与 JSON 孪生」逐条配对来算，不猜。

口径（与 ops/journal.py::scan_bad_entries、scripts/journal_torn_audit.py 一致，不另立定义）：
  - `EVT=` 前缀是合法并行格式，不算坏行；本哨兵把它单列一类，供覆盖率核算；
  - 撕裂残片按方向拆：`head_only`（以 { 开头、解析失败、缺收尾）/ `tail_only`（不以 { 开头
    的 JSON 片段、缺头）/ `dup_prefix`（一行里两次 `{"ts"`）/ `bad_utf8`；
  - 空行单列，不混进坏行；
  - 快照只读一次 `read_bytes()`，报告用 sha256 前 16 位锁定「这份数算的是哪一版文件」
    （journal 是活文件，多路还在追加，不锁快照就没法复现）。

退出码：0 正常（坏行存在也不报红，本工具是量尺不是闸门）；2 文件缺失 / 读不了。

用法：
  python scripts/journal_parse_coverage.py                      # 人类可读摘要
  python scripts/journal_parse_coverage.py --json                # 机器可读
  python scripts/journal_parse_coverage.py --path <file>         # 审别的流水
  python scripts/journal_parse_coverage.py --top 8               # EVT 家族只列前 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = "data/logs/journal.jsonl"

KINDS = ("json", "legacy_evt", "torn_fragment", "empty")
TS_FMT = "%Y-%m-%dT%H:%M:%S"
#: EVT 家族 → JSON 侧的孪生动作名（协议 v2 双写时 action 改过名的只有这两个）
EVT_TWIN_ACTIONS = {
    "claim": {"claim"},
    "claim_fail": {"claim_refused", "claim_fail"},
    "release": {"release"},
    "relinquish": {"relinquish"},
    "reclaim": {"reclaim"},
}
ACTOR_PREFIXES = ("tick:", "cycle:")
#: 审计域 → JSON 侧动作名 / EVT 侧家族名。只读一种格式的解析器在各域上会漏多少，用这张表算。
AUDIT_DOMAINS = {
    "claim": ({"claim"}, {"claim"}),
    "fail": ({"failed", "fail", "claim_refused"}, {"claim_fail"}),
    "gitlock": ({"gitlock", "gitunlock", "gitlock_wait", "gitlock_reclaim"}, set()),
    "push": ({"push"}, set()),
}


def _text(line: bytes) -> str | None:
    try:
        out = line.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return out.lstrip("\ufeff")


def _actor_norm(actor) -> str:
    a = str(actor or "")
    for prefix in ACTOR_PREFIXES:
        if a.startswith(prefix):
            a = a[len(prefix):]
    return a


def _ts_ok(value) -> str | None:
    """只认 ISO 秒级时间戳；别的（空串 / 带后缀）一律不算，避免假时间分布。"""
    s = str(value or "")
    try:
        datetime.strptime(s, TS_FMT)
    except ValueError:
        return None
    return s


def split_lines(raw: bytes) -> list[bytes]:
    """按 b'\\n' 切物理行；文件以换行结尾时丢掉尾部那个「空元素」，它不是一个空行。"""
    parts = raw.split(b"\n")
    if parts and parts[-1] == b"":
        parts.pop()
    return parts


def _evt_fields(text: str) -> dict:
    """`EVT=claim_fail by=q-542 id=q-557 rc=7 at=... reason=并发已满 8/8` → kv。"""
    body = text[len("EVT="):]
    name = body.split(" ", 1)[0].split("｜", 1)[0]
    kv = {}
    for token in body.split(" ")[1:]:
        if "=" in token:
            k, v = token.split("=", 1)
            kv.setdefault(k, v)
    return {
        "family": name,
        "by": kv.get("by", ""),
        "id": kv.get("id", ""),
        "rc": kv.get("rc", ""),
        "at": kv.get("at", ""),
        "reason": kv.get("reason", ""),
        "has_by": "by" in kv,
        "has_at": "at" in kv,
    }


def classify(line: bytes) -> dict:
    """单行四分类。返回 kind + 可直接进报告的字段（ts/家族/字节数/子型）。"""
    base = {"bytes": len(line), "crlf": line.endswith(b"\r")}
    if not line.strip():
        return {**base, "kind": "empty", "subtype": "blank"}

    text = _text(line)
    if text is None:
        return {**base, "kind": "torn_fragment", "subtype": "bad_utf8", "ts": None}

    body = text.rstrip("\r\n")
    if body.startswith("EVT="):
        fields = _evt_fields(body)
        subtype = "well_formed" if (fields["has_by"] and fields["has_at"]) else "loose"
        return {**base, "kind": "legacy_evt", "subtype": subtype,
                "ts": _ts_ok(fields["at"]), **{f"evt_{k}": v for k, v in fields.items()}}

    if body.count('{"ts"') > 1:
        return {**base, "kind": "torn_fragment", "subtype": "dup_prefix", "ts": None}

    try:
        obj = json.loads(body)
    except ValueError:
        subtype = "head_only" if body.lstrip().startswith("{") else "tail_only"
        return {**base, "kind": "torn_fragment", "subtype": subtype, "ts": None}
    if not isinstance(obj, dict):
        return {**base, "kind": "torn_fragment", "subtype": "non_object", "ts": None}
    return {**base, "kind": "json", "subtype": "ok", "ts": _ts_ok(obj.get("ts")),
            "actor": obj.get("actor"), "action": obj.get("action"), "target": obj.get("target")}


def _joinable(head: bytes, tail: bytes) -> tuple[bool, int]:
    """把前半截 + 后半截拼起来试 json.loads；只试，绝不落盘。"""
    try:
        json.loads((head + tail).decode("utf-8").strip())
        return True, len(head) + len(tail)
    except (UnicodeDecodeError, ValueError):
        return False, len(head) + len(tail)


def pair_tears(records: list[dict], lines: list[bytes]) -> list[dict]:
    """相邻的 head_only 与 tail_only 逐对试拼；每行最多入一对，贪心按行号。

    为什么允许「尾巴在前、头在后」：并发 append 时两个进程的落盘顺序不定，
    半截行相邻但方向可以反过来，只认「头在尾前」会漏掉一半真可拼的残片。
    """
    pairs: list[dict] = []
    used: set[int] = set()
    for rec in records:
        if rec["kind"] != "torn_fragment" or rec["subtype"] not in ("head_only", "tail_only"):
            continue
        lineno = rec["lineno"]
        if lineno in used:
            continue
        idx = lineno - 1
        want = "tail_only" if rec["subtype"] == "head_only" else "head_only"
        for delta in (-1, 1):
            j = idx + delta
            if j < 0 or j >= len(records) or j in used:
                continue
            other = records[j]
            if other["kind"] != "torn_fragment" or other["subtype"] != want:
                continue
            head = lines[lineno - 1] if rec["subtype"] == "head_only" else lines[j]
            tail = lines[j] if rec["subtype"] == "head_only" else lines[lineno - 1]
            ok, joined_len = _joinable(head, tail)
            pairs.append({
                "head_lineno": lineno if rec["subtype"] == "head_only" else j + 1,
                "tail_lineno": j + 1 if rec["subtype"] == "head_only" else lineno,
                "head_bytes": len(head), "tail_bytes": len(tail),
                "joined_bytes": joined_len, "joined_ok": ok,
                "head_preview": head[:48].decode("utf-8", "replace"),
                "tail_preview": tail[:48].decode("utf-8", "replace"),
            })
            if ok:
                used.add(lineno)
                used.add(j + 1)
                break
    return pairs


def analyze(raw: bytes, label: str = DEFAULT_PATH) -> dict:
    lines = split_lines(raw)
    records = [{"lineno": i + 1, **classify(line)} for i, line in enumerate(lines)]
    counts = Counter(rec["kind"] for rec in records)
    for kind in KINDS:
        counts.setdefault(kind, 0)
    total = len(records)

    by_date: dict[str, Counter] = defaultdict(Counter)
    by_hour: dict[str, Counter] = defaultdict(Counter)
    span: dict[str, list[str]] = {}
    for rec in records:
        date = (rec.get("ts") or "unknown")[:10]
        by_date[date][rec["kind"]] += 1
        if rec.get("ts"):
            by_hour[rec["kind"]][rec["ts"][:13]] += 1
        if rec.get("ts"):
            bucket = span.setdefault(rec["kind"], [rec["ts"], rec["ts"]])
            bucket[0] = min(bucket[0], rec["ts"])
            bucket[1] = max(bucket[1], rec["ts"])

    evt_families = Counter(rec.get("evt_family") or "" for rec in records if rec["kind"] == "legacy_evt")
    evt_loose = [rec["lineno"] for rec in records
                 if rec["kind"] == "legacy_evt" and rec["subtype"] == "loose"]

    torn = [rec for rec in records if rec["kind"] == "torn_fragment"]
    pairs = pair_tears(records, lines)
    paired_lines = {p["head_lineno"] for p in pairs} | {p["tail_lineno"] for p in pairs}
    unpaired = [rec for rec in torn if rec["lineno"] not in paired_lines]

    # 撕裂行没有自己的时间戳，用前后邻居的时间窗推断它在哪一秒附近
    neighbors = []
    for rec in unpaired:
        prev_ts = next_ts = None
        for back in range(rec["lineno"] - 1, 0, -1):
            if records[back - 1].get("ts"):
                prev_ts = records[back - 1]["ts"]
                break
        for fwd in range(rec["lineno"], total):
            if records[fwd].get("ts"):
                next_ts = records[fwd]["ts"]
                break
        neighbors.append({"lineno": rec["lineno"], "subtype": rec["subtype"],
                          "bytes": rec["bytes"], "prev_ts": prev_ts, "next_ts": next_ts,
                          "preview": lines[rec["lineno"] - 1][:64].decode("utf-8", "replace")})

    twins = evt_twin_view(records)
    return {
        "path": label,
        "bytes": len(raw),
        "sha256_16": hashlib.sha256(raw).hexdigest()[:16],
        "lines": total,
        "counts": {k: counts[k] for k in KINDS},
        "ratios": {k: (counts[k] / total if total else 0.0) for k in KINDS},
        "span": span,
        "by_date": {d: {k: by_date[d].get(k, 0) for k in KINDS} for d in sorted(by_date)},
        "by_hour": {k: dict(by_hour[k]) for k in KINDS},
        "evt_families": dict(evt_families),
        "evt_loose_lines": evt_loose,
        "torn_total": len(torn),
        "torn_subtypes": dict(Counter(rec["subtype"] for rec in torn)),
        "tear_pairs": pairs,
        "torn_unpaired": neighbors,
        "twins": twins,
        "audit_domains": audit_matrix(records, twins),
        "torn_lost_upper_bound": len(unpaired),
    }


def evt_twin_view(records: list[dict]) -> dict:
    """EVT 行逐条找 JSON 孪生：同秒 + 同 task + 归一化 actor 相同，家族能映射的还要动作名对得上。

    结论用来算「只读 JSON 的审计会漏多少」：有孪生的 EVT 行漏掉不丢事件，
    没孪生的 evt_only 才是真·单格式事件。
    """
    index: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        if rec["kind"] == "json" and rec.get("ts"):
            index[(rec["ts"], str(rec.get("target") or ""))].append(rec)

    by_family: dict[str, Counter] = defaultdict(Counter)
    evt_only = []
    for rec in records:
        if rec["kind"] != "legacy_evt":
            continue
        fam = rec.get("evt_family") or "?"
        by_family[fam]["evt"] += 1
        ts, task = rec.get("ts"), str(rec.get("evt_id") or "")
        if not ts:
            by_family[fam]["no_ts"] += 1
            evt_only.append({"lineno": rec["lineno"], "family": fam, "why": "no_ts"})
            continue
        wanted = EVT_TWIN_ACTIONS.get(fam)
        hit = None
        for cand in index.get((ts, task), ()):
            if _actor_norm(cand.get("actor")) != _actor_norm(rec.get("evt_by")):
                continue
            if wanted and str(cand.get("action")) not in wanted:
                continue
            hit = cand
            break
        if hit:
            by_family[fam]["twin"] += 1
        else:
            by_family[fam]["evt_only"] += 1
            evt_only.append({"lineno": rec["lineno"], "family": fam, "at": ts,
                             "task": task, "by": rec.get("evt_by")})
    total_evt = sum(c["evt"] for c in by_family.values())
    with_twin = sum(c["twin"] for c in by_family.values())
    return {
        "evt_total": total_evt,
        "with_twin": with_twin,
        "evt_only": total_evt - with_twin,
        "by_family": {f: {k: by_family[f][k] for k in ("evt", "twin", "evt_only", "no_ts")}
                      for f in sorted(by_family)},
        "evt_only_samples": evt_only[:12],
    }


def audit_matrix(records: list[dict], twins: dict) -> dict:
    """四个审计域各自在「只读 JSON」「只读 EVT」两种口径下的漏数上界。

    上界 = 本格式能看见的条数 − 有孪生的条数：孪生的那条另一格式也看得见，不算漏。
    """
    out = {}
    for domain, (json_actions, evt_families) in AUDIT_DOMAINS.items():
        json_n = sum(1 for r in records
                     if r["kind"] == "json" and str(r.get("action")) in json_actions)
        evt_n = sum(1 for r in records
                    if r["kind"] == "legacy_evt" and (r.get("evt_family") or "") in evt_families)
        with_twin = sum(twins["by_family"].get(f, {}).get("twin", 0) for f in evt_families)
        out[domain] = {
            "json": json_n, "evt": evt_n, "evt_with_twin": with_twin,
            "json_only_miss_upper": max(evt_n - with_twin, 0),
            "evt_only_miss_upper": max(json_n - with_twin, 0),
        }
    return out


def render(result: dict, top: int = 10) -> str:
    total = result["lines"]
    out = [f"journal 解析覆盖率哨兵（只读）｜{result['path']}",
           f"快照：{result['bytes']} bytes｜sha256[:16]={result['sha256_16']}｜物理行 {total}"]
    if total == 0:
        out.append("文件为空：四类全 0，占比无定义（不除零）。")
        return "\n".join(out)

    out.append("")
    out.append(f"{'类别':<14}{'行数':>8}{'占比':>9}   时间跨度")
    for kind in KINDS:
        n, ratio = result["counts"][kind], result["ratios"][kind]
        span = result["span"].get(kind)
        span_txt = f"{span[0]} → {span[1]}" if span else "（无可用时间戳）"
        out.append(f"{kind:<14}{n:>8}{ratio * 100:>8.2f}%   {span_txt}")

    out.append("")
    out.append("按日：")
    for date in result["by_date"]:
        cells = "  ".join(f"{k}={result['by_date'][date][k]}" for k in KINDS if result["by_date"][date][k])
        out.append(f"  {date}  {cells}")

    fams = sorted(result["evt_families"].items(), key=lambda kv: -kv[1])
    out.append("")
    out.append(f"EVT 家族（{len(fams)} 种，前 {min(top, len(fams))}）：" +
               "、".join(f"EVT={f}×{n}" for f, n in fams[:top]))
    if result["evt_loose_lines"]:
        out.append(f"  字段不齐的 EVT 行（缺 by= 或 at=，按原样统计不猜）："
                   f"{len(result['evt_loose_lines'])} 条，行号 {result['evt_loose_lines'][:10]}")

    out.append("")
    out.append(f"撕裂残片：{result['torn_total']} 条｜子型 {result['torn_subtypes']}")
    for pair in result["tear_pairs"]:
        out.append(f"  行 {pair['head_lineno']}(头 {pair['head_bytes']}B) + 行 {pair['tail_lineno']}"
                   f"(尾 {pair['tail_bytes']}B) → 拼回 {pair['joined_bytes']}B，"
                   f"json.loads {'成功（同一事件被切两段，未丢）' if pair['joined_ok'] else '失败（残片仍不完整）'}")
    for rec in result["torn_unpaired"]:
        out.append(f"  行 {rec['lineno']} 孤立 {rec['subtype']} {rec['bytes']}B｜"
                   f"邻接时间窗 {rec['prev_ts']} → {rec['next_ts']}｜repr={rec['preview']!r}")
        out.append("    → 找不到可拼接的对侧半截：这条记录的头/尾已丢，整条不可恢复")

    out.append("")
    out.append("审计域漏数上界（只读一种格式的解析器，最多会静默跳过多少条）：")
    out.append(f"  {'域':<8}{'JSON 行':>8}{'EVT 行':>8}{'有孪生':>8}{'只读 JSON 漏≤':>14}{'只读 EVT 漏≤':>14}")
    for domain, cell in result["audit_domains"].items():
        out.append(f"  {domain:<8}{cell['json']:>8}{cell['evt']:>8}{cell['evt_with_twin']:>8}"
                   f"{cell['json_only_miss_upper']:>14}{cell['evt_only_miss_upper']:>14}")
    out.append(f"  撕裂不可恢复行：{result['torn_lost_upper_bound']} 条（域未知，最坏情形每个域再 +该数）")

    twins = result["twins"]
    out.append("")
    out.append(f"EVT ↔ JSON 孪生：{twins['evt_total']} 条 EVT 中 {twins['with_twin']} 条有同秒同任务的 "
               f"JSON 孪生，evt_only {twins['evt_only']} 条")
    for fam in sorted(twins["by_family"], key=lambda f: -twins["by_family"][f]["evt"]):
        cell = twins["by_family"][fam]
        if cell["evt"] >= 3 or cell["evt_only"]:
            out.append(f"  EVT={fam:<18} 共 {cell['evt']:>4}｜孪生 {cell['twin']:>4}｜"
                       f"仅 EVT {cell['evt_only']:>3}｜无时间戳 {cell['no_ts']}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal 解析覆盖率哨兵（只读）")
    ap.add_argument("--path", default=DEFAULT_PATH, help="journal 文件路径")
    ap.add_argument("--json", action="store_true", dest="as_json", help="输出机器可读 JSON")
    ap.add_argument("--top", type=int, default=10, help="EVT 家族展示条数")
    args = ap.parse_args(argv)

    path = Path(args.path)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        raw = path.read_bytes()
    except OSError as exc:
        print(f"读不了 {path}：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    result = analyze(raw, label=str(path))
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result, top=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
