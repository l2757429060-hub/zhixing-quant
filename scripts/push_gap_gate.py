#!/usr/bin/env python3
"""scripts/push_gap_gate.py — push 缺痕回归闸门（q-806，只读）

q-785 的 `push_gap_after_fix.py` 能把「切点后仍缺 local sha」的条目逐条定类，
但它的结论只活在那份报告里：**下一次**再冒出一条不可归因的 push，没有人会去比对
「这是原来那 3 条，还是新长出来的第 4 条」。本闸门把 q-785 报告里的 3 条不可归因
固化成基线（`data/push_gap_baseline.json`），每次只读重跑同一套归因口径：

- 当前不可归因项全部能在基线里找到 → rc 0（老账没长新洞）；
- 出现基线之外的项 → rc 1，**逐条点名**（时间 / actor / 原因 / 原文）；
- 基线缺失、读不动或结构不对 → rc 2（闸门自己坏了，不能当成 PASS）；
- journal 不可读、没有 push 记录、或与 `journal_push_proof_audit` 口径分叉 → rc 2。

匹配口径（acceptance #2）：
按 **`(ts, actor, detail 前缀)`** 三元组键匹配，**不比条数**。
同一秒里同一条失败被重复记了两行（并发追加 / 重试重记）时，行数 2 > 基线 1，
但键相同就是同一条，不报新增——这正是「按条数比」会误报的地方。
`reason`（判定类别）**不进键**：同一条记录的判定从 `no_commit_evidence` 漂成
`sha_not_local`（比如本地对象库后来变了）不是新洞，只提示「判定变化」。
反过来，基线里的项在本次名单里消失（提交被 fetch 到、或 journal 轮转）也不算失败，
只打印「已不在名单」，当成已归案/已消失。

detail 前缀在基线里**存成字面值**（默认规范化 detail 的前 64 字符），匹配时用
`current_detail.startswith(prefix)`；这样基线文件自己能说清「当初匹配的是什么文本」，
不依赖后续改 `PREFIX_LEN` 常量。

只读：不写 journal、不改 `push_guard`、不改 `push_gap_after_fix.py` 的口径；
唯一会写盘的是显式 `--dump-baseline`（人工复核后重设基线）。dump 写出的 doc 带
`baseline_since`（ISO 带偏移，与 `created_at` 同一时刻），给
`push_gap_baseline_age.py --age-from since` 当老化起点用（q-845）。

用法：
    python scripts/push_gap_gate.py                          # 默认 journal + 基线
    python scripts/push_gap_gate.py --json                   # 机器读
    python scripts/push_gap_gate.py --baseline /tmp/b.json    # 换基线（测试/演练）
    python scripts/push_gap_gate.py --dump-baseline data/push_gap_baseline.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_BASELINE = PROJECT_ROOT / "data" / "push_gap_baseline.json"
GAP_SCRIPT = PROJECT_ROOT / "scripts" / "push_gap_after_fix.py"
DEFAULT_PREFIX_LEN = 64


def load_gap_module() -> Any:
    """按路径加载 `push_gap_after_fix`，归因口径与它同一份（不各写一套）。"""
    spec = importlib.util.spec_from_file_location("_push_gap_after_fix_base", GAP_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


GAP = load_gap_module()
REASON_LABEL: dict[str, str] = GAP.REASON_LABEL


class GateError(Exception):
    """闸门自身判不了（rc=2）：基线或 journal 不可用，不是「有新增」。"""


def normalize_detail(text: Any) -> str:
    """匹配用 detail：空白折叠成单空格、去首尾，其余字符（含全角 ｜）原样保留。"""
    return " ".join(str(text or "").split())


def entry_from_record(rec: dict[str, Any], prefix_len: int = DEFAULT_PREFIX_LEN) -> dict[str, Any]:
    """把一条不可归因记录写成基线条目（detail_prefix 是字面前缀，匹配时直接 startswith）。"""
    detail = normalize_detail(rec.get("detail"))
    return {
        "ts": str(rec.get("ts") or "").strip(),
        "actor": str(rec.get("actor") or "").strip(),
        "reason": str(rec.get("reason") or ""),
        "reason_label": REASON_LABEL.get(str(rec.get("reason") or ""), ""),
        "detail_prefix": detail[:prefix_len],
        "detail": detail,
    }


def load_baseline(path: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """返回 (文档元信息, 基线条目, 原因)。原因非空即 rc=2；空 items 是合法基线（全算新增）。"""
    p = Path(path)
    if not p.is_file():
        return {}, [], f"基线文件不存在：{p}"
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return {}, [], f"基线读不动：{p}（{exc}）"
    if not isinstance(doc, dict):
        return {}, [], f"基线不是对象（缺 items）：{p}"
    items = doc.get("items")
    if not isinstance(items, list):
        return {}, [], f"基线缺 items 列表：{p}"
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict):
            return {}, [], f"基线第 {i} 条不是对象"
        ts = str(it.get("ts") or "").strip()
        prefix = str(it.get("detail_prefix") or "")
        if not ts or not prefix:
            return {}, [], f"基线第 {i} 条缺 ts/detail_prefix"
        out.append({
            "ts": ts,
            "actor": str(it.get("actor") or "").strip(),
            "reason": str(it.get("reason") or ""),
            "reason_label": str(it.get("reason_label") or ""),
            "detail_prefix": prefix,
            "detail": str(it.get("detail") or ""),
        })
    meta = {k: doc.get(k) for k in ("version", "task", "created_at", "baseline_since",
                                    "source", "cutoff", "prefix_len", "match")}
    return meta, out, ""


def _match_index(rec: dict[str, Any], baseline: Sequence[dict[str, Any]]) -> int:
    ts = str(rec.get("ts") or "").strip()
    actor = str(rec.get("actor") or "").strip()
    detail = normalize_detail(rec.get("detail"))
    for i, b in enumerate(baseline):
        if b["ts"] == ts and b["actor"] == actor and detail.startswith(b["detail_prefix"]):
            return i
    return -1


def compare(unattributable: Sequence[dict[str, Any]],
            baseline: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """三元组键比对。known/resolved 按基线条目记（一条基线可命中多条同键重复行）。"""
    used = [False] * len(baseline)
    known: list[dict[str, Any]] = []
    new: list[dict[str, Any]] = []
    for rec in unattributable:
        idx = _match_index(rec, baseline)
        if idx < 0:
            new.append(rec)
            continue
        used[idx] = True
        b = baseline[idx]
        known.append({
            "baseline": b,
            "record": rec,
            "reason_changed": bool(b["reason"]) and b["reason"] != str(rec.get("reason") or ""),
        })
    resolved = [b for i, b in enumerate(baseline) if not used[i]]
    return {"known": known, "new": new, "resolved": resolved}


def group_new(new: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一秒同 actor 且原文完全相同的重复行合成一条（nil 后果：同秒重复计数误报）。"""
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rec in new:
        ts = str(rec.get("ts") or "").strip()
        actor = str(rec.get("actor") or "").strip()
        detail = normalize_detail(rec.get("detail"))
        g = groups.get((ts, actor, detail))
        if g is None:
            groups[(ts, actor, detail)] = {
                "ts": ts, "actor": actor, "detail": detail,
                "reason": str(rec.get("reason") or ""), "count": 1,
            }
        else:
            g["count"] += 1
    return sorted(groups.values(), key=lambda g: (g["ts"], g["actor"], g["detail"]))


def run_gate(journal: Path | str, baseline_path: Path | str, cutoff: str,
             use_git: bool = True,
             resolver: Callable[[str], str] | None = None) -> dict[str, Any]:
    """只读跑一遍归因 + 比对，返回闸门结果；判不了时抛 GateError（rc=2）。"""
    meta, baseline, why = load_baseline(baseline_path)
    if why:
        raise GateError(f"基线不可用 → {why}")

    try:
        rows, counts = GAP.BASE.scan_journal(journal)
    except OSError as exc:
        raise GateError(f"journal 不可读：{journal}（{exc}）")
    if not any(str(r.get("action") or "").lower() == "push" for r in rows):
        raise GateError(f"journal 里没有一条可解析的 push 记录（撕裂 {counts.get('torn', 0)} 条）→ 判不了")

    if resolver is None and use_git:
        resolver = GAP.make_git_resolver(PROJECT_ROOT)
    result = GAP.audit(rows, cutoff, use_git=use_git, resolver=resolver)
    if not result["cross_check"]["agree"]:
        raise GateError("口径分叉：本闸门与 journal_push_proof_audit 的切点后读数不一致 → 先修解析")

    cmp = compare(result["unattributable"], baseline)
    groups = group_new(cmp["new"])
    changed = [k for k in cmp["known"] if k["reason_changed"]]

    return {
        "baseline": {
            "path": str(baseline_path),
            "n": len(baseline),
            "meta": meta,
        },
        "journal": {
            "path": str(journal),
            "cutoff": cutoff,
            "after_n": result["after_n"],
            "missing_n": result["missing_n"],
            "unattributable_n": result["unattributable_n"],
            "torn": counts.get("torn", 0),
        },
        "gate": {
            "rc": 1 if groups else 0,
            "new_n": len(groups),
            "new_raw_n": len(cmp["new"]),
            "known_n": len(cmp["known"]),
            "resolved_n": len(cmp["resolved"]),
            "reason_changed_n": len(changed),
        },
        "new": groups,
        "known": [{"ts": k["record"]["ts"], "actor": k["record"]["actor"],
                   "reason": k["record"]["reason"]} for k in cmp["known"]],
        "resolved": [{"ts": b["ts"], "actor": b["actor"], "reason": b["reason"],
                      "detail_prefix": b["detail_prefix"]} for b in cmp["resolved"]],
        "reason_changed": [{"ts": k["record"]["ts"], "actor": k["record"]["actor"],
                            "baseline_reason": k["baseline"]["reason"],
                            "current_reason": k["record"]["reason"]} for k in changed],
    }


def _name(res: dict[str, Any]) -> str:
    return f"{res['ts']}｜{res['actor'] or '(无 actor)'}｜{REASON_LABEL.get(res['reason'], res['reason'])}"


def _clip(text: Any, n: int = 110) -> str:
    s = str(text or "")
    return s if len(s) <= n else s[:n] + "…"


def print_result(res: dict[str, Any]) -> None:
    b, j, g = res["baseline"], res["journal"], res["gate"]
    meta = b["meta"] or {}
    src = f"｜来源 {meta['source']}" if meta.get("source") else ""
    print(f"基线 {b['path']}：{b['n']} 条已归案{src}")
    print(f"切点 {j['cutoff']} 之后 push {j['after_n']}｜缺 sha {j['missing_n']}｜"
          f"不可归因 {j['unattributable_n']}（去重后 {g['new_n'] + g['known_n']}）｜"
          f"撕裂坏行 {j['torn']}")
    print(f"匹配：基线对上 {g['known_n']} 条｜超出基线 {g['new_n']} 条（原始行 {g['new_raw_n']}）｜"
          f"基线项已不在名单 {g['resolved_n']} 条｜判定变化 {g['reason_changed_n']} 条")
    if g["resolved_n"]:
        print("基线项已不在不可归因名单（视为已归案/已消失，不判失败）：")
        for it in res["resolved"]:
            print(f"  {it['ts']}｜{it['actor'] or '(无 actor)'}｜{REASON_LABEL.get(it['reason'], it['reason'])}")
    if g["reason_changed_n"]:
        print("同键但判定变了（键匹配不算新增，仅提示）：")
        for it in res["reason_changed"]:
            print(f"  {it['ts']}｜{it['actor'] or '(无 actor)'}｜"
                  f"{REASON_LABEL.get(it['baseline_reason'], it['baseline_reason'])} → "
                  f"{REASON_LABEL.get(it['current_reason'], it['current_reason'])}")

    if g["rc"] == 0:
        print(f"PASS rc=0：没有新增不可归因项（基线 {b['n']} 条之外 0 条）")
        return
    print(f"FAIL rc=1：新增不可归因 {g['new_n']} 条（基线 {b['n']} 条之外，逐条点名）："
          "明细见 stderr")
    for it in res["new"]:
        rep = f"（×{it['count']}）" if it["count"] > 1 else ""
        print(f"  {_name(it)}｜{_clip(it['detail'])}{rep}", file=sys.stderr)


def dump_baseline(journal: Path | str, out: Path | str, cutoff: str,
                  prefix_len: int = DEFAULT_PREFIX_LEN, use_git: bool = True,
                  resolver: Callable[[str], str] | None = None) -> int:
    """显式重设基线：把当前不可归因名单写成基线文件（人工复核后提交）。"""
    try:
        rows, counts = GAP.BASE.scan_journal(journal)
    except OSError as exc:
        print(f"journal 不可读：{journal}（{exc}）", file=sys.stderr)
        return 2
    if not any(str(r.get("action") or "").lower() == "push" for r in rows):
        print("journal 里没有一条可解析的 push 记录 → 拒绝写基线", file=sys.stderr)
        return 2
    if resolver is None and use_git:
        resolver = GAP.make_git_resolver(PROJECT_ROOT)
    result = GAP.audit(rows, cutoff, use_git=use_git, resolver=resolver)
    if not result["cross_check"]["agree"]:
        print("口径分叉：本闸门与 journal_push_proof_audit 读数不一致 → 拒绝写基线", file=sys.stderr)
        return 2

    items = [entry_from_record(r, prefix_len) for r in result["unattributable"]]
    since = datetime.now().astimezone()
    doc = {
        "version": 1,
        "task": "q-806",
        "created_at": since.isoformat(timespec="seconds"),
        # 入基线时刻：老化体检 --age-from since 的起点。与 created_at 分开命名，
        # 是因为 created_at 只表示「这份文件是什么时候写的」，而 since 表示
        # 「从这一刻起，名单里的缺痕才算进了新账」；两者同一次 dump 写盘时取值相同，
        # 将来若允许「只刷新字段不改基线」也不会被误当成重新入基线。
        "baseline_since": since.isoformat(timespec="seconds"),
        "source": f"q-785 push_gap_after_fix 报告（真机 journal，切点 {cutoff}）",
        "cutoff": cutoff,
        "prefix_len": prefix_len,
        "match": "按 (ts, actor, detail_prefix) 键匹配；detail_prefix 为规范化 detail 的字面前缀，"
                 "current_detail.startswith(prefix)；不比条数，reason 不进键",
        "items": items,
    }
    Path(out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BASELINE_WRITTEN {out}：{len(items)} 条（切点后 push {result['after_n']}，"
          f"不可归因 {result['unattributable_n']}）")
    return 0


def _payload(res: dict[str, Any]) -> dict[str, Any]:
    meta = res["baseline"]["meta"] or {}
    return {
        "baseline": {"path": res["baseline"]["path"], "n": res["baseline"]["n"],
                     "created_at": meta.get("created_at"), "source": meta.get("source"),
                     "cutoff": meta.get("cutoff")},
        "journal": res["journal"],
        "gate": res["gate"],
        "new": res["new"],
        "resolved": res["resolved"],
        "reason_changed": res["reason_changed"],
    }


def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="push 缺痕回归闸门：新增不可归因项必须点名（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--cutoff", default=GAP.DEFAULT_CUTOFF, help="q-365 修复切点（ISO 时间）")
    ap.add_argument("--no-git", action="store_true", help="跳过对象库校验（文本 sha 只记不判）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--dump-baseline", default="", metavar="PATH",
                    help="人工复核后重设基线：把当前不可归因名单写到 PATH")
    ap.add_argument("--prefix-len", type=int, default=DEFAULT_PREFIX_LEN,
                    help="写基线时 detail 前缀长度（默认 64）")
    args = ap.parse_args(argv)

    use_git = not args.no_git
    if args.dump_baseline:
        return dump_baseline(args.journal, args.dump_baseline, args.cutoff,
                             prefix_len=max(1, args.prefix_len), use_git=use_git,
                             resolver=resolver)

    try:
        res = run_gate(args.journal, args.baseline, args.cutoff, use_git=use_git,
                       resolver=resolver)
    except GateError as exc:
        print(f"GATE_ABORT rc=2：{exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(_payload(res), ensure_ascii=False, indent=1))
        return res["gate"]["rc"]

    print_result(res)
    return res["gate"]["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
