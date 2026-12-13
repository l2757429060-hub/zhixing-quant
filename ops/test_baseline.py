"""已知失败基线看板：把既有失败白名单化，只报新增失败与已修复（q-343）。

为什么需要这个看板：全量跑一次 pytest 会留下十几条既存失败（环境/时序/旧测试口径），
之后每次看到 `lastfailed` 都像是"今天又坏了"。**不区分既存与新增，报警就会脱敏。**
本文件只做读侧：解析 `.pytest_cache/v/cache/lastfailed` 与白名单
`ops/test_baseline_baseline.json`，输出 added / fixed 两类，**不自己跑 pytest**。

口径：
- 白名单条目必须带 `nodeid`、`reason`、`registered`（ISO 日期），缺一即判基线非法（rc=2），
  不允许"把说不清原因的失败塞进白名单"。
- `added` = 缓存里有、白名单没有；`fixed` = 白名单有、缓存没有。
- 并发开发 tick 会往共享缓存里写自己 WIP 测试的失败，所以 added 再拆一层：
  测试文件正被 `in_progress` 任务占用的，记 `in_flight`（先观察，不算回归）。
- 两条都可能"名存实亡"：nodeid 在当前 `tests/` 下找不到（改名/删除）时标
  `exists=false`，`fixed` 不能当修复读，`added` 也可能是改名残留。
- 退出码：0 无新增；1 有新增；2 缓存/基线读不了或基线非法。看板本身不改任何测试。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = PROJECT_ROOT / ".pytest_cache" / "v" / "cache" / "lastfailed"
DEFAULT_BASELINE = PROJECT_ROOT / "ops" / "test_baseline_baseline.json"
DEFAULT_QUEUE = PROJECT_ROOT / "ops" / "queue.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "test_baseline_2026.md"

_DEF_RE = r"^\s*(?:async\s+)?def\s+{name}\s*\("


def load_lastfailed(path: Path) -> set[str]:
    """读 pytest 的 lastfailed 缓存；只认值为真的条目。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} 不是 dict（实际 {type(raw).__name__}）")
    return {str(k) for k, v in raw.items() if bool(v)}


def load_baseline(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"{path} 需要包含 entries 列表")
    return data


def validate_entries(entries: Sequence[Any]) -> list[str]:
    """白名单条目的硬要求：nodeid 可追溯、reason 非空、registered 是合法日期。"""
    errors: list[str] = []
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        tag = f"entries[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{tag} 不是对象")
            continue
        nodeid = entry.get("nodeid")
        reason = entry.get("reason")
        registered = entry.get("registered")
        if not isinstance(nodeid, str) or "::" not in nodeid:
            errors.append(f"{tag} nodeid 非法（需要 path::test）")
            continue
        if nodeid in seen:
            errors.append(f"{tag} nodeid 重复：{nodeid}")
        seen.add(nodeid)
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"{tag} 缺 reason（{nodeid}）")
        if not isinstance(registered, str):
            errors.append(f"{tag} 缺 registered 日期（{nodeid}）")
        else:
            try:
                date.fromisoformat(registered)
            except ValueError:
                errors.append(f"{tag} registered 不是 ISO 日期：{registered}")
    return errors


def nodeid_exists(nodeid: str, root: Path = PROJECT_ROOT) -> bool | None:
    """当前树里还有没有这个测试函数；文件缺失=False，读不了=None。

    参数化后缀 `[true]` 按函数名判定；类方法按最后一段方法名判定。
    """
    path_part, _, rest = nodeid.partition("::")
    if not rest:
        return False
    target = Path(root) / path_part.replace("\\", "/")
    if not target.exists():
        return False
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return None
    name = rest.split("::")[-1].split("[")[0].strip()
    if not name:
        return False
    return bool(re.search(_DEF_RE.format(name=re.escape(name)), text, re.M))


def compare(lastfailed: set[str], entries: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    known = {str(e["nodeid"]) for e in entries}
    return {
        "added": sorted(lastfailed - known),
        "fixed": sorted(known - lastfailed),
        "known": sorted(lastfailed & known),
    }


def load_in_flight(queue_path: Path) -> dict[str, str]:
    """在跑任务的独占文件 → 任务号；读不到队列就当没有（不阻塞看板）。"""
    try:
        data = json.loads(Path(queue_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    mapping: dict[str, str] = {}
    for item in data.get("items", []):
        if item.get("status") != "in_progress":
            continue
        for f in item.get("files") or []:
            mapping[str(f).replace("\\", "/").removeprefix("./")] = str(item.get("id"))
    return mapping


def split_in_flight(added: Sequence[str],
                    mapping: dict[str, str]) -> tuple[list[str], list[dict[str, str]]]:
    """把「新增」再拆一层：测试文件正被别的在跑任务改写 → 先观察，不算回归。

    否则并发开发 tick 一跑自己的 WIP 测试，看板就每天多一条"新增失败"，
    又回到报警脱敏的老路。
    """
    keep: list[str] = []
    in_flight: list[dict[str, str]] = []
    for nodeid in added:
        path = nodeid.partition("::")[0].replace("\\", "/").removeprefix("./")
        task = mapping.get(path)
        if task:
            in_flight.append({"nodeid": nodeid, "task": task})
        else:
            keep.append(nodeid)
    return keep, in_flight


def _rel(path: str) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return path


def _exists_cn(v: bool | None) -> str:
    if v is True:
        return "是"
    if v is False:
        return "否（改名/删除残留）"
    return "未知"


def _note_for(exists: bool | None, kind: str) -> str:
    if exists is False:
        return f"当前树没有这个 nodeid：可能是{kind}后的缓存残留，不是本轮真实变化"
    if exists is None:
        return "读取测试文件失败，无法判断是否存在"
    return ""


def build_payload(cache_path: Path, baseline_path: Path, queue_path: Path = DEFAULT_QUEUE) -> dict[str, Any]:
    failed = load_lastfailed(cache_path)
    base = load_baseline(baseline_path)
    entries = base["entries"]
    errors = validate_entries(entries)
    if errors:
        raise ValueError("白名单非法：" + "；".join(errors))
    diff = compare(failed, entries)
    added_ids, in_flight = split_in_flight(diff["added"], load_in_flight(queue_path))
    added = [{"nodeid": n, "exists": nodeid_exists(n), "note": _note_for(nodeid_exists(n), "改名")}
             for n in added_ids]
    fixed = [{"nodeid": n, "exists": nodeid_exists(n), "note": _note_for(nodeid_exists(n), "删除")}
             for n in diff["fixed"]]
    conclusion: list[str] = []
    if not added:
        conclusion.append("缓存里没有白名单之外的新失败。")
    else:
        conclusion.append(
            f"新增 {len(added)} 条：" + "、".join(f"`{x['nodeid']}`" for x in added)
            + ("；其中名存实亡的条目已标「当前树是否存在=否」，先别当真实回归。"
               if any(x["exists"] is False for x in added) else "。"))
    if in_flight:
        conclusion.append(
            f"另有 {len(in_flight)} 条落在在跑任务的测试文件上，先记观察、不算回归："
            + "、".join(f"`{x['nodeid']}`（{x['task']}）" for x in in_flight) + "。")
    if fixed:
        missing = [x["nodeid"] for x in fixed if x["exists"] is False]
        conclusion.append(
            f"白名单里 {len(fixed)} 条在缓存中已消失；"
            + (("其中 " + "、".join(f"`{n}`" for n in missing) + " 当前树已无此 nodeid，不能当修复读。")
               if missing else "（都还能在树里找到，按修复读）。"))
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "cache": str(cache_path),
            "baseline": str(baseline_path),
            "queue": str(queue_path),
            "cache_mtime": datetime.fromtimestamp(cache_path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
            "cache_count": len(failed),
        },
        "known": diff["known"],
        "added": added,
        "in_flight": in_flight,
        "fixed": fixed,
        "baseline_entries": entries,
        "conclusion": conclusion,
    }


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    rows = payload["baseline_entries"]
    added = payload["added"]
    fixed = payload["fixed"]
    in_flight = payload["in_flight"]
    lines = [
        "# 已知失败基线看板（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/test_baseline.py`（只解析缓存，不跑 pytest）",
        f"> 生成时间：{meta['run_at']}｜缓存 {_rel(meta['cache'])}（mtime {meta['cache_mtime']}）｜"
        f"白名单 {_rel(meta['baseline'])}（{len(rows)} 条）",
        "",
        "## 一句话",
        "",
        f"- 缓存里 {meta['cache_count']} 条失败：已知 {len(payload['known'])} / "
        f"**新增 {len(added)}** / 在跑任务文件上 {len(in_flight)} / 白名单里消失 {len(fixed)}。",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += ["", "## 新增失败（缓存有、白名单没有、也不在在跑任务的文件上）", ""]
    if added:
        lines += ["| nodeid | 当前树是否存在 | 备注 |", "|---|---|---|"]
        for item in added:
            lines.append(f"| `{item['nodeid']}` | {_exists_cn(item['exists'])} | {item['note']} |")
    else:
        lines.append("无。")
    lines += ["", "## 在跑任务文件上的失败（先观察，不算回归）", ""]
    if in_flight:
        lines += ["| nodeid | 占用任务 | 备注 |", "|---|---|---|"]
        for item in in_flight:
            lines.append(f"| `{item['nodeid']}` | {item['task']} | 该测试文件正被在跑任务改写，收工后再判 |")
    else:
        lines.append("无。")
    lines += ["", "## 白名单里消失（缓存已无这条）", ""]
    if fixed:
        lines += ["| nodeid | 当前树是否存在 | 备注 |", "|---|---|---|"]
        for item in fixed:
            lines.append(f"| `{item['nodeid']}` | {_exists_cn(item['exists'])} | {item['note']} |")
    else:
        lines.append("无。")
    lines += [
        "",
        "## 白名单（既存失败，不是修复清单）",
        "",
        "| nodeid | reason | 登记日期 |",
        "|---|---|---|",
    ]
    for entry in rows:
        lines.append(f"| `{entry['nodeid']}` | {entry['reason']} | {entry['registered']} |")
    lines += [
        "",
        "## 口径与局限",
        "",
        "- 只读 `.pytest_cache`：缓存本身可能过期（测试被改名/删除后条目仍留着），"
        "所以 added/fixed 都要先看「当前树是否存在」。",
        "- 白名单不代表这些失败已修；它只是把「每天重复出现的既存问题」从报警里摘出去。"
        "清账要另开任务，一条一条定位。",
        "- 缓存由并发跑测试的进程共同改写，本看板读到的是**生成那一刻**的快照；"
        "在跑任务文件上的失败单列，避免把并发 WIP 误报成回归。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="已知失败基线看板（只读缓存）")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--queue", default=str(DEFAULT_QUEUE))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)
    cache_path = Path(args.cache)
    baseline_path = Path(args.baseline)
    queue_path = Path(args.queue)
    try:
        payload = build_payload(cache_path, baseline_path, queue_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"基线看板无法生成：{exc}", flush=True)
        return 2
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"缓存 {payload['meta']['cache_count']} 条失败｜已知 {len(payload['known'])}｜"
          f"新增 {len(payload['added'])}｜在跑任务文件上 {len(payload['in_flight'])}｜"
          f"白名单里消失 {len(payload['fixed'])}", flush=True)
    for item in payload["added"]:
        print(f"+ {item['nodeid']}（当前树存在={_exists_cn(item['exists'])}）", flush=True)
    for item in payload["in_flight"]:
        print(f"~ {item['nodeid']}（{item['task']} 在跑，先观察）", flush=True)
    for item in payload["fixed"]:
        print(f"- {item['nodeid']}（当前树存在={_exists_cn(item['exists'])}）", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 1 if payload["added"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
