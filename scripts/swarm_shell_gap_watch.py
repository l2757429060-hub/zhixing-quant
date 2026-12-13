#!/usr/bin/env python3
"""swarm 第二通道恢复验收器：shell/pytest 从 1 条到 >=2 条的机器门槛。

q-877 探针（``scripts/swarm_shell_gap_probe.py``）给出某一时刻的逐通道能力快照；
本验收器把「基线快照」和「当前快照」放在一起，回答一个二值问题：

    shell_capable_healthy_count 是否已经从基线水平恢复到了 >= 2？

口径（与 q-886 验收一致）：

- 当前 ``shell_capable_healthy_count < 2`` → **rc=2**，逐条列出缺 shell 的通道及原因；
- 当前 ``shell_capable_healthy_count >= 2`` → **rc=0**，打印相对基线新增的 shell 通道；
- 基线/当前 payload 不可读、字段自相矛盾、或当前快照缺 ``channels`` 导致无法列缺 → **rc=1**。
  ``audit`` 缺失时健康未知，不冒充健康：仍按当前 shell 计数（通常为 0）判 rc=2，
  并明确写「健康未知（audit 缺失）」，不当作恢复通过。

**只读**：本脚本不写 ``platforms.json`` / ``slot_policy.json`` / dispatcher 状态，
也不改并发；唯一写盘行为是显式 ``--out`` 落一份 JSON 验收结果。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "reports" / "swarm_shell_gap_2026-12.json"
PROBE_SCRIPT = ROOT / "scripts" / "swarm_shell_gap_probe.py"
SCHEMA = "swarm_shell_gap_watch/v1"
THRESHOLD = 2


def _iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).isoformat(timespec="seconds")


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, "payload 不是 JSON 对象"
    return data, ""


def _shell_facts(payload: dict[str, Any]) -> tuple[list[str], int, str]:
    """返回 (健康且 shell 的通道 id 列表, 计数, 错误)。

    以 ``summary.shell_capable_healthy(_count)`` 为主口径；只要 payload 带
    ``channels``，就用逐通道字段交叉复核，避免 summary 被手改成假通过。
    """
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return [], 0, "缺 summary 对象"
    ids = summary.get("shell_capable_healthy")
    count = summary.get("shell_capable_healthy_count")
    if ids is None and count is None:
        return [], 0, "summary 缺 shell_capable_healthy 与 shell_capable_healthy_count"
    if ids is None:
        ids = []
    if not isinstance(ids, list):
        return [], 0, "shell_capable_healthy 不是列表"
    ids = [str(x) for x in ids]
    if len(set(ids)) != len(ids):
        return [], 0, f"shell_capable_healthy 有重复项：{ids}"
    if count is None:
        count = len(ids)
    try:
        count = int(count)
    except (TypeError, ValueError):
        return [], 0, "shell_capable_healthy_count 不是整数"

    channels = payload.get("channels")
    if isinstance(channels, list):
        recomputed = [
            str(row.get("id")) for row in channels
            if isinstance(row, dict)
            and row.get("healthy") is True
            and row.get("shell") == "yes"
        ]
        if set(recomputed) != set(ids) or len(recomputed) != count:
            return [], 0, (
                f"payload 自相矛盾：summary count={count} ids={ids}，"
                f"channels 重算={recomputed}"
            )
    if len(ids) != count:
        return [], 0, f"payload 自相矛盾：count={count} 但 ids 有 {len(ids)} 条"
    return ids, count, ""


def _pytest_facts(payload: dict[str, Any]) -> tuple[list[str], int]:
    """pytest 是次要展示项：验收只卡 shell，但把 pytest 承接一起打出来。"""
    summary = payload.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    ids = summary.get("pytest_capable_healthy")
    if not isinstance(ids, list):
        channels = payload.get("channels")
        if isinstance(channels, list):
            ids = [
                str(row.get("id")) for row in channels
                if isinstance(row, dict)
                and row.get("healthy") is True
                and row.get("pytest") == "yes"
            ]
        else:
            ids = []
    ids = [str(x) for x in ids]
    return ids, len(ids)


def _missing_reason(row: dict[str, Any]) -> str:
    """解释一条通道为什么不算「健康且 shell」。

    顺序：未启用/已暂停（当前阻断）→ 已知缺 shell 能力（结构性阻断，
    即使恢复健康也补不上）→ 健康未知/不健康 → caps 未知。
    """
    if row.get("enabled") is False:
        return "未启用（enabled=false）"
    if row.get("paused") is True:
        return "已暂停（paused=true）"
    shell = row.get("shell")
    if shell == "no":
        caps = row.get("caps")
        caps_txt = ",".join(str(x) for x in caps) if isinstance(caps, list) else "?"
        return f"缺 shell 能力（caps={caps_txt}）"
    healthy = row.get("healthy")
    if healthy is not True:
        status = str(row.get("status") or "")
        if healthy is None or row.get("health_source") == "unknown":
            # probe 的 status 本身可能就是「健康未知（audit 不可用）」，不再套一层。
            return status if "健康未知" in status else f"健康未知（{status or 'audit 缺失'}）"
        return f"不健康（{status or '受阻'}）"
    if shell == "unknown":
        return "shell 能力未知（配置缺 caps）"
    return "shell 可用但未计入"


def _snapshot(payload: dict[str, Any], path: str) -> dict[str, Any]:
    summary = payload.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    return {
        "path": path,
        "generated_at": str(payload.get("generated_at") or ""),
        "verdict": str(payload.get("verdict") or ""),
        "audit_verdict": str(payload.get("audit_verdict") or ""),
        "shell_capable_healthy": [str(x) for x in (summary.get("shell_capable_healthy") or [])],
        "shell_capable_healthy_count": summary.get("shell_capable_healthy_count"),
        "warnings": [str(x) for x in (summary.get("warnings") or [])],
    }


def _unknown(error: str, *, baseline_path: str, probe_source: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "generated_at": _iso(),
        "verdict": "unknown",
        "rc": 1,
        "threshold": THRESHOLD,
        "baseline": {"path": baseline_path},
        "current": {},
        "newly_added_shell": [],
        "missing_shell": [],
        "pytest": {},
        "probe_source": probe_source,
        "error": error,
        "notes": ["无法验收 ≠ 已恢复；rc=1 不当作通过。"],
    }


def evaluate(baseline: dict[str, Any], current: dict[str, Any], *,
             baseline_path: str = "", probe_source: str = "payload") -> dict[str, Any]:
    """纯计算：基线 vs 当前，返回带 rc 的验收结果。不读盘、不写盘。"""
    b_ids, b_count, b_err = _shell_facts(baseline)
    if b_err:
        return _unknown(f"基线不可用：{b_err}", baseline_path=baseline_path,
                        probe_source=probe_source)
    c_ids, c_count, c_err = _shell_facts(current)
    if c_err:
        return _unknown(f"当前 payload 不可用：{c_err}", baseline_path=baseline_path,
                        probe_source=probe_source)

    channels = current.get("channels")
    if c_count < THRESHOLD and not isinstance(channels, list):
        return _unknown("当前 payload 缺 channels，无法列出缺 shell 的通道",
                        baseline_path=baseline_path, probe_source=probe_source)

    missing: list[dict[str, str]] = []
    if c_count < THRESHOLD:
        for row in channels or []:
            if not isinstance(row, dict):
                continue
            if row.get("healthy") is True and row.get("shell") == "yes":
                continue
            missing.append({
                "id": str(row.get("id") or "<missing:id>"),
                "reason": _missing_reason(row),
            })

    b_pytest, b_pytest_count = _pytest_facts(baseline)
    c_pytest, c_pytest_count = _pytest_facts(current)
    notes: list[str] = []
    if "audit_unavailable" in [str(x) for x in ((current.get("summary") or {}).get("warnings") or [])]:
        notes.append("当前快照 audit 不可用：健康为 unknown，不冒充已恢复。")
    if c_count >= THRESHOLD and c_pytest_count < THRESHOLD:
        notes.append(
            f"shell 门槛已过，但 pytest 承接仍只有 {c_pytest_count} 条"
            f"（{', '.join(c_pytest) or '无'}）；按 q-886 验收只卡 shell，pytest 单列提示。"
        )

    passed = c_count >= THRESHOLD
    baseline_set = set(b_ids)
    newly = sorted(set(c_ids) - baseline_set)
    return {
        "schema": SCHEMA,
        "generated_at": _iso(),
        "verdict": "pass" if passed else "gap",
        "rc": 0 if passed else 2,
        "threshold": THRESHOLD,
        "baseline": {**_snapshot(baseline, baseline_path),
                      "pytest_capable_healthy": b_pytest,
                      "pytest_capable_healthy_count": b_pytest_count},
        "current": {**_snapshot(current, "probe"),
                     "pytest_capable_healthy": c_pytest,
                     "pytest_capable_healthy_count": c_pytest_count},
        "newly_added_shell": newly,
        "missing_shell": missing,
        "pytest": {
            "baseline_count": b_pytest_count,
            "current_count": c_pytest_count,
            "shortfall": c_pytest_count < THRESHOLD,
        },
        "probe_source": probe_source,
        "error": "",
        "notes": notes,
    }


def _run_probe(root: Path, timeout: int = 180) -> tuple[dict[str, Any] | None, str]:
    """跑 q-877 探针拿当前 payload。probe 的 rc=2 是 critical 的有效输出。"""
    script = root / "scripts" / "swarm_shell_gap_probe.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--json"],
            cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if proc.returncode not in (0, 2):
        return None, f"probe rc={proc.returncode}: {(proc.stderr or '')[:200]}"
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        return None, f"probe JSON 解析失败：{exc}"
    if not isinstance(data, dict):
        return None, "probe 输出不是 JSON 对象"
    return data, ""


def _render_text(result: dict[str, Any]) -> str:
    lines = [
        f"swarm 第二通道恢复验收｜{result.get('verdict')}｜rc={result.get('rc')}"
        f"｜门槛 shell>={result.get('threshold')}"
    ]
    if result.get("error"):
        lines.append(f"错误：{result['error']}")
        return "\n".join(lines)
    b = result.get("baseline") or {}
    c = result.get("current") or {}
    lines.append(
        f"基线 {b.get('path') or '-'}（{b.get('generated_at') or '-'}）："
        f"shell={b.get('shell_capable_healthy_count')} {b.get('shell_capable_healthy')}"
        f"｜pytest={b.get('pytest_capable_healthy_count')}"
    )
    lines.append(
        f"当前（{c.get('generated_at') or '-'}，audit={c.get('audit_verdict') or '-'}）："
        f"shell={c.get('shell_capable_healthy_count')} {c.get('shell_capable_healthy')}"
        f"｜pytest={c.get('pytest_capable_healthy_count')}"
    )
    if result.get("rc") == 0:
        newly = result.get("newly_added_shell") or []
        if newly:
            lines.append(f"新增 shell 通道（{len(newly)}）：{', '.join(newly)}")
        else:
            lines.append("新增 shell 通道：无（基线已 >=2 或名单未变）")
    else:
        missing = result.get("missing_shell") or []
        lines.append(f"缺 shell 的通道（{len(missing)}）：")
        for item in missing:
            lines.append(f"- {item['id']}：{item['reason']}")
    for note in result.get("notes") or []:
        lines.append(f"注意：{note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="swarm 第二通道恢复验收：shell_capable_healthy_count 是否 >=2")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE),
                    help="q-877 基线 JSON（默认 reports/swarm_shell_gap_2026-12.json）")
    ap.add_argument("--probe-json", default="",
                    help="复用已落盘的当前 probe payload；不传则现场跑 q-877 探针")
    ap.add_argument("--root", default=str(ROOT), help="项目根（测试/演练用）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--out", default="", help="把验收 JSON 写到指定路径（唯一写盘行为）")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    probe_source = "file" if args.probe_json else "subprocess"
    baseline, b_err = _load_json(Path(args.baseline))
    if b_err:
        result = _unknown(f"读不到基线 {args.baseline}：{b_err}",
                          baseline_path=args.baseline, probe_source=probe_source)
    else:
        if args.probe_json:
            current, c_err = _load_json(Path(args.probe_json))
        else:
            current, c_err = _run_probe(root)
        if c_err:
            result = _unknown(f"读不到当前 probe payload：{c_err}",
                              baseline_path=args.baseline, probe_source=probe_source)
        else:
            result = evaluate(baseline, current, baseline_path=args.baseline,
                              probe_source=probe_source)

    text = (json.dumps(result, ensure_ascii=False, indent=2) if args.json
            else _render_text(result))
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(out)
        print(f"已写 {out}", file=sys.stderr)
    return int(result.get("rc") or 0)


if __name__ == "__main__":
    raise SystemExit(main())
