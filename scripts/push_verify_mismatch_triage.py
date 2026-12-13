#!/usr/bin/env python3
"""scripts/push_verify_mismatch_triage.py — verify-only MISMATCH 只读归因（q-873）

`ops/push_guard.py --verify-only` 只回答「哪些路径的 blob 不一致」，不回答「谁的责任」。
本脚本把每条 MISMATCH 归成四类（acceptance #2），并附证据：

- `uncommitted_local`：本地工作区有未提交改动，且 HEAD 与远端同一 blob——差异是本机的；
- `remote_older`：本机 HEAD 已前进，远端 blob 在本地历史里存在（远端只是旧版）；
- `both_changed`：两边 blob 不同，且远端 blob 不在本地历史里（真分叉，别自动覆盖）；
- `unknown`：单边缺失 / git 读不到 / 远端树没有该路径，判不了就明说。

数据来源全部只读：`push_guard.verify_blobs()` 给路径与两侧 blob 短 sha；git
`status --porcelain` 判工作区是否脏；`git rev-parse HEAD:<path>` 拿本地提交版；
`git log --find-object=<remote blob> -- <path>` 判远端 blob 是否出现过在本地历史。
不写引用、不改文件、不 force push。

用法：
    python scripts/push_verify_mismatch_triage.py
    python scripts/push_verify_mismatch_triage.py --json
    python scripts/push_verify_mismatch_triage.py --limit 20
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GUARD_SCRIPT = PROJECT_ROOT / "ops" / "push_guard.py"

KINDS = ("uncommitted_local", "remote_older", "both_changed", "unknown")
KIND_LABEL = {
    "uncommitted_local": "本机未提交",
    "remote_older": "远端旧版（本机已前进）",
    "both_changed": "双方都改（真分叉）",
    "unknown": "判不了",
}


def load_guard() -> Any:
    spec = importlib.util.spec_from_file_location("_push_guard_for_triage", GUARD_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def classify_record(rec: dict[str, Any]) -> str:
    """纯判定：只看证据字段，四类 + unknown。"""
    if rec.get("error") or rec.get("side") in ("missing-remote", "missing-local"):
        return "unknown"
    head, remote = rec.get("head") or "", rec.get("remote") or ""
    if not head or not remote:
        return "unknown"
    if head == remote:
        return "uncommitted_local" if rec.get("dirty") else "unknown"
    if rec.get("dirty"):
        # 工作区还没提交，本地提交本身也与远端不同：两边都有事
        return "both_changed"
    return "remote_older" if rec.get("remote_in_history") else "both_changed"


def git(*args: str, root: Path = PROJECT_ROOT) -> tuple[int, str]:
    proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    return proc.returncode, (proc.stdout or "").strip()


def inspect_path(path: str, remote_blob: str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """只读拿证据：工作区是否脏、HEAD blob、远端 blob 是否在本地历史出现。"""
    rec: dict[str, Any] = {"path": path, "remote": remote_blob}
    rc, out = git("status", "--porcelain", "--", path, root=root)
    if rc != 0:
        rec["error"] = f"git status rc={rc}"
        return rec
    rec["dirty"] = bool(out)
    rc, out = git("rev-parse", "--verify", f"HEAD:{path}", root=root)
    rec["head"] = out[:8] if rc == 0 and out else ""
    rc, out = git("log", "--format=%H", "--find-object", remote_blob, "--", path, root=root)
    rec["remote_in_history"] = rc == 0 and bool(out)
    return rec


def triage(mismatches: Sequence[dict[str, Any]],
           inspector: Callable[[str, str], dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """给每条差异贴归因；inspector 可注入（测试用），默认走 git。"""
    out: list[dict[str, Any]] = []
    for m in mismatches:
        path = str(m.get("path") or "")
        remote = str(m.get("remote") or "")
        rec = {"path": path, "side": m.get("side"), "remote": remote,
               "local": m.get("local") or ""}
        if not remote:
            rec["error"] = "远端 blob 缺失"   # missing-remote / missing-local 都无 remote sha
        else:
            rec.update((inspector or inspect_path)(path, remote))
        verdict = classify_record(rec)
        out.append({**rec, "verdict": verdict, "label": KIND_LABEL[verdict]})
    return out


def run(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    guard = load_guard()
    verify = guard.verify_blobs()
    if verify.get("state") == "unknown":
        return {"state": "unknown", "error": verify.get("error"), "rows": [], "rc": 2}
    rows = triage(verify.get("mismatches") or [],
                  inspector=lambda p, r: inspect_path(p, r, root=root))
    counts = {k: 0 for k in KINDS}
    for row in rows:
        counts[row["verdict"]] += 1
    return {"state": verify.get("state"), "local_tree": verify.get("local_tree"),
            "remote_tree": verify.get("remote_tree"), "counts": counts,
            "rows": rows, "rc": 0}


def print_result(res: dict[str, Any]) -> None:
    if res["rc"] != 0:
        print(f"TRIAGE_ABORT rc=2：verify 取不到（{res.get('error')}）", file=sys.stderr)
        return
    print(f"verify 状态 {res['state']}｜差异 {len(res['rows'])} 条"
          f"｜local tree {res['local_tree'][:8] if res.get('local_tree') else '?'}"
          f" vs remote tree {res['remote_tree'][:8] if res.get('remote_tree') else '?'}")
    print("归因：" + "｜".join(f"{KIND_LABEL[k]} {res['counts'][k]}" for k in KINDS))
    for row in res["rows"]:
        ev = []
        if row.get("dirty"):
            ev.append("工作区脏")
        if row.get("head") is not None and row.get("remote"):
            ev.append(f"head {row['head'] or '-'} vs remote {row['remote']}")
        if row.get("remote_in_history"):
            ev.append("远端blob在本地历史")
        if row.get("error"):
            ev.append(row["error"])
        print(f"  [{row['verdict']}] {row['path']}"
              + (f"｜{'、'.join(ev)}" if ev else ""))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="verify-only MISMATCH 只读归因（不写引用）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        res = run()
    except Exception as exc:  # noqa: BLE001 —— 取证失败不许装成 0
        print(f"TRIAGE_ABORT rc=2：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return res["rc"]
    print_result(res)
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
