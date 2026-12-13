"""scripts/push_verify_semantics.py — push_guard --verify-only 的「既有分叉扣除」只读复算器（q-635）

问题（2026-12-07 实测）
------------------------
push_guard 判「本次推送成没成」用的是「本地 HEAD tree == 远端 main tree」。但这台仓库的历史
被重建过（ebd6206「git仓库损坏修复后重建快照」），有 3 个路径本地 blob 与远端长期不同：

- `.python-version`：本地 3.14.4 / 远端 3.14.10；
- `tests/test_b1_optimized.py`：远端多一段 `pytest.skip` 护栏，本地快照里没有；
- `tests/test_shared_daily.py`：同上属重建快照与远端链的差异。

这三条路径**之后再没有任何提交**（最近一次触碰 1f81e20 / ebd6206 / 8a0e2ad），而
`scripts/push_via_api.py` 只重放 `base..HEAD` 的变更集，永远不会带上它们。于是：
远端 main tree 恒与本地 HEAD tree 不同 → `settle_push` 走 `local_content_on_remote` 判 missing →
rc=4「未验证」。2026-12-07 全天 71 条「直连推送未验证」里 25 条只由这 3 条路径造成。

新口径（只读复算，不改 push_guard 默认 rc；改默认另提补丁）
----------------------------------------------------------
判「本次推送成没成」看两样证据，blob 差异再分「本次该带 / 仓库既有」：

1. **回执 tree 相等**：推送回执里的 `push tree <sha>` == 远端 main 的 tree →
   这次推送建出的内容确实落在远端（服务器建树回执，不依赖事后重读）；
2. **逐路径归属**：blob 不一致的路径若不在**本次重放提交的变更集**里，
   说明这条差异在本次推送之前就存在（本地快照 vs 远端旧链），单列为「仓库既有分叉」并从本次判定扣除；
3. **不许洗白**：差异路径若在本次变更集里却仍不一致（或没有变更集/回执证据），
   照旧判 UNVERIFIED——漏推不能被当成既有分叉。

用法
----
    python scripts/push_verify_semantics.py --replay-1632        # 离线复现 16:32 误判（真实记录值）
    python scripts/push_verify_semantics.py --live               # 真机只读：算本次差异并分类
    python scripts/push_verify_semantics.py --live --json        # 机器可读
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

RC_OK = 0            # 本次推送已到位；差异全为仓库既有分叉（已单列扣除）
RC_UNVERIFIED = 4    # 有本次该带的路径没到位 / 证据不足，不许判成功
RC_FAILED = 1        # 推送命令本身失败

# 2026-12-07 16:32 实测（离线可复现的真实对象，全部在本仓库里）
#   journal 16748：直连推送未验证 local 53963f32 → remote e3368753
#   journal 16752：push 上远端 tree e0f9f659（远端 main e3368753 同树）
#   当前 --verify-only：3 路径 blob 不一致（.python-version / tests/test_b1_optimized.py /
#   tests/test_shared_daily.py），rc=4
REPLAY_1632 = {
    "at": "2026-12-07T16:32:10",
    "local_commit": "53963f32",
    "remote_commit": "e3368753",
    "remote_tree": "e0f9f659",
    "pushed_tree": "e0f9f659",
}


def _git(*args: str) -> str:
    """只读 git 调用；失败返回空串（调用方按「读不到」处理）。"""
    try:
        proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip()


def tree_entries(tree: str) -> dict[str, str]:
    """tree sha → {路径: blob sha}；关 quotePath，避免中文路径被转义成另一条路径。"""
    out = _git("-c", "core.quotePath=false", "ls-tree", "-r", tree)
    entries: dict[str, str] = {}
    for ln in out.splitlines():
        m = re.match(r"^\s*\d+\s+blob\s+([0-9a-f]{40})\t(.+)$", ln)
        if m:
            entries[m.group(2)] = m.group(1)
    return entries


def diff_entries(local: dict[str, str], remote: dict[str, str]) -> list[dict]:
    """逐路径比对，side ∈ missing-remote / missing-local / blob（与 push_guard 同口径）。"""
    diffs: list[dict] = []
    for path in sorted(set(local) | set(remote)):
        if path not in remote:
            diffs.append({"path": path, "side": "missing-remote", "local": local[path][:8]})
        elif path not in local:
            diffs.append({"path": path, "side": "missing-local", "remote": remote[path][:8]})
        elif local[path] != remote[path]:
            diffs.append({"path": path, "side": "blob",
                          "local": local[path][:8], "remote": remote[path][:8]})
    return diffs


def _tree_equal(a: str, b: str) -> bool:
    """tree sha 相等（允许一侧是 ≥7 位的短 sha：回执/日志常只打 8 位）。"""
    if not a or not b:
        return False
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    short, full = sorted((a, b), key=len)
    return len(short) >= 7 and full.startswith(short)


def split_diffs(diffs: list[dict], touched_paths: set[str] | None) -> dict:
    """按「本次重放是否触及」把差异分成既有分叉 / 阻塞 / 远端领先。

    - touched_paths=None：没有本次变更集证据 → 所有本地侧差异都算阻塞（不许扣）；
    - missing-local（远端有、本地没有）是远端领先，不是本次推送的失分项，单列 remote_ahead；
    - missing-remote（本地有、远端没有）永远是阻塞：远端根本没有这条路径，不可能是「既有分叉」
      （2026-12-07 现场：别的路刚提交还没推上去时，若按变更集把它扣掉就会把真漏推洗白）。
    """
    pre: list[dict] = []
    blocking: list[dict] = []
    ahead: list[dict] = []
    for d in diffs:
        if d["side"] == "missing-local":
            ahead.append(d)
        elif d["side"] == "missing-remote":
            blocking.append(d)
        elif touched_paths is None or d["path"] in touched_paths:
            blocking.append(d)
        else:
            pre.append(d)
    return {"pre_existing": pre, "blocking": blocking, "remote_ahead": ahead}


def judge(*, ok: bool, local_tree: str, remote_tree: str, pushed_tree: str,
          diffs: list[dict], touched_paths: set[str] | None = None) -> dict:
    """新口径三态判定；返回 {verdict, rc, excluded, blocking, reason}。

    verdict ∈ ok / unverified / failed。excluded 即被扣除的「仓库既有分叉」路径清单。
    """
    if not ok:
        return {"verdict": "failed", "rc": RC_FAILED, "excluded": [], "blocking": [],
                "reason": "推送命令本身失败"}
    if not local_tree or not remote_tree:
        return {"verdict": "unverified", "rc": RC_UNVERIFIED, "excluded": [],
                "blocking": [], "reason": "缺本地或远端 tree sha"}
    split = split_diffs(diffs, touched_paths)
    receipt_ok = _tree_equal(pushed_tree, remote_tree)

    if split["blocking"]:
        return {"verdict": "unverified", "rc": RC_UNVERIFIED,
                "excluded": [d["path"] for d in split["pre_existing"]],
                "blocking": [d["path"] for d in split["blocking"]],
                "reason": f"{len(split['blocking'])} 个路径属于本次重放变更集却仍不一致"
                          "（漏推不许计作既有分叉）"}
    if local_tree == remote_tree:
        if diffs:
            return {"verdict": "unverified", "rc": RC_UNVERIFIED, "excluded": [],
                    "blocking": [], "reason": "tree 相等却给出非空差异清单（复核口径不自洽）"}
        return {"verdict": "ok", "rc": RC_OK, "excluded": [], "blocking": [],
                "reason": "tree 相等，逐路径复核无差异"}
    if pushed_tree and not receipt_ok:
        # 有回执却不等于远端 tree：这次建出的内容没落到远端（并发后远端前进也算未证实）
        return {"verdict": "unverified", "rc": RC_UNVERIFIED,
                "excluded": [d["path"] for d in split["pre_existing"]],
                "blocking": [d["path"] for d in split["blocking"]],
                "reason": f"回执 tree {pushed_tree[:8]} ≠ 远端 main tree {remote_tree[:8]}："
                          "这次推送建出的树没落到远端"}
    if not split["pre_existing"] and not split["remote_ahead"]:
        return {"verdict": "unverified", "rc": RC_UNVERIFIED, "excluded": [], "blocking": [],
                "reason": "tree 不等但没有可归属的差异（复核不全）"}
    if receipt_ok:
        return {"verdict": "ok", "rc": RC_OK,
                "excluded": [d["path"] for d in split["pre_existing"]],
                "blocking": [],
                "reason": f"回执 tree {pushed_tree[:8]} == 远端 main tree，本次推送已到位；"
                          f"{len(split['pre_existing'])} 条差异为仓库既有分叉（已扣除）"}
    if touched_paths is not None:
        return {"verdict": "ok", "rc": RC_OK,
                "excluded": [d["path"] for d in split["pre_existing"]],
                "blocking": [],
                "reason": f"无回执，但 {len(split['pre_existing'])} 条差异均不在本次重放变更集里"
                          "（仓库既有分叉，已扣除）"}
    return {"verdict": "unverified", "rc": RC_UNVERIFIED, "excluded": [],
            "blocking": [], "reason": "既无回执 tree 相等，也无本次重放变更集，无法扣除"}


def legacy_judge(*, ok: bool, local_tree: str, remote_tree: str,
                 diffs: list[dict]) -> dict:
    """push_guard 现口径（q-462/q-572）：tree 不等即未验证；不看「差异归属」。"""
    if not ok:
        return {"verdict": "failed", "rc": RC_FAILED, "reason": "推送命令失败"}
    if not local_tree or not remote_tree:
        return {"verdict": "unverified", "rc": RC_UNVERIFIED, "reason": "缺 tree"}
    if local_tree == remote_tree:
        return {"verdict": "ok", "rc": RC_OK, "reason": "tree 相等"}
    bad = [d["path"] for d in diffs if d["side"] in ("missing-remote", "blob")]
    if bad:
        return {"verdict": "unverified", "rc": RC_UNVERIFIED,
                "reason": f"tree 不一致：本地 {len(bad)} 个路径不在远端或内容不同"
                          f"（{', '.join(bad)}）"}
    return {"verdict": "unverified", "rc": RC_UNVERIFIED, "reason": "tree 不一致且无可归属差异"}


def touched_paths_since(base: str) -> set[str] | None:
    """本次在途变更集：base..HEAD 的逐路径变更；base 缺失/读不到返回 None（不许扣）。"""
    if not base or not _git("rev-parse", "--verify", f"{base}^{{commit}}"):
        return None
    out = _git("diff", "--name-only", base, "HEAD")
    return {ln.strip() for ln in out.splitlines() if ln.strip()}


def replay_1632() -> dict:
    """离线复现 16:32 误判：用本仓库真实对象算差异，输出新旧两套判定。"""
    local_commit, remote_commit = REPLAY_1632["local_commit"], REPLAY_1632["remote_commit"]
    if not _git("cat-file", "-t", local_commit) or not _git("cat-file", "-t", remote_commit):
        raise SystemExit("REPLAY 对象缺失：需要本地仓库同时有 53963f32 与 e3368753")
    local_tree = _git("rev-parse", f"{local_commit}^{{tree}}")
    remote_tree = _git("rev-parse", f"{remote_commit}^{{tree}}")
    if remote_tree != REPLAY_1632["remote_tree"] and not remote_tree.startswith(
            REPLAY_1632["remote_tree"]):
        raise SystemExit(f"远端 tree 与记录不符：{remote_tree} != {REPLAY_1632['remote_tree']}")
    diffs = diff_entries(tree_entries(local_tree), tree_entries(remote_tree))
    # 本次重放变更集：以「被推的那个提交 53963f3」自己的 diff 为准（离线可查的硬证据）
    changed = set(_git("diff-tree", "-r", "--no-commit-id", "--name-only", local_commit)
                  .splitlines())
    old = legacy_judge(ok=True, local_tree=local_tree, remote_tree=remote_tree, diffs=diffs)
    new = judge(ok=True, local_tree=local_tree, remote_tree=remote_tree,
                pushed_tree=REPLAY_1632["pushed_tree"], diffs=diffs, touched_paths=changed)
    return {"local_commit": local_commit, "remote_commit": remote_commit,
            "local_tree": local_tree, "remote_tree": remote_tree,
            "pushed_tree": REPLAY_1632["pushed_tree"], "diffs": diffs,
            "legacy": old, "semantics": new}


def live() -> dict:
    """真机只读：拉当前远端树，按「本次在途变更集」给差异归属；不推送、不写引用。"""
    spec = importlib.util.spec_from_file_location("push_guard_for_semantics",
                                                  ROOT / "ops" / "push_guard.py")
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    res = guard.verify_blobs()
    if res["state"] == "unknown":
        return {"verdict": "unverified", "rc": RC_UNVERIFIED,
                "reason": f"blob 复核判不了：{res['error']}", "diffs": []}
    base, _remote, source = guard.baseline_ref()
    touched = touched_paths_since(base) if source == "pushed_state" else None
    diffs = res.get("mismatches") or []
    info = {"local_head": guard.local_head(), "local_tree": res["local_tree"],
            "remote_tree": res["remote_tree"]}
    # partial：有路径没复核到时不许把「没看见」当一致
    out = judge(ok=True, local_tree=info["local_tree"], remote_tree=info["remote_tree"],
                pushed_tree="", diffs=diffs, touched_paths=touched)
    out.update({"info": info, "baseline": source, "baseline_local": base,
                "touched": sorted(touched or []), "checked": res.get("checked"),
                "unreviewed": len(res.get("unreviewed") or []), "diffs": diffs})
    if res["state"] == "partial" and out["verdict"] == "ok":
        out = dict(out, verdict="unverified", rc=RC_UNVERIFIED,
                   reason=f"{len(res.get('unreviewed') or [])} 条路径未复核，不能判成功")
    return out


def _print_verdict(tag: str, v: dict) -> None:
    print(f"[{tag}] {v['verdict'].upper()} rc={v['rc']} — {v.get('reason', '')}")
    if v.get("excluded"):
        print(f"  既有分叉扣除 {len(v['excluded'])} 条：")
        for p in v["excluded"]:
            print(f"    - {p}")
    if v.get("blocking"):
        print("  阻塞（本次该带却没到位）：")
        for p in v["blocking"]:
            print(f"    - {p}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="push_guard --verify-only 既有分叉扣除的只读复算器")
    ap.add_argument("--replay-1632", action="store_true",
                    help="离线复现 2026-12-07 16:32 的 rc=4 误判，并给出扣除后判定")
    ap.add_argument("--live", action="store_true", help="真机只读：算当前差异并分类（不推送）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    if args.replay_1632:
        r = replay_1632()
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return 0
        print(f"复现 16:32：local {r['local_commit']} tree {r['local_tree'][:8]}；"
              f"remote {r['remote_commit']} tree {r['remote_tree'][:8]}；"
              f"回执 push tree {r['pushed_tree'][:8]}")
        print(f"差异 {len(r['diffs'])} 条：")
        for d in r["diffs"]:
            print(f"  - [{d['side']}] {d['path']} local={d.get('local', '-')} "
                  f"remote={d.get('remote', '-')}")
        _print_verdict("旧口径", r["legacy"])
        _print_verdict("新口径", r["semantics"])
        return 0

    if args.live:
        r = live()
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return 0
        info = r.get("info") or {}
        print(f"local HEAD {str(info.get('local_head') or '?')[:8]} tree "
              f"{str(info.get('local_tree') or '?')[:8]}；remote tree "
              f"{str(info.get('remote_tree') or '?')[:8]}；已复核 {r.get('checked')} 个路径")
        print(f"基线 {r.get('baseline')} local {str(r.get('baseline_local') or '?')[:8]}；"
              f"在途变更 {len(r.get('touched') or [])} 条")
        for d in r.get("diffs") or []:
            print(f"  - [{d['side']}] {d['path']} local={d.get('local', '-')} "
                  f"remote={d.get('remote', '-')}")
        _print_verdict("新口径", r)
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
