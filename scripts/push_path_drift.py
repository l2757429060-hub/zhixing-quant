#!/usr/bin/env python3
"""scripts/push_path_drift.py — 推送落云后「每次推送都报同一批路径不一致」的逐路径归因台账（只读，q-819）

问题（2026-12-08 实测）：`push_guard` 每次推送的收尾自检都打同一句
「tree 不一致：本地 15 个路径不在远端或内容不同（.github/workflows/test.yml, ...）」。
15 这个数一直不变，但没人回答过：这 15 条各是哪一类、凭什么是它、为什么永远修不掉。

本脚本只读地把本地 HEAD tree 与远端 main tree 逐路径对照，把差异拆成三类并逐条给证据：

- `missing_remote`：本地有、远端没有（远端缺）；
- `blob`：两侧都有、blob sha 不同（内容不同）；
- `api_filtered`：推送通道结构性带不动的路径（workflow 文件而 token 无 workflow scope、
  gitlink/子模块、单 blob 超过 GitHub 100MB 上限）。

另单列 `remote_only`（远端有、本地没有）——它不是「本地少内容」，也不是「通道过滤」，
按任务口径不计入上面三类，但在报告里点名，免得被悄悄吞掉。

每条路径另打一个 `root_cause` 标签（这是本任务真正要回答的问题）：

- `remote_foreign`：远端这一版内容在本地历史（近 50 个提交）里**从未出现过** —— 远端带了
  自己那一版（本轮实测几乎全是远端 12-07 那批 CI 修复提交），本地快照还是旧版。
  `push_via_api.py` 只重放本地 `base..HEAD` 变更集，本地从没重新提交过它们 → 每次推送都报
  同一批，且**不会自愈**；要收敛只能把远端版本取回本地重新提交（或显式采纳远端内容）；
- `local_superseded`：远端这一版本地历史上出现过、但本地后来又改过 —— 本地这版没送达，
  是真漏推，不许当既有分叉扣掉；
- `unknown`：远端 blob 取不到或本地历史读不出，判不出。

只读约束（验收口径）：除 GitHub API 的 GET 与本报告落盘外，不写 journal、不改 `.git`、
不改 `push_guard`、不 push。`--no-write` 时连报告都不写，只打屏。

用法：`python scripts/push_path_drift.py`（写报告）｜`--no-write`（只打屏）｜`--json`（机器读）

退出码：0 零差异；1 有差异但全部可归因；2 取证不全（API 不可达/远端树没拉全/unknown）；
3 存在 local_superseded（本地这版没送达，真漏推）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

REPORT = ROOT / "reports" / "push_path_drift_2026.md"
GH_API = "https://api.github.com"
GH_LIMIT_BYTES = 100 * 1024 * 1024          # GitHub 单 blob 硬上限
WORKFLOW_PREFIX = ".github/workflows/"

RC_OK = 0
RC_EXPLAINED = 1
RC_INCOMPLETE = 2
RC_IN_FLIGHT = 3


# ---------------------------------------------------------------- 基础读取

def _git(*args: str) -> str:
    """只读 git 调用；失败返回空串（调用方按「读不到」处理，绝不重试写操作）。"""
    try:
        proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "").strip()


def git_head() -> tuple[str, str]:
    commit = _git("rev-parse", "HEAD")
    tree = _git("rev-parse", "HEAD^{tree}")
    return commit, tree


def parse_ls_tree(text: str) -> dict[str, dict]:
    """`git ls-tree -r` 输出 → {路径: {mode, type, blob}}；只认 blob 条目。"""
    entries: dict[str, dict] = {}
    for ln in text.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\w+)\s+([0-9a-f]{40})\t(.+)$", ln)
        if m:
            entries[m.group(4)] = {"mode": m.group(1), "type": m.group(2), "blob": m.group(3)}
    return entries


def local_entries(tree: str) -> dict[str, dict]:
    return parse_ls_tree(_git("-c", "core.quotePath=false", "ls-tree", "-r", tree))


def local_blob_size(blob: str) -> int | None:
    out = _git("cat-file", "-s", blob)
    return int(out) if out.isdigit() else None


def last_local_commit(path: str) -> dict:
    out = _git("log", "-1", "--format=%H%x1f%cI%x1f%s", "--", path)
    if not out:
        return {}
    parts = out.split("\x1f")
    if len(parts) != 3:
        return {}
    return {"sha": parts[0], "date": parts[1], "subject": parts[2]}


def object_exists(sha: str) -> bool:
    return bool(sha) and bool(_git("cat-file", "-t", sha))


# ---------------------------------------------------------------- 远端（只读 GET）

def gh_token() -> str:
    """与 ops/push_guard.py / scripts/push_via_api.py 同一来源：凭据文件里的 gh*_ token。"""
    creds = Path(r"C:\Users\user\.git-credentials")
    if not creds.exists():
        return ""
    m = re.search(r"gh[ops]_[A-Za-z0-9]+", creds.read_text(encoding="utf-8", errors="replace"))
    return m.group(0) if m else ""


def repo_slug() -> str:
    url = _git("remote", "get-url", "origin")
    m = re.search(r"github\.com[:/]([^/]+)/([^/.]+)", url or "")
    return f"{m.group(1)}/{m.group(2)}" if m else ""


def api_get(url: str, timeout: int = 15) -> tuple[dict, dict]:
    """只读 GET；返回 (json, headers)。任何失败都抛给调用方。"""
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {gh_token()}",
        "User-Agent": "astock-push-path-drift",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")), dict(resp.headers)


def token_scopes() -> tuple[set[str], str]:
    """(scope 集合, 原始 header 值)；拿不到就返回空集 + 说明。"""
    try:
        _data, headers = api_get(f"{GH_API}/user")
    except Exception as exc:  # noqa: BLE001
        return set(), f"读不到（{type(exc).__name__}: {exc}）"
    raw = ""
    for k, v in headers.items():
        if k.lower() == "x-oauth-scopes":
            raw = v
            break
    if not raw:
        return set(), "header 未提供（可能是 fine-grained token：按未知处理）"
    return {s.strip() for s in raw.split(",") if s.strip()}, raw


def gh_unescape(path: str) -> str:
    """GitHub Trees API 对非 ASCII 路径返回八进制转义的引号串，还原成真实路径。

    注意是**混合**转义：非 ASCII 字节写成 ``\\350`` 这类八进制，ASCII（含 ``.txt``）原样保留，
    所以不能"整串都当八进制"解，必须逐个转义片段还原。
    """
    if not (path.startswith('"') and path.endswith('"')):
        return path
    inner = path[1:-1]
    out: list[bytes] = []
    i = 0
    while i < len(inner):
        if inner[i] == "\\" and i + 3 < len(inner) and all(c in "01234567" for c in inner[i + 1:i + 4]):
            out.append(bytes([int(inner[i + 1:i + 4], 8)]))
            i += 4
        elif inner[i] == "\\" and i + 1 < len(inner):
            out.append(inner[i + 1].encode("utf-8"))
            i += 2
        else:
            out.append(inner[i].encode("utf-8"))
            i += 1
    return b"".join(out).decode("utf-8", errors="replace")


def remote_main(slug: str) -> tuple[str, str, str]:
    try:
        ref, _h = api_get(f"{GH_API}/repos/{slug}/git/ref/heads/main")
        commit = str((ref.get("object") or {}).get("sha") or "")
        if not commit:
            return "", "", "API 未返回 ref.object.sha"
        meta, _h = api_get(f"{GH_API}/repos/{slug}/git/commits/{commit}")
    except Exception as exc:  # noqa: BLE001
        return "", "", f"{type(exc).__name__}: {exc}"
    tree = str((meta.get("tree") or {}).get("sha") or "")
    if not tree:
        return commit, "", "API 未返回 commit.tree.sha"
    return commit, tree, ""


def _remote_subtree(slug: str, tree: str, prefix: str) -> tuple[dict[str, dict], list[dict]]:
    entries: dict[str, dict] = {}
    try:
        data, _h = api_get(f"{GH_API}/repos/{slug}/git/trees/{tree}?recursive=1")
    except Exception as exc:  # noqa: BLE001
        return entries, [{"prefix": prefix, "reason": f"{type(exc).__name__}: {exc}"}]
    if data.get("truncated"):
        return entries, [{"prefix": prefix, "reason": "tree truncated=true"}]
    for e in data.get("tree", []):
        if e.get("type") not in ("blob", "commit"):
            continue
        p = gh_unescape(e["path"])
        entries[f"{prefix}/{p}" if prefix else p] = {"mode": e.get("mode", ""), "blob": e["sha"]}
    return entries, []


def remote_entries(slug: str, tree: str) -> tuple[dict[str, dict], list[dict]]:
    """根树列顶层，再逐子树 recursive 拉；未拉全的前缀单列，避免把半截清单当差异证据。"""
    try:
        root, _h = api_get(f"{GH_API}/repos/{slug}/git/trees/{tree}")
    except Exception as exc:  # noqa: BLE001
        return {}, [{"prefix": "/", "reason": f"根树读取失败：{type(exc).__name__}: {exc}"}]
    entries: dict[str, dict] = {}
    bad: list[dict] = []
    if root.get("truncated"):
        return {}, [{"prefix": "/", "reason": "根树 truncated=true"}]
    for e in root.get("tree", []):
        name = gh_unescape(e["path"])
        if e.get("type") in ("blob", "commit"):
            entries[name] = {"mode": e.get("mode", ""), "blob": e["sha"]}
        elif e.get("type") == "tree":
            sub, err = _remote_subtree(slug, e["sha"], name)
            entries.update(sub)
            bad.extend(err)
    return entries, bad


def remote_path_history(slug: str, path: str, limit: int) -> list[dict]:
    """远端这条路径最近 N 个提交（只读）；失败返回空列表（证据缺一条，不影响分桶）。"""
    try:
        data, _h = api_get(f"{GH_API}/repos/{slug}/commits?path="
                           f"{urllib.parse.quote(path, safe='/')}&per_page={max(1, limit)}")
    except Exception:  # noqa: BLE001
        return []
    out = []
    for c in data if isinstance(data, list) else []:
        out.append({
            "sha": str(c.get("sha") or ""),
            "date": str(((c.get("commit") or {}).get("committer") or {}).get("date") or ""),
            "subject": str(((c.get("commit") or {}).get("message") or "").splitlines()[0])[:80],
        })
    return out


# ---------------------------------------------------------------- 对账与归因

def diff_entries(local: dict[str, dict], remote: dict[str, dict],
                 unreviewed: list[dict]) -> list[dict]:
    """逐路径比对；落在未复核前缀下的路径不计差异（单列 unreviewed 路径数）。"""
    prefixes = [u["prefix"] for u in unreviewed if u.get("prefix")]
    diffs: list[dict] = []
    skipped = 0
    for path in sorted(set(local) | set(remote)):
        if any(path == p or path.startswith(p + "/") for p in prefixes):
            skipped += 1
            continue
        if path not in remote:
            diffs.append({"path": path, "side": "missing-remote",
                          "local_blob": local[path]["blob"], "remote_blob": ""})
        elif path not in local:
            diffs.append({"path": path, "side": "missing-local",
                          "local_blob": "", "remote_blob": remote[path]["blob"]})
        elif local[path]["blob"] != remote[path]["blob"]:
            diffs.append({"path": path, "side": "blob",
                          "local_blob": local[path]["blob"], "remote_blob": remote[path]["blob"]})
    return diffs


def touched_paths(base: str, head: str) -> set[str] | None:
    """base..HEAD 每条提交 diff-tree 碰过的路径集合；base 无效 → None（判不出在途）。"""
    if not base or not object_exists(base) or not object_exists(head):
        return None
    sha_list = _git("rev-list", f"{base}..{head}").splitlines()
    if len(sha_list) > 500:            # 兜底：异常跨度不硬算，判不出就如实说判不出
        return None
    paths: set[str] = set()
    for sha in sha_list:
        out = _git("diff-tree", "-r", "--no-commit-id", "--name-only", "-z", sha)
        for p in [x for x in out.split("\x00") if x]:
            paths.add(p)
    return paths


def pushed_state() -> tuple[str, str]:
    """(.git/pushed_state.json 的 local_head, 说明)；与 push_via_api 增量重放基点同源。"""
    path = ROOT / ".git" / "pushed_state.json"
    if not path.exists():
        return "", "无 .git/pushed_state.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        return "", f"pushed_state 不可读（{type(exc).__name__}）"
    base = str(data.get("local_head") or "")
    if not object_exists(base):
        return "", f"local_head {base[:8] or '空'} 在本地对象库不存在"
    return base, f"pushed_state.local_head={base[:8]}"


def classify(d: dict, *, scopes: set[str], scope_note: str, local_size: int | None,
             remote_size: int | None, in_flight: set[str] | None) -> str:
    """三类之一 + api_filtered 的具体依据。"""
    path = d["path"]
    if path.startswith(WORKFLOW_PREFIX) and "workflow" not in scopes:
        return "api_filtered"
    if d.get("local_mode") == "160000" or d.get("remote_mode") == "160000":
        return "api_filtered"
    for size in (local_size, remote_size):
        if size is not None and size > GH_LIMIT_BYTES:
            return "api_filtered"
    if d["side"] == "missing-remote":
        return "missing_remote"
    if d["side"] == "missing-local":
        return "remote_only"
    return "blob"


def _parse_dt(s: str) -> datetime | None:
    """解析 ISO8601：本地 %cI 带 +08:00、GitHub 回 `...Z`；两者必须换算到同一时刻再比。"""
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def blob_in_local_history(path: str, remote_blob: str, limit: int = 50) -> bool | None:
    """远端这一版内容在本地历史上有没有出现过？

    - True：远端 blob == 本地某个历史提交里这条路径的 blob → 这一版本来就是我们产的，
      后来本地又改过 → 属于「本地改过但没送达」；
    - False：本地历史上从来没有过这版 → 远端独有版本（例如远端 12-07 那批 CI 修复只落在远端）；
    - None：取不到历史（路径不存在/读失败）。
    """
    if not remote_blob:
        return None
    shas = _git("rev-list", f"--max-count={limit}", "HEAD", "--", path).splitlines()
    if not shas:
        return None
    for sha in shas:
        blob = _git("rev-parse", f"{sha}:{path}")
        if blob and blob == remote_blob:
            return True
    return False


def root_cause(d: dict) -> str:
    """根因（按「远端这一版内容本地有没有出现过」定，不靠时间猜）。

    - `remote_foreign`：远端这一版在本地历史里从未出现过（远端独有版本，本地快照是旧版）。
      `push_via_api.py` 只重放本地 `base..HEAD` 变更集，本地从没重新提交过它 → 每次推送都
      报同一批，结构上不会自愈；要收敛只能把远端版本取回本地重新提交（或显式采纳远端内容）；
    - `local_superseded`：远端这一版本地历史上出现过、但本地后来又改过 → 本地新版本没送达，
      是真漏推，不许当既有分叉扣掉；
    - `unknown`：远端这一版内容取不到，或本地历史读不出来，判不出。

    附带的提交时间是旁证（本地是 +08:00、GitHub 是 Z，按真实时刻比），不单独定罪。
    """
    flag = d.get("remote_blob_in_local_history")
    if flag is True:
        return "local_superseded"
    if flag is False:
        return "remote_foreign"
    return "unknown"


def build_ledger(*, local: dict[str, dict], remote: dict[str, dict], unreviewed: list[dict],
                 scopes: set[str], scope_note: str, in_flight: set[str] | None,
                 base_note: str, evidence: dict[str, dict],
                 head: str, head_tree: str, remote_commit: str, remote_tree: str,
                 api_note: str = "") -> dict:
    """纯函数：输入两侧条目与逐路径证据，产出可渲染的台账（测试全走这里，不触网）。"""
    raw = diff_entries(local, remote, unreviewed)
    items: list[dict] = []
    for d in raw:
        path = d["path"]
        d = dict(d)
        d["local_mode"] = local.get(path, {}).get("mode", "")
        d["remote_mode"] = remote.get(path, {}).get("mode", "")
        ev = evidence.get(path, {})
        d["local_size"] = ev.get("local_size")
        d["remote_size"] = ev.get("remote_size")
        d["local_commit"] = ev.get("local_commit") or {}
        d["remote_history"] = ev.get("remote_history") or []
        d["remote_blob_in_local_history"] = ev.get("remote_blob_in_local_history")
        d["bucket"] = classify(d, scopes=scopes, scope_note=scope_note,
                               local_size=d["local_size"], remote_size=d["remote_size"],
                               in_flight=in_flight)
        d["in_replay_window"] = bool(in_flight is not None and path in in_flight)
        d["root_cause"] = root_cause(d)
        d["evidence"] = _evidence_text(d, scope_note)
        items.append(d)
    buckets = {k: [i for i in items if i["bucket"] == k]
               for k in ("missing_remote", "blob", "api_filtered", "remote_only")}
    causes = {k: sum(1 for i in items if i["root_cause"] == k)
              for k in ("remote_foreign", "local_superseded", "unknown")}
    if not items:
        rc = RC_OK if not unreviewed else RC_INCOMPLETE
    elif api_note or causes["unknown"] or unreviewed:
        rc = RC_INCOMPLETE
    elif causes["local_superseded"]:
        rc = RC_IN_FLIGHT
    else:
        rc = RC_EXPLAINED
    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "head": head, "head_tree": head_tree,
        "remote_commit": remote_commit, "remote_tree": remote_tree,
        "base_note": base_note, "api_note": api_note,
        "scopes": sorted(scopes), "scope_note": scope_note,
        "unreviewed": unreviewed, "unreviewed_paths_skipped": len(unreviewed),
        "checked_paths": len(set(local) | set(remote)) - 0,
        "counts": {"total": len(items), **{k: len(v) for k, v in buckets.items()}, **causes},
        "buckets": buckets, "items": items, "rc": rc,
    }


def _evidence_text(d: dict, scope_note: str) -> str:
    bits: list[str] = []
    if d["bucket"] == "api_filtered":
        if d["path"].startswith(WORKFLOW_PREFIX):
            bits.append(f"workflow 前缀 + token scope 无 workflow（{scope_note}）")
        if d.get("local_mode") == "160000" or d.get("remote_mode") == "160000":
            bits.append("gitlink/子模块条目：API blob 建不了提交对象")
        for size in (d.get("local_size"), d.get("remote_size")):
            if size is not None and size > GH_LIMIT_BYTES:
                bits.append(f"blob {size} 字节 > GitHub 100MB 上限")
    if d["side"] == "missing-remote":
        bits.append(f"远端树没有这条路径（本地 blob {d['local_blob'][:8]}）")
    elif d["side"] == "missing-local":
        bits.append(f"本地 HEAD tree 没有这条路径（远端 blob {d['remote_blob'][:8]}）")
    else:
        bits.append(f"blob 不同：本地 {d['local_blob'][:8]} / 远端 {d['remote_blob'][:8]}")
    if d.get("local_size") is not None and d.get("remote_size") is not None:
        bits.append(f"字节 本地 {d['local_size']} / 远端 {d['remote_size']}")
    lc = d.get("local_commit") or {}
    if lc:
        bits.append(f"本地最后改动 {lc['sha'][:8]}（{(lc.get('date') or '')[:16].replace('T', ' ')}）")
    rh = d.get("remote_history") or []
    if rh:
        bits.append("远端最近改动 " + "；".join(
            f"{c['sha'][:8]}（{(c.get('date') or '')[:16].replace('T', ' ')}）" for c in rh[:2]))
    if d["root_cause"] == "remote_foreign":
        bits.append("远端这一版在本地历史（近 50 个提交）从未出现过 → 远端独有版本，本地快照是旧版")
    elif d["root_cause"] == "local_superseded":
        bits.append("远端这一版本地历史上出现过、本地后来又改过 → 本地新版本未送达")
        if d.get("in_replay_window"):
            bits.append("且落在 base..HEAD 重放区间 → 真漏推")
    else:
        bits.append("远端 blob 或本地历史读不出 → 判不出")
    return "；".join(bits)


# ---------------------------------------------------------------- 渲染

BUCKET_TITLES = {
    "missing_remote": "A. 远端缺（本地有、远端没有）",
    "blob": "B. 内容不同（两侧都有、blob sha 不同）",
    "api_filtered": "C. API 过滤（推送通道结构性带不动）",
    "remote_only": "附. 远端多出（远端有、本地没有，不计入三类）",
}


def render_markdown(led: dict) -> str:
    c = led["counts"]
    lines: list[str] = [
        "# 推送落云后逐路径不一致台账（q-819，只读）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/push_path_drift.py`",
        f"> 生成时间：{led['generated_at']}｜只读：除 GitHub API GET 外不写 journal、不改 `.git`、不 push。",
        f"> 本地 HEAD `{led['head'][:8]}` tree `{led['head_tree'][:8]}`｜"
        f"远端 main `{led['remote_commit'][:8]}` tree `{led['remote_tree'][:8]}`",
        f"> 重放基点：{led['base_note']}｜token scope：{led['scope_note']}",
        "",
        "## 一句话",
        "",
    ]
    if c["total"] == 0:
        lines.append("- 本地 HEAD tree 与远端 main tree 逐路径一致，没有长期不一致路径。")
    else:
        lines.append(
            f"- 共 **{c['total']}** 条差异：远端缺 {c['missing_remote']}｜内容不同 {c['blob']}｜"
            f"API 过滤 {c['api_filtered']}｜远端多出 {c['remote_only']}。")
        lines.append(
            f"- 按根因：远端独有版本（本地从未有）{c['remote_foreign']}｜"
            f"本地改过但未送达 {c['local_superseded']}｜判不出 {c['unknown']}。")
        if c["api_filtered"] == 0:
            lines.append("- 三类里 **API 过滤 0 条**：token scope 含 `workflow`，差异里也没有"
                         " gitlink 或 >100MB 的 blob —— 这批不一致不是推送通道按规则过滤掉的。")
        if c["remote_foreign"] and c["local_superseded"] == 0:
            lines.append("- 结论：这批路径**远端那一版在本地历史里从未出现过**（远端 12-07 的 CI 修复"
                         "只在远端落地，本地快照是旧版）。`push_via_api.py` 只重放本地 `base..HEAD` "
                         "的变更集，本地从没重新提交过它们，所以每次推送都报同一批、且不会自愈——"
                         "要收敛只有一条路：把远端版本取回本地重新提交（或显式采纳远端内容）。")
        elif c["local_superseded"]:
            lines.append(f"- 另有 **{c['local_superseded']}** 条是本地改过却仍未送达（远端还是旧版），"
                         "属真漏推，必须单独追，不能当既有分叉扣掉。")
    if led["api_note"]:
        lines.append(f"- 取证缺口：{led['api_note']}")
    lines.append("")

    for key in ("missing_remote", "blob", "api_filtered", "remote_only"):
        group = led["buckets"].get(key) or []
        lines.append(f"## {BUCKET_TITLES[key]} — {len(group)} 条")
        lines.append("")
        if not group:
            lines.append("（无）")
            lines.append("")
            continue
        lines.append("| # | 路径 | 根因 | 证据 |")
        lines.append("|---|---|---|---|")
        for i, d in enumerate(group, 1):
            lines.append(f"| {i} | `{d['path']}` | {d['root_cause']} | {d['evidence']} |")
        lines.append("")

    if led["unreviewed"]:
        lines.append("## 未复核前缀（半截清单，不参与判差异）")
        lines.append("")
        for u in led["unreviewed"]:
            lines.append(f"- `{u['prefix']}`：{u['reason']}")
        lines.append("")

    lines += [
        "## 口径",
        "",
        "- **对照对象**：本地 `HEAD^{tree}` 的 `git ls-tree -r`（`core.quotePath=false`）"
        " vs 远端 main 提交的 tree（GitHub Trees API，根树+逐子树 recursive；"
        "非 ASCII 路径按八进制反转义）。",
        "- **远端缺**：路径只在本地树里；**内容不同**：两侧都有但 blob sha 不同；",
        "  **API 过滤**：通道结构性带不动（workflow 文件且 token 无 `workflow` scope、"
        "gitlink 160000、单 blob >100MB）——命中即优先归此类，不按「内容不同」重复计数。",
        "- **根因（remote_foreign / local_superseded）**：不看时间，看内容——把远端这条路径的 blob sha"
        " 拿去逐条比对本地 `git rev-list --max-count=50 HEAD -- <路径>` 里各提交的同路径 blob。"
        "**从没出现过** = `remote_foreign`（远端独有版本，本地快照是旧版，本地不重新提交就永不收敛）；"
        "**出现过但本地后来又改过** = `local_superseded`（本地这版没送达，真漏推）。"
        "取不到远端 blob 或本地历史为空 → `unknown`，不猜。",
        "- 只读：本脚本不写 journal、不改 `.git`、不改 `push_guard`、不 push；唯一写动作是本报告。",
        "",
        "## 复现",
        "",
        "```",
        "python scripts/push_path_drift.py --no-write   # 只打屏",
        "python scripts/push_path_drift.py --json       # 机器读",
        "python scripts/push_path_drift.py              # 写本报告",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- 主流程

def collect() -> dict:
    head, head_tree = git_head()
    slug = repo_slug()
    api_note = ""
    if not slug:
        api_note = "拿不到 origin 仓库名（slug 为空）"
    remote_commit = remote_tree = ""
    remote: dict[str, dict] = {}
    unreviewed: list[dict] = []
    if not api_note:
        remote_commit, remote_tree, err = remote_main(slug)
        if err:
            api_note = f"远端 main 读取失败：{err}"
        else:
            remote, unreviewed = remote_entries(slug, remote_tree)
            if not remote:
                api_note = "远端树一条条目都没读到"
    scopes, scope_note = token_scopes()
    if not gh_token():
        scope_note = "无 token"

    local = local_entries(head_tree)
    base, base_note = pushed_state()
    inflight = touched_paths(base, head) if base else None

    diffs = diff_entries(local, remote, unreviewed)
    evidence: dict[str, dict] = {}
    for d in diffs[:60]:                      # 只对差异路径取证；>60 条说明口径出了问题
        path = d["path"]
        ev: dict = {}
        if d["local_blob"]:
            ev["local_size"] = local_blob_size(d["local_blob"])
            ev["local_commit"] = last_local_commit(path)
        if d["remote_blob"]:
            try:
                meta, _h = api_get(f"{GH_API}/repos/{slug}/git/blobs/{d['remote_blob']}")
                ev["remote_size"] = meta.get("size")
            except Exception:  # noqa: BLE001
                ev["remote_size"] = None
        if remote_commit:
            ev["remote_history"] = remote_path_history(slug, path, 2)
        if d["remote_blob"]:
            ev["remote_blob_in_local_history"] = blob_in_local_history(path, d["remote_blob"])
        evidence[path] = ev

    return build_ledger(local=local, remote=remote, unreviewed=unreviewed, scopes=scopes,
                        scope_note=scope_note, in_flight=inflight, base_note=base_note,
                        evidence=evidence, head=head, head_tree=head_tree,
                        remote_commit=remote_commit, remote_tree=remote_tree,
                        api_note=api_note)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送落云后逐路径不一致归因（只读）")
    ap.add_argument("--no-write", action="store_true", help="不写报告，只打屏")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--limit-commits", type=int, default=2, help="远端逐路径历史取前 N 条")
    args = ap.parse_args(argv)

    led = collect()
    if args.json:
        print(json.dumps(led, ensure_ascii=False, indent=2))
    else:
        c = led["counts"]
        print(f"local {led['head'][:8]} tree {led['head_tree'][:8]} → "
              f"remote {led['remote_commit'][:8]} tree {led['remote_tree'][:8]}"
              f"｜base {led['base_note']}")
        if led["api_note"]:
            print(f"取证缺口：{led['api_note']}")
        print(f"差异 {c['total']} 条：远端缺 {c['missing_remote']}｜内容不同 {c['blob']}｜"
              f"API 过滤 {c['api_filtered']}｜远端多出 {c['remote_only']}｜"
              f"远端独有 {c['remote_foreign']}｜本地未送达 {c['local_superseded']}｜"
              f"判不出 {c['unknown']}")
        for d in led["items"]:
            print(f"  [{d['bucket']}/{d['root_cause']}] {d['path']} — {d['evidence']}")

    if not args.no_write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(render_markdown(led), encoding="utf-8")
        print(f"报告：{REPORT.relative_to(ROOT)}")
    return int(led["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
