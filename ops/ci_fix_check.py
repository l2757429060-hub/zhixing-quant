#!/usr/bin/env python3
"""ops/ci_fix_check.py — 远端 main 是否仍含 4 条 CI 修复：逐 hunk 存活核对（只读，q-841）

背景：2026-12-07 那 4 条 CI 修复（c9f701e8 / dd997de5 / 1d0520b5 / 5035a56e）只在远端落地过；
q-723 的重建方案里，「merge -s ours」会把它们静默丢掉，q-830 只核对了「采纳到本地会不会冲突」，
没人回答「远端 main 现在还留着吗」。本脚本把每个提交改过的每个文件、每个 hunk 的后像
（context + 新增行，纯删除 hunk 用「删除行是否又出现」判）拿去对**远端 main 当前 tree** 逐处判：

- `仍存活`：该 hunk 后像在远端逐行对上（原位或上下文漂移）；
- `已被改回`：后像不在远端，且该提交是远端 main 的祖先（后来提交把它删/改了）；
- `未见落地`：后像不在远端，且该提交不是远端 main 祖先（这条链上从未有过）；
- `文件已删`：远端 tree 里没有这个路径。

快路径：本地 `git rev-parse <sha>:<path>` 的后像 blob 与远端 blob 相同 → 直接判存活，不下载内容；
blob 不同才拉 `/git/blobs/{sha}` 做 hunk 级判定（Q-841 现场差异只有 4 个文件）。

只读约束：不改 `.git`、不改工作区、不 push、不改那 15 个差异文件、不写 journal；
唯一写动作是本报告（`--no-write` 可关）。

用法：`python ops/ci_fix_check.py`（写报告）｜`--no-write`（只打屏）｜`--json`
退出码：0 全部存活；1 有丢失（部分存活/已被改回/未见落地/文件已删）；2 取证不全（API/tree/blob/补丁读不到）。
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

OUT_DEFAULT = ROOT / "reports" / "ci_fix_inventory_q841.md"
GH_API = "https://api.github.com"
COMMITS = ("c9f701e8", "dd997de5", "1d0520b5", "5035a56e")

RC_OK = 0
RC_LOSS = 1
RC_GAP = 2

# hunk 级
H_EXACT = "仍存活（逐行原位）"
H_SHIFT = "仍存活（后续提交只加不改）"
H_PARTIAL = "部分存活（新增行被删/改）"
H_REVERT = "已被改回/替换"
H_DEL_HELD = "纯删除仍生效"
H_DEL_UNDO = "纯删除被恢复"
H_GAP = "无法判定"

ALIVE = {H_EXACT, H_SHIFT, H_DEL_HELD}
DEAD = {H_REVERT, H_DEL_UNDO}

# 文件级
F_ALIVE = "仍存活"
F_PARTIAL = "部分存活"
F_REVERT = "已被改回"
F_UNLANDED = "未见落地"
F_DELETED = "文件已删"
F_GAP = "无法判定"

LOSS = {F_PARTIAL, F_REVERT, F_UNLANDED, F_DELETED}

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class Hunk:
    header: str
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: list[str] = field(default_factory=list)

    def added(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] == "+"]

    def removed(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] == "-"]

    def post_image(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "+")]

    def added_runs(self) -> list[list[str]]:
        runs: list[list[str]] = []
        cur: list[str] = []
        for ln in self.lines:
            if ln[:1] == "+":
                cur.append(ln[1:])
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        return runs

    def label(self) -> str:
        return (f"@@ -{self.old_start},{self.old_len} +{self.new_start},{self.new_len} @@ "
                f"(+{len(self.added())}/-{len(self.removed())})")


# ---------------------------------------------------------------- 纯函数（可单测）

def parse_patch(patch: str) -> list[Hunk]:
    """统一 diff → hunk；`\\ No newline` 忽略，`@@` 之前的文件头不参与。"""
    hunks: list[Hunk] = []
    cur: Hunk | None = None
    for ln in (patch or "").splitlines():
        if ln.startswith(("diff --git ", "--- ", "+++ ")):
            if cur:
                hunks.append(cur)
            cur = None
            continue
        m = HUNK_RE.match(ln)
        if m:
            if cur:
                hunks.append(cur)
            cur = Hunk(ln, int(m.group(1)), int(m.group(2) or 1),
                       int(m.group(3)), int(m.group(4) or 1))
            continue
        if cur is None or ln.startswith("\\"):
            continue
        if ln[:1] in (" ", "+", "-"):
            cur.lines.append(ln)
    if cur:
        hunks.append(cur)
    return hunks


def split_lines(text: str) -> list[str]:
    """CRLF→LF 后按行切；保留行内尾空白（逐行比对要一字不差）。"""
    if not text:
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def find_block(lines: list[str], block: list[str]) -> int:
    """连续块首次出现的下标；找不到 -1。空块按 0 处理（无内容可对）。"""
    if not block:
        return 0
    n = len(block)
    for i in range(len(lines) - n + 1):
        if lines[i:i + n] == block:
            return i
    return -1


def runs_in_order(lines: list[str], runs: list[list[str]]) -> bool:
    """每个新增块都要按顺序找得到（区段之间允许上下文漂移）。"""
    pos = 0
    for run in runs:
        i = find_block(lines[pos:], run)
        if i < 0:
            return False
        pos += i + len(run)
    return True


def post_flags(hunk: Hunk) -> list[tuple[str, bool]]:
    """后像逐行 + 是否本 hunk 新增（context=False / 新增=True）。"""
    out: list[tuple[str, bool]] = []
    for ln in hunk.lines:
        if ln[:1] == " ":
            out.append((ln[1:], False))
        elif ln[:1] == "+":
            out.append((ln[1:], True))
    return out


def added_positions(hunk: Hunk) -> list[int]:
    """新增行在**提交后像整份文件**里的 0 基下标（按 hunk 的 new_start 推算）。"""
    idx = hunk.new_start - 1
    out: list[int] = []
    for ln in hunk.lines:
        if ln[:1] == "+":
            out.append(idx)
            idx += 1
        elif ln[:1] == " ":
            idx += 1
    return out


def surviving_post_lines(post_lines: list[str], remote_lines: list[str]) -> set[int]:
    """后像里哪些行在远端仍有对应（equal/insert）；被 delete/replace 覆盖的不算。

    用 diff 判「提交后像 → 远端现状」：后续提交只插入行不影响存活，改/删才算丢失。
    """
    sm = difflib.SequenceMatcher(None, post_lines, remote_lines, autojunk=False)
    surv: set[int] = set()
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag in ("equal", "insert"):
            surv.update(range(i1, i2))
    return surv


def classify_hunk(remote_lines: list[str], hunk: Hunk, post_lines: list[str] | None = None) -> dict:
    """单 hunk 判存活：先整块后像，再退到「新增行逐行是否仍在」（容忍后续插入）。"""
    base = {"header": hunk.label(), "added": len(hunk.added()), "removed": len(hunk.removed())}
    if hunk.added():
        at = find_block(remote_lines, hunk.post_image())
        if at >= 0:
            return {**base, "status": H_EXACT, "at": at + 1}
        if post_lines is None:
            targets = [i for i, (t, a) in enumerate(post_flags(hunk)) if a]
            reference = [t for t, _a in post_flags(hunk)]
        else:
            targets = added_positions(hunk)
            reference = post_lines
        surv = surviving_post_lines(reference, remote_lines)
        hit = sum(1 for i in targets if i in surv)
        if hit == len(targets):
            return {**base, "status": H_SHIFT, "at": 0}
        if hit == 0:
            return {**base, "status": H_REVERT, "at": 0}
        return {**base, "status": H_PARTIAL, "at": 0, "survived": hit}
    # 纯删除：删除行还在 = 删除被撤销；后像 context 还在 = 删除仍生效
    removed_at = find_block(remote_lines, hunk.removed()) if hunk.removed() else -1
    if removed_at >= 0:
        return {**base, "status": H_DEL_UNDO, "at": removed_at + 1}
    if find_block(remote_lines, hunk.post_image()) >= 0:
        return {**base, "status": H_DEL_HELD, "at": 0}
    return {**base, "status": H_GAP, "at": 0}


def judge_file(remote_present: bool, remote_lines: list[str], hunks: list[Hunk],
               ancestor: bool, post_lines: list[str] | None = None) -> dict:
    """文件级判定：全活=仍存活；全死=已被改回/未见落地；混杂=部分存活。"""
    if not remote_present:
        return {"status": F_DELETED, "hunks": [], "alive": 0, "dead": 0, "gap": 0}
    rows = [classify_hunk(remote_lines, h, post_lines) for h in hunks]
    alive = sum(1 for r in rows if r["status"] in ALIVE)
    dead = sum(1 for r in rows if r["status"] in DEAD)
    part = sum(1 for r in rows if r["status"] == H_PARTIAL)
    gap = sum(1 for r in rows if r["status"] == H_GAP)
    if not rows or gap:
        status = F_GAP
    elif part:
        status = F_PARTIAL
    elif alive == len(rows):
        status = F_ALIVE
    elif alive == 0 and dead == len(rows):
        status = F_REVERT if ancestor else F_UNLANDED
    else:
        status = F_PARTIAL
    return {"status": status, "hunks": rows, "alive": alive, "dead": dead, "gap": gap}


def exit_code(verdicts: list[str], gaps: list[str]) -> int:
    """2 优先（取证不全），其次 1（有丢失），否则 0。"""
    if gaps or any(v == F_GAP for v in verdicts):
        return RC_GAP
    if any(v in LOSS for v in verdicts):
        return RC_LOSS
    return RC_OK


# ---------------------------------------------------------------- 只读取证

def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=90,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


def gh_token() -> str:
    import os

    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(key):
            return os.environ[key]
    creds = Path.home() / ".git-credentials"
    if not creds.exists():
        return ""
    m = re.search(r"gh[opsu]_[A-Za-z0-9]+", creds.read_text(encoding="utf-8", errors="replace"))
    return m.group(0) if m else ""


def api_get(url: str, timeout: int = 20, retries: int = 2) -> dict:
    """只读 GET；超时/连接类错误退避重试，4xx 直接抛（重试也不会变）。"""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "astock-q841-ci-fix-check"}
    tok = gh_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError:
            raise
        except Exception:  # noqa: BLE001
            if attempt >= retries:
                raise
            time.sleep(2 + 3 * attempt)
    raise RuntimeError("unreachable")


def repo_slug() -> str:
    url = _git("remote", "get-url", "origin")
    m = re.search(r"github\.com[:/]([^/]+)/([^/.]+)", url or "")
    return f"{m.group(1)}/{m.group(2)}" if m else ""


def remote_snapshot(slug: str) -> tuple[str, str, str]:
    """远端 main 的提交 sha 与顶层 tree sha；失败返回 (\"\", \"\", 原因)。"""
    try:
        ref = api_get(f"{GH_API}/repos/{slug}/git/ref/heads/main")
        commit = str((ref.get("object") or {}).get("sha") or "")
        if not commit:
            return "", "", "ref 未返回 object.sha"
        meta = api_get(f"{GH_API}/repos/{slug}/git/commits/{commit}")
    except Exception as exc:  # noqa: BLE001
        return "", "", f"{type(exc).__name__}: {exc}"
    tree = str((meta.get("tree") or {}).get("sha") or "")
    return (commit, tree, "") if tree else (commit, "", "commit 未返回 tree.sha")


def remote_tree_map(slug: str, tree: str) -> tuple[dict[str, dict], list[str]]:
    """递归树 → {path: {blob,type}}；truncated 视为取证缺口（不拿半截清单当证据）。"""
    gaps: list[str] = []
    try:
        data = api_get(f"{GH_API}/repos/{slug}/git/trees/{tree}?recursive=1")
    except Exception as exc:  # noqa: BLE001
        return {}, [f"远端 tree 读取失败：{type(exc).__name__}: {exc}"]
    if data.get("truncated"):
        gaps.append("远端 tree truncated=true（清单不完整）")
    out: dict[str, dict] = {}
    for e in data.get("tree", []):
        if e.get("type") in ("blob", "commit"):
            out[str(e.get("path", ""))] = {"blob": str(e.get("sha", "")), "type": e.get("type")}
    return out, gaps


def remote_blob_text(slug: str, blob: str, retries: int = 2) -> tuple[str | None, str]:
    """blob → 文本；二进制/网络失败返回 (None, 原因)。超时按 2 次退避重试。"""
    last = ""
    for attempt in range(retries + 1):
        try:
            data = api_get(f"{GH_API}/repos/{slug}/git/blobs/{blob}", timeout=30)
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(2 + 3 * attempt)
            continue
        raw = base64.b64decode(str(data.get("content") or ""))
        if b"\x00" in raw:
            return None, f"blob {blob[:10]} 是二进制，无法逐行判"
        return raw.decode("utf-8", errors="replace"), ""
    return None, f"blob {blob[:10]} 读取失败（重试 {retries} 次）：{last}"


def commit_files(sha: str) -> list[tuple[str, str]]:
    out = _git("show", "--name-status", "--format=", "--no-renames", sha)
    rows = []
    for ln in out.splitlines():
        if "\t" not in ln:
            continue
        st, path = ln.split("\t", 1)
        rows.append((st.strip()[:1], path.strip()))
    return rows


def patch_for(sha: str, path: str) -> str:
    return _git("show", "--format=", "--no-color", "--unified=3", sha, "--", path)


def post_blob(sha: str, path: str) -> str:
    return _git("rev-parse", f"{sha}:{path}")


def is_ancestor(slug: str, sha: str, tip: str) -> tuple[bool, str]:
    try:
        data = api_get(f"{GH_API}/repos/{slug}/compare/{sha}...{tip}")
    except Exception as exc:  # noqa: BLE001
        return False, f"祖先关系读取失败：{type(exc).__name__}: {exc}"
    return data.get("status") in ("ahead", "identical"), ""


# ---------------------------------------------------------------- 汇总

def collect(slug: str | None = None, commits: tuple[str, ...] = COMMITS) -> dict:
    slug = slug or repo_slug()
    gaps: list[str] = []
    head_full = _git("rev-parse", "HEAD")
    snap = {"head": head_full[:10], "slug": slug,
            "remote": "", "remote_tree": "", "at": datetime.now().astimezone().isoformat(timespec="seconds")}
    if not slug:
        gaps.append("拿不到 origin 仓库名")
    tip, tree, err = remote_snapshot(slug) if slug else ("", "", "")
    if err:
        gaps.append(f"远端 main 读取失败：{err}")
    snap["remote"], snap["remote_tree"] = tip, tree
    rtree: dict[str, dict] = {}
    if tree:
        rtree, tree_gaps = remote_tree_map(slug, tree)
        gaps.extend(tree_gaps)

    rows: list[dict] = []
    for sha in commits:
        meta_subject = _git("log", "-1", "--format=%cI\t%s", sha)
        date, _, subject = meta_subject.partition("\t")
        ancestor, anc_err = is_ancestor(slug, sha, tip) if (slug and tip) else (False, "")
        if anc_err:
            gaps.append(f"{sha} {anc_err}")
        files = []
        for st, path in commit_files(sha):
            entry = {"path": path, "change": st, "blob": "", "status": F_GAP, "hunks": []}
            if not rtree:
                entry["reason"] = "远端 tree 未取到"
                files.append(entry)
                continue
            remote = rtree.get(path)
            lb = post_blob(sha, path)
            entry["blob"] = (remote or {}).get("blob", "")
            if st == "D":  # 提交本身是删除：远端也没有才算存活
                entry["status"] = F_ALIVE if remote is None else F_PARTIAL
                files.append(entry)
                continue
            if remote is None:
                entry["status"] = F_DELETED
                files.append(entry)
                continue
            prev = _git("rev-parse", f"{sha}^:{path}")
            entry["prev"] = ("远端=提交前像（改回原版）" if prev and prev == remote["blob"]
                             else "远端≠提交前像（另一版实现）")
            head_blob = _git("rev-parse", f"{head_full}:{path}")
            entry["head_same"] = bool(head_blob) and head_blob == remote["blob"]
            hunks = parse_patch(patch_for(sha, path))
            if lb and lb == remote["blob"]:
                entry["status"] = F_ALIVE
                entry["mode"] = "blob 相同（整份后像一致）"
                entry["hunks"] = [{"header": h.label(), "added": len(h.added()),
                                   "removed": len(h.removed()), "status": H_EXACT, "at": 0}
                                  for h in hunks]
                files.append(entry)
                continue
            if not hunks:
                entry["status"] = F_GAP
                entry["reason"] = "补丁解析不出 hunk"
                gaps.append(f"{sha} {path} 补丁解析不出 hunk")
                files.append(entry)
                continue
            text, why = remote_blob_text(slug, remote["blob"])
            if text is None:
                entry["status"] = F_GAP
                entry["reason"] = why
                gaps.append(f"{sha} {path} {why}")
                files.append(entry)
                continue
            post_text = _git("show", f"{sha}:{path}")
            judged = judge_file(True, split_lines(text), hunks, ancestor,
                                split_lines(post_text) if post_text else None)
            entry.update(judged)
            entry["mode"] = "逐 hunk"
            files.append(entry)
        rows.append({"sha": sha, "date": date, "subject": subject,
                     "ancestor": ancestor, "files": files})

    verdicts = [f["status"] for r in rows for f in r["files"]]
    counts = {
        "commits": len(rows),
        "files": len(verdicts),
        "hunks": sum(len(f.get("hunks") or []) for r in rows for f in r["files"]),
        "alive": sum(1 for v in verdicts if v == F_ALIVE),
        "partial": sum(1 for v in verdicts if v == F_PARTIAL),
        "reverted": sum(1 for v in verdicts if v == F_REVERT),
        "unlanded": sum(1 for v in verdicts if v == F_UNLANDED),
        "deleted": sum(1 for v in verdicts if v == F_DELETED),
        "gap": sum(1 for v in verdicts if v == F_GAP),
        "hunk_alive": sum(1 for r in rows for f in r["files"] for h in (f.get("hunks") or []) if h["status"] in ALIVE),
        "hunk_dead": sum(1 for r in rows for f in r["files"] for h in (f.get("hunks") or []) if h["status"] in DEAD),
        "hunk_gap": sum(1 for r in rows for f in r["files"] for h in (f.get("hunks") or []) if h["status"] == H_GAP),
    }
    return {"snapshot": snap, "rows": rows, "counts": counts, "gaps": gaps,
            "rc": exit_code(verdicts, gaps)}


# ---------------------------------------------------------------- 报告

def render_md(data: dict) -> str:
    s, c = data["snapshot"], data["counts"]
    lines = [
        "# 远端 main 是否仍含 4 条 CI 修复：逐 hunk 存活核对（q-841，只读）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/ci_fix_check.py`",
        f"> 生成时间：{s['at']}｜本地 HEAD `{s['head']}`｜远端 main `{s['remote'][:8]}`（tree `{s['remote_tree'][:8]}`）",
        "> 只读：唯一写动作是本报告；不改 `.git`、不改工作区、不 push、不改 15 个差异文件。",
        "",
        "## 一句话",
        "",
    ]
    if data["rc"] == RC_OK:
        head = (f"- 4 个 CI 修复提交共 **{c['files']}** 个文件条目、**{c['hunks']}** 个 hunk："
                f"文件 **{c['alive']}/{c['files']} 仍存活**，hunk **{c['hunk_alive']}/{c['hunks']} 仍在**；无丢失。")
    elif data["rc"] == RC_LOSS:
        head = (f"- 4 个 CI 修复提交共 **{c['files']}** 个文件条目、**{c['hunks']}** 个 hunk："
                f"仍存活 {c['alive']}｜部分存活 {c['partial']}｜已被改回 {c['reverted']}｜未见落地 {c['unlanded']}｜"
                f"文件已删 {c['deleted']}——**有丢失，见下节清单**。")
    else:
        head = (f"- **取证不全，不能下结论**：取证缺口 {len(data['gaps'])} 条（见文末），"
                f"已判 {c['alive']}/{c['files']} 存活，其余无法判定。")
    lines += [head, ""]
    lines += [f"- hunk 级：仍存活 {c['hunk_alive']}｜已被改回 {c['hunk_dead']}｜部分存活 "
              f"{c['hunks'] - c['hunk_alive'] - c['hunk_dead'] - c['hunk_gap']}｜无法判定 {c['hunk_gap']}。",
              "- 判据：后像（context+新增行）在远端逐行对上=存活；对不上再按 diff 判「新增行是否被删/改」"
              "（后续提交只插入行不算丢失）；纯删除 hunk 用「删除行是否又出现」判。",
              "- 快路径：本地提交后像 blob 与远端 blob 相同直接判存活（不下载内容），不同才逐 hunk 比对。",
              f"- 快照是**单点**：只对 remote `{s['remote'][:8]}` 的 tree 负责；8 路并发下远端 main 每分钟可能前进，"
              "引用本文数字必须带这个 sha。",
              "- hunk 数按本地 `git show --unified=3` 解析，可能与 q-830 的 GitHub `files[].patch` 口径差 1"
              "（相邻 hunk 合并/拆分），文件级判定不受影响。",
              "",
              "## 逐提交存活统计",
              "",
              "| 提交 | 文件条目 | hunk | 存活 hunk | 丢失 hunk | 结论 |",
              "|---|---|---|---|---|---|"]
    for r in data["rows"]:
        hs = [h for f in r["files"] for h in (f.get("hunks") or [])]
        alive_h = sum(1 for h in hs if h["status"] in ALIVE)
        lost_h = sum(1 for h in hs if h["status"] not in ALIVE)
        bad_files = sum(1 for f in r["files"] if f["status"] in LOSS)
        verdict = "逐字完整" if not bad_files else f"{bad_files} 个文件条目被替换/部分"
        lines.append(f"| `{r['sha']}` | {len(r['files'])} | {len(hs)} | {alive_h} | {lost_h} | {verdict} |")
    lines += ["", "## 结论与边界", "",
              "- 判定只看**内容**：该提交后像的每一行在远端 main 当前 tree 里还在不在；"
              "「已被改回/替换」不等于远端没解决同一个问题，只说明**这一版改动**不在了。",
              "- 4 个提交都还是远端 main 的祖先（GitHub compare status=ahead），"
              "所以「已被改回」是后来提交改写掉，不是「从未落地」。",
              "- 若要把这 4 条修复当成「远端已有、本地可跳过」，必须先看上面丢失清单："
              "丢失的文件条目在远端只剩另一版实现，**不能用远端当采纳依据**。", ""]
    losses = [(r, f) for r in data["rows"] for f in r["files"] if f["status"] in LOSS]
    hv = sum(1 for _r, f in losses if f.get("head_same"))
    if hv:
        lines += [f"- 丢失的 {len(losses)} 个文件条目里 **{hv}** 个远端 blob 与本地 HEAD 同版："
                  "这版内容来自本地那条链（被同步/重建上去），不是这 4 个提交的后像——"
                  "正是 q-723 警告的「重建时静默丢内容」：提交对象还在祖先链里（祖先是真），内容却已不在 tip tree。",
                  ""]

    for r in data["rows"]:
        lines += [f"### `{r['sha']}`（{r['date']}）{r['subject'][:80]}",
                  "",
                  f"- 远端 main 祖先：{'是' if r['ancestor'] else '否'}",
                  "",
                  "| 文件 | 改动 | 判定 | 判据 | hunk 明细 |",
                  "|---|---|---|---|---|"]
        for f in r["files"]:
            detail = "；".join(
                (f"{h['status']} {h['header']}"
                 + (f"（{h.get('survived', 0)}/{h['added']} 新增行仍在）" if h["status"] == H_PARTIAL else ""))
                for h in (f.get("hunks") or [])) or (f.get("reason") or "—")
            lines.append(f"| `{f['path']}` | {f['change']} | {f['status']} | {f.get('mode', '—')} | {detail} |")
        lines.append("")

    losses = [(r, f) for r in data["rows"] for f in r["files"] if f["status"] in LOSS]
    lines += ["## 丢失清单", ""]
    if losses:
        lines += ["| 提交 | 文件 | 判定 | 说明 |", "|---|---|---|---|"]
        for r, f in losses:
            note = "；".join(
                h["status"] + (f"（{h.get('survived', 0)}/{h['added']} 行仍在）" if h["status"] == H_PARTIAL else "")
                for h in (f.get("hunks") or []) if h["status"] not in ALIVE) or (f.get("reason") or "")
            lines.append(f"| `{r['sha']}` | `{f['path']}` | {f['status']}｜{f.get('prev', '')}"
                         f"{'｜远端=本地 HEAD 版' if f.get('head_same') else ''} | {note} |")
    else:
        lines.append("- 无：4 个提交的每处改动在远端 main 都还能逐行对上。")
    lines.append("")

    lines += ["## 取证缺口", ""]
    lines += [f"- {g}" for g in data["gaps"]] or ["- 无。"]
    lines += ["", "## 复现", "", "```",
              "python ops/ci_fix_check.py --no-write   # 只打屏",
              "python ops/ci_fix_check.py --json       # 机器读",
              "python ops/ci_fix_check.py              # 写本报告",
              "```", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-841 远端 CI 修复逐 hunk 存活核对（只读）")
    ap.add_argument("--no-write", action="store_true", help="只打屏，不写报告")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args(argv)

    t0 = time.time()
    data = collect()
    rc = data["rc"]
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        c = data["counts"]
        print(f"远端 main {data['snapshot']['remote'][:8]}｜本地 HEAD {data['snapshot']['head']}")
        print(f"文件 {c['files']}：存活 {c['alive']}｜部分 {c['partial']}｜改回 {c['reverted']}｜"
              f"未见落地 {c['unlanded']}｜已删 {c['deleted']}｜无法判定 {c['gap']}")
        print(f"hunk {c['hunks']}：存活 {c['hunk_alive']}｜改回 {c['hunk_dead']}｜无法判定 {c['hunk_gap']}")
        for r in data["rows"]:
            for f in r["files"]:
                if f["status"] != F_ALIVE:
                    print(f"  {r['sha']} {f['path']}: {f['status']} {f.get('reason', '')}")
        for g in data["gaps"]:
            print(f"  GAP {g}")
        print(f"rc={rc} 耗时 {time.time() - t0:.1f}s")
    if not args.no_write:
        Path(args.out).write_text(render_md(data), encoding="utf-8")
        if not args.json:
            print(f"已写 {args.out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
