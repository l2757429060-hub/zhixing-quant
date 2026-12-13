#!/usr/bin/env python3
"""scripts/remote_ci_patch_audit.py — 远端独有 CI 修复的逐 hunk 语义核对（只读，q-830／q-842）

背景：q-819 已查明本地 HEAD 与远端 main 有 15 条路径内容不同，且这 15 版在本地历史里
从未出现过（`remote_foreign`）——远端 2026-12-07 的 4 个 CI 修复提交只在远端落地，
本地快照是旧版。q-819 只说「要收敛必须把远端版本取回本地重新提交」，但没回答
**每一处改动到底是什么、采纳会不会改变本地测试行为**。

本脚本把 4 个远端提交（c9f701e8 / dd997de5 / 1d0520b5 / 5035a56e）的 `files[].patch`
拆成 hunk，逐 hunk 归类：

- `护栏`：挂跳过 / marker 注册 / 断言收紧 / 异常早退 / CI 用例过滤 / 测试替身隔离依赖；
- `跨平台兼容`：平台判定、路径分隔符与硬编码盘符、Windows 专属 API 降级、换行/编码归一；
- `常量`：版本钉、哈希常量、数值阈值、名单（frozenset / nodeid 清单）。

并把每个 hunk 的前像（context + 删除行）拿去对本地 `HEAD:<path>` 的同一行号区间做锚点核对：
`clean`（可直接套用）/ `offset(+k)`（本地多了 k 行、内容仍对得上）/ `已落地`（后像已在本地）/
`diverged`（本地已分叉，套用会冲突）/ `本地无此文件`。

报告末尾给出 15 条 `remote_foreign` 路径的落点：哪些由这 4 个提交修、采纳后本机测试行为
会不会变（断言期望 / 跳过集 / 路径写法 / 环境判定 / 常量产物）。

只读约束：唯一写动作是本报告；不改 `.git`、不改工作区、不 push、不写 journal。
4 个提交之外的同批差异（如 `tests/test_queue_state_guard.py`，远端最后改动 fa7df9e1）
如实标「不由这 N 个提交修复」，不硬凑。

q-842 补口：`--sha` 可核对**任意**远端提交（逗号/空格分隔或重复传参），默认集合追加了
补口提交 fa7df9e1（`tests/test_queue_state_guard.py` 远端最近改动），让 q-819 的 15 条
`remote_foreign` 差异**全部**有落点（14 + 1）。自定义集合默认只打屏，不覆盖本报告；
要落盘再加 `--write`。

用法：`python scripts/remote_ci_patch_audit.py`｜`--no-write`｜`--json`｜
      `--sha fa7df9e1[,sha2...]`｜`--sha ... --write`
退出码：0 全部 hunk 已归类且 15 条差异全部有落点；1 有差异不由这批提交修（外部提交），
        已如实点名；2 取证缺口（API 不通 / patch 缺 / 远端树没拉全）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

REPORT = ROOT / "reports" / "remote_ci_patch_audit_2026.md"
GH_API = "https://api.github.com"
# q-819 清出的 4 条远端独有 CI 修复提交
CI_FIX_SHAS = ("c9f701e8", "dd997de5", "1d0520b5", "5035a56e")
# q-842 补口：远端 main 上 tests/test_queue_state_guard.py 的唯一改动来源，
# 不在上面 4 个提交里，但正好是 15 条差异里缺的那 1 条落点。
SUPPLEMENT_SHAS = ("fa7df9e1",)
COMMIT_SHAS = CI_FIX_SHAS + SUPPLEMENT_SHAS

RC_OK = 0
RC_PARTIAL = 1
RC_GAP = 2

CATEGORIES = ("护栏", "跨平台兼容", "常量", "注释/文档", "其他")

# 纯注释/docstring：改的是说明文字，既不改本机行为，也不该掉进「其他」当无归因。
DOC_CATEGORY = "注释/文档"
DOC_LABEL = "纯注释/docstring"
_QUOTES = ('"""', "'''")


# ---------------------------------------------------------------- hunk 解析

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

    def changed(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in ("+", "-")]

    def pre_image(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "-")]

    def post_image(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "+")]

    def label(self) -> str:
        return (f"@@ -{self.old_start},{self.old_len} "
                f"+{self.new_start},{self.new_len} @@ (+{len(self.added())}/-{len(self.removed())})")


def parse_patch(patch: str) -> list[Hunk]:
    """统一 diff → hunk 列表；`\\ No newline` 行忽略，识别不了的 @@ 头直接放弃该 hunk。"""
    hunks: list[Hunk] = []
    cur: Hunk | None = None
    for ln in (patch or "").splitlines():
        m = HUNK_RE.match(ln)
        if m:
            if cur:
                hunks.append(cur)
            cur = Hunk(ln, int(m.group(1)), int(m.group(2) or 1),
                       int(m.group(3)), int(m.group(4) or 1))
            continue
        if cur is None:
            continue
        if ln.startswith("\\"):
            continue
        if ln[:1] in (" ", "+", "-"):
            cur.lines.append(ln)
    if cur:
        hunks.append(cur)
    return hunks


# ---------------------------------------------------------------- 归因规则

# 每条规则：(类别, 正则, 人话标签)。命中的类别都可能出现，主类按 护栏 > 跨平台兼容 > 常量。
_RULES: dict[str, list[tuple[re.Pattern[str], str]]] = {
    "护栏": [
        (re.compile(r"pytest\.skip|pytest\.mark\.skip|skipif|pytestmark|allow_module_level"),
         "挂跳过/条件跳过"),
        (re.compile(r"markers\s*=|add_marker"),
         "marker 注册"),
        (re.compile(r"^\s*assert\b", re.M), "断言收紧/放宽"),
        (re.compile(r"^\s*(try:|except\s|raise\s|return False\b)", re.M), "异常早退"),
        (re.compile(r"-m\s+[\"']not|not localdata"), "CI 用例过滤"),
        (re.compile(r"\.\w+\s*=\s*lambda\b"), "测试替身替换真实调用"),
        (re.compile(r"tests/[\w./\[\]-]+::"), "skip 名单（nodeid）"),
        (re.compile(r"os\.path\.exists\("), "数据存在性护栏"),
    ],
    "跨平台兼容": [
        (re.compile(r"sys\.platform|os\.name\b|win32|posix"), "平台判定"),
        (re.compile(r"ntpath|os\.sep\b|os\.path\.(join|basename|dirname)|basename\("),
         "路径分隔符/路径归一"),
        (re.compile(r"Path\(|pathlib|resolve\(\)|parents\[|ROOT\s*/"), "路径对象（去硬编码盘符）"),
        (re.compile(r"CREATE_NEW_PROCESS_GROUP|STARTUPINFO|creationflags|getattr\(subprocess"),
         "Windows 专属 API 降级"),
        (re.compile(r"\\r\\n|newline|encoding=|reconfigure\(encoding|read_bytes\(\)"),
         "换行/编码归一"),
        (re.compile(r"[A-Za-z]:\\\\|[A-Za-z]:\\\\Projects"), "硬编码 Windows 盘符"),
    ],
    "常量": [
        (re.compile(r"^\s*[A-Za-z_][\w.]*\s*=\s*[\"']?[\w.\-+%]*[\"']?\s*$", re.M), "常量赋值"),
        (re.compile(r"[0-9a-f]{32,64}"), "哈希常量"),
        (re.compile(r"\b\d+\.\d+(?:\.\d+)?\b"), "版本/数值常量"),
        (re.compile(r"^\s*[\"'][\w./:+\-\[\]]+[\"'],?\s*$", re.M), "名单项"),
        (re.compile(r"frozenset\(\s*\{" ), "名单/白名单"),
    ],
}


def _is_doc_or_comment(lines: list[str]) -> bool:
    """改动行是否**全部**是注释或 docstring 内容（只要混进一行代码就返回 False）。

    docstring 用三引号扫描：同一行开闭算单行 docstring；跨行时后续行算 docstring 内容，
    闭合引号后面若还有非注释代码（例如三引号后再接 `+ code`）就判为代码行，退回普通归类。
    未闭合的三引号一律保守返回 False（宁可算「其他」，也不把代码误标成文档）。
    """
    seen = False
    in_doc: str | None = None
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        seen = True
        if in_doc:
            idx = s.find(in_doc)
            if idx < 0:
                continue
            rest = s[idx + 3:].strip()
            if rest and not rest.startswith("#"):
                return False
            in_doc = None
            continue
        if s.startswith("#"):
            continue
        for q in _QUOTES:
            if s.startswith(q):
                if s.count(q) >= 2:
                    rest = s[s.find(q, 1) + 3:].strip()
                    if rest and not rest.startswith("#"):
                        return False
                else:
                    in_doc = q
                break
        else:
            return False
    return seen and in_doc is None


def classify_hunk(hunk: Hunk) -> dict:
    """按改动行（新增+删除）命中规则，给出主类、各类命中标签。

    纯注释/docstring hunk 先判：它不参与护栏/兼容/常量归类（注释里写着 assert 也不是断言改动），
    直接归「注释/文档」——q-842 实测 fa7df9e1 有一条 docstring 调整曾被算成「其他」。
    """
    changed = hunk.changed()
    if _is_doc_or_comment(changed):
        return {"category": DOC_CATEGORY, "hits": {DOC_CATEGORY: [DOC_LABEL]},
                "signals": DOC_LABEL}
    text = "\n".join(changed)
    hits: dict[str, list[str]] = {}
    for cat in ("护栏", "跨平台兼容", "常量"):
        labels = sorted({label for rx, label in _RULES[cat] if rx.search(text)})
        if labels:
            hits[cat] = labels
    for cat in ("护栏", "跨平台兼容", "常量"):
        if cat in hits:
            primary = cat
            break
    else:
        primary = "其他"
    return {"category": primary, "hits": hits,
            "signals": "；".join(hits.get(primary, [])) or "无规则命中"}


BEHAVIOR_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("skip", re.compile(r"pytest\.skip|pytest\.mark\.skip|skipif|pytestmark|allow_module_level|add_marker")),
    ("skip_list", re.compile(r"tests/[\w./\[\]-]+::")),
    ("stub", re.compile(r"\.\w+\s*=\s*lambda\b")),
    ("path", re.compile(r"ntpath|__file__|ROOT\s*/|os\.path\.|Path\(|resolve\(|parents\[")),
    ("env", re.compile(r"sys\.platform|os\.name\b|win32|posix|environ")),
    ("assert", re.compile(r"^\s*assert\b", re.M)),
    ("ci_filter", re.compile(r"-m\s+[\"']not")),
    ("hash_norm", re.compile(r"\\r\\n|read_bytes\(\)|replace\(b\"")),
]


def behavior_tags(hunk: Hunk) -> set[str]:
    text = "\n".join(hunk.changed())
    return {tag for tag, rx in BEHAVIOR_RULES if rx.search(text)}


def local_behavior(tags: set[str], categories: set[str], *,
                   has_constant_value: bool, has_constant_list: bool) -> str:
    """采纳这处后，本机（Windows + data 齐全）测试行为会不会变。"""
    # 纯注释/docstring 先判：文档里写着 assert/skip 也只是说明文字，本机行为不变。
    if categories and categories <= {DOC_CATEGORY}:
        return "本机不变（注释/文档改动，不改行为）"
    if "assert" in tags:
        return "会变（断言期望/容差改了口径）"
    if "stub" in tags:
        return "会变（替身替换真实调用，本机也不再校验）"
    if has_constant_value:
        return "会变（期望常量/版本钉换了）"
    if "hash_norm" in tags:
        return "会变（本机哈希值随 CRLF→LF 归一而变，需同步重建产物）"
    if "skip" in tags or "skip_list" in tags:
        return "本机不变（条件跳过：Windows + data 齐全时基本不触发、CI 才生效）"
    if "ci_filter" in tags:
        return "本机不变（只改 CI 命令行）"
    if "护栏" in categories:
        return "本机不变（护栏只在 CI 缺数据/缺环境时生效）"
    if "path" in tags or "env" in tags:
        return "本机不变（路径写法/平台分支，POSIX 侧才生效）"
    if has_constant_list:
        return "本机不变（名单/注册项）"
    if "跨平台兼容" in categories:
        return "本机不变（跨平台兼容改动，POSIX 侧才生效）"
    return "无测试语义变化"


# ---------------------------------------------------------------- 锚点核对

def verify_anchor(hunk: Hunk, local_lines: list[str]) -> dict:
    """远端 hunk 的前像能不能落到本地 `HEAD:<path>` 的对应行号上。

    返回 status ∈ {clean, offset, already_applied, pure_insert, diverged, no_local_file}。
    """
    if not local_lines:
        return {"status": "no_local_file", "detail": "本地 HEAD 没有这个文件"}
    pre, post = hunk.pre_image(), hunk.post_image()
    start = hunk.old_start - 1
    if hunk.old_len == 0:
        ins = hunk.old_start
        if post and local_lines[ins:ins + len(post)] == post:
            return {"status": "already_applied", "detail": "纯插入处的后像已在本地"}
        return {"status": "pure_insert", "detail": f"纯插入（原位 {ins}，本地无从核前像）"}
    window = local_lines[start:start + len(pre)]
    if window == pre:
        return {"status": "clean", "detail": f"前像在 {hunk.old_start} 处逐行对上（{len(pre)} 行）"}
    if post and local_lines[start:start + len(post)] == post:
        return {"status": "already_applied", "detail": "本地已是后像（该 hunk 已落地）"}
    for delta in range(1, 61):
        for s in (start + delta, start - delta):
            if s >= 0 and local_lines[s:s + len(pre)] == pre:
                return {"status": "offset", "detail": f"前像在 {s + 1} 处对上（偏移 {s - start:+d} 行）"}
    matched = sum(1 for a, b in zip(pre, window) if a == b)
    ratio = matched / max(1, len(pre))
    tail = ""
    if local_lines:
        tail = f"；首行本地=「{(window[0] if window else local_lines[start] if start < len(local_lines) else '')[:60]}」"
    return {"status": "diverged", "detail": f"前像对不上（同区间相似 {matched}/{len(pre)}）{tail}"}


def local_lines_of(text: str) -> list[str]:
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


# ---------------------------------------------------------------- 组账

def build_commit_record(commit: dict, local: dict[str, dict], local_texts: dict[str, str],
                        remote_main: dict[str, dict] | None = None) -> dict:
    """纯函数：把「提交 JSON 里的 files[].patch」+ 本地 HEAD 内容 → 逐 hunk 记录。

    `same_as_local` 比的是**远端 main 的当前 blob**（q-819 差异口径），不是该提交快照：
    这 4 个提交是游离历史，远端 main 可能已被后续推送改成别的版本。
    """
    remote_main = remote_main or {}
    files: list[dict] = []
    for f in commit.get("files", []):
        path = f["filename"]
        patch = f.get("patch")
        lb = local.get(path, {}).get("blob", "")
        rb = f.get("remote_blob", "")
        mb = remote_main.get(path, {}).get("blob", "")
        hunks = parse_patch(patch) if patch else []
        same = bool(lb and mb and lb == mb)
        same_commit = bool(lb and rb and lb == rb)
        rows: list[dict] = []
        for i, h in enumerate(hunks, 1):
            cls = classify_hunk(h)
            tags = behavior_tags(h)
            if same_commit:
                anchor = {"status": "已落地", "detail": "本地 blob 与本提交后版本一致"}
            else:
                anchor = verify_anchor(h, local_lines_of(local_texts.get(path, "")))
                if same and anchor["status"] in ("clean", "offset"):
                    anchor = {"status": anchor["status"],
                              "detail": anchor["detail"] + "；远端 main 与本地同版，该提交改动只在游离历史"}
            rows.append({
                "index": i, "label": h.label(),
                "added": len(h.added()), "removed": len(h.removed()),
                "category": cls["category"], "hits": cls["hits"],
                "signals": cls["signals"],
                "behavior": sorted(tags),
                "anchor": anchor,
            })
        files.append({
            "path": path, "status": f.get("status", ""),
            "additions": f.get("additions", 0), "deletions": f.get("deletions", 0),
            "patch_available": bool(patch),
            "local_blob": lb, "remote_blob": rb, "remote_main_blob": mb,
            "same_as_local": same, "same_as_commit": same_commit,
            "hunks": rows,
        })
    return {"sha": commit.get("sha", ""), "short": commit.get("short", ""),
            "date": commit.get("date", ""), "message": commit.get("message", ""),
            "files": files}


def file_effects(f: dict) -> dict:
    """按文件里各 hunk 的命中标签/主类合成「本机会不会变」。"""
    tags: set[str] = set()
    cats: set[str] = set()
    const_value = const_list = False
    for h in f["hunks"]:
        tags |= set(h["behavior"])
        cats.add(h["category"])
        # 只有「主类就是常量、且没命中护栏/兼容」的 hunk 才算换了期望常量；
        # 混在 skip 名单里的 5.0 这类数字不算（否则 conftest 会被误判成本机会变）。
        if h["category"] == "常量" and set(h["hits"]) == {"常量"}:
            hit_labels = set(h["hits"]["常量"])
            if "哈希常量" in hit_labels or "版本/数值常量" in hit_labels:
                const_value = True
            if "名单项" in hit_labels or "名单/白名单" in hit_labels:
                const_list = True
    return {
        "tags": tags, "categories": cats,
        "local_behavior": local_behavior(tags, cats, has_constant_value=const_value,
                                         has_constant_list=const_list),
    }


def build_audit(commits: list[dict], drift_paths: list[str], meta: dict | None = None,
                drift_extra: list[str] | None = None) -> dict:
    recs = [build_commit_record(c, meta.get("local", {}) if meta else {},
                                meta.get("local_texts", {}) if meta else {},
                                meta.get("remote", {}) if meta else {})
            for c in commits]
    all_files = [f for r in recs for f in r["files"]]
    all_hunks = [h for f in all_files for h in f["hunks"]]
    unique_paths = sorted({f["path"] for f in all_files})
    cat_counts = {c: sum(1 for h in all_hunks if h["category"] == c) for c in CATEGORIES}
    path_index: dict[str, list[dict]] = {}
    for r in recs:
        for f in r["files"]:
            path_index.setdefault(f["path"], []).append({"sha": r["short"], "file": f})

    drift_rows: list[dict] = []
    n_commits = len(recs)
    for p in drift_paths:
        hits = path_index.get(p) or []
        if not hits:
            note = (meta or {}).get("uncovered_notes", {}).get(p, "")
            drift_rows.append({"path": p, "commits": [], "covered": False,
                               "categories": [], "local_behavior": f"不由这 {n_commits} 个提交修复",
                               "anchor": "", "hunks": 0, "note": note})
            continue
        effects = [file_effects(h["file"]) for h in hits]
        cats: set[str] = set()
        for e in effects:
            cats |= e["categories"]
        anchors = sorted({h["file"]["hunks"][0]["anchor"]["status"] for h in hits if h["file"]["hunks"]} or
                         {"already_in_local" if hits[0]["file"]["same_as_local"] else "patch_unavailable"})
        drift_rows.append({
            "path": p, "commits": [h["sha"] for h in hits], "covered": True,
            "categories": sorted(cats), "local_behavior": effects[0]["local_behavior"],
            "anchor": ", ".join(anchors), "hunks": sum(len(h["file"]["hunks"]) for h in hits),
        })

    covered = [r for r in drift_rows if r["covered"]]
    changing = [r for r in covered if r["local_behavior"].startswith("会变")]
    uncovered = [r for r in drift_rows if not r["covered"]]
    outside = sorted({f["path"] for f in all_files} - set(drift_paths))
    gap = ""
    if any(not f["patch_available"] for f in all_files):
        gap = "有文件 GitHub 未返回 patch（大文件/二进制），该文件 hunk 未归类"
    return {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "head": (meta or {}).get("head", ""), "remote_main": (meta or {}).get("remote_main", ""),
        "api_note": (meta or {}).get("api_note", ""),
        "commits": recs, "all_files": all_files, "all_hunks": all_hunks,
        "counts": {"commits": len(recs), "files": len(all_files),
                   "unique_paths": len(unique_paths), "hunks": len(all_hunks),
                   **cat_counts},
        "drift": {"total": len(drift_paths), "covered": len(covered),
                  "changing_local": len(changing), "uncovered": len(uncovered)},
        "drift_rows": drift_rows, "outside_drift": outside,
        "drift_extra": sorted(drift_extra or []),
        "baseline_note": (meta or {}).get("baseline_note", ""),
        "supplemental": sorted((meta or {}).get("supplemental", [])),
        "coverage_gap": gap,
        "rc": (RC_GAP if (gap or (meta or {}).get("api_note"))
               else (RC_PARTIAL if uncovered else RC_OK)),
    }


# ---------------------------------------------------------------- 渲染

def _hunk_cells(h: dict) -> str:
    return (f"`{h['label']}`｜{h['category']}｜{h['signals']}｜"
            f"{h['anchor']['status']}：{h['anchor']['detail']}｜"
            f"{'、'.join(h['behavior']) or '—'}")


def render_markdown(a: dict) -> str:
    c = a["counts"]
    d = a["drift"]
    n = c["commits"]
    supp = set(a.get("supplemental") or [])
    supp_note = (f"（其中 {len(supp)} 个是 q-842 补口：{', '.join(sorted(supp))}）"
                 if supp else "")
    lines = [
        f"# 远端独有 CI 修复的逐 hunk 语义核对（q-830／q-842 补口，只读）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/remote_ci_patch_audit.py`",
        f"> 生成时间：{a['generated_at']}｜只读：唯一写动作是本报告；不改 `.git`、不改工作区、不 push、不写 journal。",
        f"> 本地 HEAD `{a['head'][:8]}`｜远端 main `{a['remote_main'][:8]}`｜"
        f"差异清单口径：{a['baseline_note']}",
        "",
        "## 一句话",
        "",
        f"- {n} 个远端提交共 **{c['files']}** 个文件条目（{c['unique_paths']} 个不同路径）、"
        f"**{c['hunks']}** 个 hunk："
        f"护栏 {c['护栏']}｜跨平台兼容 {c['跨平台兼容']}｜常量 {c['常量']}｜"
        f"注释/文档 {c['注释/文档']}｜其他 {c['其他']}{supp_note}。",
        f"- {d['total']} 条 `remote_foreign` 差异里 **{d['covered']}** 条由这 {n} 个提交修；"
        f"其中采纳后**本机会变**的 {d['changing_local']} 条（其余是条件跳过/路径写法/CI 命令行，本机不动）。",
    ]
    if d["uncovered"]:
        lines.append(f"- **{d['uncovered']}** 条不由这 {n} 个提交修复（见下表「不由这 {n} 个提交」行）——"
                     "差在别的远端提交，别把账算到这批头上。")
    else:
        lines.append(f"- {d['total']} 条差异**全部**有落点（0 条落到这批之外的提交），逐条 hunk/锚点见下表。")
    lines.append("- 归类优先级：纯注释/docstring > 护栏 > 跨平台兼容 > 常量"
                 "（注释/docstring hunk 不进其他四类；其余 hunk 一个可命中多类，主类取前者，命中标签全列）。")
    if a["coverage_gap"]:
        lines.append(f"- 取证缺口：{a['coverage_gap']}")
    lines.append("")

    lines += ["## 逐提交与逐 hunk", ""]
    for r in a["commits"]:
        role = "（q-842 补口提交）" if r["short"] in supp else ""
        lines.append(f"### `{r['short']}`{role}（{r['date'][:16].replace('T', ' ')}）{r['message']}")
        lines.append("")
        for f in r["files"]:
            flag = ""
            if f["same_as_commit"]:
                flag = "｜已落地（本地 = 本提交版本）"
            elif f["same_as_local"]:
                flag = "｜远端 main 与本地同版（该提交改动只在游离历史）"
            elif not f["patch_available"]:
                flag = "｜无 patch（大文件/二进制）"
            lines.append(f"- `{f['path']}`（{f['status']}，+{f['additions']}/-{f['deletions']}）{flag}")
            for h in f["hunks"]:
                lines.append(f"  - {_hunk_cells(h)}")
        if not r["files"]:
            lines.append("- （无文件）")
        lines.append("")

    lines += [f"## {d['total']} 条差异路径的落点（q-819 清单）", "",
              "| # | 路径 | 修复提交 | hunk/归类 | 采纳后本机行为 | 本地锚点 |",
              "|---|---|---|---|---|---|"]
    for i, row in enumerate(a["drift_rows"], 1):
        if not row["covered"]:
            lines.append(f"| {i} | `{row['path']}` | 不由这 4 个提交 | — | {row['local_behavior']} | — |")
            continue
        lines.append(f"| {i} | `{row['path']}` | {', '.join(row['commits'])} | "
                     f"{row['hunks']} hunk／{'、'.join(row['categories']) or '—'} | "
                     f"{row['local_behavior']} | {row['anchor']} |")
    lines.append("")
    changing_rows = [r for r in a["drift_rows"] if r["covered"] and r["local_behavior"].startswith("会变")]
    if changing_rows:
        lines.append(f"采纳后**本机测试行为会变**的 {len(changing_rows)} 条（不是 CI 才生效的那种）：")
        for r in changing_rows:
            lines.append(f"- `{r['path']}`：{r['local_behavior']}（{', '.join(r['commits'])}）")
        lines.append("")
    for r in a["drift_rows"]:
        if not r["covered"] and r.get("note"):
            lines.append(f"- 未覆盖 `{r['path']}`：{r['note']}——属别的远端提交，本任务口径外。")
    if "fa7df9e1" in supp:
        lines += [
            "## 补口 `fa7df9e1` 到底改了什么（q-842）",
            "",
            "- 只动 `tests/test_queue_state_guard.py`：1 行 docstring + 1 行断言，把「真机三文件都必须可解析」"
            "改成「**存在就必须可解析，缺失不算损坏**」——`assert all(... == STATUS_OK)` → "
            "`assert all(... in (STATUS_OK, STATUS_MISSING))`。",
            "- 本地两条 hunk 锚点都 `clean`（前像在 104/113 行逐行对上），套用不会冲突；它不是 4 条 CI 修复之一"
            "（2026-12-07 09:53 的单独补丁），所以 q-819 那 15 条里原先只有它没落点。",
            "- 「会变」指断言口径变，不是本机今天红绿翻转：本机 `ops/queue.json`、`.dispatcher_slots.json`、"
            "`.dispatcher_state.json` 都在，放宽前后都要求全 `OK`；只有在 CI（slots/state 未入库）才从「必失败」变「通过」。",
            "",
        ]
    if a["drift_extra"]:
        lines.append(f"> 附注：本次实测现场差异比 q-819 基线多 {len(a['drift_extra'])} 条"
                     f"（{', '.join('`' + p + '`' for p in a['drift_extra'])}）——"
                     "属并发 tick 新提交尚未推送/远端侧变化，不在本任务 15 条口径内，另行归因。")
        lines.append("")

    outside = a["outside_drift"]
    if outside:
        lines += [f"## 提交碰过、但不在 {d['total']} 条差异里的文件", "",
                  "这些路径本地 HEAD 与远端 main 同版，所以不进 q-819 差异清单；"
                  "但**本提交那一版与二者都不同**——即该提交的改动只剩游离历史，main 上没有、本地也没有。"
                  "不算进 15 条口径，但也不能当成「已采纳」。", ""]
        for p in outside:
            recs = [f for r in a["commits"] for f in r["files"] if f["path"] == p]
            if not recs:
                continue
            same_commit = all(f["same_as_commit"] for f in recs)
            same_main = all(f["same_as_local"] for f in recs)
            if same_commit:
                note = "本地 = 本提交 = 远端 main，已落地"
            elif same_main:
                note = ("本地 = 远端 main，但 ≠ 本提交版本：该提交的改动在 main 上已不存在（游离），"
                        "若要保留需单独采纳")
            else:
                note = "本地与远端 main 仍不同（按 q-819 应进 15 条；清单快照可能过期）"
            lines.append(f"- `{p}`（{', '.join(sorted({r['short'] for r in a['commits'] if any(f['path'] == p for f in r['files'])}))}）：{note}")
        lines.append("")

    lines += [
        "## 口径与限制",
        "",
        f"- **提交集合**：默认 = q-819 的 4 条远端独有 CI 修复（{', '.join(f'`{s}`' for s in CI_FIX_SHAS)}）"
        f" + q-842 补口（{', '.join(f'`{s}`' for s in supp)}，远端 main 上 `tests/test_queue_state_guard.py` "
        "的唯一改动来源，原先那 1 条没落点的差异就是它）。`--sha` 可核对任意提交；"
        "自定义集合默认只打屏、不覆盖本报告，要落盘再加 `--write`。",
        "- **hunk 来源**：GitHub Commits API 的 `files[].patch`（unified diff，含 `@@` 头与增删行）；"
        "GitHub 对超大文件/二进制不返回 patch，本报告会标 `无 patch`，不猜内容。",
        "- **归类规则**（对 hunk 的新增+删除行匹配，命中多类时主类按 纯注释/docstring > 护栏 > 跨平台兼容 > 常量）：",
        "  注释/文档 = 改动行全是 `#` 注释或三引号 docstring 内容（混进一行代码就退回普通归类，注释里的 assert 不算断言改动）；",
        "  护栏 = pytest.skip/skipif/marker/断言/异常早退/`-m \"not ...\"`/测试替身/nodeid 名单；",
        "  跨平台兼容 = sys.platform/os.name、ntpath 与路径归一、去硬编码盘符、Windows API `getattr` 降级、CRLF→LF；",
        "  常量 = 版本钉、哈希、数值阈值、frozenset/名单项。",
        "- **锚点**：把 hunk 的前像（context + 删除行）对本地 `HEAD:<path>` 的 `old_start` 区间逐行比；"
        "完全一致=`clean`，前后 ±60 行内找到=`offset`，本地已是后像=`已落地`，都对不上=`diverged`（套用会冲突）。"
        "注意：同一文件被多个远端提交叠加时（如 `tests/conftest.py` 先 c9f701e8 加 92 行、再 dd997de5 追加 nodeid），"
        "后一提交的前像含前一提交的改动；本地两者都没采纳时锚点必然 `diverged`，这是「缺前一提交」而非真冲突。",
        "- **本机会不会变**：按「Windows + 本地 data/ 齐全」这一实际开发环境判；条件跳过、路径写法、"
        "平台分支归「本机不变」，断言期望、替身替换、哈希归一、版本/产物常量归「会变」。",
        "- **不做采纳**：改 15 个文件属另一条任务（收敛预演/采纳），本任务只读核对；报告不改工作区。",
        "",
        "## 复现",
        "",
        "```",
        "python scripts/remote_ci_patch_audit.py --no-write   # 只打屏",
        "python scripts/remote_ci_patch_audit.py --json       # 机器读",
        "python scripts/remote_ci_patch_audit.py              # 写本报告",
        "python scripts/remote_ci_patch_audit.py --sha fa7df9e1            # 临时核对任意提交（只打屏）",
        "python scripts/remote_ci_patch_audit.py --sha a1b2c3d4,e5f6a7b8 --write  # 自定义集合落盘",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- 远端取证（只读）

def _load_drift_module():
    spec = importlib.util.spec_from_file_location("push_path_drift_helper",
                                                 ROOT / "scripts" / "push_path_drift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _local_text(ppd, path: str) -> str:
    out = ppd._git("show", f"HEAD:{path}")
    return out or ""


def drift_baseline() -> tuple[list[str], str]:
    """q-819 报告 B 表的 15 条 remote_foreign 路径（任务口径），按报告原文取，不现场重算。"""
    path = ROOT / "reports" / "push_path_drift_2026.md"
    if not path.exists():
        return [], "q-819 报告缺失（reports/push_path_drift_2026.md）"
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = re.findall(r"\|\s*\d+\s*\|\s*`([^`]+)`\s*\|\s*remote_foreign\s*\|", text)
    return rows, f"q-819 报告 B 表 {len(rows)} 条"


def parse_sha_args(values: list[str] | None) -> list[str]:
    """`--sha a,b` / `--sha "a b"` / 重复 `--sha a --sha b` → 去重保序的 sha 列表。"""
    out: list[str] = []
    for v in values or []:
        for part in re.split(r"[,\s]+", (v or "").strip()):
            if part and part not in out:
                out.append(part)
    return out


def collect(commit_shas: list[str] | None = None) -> dict:
    shas = list(commit_shas or COMMIT_SHAS)
    ppd = _load_drift_module()
    head, head_tree = ppd.git_head()
    slug = ppd.repo_slug()
    local = ppd.local_entries(head_tree)
    api_note = ""
    remote_commit = ""
    live_paths: list[str] = []
    remote: dict[str, dict] = {}
    baseline, baseline_note = drift_baseline()
    if not slug:
        api_note = "拿不到 origin 仓库名"
    else:
        remote_commit, remote_tree, err = ppd.remote_main(slug)
        if err:
            api_note = f"远端 main 读取失败：{err}"
        else:
            remote, unreviewed = ppd.remote_entries(slug, remote_tree)
            diffs = ppd.diff_entries(local, remote, unreviewed)
            live_paths = sorted(d["path"] for d in diffs if d["side"] in ("blob", "missing-remote"))
    drift_paths = baseline or live_paths
    if not baseline:
        baseline_note = "q-819 报告缺失，退回现场实测差异清单"
    extra = sorted(set(live_paths) - set(drift_paths))

    commits: list[dict] = []
    for sha in shas:
        data, _h = ppd.api_get(f"{GH_API}/repos/{slug}/commits/{sha}")
        files = []
        for f in data.get("files", []):
            path = f["filename"]
            remote_blob = ""
            try:
                meta, _h = ppd.api_get(
                    f"{GH_API}/repos/{slug}/contents/{urllib.parse.quote(path, safe='/')}"
                    f"?ref={data['sha']}")
                remote_blob = str(meta.get("sha") or "")
            except Exception:  # noqa: BLE001
                remote_blob = ""
            files.append({"filename": path, "status": f.get("status", ""),
                          "additions": f.get("additions", 0), "deletions": f.get("deletions", 0),
                          "patch": f.get("patch"), "remote_blob": remote_blob})
        commits.append({
            "sha": data.get("sha", ""), "short": sha[:8],
            "date": str(((data.get("commit") or {}).get("committer") or {}).get("date") or ""),
            "message": ((data.get("commit") or {}).get("message") or "").splitlines()[0][:120],
            "files": files,
        })

    local_texts = {f["filename"]: _local_text(ppd, f["filename"])
                   for c in commits for f in c["files"]}
    # 未覆盖的差异路径：查远端最近一次改动，证明它属于别的提交（而非本批漏修）
    uncovered_notes: dict[str, str] = {}
    covered_paths = {f["filename"] for c in commits for f in c["files"]}
    if remote_commit:
        for p in [p for p in drift_paths if p not in covered_paths]:
            hist = ppd.remote_path_history(slug, p, 1)
            if hist:
                c0 = hist[0]
                uncovered_notes[p] = (f"远端最近改动 {c0['sha'][:8]}"
                                     f"（{(c0.get('date') or '')[:16].replace('T', ' ')}）")
    meta = {"head": head, "remote_main": remote_commit, "local": local, "remote": remote,
            "local_texts": local_texts, "api_note": api_note,
            "baseline_note": baseline_note, "uncovered_notes": uncovered_notes,
            "supplemental": [s[:8] for s in shas if s[:8] not in CI_FIX_SHAS]}
    return build_audit(commits, drift_paths, meta, drift_extra=extra)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="远端独有 CI 修复逐 hunk 语义核对（只读）")
    ap.add_argument("--no-write", action="store_true", help="不写报告，只打屏")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--sha", action="append", metavar="SHA",
                    help="核对任意远端提交：逗号/空格分隔或重复传；不给则用默认集合"
                         f"（{', '.join(COMMIT_SHAS)}）")
    ap.add_argument("--write", action="store_true",
                    help="--sha 自定义集合时也写报告（默认自定义集合只打屏，避免覆盖 15 条口径报告）")
    args = ap.parse_args(argv)

    custom = parse_sha_args(args.sha)
    shas = custom or list(COMMIT_SHAS)
    a = collect(shas)
    c, d = a["counts"], a["drift"]
    if args.json:
        print(json.dumps(a, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"{c['commits']} 提交 {c['files']} 文件 / {c['hunks']} hunk：护栏 {c['护栏']}｜"
              f"跨平台兼容 {c['跨平台兼容']}｜常量 {c['常量']}｜注释/文档 {c['注释/文档']}｜其他 {c['其他']}")
        print(f"{d['total']} 条差异覆盖 {d['covered']}｜本机会变 {d['changing_local']}｜未覆盖 {d['uncovered']}")
        if a["coverage_gap"]:
            print(f"取证缺口：{a['coverage_gap']}")
        for r in a["commits"]:
            for f in r["files"]:
                for h in f["hunks"]:
                    print(f"  {r['short']} {f['path']} {h['label']} → {h['category']}"
                          f"［{h['signals']}］ 锚点={h['anchor']['status']}")
        for row in a["drift_rows"]:
            print(f"  drift {row['path']} → {row['local_behavior']}"
                  f"（{', '.join(row['commits']) or '未覆盖'}）")

    default_set = shas == list(COMMIT_SHAS)
    write = (not args.no_write) and (default_set or args.write)
    if write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(render_markdown(a), encoding="utf-8")
        print(f"报告：{REPORT.relative_to(ROOT)}")
    elif custom and not args.no_write:
        print("（--sha 自定义集合默认只打屏，没覆盖 15 条口径报告；要落盘加 --write）")
    return int(a["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
