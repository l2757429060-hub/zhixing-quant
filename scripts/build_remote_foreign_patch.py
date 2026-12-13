#!/usr/bin/env python
"""q-840 远端分叉补丁包（只读生成）。

背景：q-831 预演（reports/push_fork_convergence_preview_2026.md）把 q-819 台账里的
15 条 remote_foreign 路径逐条从 GitHub 取了远端内容，但只落成临时 .diff（`local/...`
`remote/...` 头，不能直接 git apply），且本地侧用的是工作区字节。

本脚本把同一批 15 条落成**可直接 git apply 的补丁包**：
1. 从台账解析 15 条路径与台账 8 位远端 blob；
2. 用 GitHub Contents API（钉在**同一个远端 commit**上）取当前远端内容，base64 解码后
   用 git blob sha 校验「内容 ↔ API sha」，不一致按坏 blob 处理（rc=2）；
3. 本地侧取 **HEAD blob 字节**（不是工作区：工作区可能有别的路未提交的改动）；
4. 用 `git diff --no-index` 生成 `a/<路径>` → `b/<路径>` 的标准补丁（含 index 行、
   CRLF/LF、无尾换行原样保留）；
5. 在**临时 worktree**（临时仓库 + `git worktree add`）里逐条 `git apply --check`，
   再真 apply 比对字节与远端 blob 一致，反向 apply 回到 HEAD 字节；
6. 写 reports/remote_foreign_patch_2026/：15 个 .patch + README.md + manifest.json。

不改工作区、不写 .git（临时仓库与 worktree 都在系统临时目录、跑完删除）、不 push。

rc：0 全部可用｜1 有补丁 apply 失败｜2 坏 blob / 取证不全｜3 台账无 remote_foreign。
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

LEDGER = ROOT / "reports" / "push_path_drift_2026.md"
OUTDIR = ROOT / "reports" / "remote_foreign_patch_2026"
PREVIEW_SCRIPT = ROOT / "scripts" / "push_fork_convergence_preview.py"
DRIFT_SCRIPT = ROOT / "scripts" / "push_path_drift.py"
SCALE_SCRIPT = ROOT / "ops" / "commit_scale.py"
GH_API = "https://api.github.com"

RC_OK = 0
RC_APPLY_FAIL = 1
RC_BAD_BLOB = 2
RC_EMPTY = 3

STATUS_CHANGED = "changed"
STATUS_SAME = "already_converged"
STATUS_BAD_BLOB = "bad_blob"
STATUS_NO_LOCAL = "missing_local"


# ---------------------------------------------------------------- 共享口径（复用）

def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_PREVIEW = None
_DRIFT = None
_SCALE = None


def preview_module():
    global _PREVIEW
    if _PREVIEW is None:
        _PREVIEW = _load(PREVIEW_SCRIPT, "q831_preview_shared")
    return _PREVIEW


def drift_module():
    global _DRIFT
    if _DRIFT is None:
        _DRIFT = _load(DRIFT_SCRIPT, "q819_drift_shared")
    return _DRIFT


def scale_module():
    global _SCALE
    if _SCALE is None:
        _SCALE = _load(SCALE_SCRIPT, "q070_scale_shared")
    return _SCALE


def parse_ledger(md: str) -> list[dict]:
    """台账 B 段 remote_foreign 行：与 q-831 同一解析（路径/台账远端 blob/字节）。"""
    return preview_module().parse_ledger(md)


# ---------------------------------------------------------------- git 小工具

def _run(args: list[str], cwd: Path = ROOT, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=timeout)


def git_out(args: list[str], cwd: Path = ROOT) -> bytes:
    proc = _run(args, cwd=cwd)
    return proc.stdout if proc.returncode == 0 else b""


def head_bytes(path: str) -> bytes | None:
    """本地 HEAD 版本的原始字节；HEAD 里没有该路径返回 None。"""
    proc = _run(["show", f"HEAD:{path}"])
    return proc.stdout if proc.returncode == 0 else None


def head_blob(path: str) -> str:
    return git_out(["rev-parse", f"HEAD:{path}"]).decode("ascii", "replace").strip()


def blob_sha(data: bytes) -> str:
    """git blob 对象 sha（sha1）：sha1("blob <len>\\0" + data)。"""
    h = hashlib.sha1()
    h.update(b"blob " + str(len(data)).encode("ascii") + b"\0" + data)
    return h.hexdigest()


# ---------------------------------------------------------------- 远端内容

class BadBlob(Exception):
    """远端取证不可信：缺内容、内容 hash 与 API 声称的 blob sha 不一致。"""


def contents_reader(slug: str, ref: str, fetch=None):
    """按 Contents API 读远端文件，钉在 ref（commit sha）上，逐条校验 blob sha。"""
    fetch = fetch or drift_module().api_get

    def read(path: str) -> dict:
        url = (f"{GH_API}/repos/{slug}/contents/{urllib.parse.quote(path, safe='/')}"
               f"?ref={urllib.parse.quote(ref)}")
        data, _headers = fetch(url)
        if not isinstance(data, dict):
            raise BadBlob(f"Contents API 返回非对象：{type(data).__name__}")
        if data.get("type") != "file":
            raise BadBlob(f"Contents API type={data.get('type')!r} 不是 file")
        if str(data.get("encoding")) != "base64":
            raise BadBlob(f"Contents API encoding={data.get('encoding')!r} 不是 base64")
        sha = str(data.get("sha") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise BadBlob(f"Contents API sha 不合法：{sha!r}")
        raw = base64.b64decode("".join(str(data.get("content", "")).split()))
        actual = blob_sha(raw)
        if actual != sha:
            raise BadBlob(f"远端内容 hash {actual[:8]} ≠ API sha {sha[:8]}")
        if int(data.get("size") or len(raw)) != len(raw):
            raise BadBlob(f"Contents API size={data.get('size')} 与实际 {len(raw)} 字节不符")
        return {"sha": sha, "bytes": raw}

    return read


# ---------------------------------------------------------------- 补丁生成

_HEADER_PREFIXES = (b"diff --git ", b"--- ", b"+++ ")


def _rewrite_headers(diff: bytes) -> bytes:
    """把 `a/old/<path>` `b/new/<path>` 还原成仓库内路径 `a/<path>` `b/<path>`。"""
    out: list[bytes] = []
    for ln in diff.splitlines(keepends=True):
        if ln.startswith(b"diff --git "):
            ln = ln.replace(b"a/old/", b"a/", 1).replace(b"b/new/", b"b/", 1)
        elif ln.startswith(b"--- "):
            ln = ln.replace(b"--- a/old/", b"--- a/", 1)
        elif ln.startswith(b"+++ "):
            ln = ln.replace(b"+++ b/new/", b"+++ b/", 1)
        out.append(ln)
    return b"".join(out)


def make_patch(path: str, old: bytes, new: bytes, *, context: int = 3) -> bytes:
    """本地 HEAD 字节 → 远端 blob 字节的标准补丁；两侧相同返回空 bytes。

    用 git 自己算 diff（而不是 difflib），行尾 CRLF/LF、无尾换行标记都由 git 决定，
    保证生成物能被 git apply 原样还原。
    """
    if old == new:
        return b""
    tmp = Path(tempfile.mkdtemp(prefix="q840_patch_"))
    try:
        src = tmp / "old" / path
        dst = tmp / "new" / path
        src.parent.mkdir(parents=True, exist_ok=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(old)
        dst.write_bytes(new)
        proc = _run(["-c", "core.autocrlf=false", "-c", "core.safecrlf=false",
                     "diff", "--no-index", "--no-color", "--binary", f"--unified={context}",
                     "--src-prefix=a/", "--dst-prefix=b/", f"old/{path}", f"new/{path}"],
                    cwd=tmp)
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"git diff --no-index rc={proc.returncode}: "
                               f"{proc.stderr.decode('utf-8', 'replace')[:200]}")
        return _rewrite_headers(proc.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def patch_stats(patch: bytes) -> dict:
    added = removed = hunks = 0
    binary = False
    for ln in patch.splitlines():
        if ln.startswith(b"@@"):
            hunks += 1
        elif ln.startswith(b"+" ) and not ln.startswith(b"+++"):
            added += 1
        elif ln.startswith(b"-") and not ln.startswith(b"---"):
            removed += 1
        if ln.startswith(b"GIT binary patch") or ln.startswith(b"Binary files "):
            binary = True
    return {"added": added, "removed": removed, "hunks": hunks,
            "binary": binary, "patch_bytes": len(patch)}


def patch_slug(path: str) -> str:
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", path).strip("._-")
    return s.replace(".", "_")


# ---------------------------------------------------------------- 条目组装

def build_items(ledger_items: list[dict], *, head_reader=head_bytes,
                remote_reader=None) -> list[dict]:
    items: list[dict] = []
    for idx, led in enumerate(ledger_items, 1):
        path = str(led.get("path") or "")
        rec: dict = {
            "index": idx, "path": path, "status": STATUS_BAD_BLOB,
            "ledger_remote_blob": str(led.get("ledger_remote_blob") or ""),
            "remote_blob": "", "local_blob": "", "remote_drift": False,
            "local_bytes": 0, "remote_bytes": 0,
            "added": 0, "removed": 0, "hunks": 0, "binary": False,
            "patch_bytes": 0, "patch": b"", "patch_name": f"{idx:02d}_{patch_slug(path)}.patch",
            "error": "",
        }
        items.append(rec)
        if not path:
            rec["error"] = "台账行没有路径"
            continue
        local = head_reader(path)
        if local is None:
            rec.update(status=STATUS_NO_LOCAL, error="本地 HEAD 里没有该路径（无法定 from 侧）")
            continue
        rec["local_bytes"] = len(local)
        rec["local_blob"] = head_blob(path) or blob_sha(local)
        try:
            remote = (remote_reader or (lambda p: {}))(path)
        except BadBlob as exc:
            rec.update(status=STATUS_BAD_BLOB, error=str(exc))
            continue
        except Exception as exc:  # noqa: BLE001 —— 取证失败一律 rc2，不吞成 PASS
            rec.update(status=STATUS_BAD_BLOB,
                       error=f"{type(exc).__name__}: {exc}")
            continue
        sha = str(remote.get("sha") or "")
        data = remote.get("bytes")
        if not isinstance(data, (bytes, bytearray)) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            rec.update(status=STATUS_BAD_BLOB, error="远端读取函数没返回 {sha, bytes}")
            continue
        data = bytes(data)
        actual = blob_sha(data)
        if actual != sha:
            rec.update(status=STATUS_BAD_BLOB,
                       error=f"远端内容 hash {actual[:8]} ≠ 声称 blob {sha[:8]}")
            continue
        rec["remote_blob"] = sha
        rec["remote_bytes"] = len(data)
        rec["remote_drift"] = bool(rec["ledger_remote_blob"]) and \
            not sha.startswith(rec["ledger_remote_blob"])
        same = local == data
        rec["status"] = STATUS_SAME if same else STATUS_CHANGED
        rec["patch"] = b"" if same else make_patch(path, local, data)
        rec.update(patch_stats(rec["patch"]))
        rec["remote_data"] = data
        rec["local_data"] = local
    return items


def assemble(items: list[dict], meta: dict, verify: dict | None) -> dict:
    errors = [i for i in items if i["error"]]
    changed = [i for i in items if i["status"] == STATUS_CHANGED]
    same = [i for i in items if i["status"] == STATUS_SAME]
    counts = {
        "expected": len(items),
        "fetched": len(items) - len(errors),
        "changed": len(changed),
        "already_converged": len(same),
        "bad": len(errors),
        "drift": sum(1 for i in items if i["remote_drift"]),
        "added": sum(i["added"] for i in items),
        "removed": sum(i["removed"] for i in items),
        "hunks": sum(i["hunks"] for i in items),
        "apply_check_pass": (verify or {}).get("apply_check_pass", 0),
        "apply_check_total": (verify or {}).get("total", 0),
        "bytes_match": (verify or {}).get("bytes_match", 0),
        "revert_ok": (verify or {}).get("revert_ok", 0),
        "verified_total": (verify or {}).get("total", 0),
    }
    if not items:
        rc = RC_EMPTY
    elif errors:
        rc = RC_BAD_BLOB
    elif verify and (counts["apply_check_pass"] != counts["verified_total"]
                     or counts["bytes_match"] != counts["verified_total"]
                     or counts["revert_ok"] != counts["verified_total"]):
        rc = RC_APPLY_FAIL
    else:
        rc = RC_OK
    return {"meta": meta, "items": items, "counts": counts, "rc": rc, "verify": verify}


# ---------------------------------------------------------------- 临时 worktree 校验

def verify_pack(items: list[dict]) -> dict:
    """在系统临时目录建临时仓库 + worktree，逐条 check / apply / 反向 apply。

    - baseline：worktree 里文件字节必须等于条目里的 HEAD 字节（校验临时仓库没被
      core.autocrlf 之类的过滤器改写，否则后面的结论不算数）；
    - `git apply --check --allow-empty`：空补丁（已收敛路径）也算通过；
    - apply 后字节必须等于远端 blob 字节；
    - `git apply -R` 后字节必须回到 HEAD 字节。
    """
    workable = [i for i in items if not i["error"]]
    results: dict[str, dict] = {}
    tmp = Path(tempfile.mkdtemp(prefix="q840_verify_"))
    try:
        snap = tmp / "snap"
        wt = tmp / "wt"
        patches = tmp / "patches"
        patches.mkdir()
        snap.mkdir()
        _run(["init", "--quiet", str(snap)], cwd=tmp)
        for key, val in (("core.autocrlf", "false"), ("user.name", "q840"),
                         ("user.email", "q840@local")):
            _run(["config", key, val], cwd=snap)
        baseline_ok = True
        for it in workable:
            p = snap / it["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(it["local_data"])
        _run(["add", "-A"], cwd=snap)
        proc = _run(["commit", "--quiet", "-m", "q-840 snapshot HEAD"], cwd=snap)
        if proc.returncode != 0:
            raise RuntimeError(f"临时仓库提交失败：{proc.stderr.decode('utf-8', 'replace')[:200]}")
        proc = _run(["worktree", "add", "--detach", str(wt), "HEAD"], cwd=snap)
        if proc.returncode != 0:
            raise RuntimeError(f"临时 worktree 建失败：{proc.stderr.decode('utf-8', 'replace')[:200]}")
        for it in workable:
            f = wt / it["path"]
            base_ok = f.is_file() and f.read_bytes() == it["local_data"]
            baseline_ok &= base_ok
            if not base_ok:
                results[it["path"]] = {"apply_check": "fail", "bytes_match": False,
                                       "revert_ok": False, "error": "worktree 基线字节≠HEAD"}
                continue
            pf = patches / it["patch_name"]
            pf.write_bytes(it["patch"])
            common = ["-c", "core.autocrlf=false", "apply", "--allow-empty",
                      "--whitespace=nowarn"]
            chk = _run([*common, "--check", str(pf)], cwd=wt)
            res = {"apply_check": "pass" if chk.returncode == 0 else "fail",
                   "bytes_match": False, "revert_ok": False,
                   "error": "" if chk.returncode == 0 else
                   chk.stderr.decode("utf-8", "replace").strip()[:300]}
            if chk.returncode == 0:
                app = _run([*common, str(pf)], cwd=wt)
                if app.returncode != 0:
                    res["error"] = app.stderr.decode("utf-8", "replace").strip()[:300]
                else:
                    ok = f.read_bytes() == it["remote_data"]
                    res["bytes_match"] = ok
                    if not ok:
                        res["error"] = "apply 后字节≠远端 blob"
                    rev = _run([*common, "-R", str(pf)], cwd=wt)
                    res["revert_ok"] = rev.returncode == 0 and f.read_bytes() == it["local_data"]
                    if not res["revert_ok"] and not res["error"]:
                        res["error"] = "反向 apply 未回到 HEAD 字节"
            results[it["path"]] = res
        total = len(workable)
        verify = {
            "total": total,
            "baseline_ok": baseline_ok,
            "apply_check_pass": sum(1 for r in results.values() if r["apply_check"] == "pass"),
            "bytes_match": sum(1 for r in results.values() if r["bytes_match"]),
            "revert_ok": sum(1 for r in results.values() if r["revert_ok"]),
            "items": results,
            "method": "临时仓库(snap) + git worktree add --detach；core.autocrlf=false；"
                      "逐条 apply --check --allow-empty + apply + apply -R",
        }
        return verify
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 规模拆分建议

def suggest_batches(items: list[dict]) -> dict:
    """按 ops/commit_scale.py 的类目给采纳时的拆批建议（支撑 13 文件 > 12 必须拆）。"""
    scale = scale_module()
    cats: dict[str, list[dict]] = {}
    for it in items:
        if it["error"]:
            continue
        cats.setdefault(scale.classify(it["path"]), []).append(it)
    support = cats.get("support", [])
    batch_a = support[:12]
    batch_b = support[12:] + cats.get("business", []) + cats.get("artifact", [])
    return {"caps": {k: list(v) for k, v in scale.CAPS.items()},
            "by_category": {k: [i["path"] for i in v] for k, v in cats.items()},
            "batch_a": [i["path"] for i in batch_a],
            "batch_b": [i["path"] for i in batch_b],
            "note": "support 超过 12 文件上限，必须拆；batch_a 12 个支撑文件，batch_b 其余 "
                    "支撑 + 业务 + 生成物。硬顶 15 文件/1200 行。"}


# ---------------------------------------------------------------- 报告

def _status_text(it: dict) -> str:
    if it["error"]:
        return f"**{it['status']}**：{it['error']}"
    if it["status"] == STATUS_SAME:
        return "已收敛（远端 blob == 本地 HEAD，空补丁）"
    return "需采纳"


def render_readme(pack: dict) -> str:
    m, c, items = pack["meta"], pack["counts"], pack["items"]
    verify = pack.get("verify") or {}
    vitems = verify.get("items") or {}
    batches = suggest_batches(items)

    lines = [
        "# 远端分叉补丁包（q-840，只读生成）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/build_remote_foreign_patch.py`",
        f"> 生成时间：{m.get('generated_at', '')}｜本地 HEAD `{m.get('head', '')[:8]}`"
        f"｜远端 main `{m.get('remote_commit', '')[:8]}`"
        f"｜repo `{m.get('slug', '')}`",
        f"> 来源台账：`{m.get('ledger', '')}`（q-819 remote_foreign 行）"
        "｜远端内容：GitHub Contents API（同一 commit 取全，逐条校验 blob sha）",
        "> 只读：只写本目录；不改工作区、不 git add/commit、不 push。",
        "",
        "## 一句话",
        "",
        f"- 台账 remote_foreign **{c['expected']}** 条：取到远端内容 **{c['fetched']}** 条；"
        f"**{c['changed']}** 条需采纳（内容不同）、**{c['already_converged']}** 条已收敛"
        f"（远端 blob 与本地 HEAD 相同，空补丁）；坏 blob **{c['bad']}** 条。",
        f"- 合计 **+{c['added']} / −{c['removed']} 行**，{c['hunks']} 个 hunk。",
        f"- 临时 worktree 校验：`git apply --check` **{c['apply_check_pass']}/{c['verified_total']}** 通过；"
        f"apply 后字节与远端 blob **{c['bytes_match']}/{c['verified_total']}** 一致；"
        f"反向 apply 回到 HEAD 字节 **{c['revert_ok']}/{c['verified_total']}**。",
        f"- 台账之后远端漂移 **{c['drift']}** 条"
        + ("（" + "、".join(f"`{i['path']}`（台账 {i['ledger_remote_blob']} → 当前 {i['remote_blob'][:8]}）"
                           for i in items if i["remote_drift"]) + "）" if c["drift"] else "")
        + "；补丁 to 侧用**当前**远端内容，不回退到台账旧 blob。",
        f"- 本包 to 侧钉在远端 commit `{m.get('remote_commit', '')[:12]}`；"
        "采纳前若远端 main 又前进（或 HEAD 在这 15 条路径上前进），先重跑本脚本再采纳。",
        "- 补丁方向：**本地 HEAD → 远端 blob**；不采工作区字节"
        "（工作区若有别的路未提交改动，采纳时也不会把它卷进来）。",
        "- 空补丁（已收敛路径）不携带 hunk，批量应用时必须带 `--allow-empty`；"
        "本目录的校验与下面三步都按这个口径写。",
        "",
        "## 补丁清单",
        "",
        "| # | 路径 | 状态 | 补丁 | 字节（本地→远端） | +行 | −行 | hunk | apply --check |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for it in items:
        vr = vitems.get(it["path"], {})
        chk = vr.get("apply_check", "—") if verify else "—"
        lines.append(
            f"| {it['index']} | `{it['path']}` | {_status_text(it)} | `{it['patch_name']}` | "
            f"{it['local_bytes']}→{it['remote_bytes']} | +{it['added']} | −{it['removed']} | "
            f"{it['hunks']} | {chk} |")
    errs = [i for i in items if i["error"]]
    if errs:
        lines += ["", "取证失败条目（本包不完整，rc=2）："]
        lines += [f"- `{i['path']}`：{i['error']}" for i in errs]

    lines += [
        "",
        "## 采纳步骤（三步）",
        "",
        "1. **apply（落到索引，不动工作区）**——`--cached` 按 blob 口径比对，"
        "不受工作区 CRLF 影响；空补丁要带 `--allow-empty`：",
        "",
        "   ```",
        "   git apply --cached --check --allow-empty reports/remote_foreign_patch_2026/*.patch  # 先干跑",
        "   git apply --cached --allow-empty reports/remote_foreign_patch_2026/*.patch         # 落到索引",
        "   git checkout-index -f -- " + " ".join(it["path"] for it in items),
        "   ```",
        "",
        "2. **scale check（提交规模闸门）**：15 文件正好顶硬顶、支撑类目 13 文件 > 12，"
        "`check` 会 rc=3，必须按下面两批 `git commit -- <paths>` 提交：",
        "",
        f"   ```",
        f"   python ops/commit_scale.py check --staged",
        f"   git commit -m \"...\" -- {' '.join(batches['batch_a'])}",
        f"   git commit -m \"...\" -- {' '.join(batches['batch_b'])}",
        f"   ```",
        "",
        f"   batch_a（{len(batches['batch_a'])} 文件）："
        + "、".join(f"`{x}`" for x in batches["batch_a"]),
        "",
        f"   batch_b（{len(batches['batch_b'])} 文件）："
        + "、".join(f"`{x}`" for x in batches["batch_b"]),
        "",
        "   每批提交前都对**该批路径**跑 `python ops/commit_scale.py check --paths <paths>`"
        "（多路并发时不要用 `--staged`，会把别人的改动算进来）。",
        "",
        "3. **全量 pytest**（conftest.py 是共享夹具，必须全量；单文件命令只用于定位回归）：",
        "",
        "   ```",
        "   python -m pytest tests -q",
        "   ```",
        "",
        "   定向复跑见 `reports/push_fork_convergence_preview_2026.md` §B；"
        "`.github/workflows/test.yml` 采纳后还要等一次远端 CI。",
        "",
        "## 回滚",
        "",
        "只回这一次采纳涉及的 15 个路径（工作区+索引同时回退），不碰远端历史：",
        "",
        "```",
        "git checkout <采纳提交>^ -- " + " ".join(it["path"] for it in items),
        "```",
        "",
        f"`<采纳提交>^` 是采纳那次提交的父提交。本包生成时 HEAD = `{m.get('head', '')}`，"
        "**只作参照**：采纳前若 HEAD 已在这些路径上前进，先重跑本脚本重新出包。"
        "若已推送，不许 `--force`，只能追加一次「回退远端内容」的正向提交（AUTONOMY §1.3 / §3）。",
        "",
        "## 口径与边界",
        "",
        "- 本地 from 侧：`git show HEAD:<path>` 的原始字节（不是工作区；"
        "q-831 预演用的工作区字节，工作区差异不进入本包）。",
        "- 远端 to 侧：Contents API `?ref=<远端 main commit>`，base64 解码；"
        "每条都用 `sha1(\"blob <len>\\\\0\"+内容)` 复核 API 声称的 blob sha，不一致即坏 blob（rc=2）。",
        "- 补丁由 `git diff --no-index` 生成后只重写头部前缀（`a/old/` → `a/`，"
        "`b/new/` → `b/`），hunk 内容、CRLF/LF、无尾换行标记保持 git 原样。",
        f"- 空补丁 {c['already_converged']} 条：两侧 blob 完全相同（远端已含本地版本），"
        "保留为占位以对齐台账 15 条，apply 时靠 `--allow-empty` 通过。",
        "- 校验用临时仓库 + 临时 worktree，全部在系统临时目录、跑完删除；"
        "项目 `.git` 只读（`rev-parse`/`show`/`diff --no-index`）。",
        "- rc：0 全部可用｜1 apply 校验失败｜2 坏 blob/取证不全｜3 台账没有 remote_foreign。",
        "",
        "```",
        "python scripts/build_remote_foreign_patch.py --no-write   # 只打屏 + 临时校验，不落盘",
        "python scripts/build_remote_foreign_patch.py --json       # 机器读",
        "python scripts/build_remote_foreign_patch.py              # 写本目录",
        "```",
    ]
    return "\n".join(lines)


def build_manifest(pack: dict) -> dict:
    m, c = pack["meta"], pack["counts"]
    verify = pack.get("verify") or {}
    items = []
    for it in pack["items"]:
        items.append({
            "index": it["index"], "path": it["path"], "patch": it["patch_name"],
            "status": it["status"], "error": it["error"],
            "local_blob": it["local_blob"], "remote_blob": it["remote_blob"],
            "ledger_remote_blob": it["ledger_remote_blob"],
            "remote_drift": it["remote_drift"],
            "local_bytes": it["local_bytes"], "remote_bytes": it["remote_bytes"],
            "added": it["added"], "removed": it["removed"], "hunks": it["hunks"],
            "binary": it["binary"], "patch_bytes": it["patch_bytes"],
            "patch_sha256": hashlib.sha256(it["patch"]).hexdigest(),
            "local_sha256": hashlib.sha256(it["local_data"]).hexdigest()
            if it.get("local_data") is not None else "",
            "remote_sha256": hashlib.sha256(it["remote_data"]).hexdigest()
            if it.get("remote_data") is not None else "",
            "verify": (verify.get("items") or {}).get(it["path"], {}),
        })
    return {
        "task": "q-840",
        "generated_at": m.get("generated_at", ""),
        "head": m.get("head", ""),
        "remote_commit": m.get("remote_commit", ""),
        "remote_tree": m.get("remote_tree", ""),
        "repo": m.get("slug", ""),
        "ledger": m.get("ledger", ""),
        "patch_dir": m.get("patch_dir", ""),
        "patch_count": len([i for i in items if i["patch"]]),
        "counts": c,
        "verify": {k: v for k, v in verify.items() if k != "items"},
        "rollback": ["git", "checkout", "<采纳提交>^", "--"]
                    + [i["path"] for i in pack["items"]],
        "batches": suggest_batches(pack["items"]),
        "items": items,
        "rc": pack["rc"],
    }


# ---------------------------------------------------------------- 落盘

def write_pack(outdir: Path, pack: dict) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("*.patch"):
        old.unlink()
    for it in pack["items"]:
        (outdir / it["patch_name"]).write_bytes(it["patch"])
    manifest = build_manifest(pack)
    (outdir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "README.md").write_text(render_readme(pack), encoding="utf-8")
    return {"readme": str(outdir / "README.md"),
            "manifest": str(outdir / "manifest.json"),
            "patches": len(pack["items"])}


# ---------------------------------------------------------------- 主流程

def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_pack(*, ledger_path: Path = LEDGER, ledger_items: list[dict] | None = None,
               head_reader=head_bytes, remote_reader=None, slug: str = "",
               remote_commit: str = "", remote_tree: str = "",
               meta: dict | None = None, verify: bool = True) -> dict:
    if ledger_items is None:
        if not ledger_path.is_file():
            return assemble([], {"ledger": str(ledger_path), "api_note": f"台账不存在：{ledger_path}"}, None)
        ledger_items = parse_ledger(ledger_path.read_text(encoding="utf-8", errors="replace"))
    if not ledger_items:
        return assemble([], {"ledger": str(ledger_path), "api_note": "台账里没有 remote_foreign 行"}, None)
    if remote_reader is None:
        if not slug or not remote_commit:
            return assemble([], {"ledger": str(ledger_path), "api_note": "缺 repo/远端 commit"}, None)
        remote_reader = contents_reader(slug, remote_commit)
    if meta is None:
        meta = {}
    meta.setdefault("generated_at", _now_iso())
    try:
        meta.setdefault("ledger", ledger_path.relative_to(ROOT).as_posix())
    except ValueError:
        meta.setdefault("ledger", str(ledger_path))
    meta.setdefault("head", git_out(["rev-parse", "HEAD"]).decode("ascii", "replace").strip())
    meta.setdefault("slug", slug)
    meta.setdefault("remote_commit", remote_commit)
    meta.setdefault("remote_tree", remote_tree)
    meta.setdefault("patch_dir", (OUTDIR.relative_to(ROOT).as_posix() + "/"))
    items = build_items(ledger_items, head_reader=head_reader, remote_reader=remote_reader)
    vres = verify_pack(items) if verify else None
    return assemble(items, meta, vres)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="远端分叉补丁包（只读生成，不改工作区）")
    ap.add_argument("--ledger", default=str(LEDGER), help="q-819 台账路径")
    ap.add_argument("--out", default=str(OUTDIR), help="输出目录")
    ap.add_argument("--no-write", action="store_true", help="不写补丁/README/manifest")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--skip-verify", action="store_true", help="跳过临时 worktree 校验")
    args = ap.parse_args(argv)

    ledger_path = Path(args.ledger)
    if not ledger_path.is_file():
        print(f"台账不存在：{ledger_path}")
        return RC_BAD_BLOB
    led = parse_ledger(ledger_path.read_text(encoding="utf-8", errors="replace"))
    if not led:
        print("台账里没有 remote_foreign 行")
        return RC_EMPTY

    drift = drift_module()
    slug = drift.repo_slug()
    if not slug:
        print("拿不到 origin 仓库名")
        return RC_BAD_BLOB
    commit, tree, err = drift.remote_main(slug)
    if err or not commit:
        print(f"远端 main 读取失败：{err}")
        return RC_BAD_BLOB

    pack = build_pack(ledger_path=ledger_path, ledger_items=led,
                      remote_reader=contents_reader(slug, commit),
                      slug=slug, remote_commit=commit, remote_tree=tree,
                      verify=not args.skip_verify)
    c = pack["counts"]
    m = pack["meta"]

    if args.json:
        slim = {"meta": m, "counts": c, "rc": pack["rc"],
                "verify": {k: v for k, v in (pack.get("verify") or {}).items() if k != "items"},
                "items": [{k: v for k, v in it.items()
                           if k not in ("patch", "local_data", "remote_data")} for it in pack["items"]]}
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        print(f"台账 {c['expected']} 条｜取到 {c['fetched']}｜需采纳 {c['changed']}｜"
              f"已收敛 {c['already_converged']}｜坏 blob {c['bad']}｜"
              f"+{c['added']}/−{c['removed']} 行｜漂移 {c['drift']}｜"
              f"apply --check {c['apply_check_pass']}/{c['apply_check_total']}｜"
              f"rc={pack['rc']}")
        if m.get("api_note"):
            print(f"取证缺口：{m['api_note']}")
        for it in pack["items"]:
            if it["error"]:
                print(f"  [ERR] {it['path']} — {it['error']}")
            elif it["status"] == STATUS_SAME:
                print(f"  [same] {it['path']}（远端==HEAD，空补丁）")
            else:
                print(f"  [patch] {it['patch_name']}  +{it['added']}/−{it['removed']} "
                      f"({it['local_bytes']}→{it['remote_bytes']} B)")

    if not args.no_write:
        outs = write_pack(Path(args.out), pack)
        print(f"补丁目录：{Path(args.out).relative_to(ROOT).as_posix()}（"
              f"{outs['patches']} 个 .patch + README.md + manifest.json）")
    return int(pack["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
