"""scripts/push_via_api.py — 经 GitHub Git Data API 重放本地提交（HTTPS git 端点被挡时的通道）。

本文件是仓库内版本（旧版在 agent workspace 里，无单测、不可复跑）。重放语义与旧版一致：

1. 取远端 main 的 head；远端是本地祖先时基点一律取远端，否则退回 ``.git/pushed_state.json``
   里的 local_head，对象缺失再按 tree 反查；都找不到才全量历史。
2. 逐提交重建 blob → tree → commit（API 会生成新的 commit sha，**本地与远端 sha 对不上是
   正常现象**，判成功只能比 tree / blob，不能比 sha）。
3. 最后 PATCH ``refs/heads/main``（带旧值守卫，不 force），写回 pushed_state.json。

错误输出给 ``ops/push_guard.py`` 做失败分类用：非 2xx 时打印带 ``API ERR`` 前缀的结构化块，
把 ``Retry-After`` / ``x-ratelimit-reset`` 头单独成行，便于解析退避时刻。

不在预期内的异常（requests 网络异常、JSON 解码失败、KeyError 等）走 ``run()`` 兜底：
先打一行 ``PUSH EXC <类型>: <消息首行>``，再按原退出码 1 退出（q-852）。分类口径不变，
只是让 unknown 不再只剩一句 Traceback。

只读 / 不触网的场景不要跑本脚本；基点判定请用 ``ops/push_replay.py --dry-run``。
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / ".git" / "pushed_state.json"
CREDS = Path(r"C:\Users\user\.git-credentials")


def _slug_from_url(url: str) -> str:
    match = re.search(r"github\.com[:/]([^/]+)/([^/.]+)", url or "")
    return f"{match.group(1)}/{match.group(2)}" if match else ""


def repo_slug() -> str:
    """优先 `git remote get-url origin`；git 哑火时读 .git/config；再退环境变量。"""
    try:
        out = subprocess.run(["git", "remote", "get-url", "origin"], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=20)
        slug = _slug_from_url(out.stdout.strip())
        if slug:
            return slug
    except (OSError, subprocess.TimeoutExpired):
        pass
    dot = ROOT / ".git"
    try:
        text = dot.read_text(encoding="utf-8", errors="replace") if dot.is_file() else ""
        if text:
            m = re.search(r"^gitdir:\s*(.+)$", text, re.M)
            if m:
                dot = Path(m.group(1).strip())
                if not dot.is_absolute():
                    dot = (ROOT / dot).resolve()
        config = (dot / "config").read_text(encoding="utf-8", errors="replace")
        block = re.search(r'\[remote\s+"origin"\]\s*(.*?)(?=\n\[|\Z)', config, re.S)
        if block:
            url = re.search(r"^\s*url\s*=\s*(\S+)", block.group(1), re.M)
            if url:
                slug = _slug_from_url(url.group(1))
                if slug:
                    return slug
    except OSError:
        pass
    return os.environ.get("PUSH_REPO", "")


def resolve_token() -> str:
    token = os.environ.get("GH_TOKEN", "").strip()
    if token:
        return token
    if CREDS.exists():
        match = re.search(r"gh[ops]_[A-Za-z0-9]+", CREDS.read_text(encoding="utf-8", errors="replace"))
        if match:
            return match.group(0)
    return ""


REPO = repo_slug()
TOKEN = resolve_token()
API = f"https://api.github.com/repos/{REPO}" if REPO else ""

try:
    import requests
except ImportError:  # pragma: no cover - 环境依赖 .venv
    requests = None  # type: ignore

S = requests.Session() if requests else None
if S is not None:
    S.headers.update({"Authorization": f"token {TOKEN}", "User-Agent": "push-api",
                      "Accept": "application/vnd.github+json"})


def git(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} rc={proc.returncode}: {(proc.stderr or '').strip()[:200]}")
    return proc.stdout.strip()


def api(method: str, path: str, **kw) -> dict:
    if S is None:
        raise SystemExit("requests 不可用：请在 .venv 里跑（.venv\\Scripts\\python.exe）")
    r = S.request(method, f"{API}{path}", timeout=60, **kw)
    if r.status_code >= 300:
        # 结构化错误块：push_guard 按前缀与头行分类（rate_limit / auth / too_large …）。
        retry_after = r.headers.get("Retry-After", "") or "-"
        ratelimit_reset = r.headers.get("x-ratelimit-reset", "") or "-"
        body = (r.text or "").replace("\n", " ")[:300]
        print(f"API ERR status={r.status_code} method={method} path={path}")
        print(f"RETRY-AFTER: {retry_after}")
        print(f"RATELIMIT-RESET: {ratelimit_reset}")
        print(f"BODY: {body}")
        sys.exit(1)
    return r.json()


def _state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def is_ancestor(a: str, b: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b],
                          cwd=str(ROOT), capture_output=True).returncode == 0


def main() -> int:
    if not REPO:
        print("API ERR status=0 method=GET path=/repo BODY: 拿不到 origin 仓库名（slug 为空）")
        return 1
    if not TOKEN:
        print("API ERR status=401 method=GET path=/auth BODY: 缺 GH_TOKEN / 凭据文件里没有 gh[ops]_ token")
        return 1

    remote = api("GET", "/git/ref/heads/main")["object"]["sha"]
    print("remote head", remote)
    local = git("rev-parse", "HEAD")
    state = _state()

    # 远端 head 已是本地祖先 → 只重放「远端之后」的提交；否则用 state.local_head 做基点。
    if is_ancestor(remote, local):
        base: str | None = remote
    else:
        base = state.get("local_head") or remote
        need_full = False
        try:
            git("cat-file", "-e", base)
        except SystemExit:
            base = None
            need_full = True
        if need_full:
            remote_tree = api("GET", f"/git/commits/{remote}")["tree"]["sha"]
            found = None
            for c in git("rev-list", "--reverse", "HEAD").splitlines():
                if git("rev-parse", f"{c}^{{tree}}") == remote_tree:
                    found = c
            base = found or None
            print("resolved base by tree:", (base or "")[:8])

    commits = (git("rev-list", "--reverse", f"{base}..{local}").splitlines()
               if base else git("rev-list", "--reverse", "HEAD").splitlines())
    if not commits and base == local and state.get("remote_head") == remote:
        # q-572：把本地 tree 一并打出来，供 push_guard 在「API 读不回」时自证
        # 「远端那份内容 == 本地 HEAD 这份内容」，不依赖事后再读一次 API。
        print("already in sync")
        print("push tree", git("rev-parse", "HEAD^{tree}"))
        return 0
    if not commits:
        print("nothing to push")
        return 0
    print(f"{len(commits)} commits to replay")

    parent = remote
    parent_tree = api("GET", f"/git/commits/{remote}")["tree"]["sha"]

    for sha in commits:
        meta = git("show", "-s", "--format=%an%x1f%ae%x1f%aI%x1f%cn%x1f%ce%x1f%cI%x1f%B", sha)
        parts = meta.split("\x1f")
        an, ae, ad, cn, ce, cd, msg = (parts[0], parts[1], parts[2], parts[3],
                                        parts[4], parts[5], parts[6].rstrip("\n"))

        changes = []
        out = git("diff-tree", "-r", "--no-commit-id", "--name-status", "-z", sha)
        toks = [t for t in out.split("\x00") if t]
        i = 0
        while i < len(toks):
            st = toks[i]; i += 1
            if st in ("R100", "R90", "C100"):  # rename/copy: old, new
                old, new = toks[i], toks[i + 1]; i += 2
                changes.append(("D", old)); changes.append(("A", new))
            else:
                changes.append((st[0], toks[i])); i += 1

        if not changes:
            # 空提交（无 diff-tree 输出）：GitHub 建树接口对 {"tree": []} 直接回 422
            # 「Invalid tree info」，会把整条重放链卡死（2026-12-07 实测 8bf6079 空提交）。
            # 空提交不带内容，跳过它就是等价的；后续提交的 diff 仍按各自父提交重放。
            print("skip empty", sha[:8], msg.splitlines()[0][:60] if msg else "")
            continue

        entries = []
        for st, path in changes:
            if st == "D":
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            blob = subprocess.run(["git", "show", f"{sha}:{path}"], cwd=str(ROOT),
                                  capture_output=True, check=True).stdout
            b = api("POST", "/git/blobs",
                    json={"content": base64.b64encode(blob).decode(), "encoding": "base64"})
            mode = git("ls-tree", sha, "--", path).split()[0]
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": b["sha"]})

        tree = api("POST", "/git/trees", json={"base_tree": parent_tree, "tree": entries})["sha"]
        c = api("POST", "/git/commits", json={
            "message": msg,
            "tree": tree,
            "parents": [parent],
            "author": {"name": an, "email": ae, "date": ad},
            "committer": {"name": cn, "email": ce, "date": cd},
        })
        parent, parent_tree = c["sha"], tree
        print("replayed", sha[:8], "->", c["sha"][:8], f"({len(entries)} files)",
              msg.splitlines()[0][:60])

    r = S.patch(f"{API}/git/refs/heads/main", json={"sha": parent, "force": False}, timeout=60)
    print("update ref:", r.status_code, r.text[:200])
    if r.status_code >= 300:
        print(f"API ERR status={r.status_code} method=PATCH path=/git/refs/heads/main "
              f"BODY: {(r.text or '').replace(chr(10), ' ')[:300]}")
        return 1
    # q-572：「update ref: 200」只证明 ref 被写了，不证明写进去的是本地这份内容。
    # parent_tree 是服务器按本提交重放建出的最终 tree；打印出来，push_guard 就能在
    # API 读不回时拿它和本地 HEAD tree 比——相等即「内容已到远端」的离线证据。
    print("push tree", parent_tree)
    STATE_PATH.write_text(json.dumps(
        {"local_head": local, "remote_head": parent,
         "at": datetime.now().isoformat(timespec="seconds")},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _first_line(text: str) -> str:
    """消息首行（跳过空行，截 300 字）；全空时给占位，保证横幅永远有内容。"""
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line[:300]
    return "(无消息)"


def exc_banner(exc: BaseException) -> str:
    """未捕获异常的一行横幅：``PUSH EXC <类型>: <消息首行>``。

    push_guard 的 classify_push 只按关键词归类，未被识别的异常一律落到 unknown，而
    detail 取的是整段输出的**第一行**——以前那里常常只有 ``Traceback (most recent call
    last)``，事后无法判断是 ConnectionReset 还是 JSON 解码炸了。这里把类型名和消息首行
    单成一行打出来，cls 口径一个字不改（仍可能是 unknown），但黑箱至少能看见是哪类异常。
    """
    return f"PUSH EXC {type(exc).__name__}: {_first_line(str(exc))}"


def _exc_site(exc: BaseException) -> str:
    """异常抛出的最后一个栈帧位置 ``PUSH EXC-AT <file>:<line>``；取不到就给 ``?``。"""
    tb = exc.__traceback__
    last = None
    while tb is not None:
        last, tb = tb, tb.tb_next
    if last is None:
        return "PUSH EXC-AT ?"
    return f"PUSH EXC-AT {Path(last.tb_frame.f_code.co_filename).name}:{last.tb_lineno}"


def run() -> int:
    """main() 的异常兜底壳：只加「首行横幅」，不改成功路径与既有输出契约。

    - SystemExit 原样上抛（git()/api() 已有的 rc 与结构化错误块不动）；
    - KeyboardInterrupt 原样上抛（保留 130，不当成失败）；
    - 其余异常先打 ``PUSH EXC <类型>: <首行>`` 与 ``PUSH EXC-AT <文件>:<行>``，再按
      未捕获异常的原退出码 1 退出（不吞栈，也不打 traceback 污染解析）。
    """
    try:
        return main()
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as exc:  # noqa: BLE001 — 兜底就是为了让人看见类型
        banner = exc_banner(exc)
        print(banner, flush=True)
        print(_exc_site(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
