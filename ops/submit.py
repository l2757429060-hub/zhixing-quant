"""ops/submit.py — §10 提交集中制：所有代码入库统一由运维专线执行。

## 制度来源（ROUND_PROTOCOL.md §10，2026-12-07 冻结，v2 含 SLA 兜底）

- 研究 / 数据 / 审计 / 文档 / 统筹车道：一律不 commit、不 push、不碰 gitlock，
  只把改动写进工作区，交一个「待提交包」（``data/submit_queue/<pkg>.json``）。
- ``ops`` 车道（提交工）独占提交权：按包序执行
  ``gitlock acquire → 逐路径复核 → 显式路径 add → commit_scale check →
  commit（显式路径）→ push_guard → 逐路径 blob 复核 → release``，结果回写包状态。

## 包状态流转

``pending → claimed(by=ops:<pid>) → committed(sha) | rejected(reason) | stale``

- 提出后文件被改动 → 拒收 ``STALE_PACKAGE``（rc=7），包标 ``stale``，不提交；
- 规模闸门不过 → ``SCALE_REJECTED``（rc=8），包标 ``rejected``，不动 git index；
- 推送后逐路径 blob 不一致 → 包标 ``unverified`` 并留痕（rc=9 明细），不强推、不改历史；
- 已 ``committed`` 的包再来一次 → rc=0 ``already_committed``，幂等不重复提交。

## SLA 兜底（v2，防单点卡死）

- 包 ``pending`` 超过 ``submit_sla_min``（默认 30 分钟）未处理 → 自动标 ``urgent``，
  写 ``EVT=submit_urgent pkg=… waited_min=…``，``list`` 单独分组；
- ``urgent`` 再超 ``submit_urgent_min``（默认 20 分钟）→ 允许原线 ``bypass`` 直通
  提交一次，记 ``EVT=submit_bypass pkg=… by=… reason=sla_timeout``；直通纪律与提交工
  一条不少（显式路径 / 规模闸门 / 推送复核 / 归属放锁），下次提交工巡检核对合规性。

## 退出码（§10.3 + v2）

``0`` 成功；``2`` 包结构非法 / 状态不允许；``3`` 文件不存在；``5`` 直通资格不足
``NOT_ELIGIBLE``；``7`` ``STALE_PACKAGE``；``8`` ``SCALE_REJECTED``；
``9`` 推送未复核 ``PUSH_UNVERIFIED``。

## CLI

```
python ops/submit.py post    --by <actor> --files a.py,b.py --message "..."
python ops/submit.py list    [--status ...] [--json]
python ops/submit.py work    [--max 3] [--no-push]
python ops/submit.py show    <pkg>
python ops/submit.py retract <pkg> --reason "..."
python ops/submit.py bypass  <pkg> --by <actor> [--no-push]
```

测试 / 沙箱注入口：``--root <path>`` 或环境变量 ``ASTOCK_SUBMIT_ROOT``；
journal 走 ``ASTOCK_JOURNAL_PATH``，gitlock 走 ``ASTOCK_GITLOCK_PATH``（与既有兄弟模块同源）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

OPS_DIR = Path(__file__).resolve().parent
ROOT = OPS_DIR.parent
RC_OK = 0
RC_STRUCT = 2
RC_MISSING = 3
RC_NOT_ELIGIBLE = 5
RC_STALE = 7
RC_SCALE = 8
RC_UNVERIFIED = 9

STATE_PENDING = "pending"
STATE_CLAIMED = "claimed"
STATE_COMMITTED = "committed"
STATE_REJECTED = "rejected"
STATE_STALE = "stale"
RETRACTABLE = {STATE_PENDING, STATE_STALE, STATE_REJECTED}

QUEUE_SUBDIR = Path("data") / "submit_queue"
QUEUE_LOCK_NAME = ".queue.lock"
SCHEMA = 1
# 等包状态锁的上限（秒）：claim 是毫秒级临界区，超时就退化到无锁读，不阻塞提交工
LOCK_WAIT = 3.0
LOCK_POLL = 0.005

# SLA 默认阈值（分钟）；可用环境变量覆盖，便于单测造老时间
SLA_MIN = float(os.environ.get("ASTOCK_SUBMIT_SLA_MIN", "30"))
URGENT_MIN = float(os.environ.get("ASTOCK_SUBMIT_URGENT_MIN", "20"))


# ---------------------------------------------------------------- 基础工具

def _load_sibling(name: str) -> Any:
    """按路径加载同目录兄弟模块（与 gitlock/push_guard 的既有做法一致，不走 sys.path）。"""
    spec = importlib.util.spec_from_file_location(f"submit_{name}", OPS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(cli_root: str | None = None) -> Path:
    raw = cli_root or os.environ.get("ASTOCK_SUBMIT_ROOT") or str(ROOT)
    return Path(raw).resolve()


def _queue_dir(root: Path) -> Path:
    return root / QUEUE_SUBDIR


def _pkg_path(root: Path, pkg: str) -> Path:
    return _queue_dir(root) / f"{pkg}.json"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _norm(path: str) -> str:
    p = str(path).replace("\\", "/")
    parts = [x for x in p.split("/") if x not in ("", ".")]
    return "/".join(parts)


def _safe_rel(root: Path, raw: str) -> str:
    """把调用方给的路径归一化成仓库内相对 POSIX 路径；越界 / 绝对路径直接拒。"""
    rel = _norm(str(raw).strip())
    if not rel or rel.startswith("/") or ":" in rel.split("/")[0]:
        raise ValueError(f"非法路径 {raw!r}：必须是仓库内相对路径")
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"非法路径 {raw!r}：不许含 .. 穿越")
    rel = "/".join(parts)
    resolved = (root / rel).resolve()
    if root.resolve() not in resolved.parents and resolved != root.resolve():
        raise ValueError(f"路径 {raw!r} 越出仓库根")
    return rel


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *args: str, check: bool = True,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    proc = _load_sibling("proc")
    return proc.run(["git", *args], cwd=str(root), capture_output=True, text=True,
                    encoding="utf-8", errors="replace", check=check, env=env,
                    stdin=subprocess.DEVNULL)


# ---------------------------------------------------------------- 包状态落盘

def _load_pkg(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _save_pkg(pkg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(pkg, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _history(pkg: dict[str, Any], to: str, by: str, note: str = "") -> None:
    frm = pkg.get("status", "")
    pkg.setdefault("history", []).append(
        {"at": now_iso(), "from": frm, "to": to, "by": by, "note": note})
    pkg["updated_at"] = now_iso()


# --- 包状态锁：防两个 work 进程同时把同一个 pending 包抢成 claimed -------------

def _acquire_queue_lock(root: Path):
    """跨进程非阻塞锁（msvcrt / fcntl，口径同 journal.py）；超时返回 None 退化。"""
    lock = _queue_dir(root) / QUEUE_LOCK_NAME
    lock.parent.mkdir(parents=True, exist_ok=True)
    fh = lock.open("a+b")
    deadline = time.time() + LOCK_WAIT
    while True:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            if time.time() >= deadline:
                fh.close()
                return None
            time.sleep(LOCK_POLL)


def _release_queue_lock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    fh.close()


def list_pkgs(root: Path, status: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    qdir = _queue_dir(root)
    if not qdir.is_dir():
        return out
    for f in sorted(qdir.glob("*.json")):
        pkg = _load_pkg(f)
        if pkg is None:
            continue
        if status and pkg.get("status") != status:
            continue
        out.append(pkg)
    out.sort(key=lambda p: str(p.get("created_at") or ""))
    return out


# ---------------------------------------------------------------- 留痕

def _journal(root: Path, action: str, detail: str, target: str = "",
             actor: str | None = None) -> None:
    """写 JSONL 事件；journal 自身永不抛异常，这里再兜一层。"""
    try:
        j = _load_sibling("journal")
        j.log(action, detail, target, actor_id=actor)
    except Exception:  # noqa: BLE001 —— 留痕失败不能带崩提交主流程
        pass


def _evt(root: Path, line: str) -> None:
    """写 §10 明文契约行（``EVT=...``，与 board.py 解析口径兼容）。"""
    try:
        j = _load_sibling("journal")
        j.append_plaintext(line)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- SLA 兜底

def _waited_min(pkg: dict[str, Any]) -> float:
    """入队至今的分钟数；时间戳缺失/非法按 0 算（不猜老包）。"""
    raw = str(pkg.get("created_at") or "")
    try:
        created = datetime.fromisoformat(raw)
        return max(0.0, (datetime.now() - created).total_seconds() / 60.0)
    except (ValueError, TypeError):
        return 0.0


def sla_view(pkg: dict[str, Any]) -> dict[str, Any]:
    """只读 SLA 视图：等待分钟数、是否 urgent、是否满足直通资格。"""
    waited = _waited_min(pkg)
    urgent = waited >= SLA_MIN
    eligible_bypass = urgent and waited >= SLA_MIN + URGENT_MIN
    return {"waited_min": round(waited, 1), "urgent": urgent,
            "eligible_bypass": eligible_bypass,
            "remaining_min": max(0.0, round(SLA_MIN - waited, 1))}


def _escalate(root: Path, pkg: dict[str, Any]) -> bool:
    """pending 包超 SLA 自动标 urgent；新升级才写 journal / EVT。返回是否本次新升级。"""
    if pkg.get("status") != STATE_PENDING or pkg.get("urgent"):
        return False
    view = sla_view(pkg)
    if not view["urgent"]:
        return False
    pkg["urgent"] = True
    pkg["urgent_at"] = now_iso()
    _history(pkg, STATE_PENDING, "sla", f"升级 urgent（等待 {view['waited_min']} 分钟）")
    _save_pkg(pkg, _pkg_path(root, pkg["pkg"]))
    print(f"URGENT {pkg['pkg']} 已等待 {view['waited_min']} 分钟，超 SLA {SLA_MIN:.0f} 分钟")
    _journal(root, "submit_urgent", f"pkg={pkg['pkg']} waited_min={view['waited_min']}",
             pkg["pkg"])
    _evt(root, f"EVT=submit_urgent pkg={pkg['pkg']} waited_min={view['waited_min']} "
               f"at={now_iso()}")
    return True


# ---------------------------------------------------------------- post

def _slug(actor: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", actor.strip().lower()).strip("_")
    return slug or "lane"


def _gen_pkg_name(root: Path, by: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    base = f"{stamp}_{_slug(by)}"
    name = base
    n = 2
    while _pkg_path(root, name).exists():
        name = f"{base}-{n}"
        n += 1
    return name


def _split_files(raw: Sequence[str]) -> list[str]:
    files: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                files.append(part)
    return files


def cmd_post(root: Path, by: str, files_raw: Sequence[str], message: str) -> int:
    by = (by or "").strip()
    message = (message or "").strip()
    files = _split_files(files_raw)

    problems: list[str] = []
    if not by:
        problems.append("--by 不能为空")
    if not message:
        problems.append("--message 不能为空")
    if not files:
        problems.append("files 不能为空")

    rel_files: list[str] = []
    missing: list[str] = []
    for raw in files:
        try:
            rel = _safe_rel(root, raw)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if rel in rel_files:
            problems.append(f"路径重复：{rel}")
            continue
        if not (root / rel).is_file():
            missing.append(rel)
            continue
        rel_files.append(rel)

    if problems:
        for p in problems:
            print(f"REJECT 结构非法：{p}")
        _journal(root, "submit_post_rejected", "；".join(problems), actor=by or None)
        return RC_STRUCT
    if missing:
        for rel in missing:
            print(f"MISSING 文件不存在：{rel}")
        _journal(root, "submit_post_missing", ",".join(missing), actor=by or None)
        return RC_MISSING

    entries: list[dict[str, Any]] = []
    for rel in rel_files:
        data = (root / rel).read_bytes()
        entries.append({
            "path": rel,
            "sha256": sha256_bytes(data),
            "lines": len(data.splitlines()),
        })

    pkg_name = _gen_pkg_name(root, by)
    pkg: dict[str, Any] = {
        "schema": SCHEMA,
        "pkg": pkg_name,
        "by": by,
        "files": entries,
        "message": message,
        "created_at": now_iso(),
        "status": STATE_PENDING,
        "claimed_by": None,
        "claimed_at": None,
        "committed_sha": None,
        "committed_via": None,
        "rejected_reason": None,
        "stale_paths": [],
        "unverified": [],
        "push_status": None,
        "urgent": False,
        "urgent_at": None,
        "bypass_by": None,
        "bypass_review": None,
        "updated_at": now_iso(),
        "history": [{"at": now_iso(), "from": "", "to": STATE_PENDING,
                     "by": by, "note": "post"}],
    }
    _save_pkg(pkg, _pkg_path(root, pkg_name))
    print(f"POSTED {pkg_name}｜{len(entries)} 文件｜by={by}")
    _journal(root, "submit_post", f"pkg={pkg_name} files={len(entries)}", pkg_name, actor=by)
    _evt(root, f"EVT=submit_post pkg={pkg_name} by={by} rc=0 at={now_iso()}")
    return RC_OK


# ---------------------------------------------------------------- 复核 / 提交

def _verify_hashes(root: Path, pkg: dict[str, Any]) -> list[str]:
    """逐文件复核提出那一刻的 sha256；返回不一致（含缺失）路径清单。"""
    bad: list[str] = []
    for entry in pkg.get("files", []):
        rel = str(entry.get("path", ""))
        f = root / rel
        if not f.is_file():
            bad.append(rel)
            continue
        if sha256_bytes(f.read_bytes()) != str(entry.get("sha256") or ""):
            bad.append(rel)
    return bad


def _run_sibling(root: Path, name: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(OPS_DIR / f"{name}.py"), *args],
                          cwd=str(root), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)


def _isolated_commit(root: Path, paths: Sequence[str], message: str) -> dict[str, Any]:
    """独立临时索引完成 add+commit，全程不碰共享 ``.git/index``（口径同 tick_commit）。

    - 临时索引先删后建，``read-tree HEAD`` 后核对条目数 == HEAD 树条目数；
    - 暂存改动必须 ⊆ paths，多出任何一条即越界拒交；
    - ``write-tree → commit-tree → update-ref HEAD``，不走会回写共享索引的 ``git commit``；
    - 提交后文件集合 ⊆ paths，越界则把 HEAD 退回父提交。
    """
    declared = [_norm(p) for p in paths]
    declared_set = set(declared)
    tmpdir = Path(tempfile.mkdtemp(prefix="astock-submit-idx-"))
    index_file = tmpdir / "index"
    if index_file.exists() or index_file.is_symlink():
        index_file.unlink()
    env = dict(os.environ)
    env["GIT_INDEX_FILE"] = str(index_file)
    env.pop("GIT_WORK_TREE", None)

    def git(*a: str, check: bool = True) -> subprocess.CompletedProcess:
        return _git(root, *a, check=check, env=env)

    try:
        # 临时索引必须是空的（绝不播种共享索引内容）
        count = len([ln for ln in git("ls-files", "--stage").stdout.splitlines() if ln.strip()])
        if count != 0:
            raise RuntimeError("临时索引非空（来源不干净，拒绝提交）")
        base = git("read-tree", "HEAD", check=False)
        if base.returncode != 0:
            raise RuntimeError(f"read-tree HEAD 失败：{(base.stderr or base.stdout).strip()}")
        head_tree = len([ln for ln in
                         git("ls-tree", "-r", "HEAD").stdout.splitlines() if ln.strip()])
        got = len([ln for ln in git("ls-files", "--stage").stdout.splitlines() if ln.strip()])
        if got != head_tree:
            raise RuntimeError(f"临时索引条目 {got} != HEAD 树 {head_tree}：索引疑似被污染")

        added = git("add", "--", *declared, check=False)
        if added.returncode != 0:
            raise RuntimeError(f"git add 失败：{(added.stderr or added.stdout).strip()}")

        staged = [_norm(ln) for ln in
                  git("diff-index", "--cached", "--name-only", "HEAD").stdout.splitlines()
                  if ln.strip()]
        extra = [p for p in staged if p not in declared_set]
        if extra:
            raise RuntimeError(f"索引出现非本包条目：{extra}（越界，拒绝提交）")
        if not staged:
            return {"empty": True, "head": None, "files": []}

        tree = git("write-tree", check=False)
        if tree.returncode != 0:
            raise RuntimeError(f"write-tree 失败：{tree.stderr.strip()}")
        tree_oid = tree.stdout.strip()
        parent = git("rev-parse", "HEAD", check=False).stdout.strip()

        commit = git("commit-tree", tree_oid, "-p", parent, "-m", message, check=False)
        if commit.returncode != 0:
            raise RuntimeError(
                f"commit-tree 失败：{(commit.stdout + commit.stderr).strip()}")
        commit_oid = commit.stdout.strip()

        upd = git("update-ref", "HEAD", commit_oid, check=False)
        if upd.returncode != 0:
            raise RuntimeError(f"update-ref HEAD 失败：{upd.stderr.strip()}")

        show = git("show", "--name-only", "--format=", commit_oid).stdout.split()
        committed = [_norm(p) for p in show]
        out_of_scope = [p for p in committed if p not in declared_set]
        if out_of_scope:
            back = git("update-ref", "HEAD", parent, commit_oid, check=False)
            hint = "撤销也失败，请人工核对" if back.returncode != 0 else f"HEAD 已退回 {parent[:7]}"
            raise RuntimeError(f"提交 {commit_oid[:7]} 含非本包文件 {out_of_scope}；{hint}")
        return {"empty": False, "head": commit_oid, "files": committed}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _sync_shared_index(root: Path, paths: Sequence[str]) -> None:
    """提交后把共享索引里本包这几条对齐到新 HEAD；别的路径一条不碰（q-485 口径）。"""
    proc = _git(root, "reset", "-q", "HEAD", "--", *paths, check=False)
    if proc.returncode != 0:
        print(f"WARN 共享索引本包路径未对齐：{(proc.stderr or proc.stdout).strip()[:120]}")


def _scale_check(root: Path, paths: Sequence[str]) -> tuple[int, str]:
    """提交规模闸门；复用 commit_scale.py（rc=3 越线），只读工作树路径，不碰索引。

    ``--root`` 必须显式传沙箱 / 仓库根：commit_scale 默认根是它自己所在仓库，
    不传会在错误的根目录下找包内路径（报「既不在 HEAD 也不是现有文件」）。
    """
    proc = _run_sibling(root, "commit_scale",
                         ["--root", str(root), "check", "--paths", *paths])
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return proc.returncode, out


def _blob_verify(root: Path, pkg: dict[str, Any]) -> tuple[list[str], str]:
    """推送后逐路径比对本地 HEAD blob 与远端 main blob。

    返回 (未复核路径, 原因)。判等一律按 tree/blob，不比 commit sha（API 会重建提交）。
    远端读不到时整批标未复核，不强推、不改写历史。
    """
    try:
        pg = _load_sibling("push_guard")
        _head, tree = pg.local_head(), pg.local_tree()
        remote_commit, remote_tree, err = pg.remote_main()
        if err or not tree or not remote_tree:
            return [e["path"] for e in pkg.get("files", [])], f"远端读不到：{err or 'tree 缺失'}"
        local = pg.local_tree_entries(tree)
        remote, unreviewed = pg.remote_tree_entries(remote_tree)
        bad: list[str] = []
        for entry in pkg.get("files", []):
            rel = str(entry.get("path", ""))
            lb, rb = local.get(rel), remote.get(rel)
            if not rb or lb != rb:
                bad.append(rel)
        if unreviewed:
            return bad, f"子树未复核：{[u['prefix'] for u in unreviewed]}"
        return bad, ""
    except Exception as exc:  # noqa: BLE001 —— 复核判不了就标未复核，不冒充成功
        return [e["path"] for e in pkg.get("files", [])], f"复核异常 {type(exc).__name__}: {exc}"


def _claim(root: Path, pkg: dict[str, Any]) -> bool:
    """在包状态锁内把 pending 包抢成 claimed；已被他人认领 / 已提交返回 False。"""
    fh = _acquire_queue_lock(root)
    if fh is None:
        # 拿不到状态锁就不许认领（无锁读有双写风险），留给下一轮
        return False
    try:
        fresh = _load_pkg(_pkg_path(root, pkg["pkg"]))
        if fresh is None:
            return False
        if fresh.get("status") == STATE_COMMITTED:
            pkg.update(fresh)
            return False
        if fresh.get("status") != STATE_PENDING:
            pkg.update(fresh)
            return False
        _history(fresh, STATE_CLAIMED, f"ops:{os.getpid()}", "work claim")
        fresh["status"] = STATE_CLAIMED
        fresh["claimed_by"] = f"ops:{os.getpid()}"
        fresh["claimed_at"] = now_iso()
        _save_pkg(fresh, _pkg_path(root, fresh["pkg"]))
        pkg.update(fresh)
        return True
    finally:
        _release_queue_lock(fh)


def _finalize(root: Path, pkg: dict[str, Any], status: str, note: str = "",
              actor: str | None = None) -> None:
    _history(pkg, status, actor or f"ops:{os.getpid()}", note)
    pkg["status"] = status
    _save_pkg(pkg, _pkg_path(root, pkg["pkg"]))


def _process_package(root: Path, pkg: dict[str, Any], *, executor: str,
                     push: bool, via: str) -> int:
    """提交工 / 直通共用的提交流水线：复核 → 拿锁 → 闸门 → 提交 → 推送 → 复核 → 放锁。

    ``executor`` 写进 gitlock 归属与留痕；``via`` 记 ``ops`` 或 ``bypass``。
    返回本包退出码（RC_OK / RC_STALE / RC_SCALE / RC_STRUCT / RC_UNVERIFIED）。
    """
    name = pkg["pkg"]

    # 1) 逐文件复核 sha256：提出后被改动 / 被删 → STALE_PACKAGE，不提交
    bad = _verify_hashes(root, pkg)
    if bad:
        pkg["stale_paths"] = bad
        _finalize(root, pkg, STATE_STALE, f"STALE_PACKAGE: {','.join(bad)}", actor=executor)
        print(f"STALE_PACKAGE {name} 不一致：{bad}（rc={RC_STALE}，包标 stale，未提交）")
        _journal(root, "submit_stale", f"pkg={name} paths={bad}", name, actor=executor)
        _evt(root, f"EVT=submit_stale pkg={name} rc={RC_STALE} at={now_iso()} "
                   f"paths={','.join(bad)}")
        return RC_STALE

    # 2) gitlock 拿写锁（归属纪律：锁被接管后只拒放，不代放、不 reclaim 活锁）
    lock = _run_sibling(root, "gitlock", ["acquire", "--wait", "300", "--by", executor])
    if lock.returncode != 0:
        # 拿不到写锁：把包退回 pending，留给下一个提交工，不占着 claim
        _history(pkg, STATE_PENDING, executor, "gitlock busy，退回 pending")
        pkg["status"] = STATE_PENDING
        pkg["claimed_by"] = None
        pkg["claimed_at"] = None
        _save_pkg(pkg, _pkg_path(root, name))
        print(f"LOCK_BUSY {name} 拿不到 git 写锁，退回 pending："
              f"{(lock.stdout or lock.stderr).strip()[:120]}")
        return RC_STRUCT

    try:
        paths = [e["path"] for e in pkg.get("files", [])]

        # 3) 规模闸门（只读工作树路径；不过 → SCALE_REJECTED，不动 git index）
        scale_rc, scale_out = _scale_check(root, paths)
        print(scale_out)
        if scale_rc == RC_SCALE:
            pkg["rejected_reason"] = f"scale: {scale_out[:200]}"
            _finalize(root, pkg, STATE_REJECTED, "SCALE_REJECTED", actor=executor)
            print(f"SCALE_REJECTED {name}（rc={RC_SCALE}，未动 git index，包标 rejected）")
            _journal(root, "submit_rejected", f"pkg={name} reason=scale", name, actor=executor)
            _evt(root, f"EVT=submit_rejected pkg={name} rc={RC_SCALE} at={now_iso()} "
                       f"reason=scale")
            return RC_SCALE
        if scale_rc != RC_OK:
            pkg["rejected_reason"] = f"scale-check abnormal rc={scale_rc}: {scale_out[:120]}"
            _finalize(root, pkg, STATE_REJECTED, "scale-check abnormal", actor=executor)
            print(f"SCALE_CHECK_ABNORMAL {name} rc={scale_rc}（包标 rejected）")
            return RC_SCALE

        # 4) 隔离索引提交（显式路径，不带入任何别线改动）
        try:
            info = _isolated_commit(root, paths, str(pkg.get("message") or ""))
        except RuntimeError as exc:
            pkg["rejected_reason"] = f"commit: {exc}"
            _finalize(root, pkg, STATE_REJECTED, "commit failed", actor=executor)
            print(f"COMMIT_FAILED {name}：{exc}")
            return RC_STRUCT
        if info.get("empty"):
            pkg["rejected_reason"] = "empty_diff: 本包路径相对 HEAD 无改动"
            _finalize(root, pkg, STATE_REJECTED, "empty diff", actor=executor)
            print(f"EMPTY_DIFF {name} 无新改动，不建空提交")
            return RC_STRUCT

        sha = info["head"]
        print(f"COMMITTED {name} {sha[:8]}｜文件 {info['files']}")
        _sync_shared_index(root, paths)

        # 5) push_guard（测试 / 沙箱可用 --no-push 跳过，不触网）
        push_status = "skipped"
        if push:
            guard = _run_sibling(root, "push_guard", [])
            push_out = ((guard.stdout or "") + (guard.stderr or "")).strip()
            print("\n".join(push_out.splitlines()[-5:]))
            if guard.returncode == RC_OK:
                push_status = "pushed"
            elif guard.returncode == RC_UNVERIFIED:
                push_status = "unverified"
            else:
                push_status = f"failed:rc={guard.returncode}"
                _journal(root, "submit_push_failed", f"pkg={name} rc={guard.returncode}",
                         name, actor=executor)
        pkg["push_status"] = push_status

        # 6) 逐路径 blob 复核（不一致标 unverified，不算提交失败，记 rc=9 明细）
        unverified: list[str] = []
        verify_reason = ""
        if push:
            unverified, verify_reason = _blob_verify(root, pkg)
            if unverified:
                pkg["unverified"] = unverified
                detail = f"pkg={name} unverified={unverified} reason={verify_reason}"
                _journal(root, "submit_unverified", detail, name, actor=executor)
                _evt(root, f"EVT=submit_unverified pkg={name} rc={RC_UNVERIFIED} "
                           f"at={now_iso()} paths={','.join(unverified)}")
            else:
                pkg["unverified"] = []
        else:
            pkg["unverified"] = []

        # 7) 落 committed(sha)
        pkg["committed_sha"] = sha
        pkg["committed_via"] = via
        _finalize(root, pkg, STATE_COMMITTED, f"committed {sha[:8]} via={via}", actor=executor)
        _journal(root, "submit_committed",
                 f"pkg={name} sha={sha} files={info['files']} push={push_status} via={via}",
                 name, actor=executor)
        _evt(root, f"EVT=submit_committed pkg={name} sha={sha} at={now_iso()}")
        return RC_OK
    finally:
        # 8) 放锁：只放自己的；被接管则拒放，不代放、不 reclaim 活锁
        rel = _run_sibling(root, "gitlock", ["release", "--by", executor])
        if rel.returncode != RC_OK:
            print(f"WARN 锁未按归属释放（pkg={name}）："
                  f"{(rel.stdout or rel.stderr).strip()[:120]}")
            _journal(root, "submit_lock_release_refused", f"pkg={name}", name,
                     actor=executor)


def _review_bypass(root: Path, pkg: dict[str, Any]) -> None:
    """巡检已直通提交的包：核对提交只动了包里列的文件（合规性复核，只读）。"""
    if pkg.get("committed_via") != "bypass" or pkg.get("bypass_review"):
        return
    sha = pkg.get("committed_sha")
    if not sha:
        return
    show = _git(root, "show", "--name-only", "--format=", sha, check=False).stdout.split()
    committed = {_norm(p) for p in show}
    declared = {_norm(e["path"]) for e in pkg.get("files", [])}
    if committed <= declared:
        pkg["bypass_review"] = "compliant"
        print(f"BYPASS_REVIEW {pkg['pkg']} 合规：提交文件 ⊆ 包内清单")
    else:
        pkg["bypass_review"] = f"out_of_scope: {sorted(committed - declared)}"
        print(f"BYPASS_REVIEW {pkg['pkg']} 越界：{sorted(committed - declared)}")
    _save_pkg(pkg, _pkg_path(root, pkg["pkg"]))


# ---------------------------------------------------------------- work

def cmd_work(root: Path, max_packages: int, push: bool) -> int:
    worst = RC_OK
    pkgs = list_pkgs(root)

    # 巡检：已直通提交的包补合规复核；已提交包幂等跳过（不重复提交）
    for pkg in pkgs:
        if pkg.get("status") == STATE_COMMITTED:
            _review_bypass(root, pkg)
            print(f"ALREADY_COMMITTED {pkg['pkg']} sha={pkg.get('committed_sha')}（幂等，不重复提交）")

    # 升级超 SLA 的 pending 包（写 urgent 留痕）
    for pkg in pkgs:
        if pkg.get("status") == STATE_PENDING:
            _escalate(root, pkg)

    # 取包顺序：urgent 优先，同档按 created_at 升序（防饿死）
    pending = [p for p in pkgs if p.get("status") == STATE_PENDING]
    pending.sort(key=lambda p: (0 if p.get("urgent") else 1, str(p.get("created_at") or "")))

    processed = 0
    for pkg in pending:
        if processed >= max_packages:
            break
        name = pkg.get("pkg", "?")

        # 认领（包状态锁内原子转 pending → claimed）
        if not _claim(root, pkg):
            print(f"SKIP {name} 状态={pkg.get('status')}（已被他人认领或已提交）")
            continue
        processed += 1
        print(f"CLAIMED {name} by={pkg['claimed_by']}")

        rc = _process_package(root, pkg, executor=f"ops:{os.getpid()}",
                              push=push, via="ops")
        worst = max(worst, rc)
    return worst


# ---------------------------------------------------------------- list / show / retract / bypass

def _render_line(pkg: dict[str, Any]) -> str:
    view = sla_view(pkg)
    sha = (pkg.get("committed_sha") or "")[:8]
    files = len(pkg.get("files", []))
    urgent = "URGENT " if pkg.get("urgent") else ""
    return (f"{urgent}{pkg.get('pkg')}｜{pkg.get('status')}｜by={pkg.get('by')}｜"
            f"files={files}｜waited={view['waited_min']}min｜sha={sha or '-'}｜"
            f"{(pkg.get('message') or '')[:50]}")


def cmd_list(root: Path, status: str | None, as_json: bool) -> int:
    pkgs = list_pkgs(root, status)
    for pkg in pkgs:
        if pkg.get("status") == STATE_PENDING:
            _escalate(root, pkg)
    if as_json:
        payload = []
        for pkg in pkgs:
            view = sla_view(pkg)
            payload.append({**pkg, "sla": view})
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return RC_OK
    if not pkgs:
        print("（队列暂无包）")
        return RC_OK
    urgent = [p for p in pkgs if p.get("urgent")]
    normal = [p for p in pkgs if not p.get("urgent")]
    if urgent:
        print("== urgent（超 SLA，优先处理） ==")
        for pkg in urgent:
            print(_render_line(pkg))
    if normal:
        print("== pending / 常规 ==")
        for pkg in normal:
            print(_render_line(pkg))
    return RC_OK


def cmd_show(root: Path, pkg_name: str) -> int:
    path = _pkg_path(root, pkg_name)
    pkg = _load_pkg(path)
    if pkg is None:
        print(f"NOT_FOUND 包不存在：{pkg_name}")
        return RC_MISSING
    view = sla_view(pkg)
    out = {**pkg, "sla": view}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return RC_OK


def cmd_retract(root: Path, pkg_name: str, reason: str) -> int:
    path = _pkg_path(root, pkg_name)
    pkg = _load_pkg(path)
    if pkg is None:
        print(f"NOT_FOUND 包不存在：{pkg_name}")
        return RC_MISSING
    status = pkg.get("status")
    if status in (STATE_CLAIMED, STATE_COMMITTED):
        print(f"REFUSED {pkg_name} 状态={status}：只允许撤回 pending/stale/rejected 包")
        _journal(root, "submit_retract_refused", f"pkg={pkg_name} status={status}", pkg_name)
        return RC_STRUCT
    pkg["rejected_reason"] = f"retracted: {(reason or '').strip() or '（未填理由）'}"
    _history(pkg, STATE_REJECTED, "proposer", pkg["rejected_reason"])
    pkg["status"] = STATE_REJECTED
    _save_pkg(pkg, path)
    print(f"RETRACTED {pkg_name}（标 rejected：{pkg['rejected_reason']}）")
    _journal(root, "submit_retract", f"pkg={pkg_name} reason={pkg['rejected_reason']}", pkg_name)
    _evt(root, f"EVT=submit_retract pkg={pkg_name} rc=0 at={now_iso()}")
    return RC_OK


def cmd_bypass(root: Path, pkg_name: str, by: str, push: bool) -> int:
    """原线直通：仅 urgent 且超 urgent 宽限才放行；纪律与提交工一条不少。"""
    by = (by or "").strip()
    path = _pkg_path(root, pkg_name)
    pkg = _load_pkg(path)
    if pkg is None:
        print(f"NOT_FOUND 包不存在：{pkg_name}")
        return RC_MISSING
    if pkg.get("status") == STATE_COMMITTED:
        print(f"ALREADY_COMMITTED {pkg_name}（幂等，不重复提交）")
        return RC_OK
    if pkg.get("status") not in (STATE_PENDING,):
        print(f"REFUSED {pkg_name} 状态={pkg.get('status')}：直通只接受 pending 包")
        return RC_STRUCT

    view = sla_view(pkg)
    if not view["eligible_bypass"]:
        print(f"NOT_ELIGIBLE {pkg_name}：urgent 需满 {URGENT_MIN:.0f} 分钟才可直通"
              f"（已等待 {view['waited_min']} 分钟）")
        _journal(root, "submit_bypass_refused",
                 f"pkg={pkg_name} waited_min={view['waited_min']}", pkg_name)
        return RC_NOT_ELIGIBLE

    print(f"BYPASS {pkg_name} by={by} reason=sla_timeout（等待 {view['waited_min']} 分钟）")
    pkg["bypass_by"] = by
    rc = _process_package(root, pkg, executor=f"bypass:{by}", push=push, via="bypass")
    if rc == RC_OK:
        _journal(root, "submit_bypass", f"pkg={pkg_name} by={by} reason=sla_timeout",
                 pkg_name, actor=f"bypass:{by}")
        _evt(root, f"EVT=submit_bypass pkg={pkg_name} by={by} reason=sla_timeout "
                   f"at={now_iso()}")
    return rc


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="§10 提交集中制：待提交包与运维专线提交")
    ap.add_argument("--root", default=None, help="仓库根（默认本仓库；测试/沙箱注入）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_post = sub.add_parser("post", help="交一个待提交包")
    p_post.add_argument("--by", required=True)
    p_post.add_argument("--files", nargs="+", required=True)
    p_post.add_argument("--message", "-m", required=True)

    p_list = sub.add_parser("list", help="列出待提交包")
    p_list.add_argument("--status", choices=[STATE_PENDING, STATE_CLAIMED, STATE_COMMITTED,
                                              STATE_REJECTED, STATE_STALE])
    p_list.add_argument("--json", action="store_true")

    p_work = sub.add_parser("work", help="提交工主循环：认领→复核→提交→推送→回写")
    p_work.add_argument("--max", type=int, default=3)
    p_work.add_argument("--no-push", action="store_true", help="跳过 push_guard（测试/沙箱用）")

    p_show = sub.add_parser("show", help="查看包详情")
    p_show.add_argument("pkg")

    p_ret = sub.add_parser("retract", help="撤回待提交包（pending/stale/rejected）")
    p_ret.add_argument("pkg")
    p_ret.add_argument("--reason", default="")

    p_bypass = sub.add_parser("bypass", help="原线直通（仅超 SLA+宽限的 urgent 包）")
    p_bypass.add_argument("pkg")
    p_bypass.add_argument("--by", required=True)
    p_bypass.add_argument("--no-push", action="store_true")

    args = ap.parse_args(argv)
    root = _root(args.root)

    if args.cmd == "post":
        return cmd_post(root, args.by, args.files, args.message)
    if args.cmd == "list":
        return cmd_list(root, args.status, args.json)
    if args.cmd == "work":
        return cmd_work(root, max_packages=max(1, args.max), push=not args.no_push)
    if args.cmd == "show":
        return cmd_show(root, args.pkg)
    if args.cmd == "retract":
        return cmd_retract(root, args.pkg, args.reason)
    if args.cmd == "bypass":
        return cmd_bypass(root, args.pkg, args.by, push=not args.no_push)
    return RC_STRUCT


if __name__ == "__main__":
    raise SystemExit(main())
