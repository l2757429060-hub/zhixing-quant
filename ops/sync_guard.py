"""ops/sync_guard.py — §13 云端同步闸门：check / push / retry 三子命令。

口径唯一来源：``ops/ROUND_PROTOCOL.md`` §13.0（三条判据）、§13.1（push 与 outbox）、
§13.4（巡检结论分级）。本脚本不发明第二套口径：

- **C1 提交历史同步**：``git rev-list --left-right --count HEAD...origin/main``，
  本地领先数 = 0 为达标；领先数 > 0 时，若存在 ``backup/*`` 远端分支其 ref 等于
  本地 HEAD（``git ls-remote --heads origin``），判为**等效达标**，标注 ``via=backup_branch``。
- **C2 工作树净空**：``git status --porcelain`` 的未跟踪 + 未提交项数（porcelain
  天然排除 .gitignore 已屏蔽项）。
- **C3 数据可寻址**：读取 ``ops/data_manifest.json``（由并行线的 ``data_guard.py``
  生成）；文件缺失一律 ``UNKNOWN``，**绝不允许当成 PASS**。

推送通道为可配置双远端：

- ``github``（默认，``origin``）：现有逻辑不变，C1 判据只认 GitHub main / backup 分支。
- ``gitee``（``--remote gitee``）：第二副本，镜像 + 部分大件；**不进 C1 判据**。
  凭据从 ``ops/paths.local.json`` 的 ``gitee`` 段或环境变量读，**绝不写进仓库、
  绝不写进日志**；日志里 token 一律打码成前 4 位 + ``***``。

Gitee 配额闸门（社区版实测：单仓库 500 MB / 单文件 50 MB）：推 Gitee 前本地预检——
``.git`` pack 体积 < 400 MB（留 100 MB 余量）、本次提交最大单文件 < 50 MB；
超限直接拒绝（``GITEE_QUOTA_REJECTED: <原因>``，退出码 2，outbox 记
``reason=GITEE_QUOTA`` / ``needs_human=true``），绝不硬推。

结论枚举：``SYNC_OK | DRIFT | BEHIND | UNBACKED | UNKNOWN``。

退出码：
- ``0`` 全部达标（SYNC_OK）；
- ``1`` 有漂移但可自愈（DRIFT / BEHIND，或 push 失败归为 NETWORK_DOWN 待重试）；
- ``2`` 需要人工介入（UNBACKED / UNKNOWN / outbox 超 24h urgent / AUTH /
  PROTECTED / REJECTED / GITEE_QUOTA / GITEE_AUTH）。

网络口径（§13.1 第 5 条）：直连优先；直连失败才一次性注入
``-c http.https://github.com.proxy=http://127.0.0.1:7890`` 再试一次；**不改持久
git config**。代理也不通就记 ``NETWORK_DOWN`` 进 outbox，禁止假装推送成功。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "ops" / "data_manifest.json"
OUTBOX = ROOT / "data" / "outbox" / "push"
PATHS_LOCAL = ROOT / "ops" / "paths.local.json"

REMOTE = "origin"
MAIN = "main"
PROXY_URL = "http://127.0.0.1:7890"
PUSH_TIMEOUT_S = 300
URGENT_HOURS = 24
STATE_FILE = ROOT / "ops" / ".sync_guard_state.json"

#: Gitee 社区版配额（https://help.gitee.com/account/usage-quota）：单仓库 500 MB /
#: 单文件 50 MB。闸门留 100 MB 仓库余量，pack 超 400 MB 即拒；单文件超 50 MB 即拒。
GITEE_PACK_LIMIT_BYTES = 400 * 1024 * 1024
GITEE_FILE_LIMIT_BYTES = 50 * 1024 * 1024
GITEE_QUOTA_GUIDANCE = ("配额超限：清理历史大文件 / L2-L3 大件改走网盘归档 / "
                         "升级 Gitee 套餐；闸门不会硬推超限内容")

#: 结论分级（§13.4），UNKNOWN 为本脚本按任务口径增补：判据无法核验时不得冒充达标
VERDICT_SYNC_OK = "SYNC_OK"
VERDICT_DRIFT = "DRIFT"
VERDICT_BEHIND = "BEHIND"
VERDICT_UNBACKED = "UNBACKED"
VERDICT_UNKNOWN = "UNKNOWN"

#: push 失败原因分类（§13.1 第 3 条 + Gitee 增补 + 分叉细化）
REASON_NETWORK_DOWN = "NETWORK_DOWN"
REASON_AUTH = "AUTH"
REASON_REJECTED = "REJECTED"
REASON_REJECTED_DIVERGED = "REJECTED_DIVERGED"
REASON_PROTECTED = "PROTECTED"
REASON_GITEE_QUOTA = "GITEE_QUOTA"
REASON_GITEE_AUTH = "GITEE_AUTH"
REASONS = (REASON_NETWORK_DOWN, REASON_AUTH, REASON_REJECTED, REASON_REJECTED_DIVERGED,
           REASON_PROTECTED, REASON_GITEE_QUOTA, REASON_GITEE_AUTH)

#: 需人工介入的失败分类（不进自动重试闭环）
MANUAL_REASONS = {REASON_AUTH, REASON_REJECTED, REASON_REJECTED_DIVERGED, REASON_PROTECTED,
                  REASON_GITEE_QUOTA, REASON_GITEE_AUTH}
#: retry 直接跳过、不做无意义重试的分类：配额 / 凭据 / 双向分叉——重试一万次也不会自愈
SKIP_RETRY_REASONS = {REASON_GITEE_QUOTA, REASON_GITEE_AUTH, REASON_REJECTED_DIVERGED}

DIVERGED_GUIDANCE = ("双向分叉：远端有本地没有的提交。分叉期应推 backup 分支；"
                     "不要 pull/merge/rebase/强推，分叉基线由用户定（§13.1 第 4 条）")


# --------------------------------------------------------------------------- 基础工具
def _squash(text: str | None, limit: int = 500) -> str:
    """压成一行、截断，避免 outbox 记录塞进整段 git 噪音。"""
    flat = " ".join((text or "").split())
    return flat[:limit]


def _mask_secret(secret: str | None) -> str:
    """token 打码：前 4 位 + ***；过短一律 ***，不回显明文。"""
    if not secret:
        return "***"
    if len(secret) <= 4:
        return "***"
    return secret[:4] + "***"


def _mask_text(text: str | None, secret: str | None) -> str:
    """日志/记录里出现明文 token 时整段替换成打码形式。"""
    if not text or not secret:
        return text or ""
    return text.replace(secret, _mask_secret(secret))


def _clean_direct_env() -> dict[str, str]:
    """直连子进程环境：清掉所有代理变量，避免死掉的 7890 配置被环境二次注入。"""
    env = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    return env


def _proxy_env() -> dict[str, str]:
    env = os.environ.copy()
    env["HTTP_PROXY"] = PROXY_URL
    env["HTTPS_PROXY"] = PROXY_URL
    env["http_proxy"] = PROXY_URL
    env["https_proxy"] = PROXY_URL
    return env


def _run_git(args: list[str], root: Path, *, proxy: str | None = None,
             timeout: float = 30.0, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """跑一次 git。

    ``proxy=None``（直连）：显式把 URL 级与全局 proxy 都钉成空串，清掉持久配置里
    那条已死的 ``http.https://github.com.proxy=http://127.0.0.1:7890`` 以及全局
    ``http.proxy``；这是一次性 ``-c`` 覆盖，绝不写持久 config。
    ``proxy=PROXY_URL``：一次性注入 7890 代理再试。
    """
    if proxy is None:
        cfg = ["-c", "http.https://github.com.proxy=", "-c", "http.proxy="]
    else:
        cfg = ["-c", f"http.https://github.com.proxy={proxy}"]
    cmd = ["git", *cfg, *args]
    try:
        return subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL, env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            cmd, 124, stdout="", stderr=f"timeout after {timeout}s: {exc}")
    except OSError as exc:
        return subprocess.CompletedProcess(cmd, 127, stdout="", stderr=f"{type(exc).__name__}: {exc}")


def _head_sha(root: Path) -> str | None:
    proc = _run_git(["rev-parse", "HEAD"], root, timeout=10)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _branch(root: Path) -> str:
    proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root, timeout=10)
    if proc.returncode != 0:
        return MAIN
    return proc.stdout.strip() or MAIN


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _backup_branch_name(head_sha: str | None) -> str:
    """备份分支名：``backup/<YYYY-MM-DD-HHmm>-<短 sha>``，时间 + 短 sha 避免撞名。"""
    ts = datetime.now().strftime("%Y-%m-%d-%H%M")
    short = (head_sha or "0" * 7)[:7]
    return f"backup/{ts}-{short}"


def _read_state(root: Path) -> dict:
    """读本地运行态（最近一次成功的 backup 分支回读结果）；缺失/损坏返回空 dict。"""
    p = root / "ops" / ".sync_guard_state.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_state(root: Path, data: dict) -> None:
    p = root / "ops" / ".sync_guard_state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _ls_remote_ref(root: Path, ref: str) -> str | None:
    """回读单个远端分支 ref 的 sha；取不到返回 None（不臆造）。"""
    proc = _run_git(["ls-remote", "--heads", REMOTE, ref], root, timeout=15)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        cols = line.split()
        if len(cols) >= 2 and cols[1] == f"refs/heads/{ref}":
            return cols[0]
    return None


# --------------------------------------------------------------------------- Gitee 凭据与配额
def _load_paths_local(root: Path) -> dict:
    p = root / "ops" / "paths.local.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def gitee_config(root: Path) -> dict:
    """解析 Gitee 凭据：paths.local.json 的 gitee 段优先，环境变量兜底。

    环境变量：``ASTOCK_GITEE_OWNER`` / ``ASTOCK_GITEE_REPO`` / ``ASTOCK_GITEE_TOKEN``。
    返回里 ``configured`` 表示三项齐全；token 只在内存里用，落盘/落日志前必须打码。
    """
    local = _load_paths_local(root).get("gitee") or {}
    owner = os.environ.get("ASTOCK_GITEE_OWNER") or local.get("owner")
    repo = os.environ.get("ASTOCK_GITEE_REPO") or local.get("repo")
    token = os.environ.get("ASTOCK_GITEE_TOKEN") or local.get("token")
    configured = bool(owner and repo and token)
    return {"owner": owner, "repo": repo, "token": token, "configured": configured}


def gitee_remote_url(cfg: dict) -> str:
    """拼带令牌的推送 URL；仅用于一次性 ``git push <url>``，不写持久 config、不进日志。"""
    return f"https://{cfg['token']}@gitee.com/{cfg['owner']}/{cfg['repo']}.git"


def _git_pack_bytes(root: Path) -> int | None:
    """``git count-objects -v`` 的 size-pack（字节）；取不到返回 None，不许当成 0。"""
    proc = _run_git(["count-objects", "-v"], root, timeout=15)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("size-pack:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return 0


def _largest_tracked_file(root: Path) -> tuple[str | None, int | None]:
    """HEAD 树里最大的受跟踪文件：返回 (path, bytes)；取不到返回 (None, None)。"""
    proc = _run_git(["ls-tree", "-r", "-l", "HEAD"], root, timeout=15)
    if proc.returncode != 0:
        return None, None
    biggest_path, biggest_size = None, None
    for line in proc.stdout.splitlines():
        meta, _, path = line.partition("\t")
        cols = meta.split()
        if len(cols) < 4:
            continue
        size_str = cols[3]
        if size_str == "-":
            continue
        try:
            size = int(size_str)
        except ValueError:
            continue
        if biggest_size is None or size > biggest_size:
            biggest_path, biggest_size = path, size
    return biggest_path, biggest_size


def gitee_quota_gate(root: Path, *, pack_bytes: int | None = None,
                     largest: tuple[str | None, int | None] | None = None) -> dict:
    """Gitee 配额预检：pack < 400 MB、最大单文件 < 50 MB。

    ``pack_bytes`` / ``largest`` 可注入便于单测；缺省时现场跑 git 量。超限原因逐条列出，
    不硬推。
    """
    if pack_bytes is None:
        pack_bytes = _git_pack_bytes(root)
    if largest is None:
        largest = _largest_tracked_file(root)
    largest_path, largest_size = largest

    reasons: list[str] = []
    pack_mb = round(pack_bytes / 1024 / 1024, 1) if pack_bytes is not None else None
    largest_mb = round(largest_size / 1024 / 1024, 1) if largest_size is not None else None

    if pack_bytes is None:
        reasons.append("无法读取 .git pack 体积（count-objects 失败），按保守口径拒绝")
    elif pack_bytes >= GITEE_PACK_LIMIT_BYTES:
        reasons.append(f"GITEE_QUOTA_REJECTED: .git pack {pack_mb} MB ≥ 400 MB 余量线"
                       f"（仓库上限 500 MB）")
    if largest_size is not None and largest_size >= GITEE_FILE_LIMIT_BYTES:
        reasons.append(f"GITEE_QUOTA_REJECTED: 单文件 {largest_path} {largest_mb} MB ≥ 50 MB 上限")

    return {"ok": not reasons, "pack_mb": pack_mb, "max_file_mb": largest_mb,
            "max_file": largest_path, "reasons": reasons,
            "guidance": GITEE_QUOTA_GUIDANCE if reasons else ""}


# --------------------------------------------------------------------------- 三条判据
def check_c1(root: Path) -> dict:
    """C1 提交历史同步：领先数 / 落后数；领先时核对 backup/* 远端分支等效达标。

    只认 GitHub ``origin/main``；Gitee 是第二副本，不参与 C1 判定。
    """
    proc = _run_git(
        ["rev-list", "--left-right", "--count", f"HEAD...{REMOTE}/{MAIN}"],
        root, timeout=15)
    if proc.returncode != 0:
        return {"status": "unknown", "ahead": None, "behind": None, "via": None,
                "note": _squash(proc.stderr or proc.stdout) or "rev-list 失败"}
    parts = proc.stdout.split()
    ahead = int(parts[0])
    behind = int(parts[1]) if len(parts) > 1 else 0

    if ahead == 0 and behind == 0:
        return {"status": "pass", "ahead": ahead, "behind": behind, "via": None,
                "note": "本地领先数为 0"}
    if ahead == 0:
        return {"status": "behind", "ahead": ahead, "behind": behind, "via": None,
                "note": f"远端有 {behind} 个本地没有的提交，需 fetch 对齐"}

    head = _head_sha(root)
    backup_ref = _candidate_backup_ref(root, head)
    if backup_ref is not None:
        return {"status": "pass", "ahead": ahead, "behind": behind,
                "via": "backup_branch", "backup_ref": backup_ref,
                "note": f"远端 {backup_ref} == 本地 HEAD，等效达标"}

    status = "diverged" if behind > 0 else "drift"
    return {"status": status, "ahead": ahead, "behind": behind, "via": None,
            "note": f"本地领先 {ahead} 个提交未上云" + (f"，远端另有 {behind} 个本地没有" if behind else "")}


def _candidate_backup_ref(root: Path, head_sha: str | None) -> str | None:
    """先复用 state 里记的最近 backup 分支（只回读这一条，不枚举全部）；state 过期再枚举。"""
    if not head_sha:
        return None
    state = _read_state(root)
    last = state.get("last_backup") or {}
    candidate = last.get("branch") if last.get("sha") == head_sha else None
    if candidate:
        if _ls_remote_ref(root, candidate) == head_sha:
            return candidate
        return None
    return _backup_ref_matches_head(root, head_sha)


def _backup_ref_matches_head(root: Path, head_sha: str | None) -> str | None:
    """ls-remote 找 ``backup/*`` 远端分支；ref 指向的 sha == 本地 HEAD 即等效达标。

    ls-remote 走网络：取不到远端列表时返回 None，不臆造一条备份分支。
    """
    if not head_sha:
        return None
    proc = _run_git(["ls-remote", "--heads", REMOTE], root, timeout=15)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        cols = line.split()
        if len(cols) < 2:
            continue
        sha, ref = cols[0], cols[1]
        if ref.startswith("refs/heads/backup/") and sha == head_sha:
            return ref
    return None


def check_c2(root: Path) -> dict:
    """C2 工作树净空：porcelain 行计数（未跟踪 ?? + 未提交；ignored 项不出现在 porcelain）。"""
    proc = _run_git(["status", "--porcelain"], root, timeout=15)
    if proc.returncode != 0:
        return {"status": "unknown", "dirty": None, "untracked": None,
                "uncommitted": None, "note": _squash(proc.stderr or proc.stdout)}
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    untracked = sum(1 for ln in lines if ln.startswith("??"))
    return {
        "status": "pass" if not lines else "dirty",
        "dirty": len(lines),
        "untracked": untracked,
        "uncommitted": len(lines) - untracked,
        "note": "" if not lines else f"{untracked} 未跟踪 / {len(lines) - untracked} 未提交",
    }


def check_c3(root: Path, manifest_path: Path | None = None) -> dict:
    """C3 数据可寻址：读 manifest；缺失/损坏一律 UNKNOWN，绝不冒充 PASS。"""
    mp = Path(manifest_path) if manifest_path else MANIFEST
    if not mp.exists():
        return {"status": "unknown", "manifest": str(mp), "irreplaceable": None,
                "unaddressed": None,
                "reason": f"manifest 不存在：{mp.name}（由 ops/data_guard.py scan 生成）；"
                          "C3 无法核验，按 UNKNOWN 处理，绝不视为 PASS"}
    try:
        data = json.loads(mp.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "unknown", "manifest": str(mp), "irreplaceable": None,
                "unaddressed": None, "reason": f"manifest 解析失败：{type(exc).__name__}: {_squash(str(exc))}"}

    entries = data if isinstance(data, list) else data.get("entries") or data.get("files") or []
    if not isinstance(entries, list):
        entries = []
    irreplaceable = [e for e in entries if isinstance(e, dict) and e.get("irreplaceable")]
    unaddressed = [e for e in irreplaceable if not e.get("backup_ref")]
    if unaddressed:
        return {"status": "unbacked", "manifest": str(mp),
                "irreplaceable": len(irreplaceable), "unaddressed": len(unaddressed),
                "reason": f"{len(unaddressed)} 条 irreplaceable=true 记录没有 backup_ref 云端归档地址"}
    return {"status": "pass", "manifest": str(mp),
            "irreplaceable": len(irreplaceable), "unaddressed": 0,
            "reason": "manifest 可寻址" if irreplaceable else "manifest 无 irreplaceable 条目"}


def evaluate(root: Path, manifest_path: Path | None = None) -> dict:
    """汇总三判据并定分级结论。"""
    c1 = check_c1(root)
    c2 = check_c2(root)
    c3 = check_c3(root, manifest_path)

    if c3["status"] == "unbacked":
        verdict = VERDICT_UNBACKED
    elif c1["status"] == "unknown" or c3["status"] == "unknown":
        verdict = VERDICT_UNKNOWN
    elif c1["status"] == "behind":
        verdict = VERDICT_BEHIND
    elif c1["status"] in ("drift", "diverged") or c2["status"] == "dirty":
        verdict = VERDICT_DRIFT
    else:
        verdict = VERDICT_SYNC_OK

    return {"verdict": verdict, "c1": c1, "c2": c2, "c3": c3, "checked_at": _now()}


def exit_code_for(verdict: str, *, urgent: bool = False, reason: str | None = None) -> int:
    """0 全部达标 / 1 可自愈漂移 / 2 需人工介入。"""
    if verdict == VERDICT_SYNC_OK and not urgent:
        return 0
    if verdict in (VERDICT_UNBACKED, VERDICT_UNKNOWN) or urgent:
        return 2
    if reason in MANUAL_REASONS:
        return 2
    return 1


# --------------------------------------------------------------------------- push 与 outbox
def _classify_failure(text: str, *, gitee: bool = False) -> str:
    """把 git 失败输出归入分类；未识别按 NETWORK_DOWN 兜底。

    ``non-fast-forward`` / ``fetch first`` / 远端含本地没有的提交单独归
    ``REJECTED_DIVERGED``：这是分支状态问题，不是网络问题，retry 无意义。
    """
    low = (text or "").lower()
    auth_reason = REASON_GITEE_AUTH if gitee else REASON_AUTH
    if any(k in low for k in ("401", "403", "authentication failed", "permission denied",
                              "could not read username", "invalid credential",
                              "bad credentials", "token", "密码", "凭据")):
        return auth_reason
    if any(k in low for k in ("protected", "branch protection", "required status",
                              "review required", "release branch")):
        return REASON_PROTECTED
    if any(k in low for k in ("non-fast-forward", "fetch first", "remote contains work",
                              "remote has work", "divergent",
                              "updates were rejected because the remote")):
        return REASON_REJECTED_DIVERGED
    if any(k in low for k in ("failed to push some refs", "rejected",
                              "update was rejected")):
        return REASON_REJECTED
    return REASON_NETWORK_DOWN


def _proxy_alive(timeout: float = 1.0) -> bool:
    """7890 端口是否在监听；FlClash 默认不起，代理兜底只在端口真活着时才试。"""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", 7890), timeout=timeout):
            return True
    except OSError:
        return False


def _attempt_github(root: Path, refspec: str, timeout: float = PUSH_TIMEOUT_S) -> dict:
    """GitHub：直连一次；直连失败且 7890 真在监听时，再一次性走代理一次。

    ``refspec`` 由调用方拼好。代理端口没起就不做第二次死循环尝试，直接记直连失败。
    """
    attempts: list[dict] = []

    direct = _run_git(["push", REMOTE, refspec], root, proxy=None,
                      timeout=timeout, env=_clean_direct_env())
    attempts.append({"via": "direct", "rc": direct.returncode,
                     "output": _squash(direct.stderr or direct.stdout)})
    if direct.returncode == 0:
        return {"ok": True, "attempts": attempts, "last_text": "", "last_rc": 0}

    if not _proxy_alive():
        last_text = direct.stderr or direct.stdout
        return {"ok": False, "attempts": attempts, "last_text": last_text,
                "last_rc": direct.returncode, "proxy_skipped": "7890 未监听"}

    proxy = _run_git(["push", REMOTE, refspec], root, proxy=PROXY_URL,
                     timeout=timeout, env=_proxy_env())
    attempts.append({"via": "proxy", "rc": proxy.returncode,
                     "output": _squash(proxy.stderr or proxy.stdout)})
    last_text = proxy.stderr or proxy.stdout or direct.stderr or direct.stdout
    return {"ok": False, "attempts": attempts, "last_text": last_text,
            "last_rc": proxy.returncode or direct.returncode}


def _attempt_gitee(root: Path, branch: str, cfg: dict,
                   timeout: float = PUSH_TIMEOUT_S) -> dict:
    """Gitee：先过配额闸门，再一次性推到带令牌的 URL（不写持久 config）。"""
    gate = gitee_quota_gate(root)
    if not gate["ok"]:
        return {"ok": False, "gate": gate, "reason": REASON_GITEE_QUOTA,
                "last_text": "；".join(gate["reasons"]), "attempts": []}

    url = gitee_remote_url(cfg)
    refspec = f"HEAD:{branch}"
    masked_url = f"https://{_mask_secret(cfg['token'])}@gitee.com/{cfg['owner']}/{cfg['repo']}.git"
    attempts: list[dict] = []

    direct = _run_git(["push", url, refspec], root, proxy=None,
                      timeout=timeout, env=_clean_direct_env())
    attempts.append({"via": "direct", "rc": direct.returncode, "output": _squash(
        _mask_text(direct.stderr or direct.stdout, cfg["token"]))})
    if direct.returncode == 0:
        return {"ok": True, "attempts": attempts, "last_text": "", "last_rc": 0}

    if not _proxy_alive():
        last_raw = direct.stderr or direct.stdout
        return {"ok": False, "attempts": attempts, "last_text": _mask_text(last_raw, cfg["token"]),
                "last_rc": direct.returncode, "remote_url": masked_url}

    proxy = _run_git(["push", url, refspec], root, proxy=PROXY_URL,
                     timeout=timeout, env=_proxy_env())
    attempts.append({"via": "proxy", "rc": proxy.returncode, "output": _squash(
        _mask_text(proxy.stderr or proxy.stdout, cfg["token"]))})
    last_raw = proxy.stderr or proxy.stdout or direct.stderr or direct.stdout
    last_text = _mask_text(last_raw, cfg["token"])
    return {"ok": False, "attempts": attempts, "last_text": last_text,
            "last_rc": proxy.returncode or direct.returncode, "remote_url": masked_url}


def _outbox_dir(root: Path) -> Path:
    return root / "data" / "outbox" / "push"


def _outbox_records(root: Path) -> list[Path]:
    od = _outbox_dir(root)
    if not od.exists():
        return []
    return sorted(od.glob("*.json"))


def _write_outbox(root: Path, rec: dict) -> Path:
    od = _outbox_dir(root)
    od.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    short = (rec.get("sha") or "0" * 8)[:8]
    remote = rec.get("remote") or "github"
    path = od / f"{ts}_{short}_{remote}.json"
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _clear_outbox(root: Path, sha: str, remote: str) -> list[Path]:
    """推送成功后清掉同一 sha+remote 的 outbox 记录（目标分支可能从 main 换成 backup）。"""
    cleared: list[Path] = []
    for f in _outbox_records(root):
        try:
            rec = json.loads(f.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError):
            continue
        if rec.get("sha") == sha and rec.get("remote") == remote:
            f.unlink()
            cleared.append(f)
    return cleared


def do_push(root: Path, remote: str = "github", *, to_main: bool = False) -> dict:
    """执行一次推送；失败落 outbox，成功清账。

    - ``remote`` ∈ github / gitee。
    - GitHub 默认推 **backup 分支**（``HEAD:refs/heads/backup/<时间>-<短sha>``）；
      ``to_main=True`` 仅在 C1 ``behind==0``（不再分叉）时放行，分叉期直接拒，
      不 pull/merge/rebase/强推（§13.1 第 4 条）。
    - 成功后 ``ls-remote`` 回读校验远端 ref == 本地 HEAD，并把分支名写进 state 供 check 复用。
    """
    local_branch = _branch(root)
    sha = _head_sha(root) or "?"
    target = local_branch

    if remote == "gitee":
        cfg = gitee_config(root)
        if not cfg["configured"]:
            reason = REASON_GITEE_AUTH
            detail = "Gitee 凭据缺失：需在 ops/paths.local.json 的 gitee 段或环境变量 " \
                     "ASTOCK_GITEE_OWNER/ASTOCK_GITEE_REPO/ASTOCK_GITEE_TOKEN 配齐"
            rec = {"remote": remote, "branch": target, "sha": sha, "reason": reason,
                   "needs_human": True, "retry_count": 0, "last_try": _now(),
                   "created_at": _now(), "detail": detail, "attempts": []}
            path = _write_outbox(root, rec)
            return {"ok": False, "remote": remote, "branch": target, "sha": sha[:8],
                    "reason": reason, "outbox": str(path), "retry_count": 0,
                    "detail": detail}
        attempt = _attempt_gitee(root, target, cfg)
    else:
        if to_main:
            c1 = check_c1(root)
            behind = c1.get("behind")
            if behind:
                reason = REASON_REJECTED_DIVERGED
                detail = (f"分叉期禁推 main（behind={behind}，ahead={c1.get('ahead')}），"
                          "见 §13.1 第 4 条；应推 backup 分支")
                rec = {"remote": remote, "branch": MAIN, "sha": sha, "reason": reason,
                       "needs_human": True, "retry_count": 0, "last_try": _now(),
                       "created_at": _now(), "detail": detail,
                       "guidance": DIVERGED_GUIDANCE, "attempts": []}
                path = _write_outbox(root, rec)
                return {"ok": False, "remote": remote, "branch": MAIN, "sha": sha[:8],
                        "reason": reason, "needs_human": True, "outbox": str(path),
                        "retry_count": 0, "detail": detail, "guidance": DIVERGED_GUIDANCE}
            target = MAIN
            refspec = f"HEAD:{MAIN}"
        else:
            target = _backup_branch_name(sha)
            refspec = f"HEAD:refs/heads/{target}"
        attempt = _attempt_github(root, refspec)

    if attempt["ok"]:
        verified: bool | None = None
        if remote == "github":
            verified = _ls_remote_ref(root, target) == sha
            if verified:
                _write_state(root, {"last_backup": {
                    "branch": target, "sha": sha, "pushed_at": _now(), "verified": True}})
        cleared = _clear_outbox(root, sha, remote)
        return {"ok": True, "remote": remote, "branch": target, "sha": sha[:8],
                "reason": None, "verified": verified,
                "cleared": [f.name for f in cleared]}

    reason = attempt.get("reason") or _classify_failure(
        attempt["last_text"], gitee=(remote == "gitee"))
    needs_human = reason in MANUAL_REASONS
    guidance = ""
    if reason == REASON_GITEE_QUOTA:
        guidance = attempt.get("gate", {}).get("guidance", GITEE_QUOTA_GUIDANCE)
    elif reason == REASON_REJECTED_DIVERGED:
        guidance = DIVERGED_GUIDANCE
    rec = {
        "remote": remote,
        "branch": target,
        "sha": sha,
        "reason": reason,
        "needs_human": needs_human,
        "retry_count": 0,
        "last_try": _now(),
        "created_at": _now(),
        "detail": attempt["last_text"][:500],
        "guidance": guidance,
        "attempts": attempt["attempts"],
    }
    path = _write_outbox(root, rec)
    return {"ok": False, "remote": remote, "branch": target, "sha": sha[:8],
            "reason": reason, "needs_human": needs_human,
            "outbox": str(path), "retry_count": 0,
            "detail": attempt["last_text"][:300], "guidance": guidance}


def _refspec_for(branch: str) -> str:
    """按记录的目标分支拼 refspec：backup/* 走全限定 refs/heads/，其余按普通分支。"""
    if branch.startswith("backup/"):
        return f"HEAD:refs/heads/{branch}"
    return f"HEAD:{branch}"


def do_retry(root: Path) -> dict:
    """扫 outbox 逐条重试；retry_count/last_try 递增；超 24h 标 urgent 并要求升级用户。

    ``GITEE_QUOTA`` / ``GITEE_AUTH`` 直接跳过：配额与凭据问题重试不会自愈，标
    ``needs_human=true`` 并给出处置说明，不做无意义重试。
    """
    results: list[dict] = []
    cleared = failed = skipped = urgent_count = 0

    for f in _outbox_records(root):
        try:
            rec = json.loads(f.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError) as exc:
            results.append({"file": f.name, "ok": False, "reason": "UNKNOWN",
                            "note": f"记录损坏：{type(exc).__name__}"})
            failed += 1
            continue

        branch = rec.get("branch") or _branch(root)
        remote = rec.get("remote") or "github"
        reason = rec.get("reason")

        # 旧记录里被粗分为 REJECTED 的分叉拒绝，按新口径回迁为 REJECTED_DIVERGED
        if reason == REASON_REJECTED and _classify_failure(
                rec.get("detail", ""), gitee=(remote == "gitee")) == REASON_REJECTED_DIVERGED:
            rec["reason"] = REASON_REJECTED_DIVERGED
            reason = REASON_REJECTED_DIVERGED
            rec["needs_human"] = True
            rec["guidance"] = DIVERGED_GUIDANCE

        if reason in SKIP_RETRY_REASONS:
            rec["needs_human"] = True
            if reason == REASON_GITEE_QUOTA:
                rec["guidance"] = rec.get("guidance") or GITEE_QUOTA_GUIDANCE
            f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            skipped += 1
            note = rec.get("guidance") or "凭据/配额/分叉问题需人工处理，不自动重试"
            results.append({"file": f.name, "ok": False, "skipped": True, "remote": remote,
                            "branch": branch, "sha": (rec.get("sha") or "?")[:8],
                            "reason": reason, "needs_human": True, "note": note})
            continue

        if remote == "gitee":
            cfg = gitee_config(root)
            if not cfg["configured"]:
                rec["reason"] = REASON_GITEE_AUTH
                rec["needs_human"] = True
                rec["last_try"] = _now()
                f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                skipped += 1
                results.append({"file": f.name, "ok": False, "skipped": True, "remote": remote,
                                "branch": branch, "sha": (rec.get("sha") or "?")[:8],
                                "reason": REASON_GITEE_AUTH, "needs_human": True,
                                "note": "Gitee 凭据仍缺失，需人工配齐令牌"})
                continue
            attempt = _attempt_gitee(root, branch, cfg)
        else:
            attempt = _attempt_github(root, _refspec_for(branch))

        if attempt["ok"]:
            f.unlink()
            cleared += 1
            results.append({"file": f.name, "ok": True, "remote": remote, "branch": branch,
                            "sha": (rec.get("sha") or "?")[:8]})
            continue

        reason = attempt.get("reason") or _classify_failure(
            attempt["last_text"], gitee=(remote == "gitee"))
        rec["reason"] = reason
        rec["retry_count"] = int(rec.get("retry_count", 0)) + 1
        rec["last_try"] = _now()
        rec["detail"] = attempt["last_text"][:500]
        rec["attempts"] = attempt["attempts"]
        rec["needs_human"] = reason in MANUAL_REASONS

        created_raw = rec.get("created_at") or rec.get("last_try")
        age_h: float | None = None
        urgent = False
        if created_raw:
            try:
                age = datetime.now() - datetime.fromisoformat(created_raw)
                age_h = age.total_seconds() / 3600
                urgent = age > timedelta(hours=URGENT_HOURS)
            except ValueError:
                urgent = False
        rec["urgent"] = urgent
        if urgent:
            urgent_count += 1
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        failed += 1
        results.append({"file": f.name, "ok": False, "remote": remote, "branch": branch,
                        "sha": (rec.get("sha") or "?")[:8], "reason": reason,
                        "retry_count": rec["retry_count"], "urgent": urgent,
                        "needs_human": rec["needs_human"],
                        "age_h": round(age_h, 1) if age_h is not None else None})

    urgent = urgent_count > 0
    return {"entries": len(results), "cleared": cleared, "failed": failed,
            "skipped": skipped, "urgent": urgent, "urgent_count": urgent_count,
            "results": results}


# --------------------------------------------------------------------------- 输出
def _format_check(report: dict) -> str:
    c1, c2, c3 = report["c1"], report["c2"], report["c3"]
    lines = [f"[sync_guard] verdict={report['verdict']}  checked_at={report['checked_at']}"]
    c1_via = c1.get("via") or "-"
    lines.append(
        f"C1 提交历史同步: status={c1['status']} ahead={c1['ahead']} behind={c1['behind']} via={c1_via}"
        + (f"（{c1['note']}）" if c1.get("note") else ""))
    lines.append(
        f"C2 工作树净空: status={c2['status']} dirty={c2.get('dirty')} "
        f"untracked={c2.get('untracked')} uncommitted={c2.get('uncommitted')}"
        + (f"（{c2['note']}）" if c2.get("note") else ""))
    lines.append(
        f"C3 数据可寻址: status={c3['status']} irreplaceable={c3.get('irreplaceable')} "
        f"unaddressed={c3.get('unaddressed')}")
    if c3.get("reason"):
        lines.append(f"  C3 说明: {c3['reason']}")
    return "\n".join(lines)


def _format_retry(summary: dict) -> str:
    lines = [f"[sync_guard retry] entries={summary['entries']} "
             f"cleared={summary['cleared']} failed={summary['failed']} "
             f"skipped={summary.get('skipped', 0)} urgent={summary['urgent_count']}"]
    for r in summary["results"]:
        if r["ok"]:
            lines.append(f"  OK  {r['file']} {r['sha']} 已推送并清账")
        elif r.get("skipped"):
            lines.append(f"  SKIP {r['file']} {r['sha']} reason={r.get('reason')} "
                         f"needs_human=True：{r.get('note')}")
        else:
            flag = " URGENT" if r.get("urgent") else ""
            lines.append(f"  FAIL {r['file']} {r['sha']} reason={r.get('reason')} "
                         f"retry_count={r.get('retry_count')} age_h={r.get('age_h')}{flag}")
    if summary["urgent"]:
        lines.append("URGENT: 存在超 24h 未成功的推送记录，必须升级给用户人工处理；"
                     "本脚本不改写台账 A 类记录，只记账与重试。")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="sync_guard",
        description="§13 云端同步闸门：check 三判据分级 / push 一次性推送并落 outbox / retry 重推 outbox。",
        epilog="退出码：0=全部达标(SYNC_OK)；1=有漂移但可自愈(DRIFT/BEHIND/NETWORK_DOWN)；"
               "2=需人工介入(UNBACKED/UNKNOWN/urgent/AUTH/PROTECTED/REJECTED/"
               "REJECTED_DIVERGED/GITEE_QUOTA/GITEE_AUTH)。")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="算 C1/C2/C3 三判据并输出分级结论")
    p_check.add_argument("--root", default=str(ROOT), help="仓库根（默认本仓库）")
    p_check.add_argument("--manifest", default=None, help="manifest 路径（默认 ops/data_manifest.json）")

    p_push = sub.add_parser("push", help="执行一次推送；失败按分类落 data/outbox/push/")
    p_push.add_argument("--root", default=str(ROOT), help="仓库根（默认本仓库）")
    p_push.add_argument("--remote", choices=("github", "gitee"), default="github",
                        help="推送通道：github=origin 主链；gitee=第二副本（默认 github）")
    p_push.add_argument("--to-main", action="store_true",
                        help="显式推 main；仅当 C1 behind==0（不再分叉）时放行，分叉期拒绝")

    p_retry = sub.add_parser("retry", help="扫 outbox 逐条重试；超 24h 标 urgent 并要求升级用户")
    p_retry.add_argument("--root", default=str(ROOT), help="仓库根（默认本仓库）")

    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    if args.cmd == "check":
        manifest = Path(args.manifest) if args.manifest else None
        report = evaluate(root, manifest)
        print(_format_check(report))
        return exit_code_for(report["verdict"])

    if args.cmd == "push":
        result = do_push(root, remote=args.remote, to_main=args.to_main)
        if result["ok"]:
            verified = "" if result.get("verified") is None else \
                f" ls-remote 回读={'一致' if result['verified'] else '不一致'}"
            print(f"[sync_guard push:{result['remote']}] OK {result['branch']} {result['sha']}"
                  f" 已推送{verified}"
                  + (f"；清账 {', '.join(result['cleared'])}" if result["cleared"] else ""))
            return 0
        print(f"[sync_guard push:{result['remote']}] FAIL {result['branch']} {result['sha']} "
              f"reason={result['reason']} outbox={result['outbox']}")
        if result.get("guidance"):
            print(f"  处置: {result['guidance']}")
        if result["detail"]:
            print(f"  输出: {result['detail']}")
        return exit_code_for(VERDICT_DRIFT, reason=result["reason"])

    if args.cmd == "retry":
        summary = do_retry(root)
        print(_format_retry(summary))
        return exit_code_for(VERDICT_DRIFT, urgent=summary["urgent"])

    return 2


if __name__ == "__main__":
    sys.exit(main())
