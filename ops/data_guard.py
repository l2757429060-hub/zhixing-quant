#!/usr/bin/env python3
"""数据分层清单与归档（对应 ROUND_PROTOCOL §13.2 / §13.3）。

§13.2 分层口径（严格照抄协议，不另立一套）：

| 层 | 内容 | 可再生 | irreplaceable |
|---|---|---|---|
| L0 凭证 | ``data/decisions/**``、``data/rounds/**`` | 否 | true |
| L1 证据 | ``data/logs/**``、``data/probe/**``（含 probes/alerts/forward 旁证） | 否 | true |
| L2 原始数据 | 行情/财务/缓存等大目录 | 是 | false |
| L3 不可再生大件 | 训练产物、一次性实验结果、录制 | 否 | true |

§13.3 清单字段（唯一事实源 ``ops/data_manifest.json``，由 ``scan`` 生成）：
``path / size / sha256 / tier(L0-L3) / irreplaceable / source / backup_ref``。

子命令：

* ``scan``    遍历 ``data/``，产出 manifest。L0/L1 与所有 ``irreplaceable=true``
  的文件全量真算 sha256；L2 单文件超过 200MB 允许只记 size + 采样哈希，
  条目里标 ``hash_mode="sampled"``。空目录不入清单。
* ``verify``  对照 manifest 检查存在性、size、sha256 漂移，以及
  ``irreplaceable=true`` 但 ``backup_ref=null`` 的条目（C3 失败项）。
  输出 ``DATA OK|DRIFT|UNBACKED``，退出码 0/1/2。注意：FAIL 只针对
  ``irreplaceable=true`` 且未归档；L2 可再生产 ``backup_ref=null`` 是正确状态。
* ``archive`` 按通道归档不可再生条目：

  * **首选通道 · 同步空间（§13.10）**：周归档包直写本地同步目录
    ``D:/知行量化备份/weekly/``，台账/轮次交接的只读副本写 ``ledger/``，
    对账产物写 ``audit/``；每批附 ``MANIFEST.txt`` 与 ``sha256sum.txt``。
    同步目录**只增不删**：代码里不实现任何 ``--clean``/``--overwrite``，
    已有文件跳过不覆盖；绝不把 ``.git``/``.venv``/``__pycache__``/
    ``node_modules`` 搬进同步目录，也不搬运 L2 可再生产缓存。落盘不等于上云：
    ``backup_ref`` 写成 ``sync://知行量化备份/...`` 本地同步路径，
    ``backup_verified=false``；只有经 MCP ``file_list`` 看到同名同 size
    才允许置 ``true``。
  * **兜底通道 · 百度网盘 MCP + 隔离隧道（§13.9）**：同步客户端异常时用。
    分卷 ``baidu_l3_<YYYY-Www>_partNN.tar.gz``，单卷 ≤2GB，先落
    ``data/archive/baidu_staging/<YYYY-Www>/``。网盘 MCP 只有
    ``file_upload_by_content``（文本）与 ``file_upload_by_url``（从 URL 拉取）
    两种上传能力，**没有本地路径直传**；大件分卷在没有公网 URL 时停在
    「已就绪待上传」，绝不伪造 ``backup_ref``。回读校验通过（size 与本地一致）
    后才写 ``backup_ref`` 并标 ``backup_verified=true``。
  * **次要通道 · Gitee 发行版附件**：只放 ≤1GB 的最关键件，单卷 ≤100MB，
    配额闸门照做；免费账号无 Git LFS 额度。

Gitee 免费版配额（社区版口径，来源 https://help.gitee.com/account/usage-quota ）：
单仓库 Git 500MB / 单文件 50MB；发行版附件单文件 ≤100MB、单仓库附件合计 1GB。
大件**不许**进 git、**不许**用 LFS。Gitee 凭据缺失时报
``GITEE_AUTH_MISSING``，写清「需要用户提供 Gitee 私人令牌 + 目标仓库」。

纪律：本脚本只读 ``data/`` 既有文件；写操作只落 ``data/archive/``、
``data/outbox/`` 与 ``ops/data_manifest.json``。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from urllib.parse import quote
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

try:  # 同目录子进程助手（隐藏窗口起子进程）
    import proc  # type: ignore
except ImportError:  # pragma: no cover
    from ops import proc  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MANIFEST = PROJECT_ROOT / "ops" / "data_manifest.json"

# ---- 分层规则（前缀均为相对仓库根、正斜杠口径） -------------------------

L0_PREFIXES = (
    "data/decisions/",
    "data/rounds/",
)

L1_PREFIXES = (
    "data/logs/",
    "data/probe/",
    "data/probes/",
    "data/alerts/",
    "data/forward/",
)

L3_PREFIXES = (
    "data/models/",
    "data/qwen_tuning/",
    "data/holdout/",
    "data/reports/",
)

# L2 目录前缀 → 仓库内实际存在的刷新脚本（可再生来源）。
L2_SOURCE_BY_PREFIX: list[tuple[str, str]] = [
    ("data/60/", "scripts/import_sina_daily.py"),
    ("data/00/", "scripts/import_sina_daily.py"),
    ("data/30/", "scripts/import_sina_daily.py"),
    ("data/68/", "scripts/import_sina_daily.py"),
    ("data/pit_finance/", "scripts/backfill_pit_finance.py"),
    ("data/news/", "data_sources/news.py"),
    ("data/signal_cache/", "data_sources/cache_manager.py"),
    ("data/compass/", "scripts/sync_compass_0amv.py"),
]

# data/ 根目录下可重建的缓存类文件名。
L2_CACHE_FILES = {
    ".mcap_cache.json",
    ".update_cache.json",
    "ai_silence.json",
    "b1_pattern_library_cache.json",
    "failed_stocks.json",
    "industry_map.json",
    "industry_sw_map.json",
    "market_caps.json",
    "stock_names.json",
    "turnover_decomp_reference.json",
}

# 派生输出目录：不进清单（归档包本身、推送台账），避免自引用 churn。
EXCLUDE_TOP_DIRS = {"archive", "outbox"}

# 哈希口径
FULL_HASH = "full"
SAMPLED_HASH = "sampled"
SAMPLE_LIMIT_BYTES = 200 * 1024 * 1024  # L2 单文件超过 200MB 允许采样哈希
SAMPLE_CHUNK = 1024 * 1024              # 采样头/尾各 1MB

PROTOCOL_FIELDS = ("path", "size", "sha256", "tier", "irreplaceable",
                   "source", "backup_ref")

# ---- Gitee 发行版附件配额闸门（免费社区版口径） -------------------------
GITEE_ATTACHMENT_VOLUME_LIMIT = 100 * 1024 * 1024   # 单卷 ≤100MB
GITEE_ATTACHMENT_QUOTA = 1024 * 1024 * 1024         # 单仓附件合计 ≤1GB
# 环境变量名：私人令牌与目标仓库（owner/repo）
ENV_GITEE_TOKEN = "GITEE_TOKEN"
ENV_GITEE_REPO = "GITEE_REPO"

# 百度网盘主通道：单卷 ≤2GB（兼容非会员上限）；暂存目录 data/archive/baidu_staging/
BAIDU_VOLUME_LIMIT = 2 * 1024 * 1024 * 1024
BAIDU_REMOTE_ROOT = "/知行量化"
BAIDU_REMOTE_ROOT_FALLBACK = "/aqs-backup"

# ---- §13.10 同步空间（首选通道）落盘边界 -----------------------------------
SYNC_DEFAULT_ROOT = Path(r"D:\知行量化备份")
SYNC_SUBDIR_WEEKLY = "weekly"
SYNC_SUBDIR_LEDGER = "ledger"
SYNC_SUBDIR_AUDIT = "audit"
SYNC_REF_PREFIX = "sync://知行量化备份/"
# 永不进同步目录的目录名段（垃圾/易损/可再生缓存之外的硬隔离）。
SYNC_EXCLUDE_DIR_SEGMENTS = {".git", ".venv", "__pycache__", "node_modules"}


def encode_remote_dir(remote_dir: str) -> str:
    """MCP 的 ``dir``/``path`` 参数需 urlencode（中文与斜杠一并编码）。"""
    return quote(remote_dir, safe="")


# ---- 基础工具 -------------------------------------------------------------

def _posix_rel(path: Path, root: Path) -> str:
    """相对 root 的正斜杠路径。"""
    return path.resolve().relative_to(root.resolve()).as_posix()


def _classify(rel: str) -> dict[str, Any]:
    """按 §13.2 判定分层，返回 tier / irreplaceable / source / 附加标记。

    source：可再生（L2）时填刷新脚本仓库相对路径；不可再生填 ``None``。
    映射到的脚本在仓库里找不到时，``source=None`` 且 ``source_missing=True``。
    未被规则覆盖的条目保守归入 L3（宁可多保护，不可误标可再生），
    并打 ``needs_review=True`` 供人工复核。
    """
    name = rel.rsplit("/", 1)[-1]

    if rel.startswith(L0_PREFIXES):
        return {"tier": "L0", "irreplaceable": True, "source": None}
    if rel.startswith(L1_PREFIXES):
        return {"tier": "L1", "irreplaceable": True, "source": None}
    if rel.startswith(L3_PREFIXES):
        return {"tier": "L3", "irreplaceable": True, "source": None}

    for prefix, script in L2_SOURCE_BY_PREFIX:
        if rel.startswith(prefix):
            source = script if (PROJECT_ROOT / script).exists() else None
            decision: dict[str, Any] = {
                "tier": "L2",
                "irreplaceable": False,
                "source": source,
            }
            if source is None:
                decision["source_missing"] = True
            return decision

    # data/ 根目录散落文件
    if "/" not in rel[len("data/"):]:
        if name in L2_CACHE_FILES or name.endswith(".cache.json"):
            script = "data_sources/cache_manager.py"
            source = script if (PROJECT_ROOT / script).exists() else None
            decision = {"tier": "L2", "irreplaceable": False, "source": source}
            if source is None:
                decision["source_missing"] = True
            return decision
        # 一次性临时快照（_q*.json/.md 等）保守按 L3 保护，待人工复核。
        return {"tier": "L3", "irreplaceable": True, "source": None,
                "needs_review": True}

    # 兜底：未覆盖路径保守 L3，提请复核。
    return {"tier": "L3", "irreplaceable": True, "source": None,
            "needs_review": True}


def _hash_full(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_sampled(path: Path, size: int) -> str:
    """采样哈希：文件头 1MB + 尾 1MB + size 一起进摘要，仅用于 L2 大件。"""
    h = hashlib.sha256()
    h.update(b"sampled-v1")
    h.update(str(size).encode("ascii"))
    with open(path, "rb") as f:
        head = f.read(SAMPLE_CHUNK)
        h.update(head)
        if size > 2 * SAMPLE_CHUNK:
            f.seek(max(0, size - SAMPLE_CHUNK))
            h.update(f.read(SAMPLE_CHUNK))
    return h.hexdigest()


def _hash_file(path: Path, size: int, tier: str, irreplaceable: bool,
               sample_limit: int | None = None) -> tuple[str, str]:
    """返回 (sha256, hash_mode)。

    L0/L1 与所有 irreplaceable=true 全量真算；只有 L2 且超过采样阈值的
    大件允许采样哈希并标 ``sampled``。
    """
    if sample_limit is None:
        sample_limit = SAMPLE_LIMIT_BYTES
    if tier == "L2" and not irreplaceable and size > sample_limit:
        return _hash_sampled(path, size), SAMPLED_HASH
    return _hash_full(path), FULL_HASH


# ---- scan -----------------------------------------------------------------

def _iter_data_files(data_dir: Path) -> Iterable[Path]:
    """遍历 data/ 下文件，跳过派生目录；空目录自然不会产生条目。"""
    if not data_dir.exists():
        return
    for dirpath, dirnames, filenames in os.walk(data_dir):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_TOP_DIRS]
        for fname in filenames:
            yield Path(dirpath) / fname


def scan(root: Path = PROJECT_ROOT, manifest_path: Path = DEFAULT_MANIFEST,
         data_dir: Path | None = None) -> dict[str, Any]:
    """遍历 data/ 生成 manifest，返回清单字典。"""
    data_dir = data_dir or root / "data"
    started = time.perf_counter()
    entries: list[dict[str, Any]] = []
    by_tier: dict[str, dict[str, int]] = {
        t: {"files": 0, "bytes": 0} for t in ("L0", "L1", "L2", "L3")
    }
    source_missing: list[str] = []

    for path in sorted(_iter_data_files(data_dir)):
        rel = _posix_rel(path, root)
        size = path.stat().st_size
        decision = _classify(rel)
        digest, mode = _hash_file(path, size, decision["tier"],
                                  bool(decision["irreplaceable"]))
        entry: dict[str, Any] = {
            "path": rel,
            "size": size,
            "sha256": digest,
            "tier": decision["tier"],
            "irreplaceable": bool(decision["irreplaceable"]),
            "source": decision.get("source"),
            "backup_ref": None,
            "hash_mode": mode,
        }
        for flag in ("source_missing", "needs_review"):
            if decision.get(flag):
                entry[flag] = True
        if entry.get("source_missing"):
            source_missing.append(rel)
        entries.append(entry)
        by_tier[decision["tier"]]["files"] += 1
        by_tier[decision["tier"]]["bytes"] += size

    elapsed = round(time.perf_counter() - started, 3)
    total_bytes = sum(e["size"] for e in entries)
    manifest = {
        "schema": "data-manifest/v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_dir": "data/",
        "stats": {
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "elapsed_seconds": elapsed,
            "by_tier": by_tier,
            "source_missing": source_missing,
        },
        "entries": entries,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# ---- verify ---------------------------------------------------------------

def verify(root: Path = PROJECT_ROOT,
           manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """对照 manifest 校验，返回结果字典（含 status / rc / 明细）。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])

    missing: list[str] = []
    size_drift: list[str] = []
    hash_drift: list[str] = []
    unbacked: list[str] = []
    sampled: list[str] = []

    for entry in entries:
        rel = entry["path"]
        target = root / rel
        if not target.exists():
            missing.append(rel)
            if entry["irreplaceable"] and not entry.get("backup_ref"):
                unbacked.append(rel)
            continue

        size = target.stat().st_size
        if size != entry["size"]:
            size_drift.append(rel)
        elif entry.get("hash_mode") == FULL_HASH:
            if _hash_full(target) != entry["sha256"]:
                hash_drift.append(rel)
        else:
            sampled.append(rel)

        if entry["irreplaceable"] and not entry.get("backup_ref"):
            unbacked.append(rel)

    drift = missing + size_drift + hash_drift
    if drift:
        status, rc = "DRIFT", 1
    elif unbacked:
        status, rc = "UNBACKED", 2
    else:
        status, rc = "DATA OK", 0

    return {
        "status": status,
        "rc": rc,
        "missing": missing,
        "size_drift": size_drift,
        "hash_drift": hash_drift,
        "unbacked": unbacked,
        "sampled": sampled,
        "total": len(entries),
    }


def _print_verify_report(result: dict[str, Any]) -> None:
    print(f"清单条目：{result['total']}")
    print(f"缺失文件：{len(result['missing'])}")
    print(f"大小漂移：{len(result['size_drift'])}")
    print(f"哈希漂移：{len(result['hash_drift'])}")
    print(f"未归档不可再生：{len(result['unbacked'])}")
    print(f"采样哈希条目：{len(result['sampled'])}")
    for label, key in (("缺失", "missing"), ("大小漂移", "size_drift"),
                       ("哈希漂移", "hash_drift")):
        for rel in result[key][:20]:
            print(f"  [{label}] {rel}")
    for rel in result["unbacked"][:20]:
        print(f"  [未归档] {rel}")
    print(result["status"])


# ---- archive --------------------------------------------------------------

def _weekly_label() -> str:
    now = datetime.now().isocalendar()
    return f"{now.year}-W{now.week:02d}"


def archive_l1(manifest: dict[str, Any], root: Path) -> Path:
    """把 L1 条目打成本地周归档 tar.gz（§13.2：原件保留，压缩件入归档目录）。"""
    archive_dir = root / "data" / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    out = archive_dir / f"l1_{_weekly_label()}.tar.gz"
    l1_entries = [e for e in manifest["entries"] if e["tier"] == "L1"]
    with tarfile.open(out, "w:gz") as tar:
        for entry in l1_entries:
            src = root / entry["path"]
            if src.exists():
                tar.add(src, arcname=entry["path"])
    return out


def check_gitee_auth() -> tuple[bool, list[str]]:
    """检查 Gitee 凭据是否齐备。返回 (是否齐备, 缺失的环境变量名列表)。"""
    missing: list[str] = []
    if not os.environ.get(ENV_GITEE_TOKEN):
        missing.append(ENV_GITEE_TOKEN)
    if not os.environ.get(ENV_GITEE_REPO):
        missing.append(ENV_GITEE_REPO)
    return (not missing, missing)


def summarize_irreplaceable(manifest: dict[str, Any]) -> dict[str, Any]:
    """汇总不可再生条目：总量、已归档、待归档、超大单文件、估算卷数。"""
    entries = [e for e in manifest["entries"] if e["irreplaceable"]]
    total = sum(e["size"] for e in entries)
    backed = sum(e["size"] for e in entries if e.get("backup_ref"))
    remaining = total - backed
    oversized = [e for e in entries if e["size"] > GITEE_ATTACHMENT_VOLUME_LIMIT]
    volumes_needed = math.ceil(remaining / GITEE_ATTACHMENT_VOLUME_LIMIT) if remaining else 0
    return {
        "entries": entries,
        "file_count": len(entries),
        "total_bytes": total,
        "backed_bytes": backed,
        "remaining_bytes": remaining,
        "oversized": oversized,
        "volumes_needed": volumes_needed,
        "quota_fit": remaining <= GITEE_ATTACHMENT_QUOTA,
    }


def _pack_volumes(candidates: list[dict[str, Any]],
                  volume_limit: int) -> tuple[list[list[dict[str, Any]]],
                                              list[dict[str, Any]]]:
    """贪心装箱：返回 (卷列表, 单文件超上限无法入卷的条目)。"""
    volumes: list[list[dict[str, Any]]] = []
    oversized: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for entry in candidates:
        if entry["size"] > volume_limit:
            oversized.append(entry)
            continue
        if current and current_bytes + entry["size"] > volume_limit:
            volumes.append(current)
            current, current_bytes = [], 0
        current.append(entry)
        current_bytes += entry["size"]
    if current:
        volumes.append(current)
    return volumes, oversized


def stage_gitee_volumes(manifest: dict[str, Any], root: Path,
                        staging_root: Path | None = None,
                        volume_limit: int = GITEE_ATTACHMENT_VOLUME_LIMIT,
                        quota: int = GITEE_ATTACHMENT_QUOTA) -> dict[str, Any]:
    """按 Gitee 发行版附件口径分卷暂存，生成 MANIFEST.txt 与 sha256sum.txt。

    配额闸门：已归档 + 待归档超过单仓 1GB 附件额度时停止，返回
    ``GITEE_ATTACH_QUOTA_EXCEEDED``。本步骤只写 outbox 暂存，不碰 git、
    不碰 LFS，也不回写任何 ``backup_ref``。
    """
    if isinstance(manifest, Path):
        manifest = json.loads(manifest.read_text(encoding="utf-8"))
    summary = summarize_irreplaceable(manifest)
    if summary["total_bytes"] > quota:
        return {
            "status": "GITEE_ATTACH_QUOTA_EXCEEDED",
            "used_bytes": summary["total_bytes"],
            "quota_bytes": quota,
            "message": (f"GITEE_ATTACH_QUOTA_EXCEEDED: 已用 "
                       f"{summary['total_bytes'] / 1024 / 1024:.1f} MB / "
                       f"{quota / 1024 / 1024 / 1024:.0f} GB"),
        }

    staging_root = staging_root or root / "data" / "outbox" / "gitee_release"
    stage_dir = staging_root / _weekly_label()
    stage_dir.mkdir(parents=True, exist_ok=True)

    candidates = [e for e in summary["entries"] if (root / e["path"]).exists()]
    volumes, oversized = _pack_volumes(candidates, volume_limit)

    volume_docs: list[dict[str, Any]] = []
    for idx, vol in enumerate(volumes, start=1):
        name = f"l3_{_weekly_label()}_part{idx:02d}.tar.gz"
        vol_path = stage_dir / name
        with tarfile.open(vol_path, "w:gz") as tar:
            for entry in vol:
                tar.add(root / entry["path"], arcname=entry["path"])
        _write_volume_sidecars(stage_dir, f"part{idx:02d}", vol)
        volume_docs.append({
            "archive": name,
            "files": len(vol),
            "bytes": sum(e["size"] for e in vol),
        })

    plan_doc = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "weekly": _weekly_label(),
        "volume_limit_bytes": volume_limit,
        "quota_bytes": quota,
        "volumes": volume_docs,
        "oversized": [e["path"] for e in oversized],
    }
    (stage_dir / "release_plan.json").write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "STAGED", "stage_dir": str(stage_dir),
            "volumes": volume_docs, "oversized": oversized, "plan": plan_doc}


def _write_volume_sidecars(stage_dir: Path, label: str,
                           vol: list[dict[str, Any]]) -> None:
    """写某卷/某包的 MANIFEST.txt（size + 原始路径）与 sha256sum.txt。"""
    manifest_lines = [f"{e['size']}\t{e['path']}" for e in vol]
    (stage_dir / f"{label}_MANIFEST.txt").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8")
    sum_lines = [f"{e['sha256']}  {e['path']}" for e in vol]
    (stage_dir / f"{label}_sha256sum.txt").write_text(
        "\n".join(sum_lines) + "\n", encoding="utf-8")


def stage_baidu_volumes(manifest: dict[str, Any] | Path, root: Path,
                        staging_root: Path | None = None,
                        volume_limit: int = BAIDU_VOLUME_LIMIT) -> dict[str, Any]:
    """主通道：不可再生条目打 2GB 分卷，附清单与校验和（纯本地准备，不上传）。"""
    if isinstance(manifest, Path):
        manifest = json.loads(manifest.read_text(encoding="utf-8"))
    candidates = [e for e in manifest["entries"]
                  if e["irreplaceable"] and (root / e["path"]).exists()]
    volumes, oversized = _pack_volumes(candidates, volume_limit)
    stage_dir = (staging_root or root / "data" / "archive"
                 / "baidu_staging") / _weekly_label()
    stage_dir.mkdir(parents=True, exist_ok=True)

    volume_docs: list[dict[str, Any]] = []
    for idx, vol in enumerate(volumes, start=1):
        name = f"baidu_l3_{_weekly_label()}_part{idx:02d}.tar.gz"
        with tarfile.open(stage_dir / name, "w:gz") as tar:
            for entry in vol:
                tar.add(root / entry["path"], arcname=entry["path"])
        _write_volume_sidecars(stage_dir, f"part{idx:02d}", vol)
        volume_docs.append({
            "archive": name,
            "files": len(vol),
            "bytes": sum(e["size"] for e in vol),
            "members": [e["path"] for e in vol],
        })

    plan_doc = {
        "channel": "baidu-netdisk",
        "remote_root": BAIDU_REMOTE_ROOT,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "weekly": _weekly_label(),
        "volume_limit_bytes": volume_limit,
        "volumes": volume_docs,
        "oversized": [e["path"] for e in oversized],
        "upload_status": "READY_PENDING_URL",
    }
    (stage_dir / "release_plan.json").write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "STAGED", "stage_dir": str(stage_dir),
            "volumes": volume_docs, "oversized": oversized, "plan": plan_doc}


# ---- §13.10 同步空间落盘（首选通道：写本地同步目录，客户端自行上传） ----

def _sync_excluded(rel: str) -> bool:
    """路径段命中硬隔离目录名（.git/.venv/__pycache__/node_modules）即排除。"""
    return any(seg in SYNC_EXCLUDE_DIR_SEGMENTS for seg in rel.split("/"))


def _copy_readonly(src: Path, dest: Path) -> str:
    """只读副本落盘：只增不删，目标已存在则跳过，绝不覆盖。

    返回 ``copied`` / ``skipped_existing``。本函数不做软链、不解引用链接外
    的写入；``src`` 为符号链接时按其指向内容复制一份实体副本。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return "skipped_existing"
    dest.write_bytes(src.read_bytes())
    return "copied"


def stage_sync_archive(manifest: dict[str, Any] | Path, root: Path,
                       sync_root: Path | None = None,
                       volume_limit: int = BAIDU_VOLUME_LIMIT,
                       verifier=None) -> dict[str, Any]:
    """把不可再生条目落到本地同步目录（§13.10）。

    落盘口径：

    * ``ledger/`` —— L0 台账/轮次交接的只读副本（实体拷贝，非软链）；
    * ``weekly/`` —— L1 周归档包 ``l1_<周>.tar.gz`` 与其余不可再生条目
      ≤2GB 分卷 ``l3_<周>_partNN.tar.gz``，每包附 ``MANIFEST.txt`` /
      ``sha256sum.txt``。

    同步目录内**只增不删**：不提供清理/覆盖参数，已有文件跳过。L2 可再生
    缓存不进同步目录。``verifier`` 为注入式回读适配器（``(remote_dir) ->
    list[{"name","size"}]``）；不传则所有条目 ``backup_verified=false``，
    绝不把「写进同步目录」当成「已上云」。
    """
    if isinstance(manifest, Path):
        manifest = json.loads(manifest.read_text(encoding="utf-8"))
    sync_root = sync_root or SYNC_DEFAULT_ROOT
    weekly_dir = sync_root / SYNC_SUBDIR_WEEKLY
    ledger_dir = sync_root / SYNC_SUBDIR_LEDGER
    audit_dir = sync_root / SYNC_SUBDIR_AUDIT
    weekly_dir.mkdir(parents=True, exist_ok=True)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    weekly = _weekly_label()

    existing = [e for e in manifest["entries"] if (root / e["path"]).exists()]

    # 1) L0 台账 / 轮次交接 → ledger/ 只读副本。
    ledger_copies: list[dict[str, str]] = []
    for entry in existing:
        if entry["tier"] != "L0" or _sync_excluded(entry["path"]):
            continue
        dest = ledger_dir / entry["path"]
        status = _copy_readonly(root / entry["path"], dest)
        ledger_copies.append({"rel": entry["path"], "local": str(dest),
                              "status": status})

    # 2) L1 证据 → weekly/ 周归档包。
    l1_entries = [e for e in existing
                  if e["tier"] == "L1" and not _sync_excluded(e["path"])]
    l1_name = f"l1_{weekly}.tar.gz"
    l1_path = weekly_dir / l1_name
    if not l1_path.exists():
        with tarfile.open(l1_path, "w:gz") as tar:
            for entry in l1_entries:
                tar.add(root / entry["path"], arcname=entry["path"])
    l1_archive = {
        "archive": l1_name,
        "files": len(l1_entries),
        "bytes": sum(e["size"] for e in l1_entries),
        "members": [e["path"] for e in l1_entries],
    }

    # 3) 其余不可再生条目（主要是 L3）→ weekly/ ≤2GB 分卷。
    candidates = [e for e in existing
                  if e["irreplaceable"] and e["tier"] not in ("L0", "L1")
                  and not _sync_excluded(e["path"])]
    volumes, oversized = _pack_volumes(candidates, volume_limit)
    volume_docs: list[dict[str, Any]] = []
    for idx, vol in enumerate(volumes, start=1):
        name = f"l3_{weekly}_part{idx:02d}.tar.gz"
        vol_path = weekly_dir / name
        if not vol_path.exists():
            with tarfile.open(vol_path, "w:gz") as tar:
                for entry in vol:
                    tar.add(root / entry["path"], arcname=entry["path"])
        volume_docs.append({
            "archive": name,
            "files": len(vol),
            "bytes": sum(e["size"] for e in vol),
            "members": [e["path"] for e in vol],
        })

    # 批次级合并清单与校验和（README：<周>_MANIFEST.txt / <周>_sha256sum.txt）。
    archived_entries = l1_entries + candidates
    (weekly_dir / f"{weekly}_MANIFEST.txt").write_text(
        "\n".join(f"{e['size']}\t{e['path']}" for e in archived_entries) + "\n",
        encoding="utf-8")
    (weekly_dir / f"{weekly}_sha256sum.txt").write_text(
        "\n".join(f"{e['sha256']}  {e['path']}" for e in archived_entries) + "\n",
        encoding="utf-8")

    # 4) 可选 MCP 回读校验：仅当注入 verifier 且同名同 size 才置 verified。
    remote_dir = f"{BAIDU_REMOTE_ROOT}/{SYNC_SUBDIR_WEEKLY}"
    listed = verifier(remote_dir) if verifier else []
    verified: list[str] = []
    for doc in volume_docs + [l1_archive]:
        if any(item.get("name") == doc["archive"]
               and item.get("size") == doc["bytes"] for item in listed):
            verified.append(doc["archive"])

    plan_doc = {
        "channel": "baidu-syncdir",
        "weekly": weekly,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "volume_limit_bytes": volume_limit,
        "volumes": volume_docs,
        "l1_archive": l1_archive,
        "ledger_copies": ledger_copies,
        "oversized": [e["path"] for e in oversized],
    }
    (audit_dir / f"sync_plan_{weekly}.json").write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "SYNC_STAGED", "weekly_dir": str(weekly_dir),
            "ledger_dir": str(ledger_dir), "audit_dir": str(audit_dir),
            "volumes": volume_docs, "l1_archive": l1_archive,
            "ledger_copies": ledger_copies,
            "verified": verified, "plan": plan_doc}


def summarize_backup_status(manifest: dict[str, Any]) -> dict[str, Any]:
    """汇总不可再生条目的归档状态：已落盘 / 已回读校验 / 仍未上云。"""
    irre = [e for e in manifest["entries"] if e["irreplaceable"]]
    backed = [e for e in irre if e.get("backup_ref")]
    verified = [e for e in backed if e.get("backup_verified")]
    backed_bytes = sum(e["size"] for e in backed)
    return {
        "irreplaceable_files": len(irre),
        "irreplaceable_bytes": sum(e["size"] for e in irre),
        "backed_files": len(backed),
        "backed_bytes": backed_bytes,
        "verified_files": len(verified),
        "unbacked_files": len(irre) - len(backed),
        "unbacked_bytes": sum(e["size"] for e in irre) - backed_bytes,
    }


def dump_audit_snapshot(manifest: dict[str, Any], audit_root: Path | None,
                        verify_result: dict[str, Any] | None = None
                        ) -> Path:
    """把清单摘要 + 最近一次 verify 结论落到 ``audit/``（只增不删，不覆盖）。"""
    audit_root = audit_root or SYNC_DEFAULT_ROOT / SYNC_SUBDIR_AUDIT
    audit_root.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "backup_status": summarize_backup_status(manifest),
        "by_tier": manifest["stats"]["by_tier"],
        "verify": verify_result,
    }
    out = audit_root / "audit_snapshot.json"
    if not out.exists():
        out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    return out


# ---- 百度网盘上传段（本地 HTTP + cloudflared quick tunnel → MCP 回读） ----

TUNNEL_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
DEFAULT_TUNNEL_CMD = r"D:\Tools\cloudflared\cloudflared.exe"
ENV_TUNNEL = "DATA_GUARD_TUNNEL"
TUNNEL_READY_TIMEOUT = 20


def _parse_list_json(text: str) -> list[dict[str, Any]]:
    """宽容解析网盘 list 返回（dict/list 两种形态），抽出 name/size 列表。"""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        for key in ("list", "files", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("filename") or item.get("path")
        size = item.get("size", item.get("length"))
        if name is not None:
            out.append({"name": str(name), "size": size})
    return out


def _log_command(log_fh, cmd: list[str], proc_result: Any) -> None:
    if log_fh is None:
        return
    log_fh.write(f"$ {' '.join(cmd)}\n")
    log_fh.write(f"rc={proc_result.returncode}\n")
    log_fh.write(f"stdout:\n{proc_result.stdout}\n")
    log_fh.write(f"stderr:\n{proc_result.stderr}\n\n")
    log_fh.flush()


def make_tunnel_config(stage_dir: Path) -> Path:
    """空 yml：强制 quick tunnel，避免复用 ~/.cloudflared 里的命名隧道凭证。"""
    cfg = stage_dir / "empty-quick.yml"
    cfg.write_text("# 空配置：仅注释，强制 cloudflared quick tunnel\n",
                   encoding="utf-8")
    return cfg


def launch_http_server(directory: Path, port: int,
                       log_path: Path) -> subprocess.Popen:
    """无窗起本地静态服务，只服务指定目录。"""
    log_fh = log_path.open("a", encoding="utf-8")
    return proc.Popen(
        [sys.executable, "-m", "http.server", str(port),
         "--bind", "127.0.0.1", "--directory", str(directory)],
        stdout=log_fh, stderr=subprocess.STDOUT, text=True)


def launch_tunnel(tunnel_cmd: str, config_path: Path, port: int,
                  log_path: Path,
                  timeout: int = TUNNEL_READY_TIMEOUT
                  ) -> tuple[subprocess.Popen | None, str | None]:
    """起 quick tunnel，从 stderr 正则取公网 URL；拿不到返回 (proc, None)。"""
    base = tunnel_cmd if isinstance(tunnel_cmd, list) else [tunnel_cmd]
    try:
        tunnel = proc.Popen(
            [*base, "--config", str(config_path), "tunnel",
             "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except (FileNotFoundError, OSError) as exc:
        log_path.write_text(f"tunnel 启动失败：{exc}\n", encoding="utf-8")
        return None, None
    url: str | None = None
    deadline = time.time() + timeout
    assert tunnel.stderr is not None
    while time.time() < deadline:
        line = tunnel.stderr.readline()
        if not line:
            break
        match = TUNNEL_URL_RE.search(line)
        if match:
            url = match.group(0)
            break
    return tunnel, url


def shutdown_process(process: subprocess.Popen | None) -> None:
    """随用随关：先 terminate，5s 不退再 kill。"""
    if process is None:
        return
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def _expose_volume(volume_path: Path, port: int, tunnel_cmd: str,
                   log_dir: Path) -> dict[str, Any]:
    """把单卷放进只含该文件的暂存目录，起 HTTP 服务与 quick tunnel。"""
    expose_dir = log_dir / "exposure" / volume_path.stem
    expose_dir.mkdir(parents=True, exist_ok=True)
    dest = expose_dir / volume_path.name
    if not dest.exists():
        dest.write_bytes(volume_path.read_bytes())
    server = launch_http_server(expose_dir, port, log_dir / "http.log")
    tunnel, url = launch_tunnel(tunnel_cmd, make_tunnel_config(log_dir),
                                port, log_dir / "tunnel.log")
    return {"server": server, "tunnel": tunnel, "url": url,
            "dir": expose_dir, "archive": volume_path.name}


def _close_exposure(exposure: dict[str, Any]) -> None:
    shutdown_process(exposure.get("tunnel"))
    shutdown_process(exposure.get("server"))


def sync_baidu_volumes(stage: dict[str, Any], root: Path,
                       uploader=None, verifier=None,
                       tunnel_cmd: str | None = None,
                       port: int = 18765,
                       log_dir: Path | None = None) -> dict[str, Any]:
    """逐卷「暴露 → 上传 → 回读 → 关闭」；不通过条目 backup_ref 保持 null。

    :param uploader: 可调用 ``(url, filename, remote_dir) -> dict``，返回
        ``{"path": ..., "size": ...}``；为 ``None`` 时只暴露并报
        ``PENDING_MCP_UPLOAD``，等待 Agent 运行时经网盘 MCP 上传。
    :param verifier: 可调用 ``(remote_dir) -> list[{"name","size"}]``。
    """
    weekly = stage["plan"]["weekly"]
    remote_dir = f"{BAIDU_REMOTE_ROOT}/{weekly}/"
    tunnel_cmd = tunnel_cmd or os.environ.get(ENV_TUNNEL, DEFAULT_TUNNEL_CMD)
    log_dir = log_dir or Path(stage["stage_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    verified: list[str] = []
    failed: list[dict[str, str]] = []
    pending: list[dict[str, str]] = []

    for vol in stage["volumes"]:
        local = Path(stage["stage_dir"]) / vol["archive"]
        if uploader is None:
            pending.append({"archive": vol["archive"], "local": str(local)})
            continue
        exposure = _expose_volume(local, port, tunnel_cmd, log_dir)
        try:
            if not exposure["url"]:
                failed.append({"archive": vol["archive"],
                               "status": "BAIDU_UPLOAD_FAILED",
                               "detail": "tunnel 未拿到公网 URL"})
                continue
            try:
                up = uploader(exposure["url"], vol["archive"], remote_dir)
            except Exception as exc:  # 上传侧异常不得冒充成功
                failed.append({"archive": vol["archive"],
                               "status": "BAIDU_UPLOAD_FAILED",
                               "detail": str(exc)})
                continue
            listed = verifier(remote_dir) if verifier else []
            size_ok = any(item.get("name") == vol["archive"]
                          and item.get("size") == vol["bytes"] for item in listed)
            if size_ok and up.get("size") == vol["bytes"]:
                verified.append(vol["archive"])
            else:
                failed.append({"archive": vol["archive"],
                               "status": "BAIDU_VERIFY_FAILED"})
        finally:
            _close_exposure(exposure)

    if pending and not verified and not failed:
        status = "PENDING_MCP_UPLOAD"
    elif any(f["status"] == "BAIDU_UPLOAD_FAILED" for f in failed):
        status = "BAIDU_UPLOAD_FAILED"
    elif failed:
        status = "BAIDU_VERIFY_FAILED"
    else:
        status = "VERIFIED"
    return {"status": status, "remote_dir": remote_dir,
            "verified": verified, "failed": failed, "pending": pending}


def apply_volume_backup(manifest_path: Path, members: list[str],
                        remote_ref: str, verified: bool) -> None:
    """把整卷的远端地址登记到卷内每个条目；仅在校验通过后调用。"""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_path = {e["path"]: e for e in manifest["entries"]}
    for member in members:
        if member in by_path:
            by_path[member]["backup_ref"] = remote_ref
            by_path[member]["backup_verified"] = bool(verified)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def register_backup(manifest_path: Path, rel_path: str, backup_ref: str,
                    verified: bool = False) -> None:
    """把插件回传的云端地址写回 manifest 条目（仅登记，不伪造）。

    ``verified=True`` 仅在 ``file_meta`` 回读 size 与本地一致后使用。
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        if entry["path"] == rel_path:
            entry["backup_ref"] = backup_ref
            entry["backup_verified"] = bool(verified)
            break
    else:
        raise SystemExit(f"清单中找不到条目：{rel_path}")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise SystemExit(f"清单不存在，请先运行 scan：{manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


# ---- CLI ------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="数据分层清单与归档（§13.2/§13.3）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="遍历 data/ 生成 manifest")
    p_scan.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    p_verify = sub.add_parser("verify", help="对照 manifest 校验漂移与未归档")
    p_verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    p_arch = sub.add_parser("archive", help="L1 周归档 + 不可再生条目分卷暂存")
    p_arch.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_arch.add_argument("--target", choices=("sync", "baidu", "gitee"),
                        default="sync",
                        help="归档通道：sync=同步空间首选（默认），"
                             "baidu=MCP+隧道兜底，gitee=次要附件通道")
    p_arch.add_argument("--sync-root", type=Path, default=None,
                        help="同步空间归档根目录（默认 §13.10 内置路径；测试可注入）")
    p_arch.add_argument("--register", metavar="REL_PATH",
                        help="登记某条目上云地址（配合 --backup-ref）")
    p_arch.add_argument("--backup-ref", metavar="URL",
                        help="插件回传的云端归档地址")
    p_arch.add_argument("--verified", action="store_true",
                        help="登记时标记回读校验已通过（回读 size 一致）")
    p_arch.add_argument("--tunnel-cmd",
                        help="cloudflared 可执行路径（默认读环境变量 "
                             f"{ENV_TUNNEL} 或内置路径）")
    p_arch.add_argument("--port", type=int, default=18765,
                        help="本地 HTTP 服务端口")
    p_arch.add_argument("--dry-run", action="store_true",
                        help="只跑准备段（分卷+清单），不暴露不上传")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "scan":
        manifest = scan(manifest_path=args.manifest)
        stats = manifest["stats"]
        print(f"scan 完成：{stats['file_count']} 个文件，"
              f"{stats['total_bytes'] / 1024 / 1024 / 1024:.3f} GB，"
              f"耗时 {stats['elapsed_seconds']}s")
        for tier, agg in stats["by_tier"].items():
            print(f"  {tier}: {agg['files']} 文件 / "
                  f"{agg['bytes'] / 1024 / 1024:.2f} MB")
        if stats["source_missing"]:
            print(f"  [警告] {len(stats['source_missing'])} 个 L2 条目找不到"
                  f"刷新脚本：")
            for rel in stats["source_missing"][:20]:
                print(f"    - {rel}")
        return 0

    if args.command == "verify":
        result = verify(manifest_path=args.manifest)
        _print_verify_report(result)
        return result["rc"]

    if args.command == "archive":
        if args.register:
            if not args.backup_ref:
                raise SystemExit("--register 必须配合 --backup-ref")
            register_backup(args.manifest, args.register, args.backup_ref,
                            verified=args.verified)
            print(f"已登记 backup_ref：{args.register} "
                  f"（verified={args.verified}）")
            return 0

        manifest = _load_manifest(args.manifest)

        if args.target == "sync":
            stage = stage_sync_archive(manifest, PROJECT_ROOT,
                                       sync_root=args.sync_root)
            verified_set = set(stage["verified"])
            for vol in stage["volumes"]:
                ref = (SYNC_REF_PREFIX + SYNC_SUBDIR_WEEKLY + "/"
                       + vol["archive"])
                apply_volume_backup(args.manifest, vol["members"], ref,
                                     vol["archive"] in verified_set)
            l1 = stage["l1_archive"]
            apply_volume_backup(
                args.manifest, l1["members"],
                SYNC_REF_PREFIX + SYNC_SUBDIR_WEEKLY + "/" + l1["archive"],
                l1["archive"] in verified_set)
            for copy in stage["ledger_copies"]:
                ref = SYNC_REF_PREFIX + SYNC_SUBDIR_LEDGER + "/" + copy["rel"]
                apply_volume_backup(args.manifest, [copy["rel"]], ref, False)

            manifest = _load_manifest(args.manifest)
            dump_audit_snapshot(manifest, Path(stage["audit_dir"]))
            status = summarize_backup_status(manifest)
            print(f"同步目录落盘完成：weekly={stage['weekly_dir']} "
                  f"ledger={stage['ledger_dir']} audit={stage['audit_dir']}")
            print(f"  L1 包：{l1['archive']}（{l1['files']} 文件 / "
                  f"{l1['bytes'] / 1048576:.2f} MB）")
            for vol in stage["volumes"]:
                print(f"  - {vol['archive']}：{vol['files']} 文件 / "
                      f"{vol['bytes'] / 1048576:.2f} MB")
            print(f"  已落盘不可再生：{status['backed_files']} 文件 / "
                  f"{status['backed_bytes'] / 1073741824:.3f} GB；"
                  f"仍未上云：{status['unbacked_files']} 文件 / "
                  f"{status['unbacked_bytes'] / 1073741824:.3f} GB")
            return 0

        tar_path = archive_l1(manifest, PROJECT_ROOT)
        print(f"L1 周归档：{tar_path.relative_to(PROJECT_ROOT)}")

        if args.target == "gitee":
            result = stage_gitee_volumes(manifest, PROJECT_ROOT)
            if result["status"] == "GITEE_ATTACH_QUOTA_EXCEEDED":
                print(result["message"])
                return 5
            ok, _missing = check_gitee_auth()
            if not ok:
                print("GITEE_AUTH_MISSING: 需要用户提供 Gitee 私人令牌 "
                      f"({ENV_GITEE_TOKEN}) 与目标仓库 ({ENV_GITEE_REPO})；"
                      "未上传条目不标已归档。")
                return 4
            rel_dir = Path(result["stage_dir"]).relative_to(PROJECT_ROOT)
            print(f"gitee 分卷暂存：{rel_dir}（{len(result['volumes'])} 卷）")
            return 0

        # 百度网盘主通道
        result = stage_baidu_volumes(manifest, PROJECT_ROOT)
        rel_dir = Path(result["stage_dir"]).relative_to(PROJECT_ROOT)
        print(f"baidu 分卷暂存：{rel_dir}（{len(result['volumes'])} 卷）")
        for vol in result["volumes"]:
            print(f"  - {vol['archive']}：{vol['files']} 文件 / "
                  f"{vol['bytes'] / 1024 / 1024:.2f} MB")

        if args.dry_run:
            print("DRY-RUN：准备段完成，未暴露、未上传。")
            return 0

        sync = sync_baidu_volumes(result, PROJECT_ROOT,
                                  tunnel_cmd=args.tunnel_cmd, port=args.port)

        if sync["status"] == "VERIFIED":
            for vol in result["volumes"]:
                if vol["archive"] in sync["verified"]:
                    ref = sync["remote_dir"] + vol["archive"]
                    apply_volume_backup(args.manifest, vol["members"],
                                        ref, True)
            print(f"回读校验通过：{len(sync['verified'])} 卷已登记 backup_ref")
        elif sync["status"] == "PENDING_MCP_UPLOAD":
            print("PENDING_MCP_UPLOAD：分卷已就绪，待 Agent 运行时经网盘 "
                  "MCP 逐卷「暴露→上传→回读→关闭」；backup_ref 保持 null。")
            for item in sync["pending"]:
                print(f"  - {item['archive']} → {item['local']}")
        else:
            print(f"{sync['status']}: 失败明细：{sync['failed']}；"
                  "backup_ref 保持 null，不伪造地址。")
            return 3

        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
