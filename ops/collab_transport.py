#!/usr/bin/env python3
"""ops/collab_transport.py — 跨设备协同的「可搬运快照」。

`collab.py` 解决的是「同一台设备上谁能接、开几路」；本模块解决「另一台设备
没有共享文件系统/没有同一个 git remote 时，怎么把当前协同状态原样搬过去」。

设计取舍：
- **不假设网络**：导出的是自包含 zip（代码子集 + 队列 + 车道策略 + worklog +
  当前 round + 胶囊）。任何能传文件的方式（U 盘、聊天附件、对象存储、HTTP）都能用。
- **不覆盖现场**：`import` 只解到 `data/collab/inbox/<bundle_id>/`，不自动改
  `ops/queue.json`；收到的人先看 manifest/capsule，再决定合并。
- **可校验**：manifest 记录每个文件的 sha256；接收端先验再解，不信任半截包。
- **不冒充 git**：bundle 里的 `head` 只是来源基线；远端要接着提交，仍需在自己的
  仓库里 `git init/commit` 或从同一 remote fetch，避免把 zip 当版本库。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
BUNDLE_MAX_BYTES = 200 * 1024 * 1024

# 跨设备接收方要能独立跑 `collab status/handoff` 的最小代码集。
CODE_FILES = (
    "ops/collab.py",
    "ops/collab_transport.py",
    "ops/collab_devices.json",
    "ops/swarm.py",
    "ops/worklog.py",
    "ops/COLLAB.md",
    "ops/slot_policy.json",
    "tests/test_collab.py",
    "tests/test_worklog.py",
    "tests/test_swarm.py",
    "tests/test_collab_transport.py",
)
STATE_FILES = ("ops/queue.json", "ops/slot_policy.json", "ops/collab_devices.json",
               "data/rounds/current.json", "data/rounds/latest_handoff.json")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _safe_name(name: str) -> bool:
    p = Path(name)
    return (not p.is_absolute() and ".." not in p.parts and
            not any(part == "" for part in p.parts) and "\\" not in name)


def _git_head(root: Path) -> tuple[str, str]:
    import subprocess
    try:
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        branch = subprocess.check_output(["git", "-C", str(root), "branch", "--show-current"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        return head, branch
    except Exception:  # noqa: BLE001
        return "", ""


def _running_tasks(root: Path) -> list[str]:
    data = _read_json(root / "ops" / "queue.json", {})
    items = (data.get("items") if isinstance(data, dict) else None) or []
    return [str(i.get("id")) for i in items
            if isinstance(i, dict) and str(i.get("status") or "") == "in_progress"]


def _all_tasks(root: Path) -> list[str]:
    data = _read_json(root / "ops" / "queue.json", {})
    items = (data.get("items") if isinstance(data, dict) else None) or []
    return [str(i.get("id")) for i in items if isinstance(i, dict) and i.get("id")]


def _latest_round(root: Path) -> str:
    files = sorted((root / "data" / "rounds").glob("round-*/round.json"))
    return str(files[-1]) if files else ""


def build_bundle(root: Path = ROOT, out: Path | None = None, *,
                 tasks: Iterable[str] | None = None, include_code: bool = True,
                 include_all_worklogs: bool = False) -> dict[str, Any]:
    """把当前协同现场打成自包含 zip；返回 manifest（不写任何现场文件）。"""
    root = Path(root)
    out = Path(out) if out else root / "data" / "collab" / "export" / (
        "collab_bundle_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    task_ids = [str(t) for t in (tasks or [])] or _running_tasks(root)
    if not task_ids:
        task_ids = _all_tasks(root)[:4]
    # 明确 --tasks 时也要把当前在跑任务的 worklog/胶囊带上：否则接收方会看到
    # queue 里 in_progress 的条目却没有接手记录，audit 直接报 resume_gap。
    task_ids = list(dict.fromkeys(task_ids + _running_tasks(root)))
    head, branch = _git_head(root)
    members: dict[str, bytes] = {}

    def add(rel: str) -> None:
        path = root / rel
        if path.is_file() and path.stat().st_size <= 20 * 1024 * 1024:
            members[rel] = path.read_bytes()

    if include_code:
        for rel in CODE_FILES:
            add(rel)
    for rel in STATE_FILES:
        add(rel)
    for task in task_ids:
        add(f"data/worklog/{task}.json")
    latest = _latest_round(root)
    if latest:
        try:
            add(str(Path(latest).relative_to(root)).replace("\\", "/"))
        except ValueError:
            pass
    if include_all_worklogs:
        for path in sorted((root / "data" / "worklog").glob("*.json")):
            add(str(path.relative_to(root)).replace("\\", "/"))

    # 胶囊：接收方不用装任何依赖，先读人可读文本。
    capsule_dir: dict[str, str] = {}
    try:
        from ops import worklog as W
        for task in task_ids:
            try:
                capsule_dir[f"capsules/{task}.md"] = W.capsule(task, root=root)
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass

    manifest = {
        "schema": SCHEMA,
        "bundle_id": "bundle-" + datetime.now().strftime("%Y%m%dT%H%M%S"),
        "created_at": _now(),
        "source_root": str(root),
        "source_device": "desktop" if "a-share-quant-selector" in str(root) else "unknown",
        "head": head,
        "branch": branch,
        "tasks": task_ids,
        "capsules": sorted(capsule_dir),
        "files": {rel: _sha256(data) for rel, data in members.items()},
    }
    readme = (
        "# 跨设备协同快照\n\n"
        f"- bundle: `{manifest['bundle_id']}`\n- source: `{root}`\n"
        f"- head: `{head or '无 git'}` branch `{branch or '无'}`\n"
        f"- tasks: {', '.join(task_ids) or '无'}\n\n"
        "## 接收步骤\n\n"
        "```bash\n"
        "python ops/collab_transport.py import --source <bundle.zip> --root .\n"
        "# 解到 data/collab/inbox/<bundle_id>/repo\n"
        "cd data/collab/inbox/<bundle_id>/repo\n"
        "python ops/collab.py status\n"
        "python ops/collab.py handoff <task>\n"
        "```\n\n"
        "导入只读，不覆盖现场；合并前先看 `manifest.json` 与 `capsules/`。\n"
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        zf.writestr("README.md", readme)
        for rel, text in capsule_dir.items():
            zf.writestr(rel, text)
        for rel, data in members.items():
            zf.writestr(f"repo/{rel}", data)
    manifest["bundle_path"] = str(out)
    manifest["bundle_bytes"] = out.stat().st_size
    return manifest


def inspect_bundle(source: str | Path) -> dict[str, Any]:
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with zipfile.ZipFile(path) as zf:
        try:
            raw = zf.read("manifest.json")
        except KeyError as exc:
            raise ValueError("bundle 缺 manifest.json") from exc
        manifest = json.loads(raw.decode("utf-8"))
        if int(manifest.get("schema") or 0) != SCHEMA:
            raise ValueError(f"schema 不匹配：{manifest.get('schema')}")
        bad = [n for n in zf.namelist() if not _safe_name(n)]
        if bad:
            raise ValueError(f"bundle 含不安全路径：{bad[:3]}")
        missing = []
        for rel, digest in (manifest.get("files") or {}).items():
            name = f"repo/{rel}"
            try:
                data = zf.read(name)
            except KeyError:
                missing.append(name)
                continue
            if _sha256(data) != digest:
                raise ValueError(f"校验失败：{name}")
        if missing:
            raise ValueError(f"bundle 缺文件：{missing[:3]}")
    return manifest


def _download(source: str, dest: Path) -> Path:
    if source.startswith("http://") or source.startswith("https://") or source.startswith("file://"):
        with urllib.request.urlopen(source, timeout=60) as resp:
            data = resp.read(BUNDLE_MAX_BYTES + 1)
            if len(data) > BUNDLE_MAX_BYTES:
                raise ValueError("bundle 超过 200MB 上限")
        dest.write_bytes(data)
        return dest
    return Path(source)


def import_bundle(source: str | Path, root: Path = ROOT, *,
                  dest: Path | None = None, device_id: str = "imported",
                  device_name: str = "") -> dict[str, Any]:
    """验包后解到 inbox；**不覆盖** queue/工作区，但会把接收设备注册为 online。

    注册只改 inbox 副本里的 `ops/collab_devices.json`，让接收方直接跑
    `collab status/assign` 时能看到「本机可接」；现场仓库的设备表不动。
    """
    root = Path(root)
    tmp_dir: Path | None = None
    try:
        if isinstance(source, str) and (source.startswith("http") or source.startswith("file://")):
            tmp_dir = Path(tempfile.mkdtemp(prefix="collab_bundle_"))
            path = _download(source, tmp_dir / "bundle.zip")
        else:
            path = Path(source)
        manifest = inspect_bundle(path)
        bundle_id = str(manifest.get("bundle_id") or "bundle")
        dest = Path(dest) if dest else root / "data" / "collab" / "inbox" / bundle_id
        if dest.exists():
            dest = dest.with_name(dest.name + "-" + datetime.now().strftime("%H%M%S"))
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if not _safe_name(name):
                    raise ValueError(f"不安全路径：{name}")
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
        repo = dest / "repo"
        receipt = _register_receiver(repo, device_id=device_id, device_name=device_name,
                                     bundle_id=bundle_id, manifest=manifest)
        return {
            "bundle_id": bundle_id,
            "manifest": manifest,
            "inbox": str(dest),
            "repo": str(repo),
            "tasks": manifest.get("tasks") or [],
            "receiver": receipt,
            "commands": {
                "status": f"cd \"{repo}\" && python ops/collab.py status",
                "handoff": f"cd \"{repo}\" && python ops/collab.py handoff <task>",
                "compare": f"diff -u ops/queue.json \"{repo}/ops/queue.json\"",
            },
        }
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _register_receiver(repo: Path, *, device_id: str, device_name: str,
                       bundle_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """把接收方注册成 online；只改 bundle 副本，不碰现场。"""
    cfg_path = repo / "ops" / "collab_devices.json"
    cfg = _read_json(cfg_path, {"version": 1, "devices": []})
    if not isinstance(cfg, dict):
        cfg = {"version": 1, "devices": []}
    rows = list(cfg.get("devices") or [])
    import socket
    name = device_name or socket.gethostname() or device_id
    root = str(repo.resolve())
    entry = {
        "id": device_id,
        "name": name,
        "os": sys.platform,
        "root": root,
        "transport": "local",
        "capabilities": ["write", "shell", "git"],
        "max_parallel": 4,
        "lanes": ["orchestrate", "research", "ops", "data", "audit", "docs"],
        "status": "online",
        "note": f"由 bundle {bundle_id} 导入；root 指向 inbox 副本，现场请改回真实仓库",
    }
    rows = [r for r in rows if not (isinstance(r, dict) and r.get("id") == device_id)]
    rows.append(entry)
    cfg["devices"] = rows
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    receipt = {
        "bundle_id": bundle_id,
        "imported_at": _now(),
        "device_id": device_id,
        "device_name": name,
        "root": root,
        "source_head": manifest.get("head"),
        "tasks": manifest.get("tasks") or [],
        "note": "导入只读；合并 queue 前先 diff",
    }
    _write_json(repo / "data" / "collab" / "import_receipt.json", receipt)
    # 接收方没有 .git，接管胶囊拿不到 HEAD；把来源基线落到仓库根，worklog 优先读 git、读不到就用它。
    baseline = {
        "schema": 1,
        "head": manifest.get("head") or "",
        "branch": manifest.get("branch") or "",
        "source_device": manifest.get("source_device") or "",
        "bundle_id": bundle_id,
        "imported_at": receipt["imported_at"],
        "note": "bundle 基线快照；不是本机 git 祖先，不能 push",
    }
    _write_json(repo / ".collab_baseline.json", baseline)
    return receipt


def _render(payload: dict[str, Any]) -> str:
    if "bundle_path" in payload:
        return (f"已导出 {payload['bundle_path']}｜{payload.get('bundle_bytes', 0)} 字节"
                f"｜head={payload.get('head') or '无'}｜任务={','.join(payload.get('tasks') or [])}")
    return (f"已导入 {payload['bundle_id']}→{payload['inbox']}\n"
            f"repo={payload['repo']}\n任务={','.join(payload['tasks'])}\n"
            f"status: {payload['commands']['status']}")


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨设备协同快照导出/导入（只读导入）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("--root", default="")
    p.add_argument("--out", default="")
    p.add_argument("--tasks", default="")
    p.add_argument("--no-code", action="store_true")
    p.add_argument("--all-worklogs", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("inspect")
    p.add_argument("--source", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("import")
    p.add_argument("--source", required=True)
    p.add_argument("--root", default="")
    p.add_argument("--dest", default="")
    p.add_argument("--device-id", default="imported")
    p.add_argument("--device-name", default="")
    p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve() if getattr(args, "root", "") else ROOT
    if args.cmd == "export":
        tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
        manifest = build_bundle(root, Path(args.out) if args.out else None, tasks=tasks,
                                include_code=not args.no_code,
                                include_all_worklogs=args.all_worklogs)
        print(json.dumps(manifest, ensure_ascii=False, indent=2) if args.json
              else _render(manifest))
        return 0
    if args.cmd == "inspect":
        manifest = inspect_bundle(args.source)
        print(json.dumps(manifest, ensure_ascii=False, indent=2) if args.json
              else f"{manifest.get('bundle_id')}｜head={manifest.get('head')}"
                   f"｜任务={','.join(manifest.get('tasks') or [])}")
        return 0
    payload = import_bundle(args.source, root,
                            dest=Path(args.dest) if args.dest else None,
                            device_id=args.device_id, device_name=args.device_name)
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
          else _render(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
