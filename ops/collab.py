#!/usr/bin/env python3
"""ops/collab.py — 跨设备多智能体协同的唯一入口（v1）。

## 为什么要有这一层

协作逻辑已经散在 6 个文件里：

- `platform_hub.py` 管通道成功率/额度；
- `cli_router.py` 管一次后端调用与换平台；
- `dispatcher.py` 管唤醒/槽位/租约；
- `round.py` 管轮次与交接；
- `worklog.py` 管接手胶囊；
- `swarm.py` 管安全并发与单点审计。

结果是「谁都对一半」：`safe_width` 不在派发路径上、车道靠人肉标、设备切换靠
厂商会话。任何一个 agent 换平台，都要重新读一遍六个文件才知道现在能开几路。

本模块把这些收成**一个只读快照 + 一个派工清单**：

    python ops/collab.py status      # 设备/车道/在跑/待办/单点，一屏给全
    python ops/collab.py capacity    # 安全并发 + 每个设备还能接几路
    python ops/collab.py lanes       # 车道配额/占用/缺口；缺统筹会红
    python ops/collab.py devices     # 设备注册表与在线判定
    python ops/collab.py assign      # 按车道/文件/设备挑这一轮最多 N 路
    python ops/collab.py audit       # 协作层单点（含跨设备单点）
    python ops/collab.py handoff q-x # 任意设备都能读的接手胶囊
    python ops/collab.py manifest    # 每路：设备、车道、capsule、checkpoint 命令
    python ops/collab.py export      # 跨设备可搬运快照（zip，含代码子集/队列/胶囊）
    python ops/collab.py import --source <zip|url> --device-id vm
    python ops/collab.py verify      # 导入副本「可接手」三步门槛：基线/胶囊HEAD/测试子集

设计原则：
- **只读优先**：`status/capacity/lanes/devices/assign/audit/manifest` 不改队列、
  不启进程、不碰 `strategy/`；只有 `--apply-lanes` 显式写 `lane` 字段。
- **不冒充**：远程设备没部署仓库就标 `offline`，不拿“配置里写了”当在线。
- **单一真值**：设备能力/车道配额只从 `ops/collab_devices.json` 与
  `ops/slot_policy.json` 读；不再让每个脚本各存一份。
- **可接手**：每路输出都带 `python ops/worklog.py capsule <task>` 与
  `python ops/worklog.py checkpoint ...`，换设备/换厂商不靠会话。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]

try:
    from ops import swarm as S
    from ops import worklog as W
except Exception:  # noqa: BLE001 —— 直接 python ops/collab.py 时把仓库根加进来
    sys.path.insert(0, str(ROOT))
    from ops import swarm as S  # type: ignore
    from ops import worklog as W  # type: ignore

DEVICES_FILE = ROOT / "ops" / "collab_devices.json"
QUEUE_FILE = ROOT / "ops" / "queue.json"
POLICY_FILE = ROOT / "ops" / "slot_policy.json"
CURRENT_FILE = ROOT / "data" / "rounds" / "current.json"
COLLAB_STATE = ROOT / "data" / "collab" / "state.json"
LEASES_FILE = ROOT / "data" / "collab" / "leases.json"

LANES = ("orchestrate", "research", "ops", "data", "audit", "docs")
LANE_LABEL = {
    "orchestrate": "统筹", "research": "研究", "ops": "运维", "data": "数据",
    "audit": "审计", "docs": "文档", "other": "其他",
}
DEFAULT_DEVICES: dict[str, Any] = {
    "version": 1,
    "devices": [
        {
            "id": "desktop",
            "name": "DESKTOP-XXXXXXX",
            "os": "windows",
            "root": str(ROOT),
            "transport": "local",
            "capabilities": ["write", "shell", "git"],
            "max_parallel": 4,
            "lanes": list(LANES),
            "status": "online",
            "note": "主力机；派工器与仓都在本机",
        },
        {
            "id": "vm",
            "name": "云主机",
            "os": "linux",
            "root": "/home/user/Doubao/chats/38458965759071490",
            "transport": "ssh",
            "capabilities": ["write", "shell"],
            "max_parallel": 4,
            "lanes": ["research", "ops"],
            "status": "offline",
            "note": "尚未部署本仓库；先 git clone/同步并跑通 pytest 再置 online",
        },
    ],
}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _items(root: Path = ROOT) -> list[dict[str, Any]]:
    data = _read_json(root / "ops" / "queue.json", {})
    rows = (data.get("items") if isinstance(data, dict) else None) or []
    return [i for i in rows if isinstance(i, dict)]


def _running(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if str(i.get("status") or "") == "in_progress"]


def _pending(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if str(i.get("status") or "") == "pending"]


def _files(item: dict[str, Any]) -> set[str]:
    return {str(f).strip() for f in (item.get("files") or []) if str(f).strip()}


def _priority(item: dict[str, Any]) -> int:
    try:
        return int(item.get("priority", 3))
    except (TypeError, ValueError):
        return 3


def is_coordinator_task(item: dict[str, Any]) -> bool:
    """只有真正的统筹任务才配占 orchestrate 那 1 路；handoff/round.py 工具修复不算。

    2026-12-08 q-876「训练回路空转诊断（只读）：轮次 0 晋升…」说明：裸“轮次”
    只是业务词，不是调度动作，会把普通诊断吸进统筹槽、把真统筹挡在门外。
    这里只认明确的统筹身份或开轮/调度权/供给分配信号。
    """
    role = str(item.get("role") or "").strip().lower()
    if role in ("coordinator", "orchestrator", "统筹"):
        return True
    title = str(item.get("title") or "").lower()
    return any(w in title for w in (
        "统筹", "coordinator", "orchestrator", "开轮",
        "调度权", "供给分配", "round protocol",
    ))


def infer_lane(item: dict[str, Any]) -> str:
    """从显式 lane 或标题/文件推断车道。没有声明就按研究，和 ROUND_PROTOCOL 一致。"""
    raw = str(item.get("lane") or "").strip().lower()
    if raw in LANES:
        # orchestrate 是保留席：显式写了也不算数，必须真是统筹任务。
        # 2026-12-08 q-855「handoff brief」曾被 apply-lanes 写成 orchestrate，占掉统筹 1/1。
        if raw != "orchestrate" or is_coordinator_task(item):
            return raw
    title = str(item.get("title") or "")
    files = " ".join(str(f) for f in (item.get("files") or []))
    text = title + " " + files
    low = text.lower()
    # `round` 只认命令/协议名，不认产物文件名里的 round003/roundtrip，
    # 否则目标复核（reports/goal_review_round003.md）会被吸进统筹槽（q-680/q-682 实测 2/1）。
    # handoff/交接/协调/编排 只是工具或动作，不再自动等于统筹；否则 q-855 这类
    # handoff 工具修复会白占统筹 1/1。统筹只认标题里的统筹/coordinator/轮次等强信号。
    if is_coordinator_task(item):
        return "orchestrate"
    if any(w in low for w in ("研究", "回测", "a/b", "ab ", "因子", "alpha", "证据", "实验",
                              "research", "backtest", "目标复核", "goal_review")):
        return "research"
    # 代码文件先于「审计」判：forward_audit 这类脚本任务的文件在 scripts/ 下，
    # 但标题带 audit，旧顺序会把它吸进 audit 配额 0 的车道（q-681 实测）。
    code_markers = (".py", ".ps1", ".sh", ".bat", ".cmd", ".ipynb")
    code_dirs = ("tests/", "scripts/", "ops/", "strategy_lab/", "research/")
    paths = [str(f).replace("\\", "/").lower() for f in (item.get("files") or [])]
    # 代码文件优先于文档；但 `ops/COLLAB.md`、`data/xxx.json` 只是放在代码目录下的
    # 文档/数据，不能因为目录名就判运维（q-883 实测：文档任务被吸进 ops，docs 空转）。
    doc_suffixes = (".md", ".txt", ".json", ".csv", ".html", ".yml", ".yaml")
    is_code = any(p.endswith(code_markers) for p in paths)
    code_dir_file = any(p.startswith(code_dirs) and not p.endswith(doc_suffixes) for p in paths)
    if is_code or code_dir_file:
        return "ops"
    if any(w in low for w in ("文档", "readme", "说明", "docs")):
        return "docs"
    if any(w in low for w in ("数据", "清洗", "csv", "行情", "data/")):
        return "data"
    if any(w in low for w in ("审计", "audit", "复核", "对账")):
        return "audit"
    return "research"


def load_policy(root: Path = ROOT) -> dict[str, Any]:
    data = _read_json(root / "ops" / "slot_policy.json", {})
    if not isinstance(data, dict):
        data = {}
    lanes = data.get("lanes") if isinstance(data.get("lanes"), dict) else {}
    out = dict(data)
    out["max_parallel"] = max(1, int(data.get("max_parallel") or 4))
    out["lanes"] = {str(k): max(0, int(v)) for k, v in lanes.items() if str(k)}
    out.setdefault("elastic", 0)
    out.setdefault("elastic_priority", ["research", "ops", "data", "audit", "docs"])
    return out


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    os: str
    root: str
    transport: str = "local"
    capabilities: tuple[str, ...] = ("write",)
    max_parallel: int = 1
    lanes: tuple[str, ...] = ()
    status: str = "online"
    note: str = ""

    @property
    def online(self) -> bool:
        # 设备表是跨设备共享的：desktop 的 D:\ 路径在 vm 上当然不存在，
        # 不能因此把远端设备误判离线；在线与否只认显式 status。
        return self.status == "online"


def load_devices(root: Path = ROOT) -> list[Device]:
    data = _read_json(root / "ops" / "collab_devices.json", DEFAULT_DEVICES)
    rows = (data.get("devices") if isinstance(data, dict) else None) or []
    out: list[Device] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        did = str(row.get("id") or "").strip()
        if not did:
            continue
        out.append(Device(
            id=did, name=str(row.get("name") or did), os=str(row.get("os") or ""),
            root=str(row.get("root") or ""), transport=str(row.get("transport") or "local"),
            capabilities=tuple(str(x) for x in (row.get("capabilities") or ["write"])),
            max_parallel=max(1, int(row.get("max_parallel") or 1)),
            lanes=tuple(str(x) for x in (row.get("lanes") or [])),
            status=str(row.get("status") or "online"),
            note=str(row.get("note") or ""),
        ))
    return out


def local_device_id(root: Path = ROOT) -> str:
    """当前仓库属于设备表里的哪一台；找不到返回空串（调用方应退回旧行为）。"""
    try:
        here = Path(root).resolve()
    except OSError:
        return ""
    for device in load_devices(root):
        try:
            if Path(device.root).resolve() == here:
                return device.id
        except OSError:
            continue
    return ""


def _leases_path(root: Path = ROOT) -> Path:
    return root / "data" / "collab" / "leases.json"


def load_leases(root: Path = ROOT) -> list[dict[str, Any]]:
    data = _read_json(_leases_path(root), {"version": 1, "leases": []})
    rows = data.get("leases") if isinstance(data, dict) else None
    return [row for row in (rows or []) if isinstance(row, dict)]


def _save_leases(root: Path, leases: list[dict[str, Any]]) -> None:
    _write_json(_leases_path(root), {"version": 1, "leases": leases})


def active_remote_tasks(root: Path = ROOT, now: datetime | None = None) -> set[str]:
    """仍有效的远程任务号：本机派工器看到它们要停手，避免跨设备双开。"""
    now = now or datetime.now()
    active: set[str] = set()
    for lease in load_leases(root):
        if str(lease.get("status") or "") not in ("dispatched", "accepted"):
            continue
        expires = _at(lease.get("expires_at"))
        if expires is not None and expires <= now:
            continue
        for task in (lease.get("tasks") or []):
            if str(task).strip():
                active.add(str(task))
    return active


def dispatch_remote(root: Path = ROOT, *, device: str, tasks: Iterable[str] | None = None,
                    limit: int = 1, ttl_min: int = 120, out: str | Path | None = None) -> dict[str, Any]:
    """把指定任务打成远程工作包 + 本地租约；不改 queue，不启动远端进程。

    这是“任何设备接手”的可执行边界：源设备只负责选设备/打包/记租约；远端
    导入后按 worklog 胶囊执行，结束再回传结果包。没有租约的任务绝不能被
    远端悄悄拿走，否则本机派工器会再起一路，两边白干。
    """
    target = next((d for d in load_devices(root) if d.id == device), None)
    if target is None:
        return {"rc": 1, "error": f"设备不存在：{device}"}
    if not target.online:
        return {"rc": 1, "error": f"设备离线：{device}"}
    wanted = [str(t).strip() for t in (tasks or []) if str(t).strip()]
    items = _items(root)
    by_id = {str(i.get("id") or ""): i for i in items}
    if wanted:
        missing = [t for t in wanted if t not in by_id]
        if missing:
            return {"rc": 1, "error": f"任务不存在：{','.join(missing)}"}
        candidates = [by_id[t] for t in wanted]
    else:
        plan = assign(root, limit=max(1, limit))
        picked = {str(w.get("task") or "") for w in plan.get("selected") or []
                  if str(w.get("device") or "") == target.id}
        candidates = [by_id[t] for t in picked if t in by_id]
    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for item in candidates:
        tid = str(item.get("id") or "")
        if str(item.get("status") or "") != "pending":
            rejected.append({"task": tid, "reason": f"状态不是 pending：{item.get('status')}"})
            continue
        lane = infer_lane(item)
        need = task_need(item)
        ok, why = device_fit(target, lane, need)
        if not ok:
            rejected.append({"task": tid, "reason": why})
            continue
        eligible.append(item)
    if not eligible:
        return {"rc": 1, "error": "没有可派给该设备的任务", "device": target.id,
                "rejected": rejected}
    packet = "remote-" + datetime.now().strftime("%Y%m%dT%H%M%S%f")
    out_path = Path(out) if out else root / "data" / "collab" / "outbox" / f"{packet}-{target.id}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from ops import collab_transport as T
    manifest = T.build_bundle(root, out_path, tasks=[str(i.get("id")) for i in eligible])
    created = datetime.now()
    lease = {
        "packet_id": packet,
        "bundle_id": manifest.get("bundle_id"),
        "device": target.id,
        "device_name": target.name,
        "tasks": [str(i.get("id")) for i in eligible],
        "status": "dispatched",
        "created_at": created.isoformat(timespec="seconds"),
        "expires_at": (created + timedelta(minutes=max(1, int(ttl_min)))).isoformat(timespec="seconds"),
        "bundle": str(out_path),
        "head": manifest.get("head"),
    }
    leases = load_leases(root)
    leases.append(lease)
    _save_leases(root, leases)
    return {
        "rc": 0, "packet_id": packet, "device": target.id,
        "tasks": lease["tasks"], "bundle": str(out_path),
        "bundle_id": manifest.get("bundle_id"), "bundle_bytes": manifest.get("bundle_bytes"),
        "expires_at": lease["expires_at"], "rejected": rejected,
        "next": [
            f"把 {out_path.name} 传到 {target.name}（或可访问 URL）",
            f"在对方仓库：python ops/collab.py import --source <zip|url> --device-id {target.id}",
            "cd data/collab/inbox/<bundle_id>/repo && python ops/collab.py verify --task <task>",
            "按 worklog 胶囊执行；结束后 export 结果包回传",
        ],
    }


def recall_remote(root: Path = ROOT, packet: str = "") -> dict[str, Any]:
    """回收远程租约；未完成的远端任务重新允许本机认领。"""
    leases = load_leases(root)
    hit = 0
    for lease in leases:
        if str(lease.get("packet_id") or "") == packet and str(lease.get("status")) in (
                "dispatched", "accepted"):
            lease["status"] = "recalled"
            lease["recalled_at"] = _now()
            hit += 1
    if hit:
        _save_leases(root, leases)
    return {"rc": 0 if hit else 1, "packet": packet, "recalled": hit}


def task_need(item: dict[str, Any]) -> tuple[str, ...]:
    files = [str(f) for f in (item.get("files") or []) if str(f).strip()]
    code_markers = (".py", ".ps1", ".sh", ".bat", ".cmd", ".ipynb")
    code_dirs = ("tests/", "scripts/", "ops/", "strategy_lab/", "research/")
    if any(f.lower().endswith(code_markers) for f in files) or any(
            f.replace("\\", "/").startswith(code_dirs) for f in files):
        return ("write", "shell")
    return ("write",)


def device_fit(device: Device, lane: str, need: tuple[str, ...]) -> tuple[bool, str]:
    if not device.online:
        return False, "offline"
    if lane not in device.lanes and device.lanes:
        return False, f"车道 {lane} 不在设备 {device.id} 的 lanes"
    missing = [c for c in need if c not in device.capabilities]
    if missing:
        return False, f"缺能力 {'+'.join(missing)}"
    return True, ""


def lane_plan(policy: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    running = _running(items)
    counts: dict[str, int] = {lane: 0 for lane in LANES}
    for item in running:
        counts[infer_lane(item)] = counts.get(infer_lane(item), 0) + 1
    quota = {str(k): int(v) for k, v in (policy.get("lanes") or {}).items()}
    free = {lane: max(0, quota.get(lane, 0) - counts.get(lane, 0)) for lane in LANES}
    elastic = max(0, int(policy.get("elastic") or 0))
    elastic_to = ""
    if elastic:
        for lane in (policy.get("elastic_priority") or []):
            if free.get(str(lane), 0) > 0:
                free[str(lane)] += elastic
                elastic_to = str(lane)
                break
    return {"quota": quota, "running": counts, "free": free,
            "elastic": elastic, "elastic_to": elastic_to}


def lane_open(items: list[dict[str, Any]], lane: str, root: Path = ROOT,
              item: dict[str, Any] | None = None) -> tuple[bool, str]:
    """派工前车道硬闸：配额 0 或已满就不许再起路（含 elastic 归属）。

    这是把 `safe_width`/车道配额接进真实派发路径的最小钩子：
    dispatcher 在 spawn 前调用，避免出现「audit 配额 0 却起了一路 audit」。
    `item` 传入候选时额外校验 orchestrate 保留席：非统筹任务不得占统筹 1/1。
    """
    lane = lane if lane in LANES else infer_lane({"lane": lane})
    if lane == "orchestrate" and item is not None and not is_coordinator_task(item):
        return False, "统筹车道只收统筹任务（交接/round 工具类请走 ops）"
    policy = load_policy(root)
    plan = lane_plan(policy, items)
    quota = int((plan["quota"] or {}).get(lane, 0))
    if quota <= 0:
        return False, f"车道 {lane} 配额 0"
    used = int((plan["running"] or {}).get(lane, 0))
    if used >= quota and not (plan.get("elastic_to") == lane and
                             used < quota + int(plan.get("elastic") or 0)):
        return False, f"车道 {lane} 已满 {used}/{quota}"
    return True, ""


def _busy_files(items: list[dict[str, Any]]) -> set[str]:
    busy: set[str] = set()
    for item in items:
        busy |= _files(item)
    return busy


def _overlap(files: set[str], busy: set[str]) -> set[str]:
    return {f for f in files if f in busy}


def assign(root: Path = ROOT, *, limit: int | None = None) -> dict[str, Any]:
    """按车道 → 文件 → 设备挑这一轮最多 N 路；不改队列、不启进程。"""
    policy = load_policy(root)
    items = _items(root)
    running = _running(items)
    lanes = lane_plan(policy, items)
    devices = load_devices(root)
    free = dict(lanes["free"])
    busy = _busy_files(running)
    cap = int(limit or min(int(policy["max_parallel"]) - len(running),
                           sum(free.values())))
    cap = max(0, cap)
    selected: list[dict[str, Any]] = []
    holds: list[dict[str, str]] = []
    # 统筹先选：没有统筹候选就明确报缺口，不拿研究硬顶。
    order = ["orchestrate", "research", "ops", "data", "audit", "docs"]
    for lane in order:
        if len(selected) >= cap:
            break
        if free.get(lane, 0) <= 0:
            continue
        for item in sorted(_pending(items), key=lambda i: (_priority(i), str(i.get("created_at") or ""))):
            if len(selected) >= cap or free.get(lane, 0) <= 0:
                break
            if any(s["task"] == str(item.get("id")) for s in selected):
                continue
            if infer_lane(item) != lane:
                continue
            files = _files(item)
            overlap = _overlap(files, busy)
            if overlap:
                holds.append({"task": str(item.get("id")), "reason":
                              f"文件与在跑/已选冲突：{','.join(sorted(overlap))}"})
                continue
            need = task_need(item)
            fit = [(d, device_fit(d, lane, need)) for d in devices]
            online = [(d, why) for d, (ok, why) in fit if ok]
            if not online:
                holds.append({"task": str(item.get("id")), "reason":
                              f"没有可用设备：{'; '.join(f'{d.id}:{why}' for d, (_, why) in fit)}"})
                continue
            device = online[0][0]
            selected.append({
                "slot": len(selected) + 1,
                "task": str(item.get("id") or ""),
                "title": str(item.get("title") or "")[:90],
                "lane": lane,
                "lane_label": LANE_LABEL.get(lane, lane),
                "device": device.id,
                "device_name": device.name,
                "need": list(need),
                "files": sorted(files),
                "accept": "；".join(str(x) for x in (item.get("accept") or []))[:300],
                "capsule_cmd": f"python ops/worklog.py capsule {item.get('id')}",
                "checkpoint_cmd": (f"python ops/worklog.py checkpoint {item.get('id')} "
                                   f"--phase <phase> --did \"<done>\" --next \"<next action>\""),
                "sync_cmd": (
                    f"python ops/collab.py dispatch --device {device.id} --tasks {item.get('id')}"
                    if device.transport != "local" else ""
                ),
            })
            busy |= files
            free[lane] = max(0, free.get(lane, 0) - 1)
    gaps = []
    if free.get("orchestrate", 0) > 0 and not any(s["lane"] == "orchestrate" for s in selected):
        gaps.append("orchestrate")
    if free.get("research", 0) > 0 and not any(s["lane"] == "research" for s in selected):
        gaps.append("research")
    return {
        "at": _now(),
        "policy_max": policy["max_parallel"],
        "running": len(running),
        "cap": cap,
        "lanes": lanes,
        "devices": [{"id": d.id, "name": d.name, "online": d.online,
                     "capabilities": list(d.capabilities), "lanes": list(d.lanes),
                     "note": d.note} for d in devices],
        "selected": selected,
        "holds": holds[:12],
        "lane_gaps": gaps,
    }


def apply_lanes(root: Path = ROOT) -> dict[str, Any]:
    """把推断出的 lane 写回队列；缺失的补上，显式 orchestrate 但非统筹的改判。"""
    path = root / "ops" / "queue.json"
    data = _read_json(path, {})
    changed: list[str] = []
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        current = str(item.get("lane") or "").strip().lower()
        if current == "orchestrate" and not is_coordinator_task(item):
            lane = infer_lane(item)
            item["lane"] = lane
            changed.append(f"{item.get('id')}:{lane}")
            continue
        if current in LANES:
            continue
        lane = infer_lane(item)
        item["lane"] = lane
        changed.append(f"{item.get('id')}:{lane}")
    _write_json(path, data)
    return {"changed": changed}


def lane_overquota(policy: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐车道比对名义配额：running 超过 `slot_policy.lanes` 的车道记 warn（q-870，只读）。

    口径说明：只比 `slot_policy.json` 的**名义配额**，不把 elastic 加位算进去。
    elastic 是「合计 8 路」的缓冲，`lane_plan` 每次会把它分给第一个有空位的车道；
    如果这里也吃 elastic，同一个 8 路占用换个车道就「不超」了——那正是要抓的
    静默错配：某车道 4~5 路在跑、配额 1，却因为弹性缓冲看起来合规。
    返回的每条形如 `{kind: lane_over_quota, severity: warn, lane, running, quota,
    excess, tasks, detail, mitigation}`；不超配的车道不产出条目。
    """
    quota = {str(k): max(0, int(v)) for k, v in (policy.get("lanes") or {}).items()}
    by_lane: dict[str, list[str]] = {}
    for item in _running(items):
        by_lane.setdefault(infer_lane(item), []).append(str(item.get("id") or "?"))
    risks: list[dict[str, Any]] = []
    for lane in LANES:
        ids = by_lane.get(lane) or []
        q = quota.get(lane, 0)
        if len(ids) <= q:
            continue
        risks.append({
            "kind": "lane_over_quota",
            "severity": "warn",
            "lane": lane,
            "running": len(ids),
            "quota": q,
            "excess": len(ids) - q,
            "tasks": ids,
            "detail": f"车道 {lane} 在跑 {len(ids)} 路，名义配额 {q}，超 {len(ids) - q}"
                      f"（{', '.join(ids)}）；elastic 加位不计入此判定",
            "mitigation": f"把 {lane} 多出的任务改派到有空位的车道，或显式调 ops/slot_policy.json；"
                          "本审计只读，不动队列",
        })
    return risks


def capacity(root: Path = ROOT) -> dict[str, Any]:
    base = S.capacity(root)
    devices = load_devices(root)
    online = [d for d in devices if d.online]
    # swarm 的 lane 计数只认显式 lane，且未声明一律算 research；统一层按 collab
    # 的推断口径重算，避免 `capacity` 显示「orchestrate 空位 1」而实际统筹已满。
    lanes = lane_plan(load_policy(root), _items(root))
    return {
        **base,
        "lanes": lanes,
        "devices": [{"id": d.id, "name": d.name, "online": d.online,
                     "free": d.max_parallel if d.online else 0,
                     "capabilities": list(d.capabilities), "lanes": list(d.lanes)} for d in devices],
        "online_devices": len(online),
    }


def audit(root: Path = ROOT) -> dict[str, Any]:
    base = S.audit(root)
    devices = load_devices(root)
    online = [d for d in devices if d.online]
    items = _items(root)
    coordinators = [i for i in _running(items) if infer_lane(i) == "orchestrate"]
    risks = [r for r in (base.get("risks") or [])
             if not (r.get("kind") == "coordinator_absent" and coordinators)]
    if len(online) <= 1:
        risks.append({
            "kind": "device_single_point", "severity": "critical",
            "detail": f"只有 {len(online)} 台在线设备（{', '.join(d.id for d in online) or '无'}）；"
                      "换设备/换厂商后没有第二台可接手",
            "mitigation": "把仓库同步到第二台设备并跑通 pytest；collab_devices.json 置 online",
        })
    if online and not any("shell" in d.capabilities for d in online):
        risks.append({
            "kind": "device_shell_gap", "severity": "critical",
            "detail": "在线设备没有一台声明 shell 能力；代码任务无法验证",
            "mitigation": "给至少一台设备补 shell 能力并跑通 pytest",
        })
    base_line = current_baseline(root)
    risks.extend(lane_overquota(load_policy(root), items))
    if base_line["rc"] == 2:
        prod, conf = base_line.get("produced"), base_line.get("confirmed")
        if prod and conf:
            detail = f"导出 {prod['bundle_id']} 与已确认 {conf['bundle_id']} 不是同一包"
        elif prod:
            detail = f"{prod['bundle_id']} 已导出但没有任何回执"
        else:
            detail = f"只有回执 {conf['bundle_id']}，本机没有导出包（不是导出端？）"
        risks.append({
            "kind": "baseline_drift", "severity": "warn", "detail": detail,
            "mitigation": "python ops/collab.py baseline 看 rc；rc=2 先让导入端 import+verify 回传回执再派工",
        })
    critical = [r for r in risks if r.get("severity") == "critical"]
    return {
        **base, "risks": risks, "verdict": "critical" if critical else ("warn" if risks else "ok"),
        "coordinator": [str(i.get("id")) for i in coordinators],
        "devices": [{"id": d.id, "online": d.online, "capabilities": list(d.capabilities)} for d in devices],
    }


def peers(root: Path = ROOT) -> list[dict[str, Any]]:
    """已导入到本机的其他设备快照（只读 receipt，不假装实时在线）。"""
    base = root / "data" / "collab" / "inbox"
    out: list[dict[str, Any]] = []
    for receipt in sorted(base.glob("*/repo/data/collab/import_receipt.json")):
        data = _read_json(receipt, {})
        if isinstance(data, dict) and data.get("bundle_id"):
            out.append({
                "bundle_id": data.get("bundle_id"),
                "device_id": data.get("device_id"),
                "device_name": data.get("device_name"),
                "imported_at": data.get("imported_at"),
                "source_head": data.get("source_head"),
                "tasks": data.get("tasks") or [],
                "inbox": str(receipt.parents[3]),
            })
    return out


def status(root: Path = ROOT) -> dict[str, Any]:
    policy = load_policy(root)
    items = _items(root)
    lanes = lane_plan(policy, items)
    current = _read_json(root / "data" / "rounds" / "current.json", {})
    devices = load_devices(root)
    running = _running(items)
    coordinators = [str(i.get("id")) for i in running if infer_lane(i) == "orchestrate"]
    return {
        "at": _now(),
        "root": str(root),
        "round": current if isinstance(current, dict) else {},
        "coordinator": coordinators,
        "peers": peers(root),
        "policy_max": policy["max_parallel"],
        "lanes": lanes,
        "devices": [{"id": d.id, "name": d.name, "online": d.online,
                     "capabilities": list(d.capabilities), "lanes": list(d.lanes),
                     "note": d.note} for d in devices],
        "running": [{"task": str(i.get("id")), "lane": infer_lane(i),
                     "title": str(i.get("title") or "")[:80]} for i in running],
        "pending": len(_pending(items)),
        "baseline": current_baseline(root),
        "queue": {"in_progress": len(running), "pending": len(_pending(items)),
                  "done": sum(1 for i in items if str(i.get("status") or "") == "done")},
    }


def handoff(task: str, root: Path = ROOT) -> dict[str, Any]:
    return W.resume_packet(task, root=root)


# ------------------------------------------------------------------ 可接手验证

# 导入副本能不能接活的三个硬门槛；tests 子集只选「不依赖行情数据」的两份，
# 保证在只有代码子集的 bundle 副本里也能跑绿。
VERIFY_TESTS = ("tests/test_worklog.py", "tests/test_collab_transport.py")
VERIFY_HEAD_UNKNOWN = {"", "未知", "none", "null", "unknown", "-", "—", "?"}


def _baseline_check(root: Path) -> dict[str, Any]:
    path = Path(root) / ".collab_baseline.json"
    if not path.exists():
        return {"name": "基线 .collab_baseline.json", "ok": False,
                "detail": "缺基线：文件不存在（bundle 导入才会写）"}
    data = _read_json(path, {})
    head = str(data.get("head") or "").strip() if isinstance(data, dict) else ""
    if head.lower() in VERIFY_HEAD_UNKNOWN:
        return {"name": "基线 .collab_baseline.json", "ok": False,
                "detail": f"缺基线：head 为空（{head or '空'}）"}
    return {"name": "基线 .collab_baseline.json", "ok": True, "detail": f"head={head}"}


def _pick_verify_task(items: list[dict[str, Any]]) -> str:
    running = _running(items)
    if running:
        return str(running[0].get("id") or "")
    pending = sorted(_pending(items),
                     key=lambda i: (_priority(i), str(i.get("created_at") or "")))
    return str(pending[0].get("id") or "") if pending else ""


def _handoff_check(root: Path, task: str) -> dict[str, Any]:
    name = f"接手胶囊 HEAD（{task or '无任务'}）"
    if not task:
        return {"name": name, "ok": False, "detail": "缺任务：队列里没有可验证的任务号"}
    try:
        packet = W.resume_packet(task, root=root)
    except Exception as exc:  # noqa: BLE001 —— 胶囊读不出来就是接不了手
        return {"name": name, "ok": False, "detail": f"handoff 失败：{exc}"}
    ws = packet.get("workspace") or {}
    head = str(ws.get("head") or "").strip()
    source = str(ws.get("head_source") or "none")
    if head.lower() in VERIFY_HEAD_UNKNOWN:
        return {"name": name, "ok": False,
                "detail": f"HEAD 未知（来源 {source}）：既没有 .git，也没有基线"}
    return {"name": name, "ok": True, "detail": f"HEAD={head}（来源 {source}）"}


def _run_pytest(root: Path, files: list[str] | tuple[str, ...]) -> tuple[int, str]:
    missing = [f for f in files if not (Path(root) / f).is_file()]
    if missing:
        return 1, "缺测试：文件缺失 " + "、".join(missing)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", *files, "-q"],
            cwd=str(root), capture_output=True, text=True, errors="replace", timeout=900,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, f"无法运行 pytest：{exc}"
    tail = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    return proc.returncode, (tail[-1] if tail else "无 pytest 输出")


def _write_baseline(root: Path) -> bool:
    """本机仓首次验证时补一份基线快照；只从真实 git HEAD 取，不编造。"""
    ws = W.workspace_state(root)
    head = str(ws.get("head") or "").strip()
    if str(ws.get("head_source") or "") != "git" or not head:
        return False
    _write_json(Path(root) / ".collab_baseline.json", {
        "schema": 1, "head": head, "branch": str(ws.get("branch") or ""),
        "source_device": "local", "bundle_id": "local-baseline",
        "imported_at": _now(),
        "note": "本机 git 基线快照；有 .git 时 worklog 仍优先 git，不用它当祖先",
    })
    return True


def verify(root: Path = ROOT, *, task: str = "", run_tests: bool = True,
           test_runner: Any = None, write_baseline: bool = False) -> dict[str, Any]:
    """导入副本「可接手」三步门槛：基线 head / 胶囊 HEAD / pytest 子集。

    只读；唯一例外是显式 `write_baseline=True` 时给本机仓补一份基线快照。
    返回 `rc`：0=三项全绿，1=任一项缺（`detail` 写明缺哪项）。
    """
    root = Path(root)
    if write_baseline and not _baseline_check(root)["ok"]:
        _write_baseline(root)
    checks = [_baseline_check(root)]
    task = task or _pick_verify_task(_items(root))
    checks.append(_handoff_check(root, task))
    if run_tests:
        runner = test_runner or _run_pytest
        rc, detail = runner(root, list(VERIFY_TESTS))
        ok = int(rc) == 0
        if ok and "passed" not in detail:
            detail = f"{detail}｜passed"
        checks.append({"name": "pytest 子集 " + " ".join(VERIFY_TESTS), "ok": ok,
                       "detail": detail})
    else:
        checks.append({"name": "pytest 子集", "ok": True, "detail": "已跳过（--no-tests）"})
    ok = all(c["ok"] for c in checks)
    failed = [c["name"] for c in checks if not c["ok"]]
    return {"at": _now(), "root": str(root), "task": task, "checks": checks,
            "ok": ok, "rc": 0 if ok else 1, "failed": failed,
            "verdict": "可接手" if ok else "不可接手"}


def manifest(root: Path = ROOT, *, limit: int | None = None) -> dict[str, Any]:
    plan = assign(root, limit=limit)
    return {"at": plan["at"], "max_agents": len(plan["selected"]),
            "workers": plan["selected"], "assign": plan, "audit": audit(root)}


# --------------------------------------------------------- 当前基线（单一真值）

# 实测（2026-12-08 01:2x）：peers 报 bundle-20261207T234845、devices 备注里是
# bundle-20261208T010035、报告正文写 bundle-20261208T011351——三条命令三个 id，
# 谁都不是「全队现在该跑在哪」。这里只从落盘产物派生，不人工填、不写现场文件：
#   produced  = data/collab/export/*.zip 里 manifest.created_at 最新的那个包
#   confirmed = 导入回执（inbox/import_receipt.json）与云主机回传 receipt.md 的 at 最新者
# 同包 → rc=0；产出了却没回执 / 回执落后 → rc=2（漂移）；两边都空 → rc=1。
BUNDLE_RE = re.compile(r"bundle-\d{8}T\d{6}")


def _at(value: Any) -> datetime | None:
    """宽松解析时间；带时区的统一折成本机本地时间再去掉 tz，避免 naive/aware 比较炸。"""
    text = str(value or "").strip().replace("Z", "+00:00")
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def _sort_at(row: dict[str, Any]) -> tuple[bool, datetime]:
    dt = _at(row.get("at"))
    return (dt is not None, dt or datetime.min)


def _export_bundles(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = root / "data" / "collab" / "export"
    for path in sorted(base.glob("*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            continue
        if not isinstance(manifest, dict) or not manifest.get("bundle_id"):
            continue
        rows.append({"kind": "export", "bundle_id": str(manifest["bundle_id"]),
                     "head": str(manifest.get("head") or ""),
                     "at": str(manifest.get("created_at") or ""),
                     "source": path.name})
    return rows


def _parse_receipt_md(name: str, text: str) -> list[dict[str, Any]]:
    """回传 receipt.md 的两种写法都认：`- bundle: bundle-…` 与 `- bundle：bundle-…（sha…）`。"""
    bundle, at, head = "", "", ""
    for line in text.splitlines():
        body = line.strip().lstrip("-").strip().replace("：", ":")
        low = body.lower()
        if low.startswith("bundle"):
            m = BUNDLE_RE.search(body)
            if m:
                bundle = m.group(0)
        elif low.startswith("source_head:") and not head:
            head = body.split(":", 1)[-1].strip()
        elif low.startswith("at:") and not at:
            at = body.split(":", 1)[-1].strip()
    if not bundle:
        return []
    return [{"kind": "vm_receipt", "bundle_id": bundle, "head": head, "at": at, "source": name}]


def _receipt_texts(root: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    base = root / "data" / "collab" / "receipts"
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".md":
            try:
                out.append((path.name, path.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                continue
        elif path.suffix == ".zip":
            try:
                with zipfile.ZipFile(path) as zf:
                    for name in zf.namelist():
                        if name.endswith(".md"):
                            out.append((f"{path.name}:{name}",
                                        zf.read(name).decode("utf-8", "replace")))
            except (OSError, zipfile.BadZipFile, RuntimeError):
                continue
    return out


def _receipt_bundles(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = root / "data" / "collab" / "inbox"
    for receipt in sorted(base.glob("*/repo/data/collab/import_receipt.json")):
        data = _read_json(receipt, {})
        if isinstance(data, dict) and data.get("bundle_id"):
            rows.append({"kind": "import", "bundle_id": str(data["bundle_id"]),
                         "head": str(data.get("source_head") or ""),
                         "at": str(data.get("imported_at") or ""),
                         "source": f"{data.get('device_id') or '?'}/{receipt.parents[3].name}"})
    for name, text in _receipt_texts(root):
        rows.extend(_parse_receipt_md(name, text))
    return rows


def _pick_latest(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return sorted(rows, key=_sort_at, reverse=True)[0]


def _local_copy(root: Path) -> dict[str, Any] | None:
    """本机副本自己在哪版（导入端写的 .collab_baseline.json）。只展示，不参与 rc 判定。

    有 `.git` 的机器以 git HEAD 为准，这份文件只是无 git 时的回落（甚至可能是
    `verify --write-baseline` 写的 `local-baseline` 占位），这时不展示，免得说
    「本机副本停在 local-baseline」误导人。
    """
    if (Path(root) / ".git").exists():
        return None
    data = _read_json(Path(root) / ".collab_baseline.json", {})
    if not (isinstance(data, dict) and data.get("bundle_id")):
        return None
    if str(data["bundle_id"]) == "local-baseline":
        return None
    return {"bundle_id": str(data["bundle_id"]), "head": str(data.get("head") or ""),
            "at": str(data.get("imported_at") or ""), "source": ".collab_baseline.json"}


def current_baseline(root: Path = ROOT) -> dict[str, Any]:
    produced = _pick_latest(_export_bundles(root))
    confirmed = _pick_latest(_receipt_bundles(root))
    local = _local_copy(root)
    drift = bool(produced and confirmed and produced["bundle_id"] != confirmed["bundle_id"])
    behind: int | None = None
    if drift:
        a, b = _at(produced.get("at")), _at(confirmed.get("at"))
        if a and b:
            behind = int(round((a - b).total_seconds() / 60))
    if produced and confirmed and not drift:
        rc, verdict = 0, "对齐（同一包）"
    elif produced or confirmed:
        rc = 2
        verdict = "漂移" if drift else ("导出未确认" if produced else "只有回执")
    else:
        rc, verdict = 1, "无基线"
    return {"at": _now(), "produced": produced, "confirmed": confirmed,
            "local_copy": local, "drift": drift, "behind_minutes": behind,
            "rc": rc, "verdict": verdict}


def _baseline_line(payload: dict[str, Any]) -> str:
    prod, conf = payload.get("produced"), payload.get("confirmed")
    local = payload.get("local_copy")
    if not prod and not conf and not local:
        return "当前基线：无（既没有导出包也没有回执）"
    parts = []
    if prod:
        parts.append(f"导出 {prod['bundle_id']}（{prod['at'] or '无时间'}，head {prod['head'] or '?'}）")
    if conf:
        parts.append(f"已确认 {conf['bundle_id']}（{conf['at'] or '无时间'}）")
    if not prod and not conf:
        tail = (f"本机副本 {local['bundle_id']}（head {local['head'] or '?'}）；"
                "本机没有导出包/回执，不能判全队基线")
        return "当前基线：" + tail
    if local and prod and local["bundle_id"] != prod["bundle_id"]:
        parts.append(f"本机副本仍停在 {local['bundle_id']}（head {local['head'] or '?'}）")
    if payload["rc"] == 0:
        tail = "同一包"
    elif payload["drift"]:
        tail = (f"漂移 {payload['behind_minutes']} 分钟：新包已产出但回执还是旧的"
                if payload.get("behind_minutes") is not None
                else "漂移：新包已产出但回执还是旧的（时间不可比）")
    else:
        tail = "导出端还没见到对应回执"
    return "当前基线：" + "｜".join(parts) + "｜" + tail


def _render_baseline(payload: dict[str, Any]) -> str:
    prod, conf = payload.get("produced"), payload.get("confirmed")
    lines = [f"当前基线｜{payload['at']}｜{payload['verdict']}（rc={payload['rc']}）",
             "导出端（本机最新包）：" + (f"{prod['bundle_id']}｜head={prod['head'] or '?'}"
                                       f"｜{prod['at'] or '无时间'}｜{prod['source']}"
                                       if prod else "无"),
             "已确认（回执）：" + (f"{conf['bundle_id']}｜head={conf['head'] or '?'}"
                                  f"｜{conf['at'] or '无时间'}｜{conf['source']}"
                                  if conf else "无"),
             "本机副本：" + (f"{lcl['bundle_id']}｜head={lcl['head'] or '?'}"
                            f"｜收到 {lcl['at'] or '无时间'}"
                            if (lcl := payload.get("local_copy")) else
                            "无（本机不是导入副本，或没写过基线）")]
    lines.append(_baseline_line(payload))
    if payload["rc"] == 0:
        lines.append("结论：peers/devices/报告 三处显示的当前基线就是这一个 bundle（rc=0）")
    elif payload["drift"]:
        lines.append("结论：先在新包导入端（云主机）跑 collab.py import + verify，回传回执后 rc 才会归零；"
                     "在此之前按旧回执派工等于派在上一版代码上")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI 渲染

def _render_status(payload: dict[str, Any]) -> str:
    lines = [f"协作状态｜{payload['at']}｜policy max={payload['policy_max']}"]
    round_info = payload.get("round") or {}
    lines.append(f"轮次：{round_info.get('round') or '无'}｜status={round_info.get('status') or '无'}")
    lines.append(f"统筹任务：{','.join(payload.get('coordinator') or []) or '无'}")
    lanes = payload.get("lanes") or {}
    lines.append("车道：")
    for lane in LANES:
        q = (lanes.get("quota") or {}).get(lane, 0)
        r = (lanes.get("running") or {}).get(lane, 0)
        f = (lanes.get("free") or {}).get(lane, 0)
        lines.append(f"  {LANE_LABEL.get(lane, lane)} {r}/{q}｜空位 {f}")
    lines.append("设备：")
    for d in payload.get("devices") or []:
        lines.append(f"  {d['id']} {d['name']} {'在线' if d['online'] else '离线'}"
                     f"｜{'/'.join(d['capabilities'])}｜lanes={'/'.join(d['lanes'])}")
    lines.append("在跑：")
    for r in payload.get("running") or []:
        lines.append(f"  {r['task']} [{LANE_LABEL.get(r['lane'], r['lane'])}] {r['title']}")
    if payload.get("baseline"):
        lines.append(_baseline_line(payload["baseline"]))
    for peer in payload.get("peers") or []:
        lines.append(f"历史快照（导入回执，非当前基线）：{peer.get('device_name') or peer.get('device_id')}"
                     f"｜{peer.get('bundle_id')}｜{peer.get('imported_at')}")
    lines.append(f"待办 {payload['pending']}｜完成 {payload['queue']['done']}")
    return "\n".join(lines)


def _render_assign(payload: dict[str, Any]) -> str:
    lines = [f"派工清单｜可派 {len(payload['selected'])} 路｜在跑 {payload['running']}"
             f"｜上限 {payload['policy_max']}"]
    for w in payload["selected"]:
        lines.append(f"  {w['slot']}. {w['task']} [{w['lane_label']}] → {w['device']}"
                     f"｜{w['title'][:60]}")
        lines.append(f"     capsule: {w['capsule_cmd']}")
        if w.get("sync_cmd"):
            lines.append(f"     sync: {w['sync_cmd']}")
    for h in payload.get("holds") or []:
        lines.append(f"  - 挡：{h['task']}｜{h['reason']}")
    if payload.get("lane_gaps"):
        lines.append("车道缺口：" + "、".join(LANE_LABEL.get(x, x) for x in payload["lane_gaps"]))
    return "\n".join(lines)


def _render_audit(payload: dict[str, Any]) -> str:
    lines = [f"协作单点审计：{payload['verdict']}｜风险 {len(payload['risks'])} 条"]
    for r in payload["risks"]:
        lines.append(f"- [{r.get('severity')}] {r.get('kind')}：{r.get('detail')}")
    lines.append("设备：" + "、".join(f"{d['id']}({'在线' if d['online'] else '离线'})"
                                   for d in payload.get("devices") or []))
    return "\n".join(lines)


def _render_verify(payload: dict[str, Any]) -> str:
    lines = [f"可接手验证｜{payload['root']}｜任务 {payload['task'] or '无'}"]
    for i, c in enumerate(payload["checks"], 1):
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"[{mark}] {i}. {c['name']}｜{c['detail']}")
    if payload["ok"]:
        lines.append("结论：可接手（rc=0）")
    else:
        lines.append(f"结论：不可接手（rc=1）｜缺：{'、'.join(payload['failed'])}")
    return "\n".join(lines)


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨设备多智能体协同唯一入口")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("status", "capacity", "lanes", "devices", "peers", "assign", "audit",
                 "manifest", "handoff", "baseline"):
        p = sub.add_parser(name)
        p.add_argument("task", nargs="?", default="")
        p.add_argument("--json", action="store_true")
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--root", default="")
    pe = sub.add_parser("export")
    pe.add_argument("--out", default="")
    pe.add_argument("--tasks", default="")
    pe.add_argument("--json", action="store_true")
    pe.add_argument("--root", default="")
    pi = sub.add_parser("import")
    pi.add_argument("--source", required=True)
    pi.add_argument("--dest", default="")
    pi.add_argument("--device-id", default="imported")
    pi.add_argument("--device-name", default="")
    pi.add_argument("--json", action="store_true")
    pi.add_argument("--root", default="")
    p = sub.add_parser("apply-lanes")
    p.add_argument("--json", action="store_true")
    p.add_argument("--root", default="")
    pv = sub.add_parser("verify", help="导入副本「可接手」三步门槛")
    pv.add_argument("--root", default="")
    pv.add_argument("--task", default="")
    pv.add_argument("--json", action="store_true")
    pv.add_argument("--no-tests", action="store_true")
    pv.add_argument("--write-baseline", action="store_true")
    pd = sub.add_parser("dispatch", help="给指定设备打远程工作包并记租约")
    pd.add_argument("--device", required=True)
    pd.add_argument("--tasks", default="")
    pd.add_argument("--limit", type=int, default=1)
    pd.add_argument("--ttl-min", type=int, default=120)
    pd.add_argument("--out", default="")
    pd.add_argument("--json", action="store_true")
    pd.add_argument("--root", default="")
    pl = sub.add_parser("leases", help="查看远程租约")
    pl.add_argument("--json", action="store_true")
    pl.add_argument("--root", default="")
    pr = sub.add_parser("recall", help="回收远程租约")
    pr.add_argument("packet", nargs="?", default="")
    pr.add_argument("--json", action="store_true")
    pr.add_argument("--root", default="")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve() if getattr(args, "root", "") else ROOT

    if args.cmd == "verify":
        payload = verify(root, task=args.task, run_tests=not args.no_tests,
                         write_baseline=args.write_baseline)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_verify(payload))
        return int(payload["rc"])

    if args.cmd == "export":
        from ops import collab_transport as T
        tasks = [x.strip() for x in (args.tasks or "").split(",") if x.strip()]
        payload = T.build_bundle(root, Path(args.out) if args.out else None, tasks=tasks)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else T._render(payload))
        return 0
    if args.cmd == "import":
        from ops import collab_transport as T
        payload = T.import_bundle(args.source, root,
                                  dest=Path(args.dest) if args.dest else None,
                                  device_id=args.device_id,
                                  device_name=args.device_name)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else T._render(payload))
        return 0
    if args.cmd == "dispatch":
        payload = dispatch_remote(
            root, device=args.device, tasks=[x for x in args.tasks.split(",") if x.strip()],
            limit=args.limit, ttl_min=args.ttl_min, out=args.out or None)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        elif payload.get("rc") == 0:
            print(f"远程工作包｜{payload['packet_id']}｜设备 {payload['device']}"
                  f"｜任务 {','.join(payload['tasks'])}")
            print(f"zip：{payload['bundle']}｜{payload['bundle_bytes']} 字节"
                  f"｜到期 {payload['expires_at']}")
            for step in payload.get("next") or []:
                print(f"- {step}")
            for row in payload.get("rejected") or []:
                print(f"  挡：{row['task']}｜{row['reason']}")
        else:
            print(f"REFUSED｜{payload.get('error')}")
            for row in payload.get("rejected") or []:
                print(f"  挡：{row['task']}｜{row['reason']}")
        return 0 if payload.get("rc") == 0 else 1
    if args.cmd == "leases":
        leases = load_leases(root)
        if args.json:
            print(json.dumps(leases, ensure_ascii=False, indent=2))
        else:
            active = active_remote_tasks(root)
            print(f"远程租约｜{len(leases)} 条｜有效任务 {len(active)} 个")
            for lease in leases:
                rows = [str(t) for t in (lease.get("tasks") or [])]
                mark = "有效" if any(t in active for t in rows) else "失效"
                print(f"  {lease.get('packet_id')}｜{lease.get('device')}｜{mark}｜"
                      f"{lease.get('status')}｜{','.join(rows)}｜"
                      f"到期 {lease.get('expires_at')}")
        return 0
    if args.cmd == "recall":
        payload = recall_remote(root, packet=args.packet)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else f"RECALL｜{payload['packet']}｜回收 {payload['recalled']} 条")
        return 0 if payload.get("rc") == 0 else 1
    if args.cmd == "baseline":
        payload = current_baseline(root)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_baseline(payload))
        return int(payload["rc"])
    if args.cmd == "status":
        payload = status(root)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_status(payload))
        return 0
    if args.cmd == "capacity":
        payload = capacity(root)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else S._render_capacity(payload))
        return 0
    if args.cmd == "lanes":
        payload = lane_plan(load_policy(root), _items(root))
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else "\n".join(f"{LANE_LABEL.get(k, k)}：占用 {payload['running'].get(k, 0)}"
                             f"/{payload['quota'].get(k, 0)}｜空位 {payload['free'].get(k, 0)}"
                             for k in LANES))
        return 0
    if args.cmd == "devices":
        payload = [d.__dict__ for d in load_devices(root)]
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_baseline_line(current_baseline(root)))
            print("\n".join(f"{d.id}｜{d.name}｜{'在线' if d.online else '离线'}｜"
                            f"{'/'.join(d.capabilities)}｜lanes={'/'.join(d.lanes)}"
                            f"｜{d.note}" for d in load_devices(root)))
        return 0
    if args.cmd == "peers":
        payload = peers(root)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_baseline_line(current_baseline(root)))
            print("\n".join(f"历史快照（导入回执，非当前基线）｜"
                            f"{p.get('device_name') or p.get('device_id')}｜"
                            f"{p.get('bundle_id')}｜{p.get('imported_at')}｜"
                            f"{','.join(p.get('tasks') or [])}" for p in payload))
        return 0
    if args.cmd == "assign":
        payload = assign(root, limit=args.limit)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_assign(payload))
        return 0
    if args.cmd == "audit":
        payload = audit(root)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_audit(payload))
        return 2 if payload["verdict"] == "critical" else 0
    if args.cmd == "manifest":
        payload = manifest(root, limit=args.limit)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else _render_assign(payload["assign"]))
        return 0
    if args.cmd == "handoff":
        if not args.task:
            ap.error("handoff 需要任务号，例如 python ops/collab.py handoff q-678")
        payload = handoff(args.task, root)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
              else W.render_capsule(payload))
        return 0
    payload = apply_lanes(root)
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json
          else f"已写 lane：{len(payload['changed'])} 条｜" + "、".join(payload["changed"][:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
