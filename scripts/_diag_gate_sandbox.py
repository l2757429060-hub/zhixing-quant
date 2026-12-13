"""沙箱回放：在真实队列快照上压一条 files=[] 的在跑任务，复算 plan。

离线只读，不写生产队列/状态。用于验收 F-01 回归：一条未声明 files 的在跑任务
不得把其余可干候选永久挡下。修复前旧口径会全 hold，修复后候选照常进 launch。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, OPS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


orch = _load("orch_sb", "orchestrator.py")
data = json.loads((OPS / "queue.json").read_text(encoding="utf-8"))
items = data["items"]

# 压一条空 files 的伪造在跑任务（不写盘，只在内存快照上复算）
zombie = {"id": "q-ZOMBIE", "title": "空 files 模拟在跑", "priority": 9,
          "files": [], "accept": ["x"], "status": "in_progress",
          "claimed_by": "q-ZOMBIE", "claimed_at": datetime.now().isoformat(timespec="seconds")}
snapshot = [zombie] + [i for i in items if i.get("status") != "in_progress"]

now = datetime.now()
plan = orch.plan(
    snapshot, running_count=1, now=now, last_launch=None, launches_today=0,
    max_parallel=8, slot_tasks=[], assigned_at={},
)
print(f"verdict={plan['verdict']} reason={plan['reason']}")
print(f"launch={[j['id'] for j in plan['launch']]}")
for h in plan["hold"]:
    print(f"hold · {h['id']}: {h['reason']}")
print("结论：" + ("候选照常放出，空 files 在跑未连坐全队" if plan["launch"] else "候选仍被全挡（误判未修）"))
