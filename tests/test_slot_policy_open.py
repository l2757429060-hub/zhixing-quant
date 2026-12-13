"""车道全开的配置回归：六条车道都必须有配额，且总配额与 max_parallel 对齐。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "ops" / "slot_policy.json"
LANES = ("orchestrate", "research", "ops", "data", "audit", "docs")


def test_all_lanes_open_and_capacity_aligned() -> None:
    data = json.loads(POLICY.read_text(encoding="utf-8"))
    lanes = {str(k): int(v) for k, v in (data.get("lanes") or {}).items()}

    for lane in LANES:
        assert lanes.get(lane, 0) >= 1, f"车道 {lane} 配额未开"

    allocated = sum(lanes.values()) + int(data.get("elastic") or 0)
    assert allocated == int(data["max_parallel"]), (
        f"配额合计 {allocated} 与 max_parallel {data['max_parallel']} 不一致"
    )
    assert int(data["max_parallel"]) <= 8, "不得超过派工器硬上限 8"
