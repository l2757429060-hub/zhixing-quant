"""q-671：hl_weight 产物落盘从 974 行缩进改逐记录一行，锁住三件事。

1. 等价：`json.loads(新写法) == json.loads(旧文件)`，一个数字都不许变；
2. 行数预算：产物单独进闸 ≤ 200 行（生成物上额 2000），不再靠格式把批推到硬顶；
3. 重跑可合规：下一次重跑的一次性 diff（旧 974 行删除 + 新 N 行新增）单独作为
   生成物批仍是 PASS —— 用 `ops/commit_scale.evaluate()` 的真实口径判，不另写一份上限。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "strategy_lab" / "hl_weight")):
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_hl as hl  # noqa: E402

LANDED_JSON = ROOT / "reports" / "hl_weight_2026.json"
MAX_LINES = 200


def _commit_scale():
    spec = importlib.util.spec_from_file_location("q671_commit_scale", ROOT / "ops" / "commit_scale.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _landed_payload() -> dict:
    return json.loads(LANDED_JSON.read_text(encoding="utf-8"))


def test_dump_is_equivalent_to_landed_payload():
    payload = _landed_payload()
    text = hl.dump_one_line_per_record(payload)
    assert json.loads(text) == payload
    assert text.endswith("\n") and text.startswith("{\n")


def test_dump_shrinks_974_pretty_lines_to_budget():
    payload = _landed_payload()
    new_lines = len(hl.dump_one_line_per_record(payload).splitlines())
    old_lines = len(json.dumps(payload, ensure_ascii=False, indent=1).splitlines())
    assert old_lines == 974, f"落盘旧格式行数变了：{old_lines}"
    assert new_lines <= MAX_LINES, f"逐记录一行后仍有 {new_lines} 行，超出预算 {MAX_LINES}"


def test_no_single_line_explodes():
    payload = _landed_payload()
    longest = max(len(line) for line in hl.dump_one_line_per_record(payload).splitlines())
    assert longest < 6000, f"最长一行 {longest} 字符，已不是「一条记录一行」"


def test_artifact_batch_passes_scale_gate_alone():
    cs = _commit_scale()
    new_lines = len(hl.dump_one_line_per_record(_landed_payload()).splitlines())
    fresh = cs.evaluate([{"path": "reports/hl_weight_2026.json", "add": new_lines, "del": 0}])
    rerun = cs.evaluate([{"path": "reports/hl_weight_2026.json", "add": new_lines, "del": 974}])
    for res in (fresh, rerun):
        assert res["level"] == "PASS", res
        assert res["by_cat"]["artifact"]["lines"] <= 2000
