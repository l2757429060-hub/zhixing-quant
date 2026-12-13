# -*- coding: utf-8 -*-
"""tests/test_forward_runbook_timeout_probe.py — q-703 runbook 超时预算探针。

钉住的行为：
1. 分位数：线性插值（[10,20,30] 的 p50=20、p90=28），单值/空列表不崩；
2. 建议口径：p90×safety 且不低于 floor、向上取整到 30s；建议 ≥ 现默认时保持 300s；
3. 实测循环：每器连跑 runs 次、逐次计时、p50/p90 与状态如实落盘；
4. 超时/异常：run_step 内折成 NOT_READY，探针照样记下墙钟、不抛栈；
5. 汇总口径取 max(总轮 p90, 单器 p90)，不让一个慢器被总轮平均稀释；
6. 渲染与 --json --out 落盘，rc 语义（NOT_READY → 3）。
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_first_snapshot_runbook as rb  # noqa: E402
import forward_runbook_timeout_probe as tp  # noqa: E402

OPENED = {"verdict": "OPENED", "reason": "真实前瞻 1 条", "records_on_date": 1, "forward_on_date": 1}
AUDIT_PASS = {"status": "PASS", "coverage": {"with_bar": 5186, "total": 5192, "ratio": 0.9988}}
CONS_PASS = {"passed": True, "holdings": 30, "top_n": 30, "findings": []}


def _timed(mapping, sleep=0.0):
    calls = []

    def run(cmd, timeout):
        calls.append({"cmd": list(cmd), "timeout": timeout})
        name = Path(cmd[1]).name
        item = mapping[name]
        if sleep:
            import time as _t
            _t.sleep(sleep)
        if isinstance(item, Exception):
            raise item
        rc, payload = item
        return rc, json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload), ""

    run.calls = calls
    return run


def _all_pass():
    return {
        "forward_ledger_opening_audit.py": (0, OPENED),
        "audit_forward_snapshot.py": (0, AUDIT_PASS),
        "forward_snapshot_consistency.py": (0, CONS_PASS),
    }


def test_percentile_linear_interpolation():
    assert tp.percentile([10, 20, 30], 0.5) == 20
    assert math.isclose(tp.percentile([10, 20, 30], 0.9), 28.0)
    assert tp.percentile([7.5], 0.9) == 7.5
    assert math.isnan(tp.percentile([], 0.5))


def test_recommend_uses_floor_for_fast_fixture():
    rec = tp.recommend(2.0)
    assert rec["keep_default"] is False
    assert rec["candidate"] == 60  # max(8, 60) → 60
    assert rec["current_over_p90"] == 150.0


def test_recommend_scales_with_slow_step():
    rec = tp.recommend(25.0)  # 25×4 = 100 → 120
    assert rec["candidate"] == 120
    assert rec["keep_default"] is False


def test_recommend_keeps_default_when_candidate_reaches_it():
    rec = tp.recommend(80.0)  # 320 → 330 ≥ 300 保持默认
    assert rec["keep_default"] is True
    assert rec["candidate"] is None
    assert "保持" in rec["reason"]


def test_recommend_without_samples_keeps_default():
    rec = tp.recommend(float("nan"))
    assert rec["keep_default"] is True and "无有效耗时" in rec["reason"]


def test_measure_records_each_run_and_sums():
    timed = _timed(_all_pass(), sleep=0.005)
    payload = tp.measure(date="2026-12-04", runs=2, timed=timed)
    assert payload["runs"] == 2
    assert set(payload["per_step"]) == {"opening_audit", "audit_forward_snapshot",
                                        "snapshot_consistency"}
    for samples in payload["per_step"].values():
        assert len(samples) == 2 and all(v > 0 for v in samples)
    assert len(payload["per_run_total"]) == 2
    # 每轮合计 = 三器之和（runbook 是三器串行）
    for total, idx in zip(payload["per_run_total"], range(2)):
        parts = sum(payload["per_step"][n][idx] for n in payload["per_step"])
        assert math.isclose(total, parts, abs_tol=0.05)
    assert payload["statuses"]["opening_audit"] == [rb.PASS, rb.PASS]
    assert payload["any_not_ready"] is False


def test_measure_total_p90_is_max_of_step_p90_scope():
    # 造一个明显的慢器，确认建议口径不被「总轮平均」稀释
    timed = _timed(_all_pass(), sleep=0.02)
    payload = tp.measure(date="2026-12-04", runs=3, timed=timed)
    slow = payload["summary"]["audit_forward_snapshot"]["p90"]
    assert payload["recommend"]["p90"] >= slow


def test_measure_timeout_is_not_ready_and_still_timed():
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = subprocess.TimeoutExpired(cmd="x", timeout=1)
    payload = tp.measure(date="2026-12-08", runs=1, timeout=1, timed=_timed(mapping, sleep=0.01))
    assert payload["statuses"]["audit_forward_snapshot"] == [rb.NOT_READY]
    assert payload["any_not_ready"] is True
    assert payload["per_step"]["audit_forward_snapshot"][0] > 0


def test_measure_empty_steps_reports_error():
    assert tp.measure(date="2026-12-04", steps=[])["error"] == "NO_STEPS"


def test_render_and_main_json_out(tmp_path):
    out = tmp_path / "probe.json"
    mapping = _all_pass()
    mapping["forward_ledger_opening_audit.py"] = (1, {"verdict": "NOT_OPENED"})
    rc = tp.main(["--date", "2026-12-04", "--runs", "1", "--json", "--out", str(out)],
                 timed=_timed(mapping, sleep=0.005))
    assert rc == 3  # NOT_READY 时计时照给，但 rc 如实告知「当时判不了」
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["date"] == "2026-12-04" and data["runs"] == 1
    text = tp.render(data)
    assert "合计" in text and "建议" in text


def test_main_all_pass_rc0(tmp_path):
    rc = tp.main(["--date", "2026-12-04", "--runs", "1"], timed=_timed(_all_pass(), sleep=0.005))
    assert rc == 0
