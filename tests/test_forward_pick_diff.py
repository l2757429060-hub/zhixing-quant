"""q-626：名单/分数逐位比对器的单测（合成夹具，不碰真实台账）。

比对器最容易骗自己的四种情形，各钉一例：
1. 少一只 → 必须 FAIL 并点名缺的 code（不能因为「前 19 位都对」判 PASS）；
2. 分数差 1e-3 → 必须 FAIL 并列两侧分数与相对差（不能四舍五入到两位就放过）；
3. 顺序错位 → 必须 FAIL（消费方按 rank 取 top-N，顺序变了名单就变了）；
4. 输入缺失 → NOT_READY（rc=3），不许把「读不到」写成「0 条重合」。
"""
from __future__ import annotations

import json

import pytest

from scripts import forward_pick_diff as fpd


def _codes(start: int, n: int = 20) -> list[str]:
    return [f"{start + i:06d}" for i in range(n)]


def _selection(codes, scores, signal_date="2026-12-07") -> dict:
    return {
        "timestamp": "2026-12-07_215853_000000",
        "evaluation_metadata": {"signal_date": signal_date, "point_in_time_complete": True},
        "consensus": [{"code": c, "name": f"票{c}", "composite_score": s}
                      for c, s in zip(codes, scores)],
    }


def _record(codes, scores, trade_date="2026-12-07") -> dict:
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": trade_date,
        "backfill": 0,
        "source_archive": "2026-12-07_215853_000000",
        "run_id": "run-test",
        "predictions": {"consensus": [
            {"rank": i + 1, "code": c, "name": f"票{c}", "composite_score": s}
            for i, (c, s) in enumerate(zip(codes, scores))]},
    }


def _write(tmp_path, name: str, payload) -> str:
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(p)


A = _codes(1)
S = [8.68 + i * 0.01 for i in range(20)]


def test_identical_20_of_20_passes(tmp_path):
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(A, S)]})
    res = fpd.diff(sel, snap)
    assert res.verdict == "PASS"
    assert res.rc == 0
    assert len(res.picks_sel) == len(res.picks_snap) == 20
    assert "VERDICT PASS" in fpd.render(res)


def test_one_missing_pick_fails_and_names_code(tmp_path):
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(A[:-1], S[:-1])]})
    res = fpd.diff(sel, snap)
    assert res.verdict == "FAIL" and res.rc == 1
    assert any("少 1 只" in m and A[-1] in m for m in res.missing)
    assert "FAIL" in fpd.render(res)


def test_score_gap_1e3_fails_with_relative_diff(tmp_path):
    bad = list(S)
    bad[5] += 1e-3
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(A, bad)]})
    res = fpd.diff(sel, snap)
    assert res.verdict == "FAIL"
    assert len(res.score_issues) == 1
    msg = res.score_issues[0]
    assert A[5] in msg and "相对差" in msg
    assert "少" not in msg and "位" not in msg


def test_order_shift_fails_even_with_same_set(tmp_path):
    swapped = list(A)
    swapped[2], swapped[3] = swapped[3], swapped[2]
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(swapped, S)]})
    res = fpd.diff(sel, snap)
    assert res.verdict == "FAIL"
    assert any("第 3 位" in m for m in res.order_issues)
    assert not res.missing and not res.extra


def test_missing_inputs_are_not_ready_rc3(tmp_path):
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(A, S)]})
    # 文件不存在
    r1 = fpd.diff(str(tmp_path / "nope.json"), snap)
    assert r1.verdict == "NOT_READY" and r1.rc == 3
    # 记录里没有 consensus
    empty = _record(A, S)
    empty["predictions"] = {"consensus": []}
    r2 = fpd.diff(sel, _write(tmp_path, "empty.json", {"version": 1, "records": [empty]}))
    assert r2.verdict == "NOT_READY" and "predictions.consensus" in r2.ready_error
    # 当日无记录（22:30 前的正常状态）
    r3 = fpd.diff(sel, snap, trade_date="2026-12-08")
    assert r3.verdict == "NOT_READY" and "2026-12-08" in r3.ready_error
    assert "不编造重合率" in fpd.render(r3)


def test_trade_date_mismatch_fails(tmp_path):
    sel = _write(tmp_path, "sel.json", _selection(A, S, signal_date="2026-12-07"))
    snap = _write(tmp_path, "snap.json", {"version": 1,
                                          "records": [_record(A, S, trade_date="2026-12-04")]})
    res = fpd.diff(sel, snap)
    assert res.verdict == "FAIL"
    assert "交易日不一致" in res.date_issue


def test_latest_selection_uses_timestamp_dirname(tmp_path):
    for name in ("2026-12-04_215853_654238", "2026-12-06_090000_000000"):
        d = tmp_path / name
        d.mkdir()
        (d / "selection.json").write_text("{}", encoding="utf-8")
    got = fpd.latest_selection(str(tmp_path))
    assert got.replace("\\", "/").split("/")[-2] == "2026-12-06_090000_000000"


def test_cli_exit_codes_and_json(tmp_path, capsys):
    sel = _write(tmp_path, "sel.json", _selection(A, S))
    snap = _write(tmp_path, "snap.json", {"version": 1, "records": [_record(A, S)]})
    assert fpd.main(["--selection", sel, "--snapshot", snap]) == 0
    capsys.readouterr()
    assert fpd.main(["--selection", sel, "--snapshot", snap, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "PASS" and out["counts"] == {"selection": 20, "snapshot": 20}
