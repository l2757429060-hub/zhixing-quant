"""密封留出集（research.holdout）测试。

覆盖：
- 区间标注如实性；
- panel/sealed 分离与 sealed 访问护栏（环境变量开关）；
- 封存产物 sha256 + 时间戳登记 manifest；
- 篡改/孤儿文件检出；
- 揭封报告只含通过/不通过 + 死因，不含细粒度分数；
- 静态密封性：训练/调参源码不引用 sealed 路径、不导入 research.holdout。
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import holdout


@pytest.fixture()
def tmp_base(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir(parents=True)
    (tmp_path / "reports").mkdir(parents=True)
    return tmp_path


def _seed_stock(data_root: Path, code: str, rows: list[dict]) -> None:
    board = data_root / code[:2]
    board.mkdir(parents=True, exist_ok=True)
    cols = holdout.PANEL_COLUMNS
    with (board / f"{code}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _rows() -> list[dict]:
    base = {
        "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0,
        "volume": 1_000_000, "amount": 10_000_000.0,
        "turnover": 1.2, "market_cap": 5_000_000_000.0,
    }
    out = []
    for d in ("2019-12-31", "2020-01-02", "2020-06-01", "2020-12-31", "2021-01-04"):
        out.append({"date": d, **base})
    return out


# ── 区间标注 ────────────────────────────────────────────────────────────


def test_interval_config_is_honest() -> None:
    iv = holdout.HOLDOUT_INTERVAL
    assert iv["start"] == "2020-01-01"
    assert iv["end"] == "2020-12-31"
    # 必须留痕：标注、核对口径、覆盖数据都不得为空
    assert iv["label"].strip()
    assert iv["caveat"].strip()
    assert iv["coverage"]["trading_days"] > 0
    assert iv["coverage"]["stocks_with_bars"] > 0
    # 若声称“未见”，必须附带核对范围与保留疑点，不得冒充绝对样本外
    assert "核对范围" in iv["caveat"]
    assert "疑点" in iv["caveat"]


# ── panel 面板 ───────────────────────────────────────────────────────────


def test_build_panel_filters_to_interval(tmp_base: Path) -> None:
    data_root = tmp_base / "data"
    _seed_stock(data_root, "600000", _rows())
    _seed_stock(data_root, "600004", _rows())

    info = holdout.build_panel(base=tmp_base)
    assert info["stocks"] == 2
    # 每票 2020 年内 3 条（2020-01-02 / 2020-06-01 / 2020-12-31）
    assert info["rows"] == 6

    panel_csv = tmp_base / "data" / "holdout" / "panel" / holdout.PANEL_CSV
    assert panel_csv.exists()
    with panel_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6
    assert all("2020-01-01" <= r["date"] <= "2020-12-31" for r in rows)
    assert not any(r["date"].startswith("2019") or r["date"].startswith("2021") for r in rows)
    assert {r["code"] for r in rows} == {"600000", "600004"}

    meta = json.loads((tmp_base / "data" / "holdout" / "panel" / "interval.json").read_text("utf-8"))
    assert meta["start"] == "2020-01-01"
    assert meta["label"]


# ── sealed 访问护栏 ─────────────────────────────────────────────────────


def test_sealed_blocked_without_reveal_env(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(holdout.REVEAL_ENV, raising=False)
    sealed = tmp_base / "data" / "holdout" / "sealed"
    sealed.mkdir(parents=True)
    with pytest.raises(PermissionError):
        holdout.load_manifest(sealed)


def test_sealed_accessible_with_reveal_env(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    sealed = tmp_base / "data" / "holdout" / "sealed"
    manifest = holdout.load_manifest(sealed)
    assert manifest["entries"] == []


# ── 封存 manifest ────────────────────────────────────────────────────────


def _demo_payload() -> dict:
    return {
        "month": "2020-12",
        "verdict": "fail",
        "death_cause": "示例死因：基线策略尚未接入密封留出集",
        # 细粒度指标只允许落在 sealed，不得进入揭封报告
        "metrics": {"annual_return": 0.1234, "sharpe": 1.45, "win_rate": 0.51},
    }


def test_seal_records_sha256_timestamp(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    entry = holdout.seal_result("2020-12", _demo_payload(), note="首次建库示例", base=tmp_base)

    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
    assert entry["size_bytes"] > 0
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", entry["sealed_at"])
    assert entry["note"] == "首次建库示例"
    assert entry["source"] == "research.holdout.seal_result"

    sealed = tmp_base / "data" / "holdout" / "sealed"
    manifest = holdout.load_manifest(sealed)
    assert len(manifest["entries"]) == 1
    saved = json.loads((sealed / entry["artifact"]).read_text("utf-8"))
    assert saved["death_cause"] == "示例死因：基线策略尚未接入密封留出集"

    entries, problems = holdout.verify_sealed(sealed)
    assert problems == []
    assert len(entries) == 1


def test_tampered_artifact_detected(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    entry = holdout.seal_result("2020-12", _demo_payload(), base=tmp_base)
    sealed = tmp_base / "data" / "holdout" / "sealed"
    (sealed / entry["artifact"]).write_text('{"verdict": "pass"}', encoding="utf-8")

    _, problems = holdout.verify_sealed(sealed)
    assert any("哈希不一致" in p for p in problems)


def test_orphan_file_detected(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    holdout.seal_result("2020-12", _demo_payload(), base=tmp_base)
    sealed = tmp_base / "data" / "holdout" / "sealed"
    (sealed / "ghost.json").write_text("{}", encoding="utf-8")

    _, problems = holdout.verify_sealed(sealed)
    assert any("未登记文件 ghost.json" in p for p in problems)


# ── 揭封报告 ────────────────────────────────────────────────────────────


def test_reveal_report_hides_granular_scores(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    holdout.seal_result("2020-12", _demo_payload(), base=tmp_base)

    out = holdout.reveal("2020-12", base=tmp_base)
    assert out["verdict"] == "不通过"
    assert "基线策略尚未接入密封留出集" in out["death_cause"]

    report = Path(out["report"]).read_text("utf-8")
    assert "不通过" in report
    # 细粒度分数与指标名不得出现在揭封报告中
    for banned in ("annual_return", "sharpe", "win_rate", "0.1234", "1.45", "0.51"):
        assert banned not in report, f"揭封报告泄露细粒度信息：{banned}"


def test_reveal_missing_result_is_fail(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    out = holdout.reveal("2020-12", base=tmp_base)
    assert out["verdict"] == "不通过"
    assert "缺失" in out["death_cause"]
    report = Path(out["report"]).read_text("utf-8")
    assert "不通过" in report


def test_reveal_report_binds_artifact_sha_and_evaluated_at(
    tmp_base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """报告头必须绑定它引用的那一版产物（q-113 / 2026-12 账实矛盾）。"""
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    payload = {
        "month": "2020-12", "verdict": "fail", "death_cause": "示例死因",
        "metrics": {"x": 1},
        "meta": {"evaluated_at": "2020-12-05T23:53:30+08:00"},
    }
    entry = holdout.seal_result("2020-12", payload, base=tmp_base)
    out = holdout.reveal("2020-12", base=tmp_base)

    report = Path(out["report"]).read_text("utf-8")
    assert entry["sha256"] in report
    assert f"size_bytes：{entry['size_bytes']}" in report
    assert "2020-12-05T23:53:30+08:00" in report
    assert out["artifact_sha256"] == entry["sha256"]
    assert out["size_bytes"] == entry["size_bytes"]
    assert out["evaluated_at"] == "2020-12-05T23:53:30+08:00"


def test_reveal_marks_revealed_even_with_integrity_problems(
    tmp_base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """有问题也照常标记，不再回到「报告已公开、manifest 仍 revealed=false」。"""
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    entry = holdout.seal_result("2020-12", _demo_payload(), base=tmp_base)
    sealed = tmp_base / "data" / "holdout" / "sealed"
    (sealed / "ghost.json").write_text("{}", encoding="utf-8")

    out = holdout.reveal("2020-12", base=tmp_base)
    assert out["problems"]
    assert out["revealed"] is True
    manifest = holdout.load_manifest(sealed)
    current = next(e for e in manifest["entries"] if e["artifact"] == entry["artifact"])
    assert current["revealed"] is True
    assert current["revealed_at"]


def test_reveal_mark_failure_is_not_silent(
    tmp_base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    holdout.seal_result("2020-12", _demo_payload(), base=tmp_base)

    def _boom(*_a, **_k):
        raise RuntimeError("mark_revealed 失败")

    monkeypatch.setattr(holdout, "mark_revealed", _boom)
    with pytest.raises(RuntimeError, match="mark_revealed 失败"):
        holdout.reveal("2020-12", base=tmp_base)


def test_reveal_pass_path(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    payload = {"month": "2020-12", "verdict": "pass", "death_cause": "", "metrics": {"x": 1}}
    holdout.seal_result("2020-12", payload, base=tmp_base)
    out = holdout.reveal("2020-12", base=tmp_base)
    assert out["verdict"] == "通过"
    assert "通过" in Path(out["report"]).read_text("utf-8")


# ── 静态密封性：训练/调参路径不得接触 sealed ──────────────────────────────


def test_training_code_has_no_sealed_reference() -> None:
    hits = holdout.scan_sealed_references(ROOT)
    assert hits == [], "训练/调参源码出现 sealed 引用：\n" + "\n".join(hits)


# ── 面板 OOS 评估器（q-010）─────────────────────────────────────────────


def _seed_daily(data_root: Path, code: str, n: int = 80, start: str = "2020-01-02") -> None:
    board = data_root / code[:2]
    board.mkdir(parents=True, exist_ok=True)
    cols = holdout.PANEL_COLUMNS
    dates = pd.bdate_range(start, periods=n)
    price = 10.0 + (hash(code) % 5)
    rows: list[dict] = []
    for i, d in enumerate(dates):
        price *= 1.0 + (0.002 if i % 3 else -0.001)
        rows.append({
            "date": str(d.date()), "code": code,
            "open": round(price, 2), "high": round(price * 1.01, 2),
            "low": round(price * 0.99, 2), "close": round(price, 2),
            "volume": 1_000_000 + i * 1000, "amount": price * 1_000_000.0,
            "turnover": 1.2, "market_cap": 5_000_000_000.0,
        })
    with (board / f"{code}.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _demo_factor() -> dict:
    return {"id": "t001", "name": "close_level", "expression": "close",
            "direction": 1, "kind": "single"}


def test_evaluate_reads_only_panel(tmp_base: Path) -> None:
    """评估路径不得创建/读取 sealed/；只从 panel/ 取数。"""
    for i in range(25):
        _seed_daily(tmp_base / "data", f"6000{i:02d}")
    holdout.build_panel(base=tmp_base)

    sealed = tmp_base / "data" / "holdout" / "sealed"
    assert not sealed.exists()

    ev = holdout.evaluate_holdout(base=tmp_base, factors=[_demo_factor()])
    # 评估结束后 sealed 目录仍不得被创建
    assert not sealed.exists()
    assert ev["panel"]["n_stocks"] == 25
    assert ev["panel"]["n_bars"] > 0
    assert ev["aggregate"]["n_factors"] == 1


def test_evaluator_produces_real_metrics(tmp_base: Path) -> None:
    for i in range(25):
        _seed_daily(tmp_base / "data", f"6000{i:02d}")
    holdout.build_panel(base=tmp_base)

    ev = holdout.evaluate_holdout(base=tmp_base, factors=[_demo_factor()])
    rec = ev["factors"][0]
    assert rec["metrics"] is not None
    m = rec["metrics"]
    assert m["n_days"] > 0 and m["n_rebalances"] >= 1
    for key in ("annual_net", "annual_gross", "max_dd_net", "sharpe_net",
                "turnover_annualized", "limited_share"):
        assert key in m
    assert set(ev["verdict"].keys()) == {"passed", "cause", "reason"}


def test_run_and_seal_records_fingerprint(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    for i in range(25):
        _seed_daily(tmp_base / "data", f"6000{i:02d}")
    holdout.build_panel(base=tmp_base)

    out = holdout.run_and_seal(month="2020-12", base=tmp_base, factors=[_demo_factor()],
                               note="q-010 测试封存")
    entry = out["entry"]
    assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
    fp = holdout.panel_fingerprint(base=tmp_base)
    assert out["payload"]["meta"]["panel_fingerprint"]["panel_sha256"] == fp["panel_sha256"]
    assert out["payload"]["metrics"]["panel"]["n_stocks"] == 25

    entries, problems = holdout.verify_sealed(tmp_base / "data" / "holdout" / "sealed")
    assert problems == []
    assert len(entries) == 1


def test_revealed_artifact_cannot_be_overwritten(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    holdout.seal_result("2020-12", {"verdict": "fail"}, base=tmp_base)
    holdout.mark_revealed("2020-12", base=tmp_base)

    with pytest.raises(PermissionError, match="已揭封产物"):
        holdout.seal_result("2020-12", {"verdict": "pass"}, base=tmp_base)


def test_placeholder_archived_before_replace(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    first = holdout.seal_result("2020-12", {"verdict": "fail", "death_cause": "占位"},
                                 base=tmp_base, note="占位基线")
    holdout.seal_result("2020-12", {"verdict": "pass"}, base=tmp_base,
                        allow_replace=True, replace_reason="替换占位基线")

    manifest = holdout.load_manifest(tmp_base / "data" / "holdout" / "sealed")
    assert len(manifest["archived_entries"]) == 1
    archived = manifest["archived_entries"][0]
    assert archived["sha256"] == first["sha256"]
    assert archived["artifact"] == first["artifact"]
    archive_path = tmp_base / "data" / "holdout" / "sealed" / archived["archived_path"]
    assert archive_path.exists()
    # 当前条目哈希与归档旧值不同
    current = next(e for e in manifest["entries"] if e["artifact"] == first["artifact"])
    assert current["sha256"] != first["sha256"]


def test_archive_keeps_revealed_state(tmp_base: Path) -> None:
    """替换占位基线时，旧条目是否已揭封必须抄进归档条目（q-113）。"""
    sealed = tmp_base / "data" / "holdout" / "sealed"
    sealed.mkdir(parents=True)
    artifact = "result_2020-12.json"
    body = b'{"verdict": "fail"}'
    (sealed / artifact).write_bytes(body)
    manifest = {"version": 1, "entries": [], "archived_entries": []}
    existing = {
        "artifact": artifact,
        "sha256": holdout._sha256_bytes(body),
        "size_bytes": len(body),
        "sealed_at": "2020-12-05T20:28:11+08:00",
        "revealed": True,
        "revealed_at": "2020-12-05T20:30:00+08:00",
    }

    archived_path = holdout._archive_existing(sealed, manifest, existing, reason="替换占位基线")
    archived = manifest["archived_entries"][0]
    assert archived_path.exists()
    assert archived["revealed"] is True
    assert archived["revealed_at"] == "2020-12-05T20:30:00+08:00"


def test_replace_does_not_silently_keep_old_report(
    tmp_base: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12 回归：产物被替换时，已公开的旧报告必须被标作废（不删、不改结论）。"""
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    first = holdout.seal_result("2020-12", {"verdict": "fail", "death_cause": "占位"},
                                base=tmp_base, note="占位基线")
    report_path = tmp_base / "reports" / "holdout_2020-12.md"
    original = "# Holdout 揭封报告 2020-12\n\n- 结论：不通过\n- 死因：占位\n"
    report_path.write_text(original, encoding="utf-8")

    second = holdout.seal_result(
        "2020-12", {"verdict": "pass", "death_cause": ""}, base=tmp_base,
        allow_replace=True, replace_reason="以真实 OOS 评估替换占位基线",
    )

    text = report_path.read_text("utf-8")
    assert text.startswith("# Holdout 揭封报告 2020-12")
    assert holdout.RETIRED_MARK in text
    assert first["sha256"] in text and second["sha256"] in text
    assert "以真实 OOS 评估替换占位基线" in text
    # 原文保留，不被重写成新结论
    assert "- 结论：不通过" in text

    # 再替换一次不应重复插横幅
    holdout.seal_result("2020-12", {"verdict": "fail"}, base=tmp_base,
                        allow_replace=True, replace_reason="第二次替换")
    assert report_path.read_text("utf-8").count(holdout.RETIRED_MARK) == 1


def test_refresh_plan_detects_panel_drift(tmp_base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(holdout.REVEAL_ENV, "1")
    for i in range(25):
        _seed_daily(tmp_base / "data", f"6000{i:02d}")
    holdout.build_panel(base=tmp_base)
    holdout.run_and_seal(month="2020-12", base=tmp_base, factors=[_demo_factor()])

    plan = holdout.plan_panel_refresh(base=tmp_base)
    assert plan["triggers"] == []
    assert plan["refresh_required"] is False

    # 行情修复后重建面板：哈希漂移应被检出
    panel_csv = tmp_base / "data" / "holdout" / "panel" / holdout.PANEL_CSV
    with panel_csv.open("a", encoding="utf-8", newline="") as fh:
        fh.write("2020-12-31,600099,10.0,10.2,9.8,10.0,1000,10000.0,1.0,5e9\n")
    plan = holdout.plan_panel_refresh(base=tmp_base)
    assert "panel_drift" in plan["triggers"]
    assert plan["refresh_required"] is True

    plan_repair = holdout.plan_panel_refresh(base=tmp_base, raw_repaired=True)
    assert "raw_repaired" in plan_repair["triggers"]
