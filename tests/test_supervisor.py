"""supervisor 监督决策：熔断 / 冻结加档 / 退化 / 持平 / 复位 / 去抖 / dry-run。

测试只在 tmp 目录里造假 rounds.jsonl 与假 adapter 权重文件，不触碰真实训练进程。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import train_control
from qwen_tuning.supervisor import Supervisor


def _row(round_no: int, score: float, baseline: float = 0.9042,
         promoted: bool = False, error: str | None = None, **kw):
    row = {
        "round": round_no,
        "started_at": "2026-12-05T16:00:00+08:00",
        "teacher_samples": 12,
        "score": {"score": score, "schema": score, "quality": score, "overall": score},
        "baseline_score": baseline,
        "promoted": promoted,
    }
    if error:
        row["error"] = error
    row.update(kw)
    return row


def _write_rounds(run_dir: Path, rows: list[dict]) -> None:
    with (run_dir / "rounds.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_rounds(run_dir: Path) -> list[dict]:
    path = run_dir / "rounds.jsonl"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in
            path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _fake_adapter(model_root: Path, round_no: int, payload: bytes = b"weight") -> None:
    d = model_root / f"round_{round_no:02d}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(payload)


# ---------- 熔断 ----------

def test_fuse_pauses_on_consecutive_errors(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_rounds(run, [_row(1, 0.5, error="boom"), _row(2, 0.4, error="boom2")])
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert train_control.load(run)["paused"] is True
    assert out["decision"]["action"] == "fuse"
    decisions = train_control.read_decisions(run)
    assert decisions[0]["action"] == "fuse"
    assert decisions[0]["reason"]


def test_fuse_on_single_round_plunge(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    # 0.5 < 基准 0.9042 - 0.20 = 0.7042
    _write_rounds(run, [_row(1, 0.5)])
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert out["decision"]["action"] == "fuse"
    assert train_control.load(run)["paused"] is True


def test_fuse_decides_only_once_per_round(tmp_path):
    """同一轮连续 3 个巡检周期：只产生 1 条 fuse，其余为 skip/observe。"""
    run = tmp_path / "run"
    run.mkdir()
    # 0.5 < 基准 0.9042 - 0.20 = 0.7042，触发暴跌熔断线
    _write_rounds(run, [_row(1, 0.5)])

    # 巡检周期 1：首次熔断
    out1 = Supervisor(run_dir=run).check()
    assert out1["decision"]["action"] == "fuse"
    assert train_control.load(run)["paused"] is True

    # 恢复 paused（日志 by=supervisor，不触发人工冷却，专门验证 round 幂等）
    train_control.apply({"paused": False}, by="supervisor", run_dir=run)

    # 巡检周期 2、3：同轮不得再次 fuse
    for _ in range(2):
        out = Supervisor(run_dir=run).check()
        assert out["decision"] is None
        assert out["state"] in {"skip", "observe"}

    decisions = train_control.read_decisions(run, limit=500)
    fuses = [d for d in decisions if d["action"] == "fuse"]
    skips = [d for d in decisions if d["action"] == "skip"]
    assert len(fuses) == 1
    assert fuses[0]["round"] == 1
    assert len(skips) == 2
    assert all("同轮已熔断" in d["reason"] for d in skips)
    # 状态文件：fused_rounds 以 round 为主键，该轮只登记一条
    state = json.loads((run / "supervisor_state.json").read_text(encoding="utf-8"))
    assert list(state["fused_rounds"].keys()) == ["1"]
    assert state["fused_rounds"]["1"]["fused_at"]
    assert state["fused_rounds"]["1"]["reason"]
    # 旧字段结构保持兼容
    legacy = {"at", "round", "action", "reason", "trigger", "params_before", "params_after"}
    assert legacy <= set(fuses[0])


def test_cooldown_blocks_repeat_fuse_after_manual_resume(tmp_path):
    """人工覆盖恢复后进入冷却：同轮及相邻轮（±1）不再熔断。"""
    run = tmp_path / "run"
    run.mkdir()
    _write_rounds(run, [_row(1, 0.5)])

    # 周期 1：round 1 熔断
    out1 = Supervisor(run_dir=run).check()
    assert out1["decision"]["action"] == "fuse"

    # 人工/外部把 paused 改回 false
    train_control.apply({"paused": False}, by="organizer",
                        reason="人工恢复", run_dir=run)

    # 冷却期内：相邻轮 round 2 同样暴跌，不得重复熔断
    rows = _read_rounds(run)
    rows.append(_row(2, 0.5))
    _write_rounds(run, rows)
    sup2 = Supervisor(run_dir=run)
    out2 = sup2.check()
    assert out2["decision"] is None
    assert out2["state"] == "skip"
    assert train_control.load(run)["paused"] is False  # 没有再次暂停
    skips = [d for d in train_control.read_decisions(run, limit=500)
             if d["action"] == "skip"]
    assert skips and "冷却" in skips[-1]["reason"]

    # 状态文件落了 cooldown 标记（向后兼容的新字段）
    state = json.loads((run / "supervisor_state.json").read_text(encoding="utf-8"))
    assert state["cooldown"]["round"] == 1
    assert state["cooldown"]["until"]
    assert state["cooldown"]["by"] == "organizer"
    assert isinstance(state["cooldown_armed_version"], int)
    assert state["cooldown_armed_version"] > 0
    # 冷却窗口：anchor=1、半径 1 → 0/1/2 在窗内被挡，3 在窗外
    assert sup2._in_cooldown_window(0) is True
    assert sup2._in_cooldown_window(1) is True
    assert sup2._in_cooldown_window(2) is True
    assert sup2._in_cooldown_window(3) is False


def test_cooldown_expiry_allows_fuse_again(tmp_path):
    """冷却结束后，被压住的轮次可再次熔断；冷却不是永久免疫。"""
    run = tmp_path / "run"
    run.mkdir()
    _write_rounds(run, [_row(1, 0.5)])
    Supervisor(run_dir=run).check()
    train_control.apply({"paused": False}, by="organizer",
                        reason="人工恢复", run_dir=run)

    # round 2 暴跌，冷却期内被压住（skip）
    rows = _read_rounds(run)
    rows.append(_row(2, 0.5))
    _write_rounds(run, rows)
    Supervisor(run_dir=run).check()

    # 把冷却拨到过去，模拟冷却期结束
    state = json.loads((run / "supervisor_state.json").read_text(encoding="utf-8"))
    state["cooldown"]["until"] = "2000-01-01T00:00:00+08:00"
    (run / "supervisor_state.json").write_text(
        json.dumps(state, ensure_ascii=False), encoding="utf-8")

    # 同一被压住的 round 2 仍然暴跌：冷却失效后应恢复熔断判定
    out3 = Supervisor(run_dir=run, debounce_s=0).check()
    assert out3["decision"]["action"] == "fuse"
    assert out3["state"] == "fuse"
    ds = train_control.read_decisions(run, limit=500)
    fuses = [d for d in ds if d["action"] == "fuse"]
    assert sorted(d["round"] for d in fuses) == [1, 2]


# ---------- 冻结加档 ----------

def test_freeze_ramp_raises_epochs(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    model_root = tmp_path / "models"
    model_root.mkdir()
    for n in (1, 2, 3):
        _fake_adapter(model_root, n, b"same-bytes")
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.85), _row(3, 0.85)])
    sup = Supervisor(run_dir=run, model_root=model_root)
    out = sup.check()
    assert out["decision"]["action"] == "freeze_ramp"
    assert train_control.load(run)["epochs"] == 3


def test_no_freeze_when_weights_changed(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    model_root = tmp_path / "models"
    model_root.mkdir()
    _fake_adapter(model_root, 1, b"a")
    _fake_adapter(model_root, 2, b"b")
    _fake_adapter(model_root, 3, b"c")
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.85), _row(3, 0.85)])
    sup = Supervisor(run_dir=run, model_root=model_root)
    out = sup.check()
    # 权重确实变了：不应触发冻结加档（其它规则如持平微调不在此用例范围）
    assert not out["decision"] or out["decision"]["action"] != "freeze_ramp"


# ---------- 去抖 / dry-run ----------

def test_debounce_blocks_repeat_action(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    model_root = tmp_path / "models"
    model_root.mkdir()
    for n in (1, 2, 3):
        _fake_adapter(model_root, n, b"same")
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.85), _row(3, 0.85)])
    first = Supervisor(run_dir=run, model_root=model_root).check()
    assert first["decision"]["action"] == "freeze_ramp"
    second = Supervisor(run_dir=run, model_root=model_root).check()
    assert second["decision"] is None


def test_dry_run_does_not_mutate(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    model_root = tmp_path / "models"
    model_root.mkdir()
    for n in (1, 2, 3):
        _fake_adapter(model_root, n, b"same")
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.85), _row(3, 0.85)])
    sup = Supervisor(run_dir=run, model_root=model_root, dry_run=True)
    out = sup.check()
    assert out["decision"]["action"] == "freeze_ramp"
    assert train_control.load(run)["epochs"] == 2  # 未改参数
    assert not (run / "decisions.jsonl").exists()


# ---------- 退化 / 持平 / 复位 ----------

def test_degrade_halves_lr(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.78)])  # 跌 0.07 > 0.05，且未触熔断线
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert out["decision"]["action"] == "degrade"
    assert abs(train_control.load(run)["lr"] - 5e-5) < 1e-9


def test_flat_adds_samples(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_rounds(run, [_row(1, 0.85), _row(2, 0.85)])  # 分差 0，都低于基准，未触熔断线
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert out["decision"]["action"] == "flat_sample"
    assert train_control.load(run)["samples"] == 16


def test_reset_on_promotion(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    train_control.apply({"epochs": 5, "lr": 3e-5, "samples": 40}, by="t", run_dir=run)
    _write_rounds(run, [_row(1, 0.95, promoted=True)])
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert out["decision"]["action"] == "reset"
    ctl = train_control.load(run)
    assert ctl["epochs"] == 2
    assert ctl["grad_accum"] == 4
    assert ctl["samples"] == 12


def test_paused_only_observe(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    train_control.apply({"paused": True}, by="t", run_dir=run)
    _write_rounds(run, [_row(1, 0.2, error="x"), _row(2, 0.1, error="y")])
    sup = Supervisor(run_dir=run)
    out = sup.check()
    assert out["state"] == "paused_observe"
    assert out["decision"] is None


# ---------- 报告契约（复用 MainAgent 的 train_archive，不重复实现格式） ----------

def test_report_contract_sections_and_factor_count(tmp_path):
    train_archive = pytest.importorskip("qwen_tuning.train_archive")
    run = tmp_path / "run"
    run.mkdir()
    factors = [
        ("vol20", "ts_std(close,20)/close"),
        ("rev5", "-pct_change(close,5)"),
        ("mom10", "ts_rank(close,10)"),
    ]
    rows = [
        {
            "task": "factor_expr",
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "idea"},
                {"role": "assistant", "content": json.dumps(
                    {"name": name, "expression": expr, "direction": 1}, ensure_ascii=False)},
            ],
        }
        for name, expr in factors
    ]
    with (run / "train_round_01.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _write_rounds(run, [_row(1, 0.8)])

    path = train_archive.write_round_report(1, run)
    text = path.read_text(encoding="utf-8")
    assert "# 第 1 轮训练报告" in text
    assert "## 本轮因子" in text or "## 因子" in text
    for _name, expr in factors:
        assert expr in text
    data_rows = [
        ln for ln in text.splitlines()
        if ln.startswith("| ") and ln.split("|")[1].strip().isdigit()
    ]
    assert len(data_rows) == len(factors)
