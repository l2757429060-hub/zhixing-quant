"""训练控制指令（暂停 / 继续 / 改参数）解析、回执与落盘测试。

不启动 HTTP 服务、不触网；写操作一律走临时 run_dir，避免污染真实训练控制面。
"""
import json
import sys
from pathlib import Path

WEBUI = Path(__file__).resolve().parents[1] / "webui"
sys.path.insert(0, str(WEBUI))

import quant_core  # noqa: E402


# ── 解析：8 条中文样例 ──────────────────────────────────────

def test_parse_pause():
    parsed = quant_core.parse_train_command("暂停训练")
    assert parsed["updates"] == {"action": "pause"}


def test_parse_resume():
    parsed = quant_core.parse_train_command("继续训练")
    assert parsed["updates"] == {"action": "resume"}


def test_parse_lr_scientific():
    parsed = quant_core.parse_train_command("训练学习率改成5e-5")
    assert parsed["updates"]["lr"] == 5e-05


def test_parse_lr_decimal():
    parsed = quant_core.parse_train_command("把学习率调成0.00005")
    assert abs(parsed["updates"]["lr"] - 5e-05) < 1e-12


def test_parse_epochs():
    parsed = quant_core.parse_train_command("训练轮数改成3")
    assert parsed["updates"]["epochs"] == 3


def test_parse_grad_accum():
    parsed = quant_core.parse_train_command("grad_accum 改 8")
    assert parsed["updates"]["grad_accum"] == 8


def test_parse_samples():
    parsed = quant_core.parse_train_command("samples 改 20")
    assert parsed["updates"]["samples"] == 20


def test_parse_min_gain():
    parsed = quant_core.parse_train_command("min_gain 改 0.05")
    assert abs(parsed["updates"]["min_gain"] - 0.05) < 1e-12


def test_parse_lr_chinese_fraction():
    parsed = quant_core.parse_train_command("学习率改成万分之五")
    assert abs(parsed["updates"]["lr"] - 0.0005) < 1e-12


def test_parse_unrelated_text_returns_none():
    assert quant_core.parse_train_command("今天大盘怎么样") is None


# ── 识别顺序：控制指令先于进度查询 ──────────────────────────

def test_command_detected_before_query():
    # “暂停训练”同时命中训练进度词（含“训练”），必须先被识别成控制指令
    assert quant_core.is_train_command("暂停训练") is True
    assert quant_core.is_train_query("暂停训练") is True
    assert quant_core._fallback_route("暂停训练") == {"action": "train_control"}


def test_command_branch_precedes_query_branch_in_source():
    src = Path(quant_core.__file__).read_text("utf-8")
    assert src.index("if is_train_command(text)") < src.index("if is_train_query(text)")


# ── 回执：合法 / 非法 ──────────────────────────────────────

def test_receipt_pause(monkeypatch):
    from qwen_tuning import train_control

    def fake_apply(updates, by="", reason="", run_dir=None):
        state = train_control.load(run_dir)
        return {"ok": True, "control": state, "changed": {"paused": {"from": False, "to": True}},
                "reply": "x"}

    monkeypatch.setattr(train_control, "apply", fake_apply)
    result = quant_core.build_train_control("暂停训练", source="pytest")
    assert result["action"] == "train_control"
    assert "已暂停训练" in result["reply"]
    assert "下一轮生效" in result["reply"]


def test_receipt_config_change(monkeypatch):
    from qwen_tuning import train_control

    def fake_apply(updates, by="", reason="", run_dir=None):
        state = train_control.load(run_dir)
        return {"ok": True, "control": state, "changed": {"lr": {"from": 0.0001, "to": 5e-05}},
                "reply": "x"}

    monkeypatch.setattr(train_control, "apply", fake_apply)
    result = quant_core.build_train_control("训练学习率改成5e-5", source="pytest")
    assert "已更新：lr 0.0001 → 5e-05" in result["reply"]
    assert "下一轮生效，当前轮照旧跑完" in result["reply"]


def test_receipt_illegal_value():
    # lr=2 超出 [1e-6, 1e-3]，apply 抛 ValueError，回执不写盘
    result = quant_core.build_train_control("训练学习率改成2", source="pytest")
    assert result["action"] == "train_control"
    assert result["reply"].startswith("参数不合法：")


def test_receipt_illegal_epochs():
    result = quant_core.build_train_control("训练轮数改成99", source="pytest")
    assert result["reply"].startswith("参数不合法：")


# ── 落盘：apply 后 control.json / control_log.jsonl 真实变化 ─

def test_apply_writes_control_file(tmp_path):
    from qwen_tuning import train_control

    run_dir = tmp_path / "run_test"
    out = train_control.apply(
        {"lr": 5e-05, "samples": 20}, by="pytest", reason="unit test", run_dir=run_dir,
    )
    assert out["ok"] is True

    saved = json.loads((run_dir / "control.json").read_text("utf-8"))
    assert saved["lr"] == 5e-05
    assert saved["samples"] == 20
    assert saved["updated_by"] == "pytest"

    log_lines = (run_dir / "control_log.jsonl").read_text("utf-8").strip().splitlines()
    entry = json.loads(log_lines[-1])
    assert entry["by"] == "pytest"
    assert "lr" in entry["changed"]
    assert "samples" in entry["changed"]


def test_apply_pause_resume_roundtrip(tmp_path):
    from qwen_tuning import train_control

    run_dir = tmp_path / "run_test"
    train_control.apply({"action": "pause"}, by="pytest", run_dir=run_dir)
    assert train_control.load(run_dir)["paused"] is True
    train_control.apply({"action": "resume"}, by="pytest", run_dir=run_dir)
    assert train_control.load(run_dir)["paused"] is False
