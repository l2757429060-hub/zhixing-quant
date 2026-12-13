"""qwen_tuning 数据与 schema 测试：不依赖 torch/transformers。"""
import json

from qwen_tuning.tasks import TASKS, validate_ai_review, validate_announcement, validate_factor_expr, validate_kb_qa


def test_validators_accept_good_and_reject_bad():
    assert validate_kb_qa({"answer": "有内容", "sources": ["docs/a.md"]}) == []
    assert validate_kb_qa({"answer": "", "sources": []})

    assert validate_announcement({
        "event_type": "buyback", "direction": 1, "strength": 0.7,
        "confidence": 0.9, "amount_yuan": 1000000000.0,
        "ratio_pct": None, "horizon_days": 20, "summary": "回购10亿元",
    }) == []
    assert validate_announcement({"event_type": "buyback", "direction": 2})

    assert validate_ai_review({"confidence": 50, "veto": False, "boost": False, "reason": "中性"}) == []
    assert validate_ai_review({"confidence": 50, "veto": True, "boost": True, "reason": "矛盾"})

    expr = {
        "name": "low_vol", "hypothesis": "低波更稳",
        "expression": "-rank(ts_std(pct_change(close,1),20))",
        "direction": 1, "rationale": "低波动股票得分更高。",
    }
    assert validate_factor_expr(expr) == []
    bad = dict(expr, expression="import(os).system('x')")
    assert validate_factor_expr(bad)


def test_build_dataset_outputs_chat_splits(tmp_path):
    from qwen_tuning.build_dataset import build_dataset

    stats = build_dataset(tmp_path, max_kb=4, val_ratio=0.1)
    assert stats["total"] > 0
    assert stats["invalid_count"] == 0
    train = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    val = [json.loads(line) for line in (tmp_path / "val.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert train and val
    for row in train[:5]:
        roles = [message["role"] for message in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert row["messages"][0]["content"].startswith("你是")
        assert json.loads(row["messages"][-1]["content"])


def test_event_enum_matches_downstream_extractor(tmp_path):
    from qwen_tuning.build_dataset import build_dataset

    build_dataset(tmp_path, max_kb=4, val_ratio=0.1)
    allowed = {
        "buyback", "shareholder_increase", "shareholder_decrease",
        "earnings_forecast", "major_contract", "dividend", "suspension", "other",
    }
    rows = [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (tmp_path / name).read_text(encoding="utf-8").splitlines()
        if line
    ]
    for row in rows:
        if row["task"] != "announcement_extract":
            continue
        payload = json.loads(row["messages"][-1]["content"])
        assert payload["event_type"] in allowed
        assert validate_announcement(payload) == []

def test_announcement_prompt_states_horizon_range():
    """35B 老师实测 8/11 条把 horizon_days 写出 1~120：约束必须写进 prompt，而不是放松校验。"""
    prompt = TASKS["announcement_extract"].system_prompt
    assert "horizon_days" in prompt and "1~120" in prompt
    assert validate_announcement({"horizon_days": 121})  # 校验区间不放松
