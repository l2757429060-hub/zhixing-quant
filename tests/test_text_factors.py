"""文本事件因子：抽取缓存、衰减面板、面板因子取值。"""
import json
import math

import numpy as np
import pandas as pd

from factor_discovery.text_factors import (
    AnnouncementExtractor,
    PanelFactor,
    build_text_panel,
    validate_event,
)
from utils.llm_client import LLMResponse


class FakeClient:
    model = "qwen4"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return LLMResponse(
            content=json.dumps({
                "event_type": "buyback",
                "direction": 1,
                "strength": 0.8,
                "confidence": 0.9,
                "amount_yuan": 100000000,
                "ratio_pct": None,
                "horizon_days": 20,
                "summary": "回购股份",
            }, ensure_ascii=False),
            provider="local",
            model=self.model,
            elapsed_s=1.0,
        )


def test_extract_record_and_cache(tmp_path):
    client = FakeClient()
    extractor = AnnouncementExtractor(client, cache_path=tmp_path / "events.sqlite")
    record = {
        "code": "000001",
        "ann_date": "2024-01-03",
        "title": "回购公告",
        "text": "公司拟回购股份，金额一亿元。",
    }
    first = extractor.extract_record(record)
    assert first["event"]["event_type"] == "buyback"
    assert first["score"] == 0.72
    second = extractor.extract_record(record)
    assert second["score"] == 0.72
    assert client.calls == 1


def test_validate_event_clamps_invalid_values():
    event = validate_event({
        "event_type": "unknown",
        "direction": 9,
        "strength": 2,
        "confidence": -1,
        "horizon_days": 999,
        "summary": "很长的摘要" * 20,
    })
    assert event["event_type"] == "other"
    assert event["direction"] == 0
    assert event["strength"] == 1.0
    assert event["confidence"] == 0.0
    assert event["horizon_days"] == 120
    assert len(event["summary"]) == 80


def test_build_text_panel_decays_event():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    price = pd.DataFrame({
        "date": dates,
        "code": "000001",
        "name": "平安银行",
        "close": 10.0,
        "volume": 1000.0,
        "factor": 1.0,
    })
    events = [{"code": "000001", "ann_date": "2024-01-03", "score": 1.0}]
    panel = build_text_panel(events, price, decay_days=2)
    values = panel.set_index("date")["factor"]
    assert values.loc["2024-01-03"] == 1.0
    assert math.isclose(values.loc["2024-01-04"], math.exp(-0.5), rel_tol=1e-6)
    assert values.loc["2024-01-01"] == 0.0


def test_panel_factor_uses_dataframe_attrs():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    panel = pd.DataFrame({
        "date": dates,
        "code": "000001",
        "name": "平安银行",
        "close": 10.0,
        "volume": 1000.0,
        "factor": [0.0, 1.0, 2.0],
    })
    factor = PanelFactor(panel)
    frame = pd.DataFrame({"date": dates, "close": 10.0})
    frame.attrs["code"] = "000001"
    assert np.allclose(factor.eval(frame), [0.0, 1.0, 2.0])
