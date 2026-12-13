"""qwen_tuning.mcp_client 的离线测试：用假 stdio echo 子进程覆盖协议流程。

不依赖真实 tdx-mcp 包；假服务脚本写到临时目录，用当前解释器拉起。
"""
import json
import sys
from pathlib import Path

import pytest

from qwen_tuning.mcp_client import (
    MCPClient,
    MCPError,
    MCPTimeout,
    MCPUnavailable,
    extract_payload,
    infer_price_divisor,
    infer_turnover_factor,
    normalize_kline,
    cross_check_kline,
    validate_kline_against_quote,
)

SERVER_NORMAL = r'''
import sys, json

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid,
              "result": {"protocolVersion": "2024-11-05", "capabilities": {}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "echo", "description": "echo",
             "inputSchema": {"type": "object",
                             "properties": {"text": {"type": "string"}}}}
        ]}})
    elif method == "tools/call":
        args = msg.get("params", {}).get("arguments", {})
        send({"jsonrpc": "2.0", "id": mid,
              "result": {"content": [{"type": "text", "text": "pong:" + json.dumps(args, ensure_ascii=False)}]}})
'''

SERVER_SLOW = r'''
import sys, json, time
time.sleep(5)
for line in sys.stdin:
    pass
'''


def _write_server(tmp_path: Path, content: str, name: str = "fake_mcp_server.py") -> str:
    script = tmp_path / name
    script.write_text(content, encoding="utf-8")
    return str(script)


def test_connect_to_echo_server_and_list_tools(tmp_path):
    script = _write_server(tmp_path, SERVER_NORMAL)
    client = MCPClient([sys.executable, script], timeout=10)
    try:
        client.connect()
        assert client.connected is True
        tools = client.tools_list()
        assert [t["name"] for t in tools] == ["echo"]
    finally:
        client.close()


def test_tools_call_returns_result_content(tmp_path):
    script = _write_server(tmp_path, SERVER_NORMAL)
    with MCPClient([sys.executable, script], timeout=10) as client:
        result = client.call_tool("echo", {"text": "hi"})
    text = result["content"][0]["text"]
    assert text.startswith("pong:")
    assert "hi" in text


def test_timeout_raises_mcp_timeout(tmp_path):
    script = _write_server(tmp_path, SERVER_SLOW, "slow_server.py")
    client = MCPClient([sys.executable, script], timeout=1)
    try:
        with pytest.raises(MCPTimeout):
            client.connect()
    finally:
        client.close()


def test_unavailable_when_command_missing():
    client = MCPClient(["nonexistent-binary-xyz-12345"], timeout=5)
    try:
        with pytest.raises(MCPUnavailable):
            client.connect()
    finally:
        client.close()


def test_reconnect_once_after_child_exit(tmp_path):
    script = _write_server(tmp_path, SERVER_NORMAL)
    client = MCPClient([sys.executable, script], timeout=10)
    try:
        client.connect()
        # 主动杀掉第一个子进程，模拟中途崩溃；下一次调用应自动重连一次并成功。
        client._proc.terminate()
        client._proc.wait(timeout=3)
        tools = client.tools_list()
        assert [t["name"] for t in tools] == ["echo"]
    finally:
        client.close()


def test_import_does_not_raise_on_missing_dependency():
    # 模块级只定义类；即便没装 mcp/eltdx，import 也不能抛异常。
    import importlib
    mod = importlib.import_module("qwen_tuning.mcp_client")
    assert issubclass(mod.MCPUnavailable, MCPError)


# ---------- 量纲归一与交叉校验（真实录制 fixture：600519，2026-12-04） ----------

QUOTE_ROW = {
    "market": 1,
    "code": "600519",
    "close": 1513.0,
    "open": 1489.88,
    "high": 1518.51,
    "low": 1472.8,
    "pre_close": 1485.0,
    "vol": 5751500,
    "amount": 8658151424.0,
    "turnover": 0.46,
}

KLINE_ROWS_RAW = [
    {
        "datetime": "2026-12-03T15:00:00",
        "open": 14770.2, "close": 14850.0, "high": 14850.0, "low": 14660.0,
        "vol": 2983443.0, "amount": 4403979264.0, "turnover": 2386.6,
    },
    {
        "datetime": "2026-12-04T15:00:00",
        "open": 14898.8, "close": 15130.0, "high": 15185.1, "low": 14728.0,
        "vol": 5751546.0, "amount": 8658151424.0, "turnover": 4600.94,
    },
]


def _text_result(rows: list[dict]) -> dict:
    return {
        "content": [
            {"type": "text", "text": json.dumps(r, ensure_ascii=False)} for r in rows
        ],
        "isError": False,
    }


def _structured_result(rows: list[dict]) -> dict:
    return {"structuredContent": {"result": rows}, "isError": False}


def test_extract_payload_prefers_structured_content():
    rows = [{"close": 1513.0}, {"close": 1485.0}]
    assert extract_payload(_structured_result(rows)) == rows


def test_extract_payload_parses_content_texts_and_skips_bad():
    result = {
        "content": [
            {"type": "text", "text": '{"close": 1513.0}'},
            {"type": "text", "text": "not-json"},
            {"type": "other", "text": '{"close": 1.0}'},
        ]
    }
    assert extract_payload(result) == [{"close": 1513.0}]


def test_infer_price_divisor_detects_ten_x():
    divisor, err = infer_price_divisor(15130.0, 1513.0)
    assert divisor == 10
    assert err is not None and err < 0.005


def test_infer_price_divisor_keeps_unit_when_equal():
    divisor, err = infer_price_divisor(1513.0, 1513.0)
    assert divisor == 1
    assert err is not None and err < 1e-9


def test_infer_price_divisor_no_reference():
    assert infer_price_divisor(None, 1513.0) == (1.0, None)
    assert infer_price_divisor(15130.0, 0) == (1.0, None)


def test_infer_turnover_factor_anchored_by_quote():
    factor, norm = infer_turnover_factor(4600.94, 0.46)
    assert factor == 0.0001
    assert norm == pytest.approx(0.4601, abs=1e-3)


def test_infer_turnover_factor_magnitude_fallback_without_quote():
    factor, norm = infer_turnover_factor(3186.06, None)
    assert norm is not None and norm <= 100.0
    assert factor < 1.0


def test_normalize_kline_converts_price_and_turnover_keeps_vol_amount():
    packed = normalize_kline(_text_result(KLINE_ROWS_RAW), _structured_result([QUOTE_ROW]))
    assert packed["meta"]["price_divisor"] == 10
    assert packed["meta"]["turnover_factor"] == 0.0001
    latest = packed["bars"][-1]
    assert latest["close"] == pytest.approx(1513.0, abs=1e-3)
    assert latest["open"] == pytest.approx(1489.88, abs=1e-2)
    assert latest["high"] == pytest.approx(1518.51, abs=1e-2)
    assert latest["low"] == pytest.approx(1472.8, abs=1e-2)
    assert latest["turnover"] == pytest.approx(0.4601, abs=1e-3)
    assert latest["vol"] == 5751546.0          # 股，两侧同口径，不换算
    assert latest["amount"] == 8658151424.0   # 元，两侧同口径，不换算
    assert latest["pct_change"] == pytest.approx((1513.0 / 1485.0 - 1) * 100, abs=1e-2)


def test_cross_check_passes_on_real_fixture():
    packed = validate_kline_against_quote(
        _text_result(KLINE_ROWS_RAW), _structured_result([QUOTE_ROW])
    )
    assert packed["validation"]["valid"] is True
    assert packed["validation"]["reasons"] == []
    assert packed["validation"]["metrics"]["rel_err"] == pytest.approx(0.0, abs=1e-6)


def test_cross_check_invalid_on_price_mismatch():
    bad_rows = [dict(r) for r in KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], close=16000.0, open=16000.0, high=16000.0, low=16000.0)
    packed = validate_kline_against_quote(
        _text_result(bad_rows), _structured_result([QUOTE_ROW])
    )
    assert packed["validation"]["valid"] is False
    assert any("收盘相对误差" in reason for reason in packed["validation"]["reasons"])


def test_cross_check_invalid_on_turnover_out_of_range():
    bars = [{"close": 1513.0, "turnover": 3186.06}]
    result = cross_check_kline(bars, QUOTE_ROW)
    assert result["valid"] is False
    assert any("换手率" in reason for reason in result["reasons"])


def test_cross_check_invalid_when_quote_has_no_close():
    result = cross_check_kline([{"close": 1513.0}], {"pre_close": None})
    assert result["valid"] is False
    assert any("收盘价" in reason for reason in result["reasons"])


# ---------- 100x / 1000x 价格量纲 ----------

def test_infer_price_divisor_detects_100x():
    divisor, err = infer_price_divisor(151300.0, 1513.0)
    assert divisor == 100
    assert err is not None and err < 0.005


def test_infer_price_divisor_detects_1000x():
    divisor, err = infer_price_divisor(1_513_000.0, 1513.0)
    assert divisor == 1000
    assert err is not None and err < 0.005


def test_normalize_kline_100x_price_scale():
    rows = [
        {
            "datetime": "2026-12-04T15:00:00",
            "open": 148988.0, "close": 151300.0, "high": 151851.0, "low": 147280.0,
            "vol": 5751546.0, "amount": 8658151424.0, "turnover": 4600.94,
        }
    ]
    packed = normalize_kline(_text_result(rows), _structured_result([QUOTE_ROW]))
    assert packed["meta"]["price_divisor"] == 100
    latest = packed["bars"][-1]
    assert latest["close"] == pytest.approx(1513.0, abs=1e-3)
    assert latest["open"] == pytest.approx(1489.88, abs=1e-2)
    assert latest["turnover"] == pytest.approx(0.4601, abs=1e-3)
    assert latest["turnover_raw"] == pytest.approx(4600.94, abs=1e-3)
    # 成交量（股）/成交额（元）两侧同口径，不换算
    assert latest["vol"] == 5751546.0
    assert latest["amount"] == 8658151424.0


def test_normalize_kline_1000x_price_scale():
    rows = [
        {
            "datetime": "2026-12-04T15:00:00",
            "open": 1_489_880.0, "close": 1_513_000.0,
            "high": 1_518_510.0, "low": 1_472_800.0,
            "vol": 5751546.0, "amount": 8658151424.0, "turnover": 4600.94,
        }
    ]
    packed = normalize_kline(_text_result(rows), _structured_result([QUOTE_ROW]))
    assert packed["meta"]["price_divisor"] == 1000
    latest = packed["bars"][-1]
    assert latest["close"] == pytest.approx(1513.0, abs=1e-3)
    assert latest["high"] == pytest.approx(1518.51, abs=1e-2)


def test_normalize_meta_declares_fixed_units():
    packed = normalize_kline(_text_result(KLINE_ROWS_RAW), _structured_result([QUOTE_ROW]))
    assert packed["meta"]["vol_unit"] == "shares"
    assert packed["meta"]["amount_unit"] == "yuan"


def test_extract_payload_unpacks_nested_data_list():
    result = {
        "structuredContent": {
            "result": {"data": [{"close": 1513.0}], "float_shares": 416}
        }
    }
    assert extract_payload(result) == [{"close": 1513.0}]


# ---------- 错误量纲 / 空数据 / 停牌 分支 ----------

def test_cross_check_invalid_on_unrecognized_price_scale():
    # 10000 倍价格，超出候选除数 (1/10/100/1000)，归一后仍与报价偏离，必须判 invalid。
    rows = [
        dict(
            KLINE_ROWS_RAW[-1],
            close=15_130_000.0, open=15_130_000.0,
            high=15_130_000.0, low=15_130_000.0,
        )
    ]
    packed = validate_kline_against_quote(_text_result(rows), _structured_result([QUOTE_ROW]))
    assert packed["validation"]["valid"] is False
    assert any("收盘相对误差" in r for r in packed["validation"]["reasons"])


def test_cross_check_invalid_on_empty_kline_payload():
    packed = validate_kline_against_quote({"content": []}, _structured_result([QUOTE_ROW]))
    assert packed["validation"]["valid"] is False
    assert any("kline 为空" in r for r in packed["validation"]["reasons"])


def test_cross_check_invalid_when_quote_payload_empty():
    packed = validate_kline_against_quote(_text_result(KLINE_ROWS_RAW), {"content": []})
    assert packed["validation"]["valid"] is False
    assert any("收盘价" in r for r in packed["validation"]["reasons"])


def test_cross_check_invalid_when_quote_close_non_positive_delisted():
    # 退市/摘牌形态：报价收盘为 0（或缺失），不能作为校验参照。
    result = cross_check_kline(
        [{"close": 1513.0}], {"close": 0, "pre_close": None}
    )
    assert result["valid"] is False
    assert any("收盘价" in r for r in result["reasons"])


def test_suspended_bar_zero_volume_still_valid_when_price_matches():
    bars = [
        {
            "datetime": "2026-12-04T15:00:00",
            "open": 1513.0, "close": 1513.0, "high": 1513.0, "low": 1513.0,
            "vol": 0, "amount": 0.0, "turnover": 0.0,
        }
    ]
    result = cross_check_kline(bars, QUOTE_ROW)
    assert result["valid"] is True


def test_turnover_out_of_range_reasons_carry_raw_value():
    bars = [{"close": 1513.0, "turnover": 3186.06, "turnover_raw": 3186.06}]
    result = cross_check_kline(bars, QUOTE_ROW)
    assert result["valid"] is False
    assert any("换手率" in r and "3186.06" in r for r in result["reasons"])
    assert result["metrics"]["turnover_raw"] == pytest.approx(3186.06, abs=1e-3)
