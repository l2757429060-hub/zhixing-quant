"""qwen_tuning.agent_tools 的离线测试：本地工具 + 降级分支 + 参数映射。

不依赖真实通达信 MCP；需要 MCP 的用例通过 monkeypatch 把安装探测关掉。
"""
import json
from pathlib import Path

import pytest

from qwen_tuning import agent_tools
from qwen_tuning.agent_tools import TOOL_SPECS, ToolBox


@pytest.fixture(autouse=True)
def _isolate_kline_reject_log(tmp_path, monkeypatch):
    """把取证台账重定向到 tmp，避免测试往仓库 data/logs 里写东西。"""
    monkeypatch.setattr(agent_tools, "KLINE_REJECT_LOG", tmp_path / "kline_reject.jsonl")


def _write_run_files(run_dir: Path) -> None:
    (run_dir / "expressions.json").write_text(
        json.dumps(["ts_mean(turnover,5)/max(ts_mean(turnover,60),0.01)"], ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "rounds.jsonl").write_text(
        json.dumps({"round": 1, "score": {"score": 0.8},
                    "eval": {"schema_rate": 0.9}, "quality": {"quality_mean": 0.7},
                    "promoted": False}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "heartbeat.json").write_text(
        json.dumps({"pid": 1, "round": 1, "stage": "teacher"}, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------- 规格与状态 ----------

def test_tool_specs_count_and_names():
    names = [s["function"]["name"] for s in TOOL_SPECS]
    assert len(names) == 8
    assert names == [
        "validate_factor", "factor_history", "training_status",
        "tdx_quote", "tdx_kline", "tdx_finance", "tdx_index_quote", "tdx_turnover",
    ]


def test_status_shape(monkeypatch):
    monkeypatch.setattr(agent_tools, "_tdx_installed", lambda: False)
    box = ToolBox()
    try:
        status = box.status()
        assert set(status["mcp"].keys()) == {"installed", "connected", "tools", "error"}
        assert status["mcp"]["installed"] is False
        assert status["mcp"]["connected"] is False
        assert len(status["tools"]) == 8
    finally:
        box.close()


# ---------- 本地工具 ----------

def test_validate_factor_new_and_duplicate(tmp_path):
    _write_run_files(tmp_path)
    box = ToolBox(run_dir=tmp_path)
    try:
        fresh = box.execute("validate_factor", {"expression": "ts_std(ret,20)"})
        assert fresh["ok"] is True
        assert fresh["data"]["expr_valid"] is True
        assert fresh["data"]["duplicate"] is False

        dup = box.execute("validate_factor", {
            "expression": "ts_mean(turnover,5)/max(ts_mean(turnover,60),0.01)"
        })
        assert dup["ok"] is True
        assert dup["data"]["duplicate"] is True
    finally:
        box.close()


def test_factor_history_reads_run_dir(tmp_path):
    _write_run_files(tmp_path)
    box = ToolBox(run_dir=tmp_path)
    try:
        out = box.execute("factor_history", {"limit": 5})
        assert out["ok"] is True
        assert out["data"]["n_expressions"] == 1
        assert out["data"]["rounds"][0]["round"] == 1
    finally:
        box.close()


def test_training_status_reads_control_and_heartbeat(tmp_path):
    _write_run_files(tmp_path)
    box = ToolBox(run_dir=tmp_path)
    try:
        out = box.execute("training_status")
        assert out["ok"] is True
        assert out["data"]["heartbeat"]["stage"] == "teacher"
        # control 缺文件时回落到默认值，不抛异常
        assert "paused" in out["data"]["control"]
    finally:
        box.close()


# ---------- MCP 降级 ----------

def test_tdx_tools_degrade_when_mcp_unavailable(monkeypatch):
    monkeypatch.setattr(agent_tools, "_tdx_installed", lambda: False)
    for name in ("tdx_quote", "tdx_kline", "tdx_finance", "tdx_index_quote", "tdx_turnover"):
        box = ToolBox()
        try:
            out = box.execute(name, {"code": "sh600519"})
            assert out["ok"] is False
            assert "未安装/未连接" in out["error"]
        finally:
            box.close()


def test_unknown_tool_never_raises():
    box = ToolBox()
    try:
        out = box.execute("does_not_exist", {})
        assert out["ok"] is False
        assert "未知工具" in out["error"]
    finally:
        box.close()


# ---------- 限流 ----------

def test_rate_limit_blocks_after_budget():
    """限流按 RATE_LIMIT_CALLS 生效：一次工具研究最多 3 步、每步可能并发多调用，
    3 次/分钟会把正常的 2 步研究掐断（实测第一轮就被拒），所以预算已上调到 12。"""
    from qwen_tuning.agent_tools import RATE_LIMIT_CALLS

    box = ToolBox()
    try:
        results = [box.execute("training_status") for _ in range(RATE_LIMIT_CALLS + 1)]
        assert all(r["ok"] is True for r in results[:RATE_LIMIT_CALLS])
        assert results[RATE_LIMIT_CALLS]["ok"] is False
        assert "限流" in results[RATE_LIMIT_CALLS]["error"]
    finally:
        box.close()


# ---------- 参数与名字映射 ----------

def test_resolve_tool_prefers_exact_quote_over_list():
    box = ToolBox()
    tools = [
        {"name": "stock_quotes_list"},
        {"name": "stock_quotes"},
        {"name": "stock_kline"},
    ]
    assert box._resolve_tool("tdx_quote", tools) == "stock_quotes"
    assert box._resolve_tool("tdx_kline", tools) == "stock_kline"


def test_map_args_fuzzy_alias():
    schema = {"type": "object", "properties": {
        "code": {"type": "string"}, "count": {"type": "integer"},
    }}
    mapped = ToolBox._map_args(schema, {"code": "600519", "days": 60})
    assert mapped["code"] == "600519"
    assert mapped["count"] == 60


def test_normalize_market_infers_from_prefix():
    schema = {"type": "object", "properties": {"market": {"type": "integer"}, "code": {"type": "string"}}}
    mapped = ToolBox._normalize_market(schema, {"code": "sh600519"}, {"code": "sh600519"})
    assert mapped["market"] == 1
    assert mapped["code"] == "600519"

    mapped_sz = ToolBox._normalize_market(schema, {}, {"code": "sz000001"})
    assert mapped_sz["market"] == 0
    assert mapped_sz["code"] == "000001"

    # 回归：schema 默认值已经把 market 填成 1 时，前缀仍须覆盖（否则 sz000001
    # 被当成上证指数，拿 3618 点去比平安银行 12.19 元，交叉校验 100% 误杀）。
    mapped_sz_prefilled = ToolBox._normalize_market(
        schema, {"market": 1, "code": "000001"}, {"code": "sz000001"}
    )
    assert mapped_sz_prefilled["market"] == 0

    mapped_bj = ToolBox._normalize_market(
        schema, {"market": 1, "code": "430047"}, {"code": "bj430047"}
    )
    assert mapped_bj["market"] == 2


def test_map_args_fills_required_period_default():
    """stock_kline 必填 market/code/period，模型只给 code+days 也不能被 MCP 拒。"""
    schema = {
        "type": "object",
        "properties": {
            "market": {"type": "integer"},
            "code": {"type": "string"},
            "period": {"type": "integer"},
            "count": {"type": "string"},
        },
        "required": ["market", "code", "period"],
    }
    mapped = ToolBox._map_args(schema, {"code": "sh600519", "days": 10})
    assert mapped["period"] == 4  # 默认日线
    assert mapped["market"] == 1
    assert mapped["count"] == 10  # 不能因为 schema 写 string 就退化成字符串


def test_map_args_translates_period_alias():
    schema = {"type": "object", "properties": {"period": {"type": "integer"}}}
    assert ToolBox._map_args(schema, {"period": "day"})["period"] == 4
    assert ToolBox._map_args(schema, {"period": "week"})["period"] == 5


def test_mcp_failure_surfaces_error_text():
    """MCP 把校验错误塞在 content 文本里，执行层要判成失败。"""
    bad = {"isError": False, "content": [{"type": "text", "text": "Error executing tool stock_kline: boom"}]}
    assert agent_tools._mcp_failure(bad) is not None
    good = {"content": [{"type": "text", "text": '{"close": 10.0}'}]}
    assert agent_tools._mcp_failure(good) is None


# ---------- K 线量纲归一 + 报价交叉校验 ----------

_QUOTE_ROW = {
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

_KLINE_ROWS_RAW = [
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

_FAKE_TOOLS = [
    {
        "name": "stock_quotes",
        "inputSchema": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "code_list": {"type": "integer"}},
        },
    },
    {
        "name": "stock_kline",
        "inputSchema": {
            "type": "object",
            "properties": {
                "market": {"type": "integer"},
                "code": {"type": "string"},
                "period": {"type": "integer"},
                "count": {"type": "string"},
            },
            "required": ["market", "code", "period"],
        },
    },
]


class _FakeMCPClient:
    """记录调用次序的假 MCP 客户端；接口对齐 MCPClient 用到的部分。"""

    def __init__(self, quote_result: dict, kline_result: dict):
        self._quote = quote_result
        self._kline = kline_result
        self.calls: list[tuple[str, dict]] = []

    def tools_list(self):
        return _FAKE_TOOLS

    def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, arguments))
        return self._quote if name == "stock_quotes" else self._kline

    @property
    def connected(self) -> bool:
        return True

    @property
    def error(self) -> str | None:
        return None

    def close(self) -> None:
        pass


def _quote_result() -> dict:
    return {"structuredContent": {"result": [dict(_QUOTE_ROW)]}, "isError": False}


def _kline_result(rows: list[dict]) -> dict:
    return {
        "content": [
            {"type": "text", "text": json.dumps(r, ensure_ascii=False)} for r in rows
        ],
        "isError": False,
    }


def test_kline_valid_passes_through_with_normalized_data():
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(_KLINE_ROWS_RAW)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519", "days": 10})
        assert out["ok"] is True
        data = out["data"]
        assert data["validation"]["valid"] is True
        assert data["mcp_tool"] == "stock_kline"
        latest = data["normalized"]["bars"][-1]
        assert latest["close"] == pytest.approx(1513.0, abs=1e-3)
        assert latest["turnover"] == pytest.approx(0.4601, abs=1e-3)
        # 原始成功返回字段保留
        assert "result" in data
        # K 线流程先拉报价做参照，再调 K 线
        assert [name for name, _ in box._client.calls] == ["stock_quotes", "stock_kline"]
    finally:
        box.close()


def test_kline_price_mismatch_is_invalid_not_success():
    bad_rows = [dict(r) for r in _KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], close=16000.0, open=16000.0, high=16000.0, low=16000.0)
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(bad_rows)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519"})
        assert out["ok"] is False
        assert "交叉校验" in out["error"]
        assert out["data"]["validation"]["valid"] is False
        assert out["data"]["validation"]["reasons"]
    finally:
        box.close()


def test_kline_invalid_when_quote_reference_fails():
    quote_fail = {
        "isError": False,
        "content": [{"type": "text", "text": "Error executing tool stock_quotes: boom"}],
    }
    box = ToolBox(mcp_client=_FakeMCPClient(quote_fail, _kline_result(_KLINE_ROWS_RAW)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519"})
        assert out["ok"] is False
        assert "报价" in out["error"]
    finally:
        box.close()


def test_quote_tool_passthrough_unchanged():
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(_KLINE_ROWS_RAW)))
    try:
        out = box.execute("tdx_quote", {"code": "sh600519"})
        assert out["ok"] is True
        assert out["data"]["mcp_tool"] == "stock_quotes"
        # 报价工具不套 K 线归一/校验结构
        assert "normalized" not in out["data"]
        assert "validation" not in out["data"]
    finally:
        box.close()


def test_kline_invalid_response_carries_no_bars_or_raw_payload():
    """交叉校验失败：ok=False，返回体里不得带归一化 bars 或原始 K 线 payload。"""
    bad_rows = [dict(r) for r in _KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], close=16000.0, open=16000.0, high=16000.0, low=16000.0)
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(bad_rows)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519"})
        assert out["ok"] is False
        data = out["data"]
        # 代码约束：不可信数据不透传给老师模型/训练样本
        assert "normalized" not in data
        assert "result" not in data
        assert data["validation"]["valid"] is False
        assert any("收盘相对误差" in reason for reason in data["validation"]["reasons"])
    finally:
        box.close()


def test_kline_valid_response_declares_shares_and_yuan_units():
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(_KLINE_ROWS_RAW)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519", "days": 10})
        assert out["ok"] is True
        meta = out["data"]["normalized"]["meta"]
        assert meta["vol_unit"] == "shares"
        assert meta["amount_unit"] == "yuan"
        latest = out["data"]["normalized"]["bars"][-1]
        assert latest["vol"] == 5751546.0
        assert latest["amount"] == 8658151424.0
    finally:
        box.close()


def test_kline_turnover_out_of_range_is_invalid():
    # 折算后换手率仍 >100%：即便价格对上，也必须判 invalid，不进入成功结果。
    bad_rows = [dict(r) for r in _KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], turnover=3_186_060.06)
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(bad_rows)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519"})
        assert out["ok"] is False
        assert "换手率" in out["error"]
        assert out["data"]["validation"]["valid"] is False
        assert "normalized" not in out["data"]
    finally:
        box.close()


def test_kline_reject_writes_forensic_snapshot(tmp_path):
    """拒绝路径要落取证：原始最后一根 bar + 校验指标，便于复现量纲异常。"""
    bad_rows = [dict(r) for r in _KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], close=16000.0, open=16000.0, high=16000.0, low=16000.0)
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(bad_rows)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519", "days": 3})
        assert out["ok"] is False
        # 取证只落盘，不能进模型返回体
        assert "bar_raw" not in out["data"]

        log = tmp_path / "kline_reject.jsonl"
        assert log.exists()
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
        assert len(rows) == 1
        entry = rows[0]
        assert entry["code"] == "sh600519"
        assert entry["args"]["count"] == 3  # days 映射到 MCP 的 count
        assert entry["bar_raw"]["close"] == 16000.0  # 原始量纲，未折算
        assert entry["bar_count"] == len(_KLINE_ROWS_RAW)
        assert entry["validation"]["valid"] is False
        assert entry["validation"]["metrics"]["rel_err"] > 0.005
    finally:
        box.close()


def test_kline_reject_log_failure_does_not_break_tool(tmp_path, monkeypatch):
    """取证落盘失败（路径是目录）只能降级：工具仍然返回 ok=False，不抛异常。"""
    monkeypatch.setattr(agent_tools, "KLINE_REJECT_LOG", tmp_path)
    bad_rows = [dict(r) for r in _KLINE_ROWS_RAW]
    bad_rows[-1] = dict(bad_rows[-1], close=16000.0)
    box = ToolBox(mcp_client=_FakeMCPClient(_quote_result(), _kline_result(bad_rows)))
    try:
        out = box.execute("tdx_kline", {"code": "sh600519"})
        assert out["ok"] is False
        assert "交叉校验" in out["error"]
    finally:
        box.close()
    assert agent_tools.log_kline_reject({"ts": "x"}, path=tmp_path) is False
