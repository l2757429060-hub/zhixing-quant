"""老师模型可调用的白名单工具集（最多 8 个）。

分成两类：
- 本地工具：因子表达式校验、历史因子/轮次回顾、训练状态读取；不依赖网络。
- 通达信工具（``tdx_*``）：走 :class:`qwen_tuning.mcp_client.MCPClient`，
  工具名与参数名一律以 ``tools/list`` 的 ``inputSchema`` 动态匹配，不硬编码。

容错边界（训练循环不能因为工具失败中断）：
- :meth:`ToolBox.execute` 永不抛异常，统一返回 ``{"ok", "data"|"error", "ms"}``；
- 单个工具 30s 超时；整体限频 12 次/分钟；
- MCP 未安装或断线时，``tdx_*`` 统一返回不可用错误，本地工具照常可用；
- :meth:`ToolBox.status` 给看板/训练循环标红用。
"""
from __future__ import annotations

import importlib.util
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Callable

from qwen_tuning.mcp_client import (
    MCPClient,
    MCPError,
    extract_payload,
    validate_kline_against_quote,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_PY = PROJECT_ROOT / ".venv-qwen" / "Scripts" / "python.exe"

logger = logging.getLogger(__name__)

# 交叉校验拒绝时 raw payload 不进模型返回体，但排查「相对误差 296757%」这类
# 量纲异常必须看原始值，故单独落一份取证台账。
KLINE_REJECT_LOG = PROJECT_ROOT / "data" / "logs" / "kline_reject.jsonl"


def log_kline_reject(entry: dict[str, Any], path: Path | None = None) -> bool:
    """被拒 K 线的取证快照追加落盘；落盘失败只记日志不抛（取证不能拖垮工具调用）。"""
    target = Path(path) if path is not None else KLINE_REJECT_LOG
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return True
    except OSError:
        logger.exception("kline_reject 落盘失败: %s", target)
        return False

TOOL_TIMEOUT_S = 30.0
RATE_LIMIT_CALLS = 12
RATE_LIMIT_WINDOW_S = 60.0

#: MCP 侧必填、模型又常常省略的字段默认值（market 1=沪市，period 4=日线）。
_REQUIRED_DEFAULTS: dict[str, Any] = {"market": 1, "period": 4, "start": 0}

#: 这些字段 MCP 的 JSON Schema 常把它们写成 string，但实现里按 int 比较，统一转成 int。
_INT_FIELDS = {"market", "period", "count", "start", "times"}

#: 口语周期 → 通达信周期编码。
_PERIOD_ALIASES: dict[str, int] = {    "1m": 7, "5m": 0, "15m": 1, "30m": 2, "60m": 3, "1h": 3,
    "day": 4, "d": 4, "daily": 4, "日": 4, "日线": 4,
    "week": 5, "w": 5, "周": 5, "周线": 5,
    "month": 6, "m": 6, "月": 6, "月线": 6,
    "quarter": 10, "季": 10, "year": 11, "年": 11,
}


def _mcp_failure(result: Any) -> str | None:
    """MCP tools/call 的校验/执行错误藏在 content 文本里，这里捞出来。"""
    if not isinstance(result, dict):
        return None
    if result.get("isError"):
        flag = True
    else:
        flag = False
    texts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            texts.append(str(item.get("text") or ""))
    blob = "\n".join(texts)
    if flag or blob.startswith("Error executing tool") or "validation error for" in blob[:200]:
        detail = blob.splitlines()[0] if blob else "MCP 返回错误"
        return detail[:300]
    return None
#: 我们的 tdx 工具名 → MCP 侧候选关键字 / 排除关键字。
_MCP_BINDINGS: dict[str, dict[str, list[str]]] = {
    "tdx_quote": {
        "keywords": ["quote", "quotes", "行情"],
        "exclude": [
            "kline", "k_line", "finance", "f10", "index", "block", "goods", "futures",
            "list", "details", "momentum", "zjlx", "monitor", "auction", "transaction",
            "unusual", "tick", "belong", "orders", "multi", "history", "board",
        ],
    },
    "tdx_kline": {
        "keywords": ["kline", "k_line", "k-line", "klines"],
        "exclude": ["tick", "transaction", "auction", "unusual", "list", "details", "goods"],
    },
    "tdx_finance": {
        "keywords": ["finance", "financial", "f10"],
        "exclude": ["quote", "kline", "index", "goods"],
    },
    "tdx_index_quote": {
        "keywords": ["index"],
        "exclude": ["kline", "finance", "f10", "block", "goods", "quote"],
    },
    "tdx_turnover": {
        # qwen4 实测：MCP 侧没有独立换手率工具，turnover 在 stock_quotes 快照里，
        # 所以这里直接绑定行情工具，避免“工具名不可用”导致老师白调一次。
        "keywords": ["quote", "quotes", "行情"],
        "exclude": [
            "kline", "k_line", "finance", "f10", "index", "block", "goods", "futures",
            "list", "details", "momentum", "zjlx", "monitor", "auction", "transaction",
            "unusual", "tick", "belong", "orders", "multi", "history", "board",
        ],
    },
}

#: OpenAI 兼容的 tools schema（native 模式直接塞进请求体）。
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "validate_factor",
            "description": "校验因子表达式：白名单/语法是否合规，并给出结构签名与是否与历史因子重复。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "待校验的因子表达式"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factor_history",
            "description": "读取最近一轮 run 目录下已产出的因子表达式与各轮评分，避免重复造因子。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "最多返回多少条历史因子", "default": 20},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "training_status",
            "description": "读取当前训练控制参数（暂停/轮数/学习率/样本数）与心跳阶段。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tdx_quote",
            "description": "查询 A 股个股实时行情快照（现价、涨跌幅、量比等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，如 sh600519 / sz000001"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tdx_kline",
            "description": "查询个股历史日 K 线（最近 N 根）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，如 sh600519"},
                    "days": {"type": "integer", "description": "返回最近多少根日 K", "default": 60},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tdx_finance",
            "description": "查询个股基础财务数据（股本、净资产、利润等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，如 sh600519"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tdx_index_quote",
            "description": "查询大盘指数实时行情（上证指数、沪深300等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "指数代码，如 000001 / sh000300"},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tdx_turnover",
            "description": "查询个股换手率（复用行情快照里的 turnover 字段，qwen4 实测只认 stock_quotes）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，如 sh600519"},
                },
                "required": ["code"],
            },
        },
    },
]

_TOOL_NAMES = {spec["function"]["name"] for spec in TOOL_SPECS}


def _tdx_installed() -> bool:
    """tdx-mcp 是否可用：当前解释器可 import，或 qwen venv 已落包。"""
    if importlib.util.find_spec("tdx_mcp") is not None:
        return True
    if importlib.util.find_spec("mcpServer") is not None:
        return True
    qwen_site = QWEN_PY.parent.parent / "Lib" / "site-packages"
    if QWEN_PY.exists() and (qwen_site / "mcpServer.py").exists():
        return True
    return False


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


class ToolBox:
    """本地 + 通达信白名单工具的统一执行入口。"""

    def __init__(
        self,
        mcp_client: MCPClient | None = None,
        run_dir: str | Path | None = None,
        mcp_command: list[str] | None = None,
        mcp_env: dict[str, str] | None = None,
        mcp_timeout: int = 30,
    ):
        self._client = mcp_client
        self._owns_client = mcp_client is None
        # PyPI tdx-mcp 0.2.4 顶层模块为 mcpServer（main 入口）；
        # 其它分支包曾用 `python -m tdx_mcp.server`，这里以实际安装包为准，
        # 需要换入口时可通过 mcp_command 覆盖。
        self._mcp_command = mcp_command or [
            str(QWEN_PY if QWEN_PY.exists() else "python"),
            "-m",
            "mcpServer",
        ]
        self._mcp_env = mcp_env
        self._mcp_timeout = mcp_timeout
        self._run_dir_override = run_dir
        self._rate_lock = threading.Lock()
        self._call_times: list[float] = []
        self._mcp_error: str | None = None
        self._resolved: dict[str, str] = {}
        self._handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "validate_factor": self._validate_factor,
            "factor_history": self._factor_history,
            "training_status": self._training_status,
            "tdx_quote": lambda args: self._call_mcp("tdx_quote", args),
            "tdx_kline": lambda args: self._call_mcp("tdx_kline", args),
            "tdx_finance": lambda args: self._call_mcp("tdx_finance", args),
            "tdx_index_quote": lambda args: self._call_mcp("tdx_index_quote", args),
            "tdx_turnover": lambda args: self._call_mcp("tdx_turnover", args),
        }

    # ---------- 对外入口 ----------

    def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """执行工具；永不抛异常。返回 ``{"ok", "data"|"error", "ms"}``。"""
        args = dict(args or {})
        started = time.monotonic()
        handler = self._handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"未知工具: {name}", "ms": self._elapsed(started)}

        if not self._allow_call():
            return {"ok": False, "error": "工具调用限流（12 次/分钟）", "ms": self._elapsed(started)}

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(handler, args)
                data = future.result(timeout=TOOL_TIMEOUT_S)
            if isinstance(data, dict) and "ok" in data and not data["ok"]:
                return {
                    "ok": False,
                    "error": str(data.get("error") or "工具执行失败"),
                    "data": data,
                    "ms": self._elapsed(started),
                }
            return {"ok": True, "data": data, "ms": self._elapsed(started)}
        except FuturesTimeout:
            return {"ok": False, "error": f"工具执行超时（{TOOL_TIMEOUT_S:.0f}s）", "ms": self._elapsed(started)}
        except Exception as exc:  # noqa: BLE001 - 统一兜底，绝不上抛
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "ms": self._elapsed(started)}

    def status(self) -> dict[str, Any]:
        """给看板/循环标红：MCP 是否安装、是否连接、工具数、最近错误。"""
        installed = _tdx_installed()
        connected = bool(self._client is not None and self._client.connected)
        tools_n = 0
        if connected:
            try:
                tools_n = len(self._client.tools_list())
            except MCPError:
                connected = False
        err = self._mcp_error
        if self._client is not None and self._client.error:
            err = err or self._client.error
        return {
            "mcp": {
                "installed": installed,
                "connected": connected,
                "tools": tools_n,
                "error": err,
            },
            "tools": [spec["function"]["name"] for spec in TOOL_SPECS],
        }

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "ToolBox":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------- 本地工具 ----------

    def _resolve_run_dir(self) -> Path:
        from qwen_tuning import train_control

        return train_control.resolve_run_dir(self._run_dir_override)

    def _validate_factor(self, args: dict[str, Any]) -> dict[str, Any]:
        from qwen_tuning.scoring import structural_key
        from qwen_tuning.tasks import validate_factor_expr

        expr = str(args.get("expression") or "").strip()
        if not expr:
            return {"ok": False, "error": "expression 不能为空"}

        probe = {
            "name": "probe",
            "hypothesis": "probe",
            "expression": expr,
            "direction": 1,
            "rationale": "probe",
        }
        errors = validate_factor_expr(probe)
        struct = structural_key(expr)

        # 与历史 expressions.json 查重（结构签名 + 原文）。
        run_dir = self._resolve_run_dir()
        history = _read_json(run_dir / "expressions.json") or []
        history_exprs = {str(e).strip() for e in history if isinstance(e, str)}
        history_structs = {structural_key(e) for e in history_exprs}
        duplicate = expr in history_exprs or struct in history_structs

        return {
            "expr_valid": not errors,
            "errors": errors,
            "struct_key": struct,
            "duplicate": duplicate,
        }

    def _factor_history(self, args: dict[str, Any]) -> dict[str, Any]:
        limit = int(args.get("limit") or 20)
        limit = max(1, min(limit, 200))
        run_dir = self._resolve_run_dir()

        expressions = _read_json(run_dir / "expressions.json") or []
        if not isinstance(expressions, list):
            expressions = []
        expressions = [str(e) for e in expressions if isinstance(e, str)][-limit:]

        rounds: list[dict[str, Any]] = []
        rounds_path = run_dir / "rounds.jsonl"
        if rounds_path.exists():
            for line in rounds_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rounds.append({
                    "round": row.get("round"),
                    "score": (row.get("score") or {}).get("score"),
                    "schema_rate": (row.get("eval") or {}).get("schema_rate"),
                    "quality_mean": (row.get("quality") or {}).get("quality_mean"),
                    "promoted": row.get("promoted"),
                })
        rounds = rounds[-limit:][::-1]
        return {"n_expressions": len(expressions), "expressions": expressions, "rounds": rounds}

    def _training_status(self, args: dict[str, Any]) -> dict[str, Any]:
        from qwen_tuning import train_control

        run_dir = self._resolve_run_dir()
        control = train_control.load(run_dir)
        heartbeat = _read_json(run_dir / "heartbeat.json") or {}
        return {"control": control, "heartbeat": heartbeat}

    # ---------- 通达信 MCP 工具 ----------

    def _get_client(self) -> MCPClient | None:
        if self._client is not None:
            return self._client
        if not _tdx_installed():
            self._mcp_error = "tdx-mcp 未安装"
            return None
        try:
            self._client = MCPClient(
                self._mcp_command, env=self._mcp_env, timeout=self._mcp_timeout
            )
            self._client.connect()
            return self._client
        except MCPError as exc:
            self._mcp_error = str(exc)
            return None

    def _call_mcp(self, our_name: str, args: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        if client is None:
            return {"ok": False, "error": "tdx-mcp 未安装/未连接", "available": []}

        tools = client.tools_list()
        mcp_name = self._resolve_tool(our_name, tools)
        if not mcp_name:
            return {
                "ok": False,
                "error": "工具名不可用",
                "available": [t.get("name", "") for t in tools],
            }

        tool_meta = next((t for t in tools if t.get("name") == mcp_name), {})
        schema = tool_meta.get("inputSchema") or {}
        mcp_args = self._map_args(schema, args)
        mcp_args = self._normalize_market(schema, mcp_args, args)

        if our_name == "tdx_kline":
            return self._call_kline_with_quote_check(
                client, tools, args, mcp_name, mcp_args
            )

        result = client.call_tool(mcp_name, mcp_args)
        failure = _mcp_failure(result)
        if failure:
            return {"ok": False, "error": failure, "mcp_tool": mcp_name, "args": mcp_args}
        return {"mcp_tool": mcp_name, "result": result}

    def _fetch_quote_reference(
        self,
        client: MCPClient,
        tools: list[dict[str, Any]],
        raw_args: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """为 K 线交叉校验拉一份实时报价；返回 ``(quote_result, failure)``。"""
        quote_name = self._resolve_tool("tdx_quote", tools)
        if not quote_name:
            return None, {
                "ok": False,
                "error": "报价工具不可用，无法交叉校验 K 线",
                "available": [t.get("name", "") for t in tools],
            }
        quote_meta = next((t for t in tools if t.get("name") == quote_name), {})
        quote_schema = quote_meta.get("inputSchema") or {}
        quote_args = self._map_args(quote_schema, raw_args)
        quote_args = self._normalize_market(quote_schema, quote_args, raw_args)
        quote_result = client.call_tool(quote_name, quote_args)
        if _mcp_failure(quote_result):
            return None, {
                "ok": False,
                "error": "报价调用失败，无法交叉校验 K 线",
                "mcp_tool": quote_name,
            }
        return quote_result, None

    def _call_kline_with_quote_check(
        self,
        client: MCPClient,
        tools: list[dict[str, Any]],
        raw_args: dict[str, Any],
        kline_name: str,
        kline_args: dict[str, Any],
    ) -> dict[str, Any]:
        """先取报价参照，再调 K 线；归一化后做交叉校验，invalid 不透传给老师。"""
        quote_result, failure = self._fetch_quote_reference(client, tools, raw_args)
        if failure is not None:
            failure.setdefault("mcp_tool", kline_name)
            return failure

        kline_result = client.call_tool(kline_name, kline_args)
        failure = _mcp_failure(kline_result)
        if failure:
            return {"ok": False, "error": failure, "mcp_tool": kline_name, "args": kline_args}

        packed = validate_kline_against_quote(kline_result, quote_result)
        validation = packed["validation"]
        if not validation["valid"]:
            # 代码约束（不可放宽）：交叉校验未通过一律 ok=False。
            # 归一化 bars 与原始 K 线 payload 都不允许进入返回体——
            # 老师模型/训练样本拿不到这批不可信数据；原因字符串带相对误差数值，
            # 调用方据此拒绝入库，禁止“打个 warning 继续喂”。
            payload = extract_payload(kline_result)
            log_kline_reject(
                {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "code": raw_args.get("code"),
                    "args": kline_args,
                    "bar_raw": payload[-1] if payload else None,
                    "bar_count": len(payload),
                    "validation": validation,
                }
            )
            return {
                "ok": False,
                "error": "K 线未通过与实时报价的交叉校验: " + "; ".join(validation["reasons"]),
                "validation": validation,
                "mcp_tool": kline_name,
                "args": kline_args,
            }
        return {
            "mcp_tool": kline_name,
            "result": kline_result,
            "normalized": packed["normalized"],
            "validation": validation,
        }

    @staticmethod
    def _normalize_market(
        schema: dict[str, Any],
        mcp_args: dict[str, Any],
        raw_args: dict[str, Any],
    ) -> dict[str, Any]:
        """按代码前缀推断市场（SH=1/SZ=0/BJ=2），并剥掉 sh/sz/bj 前缀。"""
        props = schema.get("properties") if isinstance(schema, dict) else None
        props = props if isinstance(props, dict) else {}
        raw_code = str(raw_args.get("code") or mcp_args.get("code") or "")
        low = raw_code.lower()
        bare = raw_code
        market: int | None = None
        if low.startswith("sh"):
            market, bare = 1, raw_code[2:]
        elif low.startswith("sz"):
            market, bare = 0, raw_code[2:]
        elif low.startswith("bj"):
            market, bare = 2, raw_code[2:]
        if "code" in props or "code" in mcp_args:
            mcp_args["code"] = bare
        if market is not None:
            # 代码前缀是权威量：_map_args 会按 schema 默认值塞 market=1（沪市），
            # 若这里只补不改，sz000001 会被当成上证指数（000001）去查，
            # 拿回 3618.69 点去比平安银行 12.19 元，交叉校验必然误杀。
            if "market" in props or "market" in mcp_args:
                mcp_args["market"] = market
            if "code_list" in props and "code_list" not in mcp_args:
                mcp_args["code_list"] = market
        return mcp_args

    def _resolve_tool(self, our_name: str, tools: list[dict[str, Any]]) -> str | None:
        if our_name in self._resolved:
            return self._resolved[our_name]
        cfg = _MCP_BINDINGS.get(our_name, {"keywords": [], "exclude": []})
        suffix = our_name[4:]  # 去掉 tdx_ 前缀
        best: str | None = None
        best_score = 0
        for tool in tools:
            name = str(tool.get("name", ""))
            low = name.lower()
            if any(ex in low for ex in cfg["exclude"]):
                continue
            score = 0
            if name == our_name:
                score += 100
            if suffix and suffix in low:
                score += 10
            if any(kw in low for kw in cfg["keywords"]):
                score += 5
            if score > best_score:
                best, best_score = name, score
        if best:
            self._resolved[our_name] = best
        return best

    @staticmethod
    def _map_args(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        props = schema.get("properties") if isinstance(schema, dict) else None
        props = props if isinstance(props, dict) else {}
        aliases = {
            "code": ["code", "codes", "security", "security_code", "stock", "symbol", "market_code", "code_list"],
            "days": ["count", "count_kline", "days", "num", "n", "size", "limit"],
        }
        mapped: dict[str, Any] = {}
        for our_key, value in args.items():
            if our_key in props:
                mapped[our_key] = value
                continue
            picked = False
            for alias in aliases.get(our_key, []):
                if alias in props:
                    mapped[alias] = value
                    picked = True
                    break
            if not picked:
                for prop in props:  # 模糊：参数名互相包含
                    if our_key in prop or prop in our_key:
                        mapped[prop] = value
                        picked = True
                        break
            if not picked:
                mapped[our_key] = value
        # MCP 侧必填但模型常常不传的字段：补默认值（日线=4，沪市=1）
        required = schema.get("required") if isinstance(schema, dict) else None
        for prop in required or []:
            if prop not in mapped and prop in _REQUIRED_DEFAULTS:
                mapped[prop] = _REQUIRED_DEFAULTS[prop]
        # 周期既可能是数字也可能是 "day"/"week" 这类口语，统一成 MCP 的整数编码
        period = mapped.get("period")
        if isinstance(period, str):
            key = period.strip().lower()
            if key in _PERIOD_ALIASES:
                mapped["period"] = _PERIOD_ALIASES[key]
        # 按 schema 声明的类型纠正，避免 pydantic 校验失败
        for key, value in list(mapped.items()):
            if key in _INT_FIELDS:
                if isinstance(value, str) and value.strip().lstrip("-").isdigit():
                    mapped[key] = int(value)
                continue
            spec = props.get(key) or {}
            typ = spec.get("type") if isinstance(spec, dict) else None
            if typ == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
                mapped[key] = str(int(value)) if float(value).is_integer() else str(value)
            elif typ == "integer" and isinstance(value, str):
                text = value.strip()
                if text.lstrip("-").isdigit():
                    mapped[key] = int(text)
        return mapped

    # ---------- 限流 / 计时 ----------

    def _allow_call(self) -> bool:
        now = time.monotonic()
        with self._rate_lock:
            self._call_times = [t for t in self._call_times if now - t < RATE_LIMIT_WINDOW_S]
            if len(self._call_times) >= RATE_LIMIT_CALLS:
                return False
            self._call_times.append(now)
            return True

    @staticmethod
    def _elapsed(started: float) -> float:
        return round((time.monotonic() - started) * 1000, 1)


__all__ = ["TOOL_SPECS", "TOOL_NAMES", "ToolBox"]

