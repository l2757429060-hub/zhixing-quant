"""通达信 MCP（stdio JSON-RPC）轻量客户端。

协议：MCP 2024-11-05，stdio 传输按行分隔 JSON-RPC 2.0。

设计约束：
- 模块级只定义类与异常；第三方依赖缺失、子进程起不来，都在 ``connect()`` /
  调用阶段抛 :class:`MCPUnavailable`，**绝不允许在 import 阶段抛异常**。
- 子进程 stderr 重定向到 ``data/logs/tdx_mcp.err.log``；stdout 由后台线程按行消费。
- 每个请求带自增 id，pending 请求用 ``queue.Queue`` 做并发等待；
  进程死掉自动重连一次，仍失败则抛 :class:`MCPUnavailable`。
- 提供 ``close()`` 与上下文管理器；重复 close 安全。

本模块不直接 import ``mcp`` / ``eltdx``，只走标准 stdio 文本协议，
因此主训练环境没装 tdx-mcp 也能被 import 和单测 mock。
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STDERR_LOG = PROJECT_ROOT / "data" / "logs" / "tdx_mcp.err.log"

PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "a-share-quant-selector", "version": "0.1.0"}


class MCPError(RuntimeError):
    """MCP 协议层通用错误。"""


class MCPTimeout(MCPError):
    """等待子进程响应超时。"""


class MCPUnavailable(MCPError):
    """MCP 依赖缺失、子进程起不来或握手失败。训练侧必须捕获并降级。"""


class MCPClient:
    """stdio MCP 客户端：initialize → notifications/initialized → tools/*。"""

    def __init__(
        self,
        command: Sequence[str],
        env: dict[str, str] | None = None,
        timeout: int = 30,
    ):
        self.command = list(command)
        self.env = dict(env or {})
        self.timeout = int(timeout)
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None
        self._reader_eof = threading.Event()
        self._closed = False
        self._connected = False
        self._tools: list[dict[str, Any]] = []
        self._error: str | None = None
        self._reconnect_attempted = False

    # ---------- 生命周期 ----------

    def connect(self) -> None:
        """启动子进程并完成 MCP 握手。已连接时直接返回。"""
        if self._connected:
            return
        self._spawn()
        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": CLIENT_INFO,
                },
            )
            self._notify("notifications/initialized", {})
            self._refresh_tools()
            self._connected = True
            self._error = None
        except MCPError:
            # MCPTimeout / MCPUnavailable 等协议错误原样上抛，不二次包装。
            self._cleanup()
            raise
        except Exception as exc:  # noqa: BLE001 - 其余异常统一包成 Unavailable
            self._cleanup()
            self._error = f"{type(exc).__name__}: {exc}"
            raise MCPUnavailable(self._error) from exc

    def close(self) -> None:
        """释放子进程与后台线程；幂等。"""
        self._closed = True
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except OSError:
                    pass
        reader = self._reader
        if reader is not None and reader.is_alive():
            reader.join(timeout=3)
        self._proc = None
        self._reader = None
        self._connected = False
        with self._lock:
            for q in self._pending.values():
                q.put({"error": {"message": "client closed"}})
            self._pending.clear()

    def __enter__(self) -> "MCPClient":
        self.connect()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ---------- 对外能力 ----------

    def tools_list(self, refresh: bool = False) -> list[dict[str, Any]]:
        """返回 tools/list 的原始工具描述；需要强制刷新时传 refresh=True。"""
        if refresh or not self._tools:
            self._ensure_alive()
            self._refresh_tools()
        return list(self._tools)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """调用 MCP 工具，返回 result 原始字典。"""
        self._ensure_alive()
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        return result if isinstance(result, dict) else {"content": [{"text": str(result)}]}

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def error(self) -> str | None:
        return self._error

    # ---------- 内部实现 ----------

    def _spawn(self) -> None:
        if not self.command:
            raise MCPUnavailable("MCP 启动命令为空")
        STDERR_LOG.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(self.env)
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=open(STDERR_LOG, "a", encoding="utf-8", errors="replace"),
                env=env,
                cwd=str(PROJECT_ROOT),
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except FileNotFoundError as exc:
            raise MCPUnavailable(f"找不到 MCP 可执行文件: {self.command[0]} ({exc})") from exc
        except OSError as exc:
            raise MCPUnavailable(f"启动 MCP 子进程失败: {type(exc).__name__}: {exc}") from exc

        self._reader_eof.clear()
        self._reader = threading.Thread(
            target=self._reader_loop, name="mcp-stdout", daemon=True
        )
        self._reader.start()

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            self._reader_eof.set()
            return
        try:
            while not self._closed and proc.poll() is None:
                line = proc.stdout.readline()
                if line == "":
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg_id = msg.get("id")
                if msg_id is None:
                    continue
                with self._lock:
                    q = self._pending.pop(msg_id, None)
                if q is not None:
                    q.put(msg)
        finally:
            self._reader_eof.set()

    def _refresh_tools(self) -> None:
        result = self._request("tools/list", {})
        if isinstance(result, dict):
            self._tools = list(result.get("tools") or [])
        else:
            self._tools = []

    def _ensure_alive(self) -> None:
        """进程死掉时自动重连一次；重连仍失败抛 MCPUnavailable。"""
        proc = self._proc
        alive = (
            proc is not None
            and proc.poll() is None
            and not self._reader_eof.is_set()
        )
        if alive:
            return
        if self._reconnect_attempted:
            raise MCPUnavailable("MCP 子进程已退出，重连一次后仍不可用")
        self._reconnect_attempted = True
        self._cleanup()
        self._spawn()
        self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
        )
        self._notify("notifications/initialized", {})
        self._refresh_tools()
        self._connected = True

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._ensure_alive()
        if self._proc is None or self._proc.stdin is None:
            raise MCPUnavailable("MCP 子进程未启动")
        req_id = self._next_id
        self._next_id += 1
        reply_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            self._pending[req_id] = reply_q
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params:
            payload["params"] = params
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            raise MCPUnavailable(f"写入 MCP 子进程失败: {type(exc).__name__}: {exc}") from exc

        try:
            msg = reply_q.get(timeout=self.timeout)
        except queue.Empty:
            with self._lock:
                self._pending.pop(req_id, None)
            raise MCPTimeout(f"MCP 调用超时（{self.timeout}s）: {method}")

        if "error" in msg and msg["error"]:
            err = msg["error"]
            raise MCPError(f"MCP 错误 {err.get('code', '?')}: {err.get('message', err)}")
        return msg.get("result") or {}

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params:
            payload["params"] = params
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def _cleanup(self) -> None:
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                pass
        self._proc = None
        self._reader = None
        self._connected = False
        with self._lock:
            self._pending.clear()


# ============ 量纲归一与交叉校验（tdx-mcp 0.2.4 适配层） ============
#
# 实测（600519，2026-12-04 同日）：stock_kline 与 stock_quotes 口径不一致——
#   - 价格 OHLC：K 线约为报价的 10 倍；
#   - 成交量 vol（股）/ 成交额 amount（元）：两侧同口径，不换算；
#   - 换手率：K 线约为报价百分数的 10000 倍（出现 3186% 这类不可能值）。
# 倍率不写死个股：以下函数一律用「K 线收盘 vs 报价收盘」「字段量级」从数据本身推断。

#: 交叉校验阈值：同日 K 线收盘 vs 报价收盘相对误差上限。
CROSS_CHECK_REL_TOLERANCE = 0.005
#: 倍率推断容差：推断价格除数时允许的宽松相对误差（仅用于选倍率，宽于校验阈值）。
INFER_REL_TOLERANCE = 0.05
#: A 股单日换手率合理上限（%）；超出即判异常，不做硬截断。
TURNOVER_MAX_PCT = 100.0

#: 价格候选除数（通达信原始价格按 10**decimal_point 还原，不同接口小数位口径可能差一档）。
_PRICE_DIVISORS = (1, 10, 100, 1000)
#: 换手率候选折算系数（乘到 K 线换手率上，得到与报价一致的百分数口径）。
_TURNOVER_FACTORS = (1.0, 0.1, 0.01, 0.001, 0.0001)

_PRICE_FIELDS = ("open", "close", "high", "low")


def _as_number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_payload(result: Any) -> list[dict[str, Any]]:
    """把 tools/call 返回体拍平成 dict 列表。

    优先取 ``structuredContent.result``（dict 或 list）；否则逐段解析
    ``content[*].text`` 里的 JSON 文本。解析失败的条目跳过，不抛异常。
    """
    rows: list[dict[str, Any]] = []
    if not isinstance(result, dict):
        return rows

    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        payload = structured.get("result")
        if isinstance(payload, dict):
            # 部分工具把 K 线包在 ``{"data": [...], "float_shares": ...}`` 里；
            # 有 data 列表时展开列表，否则按单行快照处理。
            nested = payload.get("data")
            if isinstance(nested, list):
                rows.extend(item for item in nested if isinstance(item, dict))
            else:
                rows.append(payload)
        elif isinstance(payload, list):
            rows.extend(item for item in payload if isinstance(item, dict))

    if not rows:
        for item in result.get("content") or []:
            if not isinstance(item, dict) or item.get("type") != "text":
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                rows.append(parsed)
            elif isinstance(parsed, list):
                rows.extend(p for p in parsed if isinstance(p, dict))
    return rows


def infer_price_divisor(
    kline_close: Any, quote_close: Any
) -> tuple[float, float | None]:
    """用参考报价收盘推断 K 线价格除数。

    返回 ``(divisor, rel_err)``；无参考价时返回 ``(1.0, None)``。
    只有当某个候选除数把相对误差压到 :data:`INFER_REL_TOLERANCE` 以内时，
    才采用非 1 除数——避免把真实涨跌误判成量纲问题。
    """
    k = _as_number(kline_close)
    q = _as_number(quote_close)
    if k is None or q is None or q <= 0 or k <= 0:
        return 1.0, None

    best_d = 1.0
    best_err: float | None = None
    for divisor in _PRICE_DIVISORS:
        err = abs(k / divisor - q) / q
        if best_err is None or err < best_err:
            best_d, best_err = float(divisor), err
    if best_err is not None and best_err <= INFER_REL_TOLERANCE and best_d != 1.0:
        return best_d, best_err
    return 1.0, best_err


def infer_turnover_factor(
    kline_turnover: Any, quote_turnover: Any = None
) -> tuple[float, float | None]:
    """推断换手率折算系数（乘到 K 线换手率上，得到百分数口径）。

    有参考换手率时，选折算后与参考值量级最接近（比值最接近 1）的系数；
    无参考时按量级兜底：反复除以 10 直到落入 ``[0, TURNOVER_MAX_PCT]``。
    """
    k = _as_number(kline_turnover)
    q = _as_number(quote_turnover)
    if k is None:
        return 1.0, None

    if q is not None and q > 0:
        best_f = 1.0
        best_score: float | None = None
        for factor in _TURNOVER_FACTORS:
            norm = k * factor
            if norm < 0:
                continue
            ratio = norm / q
            score = abs(math.log(ratio)) if ratio > 0 else float("inf")
            if best_score is None or score < best_score:
                best_f, best_score = factor, score
        return best_f, k * best_f

    chosen = 1.0
    for factor in _TURNOVER_FACTORS:
        if k * factor <= TURNOVER_MAX_PCT:
            chosen = factor
            break
    return chosen, k * chosen


def normalize_kline(kline_result: Any, quote_result: Any | None = None) -> dict[str, Any]:
    """把 stock_kline 返回体归一到 stock_quotes 口径。

    - 价格（open/close/high/low）：按推断除数折算；
    - 换手率：按推断系数折算成百分数；
    - 成交量 vol（股）/ 成交额 amount（元）：实测与报价同口径，不换算；
    - 不改动原始返回，归一结果另放在 ``bars`` 里。

    返回 ``{"bars", "meta", "warnings"}``。
    """
    bars_raw = extract_payload(kline_result)
    quote_rows = extract_payload(quote_result) if quote_result is not None else []
    quote = quote_rows[0] if quote_rows else {}

    ref_close = _as_number(quote.get("close")) or _as_number(quote.get("pre_close"))
    latest = bars_raw[-1] if bars_raw else {}
    divisor, _ = infer_price_divisor(latest.get("close"), ref_close)

    q_turnover = _as_number(quote.get("turnover"))
    turnover_factor, _ = infer_turnover_factor(
        latest.get("turnover"), q_turnover if quote else None
    )

    bars: list[dict[str, Any]] = []
    warnings: list[str] = []
    prev_close: float | None = None
    for bar in bars_raw:
        out = dict(bar)
        for field in _PRICE_FIELDS:
            val = _as_number(out.get(field))
            if val is not None:
                out[field] = round(val / divisor, 4)
        t_val = _as_number(out.get("turnover"))
        if t_val is not None:
            # 保留折算前的原始换手率，区间校验判 invalid 时随原因字符串一并回传，便于排查。
            out["turnover_raw"] = t_val
            out["turnover"] = round(t_val * turnover_factor, 4)
        close = _as_number(out.get("close"))
        if close is not None and prev_close:
            out["pct_change"] = round((close / prev_close - 1) * 100, 4)
        else:
            out["pct_change"] = None
        prev_close = close
        bars.append(out)

    if not bars:
        warnings.append("kline payload 为空或无法解析")

    meta = {
        "price_divisor": divisor,
        "turnover_factor": turnover_factor,
        "has_quote_reference": bool(quote),
        "vol_unit": "shares",
        "amount_unit": "yuan",
        "bar_count": len(bars),
    }
    return {"bars": bars, "meta": meta, "warnings": warnings}


def cross_check_kline(bars: list[dict[str, Any]], quote: dict[str, Any]) -> dict[str, Any]:
    """K 线与实时报价交叉校验。

    同日（报价不带日期时取最新一根 K 线）收盘相对误差 >
    :data:`CROSS_CHECK_REL_TOLERANCE` 判该批 invalid；换手率落在
    ``[0, 100]%`` 之外、价格非正同样判 invalid。
    返回 ``{"valid", "reasons", "metrics"}``，reasons 可供 agent_tools 透传。
    """
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "rel_err": None,
        "ref_close": None,
        "kline_close": None,
        "bar_date": None,
        "turnover": None,
        "turnover_raw": None,
    }

    ref_close = _as_number(quote.get("close")) or _as_number(quote.get("pre_close"))
    if ref_close is None or ref_close <= 0:
        reasons.append("quote 缺少可用收盘价，无法交叉校验")
        return {"valid": False, "reasons": reasons, "metrics": metrics}

    if not bars:
        reasons.append("kline 为空，无法交叉校验")
        return {"valid": False, "reasons": reasons, "metrics": metrics}

    bar = bars[-1]
    k_close = _as_number(bar.get("close"))
    metrics["ref_close"] = ref_close
    metrics["kline_close"] = k_close
    metrics["bar_date"] = bar.get("datetime") or bar.get("date")
    metrics["turnover"] = _as_number(bar.get("turnover"))
    metrics["turnover_raw"] = _as_number(bar.get("turnover_raw"))

    if k_close is None or k_close <= 0:
        reasons.append("kline 收盘价缺失或非正")
    else:
        rel_err = abs(k_close - ref_close) / ref_close
        metrics["rel_err"] = round(rel_err, 6)
        if rel_err > CROSS_CHECK_REL_TOLERANCE:
            reasons.append(
                f"收盘相对误差 {rel_err * 100:.3f}% "
                f"> {CROSS_CHECK_REL_TOLERANCE * 100:.1f}%"
            )

    for idx, b in enumerate(bars):
        t = _as_number(b.get("turnover"))
        if t is not None and (t < 0 or t > TURNOVER_MAX_PCT):
            raw = b.get("turnover_raw", t)
            reasons.append(
                f"第 {idx + 1} 根 K 线换手率 {t}% 超出 "
                f"[0, {TURNOVER_MAX_PCT:.0f}]% 合理区间（原始值={raw}）"
            )
            break
        for field in _PRICE_FIELDS:
            v = _as_number(b.get(field))
            if v is not None and v <= 0:
                reasons.append(f"第 {idx + 1} 根 K 线 {field} 非正")
                break

    return {"valid": not reasons, "reasons": reasons, "metrics": metrics}


def validate_kline_against_quote(
    kline_result: Any, quote_result: Any | None = None
) -> dict[str, Any]:
    """归一 + 交叉校验一步完成，返回 ``{"normalized", "validation"}``。"""
    normalized = normalize_kline(kline_result, quote_result)
    quote_rows = extract_payload(quote_result) if quote_result is not None else []
    quote = quote_rows[0] if quote_rows else {}
    validation = cross_check_kline(normalized["bars"], quote)
    return {"normalized": normalized, "validation": validation}


__all__ = [
    "MCPClient",
    "MCPError",
    "MCPTimeout",
    "MCPUnavailable",
    "CROSS_CHECK_REL_TOLERANCE",
    "INFER_REL_TOLERANCE",
    "TURNOVER_MAX_PCT",
    "extract_payload",
    "infer_price_divisor",
    "infer_turnover_factor",
    "normalize_kline",
    "cross_check_kline",
    "validate_kline_against_quote",
]
