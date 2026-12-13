"""
统一日志 / 事件模块 — 控制台 + 文本文件 + JSONL 事件流三通道。

设计目标（2026-12 日志改造）：
  1. 兼容旧用法：``get_logger(name).info(...)`` 行为不变，文本格式不变；
  2. 结构化事件：任何模块都可以 ``logger.event("stage.end", stage="DataLoad", duration_ms=12.3)``，
     事件同时落到 ``logs/events.jsonl``（一行一个 JSON，便于 grep / jq / 回放）；
  3. 运行追踪：每个 run 有唯一 ``run_id``（contextvar + 环境变量，可跨线程/子进程），
     文本日志保持原格式，JSONL 里带 run_id / thread / process，便于把一次选股的
     所有事件串成一条链；
  4. 覆盖兜底：``timed()`` 记起止与耗时、``traced`` 装饰器记调用边界、
     ``install_hooks()`` 捕获未处理异常（主线程 / 子线程 / 不可抛出异常 / 进程退出），
     不再有"静默失败"的黑洞。

用法::

    from utils.logger import get_logger, event, timed, run_context

    logger = get_logger(__name__)
    logger.info("选股开始")
    logger.event("notify.sent", channel="dingtalk", parts=3)

    with run_context("selection", category="all"):
        with timed("stage.DataLoad", logger=logger, stocks=5300) as t:
            ...
            t["kept"] = 5120          # 结束时一并写入事件

环境变量：
    LOG_LEVEL        控制台级别（默认 INFO）
    LOG_FILE_LEVEL   文本文件级别（默认 DEBUG）
    LOG_EVENT_LEVEL  JSONL 事件级别（默认 DEBUG）
    LOG_JSON=0       关闭 JSONL 事件流
    LOG_DIR          日志目录（默认 <project>/logs，pytest 下强制 logs/pytest）
"""

from __future__ import annotations

import atexit
import contextvars
import functools
import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Iterator

# ── 缓存目录收束到项目下 ──
_project_root = Path(__file__).resolve().parent.parent
_cache_dir = _project_root / ".cache"
_cache_dir.mkdir(exist_ok=True)

# matplotlib 字体缓存
os.environ.setdefault("MPLCONFIGDIR", str(_cache_dir / "matplotlib"))

# Python 字节码缓存（需 Python 3.8+）
if "PYTHONPYCACHEPREFIX" not in os.environ:
    os.environ["PYTHONPYCACHEPREFIX"] = str(_cache_dir / "python")

# Windows 控制台默认使用 GBK，无法输出 emoji/Unicode 符号
# 在模块导入时统一切换到 UTF-8，避免 UnicodeEncodeError
for _stream_name in ('stdout', 'stderr'):
    _stream = getattr(sys, _stream_name, None)
    if _stream and hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8')
        except Exception:
            pass


_RUN_ID_ENV = "QUANT_RUN_ID"
_DEFAULT_RUN_ID = "-"

_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("quant_run_id", default=_DEFAULT_RUN_ID)
# 附加到每条日志的字段（模块/流程级上下文），例如 {"symbol": "600000"}
_extra_fields: contextvars.ContextVar[dict] = contextvars.ContextVar("quant_log_fields", default={})

_t0 = time.time()
_initialized = False
_log_dir: Path | None = None
_event_file: Path | None = None


# ──────────────────────────────────────────────────────────────
# run_id / 上下文
# ──────────────────────────────────────────────────────────────
def new_run_id(kind: str = "run") -> str:
    """生成形如 ``selection-20261204-213012-a1b2c3`` 的运行 ID。"""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{kind}-{stamp}-{uuid.uuid4().hex[:6]}"


def set_run_id(run_id: str) -> str:
    """设置当前上下文的 run_id；同时写入环境变量，让子线程/子进程也继承。"""
    _run_id.set(run_id)
    try:
        os.environ[_RUN_ID_ENV] = run_id
    except Exception:
        pass
    return run_id


def current_run_id() -> str:
    """当前 run_id；线程/子进程没有 contextvar 时回落到环境变量。"""
    rid = _run_id.get()
    if rid and rid != _DEFAULT_RUN_ID:
        return rid
    return os.environ.get(_RUN_ID_ENV, _DEFAULT_RUN_ID)


@contextmanager
def run_context(kind: str = "run", run_id: str | None = None, **fields) -> Iterator[str]:
    """一次完整运行的上下文：分配 run_id，并记录 ``<kind>.run.start/end`` 事件。"""
    rid = run_id or new_run_id(kind)
    token = _run_id.set(rid)
    prev_env = os.environ.get(_RUN_ID_ENV)
    set_run_id(rid)
    log = get_logger("run")
    started = time.perf_counter()
    log.event(f"{kind}.run.start", kind=kind, **fields)
    status = "ok"
    try:
        yield rid
    except BaseException as exc:  # noqa: BLE001 - 需要记录后原样抛出
        status = "error"
        log.event(f"{kind}.run.error", level=logging.ERROR,
                  kind=kind, error=f"{type(exc).__name__}: {exc}", exc_info=True, **fields)
        raise
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        if status == "ok":
            log.event(f"{kind}.run.end", kind=kind, duration_ms=duration_ms, **fields)
        if prev_env is None:
            os.environ.pop(_RUN_ID_ENV, None)
        else:
            os.environ[_RUN_ID_ENV] = prev_env
        _run_id.reset(token)


@contextmanager
def run_scope(kind: str = "run", **fields) -> Iterator[str]:
    """在已有 run 内复用 run_id（仅记录起止事件），没有则新建一个 run。

    用于被外层（WebUI / 调度器）包裹的子流程，避免 run_id 被反复重置。
    """
    if current_run_id() != _DEFAULT_RUN_ID:
        log = get_logger("run")
        rid = current_run_id()
        started = time.perf_counter()
        log.event(f"{kind}.run.start", kind=kind, nested=True, **fields)
        try:
            yield rid
        except BaseException as exc:  # noqa: BLE001
            log.event(f"{kind}.run.error", level=logging.ERROR, kind=kind, nested=True,
                      error=f"{type(exc).__name__}: {exc}", exc_info=True, **fields)
            raise
        else:
            log.event(f"{kind}.run.end", kind=kind, nested=True,
                      duration_ms=round((time.perf_counter() - started) * 1000, 1), **fields)
    else:
        with run_context(kind, **fields) as rid:
            yield rid


@contextmanager
def log_context(**fields) -> Iterator[dict]:
    """临时给上下文内的所有日志附加字段（会合并到 JSONL 的 fields 里）。"""
    merged = {**_extra_fields.get(), **fields}
    token = _extra_fields.set(merged)
    try:
        yield merged
    finally:
        _extra_fields.reset(token)


def current_fields() -> dict:
    """当前上下文字段（只读副本）。"""
    return dict(_extra_fields.get())


# ──────────────────────────────────────────────────────────────
# 事件核心
# ──────────────────────────────────────────────────────────────
def _jsonable(value: Any) -> Any:
    """把事件字段转成可 JSON 序列化的结构（DataFrame/numpy/Path 等都降级为 str）。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)  # numpy / pandas 标量
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    try:
        return str(value)
    except Exception:
        return "<unserializable>"


def _format_fields(fields: dict) -> str:
    if not fields:
        return ""
    parts = []
    for key, value in fields.items():
        text = value if isinstance(value, str) else _jsonable(value)
        if isinstance(text, (dict, list)):
            text = json.dumps(text, ensure_ascii=False)
        text = str(text).replace("\n", " ")
        if len(text) > 400:
            text = text[:400] + "…"
        parts.append(f"{key}={text}")
    return " ".join(parts)


class _ContextFilter(logging.Filter):
    """给每条记录补齐 run_id / 上下文字段。"""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if not getattr(record, "run_id", None):
            record.run_id = current_run_id()
        base = _extra_fields.get()
        own = getattr(record, "event_fields", None)
        if base:
            record.event_fields = {**base, **(own or {})}
        elif own is None:
            record.event_fields = None
        return True


class JsonEventFormatter(logging.Formatter):
    """一行一个 JSON 的事件格式（含 run_id / 线程 / 异常栈）。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "run_id": getattr(record, "run_id", _DEFAULT_RUN_ID),
            "thread": record.threadName,
            "message": record.getMessage(),
        }
        event_name = getattr(record, "event", None)
        if event_name:
            payload["event"] = event_name
        fields = getattr(record, "event_fields", None)
        if fields:
            payload["fields"] = _jsonable(fields)
        if record.exc_info:
            payload["exc"] = {
                "type": getattr(record.exc_info[0], "__name__", "Exception"),
                "message": str(record.exc_info[1]),
                "traceback": (self.formatException(record.exc_info) or "")[-4000:],
            }
        try:
            return json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError):
            payload["fields"] = _jsonable(payload.get("fields", {}))
            return json.dumps(payload, ensure_ascii=False, default=str)


def _emit(log: logging.Logger, name: str, level: int, fields: dict,
          exc_info: bool | tuple = False) -> None:
    """统一的底层事件写入；兼容任意 Logger（含第三方迟到创建的 logger）。"""
    message = f"[event] {name}"
    rendered = _format_fields(fields)
    if rendered:
        message = f"{message} {rendered}"
    extra = {"event": name, "event_fields": dict(fields)}
    kwargs: dict[str, Any] = {"extra": extra, "stacklevel": 3}
    if exc_info:
        kwargs["exc_info"] = exc_info
    try:
        log.log(level, message, **kwargs)
    except TypeError:  # pragma: no cover - 极旧的自定义 logger
        log.log(level, message)


class EventLogger(logging.Logger):
    """带 ``.event()`` 的 Logger；通过 ``logging.setLoggerClass`` 全局生效。"""

    def event(self, name: str, /, level: int = logging.INFO, exc_info: bool = False,
              **fields) -> None:
        """记录一条结构化事件。``name`` 用点分命名，如 ``stage.end`` / ``notify.sent``。

        ``name`` 为仅位置参数：业务字段里出现 ``name=...``（股票名等）不会撞签名。
        """
        _emit(self, name, level, fields, exc_info=exc_info)


if not issubclass(logging.getLoggerClass(), EventLogger):
    logging.setLoggerClass(EventLogger)


def event(name: str, /, level: int = logging.INFO, logger: str | None = None, **fields) -> None:
    """模块级事件写入快捷方式：``event("webui.request", path="/v1/chat")``。"""
    _emit(get_logger(logger or "event"), name, level, fields)


# ──────────────────────────────────────────────────────────────
# 计时 / 追踪
# ──────────────────────────────────────────────────────────────
@contextmanager
def timed(name: str, logger: logging.Logger | None = None, level: int = logging.DEBUG,
          **fields) -> Iterator[dict]:
    """记录 ``<name>.start`` / ``<name>.end`` 事件，并自动带上 duration_ms。

    生成一个 dict，可以在代码块内补字段，结束时一并写入::

        with timed("fetch.daily", stages=3) as t:
            t["updated"] = 480
    """
    log = logger or get_logger("timing")
    box: dict[str, Any] = dict(fields)
    _emit(log, f"{name}.start", level, dict(box))
    started = time.perf_counter()
    try:
        yield box
    except BaseException as exc:  # noqa: BLE001
        box["status"] = "error"
        box["error"] = f"{type(exc).__name__}: {exc}"
        box["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        _emit(log, f"{name}.error", logging.ERROR, box, exc_info=True)
        raise
    else:
        box.setdefault("status", "ok")
        box["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        _emit(log, f"{name}.end", level, box)


def traced(_fn=None, *, name: str | None = None, level: int = logging.DEBUG,
           logger: logging.Logger | None = None):
    """函数调用边界追踪装饰器，支持 ``@traced`` 与 ``@traced(name="xxx")`` 两种写法。

    只记录起止/耗时/异常（默认 DEBUG，落在文件里），不会把参数打进日志。
    """

    def decorate(fn):
        ev = name or f"{fn.__module__}.{getattr(fn, '__qualname__', fn.__name__)}"
        log = logger

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            target = log or get_logger(fn.__module__)
            with timed(ev, logger=target, level=level):
                return fn(*args, **kwargs)

        return wrapper

    if callable(_fn):
        return decorate(_fn)
    return decorate


# ──────────────────────────────────────────────────────────────
# 初始化
# ──────────────────────────────────────────────────────────────
def _resolve_log_dir() -> Path:
    """目录解析三级策略：
    1) 显式 LOG_DIR 优先（conftest / 部署脚本设置）；
    2) pytest 进程保险丝——即使 conftest 未生效（--noconftest、直跑测试文件、
       被 IDE/脚本收集执行等），文件日志也强制落在 logs/pytest，绝不污染生产；
    3) 默认用项目根绝对路径——从任意 CWD 启动都不会在工作目录散落新的 logs/。
    """
    explicit_log_dir = os.getenv("LOG_DIR")
    if explicit_log_dir:
        return Path(explicit_log_dir)
    if "pytest" in sys.modules:
        return _project_root / "logs" / "pytest"
    return _project_root / "logs"


def _level(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    return getattr(logging, value.upper(), default)


def _install_hooks(root: logging.Logger) -> None:
    """未处理异常兜底：主线程 / 子线程 / 析构异常 / 进程退出，都写一条事件。"""
    crash_log = logging.getLogger("crash")

    prev_excepthook = sys.excepthook

    def excepthook(exc_type, exc, tb):
        if not issubclass(exc_type, KeyboardInterrupt):
            crash_log.critical(
                "[event] process.uncaught exception=%s: %s thread=%s",
                exc_type.__name__, exc, threading.current_thread().name,
                exc_info=(exc_type, exc, tb),
                extra={"event": "process.uncaught",
                       "event_fields": {"exception": f"{exc_type.__name__}: {exc}"}})
        prev_excepthook(exc_type, exc, tb)

    sys.excepthook = excepthook

    prev_thread_hook = getattr(threading, "excepthook", None)
    if prev_thread_hook:
        def thread_hook(args):  # pragma: no cover - 仅在子线程崩溃时触发
            if not issubclass(args.exc_type, SystemExit):
                _emit(crash_log, "thread.uncaught", logging.CRITICAL, {
                    "thread": args.thread.name if args.thread else "?",
                    "exception": f"{args.exc_type.__name__}: {args.exc_value}",
                }, exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
            prev_thread_hook(args)

        threading.excepthook = thread_hook

    if hasattr(sys, "unraisablehook"):
        prev_unraisable = sys.unraisablehook

        def unraisable(args):  # pragma: no cover
            _emit(crash_log, "process.unraisable", logging.ERROR, {
                "exception": f"{getattr(args.exc_type, '__name__', '?')}: {args.exc_value}",
                "object": repr(args.object)[:200],
            }, exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
            prev_unraisable(args)

        sys.unraisablehook = unraisable

    def _on_exit():
        uptime = round(time.time() - _t0, 1)
        # 进程退出时 stderr 可能已被解释器关闭，先摘掉纯控制台 handler，
        # 只让文件通道记录 process.exit，避免 "I/O operation on closed file"。
        for handler in list(root.handlers):
            if isinstance(handler, logging.StreamHandler) \
                    and not isinstance(handler, logging.FileHandler):
                try:
                    root.removeHandler(handler)
                except Exception:
                    pass
        _emit(get_logger("run"), "process.exit", logging.INFO, {"uptime_s": uptime})
        for handler in root.handlers:
            try:
                handler.flush()
            except Exception:
                pass

    atexit.register(_on_exit)


def _has_quant_handlers(root: logging.Logger) -> bool:
    """root 上是否已装好本系统的三通道 handler（console/file/json）。"""
    channels = {getattr(h, "_quant_channel", None) for h in root.handlers}
    return "file" in channels and "json" in channels


def setup(force: bool = False) -> logging.Logger:
    """初始化 root logger（幂等）。返回 root logger。"""
    global _initialized, _log_dir, _event_file
    root = logging.getLogger()
    if _initialized and not force:
        return root
    if not force and _has_quant_handlers(root):
        _initialized = True
        return root

    root.setLevel(logging.DEBUG)  # 让 handler 各自控制级别

    # 时间戳带完整日期（%Y-%m-%d），跨天运行时可按日期定位回档
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    context_filter = _ContextFilter()
    existing = {getattr(h, "_quant_channel", None) for h in root.handlers}

    # 控制台 handler — 级别从 LOG_LEVEL env 或默认 INFO
    if "console" not in existing:
        console = logging.StreamHandler()
        console.setLevel(_level("LOG_LEVEL", logging.INFO))
        console.setFormatter(fmt)
        console.addFilter(context_filter)
        console._quant_channel = "console"
        root.addHandler(console)

    log_dir = _resolve_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    _log_dir = log_dir

    # 文本 handler — 默认 DEBUG 全量写入，按天滚动归档（app.log.YYYY-MM-DD）
    if "file" not in existing:
        file_handler = TimedRotatingFileHandler(
            log_dir / "app.log",
            when="midnight",
            interval=1,
            backupCount=60,  # 保留 60 天，按天归档
            encoding="utf-8-sig",  # BOM 让 Windows 记事本识别为 UTF-8
        )
        file_handler.setLevel(_level("LOG_FILE_LEVEL", logging.DEBUG))
        file_handler.setFormatter(fmt)
        file_handler.addFilter(context_filter)
        file_handler._quant_channel = "file"
        root.addHandler(file_handler)

    # JSONL 事件流 — 结构化、可回放；LOG_JSON=0 可关闭
    if os.getenv("LOG_JSON", "1").strip() not in ("0", "false", "False", "off") \
            and "json" not in existing:
        json_name = os.getenv("LOG_EVENTS_NAME", "events.jsonl")
        event_file = log_dir / json_name
        json_handler = TimedRotatingFileHandler(
            event_file,
            when="midnight",
            interval=1,
            backupCount=90,
            encoding="utf-8",  # 不能带 BOM，否则首行 JSON 解析失败
        )
        json_handler.setLevel(_level("LOG_EVENT_LEVEL", logging.DEBUG))
        json_handler.setFormatter(JsonEventFormatter())
        json_handler.addFilter(context_filter)
        json_handler._quant_channel = "json"
        root.addHandler(json_handler)
        _event_file = event_file

    # 抑制第三方库的 DEBUG 噪音
    for noisy in ("urllib3", "httpx", "httpcore", "chromadb", "huggingface_hub",
                  "matplotlib", "matplotlib.font_manager", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _install_hooks(root)
    _initialized = True
    return root


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger。自动初始化 root logger（仅首次调用）。

    显式把模块 logger 的级别降到 DEBUG：本系统的过滤全部交给 handler
    （控制台 INFO / 文件 DEBUG / JSONL DEBUG），这样即使外部框架（pytest、
    uvicorn 等）把 root 级别改成 WARNING，也不会吞掉文件与事件流。
    """
    setup()
    log = logging.getLogger(name)
    if log.level == logging.NOTSET or log.level > logging.DEBUG:
        log.setLevel(logging.DEBUG)
    return log


def log_dir() -> Path:
    """当前日志目录（会先确保初始化）。"""
    if _log_dir is None:
        setup()
    return _log_dir or _resolve_log_dir()


def event_file() -> Path:
    """当前 JSONL 事件文件路径（LOG_JSON=0 时仍返回预期路径）。"""
    if _event_file is None:
        setup()
    return _event_file or (log_dir() / os.getenv("LOG_EVENTS_NAME", "events.jsonl"))


def decouple_worker_logging(level: int = logging.WARNING) -> None:
    """子进程 worker 调用：摘掉文本/JSON 文件 handler，只留控制台。

    多进程同时写同一个 app.log 会把行写花，因此 worker 进程不再落文件；
    需要进文件的汇总事件由父进程负责记录。
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, TimedRotatingFileHandler):
            try:
                root.removeHandler(handler)
                handler.close()
            except Exception:
                pass
    for handler in root.handlers:
        if isinstance(handler, logging.StreamHandler):
            handler.setLevel(level)
