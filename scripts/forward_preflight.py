"""22:30 前瞻快照落盘前的就绪预检（q-173）。

为什么要这一步：GOAL §4 的第一条 A 级证据要靠 22:30 的 forward ledger 快照落盘。
前几次失败全不是策略问题，而是环境问题——日线没更新到当天、时区不是 +8、
快照目录不可写、看板端口没起、因子池/picks 结果是几小时前的旧文件。
这些条件任意一条坏了，快照要么落成空前瞻、要么落成「用昨天数据冒充今天」的记录，
事后再审计才发现，代价是整条证据链返工。所以把判断前置到落盘前五分钟。

五项检查 + 一项覆盖哨兵（全部只读，唯一写操作是第③项的临时文件，写完即删）：
①**数据新鲜度**：本地 ``data/<前缀>/<代码>.csv`` 全池最后一根日线 == 最近已收盘交易日；
   非交易日（周末/节假日）豁免，记 SKIP 而不是 FAIL——休市日本来就没有新日线。
②**时钟**：进程时区必须是 Asia/Shanghai（UTC+8），且计划任务 ``AStock-ForwardLedger-Daily``
   的 Start Time 与预期时刻一致（默认 22:30）。时区错了，``latest_completed_trading_day``
   和 16:00 收盘判定会整体漂移，等于换了个口径。
③**快照目录可写**：写临时文件再删。注意验收口径写的 ``data/oos`` 在仓库里**不存在**，
   真实的快照归档目录是 ``data/reports/selections``（``forward_ledger.build_daily_snapshot``
   的 selections_dir）；本脚本检查真实目录，并在报告里写明这处口径偏差，不偷偷按验收文字
   去检查一个空路径还报 PASS。
④**服务端口**：8091 / 8090 在听（看板与选股服务）。
⑤**上游产物新鲜度**：因子池 ``reports/oos_ledger_2026_results.json`` 与当日 picks
   ``reports/portfolio_picks_latest.json`` 存在且 mtime ≤ N 小时（默认 24h）。
⑤b**结算日覆盖**：建仓日 + 20 个交易日的结算日若跨到 ``config/trading_calendar.json``
   没覆盖的年份，直接 FAIL 并点名缺哪一年（q-362 接入 ``scripts/trading_calendar_coverage_gate``）——
   否则结算日按「周末休市」近似继续数，把 2027 的春节当交易日，错只在结算那天暴露。
   年份**有表但未核实**（``provisional``，如 2027 官方休市表未发布）时照样 PASS，但必须带
   ``provisional: true`` 与替代口径（q-405）——把「预排」和「已核实」分开，别让 provisional 冒充签字。
⑥**证据防回填审计**：对 forward 台账全历史回放，校验 ``predicted_at`` 早于 ``trade_date``
   开盘（09:30）、内容 hash 逐条重算一致、hash 链只追加未改写、``backfill`` 标记合法
   （q-399 接入 ``scripts/forward_audit_chain.py``）。只判已落盘的历史，不预判今晚能不能写：
   台账里已有的回填行不会因为今晚预检而消失，所以这一项 FAIL 是「历史有污点」的常态提醒，
   不是「今晚不许落盘」——与第①项的处置语义不同，报告里分开写。

任一 FAIL → 退出码 1，并向 ``data/alerts/alerts_YYYYMM.log`` 追加一行（带失败项与处置建议）。
本脚本不预测收益、不改任何前瞻口径、不写台账；产物只是环境读数。

用法::

    .venv\\Scripts\\python.exe scripts/forward_preflight.py
    .venv\\Scripts\\python.exe scripts/forward_preflight.py --report reports/x.md
    .venv\\Scripts\\python.exe scripts/forward_preflight.py --as-of 2026-12-05   # 复演某天
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TASK_NAME = "AStock-ForwardLedger-Daily"
EXPECTED_TASK_START = "22:30"          # 实际计划任务的启动时刻（验收标题里的 22:20 是提前量）
EXPECTED_UTC_OFFSET_HOURS = 8.0
DEFAULT_PORTS = (8091, 8090)
POOL_FILE = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
PICKS_FILE = PROJECT_ROOT / "reports" / "portfolio_picks_latest.json"
DEFAULT_MAX_ARTIFACT_HOURS = 24.0

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


# ── 纯函数：便于单测，不碰真实环境 ───────────────────────────────────────────


def latest_csv_bar(data_dir: Path) -> dict[str, Any]:
    """扫 ``data/<前缀>/<代码>.csv`` 的最后一个有效行，取全池最大日期。

    只看每个文件的尾部：10k 个文件也不可能整份读。尾部解析失败的文件跳过并计数，
    不把「解析不了」当成「没有数据」。
    """
    last_dates: list[date] = []
    unreadable = 0
    files = sorted(p for p in Path(data_dir).glob("*/*.csv") if p.is_file())
    for p in files:
        try:
            with p.open("rb") as fh:
                size = fh.seek(0, 2)
                fh.seek(max(0, size - 400))
                tail = fh.read(400)
            lines = [ln for ln in tail.decode("utf-8", "ignore").splitlines() if ln.strip()]
            # 第一行可能被截断（表头/半行），从后往前找能解析的
            for line in reversed(lines):
                token = line.split(",")[0].strip()
                try:
                    last_dates.append(date.fromisoformat(token[:10]))
                    break
                except ValueError:
                    continue
            else:
                unreadable += 1
        except OSError:
            unreadable += 1
    return {
        "files": len(files),
        "unreadable": unreadable,
        "max_date": max(last_dates) if last_dates else None,
        "n_at_max": sum(1 for d in last_dates if last_dates and d == max(last_dates)),
    }


def expected_day(as_of: datetime) -> tuple[date | None, str]:
    """最近已收盘交易日；非交易日返回 (None, 原因) 供调用方记 SKIP。"""
    from utils.trading_calendar import is_trading_day, latest_completed_trading_day

    day = as_of.date()
    if not is_trading_day(day):
        return None, f"{day} 非交易日（休市），无新日线属正常"
    # 16:00 前跑：当天还没收盘，期望值应是上一交易日
    ready_at = dtime(16, 0)
    return latest_completed_trading_day(as_of=as_of, ready_at=ready_at), ""


def check_freshness(last_bar: date | None, expected: date | None, files: int,
                    unreadable: int) -> dict[str, Any]:
    if expected is None:
        return {"id": "①", "title": "数据新鲜度", "status": SKIP,
                "detail": "非交易日，豁免", "action": "无需处理；下一个交易日照常检查"}
    if last_bar is None:
        return {"id": "①", "title": "数据新鲜度", "status": FAIL,
                "detail": f"{files} 个日线文件里没有可解析的日期",
                "action": "检查 data/ 下 CSV 是否被清空或写坏，重跑日线更新"}
    if last_bar != expected:
        return {"id": "①", "title": "数据新鲜度", "status": FAIL,
                "detail": f"本地最后一根日线 {last_bar}，应为 {expected}（{files} 文件，"
                          f"{unreadable} 个尾部不可解析）",
                "action": f"先跑日线补数到 {expected}；补不上就不要落 22:30 快照，"
                          "宁可留空也不写「用旧数据冒充当天」的 A 级证据"}
    return {"id": "①", "title": "数据新鲜度", "status": PASS,
            "detail": f"最后一根日线 {last_bar} == 最近已收盘交易日（{files} 文件，"
                      f"{unreadable} 个尾部不可解析）",
            "action": "无需处理"}


def parse_task_start(csv_text: str, task_name: str = TASK_NAME) -> str | None:
    """从 ``schtasks /query /fo CSV /v`` 输出里取任务的 Start Time（形如 22:30:00）。

    CSV 的列序随系统语言/版本变化（精简模式只有 3 列，根本不含 Start Time），所以
    按**表头名**定位，再退化为「按 HH:MM(:SS) 形状找」；两种都失败就返回 None。
    """
    import csv
    import io

    reader = list(csv.reader(io.StringIO(csv_text)))
    if not reader:
        return None
    header = [h.strip() for h in reader[0]]
    name_cols = [i for i, h in enumerate(header) if h in ("TaskName", "任务名", "任务名称")]
    time_cols = [i for i, h in enumerate(header) if h in ("Start Time", "开始时间")]
    if name_cols and time_cols:
        ni, ti = name_cols[0], time_cols[0]
        for row in reader[1:]:
            if ni < len(row) and row[ni].strip().lstrip("\\") == task_name:
                if ti < len(row) and row[ti].strip():
                    return row[ti].strip()
    # 退化路径：整行按形状找时刻
    for row in reader:
        if not any(c.strip().lstrip("\\") == task_name for c in row):
            continue
        for cell in row:
            parts = cell.strip().split(":")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit() \
                    and len(parts[0]) <= 2 and len(parts[1]) == 2:
                return cell.strip()
    return None


def task_start_via_schtasks(task_name: str = TASK_NAME) -> str | None:
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", task_name, "/fo", "CSV", "/v"],
                             capture_output=True, text=True, timeout=20, encoding="utf-8",
                             errors="ignore")
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_task_start(out.stdout or "", task_name)


def check_clock(utc_offset_hours: float, task_start: str | None,
                expected_start: str = EXPECTED_TASK_START) -> dict[str, Any]:
    problems: list[str] = []
    if abs(utc_offset_hours - EXPECTED_UTC_OFFSET_HOURS) > 0.01:
        problems.append(f"进程时区 UTC{utc_offset_hours:+g}，应为 UTC+8")
    if task_start is None:
        problems.append(f"查不到计划任务 {TASK_NAME} 的启动时刻")
    else:
        hhmm = ":".join(task_start.split(":")[:2])
        if hhmm != expected_start:
            problems.append(f"计划任务启动 {hhmm}，预期 {expected_start}")
    if problems:
        return {"id": "②", "title": "时钟与时区", "status": FAIL,
                "detail": "；".join(problems),
                "action": "把机器/进程时区改回 Asia/Shanghai；任务时刻被改过就说明有人动过调度，"
                          "先核对再说，不要靠改预期时刻来「修绿」"}
    return {"id": "②", "title": "时钟与时区", "status": PASS,
            "detail": f"UTC+8；{TASK_NAME} 启动 {task_start}（预期 {expected_start}）",
            "action": "无需处理"}


def check_writable(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"id": "③", "title": "快照目录可写", "status": FAIL,
                "detail": f"目录不存在：{path}",
                "action": "确认快照归档目录是否被改名/迁移；不存在就先查 build_daily_snapshot 的 "
                          "selections_dir，别急着建空目录冒充通过"}
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix="_preflight_", suffix=".tmp",
                                        delete=False) as fh:
            fh.write(b"ok")
            tmp = Path(fh.name)
        tmp.unlink()
    except OSError as exc:
        return {"id": "③", "title": "快照目录可写", "status": FAIL,
                "detail": f"{path} 写入失败：{type(exc).__name__}: {exc}",
                "action": "查磁盘空间与目录 ACL；只读盘上落不了快照"}
    return {"id": "③", "title": "快照目录可写", "status": PASS,
            "detail": f"{path} 写临时文件成功并已删除", "action": "无需处理"}


def _probe(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_ports(ports: Sequence[int], probe: Callable[[str, int], bool] = _probe) -> dict[str, Any]:
    closed = [p for p in ports if not probe("127.0.0.1", p)]
    if closed:
        return {"id": "④", "title": "服务端口", "status": FAIL,
                "detail": "未在听：" + "、".join(str(p) for p in closed),
                "action": "先拉服务（8091 看板 / 8090 选股）再落快照；端口起不来不阻断快照本身，"
                          "但看板会看不到当日结果"}
    return {"id": "④", "title": "服务端口", "status": PASS,
            "detail": "在听：" + "、".join(str(p) for p in ports), "action": "无需处理"}


def check_artifacts(files: Sequence[Path], now: datetime,
                    max_hours: float = DEFAULT_MAX_ARTIFACT_HOURS) -> dict[str, Any]:
    bad: list[str] = []
    notes: list[str] = []
    for path in files:
        if not path.exists():
            bad.append(f"{path.name} 不存在")
            continue
        mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=now.tzinfo)
        age_h = (now - mtime).total_seconds() / 3600.0
        notes.append(f"{path.name} {age_h:.1f}h")
        if age_h > max_hours:
            bad.append(f"{path.name} 已 {age_h:.1f}h（>{max_hours:g}h）")
    if bad:
        return {"id": "⑤", "title": "上游产物新鲜度", "status": FAIL,
                "detail": "；".join(bad),
                "action": "重跑 oos_ledger（因子池）与 oos_portfolio --picks-only（picks）；"
                          "两者都是快照的输入，旧输入等于旧预测"}
    return {"id": "⑤", "title": "上游产物新鲜度", "status": PASS,
            "detail": "；".join(notes), "action": "无需处理"}


# ── 组装、告警、渲染 ────────────────────────────────────────────────────────

CALENDAR_FILE = PROJECT_ROOT / "config" / "trading_calendar.json"
SETTLEMENT_HOLDING_DAYS = 20            # 前瞻台账的 20 日结算口径


def check_settlement_coverage(trade_date: date, holding_days: int = SETTLEMENT_HOLDING_DAYS,
                              calendar_path: Path = CALENDAR_FILE) -> dict[str, Any]:
    """⑤b 结算日覆盖：建仓后第 N 个交易日落哪一年、那年有没有官方休市表（q-350 闸门）。

    为什么进预检：跨到未覆盖年份后，日历会按「周末休市」近似继续数，算出来的结算日
    看着正常、其实把 2027 的春节/国庆当成了交易日。这类错只在结算那天暴露，
    而前瞻台账的 5/20 日结算日正是主指标的判决口径——必须在落快照前就红。
    """
    from scripts.trading_calendar_coverage_gate import load_calendar, settlement_date

    base = {"id": "⑤b", "title": f"结算日覆盖（{holding_days} 交易日）"}
    try:
        calendar = load_calendar(Path(calendar_path))
    except (OSError, ValueError) as exc:
        return {**base, "status": FAIL,
                "detail": f"交易日历读不了（{calendar_path}）：{type(exc).__name__}: {exc}",
                "action": "先补 config/trading_calendar.json，否则结算日没有分母"}
    try:
        settle = settlement_date(trade_date, holding_days, calendar["closed"])
    except ValueError as exc:
        return {**base, "status": FAIL, "detail": f"结算日算不出来：{exc}",
                "action": "查 holding_days 与日历区间是否相容"}
    covered = sorted(calendar["covered"])
    if settle.year not in calendar["covered"]:
        return {**base, "status": FAIL,
                "detail": (f"建仓 {trade_date} + {holding_days} 交易日 → 结算 {settle}，"
                           f"年份 {settle.year} 超出交易日历覆盖（{covered[0]}–{covered[-1]}），"
                           f"缺 {settle.year} 年休市安排"),
                "action": (f"补 config/trading_calendar.json 的 {settle.year} 官方休市来源与区间，"
                           "或把持有期收在覆盖年内；不许 provisional 结算")}
    if settle.year in calendar.get("provisional", set()):
        return {**base, "status": PASS, "provisional": True,
                "detail": (f"{trade_date} + {holding_days} 交易日 → {settle}，落在覆盖年 {settle.year}"
                           f"（provisional：官方休市表未发布，口径=农历锚点+放假办法推算，"
                           f"见 config provisional.{settle.year}；只作预排）"),
                "action": (f"官方 {settle.year} 休市表发布后整年替换 config/trading_calendar.json 的该年"
                           "（来源换官方 URL、区间整年替换、删 provisional 段）；在此之前该结算日只作预排")}
    return {**base, "status": PASS, "provisional": False,
            "detail": f"{trade_date} + {holding_days} 交易日 → {settle}，落在覆盖年 {settle.year}",
            "action": "无需处理"}


def run_checks(data_dir: Path, as_of: datetime, ports: Sequence[int] = DEFAULT_PORTS,
               max_artifact_hours: float = DEFAULT_MAX_ARTIFACT_HOURS,
               probe: Callable[[str, int], bool] = _probe,
               task_start_fn: Callable[[], str | None] = task_start_via_schtasks,
               snapshot_dir: Path | None = None,
               artifacts: Sequence[Path] = (POOL_FILE, PICKS_FILE),
               calendar_path: Path = CALENDAR_FILE,
               audit_fn: Callable[[], dict[str, Any]] | None = None) -> dict[str, Any]:
    day = as_of.date()
    expected, skip_reason = expected_day(as_of)
    bars = latest_csv_bar(data_dir)
    if audit_fn is None:
        from scripts.forward_audit_chain import check_ledger_chain
        audit_fn = lambda: check_ledger_chain(data_dir)  # noqa: E731 — 只绑一次路径
    items = [
        check_freshness(bars["max_date"], expected, bars["files"], bars["unreadable"]),
        check_clock(as_of.utcoffset().total_seconds() / 3600.0 if as_of.utcoffset() else 0.0,
                    task_start_fn()),
        check_writable(snapshot_dir or (data_dir / "reports" / "selections")),
        check_ports(ports, probe),
        check_artifacts(artifacts, as_of, max_artifact_hours),
        check_settlement_coverage(day, calendar_path=calendar_path),
        audit_fn(),
    ]
    if skip_reason:
        items[0]["detail"] = skip_reason
    ok = all(i["status"] != FAIL for i in items)
    return {"as_of": as_of.isoformat(timespec="seconds"), "ok": ok,
            "rc": 0 if ok else 1, "items": items,
            "data_dir": str(data_dir), "ports": list(ports),
            "source_note": "验收口径写的是 data/oos，但仓库里该目录不存在；"
                           "真实快照归档目录是 data/reports/selections"}


def append_alert(path: Path, payload: dict[str, Any]) -> Path:
    """追加一行告警；同一天同一组失败项只记一次（反复跑预检不该刷屏）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    failed = [i for i in payload["items"] if i["status"] == FAIL]
    detail = "；".join(f"{i['id']}{i['title']}: {i['detail']}" for i in failed)
    day = payload["as_of"][:10]
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(day) and "forward_preflight FAIL" in line and detail in line:
                return path
    line = (f"{payload['as_of']}｜forward_preflight FAIL rc={payload['rc']}｜{detail}｜"
            f"处置：{failed[0]['action'] if failed else '—'}\n")
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
    return path


# ── 白天干跑演练（q-391）：用昨日归档走一遍「建记录 → 落盘 → 回放」，正式台账零写入 ──

#: 与 ``scripts/forward_ledger_daily_run.bat`` 同序的链路入口。干跑只读地核对每一步
#: 的可执行文件在不在、预期退出码是什么；真正执行只做「建记录 + 临时台账落盘 + 回放」。
CHAIN_ENTRIES: tuple[tuple[str, str, str, str], ...] = (
    ("预检", r"scripts/forward_preflight.py --data-dir data", "scripts/forward_preflight.py",
     "rc=0 可落盘；rc=1 先按上表处置"),
    ("建记录+落盘", r"scripts/forward_ledger_daily.py record --data-dir data",
     "scripts/forward_ledger_daily.py", "rc=0 written / already_present；rc=3 被门禁拦下（不写空前瞻）"),
    ("回放校验", r"scripts/forward_ledger_daily.py verify --data-dir data",
     "scripts/forward_ledger_daily.py", "rc=0 哈希一致；rc=2 失败"),
    ("结算打分", r"scripts/forward_ledger_daily.py score --data-dir data",
     "scripts/forward_ledger_daily.py", "rc=0；持仓未到期时 0 条属正常"),
    ("picks 刷新", r"scripts/oos_portfolio.py --picks-only", "scripts/oos_portfolio.py", "rc=0"),
    ("paper 台账", r"scripts/paper_ledger.py", "scripts/paper_ledger.py", "rc=0"),
    ("端到端审计", r"scripts/forward_e2e_audit.py --data-dir data --wire",
     "scripts/forward_e2e_audit.py", "rc=0 PASS / rc=3 PENDING（不阻断当日链）"),
)


def _file_signature(path: Path) -> dict[str, Any]:
    """台账文件的「写没写」指纹：存在性 + 大小 + mtime + 内容前 16 位 sha。"""
    import hashlib

    if not path.exists():
        return {"exists": False, "size": None, "mtime": None, "sha256": None}
    raw = path.read_bytes()
    return {
        "exists": True,
        "size": len(raw),
        "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(raw).hexdigest()[:16],
    }


def check_chain_entries(root: Path) -> list[dict[str, Any]]:
    """逐个核对链路入口脚本是否存在（只读，不执行）。"""
    rows = []
    for name, command, script, expect in CHAIN_ENTRIES:
        exists = (Path(root) / script).exists()
        rows.append({"step": name, "command": command, "script": script,
                     "exists": exists, "expect": expect})
    return rows


def dry_run_chain(trade_date: str, data_dir: Path) -> dict[str, Any]:
    """用 ``trade_date`` 的真实归档走一遍落盘链，把台账指到临时目录，正式台账零写入。

    为什么不是在真台账上「写一条再删」：append-only 台账的删改本身就是改历史数据，
    属 AUTONOMY §1.3 请示区。这里只 monkeypatch ``ledger_path`` 一个入口——下闸、
    幂等、追加、原子写、回放哈希全部走真实函数，唯一变量是落盘位置。
    """
    import tempfile

    from pipeline import forward_ledger as fl

    real_ledger = fl.ledger_path(data_dir)
    before = _file_signature(real_ledger)
    result: dict[str, Any] = {
        "trade_date": trade_date,
        "ledger": str(real_ledger),
        "before": before,
        "after": None,
        "problems": [],
        "build": None,
        "gates": {},
        "write": {},
        "verify": {},
        "chain": check_chain_entries(PROJECT_ROOT),
    }

    try:
        record = fl.build_daily_snapshot(trade_date, data_dir=data_dir, backfill=False)
    except Exception as exc:  # noqa: BLE001 — 建记录失败必须落盘，不许吞
        result["build"] = {"status": FAIL, "detail": f"build_daily_snapshot 抛错：{type(exc).__name__}: {exc}"}
        result["problems"].append(result["build"]["detail"])
        return result

    preds = record.get("predictions") or {}
    cutoff = record.get("data_cutoff") or {}
    empty = record.get("predictions_status") != "ok" or not (preds.get("consensus_count") or 0)
    result["build"] = {
        "status": FAIL if empty else PASS,
        "detail": (f"source_archive={record.get('source_archive')}｜status={record.get('predictions_status')}"
                   f"｜consensus={preds.get('consensus_count', 0)}｜matched={preds.get('matched_count', 0)}"
                   f"｜signal_date={cutoff.get('signal_date')}｜generated_at={cutoff.get('archive_generated_at')}"
                   f"｜fingerprint={(record.get('model_fingerprint') or {}).get('fingerprint')}"
                   f"｜hash={str(record.get('content_hash'))[:16]}…"),
    }
    if empty:
        result["problems"].append(f"建记录得到空预测（{record.get('predictions_status')}），当天落盘会被 q-101 门禁拦下")

    result["gates"] = {
        "write_gate": fl.write_gate_reason(trade_date),
        "backfill_gate": fl.backfill_gate_reason(trade_date, False),
    }

    # 临时台账：与真台账同目录结构，只换根路径
    tmp_root = Path(tempfile.mkdtemp(prefix="forward_dryrun_"))
    tmp_ledger = tmp_root / "reports" / "forward_ledger" / "daily_snapshots.json"
    original = fl.ledger_path
    try:
        fl.ledger_path = lambda _data_dir=None: tmp_ledger  # type: ignore[assignment]
        try:
            path1, rec1, created1 = fl.record_daily_snapshot(trade_date, data_dir=data_dir, backfill=False)
            path2, rec2, created2 = fl.record_daily_snapshot(trade_date, data_dir=data_dir, backfill=False)
            result["write"] = {
                "status": PASS,
                "detail": (f"第 1 次 created={created1}（run_id={rec1.get('run_id')}）｜"
                           f"第 2 次 created={created2}（幂等命中，无重复行）｜"
                           f"临时台账 {tmp_ledger}（{tmp_ledger.stat().st_size if tmp_ledger.exists() else 0}B）"),
                "created_first": created1,
                "created_second": created2,
            }
            if not created1 or created2:
                result["write"]["status"] = FAIL
                result["problems"].append("落盘演练不是「首写 created=True、再写 created=False」，幂等/追加路径异常")
        except Exception as exc:  # noqa: BLE001
            result["write"] = {"status": FAIL,
                               "detail": f"record_daily_snapshot 抛错：{type(exc).__name__}: {exc}"}
            result["problems"].append(result["write"]["detail"])

        try:
            rows = fl.verify_daily_snapshot(trade_date, data_dir=data_dir)
            result["verify"] = {"status": PASS,
                                "detail": f"回放 {len(rows)} 条，content_hash 全部重算一致"}
        except Exception as exc:  # noqa: BLE001
            result["verify"] = {"status": FAIL,
                                "detail": f"verify_daily_snapshot 失败：{type(exc).__name__}: {exc}"}
            result["problems"].append(result["verify"]["detail"])
    finally:
        fl.ledger_path = original  # type: ignore[assignment]

    result["after"] = _file_signature(real_ledger)
    if result["before"] != result["after"]:
        result["problems"].append("正式台账的文件指纹在干跑前后变了——干跑不该写正式台账")
        result["write"]["status"] = FAIL
    return result


def render_dryrun(dry: dict[str, Any]) -> list[str]:
    """把干跑结果渲染成报告章节：三步表 + 夜间清单。"""
    lines = [
        "",
        f"## 白天干跑演练（{dry['trade_date']} 的真实归档；正式台账零写入）",
        "",
        f"> 正式台账 `{dry['ledger']}`：干跑前 {dry['before']['size']}B / "
        f"sha={dry['before']['sha256']}，干跑后 {dry['after']['size'] if dry['after'] else '?'}B / "
        f"sha={(dry['after'] or {}).get('sha256')}。",
        "",
        "| 步骤 | 结果 | 观测 |",
        "|---|---|---|",
        f"| 建记录（不落盘） | {dry['build']['status']} | {dry['build']['detail']} |",
        f"| 下闸判定 | {'PASS' if not any(dry['gates'].values()) else 'BLOCKED'} | "
        f"write_gate={dry['gates'].get('write_gate') or '放行'}；"
        f"backfill_gate={dry['gates'].get('backfill_gate') or '放行'} |",
        f"| 落盘+幂等（临时台账） | {dry['write']['status']} | {dry['write']['detail']} |",
        f"| 回放校验（临时台账） | {dry['verify']['status']} | {dry['verify']['detail']} |",
        "",
        "链路入口在位情况（只核对文件存在，不执行）：",
        "",
        "| 步骤 | 入口 | 在位 | 预期退出码 |",
        "|---|---|---|---|",
    ]
    for row in dry["chain"]:
        lines.append(f"| {row['step']} | `{row['command']}` | "
                     f"{'是' if row['exists'] else '**缺**'} | {row['expect']} |")
    lines += [
        "",
        "## 夜间一键执行清单（`AStock-ForwardLedger-Daily` 22:30 自动跑，人只需看日志）",
        "",
        "1. 22:30 计划任务启动 `scripts/forward_ledger_daily_run.bat`，第一段就是本预检；"
        "看 `data/logs/forward_ledger_daily.log` 的 `FORWARD_PREFLIGHT rc=` 行。",
        "2. 预检 rc=0 才可放心落盘；rc=1 先看本报告上表哪项 FAIL，按处置列修，"
        "**不要靠改预期值修绿**。",
        "3. 落盘看 `record_rc`：0=written 或 already_present（幂等）；3=被门禁拦下（空归档/零预测），"
        "当天宁缺不造空前瞻。",
        "4. 随后 verify（`rc=0` 哈希一致）、score（未到期 0 条属正常）、picks 刷新、paper 台账、"
        "端到端审计（rc=3 PENDING 不阻断）。",
        "5. 次日核对 `python scripts/forward_ledger_daily.py stats`：`forward` 组 +1 才算 A 级证据开张。",
        "",
    ]
    if dry["problems"]:
        lines += ["干跑问题：", ""] + [f"- {p}" for p in dry["problems"]] + [""]
    return lines


def render(payload: dict[str, Any], dryrun: dict[str, Any] | None = None) -> str:
    lines = [
        "# 前瞻链 22:30 落盘前预检（2026-12-07）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/forward_preflight.py`",
        f"> 生成时间：{payload['as_of']}｜data_dir={payload['data_dir']}｜"
        f"端口 {'/'.join(str(p) for p in payload['ports'])}",
        "> 只读体检：不预测收益、不改前瞻口径、不写台账。",
        "",
        f"## 结论：{'PASS（可落盘）' if payload['ok'] else 'FAIL（先处置；是否仍落盘由人决定）'}",
        "",
        "| 项 | 检查 | 状态 | 观测 | 处置建议 |",
        "|---|---|---|---|---|",
    ]
    for i in payload["items"]:
        lines.append(f"| {i['id']} | {i['title']} | {'**' + i['status'] + '**' if i['status'] == FAIL else i['status']} "
                     f"| {i['detail']} | {i['action']} |")
    lines += [
        "",
        "## 口径说明（与验收文字的差异，写清不藏）",
        "",
        f"- {payload['source_note']}；本脚本检查真实目录，不检查空路径还报 PASS。",
        f"- 验收标题写「22:20」，但计划任务 `{TASK_NAME}` 的实际 Start Time 是 "
        f"`{EXPECTED_TASK_START}`，bat 也是同一时刻启动；所以本预检作为 bat 的**第一段**在 "
        f"{EXPECTED_TASK_START} 跑，不是 22:20。要真正的 22:20 提前量只能改计划任务时刻，"
        "那属于调度变更，不在本任务里做。",
        "- 时段口径：16:00 前跑时「最近已收盘交易日」自动回退到上一交易日；"
        "非交易日（周末/节假日）第①项记 SKIP（豁免），不记 FAIL。",
        "- 第⑥项只判**已落盘的历史**：台账里已有的回填行不会因为今晚预检而消失，"
        "所以它 FAIL 是「历史有污点」的常态提醒，不等于今晚不许落盘（那是第①项的语义）；"
        "逐条证据见 `reports/forward_audit_chain_2026.md`。",
        "- 任一 FAIL → 退出码 1 且追加 `data/alerts/alerts_YYYYMM.log`。"
        "本脚本已接在 `scripts/forward_ledger_daily_run.bat` 的**第一段**（与任务同刻启动），"
        "rc 记入 `data/logs/forward_ledger_daily.log` 的 `FORWARD_PREFLIGHT` 行；"
        "**预检 FAIL 不阻断后面的落盘**——第一版故意不阻断：端口/因子池旧这些项坏了，"
        "也不该因此让当晚首条前瞻记录彻底消失，阻断与否留给人看报告决定。",
    ]
    if dryrun is not None:
        lines += render_dryrun(dryrun)
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="22:30 forward 快照落盘前的五项就绪预检")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--report", default=None,
                        help="报告路径，默认 reports/forward_preflight_<date>.md")
    parser.add_argument("--as-of", default=None, help="复演某天：YYYY-MM-DD 或 ISO 时间")
    parser.add_argument("--max-pool-hours", type=float, default=DEFAULT_MAX_ARTIFACT_HOURS)
    parser.add_argument("--no-alert", action="store_true", help="只打印，不写 alerts 日志")
    parser.add_argument("--dryrun", action="store_true",
                        help="白天干跑：用真实归档走一遍 建记录→落盘→回放，台账指到临时目录")
    parser.add_argument("--dry-run-date", default=None,
                        help="干跑用的交易日，默认最近已收盘交易日（昨日数据）")
    args = parser.parse_args(argv)

    from utils.trading_calendar import shanghai_now

    as_of = shanghai_now()
    if args.as_of:
        parsed = datetime.fromisoformat(args.as_of)
        as_of = parsed if parsed.tzinfo else parsed.replace(tzinfo=as_of.tzinfo)

    payload = run_checks(Path(args.data_dir), as_of, max_artifact_hours=args.max_pool_hours)
    for item in payload["items"]:
        print(f"[{item['status']}] {item['id']} {item['title']}: {item['detail']}")
    print(f"结论：{'PASS' if payload['ok'] else 'FAIL'}（rc={payload['rc']}）")

    dryrun: dict[str, Any] | None = None
    rc = payload["rc"]
    if args.dryrun:
        from utils.trading_calendar import latest_completed_trading_day

        run_date = args.dry_run_date or latest_completed_trading_day(as_of=as_of).isoformat()
        dryrun = dry_run_chain(run_date, Path(args.data_dir))
        print(f"[干跑] 交易日 {run_date}（正式台账零写入：{dryrun['before']} → {dryrun['after']}）")
        print(f"[{dryrun['build']['status']}] 建记录: {dryrun['build']['detail']}")
        print(f"[{dryrun['write']['status']}] 落盘+幂等: {dryrun['write']['detail']}")
        print(f"[{dryrun['verify']['status']}] 回放校验: {dryrun['verify']['detail']}")
        for problem in dryrun["problems"]:
            print(f"  ! {problem}")
        if dryrun["problems"] or FAIL in (dryrun["build"]["status"], dryrun["write"]["status"],
                                           dryrun["verify"]["status"]):
            rc = 1
        else:
            print(f"[干跑] 全链 PASS（rc={rc} 仍按预检结论）")

    report = Path(args.report) if args.report else (
        PROJECT_ROOT / "reports" / f"forward_preflight_{as_of.date().isoformat()}.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(payload, dryrun=dryrun), encoding="utf-8")
    print(f"写入 {report}")

    if not payload["ok"] and not args.no_alert:
        alert = append_alert(PROJECT_ROOT / "data" / "alerts"
                             / f"alerts_{as_of.strftime('%Y%m')}.log", payload)
        print(f"追加告警 {alert}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
