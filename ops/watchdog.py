"""ops/watchdog.py — 5 分钟一次的机械巡检（不调 LLM、不碰 GPU、不改代码）。

为什么需要它：平台限制定时任务最短 1 小时，服务掉线、队列饿死、蒸馏停滞最长要
等一小时才被 agent 发现。这个脚本只做"便宜且确定"的事：

1. 探端口：8091 看板掉线就拉起（日志写 data/logs/web_dashboard_YYYYMMDD.*）
2. 补队列：跑一次 ops/queue.py refill（带 7 天冷却，幂等）
3. 判停滞：直接复用 `check_night.distill_state()` 的 stalled/ETA（阈值可配），
   不再自己按台账最后一行算“停滞小时数”——两套口径会漂（q-345）
4. 写快照：data/logs/system_health.json（给看板/agent 直接读，不必再探一遍）
5. 巡鉴权：/internal/health 无头必须 401、带头必须 200，失配落 WARNING（token 没配记 skipped）
6. 巡推送：每小时一次 `push_guard --status`，本地 HEAD tree 与远端 main tree 不一致就标 warn
7. 巡 forward 连续：每小时一次 `scripts/forward_continuity.py`，逐交易日数缺日/空预测/补录，
   断更 ≥2 交易日标 warn（与 ledger 段的「距最新 trade_date 几个工作日」互补）
8. 巡队列租约：每次巡检跑一次 `queue.py reclaim --dry-run`（只读、10 秒超时），
   把可回收/续租/等待硬线的条数写进快照 `queue_lease` 段——哪个 tick 占着位子不退，
   不用每天翻 queue.json 才知道
9. 巡盘后对账：每小时一次 `scripts/audit_postclose.py --date <昨天> --json`，把 gate/归档/选股
   三处条数与 findings 计数写进快照 `postclose` 段；三处全空（gate=0/archive=0/selection=0）
   时标 warn 并写一行日志——空跑不许装绿（q-265）。周末的空跑注明「非交易日属预期」，
   只提示不升级；17:40 的人工核对面不受影响（这里只读、只报）
10. 巡夜训心跳：每次读 `schtasks /query` 的 LastRunTime/LastResult，加上今日 run 目录
   与 pause 哨兵，合成快照 `night_train` 段；12-07 02:00 那次没触发、LastRunTime 停在
   12-06，界面上却全绿，就是缺这一段（q-325）

判断类的活（改代码、跑测试、定研究结论）仍归 agent tick，watchdog 不越界。
退出码恒为 0：定时任务失败不该反复弹窗，异常一律落盘。
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOGS = ROOT / "data" / "logs"
HEALTH = LOGS / "system_health.json"
LINE_LOG = LOGS / "watchdog.log"
LOCK = LOGS / ".watchdog.lock"


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ops_proc", Path(__file__).resolve().parent / "proc.py"
        )
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD


_PROC_MOD = None

DASHBOARD_PORT = 8091
LEGACY_PORT = 8090
TEACHER_PORT = 8081
#: 8090 控制面网关的启动脚本与回探上限（q-535：watchdog 只有探测、没有重启分支）
GATEWAY_SCRIPT = ROOT / "webui" / "gateway.py"
GATEWAY_RESTART_TIMEOUT_S = 20
# 蒸馏停滞阈值：与 check_night 默认 90 分钟同源，可用环境变量覆盖（q-345）
DISTILL_STALL_MINUTES = float(os.environ.get("ASTOCK_DISTILL_STALL_MINUTES", "90") or 90)
MIN_GAP_S = 240  # 5 分钟窗口内重入（或上一次没跑完）就跳过
HEARTBEAT_EVERY_MIN = 30  # 状态没变化时也每 30 分钟留一行，证明它还活着

# 控制面鉴权巡检（q-107）。对齐 webui/gateway.py：/internal/* 默认强制 token，
# 无头 401、带头 200、网关没配 token 时 503。这里只探、不改网关逻辑。
TOKEN_ENV = "WEBUI_GATEWAY_TOKEN"  # 与 webui/gateway.py 的 TOKEN_ENV 同名
GATEWAY_URL_ENV = "ASTOCK_GATEWAY_URL"  # 换端口/单测用；默认按 WEBUI_PORT 再退回 8090
GATEWAY_EXPECT = {"no_header": 401, "with_header": 200}

# 推送分叉自检（q-129）。巡检每 5 分钟一次，但 `push_guard --status` 要打 GitHub API
# （内部 20s 超时），所以每小时最多跑一次；同一小时的后续巡检复用上一份快照里的 push 块。
# 只报不退：diverge 只在快照里标 warn，不自动 push、不自动 revert（推送是写操作，不归巡检器）。
PUSH_GUARD = ROOT / "ops" / "push_guard.py"
PUSH_CHECK_TIMEOUT = 60
PUSH_STATE_BY_RC = {0: "same", 1: "diverge", 2: "unknown"}
_LOCAL_TREE_RE = re.compile(
    r"local\s+HEAD\s+(?P<head>[0-9a-fA-F]{7,40}|\?)\s+tree\s+(?P<tree>[0-9a-fA-F]{7,40}|\?)"
)
_REMOTE_TREE_RE = re.compile(
    r"remote\s+main\s+(?P<head>[0-9a-fA-F]{7,40}|\?)\s+tree\s+(?P<tree>[0-9a-fA-F]{7,40}|\?)"
)
# q-136：push_guard --status 新增 `fork ahead=N behind=M` 行；两个数同时非零才算双向分叉。
_FORK_RE = re.compile(r"fork\s+ahead=(?P<ahead>\d+)\s+behind=(?P<behind>\d+)")

# 推送留痕对账（q-383）。`scripts/push_journal_audit.py` 只在有人想起来时才跑，等于没有巡检：
# journal 记「推送成功」而 git log 里找不到 sha（历史重写或记错 local），事后谁也说不清。
# 与 push 段分工：push 问「本地和远端现在一不一致」，这里问「journal 的每条成功推送是否
# 能在本地链上兑现」。读 journal + git log，比打 API 便宜，但仍按每小时一次真跑，其余复用。
PUSH_AUDIT = ROOT / "scripts" / "push_journal_audit.py"
PUSH_AUDIT_TIMEOUT = 120

# 云端同步轻量巡检（§13.4）：watchdog 每 5 分钟一轮，但只算 C1 领先数 + C2 未跟踪数，
# 每 30 分钟才真跑一次 git，其余复用快照 cloud_sync 块；不跑 C3（manifest 核验归
# sync_guard check）。领先数 > 0 连续两轮即记 EVT=cloud_drift 并触发一次 sync_guard retry。
SYNC_GUARD = ROOT / "ops" / "sync_guard.py"
CLOUD_SYNC_TIMEOUT = 20
CLOUD_SYNC_GATE_MIN = 30
_AUDIT_RE = re.compile(
    r"有push无commit\s+(?P<gap>\d+)（旧链\s*(?P<legacy>\d+)\s*/\s*新链\s*(?P<new>\d+)）"
    r"｜有commit无push\s+(?P<uncovered>\d+)｜无sha\s+(?P<nosha>\d+)"
)
# q-482：摘要行在 q-460 之后变成 `成功 N｜未验证 N｜失败 N｜措辞漂移 N`。三态必须分开读——
# 只认「成功」会把「推送未验证」的 3 条当成账外事件，面板上一句「成功 469 / 事件 516」
# 看着像 47 次推送全丢了；实际其中 41 次是真失败、3 次未验证、3 次只写了「直连成功」。
# 三段都做成可选组：老版本脚本（没有三段）仍能解析，缺的字段落 None 而不是 0——
# 「没报」和「报了 0」不是一件事，写成 0 会让面板假装三态已经清零。
_AUDIT_STATES_RE = re.compile(
    r"push 事件\s+(?P<events>\d+)｜成功\s+(?P<success>\d+)"
    r"(?:｜未验证\s+(?P<unverified>\d+))?"
    r"(?:｜失败\s+(?P<failed>\d+))?"
    r"(?:｜措辞漂移\s+(?P<drift>\d+))?"
)

# forward 连续性（q-140）。与 ledger 段互补，不是重复：
#   ledger（ops/check_ledger.py）只问「距最新 trade_date 几个工作日」，补录行也算有记录，
#   于是「12-04 只有补录、12-07 还没跑」这种日子它判 ok；
#   这一段（scripts/forward_continuity.py）逐交易日问「有没有 eligible 记录」，
#   缺日/空预测/补录分列，断更 ≥2 交易日才是 AUTONOMY §6 要叫醒人的那条。
# 子进程 + 读台账，5 分钟一次太密，同样每小时最多真跑一次，其余巡检复用快照。
FORWARD_CONTINUITY = ROOT / "scripts" / "forward_continuity.py"
FC_CHECK_TIMEOUT = 60

# 队列租约体检（q-185）。`reclaim --dry-run` 只读 queue.json、不起锁、不做回收，
# 5 分钟一次不贵；快照里落 reclaimable/renewed/keep 三个计数，warn 只在「现在真会被
# 回收」时亮——那说明holder 已死而队列还没人跑过 reclaim/next/stats，值得看一眼。
# 只体检不回收：回收会把在跑的长作业踢掉，那个决定留给 queue.py 自己的 --apply。
QUEUE = ROOT / "ops" / "queue.py"
LEASE_CHECK_TIMEOUT = 10
_LEASE_ROW_RE = re.compile(
    r"^(?P<action>reclaim|renew|hold)\s+(?P<id>q-\d+)\s+by=\S+\s+claimed_at=\S+\s+"
    r"已持\s+(?P<age>\d+(?:\.\d+)?)\s+分钟\s+holder_pid=(?P<pid>\S+)\s+存活=(?P<alive>True|False)"
)

# 盘后三处对账（q-265）。`scripts/audit_postclose.py` 是 q-244 的只读脚本：数 gate 日志 /
# 归档文件 / 选股目录三处的条数并给出 findings。要读归档 JSON，5 分钟一次太贵，与 push /
# forward_continuity 同规矩：每小时最多真跑一次，其余巡检复用快照。
# 三处全空不是健康——那是「17:30 链没跑到选股」，必须 warn，否则空跑装成一片绿。
POSTCLOSE = ROOT / "scripts" / "audit_postclose.py"
POSTCLOSE_TIMEOUT = 90

# 夜训心跳（q-325）。12-07 02:00 计划任务没触发（LastRunTime 停在 12-06），那晚看板却
# 全绿——因为没人问过计划任务本身。这里把三处事实对齐：schtasks 的 LastRunTime/LastResult、
# 今日 run 目录、pause 哨兵。只报不启：重开夜训窗口要人明确同意（12-07 00:52 已人工停线），
# 所以 miss 时给的是证据和状态，不是自动 schtasks /run。
NIGHT_TASK = "AStock-Qwen-NightTrain"
NIGHT_RUNS = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
NIGHT_PAUSE = ROOT / "ops" / ".modeltrain_paused"
NIGHT_GRACE = (2, 20)  # 02:00 触发后有 20 分钟加载/进闸时间，之前不判缺
_TASK_TS_RE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")
_SCHTASKS_PARSER = None

# §13.7 克隆体检：每周一次真克隆验「开箱即跑」。watchdog 每 5 分钟被唤起，
# 这里只做闸门：距上次成功 < 7 天直接跳过；到期才跑 scripts/clone_drill.py。
# 不新建计划任务，复用 AStock-Watchdog 这条既有巡检链路；结果由 drill 脚本自己写
# data/probe/clone_drill_last.json 与 journal，watchdog 只落快照、不重复记账。
CLONE_DRILL_SCRIPT = ROOT / "scripts" / "clone_drill.py"
CLONE_DRILL_LAST = ROOT / "data" / "probe" / "clone_drill_last.json"
CLONE_DRILL_GATE_DAYS = 7
CLONE_DRILL_TIMEOUT = 900


def now() -> datetime:
    return datetime.now()


def port_open(port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def gateway_base() -> str:
    """控制面网关地址：ASTOCK_GATEWAY_URL 覆盖 → WEBUI_PORT → 8090（与 gateway.py 默认一致）。"""
    override = (os.environ.get(GATEWAY_URL_ENV) or "").strip()
    if override:
        return override.rstrip("/")
    port = (os.environ.get("WEBUI_PORT") or "").strip() or str(LEGACY_PORT)
    return f"http://127.0.0.1:{port}"


def gateway_token() -> str:
    """读控制面 token：先进程环境变量，再回退 HKCU\\Environment 的同名变量。

    为什么要回退：`setx WEBUI_GATEWAY_TOKEN` 只改用户环境，已在跑的服务/计划任务进程
    拿到的是启动时快照，看不到新值——只读环境变量会让巡检永远 skipped。回退只读、不打印值。
    """
    tok = (os.environ.get(TOKEN_ENV) or "").strip()
    if tok:
        return tok
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, TOKEN_ENV)
        return str(value).strip() if value else ""
    except OSError:
        return ""


def probe_status(url: str, token: str | None = None, timeout: float = 2.0) -> int | None:
    """GET 一次，返回 HTTP 状态码；连不上/URL 非法返回 None（=无法判定，别当成 0）。"""
    req = urllib.request.Request(url, method="GET")
    if token:
        req.add_header("X-Gateway-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def gateway_auth_state(
    base_url: str | None = None, token: str | None = None, timeout: float = 2.0
) -> dict:
    """控制面鉴权探针：无头必须 401、带头必须 200。token 没配记 skipped（不是失败）。"""
    tok = gateway_token() if token is None else (token or "").strip()
    if not tok:
        return {
            "status": "skipped",
            "why": f"{TOKEN_ENV} 未配置（无从带头，判不了鉴权）",
            "url": None,
            "no_header": None,
            "with_header": None,
            "expect": dict(GATEWAY_EXPECT),
        }
    url = (base_url or gateway_base()).rstrip("/") + "/internal/health"
    no_header = probe_status(url, None, timeout)
    if no_header is None:
        return {
            "status": "unreachable",
            "why": "连不上网关（端口未起或拒绝连接）",
            "url": url,
            "no_header": None,
            "with_header": None,
            "expect": dict(GATEWAY_EXPECT),
        }
    with_header = probe_status(url, tok, timeout)
    bad = []
    if no_header != GATEWAY_EXPECT["no_header"]:
        bad.append(f"无头实得 {no_header} ≠ {GATEWAY_EXPECT['no_header']}")
    if with_header != GATEWAY_EXPECT["with_header"]:
        shown = "连接失败" if with_header is None else str(with_header)
        bad.append(f"带头实得 {shown} ≠ {GATEWAY_EXPECT['with_header']}")
    return {
        "status": "ok" if not bad else "warn",
        "why": "" if not bad else "；".join(bad),
        "url": url,
        "no_header": no_header,
        "with_header": with_header,
        "expect": dict(GATEWAY_EXPECT),
    }


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def restart_dashboard() -> tuple[bool, str]:
    """拉起看板进程并等端口可连。不做重试风暴：一次失败就记下来，下一次巡检再试。"""
    if not PY.exists():
        return False, "python-missing"
    out = LOGS / f"web_dashboard_{date.today():%Y%m%d}.out"
    err = LOGS / f"web_dashboard_{date.today():%Y%m%d}.err"
    try:
        with out.open("ab") as fo, err.open("ab") as fe:
            _proc().Popen(
                [str(PY), "-m", "qwen_tuning.web_dashboard"],
                cwd=str(ROOT), stdout=fo, stderr=fe, detach=True,
            )
    except OSError as exc:
        return False, f"spawn-failed:{exc}"
    for _ in range(20):
        time.sleep(1)
        if port_open(DASHBOARD_PORT):
            return True, "restarted"
    return False, "restart-timeout"


def restart_gateway(timeout_s: float | None = None) -> tuple[bool, str]:
    """8090 控制面网关掉线自愈：端口闭时起一次，起完回探。**不重试风暴**。

    q-524 归因：8090 掉线 ≥13h42m，watchdog 每 5 分钟只把 ``legacy_8090`` 记成 false，
    没有重启分支，于是「掉线」被当成常态报了一整天。这里与 ``restart_dashboard`` 同口径：

    * 端口已在听 → 直接 ``not-needed``，不重复拉起（幂等）；
    * 端口闭 → 起一次并回探，成功记 ``restarted``；
    * 起不来（缺脚本/起进程失败/回探超时）→ 只记原因返回，**本 tick 内不再试**，
      下一次巡检（5 分钟后）再看，避免失败时刷一串进程。

    启动命令与 ``webui/gateway.py`` 的 CLI 默认一致（``--port 8090``，dist 缺省即可绑端口）。
    """
    limit = GATEWAY_RESTART_TIMEOUT_S if timeout_s is None else float(timeout_s)
    if port_open(LEGACY_PORT, timeout=0.5):
        return True, "not-needed"
    if not PY.exists() or not GATEWAY_SCRIPT.exists():
        return False, "gateway-missing"
    out = LOGS / f"gateway_{date.today():%Y%m%d}.out"
    err = LOGS / f"gateway_{date.today():%Y%m%d}.err"
    try:
        with out.open("ab") as fo, err.open("ab") as fe:
            _proc().Popen(
                [str(PY), str(GATEWAY_SCRIPT), "--port", str(LEGACY_PORT)],
                cwd=str(ROOT), stdout=fo, stderr=fe, detach=True,
            )
    except OSError as exc:
        return False, f"spawn-failed:{exc}"
    deadline = time.time() + limit
    while time.time() < deadline:
        time.sleep(1)
        if port_open(LEGACY_PORT, timeout=0.5):
            return True, "restarted"
    return False, "restart-timeout"


def gateway_up_or_restart() -> tuple[bool, str]:
    """主循环用：端口已在听 → ``(True, "")``；闭 → 起一次并回探，返回 ``(up, "gateway:<why>")``。

    action 为空串表示没动过进程；主循环据此决定 ``action`` 字段与日志行（与看板分支同格式）。
    """
    if port_open(LEGACY_PORT, timeout=0.5):
        return True, ""
    ok, why = restart_gateway()
    up = port_open(LEGACY_PORT, timeout=0.5)
    return up, f"gateway:{why}"


def run_refill() -> str:
    """跑一次 refill，返回它最后一行的输出（如 'REFILL +0（所有探测器都干净）'）。"""
    try:
        proc = _proc().run(
            [str(PY), str(ROOT / "ops" / "queue.py"), "refill"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
            encoding="utf-8", errors="replace",
        )
        tail = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        return tail[-1] if tail else f"refill-exit-{proc.returncode}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"refill-failed:{type(exc).__name__}"


def queue_state() -> dict:
    data = read_json(ROOT / "ops" / "queue.json")
    items = data.get("items") or []
    counts = {}
    for item in items:
        counts[item.get("status", "?")] = counts.get(item.get("status", "?"), 0) + 1
    running = next((i for i in items if i.get("status") == "in_progress"), None)
    return {
        "done": counts.get("done", 0),
        "pending": counts.get("pending", 0),
        "failed": counts.get("failed", 0),
        "running": running.get("id") if running else None,
        "running_since": running.get("claimed_at") if running else None,
    }


def distill_state(stall_minutes: float | None = None, root: Path | None = None,
                  now_dt: datetime | None = None) -> dict:
    """蒸馏停滞只读快照：口径直接复用 `check_night.distill_state()`（q-345）。

    q-323 已把「累计/近 3 轮速率/ETA/是否停滞」收在 check_night；watchdog 再按台账
    最后一行另算一套 stale_h，两套口径会漂。这里只 import 调用，再补 watchdog 独有的
    teacher 端口与 stale_h（小时，兼容旧快照）。读不到/异常时 status="unknown"、
    stalled=False，绝不把「没数据」报成「停滞」。
    """
    stall = DISTILL_STALL_MINUTES if stall_minutes is None else float(stall_minutes)
    try:
        path = Path(__file__).resolve().parent / "check_night.py"
        spec = importlib.util.spec_from_file_location("ops_check_night_distill", path)
        mod = importlib.util.module_from_spec(spec)
        # check_night 里有 dataclass；module 不进 sys.modules 时 dataclass 会拿 None.__dict__ 报错
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
            st = mod.distill_state(root or ROOT, stall_minutes=stall, now=now_dt)
        finally:
            sys.modules.pop(spec.name, None)
        idle = st.get("idle_minutes")
        return {
            **st,
            "stale_h": round(idle / 60, 1) if isinstance(idle, (int, float)) else None,
            "last_ts": st.get("last_activity"),
            "teacher": port_open(TEACHER_PORT, timeout=0.5),
        }
    except Exception as exc:  # noqa: BLE001 — 巡检器自身故障也不能拖垮 watchdog
        return _distill_manifest_fallback(stall, exc)


def _distill_manifest_fallback(stall_minutes: float, exc: Exception) -> dict:
    """退化口径：只读 manifest 与窗口台账，明确标 unknown/未停滞。"""
    man = read_json(ROOT / "data/reports/qwen_tuning/distill_batch/manifest.json")
    ledger = ROOT / "data/logs/distill_window_runs.jsonl"
    last_ts = None
    if ledger.exists():
        rows = [ln for ln in ledger.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        if rows:
            try:
                last_ts = datetime.fromisoformat(json.loads(rows[-1])["ts"])
            except (ValueError, KeyError, TypeError):
                last_ts = None
    stale_h = round((now() - last_ts).total_seconds() / 3600, 1) if last_ts else None
    return {
        "done": man.get("done"),
        "target": man.get("target"),
        "status": "unknown",
        "stalled": False,
        "stall_minutes": float(stall_minutes),
        "idle_minutes": None,
        "stale_h": stale_h,
        "last_ts": last_ts.isoformat(timespec="seconds") if last_ts else None,
        "teacher": port_open(TEACHER_PORT, timeout=0.5),
        "error": f"{type(exc).__name__}: {exc}",
    }


def distill_log_line(st: dict, at: datetime) -> str:
    """蒸馏停滞的一行 WARN（只由 check_night 的 stalled=True 触发）。"""
    return (f"[{at:%Y-%m-%d %H:%M:%S}] WARNING distill stalled："
            f"{st.get('done')}/{st.get('target')}，空闲 {st.get('idle_minutes')} 分钟 > "
            f"阈值 {st.get('stall_minutes')} 分钟（ETA {st.get('eta_s')}s）——"
            "先查 8081 老师是否还在、再查窗口进程")


def ledger_state_safe() -> dict:
    """forward ledger 断更状态。watchdog 不许因它崩溃（退出码恒 0），所以整段兜住。"""
    try:
        path = Path(__file__).resolve().parent / "check_ledger.py"
        spec = importlib.util.spec_from_file_location("ops_check_ledger", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        st = mod.ledger_state(ROOT)
        return {k: st.get(k) for k in
                ("status", "red", "latest_trade_date", "days_since", "backfill", "valid_candidates", "picks")}
    except Exception as exc:  # noqa: BLE001 — 巡检器自身故障也不能拖垮 watchdog
        return {"status": "error", "red": True, "error": f"{type(exc).__name__}: {exc}"}


def dispatcher_state_safe() -> dict:
    """派工器心跳；停了就交给 ops/dispatcher_guard.py 体检 → 修依赖 → 重启。

    职责边界（2026-12-07）：watchdog 只做定时探活并调 guard，**自己不抢锁、不自行拉起**。
    旧实现里 guard 缺失时会 import dispatcher.revive 兜底——那等于巡检器自己抢锁双开，
    现已移除；guard 不在只报 error/unknown。guard 内部自带单实例互斥与重启门控，重复
    调用是幂等的（连调多次也只会有一个派工器）。

    watchdog 自己仍然不许因此崩溃（退出码恒 0），整段兜住。
    """
    try:
        off = ROOT / "ops" / ".dispatcher_off"
        if off.exists():
            return {"status": "off", "age_s": None}
        guard = ROOT / "ops" / "dispatcher_guard.py"
        if not guard.exists():
            return {"status": "error",
                    "why": "dispatcher_guard.py 缺失；watchdog 不自行拉起（职责边界）",
                    "age_s": None}
        py = ROOT / ".venv" / "Scripts" / "python.exe"
        if not py.exists():
            py = Path(sys.executable)
        proc = _proc().run(
            [str(py), str(guard), "--once", "--json", "--quiet"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=150,
            stdin=subprocess.DEVNULL,
        )
        raw = (proc.stdout or "").strip().splitlines()
        data = json.loads(raw[-1]) if raw else {}
        status = str(data.get("status") or "error")
        return {
            "status": status,
            "why": data.get("why"),
            "age_s": data.get("age_s"),
            "pid": data.get("pid"),
            # q-400：实例数原样透传进快照，多开/锁归属冲突要能在 8091 面板上看见
            "instances": data.get("instances"),
            "instance_conflicts": data.get("instance_conflicts"),
            # 门控结论透传：waiting/draining 表示旧实例还在收敛，不是新故障
            "gate": data.get("gate"),
            "killed": status in ("dead", "broken"),
        }
    except Exception as exc:  # noqa: BLE001 — 巡检器自身故障不能拖垮 watchdog
        return {"status": "error", "why": f"{type(exc).__name__}: {exc}"}


def _parse_ts(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _short(value: str | None) -> str:
    """'?' / 空 一律归空串，其余保留（截 8 位由调用方做）。"""
    text = (value or "").strip()
    return "" if text in ("", "?") else text


def _squash(text: str, limit: int = 200) -> str:
    return " ".join((text or "").split())[:limit]


def run_push_status(timeout: int = PUSH_CHECK_TIMEOUT) -> tuple[int, str]:
    """跑一次 `ops/push_guard.py --status`，返回 (rc, 输出)。

    rc 语义沿用 push_guard：0 一致 / 1 分叉 / 2 判不了；起不来或超时返回 -1（也归 unknown）。
    """
    try:
        proc = _proc().run(
            [str(PY), str(PUSH_GUARD), "--status"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def push_state_safe(prev: dict | None = None, at: datetime | None = None) -> dict:
    """推送分叉自检：state ∈ same / diverge / unknown；diverge 或双向分叉都标 warn。

    - ahead/behind 同时非零 = 两条历史分叉（q-136），哪怕 tree 一致也 warn：
      同内容不同链时 plain push 仍会被拒，靠 tree 比对看不出来，必须单独报。
    - 每小时最多真跑一次；`prev` 里同小时的 push 块直接复用（多一个 cached=true），
      所以 checked_at 永远是真正跑过的那一次，不会因为复用被刷新成"刚查过"。
    - 只读：不自动 push、不自动 revert。异常整段兜住，watchdog 退出码仍恒 0。
    """
    at = at or now()
    prev_push = dict(((prev or {}).get("push") or {}))
    checked = _parse_ts(prev_push.get("checked_at"))
    if checked and (checked.year, checked.month, checked.day, checked.hour) == (
        at.year, at.month, at.day, at.hour
    ):
        prev_push["cached"] = True
        return prev_push

    rc, out = run_push_status()
    state = PUSH_STATE_BY_RC.get(rc, "unknown")
    local_head = local_tree = remote_head = remote_tree = ""
    m = _LOCAL_TREE_RE.search(out)
    if m:
        local_head, local_tree = _short(m.group("head")), _short(m.group("tree"))
    m = _REMOTE_TREE_RE.search(out)
    if m:
        remote_head, remote_tree = _short(m.group("head")), _short(m.group("tree"))
    ahead = behind = None
    m = _FORK_RE.search(out)
    if m:
        ahead, behind = int(m.group("ahead")), int(m.group("behind"))
    forked = bool(ahead and behind)
    return {
        "state": state,
        "warn": state == "diverge" or forked,
        "cached": False,
        "checked_at": at.isoformat(timespec="seconds"),
        "rc": rc,
        "local_head": local_head[:8],
        "local_tree": local_tree[:8],
        "remote_head": remote_head[:8],
        "remote_tree": remote_tree[:8],
        "ahead": ahead,
        "behind": behind,
        "forked": forked,
        "why": "" if state != "unknown" else (_squash(out) or f"rc={rc}"),
    }


def run_push_audit(timeout: int = PUSH_AUDIT_TIMEOUT) -> tuple[int, str]:
    """跑一次 `scripts/push_journal_audit.py --no-write`，返回 (rc, 输出)。

    只读审计：`--no-write` 不重写 reports/push_journal_audit_2026.md，巡检不该改报告。
    rc 语义（q-367 分级后）：0 = 新链无缺口且无漏推；1 = 新链缺口或漏推；2 = journal 无 push。
    """
    try:
        proc = _proc().run(
            [str(PY), str(PUSH_AUDIT), "--no-write"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def _audit_count(match: "re.Match[str] | None", name: str) -> int | None:
    """可选组的计数：没这一段（老版脚本）返回 None，不拿 0 冒充「已清零」。"""
    if match is None:
        return None
    raw = match.group(name)
    return int(raw) if raw is not None else None


def push_audit_tag(pa: dict) -> str:
    """摘要行里的一小段：`pa=ok(s469/uv3/df3)`，三态分开写、未验证单列。

    面板只读这一行时，`s469` 与 `uv3/df3` 各自成数——未验证（推上去了但远端读不到或
    tree 不一致）不再被并进失败，也不再被并进成功。老版脚本没报三段时写 `?`，不写 0。
    """
    ok = pa.get("success")
    uv = pa.get("unverified")
    df = pa.get("drift")
    seg = "s" + (str(ok) if ok is not None else "?")
    seg += "/uv" + (str(uv) if uv is not None else "?")
    seg += "/df" + (str(df) if df is not None else "?")
    return f"pa={pa.get('state') or '?'}({seg})"


def push_audit_safe(prev: dict | None = None, at: datetime | None = None) -> dict:
    """推送留痕对账快照：state ∈ ok / gap / unknown。

    - warn 只看两件：**新链缺口**（cutoff 之后仍查不到 commit）与**有 commit 无 push**。
      旧链（历史重写留下的不可对账段）与「无 sha」只进数值，不报警——它们已经被
      q-367 定性为「只报告」，再标红只会训练出「看见红了就当没看见」。
    - q-482：三态（成功/未验证/措辞漂移）各自进字段，**未验证与措辞漂移都不参与 warn**。
      它们是「推上去了但远端读不到 / 只写了直连成功」，跟「有 push 无 commit」不是一回事；
      把它们并进失败会让面板长期挂红，真缺口的报价就被淹没。
    - 每小时最多真跑一次；同小时复用上一份快照的 push_audit 块（记 cached=true）。
    - 异常整段兜住：巡检不能因为一个审计脚本把自身带崩，退出码仍恒 0。
    """
    at = at or now()
    prev_block = dict(((prev or {}).get("push_audit") or {}))
    checked = _parse_ts(prev_block.get("checked_at"))
    if checked and (checked.year, checked.month, checked.day, checked.hour) == (
        at.year, at.month, at.day, at.hour
    ):
        prev_block["cached"] = True
        return prev_block

    rc, out = run_push_audit()
    base = {"cached": False, "checked_at": at.isoformat(timespec="seconds"), "rc": rc}
    m = _AUDIT_RE.search(out)
    if not m:
        return {**base, "state": "unknown", "warn": False,
                "why": _squash(out) or f"rc={rc}"}
    ev = _AUDIT_STATES_RE.search(out)
    new_chain_gap = int(m.group("new"))
    uncovered = int(m.group("uncovered"))
    block = {
        **base,
        "state": "gap" if (new_chain_gap or uncovered) else "ok",
        "warn": bool(new_chain_gap or uncovered),
        "events": _audit_count(ev, "events"),
        "success": _audit_count(ev, "success"),
        "unverified": _audit_count(ev, "unverified"),
        "failed_events": _audit_count(ev, "failed"),
        "drift": _audit_count(ev, "drift"),
        "gap_total": int(m.group("gap")),
        "legacy_gap": int(m.group("legacy")),
        "new_chain_gap": new_chain_gap,
        "uncovered": uncovered,
        "no_sha": int(m.group("nosha")),
        "why": "",
    }
    return block


def _wd_git(args: list[str], timeout: int = CLOUD_SYNC_TIMEOUT) -> tuple[int, str]:
    """巡检用只读 git：一次性清空已死的 URL 级代理配置，不改持久 config。"""
    try:
        proc = subprocess.run(
            ["git", "-c", "http.https://github.com.proxy=", *args],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(proc.returncode), ((proc.stdout or "") + (proc.stderr or "")).strip()


def cloud_sync_safe(prev: dict | None = None, at: datetime | None = None) -> dict:
    """云端同步轻量快照：只算 C1 领先/落后数 + C2 未跟踪/未提交数，不跑 C3。

    - 30 分钟门控：同一半小时桶内复用快照 cloud_sync 块（cached=true），checked_at
      仍是真正跑过那次的时间，不被复用刷新。
    - ``ahead_rounds`` 跨轮累计：领先数 > 0 轮次 +1，归零则清零；连续两轮领先即 warn。
    - 异常整段兜住：巡检器自身故障不拖垮 watchdog，退出码仍恒 0。
    """
    at = at or now()
    prev_cs = dict(((prev or {}).get("cloud_sync") or {}))
    checked = _parse_ts(prev_cs.get("checked_at"))
    if checked and (checked.year, checked.month, checked.day,
                    checked.hour, checked.minute // CLOUD_SYNC_GATE_MIN) == (
                        at.year, at.month, at.day, at.hour,
                        at.minute // CLOUD_SYNC_GATE_MIN):
        prev_cs["cached"] = True
        return prev_cs

    rc, out = _wd_git(["rev-list", "--left-right", "--count", "HEAD...origin/main"])
    ahead = behind = None
    if rc == 0:
        parts = out.split()
        try:
            ahead, behind = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            ahead = behind = None

    rc2, out2 = _wd_git(["status", "--porcelain"])
    dirty = untracked = None
    if rc2 == 0:
        lines = [ln for ln in out2.splitlines() if ln.strip()]
        dirty = len(lines)
        untracked = sum(1 for ln in lines if ln.startswith("??"))

    prev_rounds = int(prev_cs.get("ahead_rounds") or 0)
    ahead_rounds = prev_rounds + 1 if (ahead or 0) > 0 else 0
    warn = ahead_rounds >= 2 and (ahead or 0) > 0
    state = "unknown" if ahead is None else ("drift" if ahead > 0 else "ok")
    return {
        "cached": False,
        "checked_at": at.isoformat(timespec="seconds"),
        "state": state,
        "warn": warn,
        "ahead": ahead,
        "behind": behind,
        "dirty": dirty,
        "untracked": untracked,
        "ahead_rounds": ahead_rounds,
        "why": "" if state != "unknown" else (_squash(out) or f"rc={rc}"),
    }


def run_forward_continuity(timeout: int = FC_CHECK_TIMEOUT) -> tuple[int, str]:
    """跑一次 `scripts/forward_continuity.py --json --write`，返回 (rc, 输出)。

    rc 语义沿用脚本：0 无断更 / 1 有 ≥2 交易日断更 / 2 判不了（台账缺失、无基线）。
    `--write` 由脚本自己按签名去重，所以每小时一次不会把告警刷屏。
    """
    try:
        proc = _proc().run(
            [str(PY), str(FORWARD_CONTINUITY), "--json", "--write"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def _last_json_line(text: str) -> dict | None:
    """取输出里最后一条 JSON（脚本 --json 只打一行，前面可能有告警/提示行）。"""
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if not line.startswith("{") or not line.endswith("}"):
            continue
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return None


def forward_continuity_safe(prev: dict | None = None, at: datetime | None = None) -> dict:
    """forward 逐日连续性：state ∈ OK / ALERT / unknown，ALERT 标 warn。

    - 每小时最多真跑一次；`prev` 里同小时的 forward_continuity 块直接复用（cached=true），
      所以 checked_at 永远是真正跑过的那次，不会把「复用」写成「刚查过」。
    - 只报不退：断更时不自动 push、不自动补跑、不改台账（补跑是 agent 的活）。
    - watchdog 退出码恒 0：脚本起不来、台账坏了、JSON 读不懂都归 unknown，整段兜住。
    """
    at = at or now()
    prev_fc = dict(((prev or {}).get("forward_continuity") or {}))
    checked = _parse_ts(prev_fc.get("checked_at"))
    if checked and (checked.year, checked.month, checked.day, checked.hour) == (
        at.year, at.month, at.day, at.hour
    ):
        prev_fc["cached"] = True
        return prev_fc

    rc, out = run_forward_continuity()
    data = _last_json_line(out)
    base = {"cached": False, "checked_at": at.isoformat(timespec="seconds"), "rc": rc}
    if isinstance(data, dict) and data.get("state") in ("OK", "ALERT"):
        gaps = [g.get("signature") for g in (data.get("gaps") or []) if isinstance(g, dict)]
        return {
            **base,
            "state": data["state"],
            "warn": data["state"] == "ALERT",
            "window": data.get("window"),
            "counts": data.get("counts"),
            "longest_run": data.get("longest_run"),
            "alerts": gaps,
            "reason": _squash(data.get("reason") or ""),
        }
    return {
        **base,
        "state": "unknown",
        "warn": False,
        "why": _squash((data or {}).get("reason") or out) or f"rc={rc}",
    }


def run_lease_dry_run(timeout: int = LEASE_CHECK_TIMEOUT) -> tuple[int, str]:
    """跑一次 `ops/queue.py reclaim --dry-run`，返回 (rc, 输出)。

    只读：不加 --apply 就不回收；起不来/超时返回 -1（归 unknown，不冒充健康）。
    """
    try:
        proc = _proc().run(
            [str(PY), str(QUEUE), "reclaim", "--dry-run"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def parse_lease_report(text: str) -> dict:
    """把 reclaim --dry-run 的文本解析成计数 + 逐条摘要。

    三种 action 对齐 queue._reclaim_would 的语义，不另造第四种：
      reclaim → reclaimable（到硬线/holder 已退出，下次真回收会踢掉）
      renew   → renewed（holder 活着，延租到 120 分钟）
      hold    → keep（没有 holder_pid 的旧记录，等 120 分钟硬线）
    """
    counts = {"reclaimable": 0, "renewed": 0, "keep": 0}
    rows: list[dict] = []
    for line in (text or "").splitlines():
        m = _LEASE_ROW_RE.match(line.strip())
        if not m:
            continue
        action = m.group("action")
        key = {"reclaim": "reclaimable", "renew": "renewed", "hold": "keep"}[action]
        counts[key] += 1
        pid_text = m.group("pid")
        rows.append({
            "id": m.group("id"),
            "action": action,
            "holder_pid": int(pid_text) if pid_text.isdigit() else None,
            "alive": m.group("alive") == "True",
            "age_min": float(m.group("age")),
        })
    counts["total"] = len(rows)
    counts["rows"] = rows
    return counts


def queue_lease_safe(at: datetime | None = None) -> dict:
    """队列租约体检：state ∈ ok / unknown；只有「真会被回收」才 warn。

    watchdog 退出码恒 0：queue.json 坏了、子进程起不来、输出读不懂都归 unknown 并带 why，
    绝不让巡检因为体检本身崩掉。只报不回收（--apply 是 queue.py 与人/agent 的事）。
    """
    at = at or now()
    rc, out = run_lease_dry_run()
    parsed = parse_lease_report(out)
    base = {
        "checked_at": at.isoformat(timespec="seconds"),
        "rc": rc,
        **{k: parsed[k] for k in ("reclaimable", "renewed", "keep", "total")},
        "rows": parsed["rows"],
    }
    if rc != 0:
        return {**base, "state": "unknown", "warn": False,
                "why": _squash(out) or f"rc={rc}"}
    if parsed["total"] == 0 and "RECLAIM none" not in (out or ""):
        return {**base, "state": "unknown", "warn": False,
                "why": _squash(out) or "空输出"}
    return {**base, "state": "ok", "warn": parsed["reclaimable"] > 0, "why": ""}


def clone_drill_safe() -> dict:
    """§13.7 每周克隆体检闸门：距上次成功 < 7 天则跳过；到期才真跑 clone_drill.py。

    watchdog 退出码恒 0：体检脚本起不来 / 超时 / 判 BROKEN 都只落快照，不让巡检崩。
    成功结果由 clone_drill 自己写 ``data/probe/clone_drill_last.json``；失败留痕也归 drill。
    """
    last = read_json(CLONE_DRILL_LAST)
    last_ok = last.get("last_ok_at")
    due = True
    if last_ok:
        try:
            age = now() - datetime.fromisoformat(str(last_ok))
            due = age > timedelta(days=CLONE_DRILL_GATE_DAYS)
        except ValueError:
            due = True
    if not due:
        return {"state": "skipped", "due": False, "last_ok_at": last_ok,
                "checked_at": now().isoformat(timespec="seconds")}

    rc, out = _run_capture([str(PY), str(CLONE_DRILL_SCRIPT)], timeout=CLONE_DRILL_TIMEOUT)
    conclusion = "CLONE OK" if rc == 0 else "CLONE BROKEN"
    return {"state": "ok" if rc == 0 else "broken", "due": True, "rc": rc,
            "conclusion": conclusion, "detail": _squash(out, 300),
            "checked_at": now().isoformat(timespec="seconds")}


def _yesterday_local(at: datetime) -> str:
    """盘后对账的默认日期：上海时区的昨天（与 audit_postclose 自己的默认口径一致）。"""
    try:
        from utils.trading_calendar import shanghai_now

        return (shanghai_now().date() - timedelta(days=1)).isoformat()
    except Exception:  # noqa: BLE001 — 日历模块坏掉也不能让巡检崩
        return (at.date() - timedelta(days=1)).isoformat()


def _trading_day_local(day: str) -> bool:
    """该日是否交易日（q-289）：优先真实交易日历，含法定节假日。

    以前只看 `weekday() >= 5`，于是国庆/春节这种「周四休市」会被当成工作日，
    三处全空就喊「17:30 链未触发或产物被吞」——假警报比漏报更伤巡检信誉。
    日历取不到（年份越界/文件坏）才退回周末启发式；也解析不了的日期按非交易日（保守，只提示）。
    """
    try:
        from utils.trading_calendar import is_trading_day

        return bool(is_trading_day(day))
    except Exception:  # noqa: BLE001 — 日历坏掉不许让巡检崩，退回启发式
        try:
            return date.fromisoformat(day).weekday() < 5
        except ValueError:
            return False


def run_postclose(day: str, timeout: int = POSTCLOSE_TIMEOUT) -> tuple[int, str]:
    """跑一次 `scripts/audit_postclose.py --date <day> --json`，返回 (rc, 输出)。

    只读脚本：不改归档、不改日志、不发网络请求。起不来/超时返回 -1（归 unknown）。
    """
    try:
        proc = _proc().run(
            [str(PY), str(POSTCLOSE), "--date", day, "--json"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def _json_object(text: str) -> dict | None:
    """从脚本输出里挖出 JSON 对象。

    `audit_postclose.py --json` 打的是 `indent=2` 的多行块，`_last_json_line` 那种
    「一整行 {…}」的解析在它身上必然失败（实测第一次接就栽在这里：一块好好的 JSON
    被当成 unknown）。所以这里从第一个 `{` 起逐个试 raw_decode，跳过前导/尾随的提示行。
    """
    start = (text or "").find("{")
    decoder = json.JSONDecoder()
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            return obj
        start = text.find("{", start + 1)
    return None


def postclose_safe(prev: dict | None = None, at: datetime | None = None, *,
                   runner=None, day: str | None = None) -> dict:
    """盘后三处对账快照：state ∈ ok / warn / unknown。

    - ok：三处至少一处有产物（条数不为 0）；
    - warn：gate / 归档 / 选股三处全为 0——空跑不等于通过，必须报（周末的空跑另存
      `non_trading_day=true`，只提示，不升级成事故）；
    - unknown：脚本起不来、超时、输出读不懂、JSON 结构不对（不冒充健康）。
    findings 的 error/warning 计数只做记录，不改变本段 state：判 finding 严重程度是
    `audit_postclose` 与 17:40 人工核对面的活，巡检器只负责「有没有产物」。
    每小时最多真跑一次，`prev` 同小时的块直接复用（cached=true），checked_at 仍是真的跑那次。
    """
    at = at or now()
    prev_pc = dict(((prev or {}).get("postclose") or {}))
    checked = _parse_ts(prev_pc.get("checked_at"))
    if checked and (checked.year, checked.month, checked.day, checked.hour) == (
        at.year, at.month, at.day, at.hour
    ):
        prev_pc["cached"] = True
        return prev_pc

    when = day or _yesterday_local(at)
    rc, out = (runner or run_postclose)(when)
    base = {"cached": False, "checked_at": at.isoformat(timespec="seconds"),
            "date": when, "rc": rc}
    data = _json_object(out)
    if not isinstance(data, dict) or not isinstance(data.get("gate_log"), dict):
        return {**base, "state": "unknown", "warn": False,
                "why": _squash(out) or f"rc={rc}"}

    gate = data.get("gate_log") or {}
    archive = data.get("archive") or {}
    selection = data.get("selection") or {}
    findings = [f for f in (data.get("findings") or []) if isinstance(f, dict)]
    counts = {"gate": int(gate.get("lines") or 0),
              "archive": int(archive.get("count") or 0),
              "selection": int(selection.get("dirs") or 0)}
    empty = all(v == 0 for v in counts.values())
    non_trading = not _trading_day_local(when)
    return {
        **base,
        "state": "warn" if empty else "ok",
        "warn": empty,
        "gate_lines": counts["gate"],
        "archive_count": counts["archive"],
        "selection_dirs": counts["selection"],
        "selection_log_rows": int(selection.get("log_rows") or 0),
        "errors": int(data.get("errors") or 0),
        "warnings": int(data.get("warnings") or 0),
        "finding_codes": [str(f.get("code")) for f in findings][:10],
        "non_trading_day": non_trading,
        "fallback_date": ((data.get("fallback") or {}).get("date") if isinstance(
            data.get("fallback"), dict) else None),
        "why": "" if not empty else (
            "三处全空：gate=0 archive=0 selection=0"
            + ("（非交易日：周末或法定节假日，空跑属预期）" if non_trading
               else "（交易日，17:30 链未触发或产物被吞）")),
    }


def postclose_log_line(pc: dict, at: datetime) -> str:
    """三处全空时写进 watchdog.log 的那一行：非交易日与工作日口径分开，别把周日当事故。"""
    counts = (f"gate={pc.get('gate_lines')} archive={pc.get('archive_count')} "
              f"selection={pc.get('selection_dirs')}")
    why = ("非交易日（周末/节假日）空跑属预期，仅提示" if pc.get("non_trading_day")
           else "三处全空：17:30 链可能未触发或产物被吞，需人工核对")
    return (f"[{at:%Y-%m-%d %H:%M:%S}] WARNING postclose empty date={pc.get('date')} "
            f"{counts}：{why}（findings error={pc.get('errors')} warning={pc.get('warnings')}）")


FORWARD_DAILY = ROOT / "scripts" / "forward_ledger_daily.py"
FORWARD_DAILY_LOG = LOGS / "forward_ledger_daily.log"
FORWARD_RETRY_STATE = LOGS / ".forward_late_retry.json"
FORWARD_RETRY_FROM = (22, 35)
FORWARD_RETRY_TO = (23, 30)

# q-681: 22:30 链里那次 --wire 永远跑在 22:35 之前（实测 22:30:32 判「未到点」），
# MISSING 分支因此不可达。这里 22:35 之后补问一次，每天最多一次。
FORWARD_AUDIT_RETRY = ROOT / "scripts" / "forward_audit_wire_retry.py"
FORWARD_AUDIT_RETRY_STATE = LOGS / ".forward_audit_wire_retry.json"
FORWARD_AUDIT_RETRY_FROM = (22, 35)
FORWARD_AUDIT_RETRY_TO = (23, 59)
FAR_CHECK_TIMEOUT = 180


def _forward_record_on(day: str, data_dir: Path) -> bool:
    path = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return any(str(r.get("trade_date")) == day for r in (payload.get("records") or []))


def _archive_on(day: str, data_dir: Path) -> bool:
    return any((data_dir / "archive").glob(f"{day}_*.json"))


def _end_ok_on(day: str, log_path: Path) -> bool:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    return any(line.startswith(f"[{day} ") and "] END " in line and "record_rc=0" in line
               for line in lines)


def forward_late_retry_safe(at: datetime | None = None, *, data_dir: Path | None = None,
                            log_path: Path | None = None, state_path: Path | None = None,
                            runner=None) -> dict:
    """22:35–23:30 补跑一次 record：归档晚到时，不让当天的 A 证据永久丢失。

    只在四条同时成立时动手：当日无 forward 记录、当日归档已落盘、当日日志没有
    `END record_rc=0` 成功行、且今天还没补跑过。补跑走 `forward_ledger_daily.py record`
    （不传 --backfill，口径不变）；每天最多一次，结果写 state 文件。
    """
    at = at or now()
    day = at.date().isoformat()
    data_dir = Path(data_dir) if data_dir else ROOT / "data"
    log_path = Path(log_path) if log_path else FORWARD_DAILY_LOG
    state_path = Path(state_path) if state_path else FORWARD_RETRY_STATE
    hm = (at.hour, at.minute)
    base = {"at": at.isoformat(timespec="seconds"), "trade_date": day}

    if not (FORWARD_RETRY_FROM <= hm <= FORWARD_RETRY_TO):
        return {**base, "status": "skip", "reason": "outside_window"}
    state = read_json(state_path)
    if state.get("date") == day and state.get("attempts", 0) >= 1:
        return {**base, "status": "skip", "reason": "already_attempted"}
    if _forward_record_on(day, data_dir):
        return {**base, "status": "skip", "reason": "record_exists"}
    if not _archive_on(day, data_dir):
        return {**base, "status": "skip", "reason": "archive_missing"}
    if _end_ok_on(day, log_path):
        return {**base, "status": "skip", "reason": "end_ok"}

    cmd = [str(PY), str(FORWARD_DAILY), "record", "--data-dir", str(data_dir)]
    runner = runner or (lambda c: _run_capture(c))
    try:
        rc, out = runner(cmd)
    except Exception as exc:  # noqa: BLE001 — 补跑坏掉不能拖垮 watchdog
        rc, out = -1, f"{type(exc).__name__}: {exc}"
    write_json(state_path, {"date": day, "attempts": 1,
                            "at": at.isoformat(timespec="seconds"), "rc": rc})
    return {**base, "status": "retried" if rc == 0 else "retry_failed", "rc": rc,
            "why": _squash(out), "cmd": " ".join(cmd)}


def run_forward_audit_wire_retry(timeout: int = FAR_CHECK_TIMEOUT) -> tuple[int, str]:
    """跑一次 `scripts/forward_audit_wire_retry.py --json`，返回 (rc, 输出)。"""
    try:
        proc = _proc().run(
            [str(PY), str(FORWARD_AUDIT_RETRY), "--data-dir", str(ROOT / "data"), "--json"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001 — 起不来就记 unknown
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def forward_audit_wire_retry_safe(at: datetime | None = None, *, state_path: Path | None = None,
                                  runner=None) -> dict:
    """22:35 之后补问一次 forward_e2e_audit --wire，把 MISSING 那一段接回调度链。

    三道门先挡掉几乎所有调用（窗口 22:35–23:59、交易日、当日已问过），只有真该问的
    一天才起一次子进程（~2s）。子进程自己还会再核一遍「当日有没有 eligible 记录」，
    双保险不靠猜测下结论。跳过一次都不 warn：这不是故障，是还没到点/今天问过了。
    """
    at = at or now()
    day = at.date().isoformat()
    state_path = Path(state_path) if state_path else FORWARD_AUDIT_RETRY_STATE
    base = {"at": at.isoformat(timespec="seconds"), "trade_date": day}
    hm = (at.hour, at.minute)

    if not (FORWARD_AUDIT_RETRY_FROM <= hm <= FORWARD_AUDIT_RETRY_TO):
        return {**base, "status": "skip", "reason": "outside_window"}
    if not _trading_day_local(day):
        return {**base, "status": "skip", "reason": "non_trading_day"}
    state = read_json(state_path)
    if str(state.get("date")) == day and int(state.get("attempts") or 0) >= 1:
        # 补问过就把 health 里现成的三态段带出来：本次不再起子进程，但快照不能因此丢段
        section = state.get("forward_audit") or read_json(HEALTH).get("forward_audit")
        return {**base, "status": "skip", "reason": "already_attempted",
                "audit_rc": state.get("rc"), "forward_audit": section}

    runner = runner or run_forward_audit_wire_retry
    try:
        rc, out = runner()
    except Exception as exc:  # noqa: BLE001 — 补问坏掉不能拖垮巡检
        rc, out = -1, f"{type(exc).__name__}: {exc}"
    parsed = _last_json_line(out) or {}
    return {**base, "status": parsed.get("status") or ("retried" if rc == 0 else "spawn_failed"),
            "reason": parsed.get("reason"), "sub_rc": rc,
            "audit_rc": parsed.get("audit_rc"), "action": parsed.get("action"),
            "missing": parsed.get("missing"), "forward_audit": parsed.get("forward_audit"),
            "why": _squash(out)}


def _parse_schtasks_fields(text: str) -> dict[str, str]:
    """借 `audit_night_pause.parse_schtasks`（中英键名都认），避免两套解析口径。"""
    global _SCHTASKS_PARSER
    if _SCHTASKS_PARSER is None:
        spec = importlib.util.spec_from_file_location(
            "ops_audit_night_pause", ROOT / "ops" / "audit_night_pause.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SCHTASKS_PARSER = mod.parse_schtasks
    return _SCHTASKS_PARSER(text)


def query_night_task(name: str = NIGHT_TASK, timeout: int = 20) -> dict:
    """只读查计划任务；探不到返回 probed=False（watchdog 不猜测）。"""
    try:
        proc = _proc().run(["schtasks", "/query", "/tn", name, "/fo", "LIST", "/v"],
                              capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001 — 探不到就标 unknown
        return {"task": name, "probed": False, "error": f"{type(exc).__name__}: {exc}"}
    info = _parse_schtasks_fields((proc.stdout or "") + "\n" + (proc.stderr or ""))
    return {"task": name, "probed": True, "rc": int(getattr(proc, "returncode", -1)),
            "status": info.get("Status", ""),
            "last_run": info.get("Last Run Time", ""),
            "last_result": info.get("Last Result", ""),
            "next_run": info.get("Next Run Time", "")}


def _task_date(value: str) -> date | None:
    """从 `2026/12/6 2:00:01`（或 `2026-12-06 …`）里取日期；读不懂返回 None。"""
    m = _TASK_TS_RE.search(str(value or ""))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def night_train_safe(at: datetime | None = None, *, query=None,
                     runs_root: Path | None = None,
                     pause_path: Path | None = None) -> dict:
    """夜训是否按点起：三处事实对齐，state ∈ ok/pending/missing/paused/mismatch/unknown。

    - ok：今日已有 run 目录，或 LastRunTime 就是今天（跑过就算，不要求跑完）；
    - pending：还没到 02:20 宽限点——02:00 刚触发，不能立刻判缺；
    - missing：过了宽限点，今天既无 run 目录、LastRunTime 也停在往日 → warn；
    - paused：哨兵存在且任务确实 Disabled（12-07 00:52 人工停线，属预期，不 warn）；
    - mismatch：哨兵说停线，任务却仍 Ready/Enabled → warn（下个 02:00 会自己起来）；
    - unknown：schtasks 探不到（不冒充健康）。
    夜训每天跑，周末也一样，所以这里不看交易日。
    """
    at = at or now()
    today = at.date()
    runs_root = Path(runs_root) if runs_root else NIGHT_RUNS
    pause_path = Path(pause_path) if pause_path else NIGHT_PAUSE
    try:
        info = (query or query_night_task)()
    except Exception as exc:  # noqa: BLE001 — 探活坏掉不能拖垮 watchdog，记为 unknown
        info = {"task": NIGHT_TASK, "probed": False,
                "error": f"{type(exc).__name__}: {exc}"}
    base = {"checked_at": at.isoformat(timespec="seconds"),
            "date": today.isoformat(), "window_start": "02:00",
            "task": info.get("task", NIGHT_TASK),
            "last_run": info.get("last_run", ""),
            "last_result": info.get("last_result", ""),
            "status": info.get("status", ""),
            "paused": pause_path.exists(),
            "warn": False}
    if not info.get("probed"):
        return {**base, "state": "unknown", "today_runs": 0, "last_run_today": False,
                "why": info.get("error") or "schtasks 探不到计划任务"}

    try:
        today_runs = sorted(p.name for p in runs_root.glob(f"run_{today:%Y%m%d}_*") if p.is_dir())
    except OSError:
        today_runs = []
    last_run_today = _task_date(base["last_run"]) == today
    disabled = str(base["status"]).strip().lower() == "disabled"
    base.update({"today_runs": len(today_runs), "last_run_today": last_run_today,
                 "disabled": disabled})
    if today_runs or last_run_today:
        return {**base, "state": "ok", "why": ""}
    if (at.hour, at.minute) < NIGHT_GRACE:
        return {**base, "state": "pending",
                "why": f"未到 {NIGHT_GRACE[0]:02d}:{NIGHT_GRACE[1]:02d} 宽限点，不判缺"}
    stale = (f"今日 {today.isoformat()} 无 run 目录、LastRunTime={base['last_run'] or '空'}"
             f"（result={base['last_result'] or '空'} status={base['status'] or '空'}）")
    if base["paused"] and disabled:
        return {**base, "state": "paused",
                "why": f"{stale}；人工停线（哨兵存在且任务 Disabled），属预期"}
    if base["paused"]:
        return {**base, "state": "mismatch", "warn": True,
                "why": f"{stale}；哨兵说停线但任务仍 {base['status'] or 'Enabled'}"
                       f"——下个 02:00 会自己起，需确认哨兵与计划任务哪个才是真状态"}
    return {**base, "state": "missing", "warn": True, "why": stale}


def night_train_log_line(nt: dict, at: datetime) -> str:
    return (f"[{at:%Y-%m-%d %H:%M:%S}] WARNING night_train {nt['state']}：{nt.get('why')} "
            f"(last={nt.get('last_run') or '?'} result={nt.get('last_result') or '?'} "
            f"status={nt.get('status') or '?'} paused={nt.get('paused')} "
            f"runs_today={nt.get('today_runs')})")


# ── 产能塌陷（熄火）巡检 ──────────────────────────────────────────────────────
# 2026-12-07 16:03–16:14 现场：派工器心跳正常、每 10 秒一轮，但在跑 1/8、可干 9 + 可补 4，
# 连续 10 分钟一条不派，全程零告警——watchdog 日志照常、心跳照常、plan consistency 一直
# CONSISTENT，所有健康指标全绿，只有产能塌了。判据由巡检侧独立复算，**不采信派工器自报的
# idle 理由**：真实在跑数以 queue.json 的 in_progress 为唯一事实源；可干/可补/verdict 取
# plan.supply_view（与 health/refill/派工器同源）。
THROUGHPUT_TAG = "THROUGHPUT_COLLAPSE"
THROUGHPUT_MIN_MINUTES = 5.0      # 持续 ≥5 分钟才报警（连续多轮采样，不是单次抖动）
THROUGHPUT_MIN_DISPATCHABLE = 3    # 全熄火：可干+可补 ≥3（有货）
THROUGHPUT_RUNNING_FULL = 2        # 全熄火：在跑 ≤2（几乎不派）
THROUGHPUT_HALF_DISPATCHABLE = 4   # 半熄火：可干+可补 ≥4
THROUGHPUT_RUNNING_HALF_MAX = 3    # 半熄火：在跑卡在 1–3 且历史没爬上去
THROUGHPUT_SAMPLE_KEEP = 12        # 快照保留最近 N 轮在跑序列（判断“有没有往上爬”）
# 派工器还算活着的 guard 状态；dead/broken/off/unknown 归 dispatcher_down，由既有巡检处理
THROUGHPUT_ALIVE_STATUS = {"alive", "revived", "waiting", "draining", "backoff"}


def _load_ops_module(name: str):
    """按文件路径加载 ops 兄弟模块（plan / decision_ledger），避免 import 撞 stdlib。"""
    spec = importlib.util.spec_from_file_location(f"ops_{name}_tp", ROOT / "ops" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _queue_running(root: Path | None = None) -> tuple[int, list[str]]:
    """真实在跑数：只认 queue.json 里 status=in_progress 的条目（唯一事实源，不读 slots 记账）。"""
    data = read_json((root or ROOT) / "ops" / "queue.json")
    ids = [str(i.get("id") or "") for i in data.get("items") or []
           if i.get("status") == "in_progress"]
    return len(ids), ids


def _supply_snapshot() -> dict | None:
    """plan.supply_view 同源口径；任何异常归 None（评估侧记 unknown，不冒充健康）。"""
    try:
        sv = _load_ops_module("plan").supply_view()
        return sv if isinstance(sv, dict) else None
    except Exception:  # noqa: BLE001 —— 巡检器自身故障不能拖垮 watchdog
        return None


def _last_dispatcher_decision(root: Path | None = None) -> dict:
    """派工器最近一次决策原文（state 里的 last_action｜last_reason｜last_check_at）。

    只作为报警证据附带上；塌陷与否不按它自报的 idle 理由判。
    """
    st = read_json((root or ROOT) / "ops" / ".dispatcher_state.json")
    action = str(st.get("last_action") or "")
    reason = str(st.get("last_reason") or "")
    checked = str(st.get("last_check_at") or "")
    raw = f"{action}｜{reason}" if reason else action
    return {"action": action, "reason": reason, "checked_at": checked, "raw": raw}


def evaluate_throughput(*, prev: dict | None = None, at: datetime | None = None,
                        root: Path | None = None, running: int | None = None,
                        running_ids: list[str] | None = None, supply: dict | None = None,
                        disp: dict | None = None) -> dict:
    """独立复算一轮产能状态。纯判定，不落副作用；可注入 supply/disp/running 便于单测。

    状态机：
      - unknown：供给口径读不出；
      - dispatcher_down：派工器死了/被停（不走塌陷判据）；
      - supply_famine：可干与可补同时为 0（饥荒，famine 段已覆盖，不是熄火）；
      - ok：有货且在跑正常换手；
      - collapse：全熄火（有货、在跑 ≤2，持续超线）；
      - half_collapse：半熄火（有货、在跑 1–3 且序列峰值 ≤3，持续超线）。

    ``warn`` 只在 ``since_min >= THROUGHPUT_MIN_MINUTES`` 时为真；持续时长与采样序列
    随快照持久化，重启巡检不丢“已经熄火多久”。
    """
    at = at or now()
    root = root or ROOT
    prev = prev or {}
    base: dict[str, object] = {"checked_at": at.isoformat(timespec="seconds")}

    if running is None:
        running, running_ids = _queue_running(root)
    running_ids = running_ids or []
    if supply is None:
        supply = _supply_snapshot()
    if supply is None:
        return {**base, "status": "unknown", "warn": False, "why": "supply_view 读不出",
                "running": running, "running_ids": running_ids,
                "claimable": None, "refillable": None, "dispatchable": None,
                "verdict": None, "samples": [running]}

    claimable = int(supply.get("claimable") or 0)
    refillable = int(supply.get("refillable") or 0)
    blocked_by_files = int(supply.get("blocked_by_files") or 0)
    dispatchable = claimable + refillable
    verdict = str(supply.get("verdict") or "?")
    disp = disp or {}
    disp_status = str(disp.get("status") or "unknown")

    if disp_status not in THROUGHPUT_ALIVE_STATUS:
        return {**base, "status": "dispatcher_down", "warn": False,
                "why": f"派工器状态 {disp_status}，不走产能塌陷判据",
                "running": running, "running_ids": running_ids,
                "claimable": claimable, "refillable": refillable,
                "blocked_by_files": blocked_by_files,
                "dispatchable": dispatchable, "verdict": verdict,
                "dispatcher": disp_status, "samples": [running]}

    if dispatchable <= 0:
        return {**base, "status": "supply_famine", "warn": False,
                "why": "claimable=0 且 refillable=0，供给断供，不是派工器不派",
                "running": running, "running_ids": running_ids,
                "claimable": claimable, "refillable": refillable,
                "blocked_by_files": blocked_by_files,
                "dispatchable": dispatchable, "verdict": verdict,
                "dispatcher": disp_status, "samples": [running]}

    prev_samples = list(prev.get("samples") or [])
    samples = (prev_samples + [running])[-THROUGHPUT_SAMPLE_KEEP:]
    # 全熄火：在跑 ≤2（几乎不派）；半熄火：在跑 3 路上下、低位个位数卡住没往上爬
    # （1–2 路已归全熄火）。半熄火还要求可干+可补 ≥4，避免货本来就少时报错。
    full_hit = (dispatchable >= THROUGHPUT_MIN_DISPATCHABLE
                and running <= THROUGHPUT_RUNNING_FULL)
    half_hit = (dispatchable >= THROUGHPUT_HALF_DISPATCHABLE
                and THROUGHPUT_RUNNING_FULL < running <= THROUGHPUT_RUNNING_HALF_MAX
                and max(samples) <= THROUGHPUT_RUNNING_HALF_MAX)
    hit = full_hit or half_hit
    prev_hitting = prev.get("status") in ("collapse", "half_collapse")

    if not hit:
        return {**base, "status": "ok", "warn": False, "why": "",
                "running": running, "running_ids": running_ids,
                "claimable": claimable, "refillable": refillable,
                "blocked_by_files": blocked_by_files,
                "dispatchable": dispatchable, "verdict": verdict,
                "dispatcher": disp_status, "samples": samples}

    first_hit_at = (prev.get("first_hit_at") if prev_hitting
                    else at.isoformat(timespec="seconds"))
    streak = int(prev.get("streak") or 0) + 1
    since_min = round((at - datetime.fromisoformat(first_hit_at)).total_seconds() / 60, 1)
    return {**base, "status": "collapse" if full_hit else "half_collapse",
            "warn": since_min >= THROUGHPUT_MIN_MINUTES,
            "why": "", "running": running, "running_ids": running_ids,
            "claimable": claimable, "refillable": refillable,
            "blocked_by_files": blocked_by_files,
            "dispatchable": dispatchable, "verdict": verdict,
            "dispatcher": disp_status, "kind": "full" if full_hit else "half",
            "first_hit_at": first_hit_at, "streak": streak, "since_min": since_min,
            "threshold_min": THROUGHPUT_MIN_MINUTES, "samples": samples,
            # 每个塌陷episode只各落一次台账/推送，复用上一轮标记，复位时清零
            "logged_ledger": bool(prev.get("logged_ledger")) if prev_hitting else False,
            "logged_push": bool(prev.get("logged_push")) if prev_hitting else False}


def throughput_collapse_safe(prev: dict | None = None, at: datetime | None = None,
                             disp: dict | None = None) -> dict:
    """主循环接线入口：整段兜住，watchdog 退出码恒 0。"""
    try:
        disp = disp if disp is not None else dispatcher_state_safe()
        block = evaluate_throughput(prev=(prev or {}).get("throughput"), at=at, disp=disp)
        block.setdefault("dispatcher", str(disp.get("status") or "unknown"))
        block["dispatcher_state"] = disp
        block["decision"] = _last_dispatcher_decision()
        return block
    except Exception as exc:  # noqa: BLE001
        return {"status": "unknown", "warn": False,
                "why": f"{type(exc).__name__}: {exc}",
                "checked_at": (at or now()).isoformat(timespec="seconds")}


def throughput_log_line(tp: dict, at: datetime) -> str:
    """塌陷报警一行（带 THROUGHPUT_COLLAPSE 关键字，可 grep）。"""
    kind = "全熄火" if tp.get("kind") == "full" else "半熄火"
    decision = (tp.get("decision") or {}).get("raw") or "—"
    return (f"[{at:%Y-%m-%d %H:%M:%S}] WARNING {THROUGHPUT_TAG} 产能塌陷（{kind}）："
            f"可干 {tp.get('claimable')}｜可补 {tp.get('refillable')}｜"
            f"文件冲突挡 {tp.get('blocked_by_files')}｜在跑 {tp.get('running')}｜"
            f"持续 {tp.get('since_min')} 分钟"
            f"（阈值 {tp.get('threshold_min')}）｜供给 verdict={tp.get('verdict')}"
            f"｜最近决策：{decision}｜建议人工查派工器独占/租约/其他闸，巡检未自动重启")


def _tp_journal(tp: dict) -> None:
    """journal 留痕；失败不重试、不挡主流程。"""
    try:
        _proc().run(
            [str(PY), str(ROOT / "ops" / "journal.py"), "log",
             "--action", "throughput_collapse", "--task", "watchdog",
             "--target", "dispatcher",
             "--detail", (f"{tp.get('status')} 可干={tp.get('claimable')} "
                          f"可补={tp.get('refillable')} 冲突挡={tp.get('blocked_by_files')} "
                          f"在跑={tp.get('running')} "
                          f"持续={tp.get('since_min')}min verdict={tp.get('verdict')} "
                          f"决策={(tp.get('decision') or {}).get('raw', '')}")[:300]],
            cwd=str(ROOT), capture_output=True, text=True, timeout=10,
            encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _tp_ledger(tp: dict) -> str | None:
    """落一条 B 类自决台账（每个 episode 一次）；返回台账 id，失败返回 None。"""
    try:
        dl = _load_ops_module("decision_ledger")
        decision = (tp.get("decision") or {}).get("raw") or ""
        evidence = (f"时刻 {tp.get('checked_at')}｜可干 {tp.get('claimable')}｜"
                    f"可补 {tp.get('refillable')}｜文件冲突挡 {tp.get('blocked_by_files')}｜"
                    f"在跑 {tp.get('running')}｜"
                    f"供给 verdict={tp.get('verdict')}｜持续 {tp.get('since_min')} 分钟｜"
                    f"派工器最近决策：{decision}")
        note = ("我做了什么：巡检侧独立复算可干/可补/真实在跑（不采信派工器 idle 理由），"
                "判定产能塌陷并落日志+台账+推送；未自动重启派工器、未改决策逻辑。"
                "建议做什么：人工核查派工器为何不派（独占/租约/文件冲突/其他闸），"
                "必要时由 dispatcher_guard 复活；供给侧 verdict="
                f"{tp.get('verdict')}，排除供给不足。")
        rec = dl.register_b(
            tick="throughput-collapse",
            title=f"产能塌陷告警（{tp.get('status')}）：在跑 {tp.get('running')}、"
                  f"可干 {tp.get('claimable')}+可补 {tp.get('refillable')}",
            why=f"有货却长期不派，持续 {tp.get('since_min')} 分钟超 {tp.get('threshold_min')} 分钟阈值",
            note=note, evidence=evidence, source="watchdog:throughput", agent="watchdog")
        return rec.get("id")
    except Exception:  # noqa: BLE001 —— 台账坏了不能挡住告警链
        return None


def _tp_push(tp: dict) -> bool:
    """微信推送：走既有 doubao_sync.py；失败由桥接落 outbox，这里不重试。"""
    script = Path(r"D:\Tools\wechat-bridge") / "doubao_sync.py"
    if not script.exists() or not PY.exists():
        return False
    text = (f"⚠️ {THROUGHPUT_TAG} 产能塌陷（{tp.get('status')}）\n"
            f"可干 {tp.get('claimable')}｜可补 {tp.get('refillable')}｜在跑 {tp.get('running')}\n"
            f"持续 {tp.get('since_min')} 分钟｜供给 verdict={tp.get('verdict')}\n"
            f"决策：{(tp.get('decision') or {}).get('raw', '—')}\n"
            "巡检未自动重启，建议人工查派工器闸口。")
    try:
        proc = _proc().run(
            [str(PY), str(script), "push", "--text", text],
            cwd=str(script.parent), capture_output=True, text=True, timeout=120,
            encoding="utf-8", errors="replace",
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# ── refill 供给台账（q-815） ──────────────────────────────────────────────────
# 断供原来只有 throughput.status=supply_famine 一句「claimable=0 且 refillable=0」，
# 看不出是时点闸还没过、冷却期刚关过、还是日志里根本认不出的原因，跟只看 ping 没差别。
# 这里把 q-795 的分桶工具（scripts/refill_reason_tally.py）直接接进快照：窗口与分桶
# 同源（同一次 tally 调用），不另起一套正则；另每 6h 落一份 REFILL_TALLY 摘要留趋势。
REFILL_TALLY_FILE = LOGS / "refill_tally.json"
REFILL_TALLY_HOURS = 24.0       # 快照口径窗口：近 24h
REFILL_TALLY_EVERY_H = 6.0      # 摘要落盘节奏：每 6h 一份
# 断供判据只看这三桶：时点闸没过是「到点就有货」、冷却/同题是「刚补过」、未知才是真看不清。
REFILL_TALLY_KEYS = ("time_gate", "cooldown", "unknown")


def _load_refill_tally():
    """按文件路径加载 scripts/refill_reason_tally.py（脚本不是包，避免 import 撞名）。

    py3.14 的 dataclass 处理注解时会回查 ``sys.modules[cls.__module__]``，所以模块必须
    先登记再 exec（否则 AttributeError: 'NoneType' object has no attribute '__dict__'）。
    """
    name = "scripts_refill_reason_tally"
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "refill_reason_tally.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def refill_tally_state(prev: dict | None = None, at: datetime | None = None, *,
                       hours: float = REFILL_TALLY_HOURS,
                       log_paths: list[str] | None = None,
                       out_file: Path | str | None = None) -> dict:
    """供给三数（时点闸/冷却/未知）+ 窗口 + rc，永不抛异常。

    rc 沿用分桶工具语义：0 全归因 / 1 有未知桶 / 2 日志读不出或窗口内无事件。
    rc=2 不落摘要、不覆盖上一份好的摘要——「今天一条 REFILL 都没有」不能写成
    「供给正常、零事件」，快照里照实标 no_events/unreadable，并带上上一份的落盘时刻。
    """
    at = at or now()
    out_file = Path(out_file) if out_file else REFILL_TALLY_FILE
    since = at - timedelta(hours=hours)
    base = {"since": since.isoformat(timespec="seconds"),
            "until": at.isoformat(timespec="seconds"),
            "hours": hours, "checked_at": at.isoformat(timespec="seconds")}
    try:
        mod = _load_refill_tally()
        paths = [Path(p) for p in (log_paths or [LINE_LOG])]
        res = mod.tally(paths, since, at)
        rc = int(mod.exit_code(res))
        counts = res.counts
    except Exception as exc:  # noqa: BLE001 —— 台账坏了不能拖垮快照
        return {**base, "rc": 2, "status": "error",
                "why": f"{type(exc).__name__}: {exc}",
                "time_gate": None, "cooldown": None, "unknown": None,
                "events": None, "zero_events": None, "added_total": None}

    block = {**base, "rc": rc, "events": len(res.events),
             "zero_events": res.zero_events, "added_total": res.added_total,
             "sources": [Path(s).name for s in res.sources],
             "unreadable": [Path(s).name for s in res.unreadable]}
    for key in REFILL_TALLY_KEYS:
        block[key] = int(counts.get(key) or 0)
    block["status"] = ("no_events" if rc == 2 and res.sources
                       else "unreadable" if rc == 2
                       else "unknown_bucket" if rc == 1 else "ok")

    # 6h 摘要：上次落盘不足 6h、或本次判据不可用（rc=2）时不写，保留上一份完整摘要。
    last = read_json(out_file)
    block["summary_written_at"] = last.get("written_at")
    due = True
    if last.get("written_at"):
        try:
            due = (at - datetime.fromisoformat(last["written_at"])).total_seconds() \
                >= REFILL_TALLY_EVERY_H * 3600
        except ValueError:
            due = True
    if due and rc != 2:
        summary = {"written_at": at.isoformat(timespec="seconds"),
                   "window": {"since": block["since"], "until": block["until"],
                              "hours": hours},
                   "counts": counts, "events": block["events"],
                   "zero_events": block["zero_events"],
                   "added_total": block["added_total"], "rc": rc,
                   "sources": block["sources"]}
        try:
            write_json(out_file, summary)
            block["summary_written_at"] = summary["written_at"]
            due = False
        except OSError as exc:
            block["summary_error"] = type(exc).__name__
    block["summary_due"] = bool(due)
    return block


def refill_tally_safe(prev: dict | None = None, at: datetime | None = None) -> dict:
    """主循环接线入口：整段兜住，watchdog 退出码恒 0。"""
    try:
        return refill_tally_state(prev=(prev or {}).get("refill_tally"), at=at)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "rc": 2, "why": f"{type(exc).__name__}: {exc}",
                "checked_at": (at or now()).isoformat(timespec="seconds"),
                "time_gate": None, "cooldown": None, "unknown": None}


def _run_capture(cmd: list[str], timeout: int = 120) -> tuple[int, str]:
    try:
        proc = _proc().run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    # 防重入：同一时刻只允许一个 watchdog
    if LOCK.exists():
        age = now().timestamp() - LOCK.stat().st_mtime
        if age < MIN_GAP_S:
            print(f"SKIP lock age {age:.0f}s")
            return 0
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    try:
        prev = read_json(HEALTH)
        action = ""

        dash_up = port_open(DASHBOARD_PORT)
        if not dash_up:
            ok, why = restart_dashboard()
            dash_up = port_open(DASHBOARD_PORT)
            action = f"dashboard:{why}"
            if not ok:
                dash_up = False

        # q-535：8090 与控制面同属「掉了就没人管」的服务，与看板同一口径自愈。
        gw_up, gw_action = gateway_up_or_restart()
        if gw_action:
            action = f"{action};{gw_action}" if action else gw_action

        refill = run_refill()
        q = queue_state()
        d = distill_state()
        led = ledger_state_safe()
        disp = dispatcher_state_safe()
        ga = gateway_auth_state()
        push = push_state_safe(prev)
        pa = push_audit_safe(prev)
        fc = forward_continuity_safe(prev)
        flr = forward_late_retry_safe()
        faw = forward_audit_wire_retry_safe()
        lease = queue_lease_safe()
        pc = postclose_safe(prev)
        night = night_train_safe(at=now())
        tp = throughput_collapse_safe(prev, now(), disp=disp)
        # q-815：供给三数与产能分开算——塌陷看的是「有货不派」，断供看的是「货从哪来的」。
        rt = refill_tally_safe(prev, now())
        if tp.get("status") == "supply_famine" and rt.get("status") in ("ok", "unknown_bucket"):
            tp["supply_buckets"] = {k: rt.get(k) for k in REFILL_TALLY_KEYS}
            tp["supply_window_h"] = rt.get("hours")
            tp["supply_rc"] = rt.get("rc")
        cs = cloud_sync_safe(prev, now())
        cdrill = clone_drill_safe()
        # 台账/推送每个 episode 只落一次；标记先于快照落盘，重启巡检不重复登记。
        if tp.get("warn") and not tp.get("logged_ledger"):
            tp["ledger_id"] = _tp_ledger(tp)
            tp["logged_ledger"] = True
        if tp.get("warn") and not tp.get("logged_push"):
            tp["push_ok"] = _tp_push(tp)
            tp["logged_push"] = True

        payload = {
            "ts": now().isoformat(timespec="seconds"),
            "ports": {
                "dashboard_8091": dash_up,
                "legacy_8090": gw_up,
                "teacher_8081": d["teacher"],
            },
            "action": action,
            "refill": refill,
            "refill_tally": rt,
            "queue": q,
            "distill": {k: d.get(k) for k in
                        ("done", "target", "status", "stalled", "stall_minutes",
                         "idle_minutes", "stale_h", "last_ts", "eta_s", "eta_at")},
            "ledger": led,
            "dispatcher": disp,
            "gateway_auth": ga,
            "push": push,
            "push_audit": pa,
            "forward_continuity": fc,
            "forward_late_retry": flr,
            "forward_audit_wire_retry": faw,
            "queue_lease": lease,
            "postclose": pc,
            "night_train": night,
            "throughput": tp,
            "cloud_sync": cs,
            "clone_drill": cdrill,
            # 22:35 审计写进来的三态段：watchdog 每 5 分钟重建快照，必须原样带过来，否则被抹掉。
            # 本次若补问过（q-681），以补问结果为准（prev 是补问之前的旧值）。
            "forward_audit": faw.get("forward_audit") or prev.get("forward_audit"),
        }
        write_json(HEALTH, payload)

        # 只在"状态变了 / 有动作 / 补到货"时写行；否则每 30 分钟留一次心跳
        prev_sig = (
            prev.get("ports", {}).get("dashboard_8091"),
            prev.get("ports", {}).get("legacy_8090"),
            (prev.get("queue") or {}).get("pending"),
            (prev.get("distill") or {}).get("done"),
            (prev.get("distill") or {}).get("stalled"),
            (prev.get("ledger") or {}).get("status"),
            (prev.get("dispatcher") or {}).get("status"),
            (prev.get("gateway_auth") or {}).get("status"),
            (prev.get("push") or {}).get("state"),
            (prev.get("push_audit") or {}).get("state"),
            (prev.get("push_audit") or {}).get("new_chain_gap"),
            (prev.get("push_audit") or {}).get("unverified"),
            (prev.get("push_audit") or {}).get("drift"),
            (prev.get("forward_continuity") or {}).get("state"),
            (prev.get("queue_lease") or {}).get("state"),
            (prev.get("queue_lease") or {}).get("reclaimable"),
            (prev.get("postclose") or {}).get("state"),
            (prev.get("postclose") or {}).get("gate_lines"),
            (prev.get("night_train") or {}).get("state"),
            (prev.get("throughput") or {}).get("status"),
            (prev.get("throughput") or {}).get("warn"),
            (prev.get("refill_tally") or {}).get("status"),
            (prev.get("refill_tally") or {}).get("unknown"),
            (prev.get("cloud_sync") or {}).get("state"),
            (prev.get("cloud_sync") or {}).get("warn"),
        )
        sig = (dash_up, payload["ports"]["legacy_8090"], q["pending"], d["done"],
               d.get("stalled"),
               led["status"], disp["status"], ga["status"], push["state"], fc["state"],
               pa["state"], pa.get("new_chain_gap"), pa.get("uncovered"),
               pa.get("unverified"), pa.get("drift"),
               lease["state"], lease["reclaimable"], pc["state"], pc.get("gate_lines"),
               night["state"], tp["status"], bool(tp.get("warn")),
               rt["status"], rt.get("unknown"),
               cs["state"], bool(cs.get("warn")))
        added = refill.startswith("REFILL +") and "+0" not in refill
        changed = prev_sig != sig or bool(action) or added
        age_min = None
        if prev.get("ts"):
            try:
                age_min = (now() - datetime.fromisoformat(prev["ts"])).total_seconds() / 60
            except ValueError:
                age_min = None
        beat = age_min is None or age_min >= HEARTBEAT_EVERY_MIN

        # 鉴权失配单独落一条 WARNING：这是安全回落（该 401 的放行了 / 该 200 的挡住了），
        # 不能只藏在快照里。状态没变且不到心跳点时不重复刷屏。
        prev_ga_status = (prev.get("gateway_auth") or {}).get("status")
        if ga["status"] in ("warn", "unreachable") and (prev_ga_status != ga["status"] or beat):
            warn_line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] WARNING gateway_auth {ga['status']}：{ga.get('why')} "
                f"(no-header={ga.get('no_header')} with-header={ga.get('with_header')} url={ga.get('url')})"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        # forward 断更也单列 WARNING：A 级证据逐日累计，断一天是永久缺口，不能只藏在快照里。
        prev_fc_state = (prev.get("forward_continuity") or {}).get("state")
        if fc.get("warn") and (prev_fc_state != fc["state"] or beat):
            counts = fc.get("counts") or {}
            warn_line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] WARNING forward_continuity {fc['state']}："
                f"{fc.get('reason')} (缺日={counts.get('missing')} 空预测={counts.get('empty')} "
                f"补录={counts.get('backfill')} 标签异常={counts.get('mislabelled')} "
                f"longest={fc.get('longest_run')} alerts={fc.get('alerts')})"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        # push 留痕缺口单列 WARNING：journal 记了「推送成功」却在本地 git log 找不到，
        # 是证据链断在源头（历史重写或记错 local sha）。旧链/无 sha 不在这里报警（q-367）。
        prev_pa_state = (prev.get("push_audit") or {}).get("state")
        if pa.get("warn") and (prev_pa_state != pa["state"] or beat):
            warn_line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] WARNING push_audit gap "
                f"new_chain={pa.get('new_chain_gap')} uncovered={pa.get('uncovered')} "
                f"(legacy={pa.get('legacy_gap')} no_sha={pa.get('no_sha')} "
                f"events={pa.get('events')} success={pa.get('success')} "
                f"unverified={pa.get('unverified')} drift={pa.get('drift')})"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)
            try:
                _proc().run(
                    [str(PY), str(ROOT / "ops" / "journal.py"), "log",
                     "--action", "push_audit", "--task", "watchdog",
                     "--target", "push_journal",
                     "--detail", (f"new_chain_gap={pa.get('new_chain_gap')} "
                                  f"uncovered={pa.get('uncovered')} "
                                  f"legacy={pa.get('legacy_gap')} no_sha={pa.get('no_sha')}")[:300]],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=10,
                    encoding="utf-8", errors="replace",
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

        # 云端漂移单列 WARNING：领先数 > 0 连续两轮（30 分钟巡检口径）记 EVT=cloud_drift，
        # 触发一次 sync_guard retry；只记账与重试，不动台账 A 类记录。
        prev_cs = (prev.get("cloud_sync") or {})
        if cs.get("warn") and not prev_cs.get("warn"):
            warn_line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] WARNING EVT=cloud_drift "
                f"ahead={cs.get('ahead')} behind={cs.get('behind')} "
                f"untracked={cs.get('untracked')} rounds={cs.get('ahead_rounds')}"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)
            try:
                _proc().run(
                    [str(PY), str(SYNC_GUARD), "retry"],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=30,
                    encoding="utf-8", errors="replace",
                )
                _proc().run(
                    [str(PY), str(ROOT / "ops" / "journal.py"), "log",
                     "--action", "cloud_drift", "--task", "watchdog",
                     "--target", "sync_guard",
                     "--detail", f"ahead={cs.get('ahead')} behind={cs.get('behind')} "
                                 f"rounds={cs.get('ahead_rounds')}"[:300]],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=10,
                    encoding="utf-8", errors="replace",
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

        # 22:35 补跑 record 成功/失败都单列一行：这是「A 证据当天有没有保住」的事，
        # 不能只躺在快照里；每天只补一次，不会刷屏。
        if flr.get("status") in ("retried", "retry_failed"):
            line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] FORWARD_RETRY {flr['status']} "
                f"trade_date={flr['trade_date']} rc={flr.get('rc')}：{flr.get('why')}"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            print(line)
            try:
                _proc().run(
                    [str(PY), str(ROOT / "ops" / "journal.py"), "log",
                     "--action", "forward_retry", "--task", "watchdog",
                     "--target", f"forward_ledger:{flr['trade_date']}",
                     "--detail", f"{flr['status']} rc={flr.get('rc')} {flr.get('why', '')}"[:300]],
                    cwd=str(ROOT), capture_output=True, text=True, timeout=10,
                    encoding="utf-8", errors="replace",
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

        # 租约只剩「真会被回收」才单列 WARNING：holder 已死而队列还没人跑 reclaim/next/stats，
        # 说明有僵尸占位；不回收只报，改状态是 queue.py 的活。冷却按条数变化或心跳点。
        prev_lease_reclaim = (prev.get("queue_lease") or {}).get("reclaimable")
        if lease["warn"] and (prev_lease_reclaim != lease["reclaimable"] or beat):
            ids = ",".join(r["id"] for r in lease["rows"] if r["action"] == "reclaim")
            warn_line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] WARNING queue_lease reclaimable={lease['reclaimable']}："
                f"{ids} 已过租约线且 holder 不再存活（延租={lease['renewed']} 等硬线={lease['keep']}）"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        # 盘后三处全空单列 WARNING：空跑装绿是这套自动化最贵的假象——17:30 链没跑到选股，
        # 归档/选股三处全是 0，图上却一切正常。冷却按状态变化或心跳点，不每 5 分钟刷。
        prev_pc_state = (prev.get("postclose") or {}).get("state")
        if pc.get("warn") and (prev_pc_state != pc["state"] or beat):
            warn_line = postclose_log_line(pc, now())
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        # 夜训没起单列 WARNING：12-07 02:00 漏触发时全场皆绿，直到人工发现 LastRunTime
        # 停在 12-06——这正是「没跑」最容易被静默吞掉的地方。冷却按状态变化或心跳点。
        prev_nt_state = (prev.get("night_train") or {}).get("state")
        if night.get("warn") and (prev_nt_state != night["state"] or beat):
            warn_line = night_train_log_line(night, now())
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        # 产能塌陷单列 WARNING：有货却长期不派。判据由巡检侧独立复算，不采信派工器自报的
        # idle 理由；每个 episode 台账/推送只落一次，日志按状态翻转或 30 分钟心跳点，不刷屏。
        prev_tp = (prev.get("throughput") or {})
        if tp.get("warn") and (prev_tp.get("status") != tp["status"] or beat):
            warn_line = throughput_log_line(tp, now())
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)
            _tp_journal(tp)

        # 蒸馏停滞单列 WARNING：只认 check_night.distill_state 的 stalled，不自己另算
        # 一套小时数。状态翻转才写，避免每 5 分钟刷同一条。
        prev_ds = (prev.get("distill") or {}).get("stalled")
        if d.get("stalled") and (prev_ds is not True or beat):
            warn_line = distill_log_line(d, now())
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(warn_line + "\n")
            print(warn_line)

        tp_seg = ""
        if tp.get("warn"):
            tp_seg = (f"tp={tp['status']}(r{tp.get('running')}/c{tp.get('claimable')}+"
                      f"r{tp.get('refillable')} {tp.get('since_min')}m) ")
        if changed or beat:
            line = (
                f"[{now():%Y-%m-%d %H:%M:%S}] 8091={'up' if dash_up else 'DOWN'} "
                f"8090={'up' if payload['ports']['legacy_8090'] else 'down'} "
                f"queue=p{q['pending']}/i{1 if q['running'] else 0}/f{q['failed']} "
                f"distill={d['done']}/{d['target']}(stale {d['stale_h']}h) "
                f"ledger={led['status']}({led.get('latest_trade_date')},gap {led.get('days_since')}) "
                f"disp={disp['status']}({disp.get('age_s')}s) "
                f"gw={ga['status']}(u{ga.get('no_header')}/t{ga.get('with_header')}) "
                f"push={push['state']}({push.get('local_tree') or '?'}/{push.get('remote_tree') or '?'}) "
                f"{('fork=' + str(push.get('ahead')) + '/' + str(push.get('behind')) + ' ') if push.get('forked') else ''}"
                f"{push_audit_tag(pa)} "
                f"cs={cs['state']}(a{cs.get('ahead')}/u{cs.get('untracked')}) "
                f"fc={fc['state']}(v{((fc.get('counts') or {}).get('valid'))}/"
                f"m{((fc.get('counts') or {}).get('missing'))}/"
                f"e{((fc.get('counts') or {}).get('empty'))}/"
                f"b{((fc.get('counts') or {}).get('backfill'))}) "
                f"lease=r{lease['reclaimable']}/w{lease['renewed']}/k{lease['keep']}"
                f"{('(' + lease['state'] + ')') if lease['state'] != 'ok' else ''} "
                f"pc={pc['state']}(g{pc.get('gate_lines')}/a{pc.get('archive_count')}/"
                f"s{pc.get('selection_dirs')}) "
                f"night={night['state']}(last={night.get('last_run') or '?'}) "
                f"{tp_seg}"
                f"refill={refill}{(' action=' + action) if action else ''}"
            )
            with LINE_LOG.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            print(line)
        else:
            print(f"OK 8091={'up' if dash_up else 'DOWN'} queue=p{q['pending']} distill={d['done']}")
    finally:
        try:
            LOCK.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
