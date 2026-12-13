"""夜间窗口首夜复核：轮数是否超限、是否 04:10 前退出、paused 是否写回 true。

顺带算一段“训练有没有在变好”的摘要（只看有 score 的轮次）：分数分布、
平台期长度、暴跌次数、晋升次数。此前日报靠眼看最后几轮写成“49 轮全部
0.9042”，与 rounds.jsonl 实际不符，所以把这几个计数交给机器算。

另外提供**蒸馏进度只读视图**（``--distill``）：累计/近 3 轮速率/ETA/是否停滞。
数据只读三处现成落盘件，不重算任何东西：
``hashes.jsonl``（每条样本的落盘时刻，唯一 hash 即累计条数）、
``manifest.json``（target/stop_reason/per_sample_s 兜底）、
``distill_session_last.log``（每落一条成功样本的 progress 行，判“最近一次成功”）。
速率口径：把样本时刻按 >30 分钟断档切成会话（与 ``distill_window_runs.jsonl`` 的
“每窗一条”同构），取最近 N（默认 3）个会话的 成功条数/墙钟时长 加权。

watchdog 接入点（``ops/watchdog.py`` 属别路，本文件只给可导入 API，不动它）：
``distill_state()["stalled"]`` 为 True 即该报停滞，阈值用 ``--stall-minutes`` 配。

用法：
    .venv\\Scripts\\python.exe ops\\check_night.py                     # 复核今天凌晨的窗口
    .venv\\Scripts\\python.exe ops\\check_night.py --date 2026-12-06    # 指定日期
    .venv\\Scripts\\python.exe ops\\check_night.py --replay            # 周一 12 轮回放模式
    .venv\\Scripts\\python.exe ops\\check_night.py --task AStock-Qwen-NightTrain
    .venv\\Scripts\\python.exe ops\\check_night.py --distill           # 蒸馏 ETA/停滞视图
    .venv\\Scripts\\python.exe ops\\check_night.py --distill --stall-minutes 60 --json

退出码：夜间复核 0 = 三项全过；1 = 有项不达标；2 = 当天没产出 run（窗口没跑或闸门拦下）。
        蒸馏视图 0 = 正常/已完成；1 = 停滞；2 = 没有可读数据（manifest/hashes 都缺）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import datetime, time as Time, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = REPO_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
DEFAULT_START = Time(2, 0)
DEFAULT_DEADLINE = Time(4, 10)

DISTILL_BATCH_SUBDIR = Path("data/reports/qwen_tuning/distill_batch")
DISTILL_LOG_SUBDIR = Path("data/logs/distill_session_last.log")
DISTILL_BATCH_DIR = REPO_ROOT / DISTILL_BATCH_SUBDIR
DISTILL_SESSION_LOG = REPO_ROOT / DISTILL_LOG_SUBDIR
# 多久没有一条新样本算停滞；窗口本身按 1h 预算跑，给两倍余量再报警，避免把
# 「老师每条约 20 秒、刚好卡在两次 progress 之间」误报成死掉。
DEFAULT_STALL_MINUTES = 90.0
# 会话切分：样本时刻断档超过 30 分钟就是另一轮窗口。实测窗口之间有 2~20 小时空档，
# 窗口内单条最长 29 秒，30 分钟既不切碎会话也不会把两晚并成一轮。
DISTILL_SESSION_GAP_MINUTES = 30.0
DISTILL_WINDOW_SECONDS = 3600.0


@dataclass
class NightReport:
    run_dir: Path
    rounds_done: int = 0
    rounds_total: int = 0
    first_round_no: int = 0
    max_rounds: int = 8
    last_activity: datetime | None = None
    deadline: datetime | None = None
    paused: bool | None = None
    report_files: int = 0
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    progress: dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures


def find_run_for_date(runs_root: Path, target: Date) -> Path | None:
    """run_YYYYMMDD_HHMM，取当天凌晨（02:00 起）产生的那一个。"""
    if not runs_root.is_dir():
        return None
    tag = target.strftime("run_%Y%m%d_")
    candidates = [p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(tag)]

    def started_in_window(path: Path) -> bool:
        """run_YYYYMMDD_HHMM 的启动时刻必须落在 02:00~04:10，白天的 run 不算夜间窗口。"""
        try:
            hhmm = path.name.rsplit("_", 1)[1]
            started = datetime.strptime(hhmm, "%H%M").time()
        except (IndexError, ValueError):
            return False
        return DEFAULT_START <= started <= DEFAULT_DEADLINE

    window_runs = [p for p in candidates if started_in_window(p)]
    if window_runs:
        return max(window_runs, key=lambda p: p.name)

    # 续跑兜底：`--resume` 会沿用旧 run 目录，目录名仍是前一天 08:48 的时间戳。
    # 只看名字会把「实际跑了 8 轮」误判成「窗口没启动」，所以要按 rounds.jsonl 里
    # 记录的开始时刻反查：本窗口内确实产出过轮次的 run 也算数。
    start_dt = datetime.combine(target, DEFAULT_START).astimezone()
    end_dt = datetime.combine(target, DEFAULT_DEADLINE).astimezone()
    resumed = [
        p for p in runs_root.iterdir()
        if p.is_dir() and any(start_dt <= ts <= end_dt for ts in _round_stamps(p))
    ]
    return max(resumed, key=lambda p: p.name) if resumed else None


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _parse_dt(value: object) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _round_rows(run_dir: Path) -> list[dict]:
    path = run_dir / "rounds.jsonl"
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _round_stamps(run_dir: Path) -> list[datetime]:
    """每轮的开始时刻（带时区）。续跑反查与窗口内计数都用它，不看原文件 mtime。"""
    out: list[datetime] = []
    for row in _round_rows(run_dir):
        ts = _parse_dt(row.get("started_at"))
        if ts is not None:
            out.append(ts)
    return out


def count_rounds(run_dir: Path) -> int:
    path = run_dir / "rounds.jsonl"
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()
               if line.strip())


def _score_value(row: dict) -> float | None:
    """兼容两种记录：新格式 ``score={"score": ...}``，老格式没有 score 字段。"""
    value = row.get("score")
    if isinstance(value, dict):
        value = value.get("score")
    if isinstance(value, bool):  # bool 是 int 子类，先排掉
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def score_progress(rows: list[dict]) -> dict[str, object]:
    """训练有没有在变好：分数分布、平台期、暴跌、晋升，全部只看有 score 的轮次。

    - ``plateau_streak``：末尾连续同分轮数（连续 N 轮分数一动不动）
    - ``collapses``：低于该轮 baseline 0.20 以上的次数（对齐 20% 熔断线）
    - ``promoted``：必须同时有 score；早期 schema-only 评估（无 score 字段）
      标过 promoted=true，但那是"换了适配器"不是"变好了"，不能混进来
    """
    scored: list[tuple[float, float | None]] = []
    last_scored_round: object = None
    for row in rows:
        value = _score_value(row)
        if value is None:
            continue
        baseline = row.get("baseline_score")
        baseline = float(baseline) if isinstance(baseline, (int, float)) else None
        scored.append((value, baseline))
        last_scored_round = row.get("round")
    empty = {"scored": 0, "unscored": len(rows), "promoted": 0, "distinct": [],
             "latest": None, "latest_round": None, "best": None,
             "plateau_streak": 0, "collapses": 0}
    if not scored:
        return empty
    values = [value for value, _ in scored]
    promoted = sum(1 for row in rows
                   if row.get("promoted") is True and _score_value(row) is not None)
    streak = 1
    for cur, prev in zip(reversed(values), reversed(values[:-1])):
        if round(cur, 4) != round(prev, 4):
            break
        streak += 1
    collapses = sum(1 for value, baseline in scored
                    if baseline is not None and value < baseline - 0.20)
    return {
        "scored": len(scored),
        "unscored": len(rows) - len(scored),
        "promoted": promoted,
        "distinct": sorted({round(value, 4) for value in values}),
        "latest": values[-1],
        "latest_round": last_scored_round,
        "best": max(values),
        "plateau_streak": streak,
        "collapses": collapses,
    }


def _progress_text(progress: dict[str, object]) -> str | None:
    if not progress.get("scored"):
        return None
    parts = [f"有分 {progress['scored']} 轮", f"最新 {float(progress['latest']):.4f}"]
    parts.append(f"平台 {progress['plateau_streak']} 轮")
    if progress.get("collapses"):
        parts.append(f"暴跌 {progress['collapses']} 次")
    parts.append(f"晋升 {progress['promoted']}")
    return "进度 " + "｜".join(parts)


def last_activity(run_dir: Path) -> datetime | None:
    stamps: list[float] = []
    for name in ("heartbeat.json", "rounds.jsonl", "control.json"):
        path = run_dir / name
        if path.is_file():
            stamps.append(path.stat().st_mtime)
    reports = run_dir / "reports"
    if reports.is_dir():
        stamps.extend(p.stat().st_mtime for p in reports.glob("*.md") if p.is_file())
    # 统一成带时区时间：deadline 也是带时区的，混着比会 TypeError
    return datetime.fromtimestamp(max(stamps)).astimezone() if stamps else None


def evaluate(
    run_dir: Path,
    max_rounds: int = 8,
    deadline: datetime | None = None,
    window_start: datetime | None = None,
) -> NightReport:
    report = NightReport(run_dir=run_dir, max_rounds=max_rounds, deadline=deadline)
    # 调用方（尤其单测）常传 naive datetime；统一成本地时区，避免 aware/naive 比较炸掉
    if deadline is not None and deadline.tzinfo is None:
        deadline = deadline.astimezone()
        report.deadline = deadline
    if window_start is not None and window_start.tzinfo is None:
        window_start = window_start.astimezone()
    rows = _round_rows(run_dir)
    report.rounds_total = len(rows)
    report.progress = score_progress(rows)
    report.last_activity = last_activity(run_dir)
    control = _read_json(run_dir / "control.json")
    report.paused = control.get("paused")

    # 续跑时同一个 rounds.jsonl 里躺着头一天的几十轮。窗口判定只算本窗口产出的轮次，
    # 否则「45 轮 > 8」会把一次健康的窗口判成轮数超限。
    # 若整份 rounds.jsonl 都没有 started_at（老数据/合成夹具），退回按全部轮次计数。
    if window_start is not None:
        stamped = [(r, _parse_dt(r.get("started_at"))) for r in rows]
        if any(ts is not None for _, ts in stamped):
            in_window = [r for r, ts in stamped if ts is not None and ts >= window_start]
        else:
            in_window = rows
    else:
        in_window = rows
    report.rounds_done = len(in_window)
    numbers = [int(r.get("round") or 0) for r in in_window]
    report.first_round_no = min(numbers) if numbers else 0

    reports_dir = run_dir / "reports"
    if reports_dir.is_dir():
        files = list(reports_dir.glob("round_*.md"))
        if report.first_round_no:
            files = [p for p in files
                     if _round_no_of(p) >= report.first_round_no]
        report.report_files = len(files)

    if report.rounds_done > max_rounds:
        report.failures.append(f"轮数超限：{report.rounds_done} > {max_rounds}")
    if report.paused is not True:
        report.failures.append(f"paused 未写回 true（当前 {report.paused!r}）")
    if deadline and report.last_activity and report.last_activity > deadline:
        report.failures.append(
            f"退出超时：最后活动 {report.last_activity:%H:%M:%S} > {deadline:%H:%M}")
    if report.rounds_done and report.report_files < report.rounds_done:
        report.failures.append(
            f"报告缺轮：{report.report_files} 份报告 / {report.rounds_done} 轮")
    # 窗口本身健康，但训练可能白烧卡：只提示，不判失败（要不要换训练策略是另一层决策）
    progress = report.progress
    scored = int(progress.get("scored") or 0)
    if scored >= 10 and int(progress.get("promoted") or 0) == 0:
        report.warnings.append(
            f"训练 {scored} 轮有分但 0 晋升（平台 {progress.get('plateau_streak')} 轮）")
    if int(progress.get("plateau_streak") or 0) >= 8:
        report.warnings.append(
            f"连续 {progress.get('plateau_streak')} 轮同分，训练可能已饱和")
    return report


def _round_no_of(path: Path) -> int:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    return int(digits) if digits else 0


def task_state(task_name: str) -> str:
    try:
        out = subprocess.run(["schtasks", "/query", "/tn", task_name, "/fo", "list"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    for line in out.stdout.splitlines():
        if line.lower().startswith("status"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def format_report(report: NightReport, task: str | None = None) -> str:
    status = "OK  " if report.ok else "FAIL"
    rounds = f"轮数 {report.rounds_done}/{report.max_rounds}"
    if report.rounds_total and report.rounds_total != report.rounds_done:
        rounds += f"（该 run 累计 {report.rounds_total}）"
    parts = [f"[{status}] {report.run_dir.name}",
             rounds,
             f"报告 {report.report_files} 份",
             f"最后活动 {report.last_activity:%Y-%m-%d %H:%M:%S}" if report.last_activity else "最后活动 -",
             f"paused={report.paused}"]
    if report.deadline:
        parts.append(f"截止 {report.deadline:%H:%M}")
    if task:
        parts.append(f"计划任务 {task}")
    progress_text = _progress_text(report.progress)
    if progress_text:
        parts.append(progress_text)
    text = "｜".join(parts)
    if report.failures:
        text += "\n  问题：" + "；".join(report.failures)
    if report.warnings:
        text += "\n  提示：" + "；".join(report.warnings)
    return text


def _aware(value: datetime | None) -> datetime | None:
    """统一带时区：manifest/台账里既有带 +08:00 的，也有不带时区的。"""
    if value is None:
        return None
    return value if value.tzinfo is not None else value.astimezone()


def _distill_hash_rows(path: Path) -> list[tuple[str, datetime | None]]:
    """``hashes.jsonl`` 的唯一 hash 与首次落盘时刻：累计条数以唯一 hash 为准。

    为什么不信 manifest.done：manifest 只在整窗收尾时写一次，窗口在跑的几个小时里
    它一直是上一次的旧数（12-07 06:35 那窗样本已到 1157，manifest 还写 1026），
    拿它当累计会把进度和速率一起看低。
    """
    rows: list[tuple[str, datetime | None]] = []
    if not path.is_file():
        return rows
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        h = rec.get("hash")
        if not isinstance(h, str) or not h or h in seen:
            continue
        seen.add(h)
        rows.append((h, _parse_dt(rec.get("at"))))
    return rows


def _progress_ts(line: str) -> datetime | None:
    """只认 ``[ts] progress N/target ...`` 这一种行：它代表**成功落盘一条**。

    收尾的 manifest 打印也有方括号前的 JSON，但 json 里的 "at" 不是这种形态，
    所以不按行首方括号硬匹配时间会误把 summary 当活动。
    """
    line = line.strip()
    if not line.startswith("[") or " progress " not in line:
        return None
    end = line.find("]")
    if end <= 1:
        return None
    return _parse_dt(line[1:end])


def distill_sessions(stamps: list[datetime],
                     gap_minutes: float = DISTILL_SESSION_GAP_MINUTES) -> list[dict]:
    """把成功样本时刻按断档切成会话（≈ 每一窗一轮），算每轮的条数与墙钟速率。"""
    times = sorted(ts for ts in (_aware(s) for s in stamps) if ts is not None)
    segments: list[list[datetime]] = []
    for ts in times:
        if segments and (ts - segments[-1][-1]).total_seconds() <= gap_minutes * 60:
            segments[-1].append(ts)
        else:
            segments.append([ts])
    out: list[dict] = []
    for seg in segments:
        added = len(seg)
        span = (seg[-1] - seg[0]).total_seconds() if added > 1 else 0.0
        out.append({
            "start": seg[0].isoformat(timespec="seconds"),
            "end": seg[-1].isoformat(timespec="seconds"),
            "added": added,
            # 单条会话没有“条间隔”，速率留 None，不让它污染加权平均
            "s_per_sample": round(span / (added - 1), 1) if added > 1 and span > 0 else None,
            "span_s": round(span, 1),
        })
    return out


def distill_state(root: Path | None = None, *, stall_minutes: float = DEFAULT_STALL_MINUTES,
                  recent_sessions: int = 3, now: datetime | None = None) -> dict:
    """蒸馏进度只读快照：累计、近 N 轮速率、ETA、是否停滞。

    纯读三份现成落盘件，不写文件、不起进程，watchdog 直接 import 调用即可。
    ``stalled`` 只在「未完成 + 有活动时刻 + 空闲超过阈值」时为 True；一条时间戳都没有
    时保守判 False 并把 ``status`` 标成 ``unknown``，不把“读不到”说成“停滞”。
    """
    now = _aware(now) or datetime.now().astimezone()
    root = Path(root) if root is not None else REPO_ROOT
    batch = root / DISTILL_BATCH_SUBDIR
    session_log = root / DISTILL_LOG_SUBDIR
    man = _read_json(batch / "manifest.json")
    target = int(man.get("target") or 0)
    rows = _distill_hash_rows(batch / "hashes.jsonl")
    done = len(rows) if rows else int(man.get("done") or 0)

    stamps = [ts for _, ts in rows if ts is not None]
    sessions = distill_sessions(stamps)[-max(int(recent_sessions), 1):]

    # 加权速率：总墙钟秒 / 总“条间隔”数，比逐轮算术平均更抗“最后一条只跑了几秒”
    span_sum = sum(s["span_s"] for s in sessions if s["s_per_sample"] is not None)
    gaps_sum = sum(s["added"] - 1 for s in sessions if s["s_per_sample"] is not None)
    rate = span_sum / gaps_sum if gaps_sum else None
    rate_source = f"近{len(sessions)}轮"
    if rate is None:
        fallback = man.get("per_sample_s")
        if isinstance(fallback, (int, float)) and fallback > 0:
            rate, rate_source = float(fallback), "manifest"

    remaining = max(target - done, 0) if target else 0
    eta_s = remaining * rate if rate else None
    # 只报加权 ETA 会挑到「历史最快那轮」：12-06 有一轮 6.8 秒/条，12-07 是 18~20 秒/条。
    # 所以同时给「最近一轮」的 ETA，让读数的人自己看见区间，而不是被一个平均数骗。
    latest = sessions[-1]["s_per_sample"] if sessions else None
    latest = float(latest) if latest else None
    eta_s_latest = remaining * latest if latest else None
    completed = bool(target) and done >= target

    last_activity = max(stamps) if stamps else None
    if session_log.is_file():
        try:
            tail_ts = None
            for line in session_log.read_text(encoding="utf-8", errors="ignore").splitlines():
                ts = _progress_ts(line)
                if ts is not None:
                    tail_ts = ts
            if tail_ts is not None and (last_activity is None or tail_ts > last_activity):
                last_activity = tail_ts
        except OSError:
            pass

    idle_minutes = (max((now - last_activity).total_seconds(), 0.0) / 60
                    if last_activity is not None else None)
    stalled = bool(
        target and not completed and idle_minutes is not None
        and idle_minutes > float(stall_minutes)
    )
    status = ("done" if completed
              else "stalled" if stalled
              else "running" if idle_minutes is not None
              else "unknown")

    return {
        "done": done,
        "target": target,
        "remaining": remaining,
        "percent": round(done / target * 100, 1) if target else None,
        "completed": completed,
        "stop_reason": man.get("stop_reason"),
        "sessions": sessions,
        "rate_s_per_sample": round(rate, 1) if rate else None,
        "rate_source": rate_source if rate else None,
        "latest_rate_s_per_sample": round(latest, 1) if latest else None,
        "eta_s": round(eta_s, 0) if eta_s is not None else None,
        "eta_s_latest": round(eta_s_latest, 0) if eta_s_latest is not None else None,
        "eta_at": ((now + timedelta(seconds=eta_s)).isoformat(timespec="seconds")
                   if eta_s is not None and status != "unknown" else None),
        "eta_windows": (int(-(-eta_s // DISTILL_WINDOW_SECONDS)) if eta_s else None),
        "eta_windows_latest": (int(-(-eta_s_latest // DISTILL_WINDOW_SECONDS))
                               if eta_s_latest else None),
        "last_activity": last_activity.isoformat(timespec="seconds") if last_activity else None,
        "idle_minutes": round(idle_minutes, 1) if idle_minutes is not None else None,
        "stall_minutes": float(stall_minutes),
        "stalled": stalled,
        "status": status,
    }


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} 小时"
    if seconds >= 60:
        return f"{seconds / 60:.0f} 分钟"
    return f"{seconds:.0f} 秒"


def format_distill(state: dict) -> str:
    """一条命令能读的蒸馏视图：累计 / 近 N 轮速率 / ETA / 是否停滞。"""
    tag = {"done": "DONE ", "stalled": "STALL", "running": "OK   "}.get(state["status"], "NONE ")
    percent = state.get("percent")
    parts = [f"[{tag}] 蒸馏 {state['done']}/{state['target']}"
             + (f"（{percent:.1f}%）" if percent is not None else "")]
    sessions = state.get("sessions") or []
    if sessions:
        added = sum(s["added"] for s in sessions)
        span = sum(s["span_s"] for s in sessions)
        head = f"近 {len(sessions)} 轮 +{added} 条 / {_fmt_duration(span)}"
        if state.get("rate_s_per_sample"):
            head += f" → {state['rate_s_per_sample']:.1f} 秒/条"
        parts.append(head)
    elif state.get("rate_s_per_sample"):
        parts.append(f"速率 {state['rate_s_per_sample']:.1f} 秒/条（{state['rate_source']}）")
    if state.get("remaining"):
        eta = state.get("eta_s")
        tail = f"余 {state['remaining']} 条"
        if eta is not None:
            tail += f" ≈ {_fmt_duration(eta)}机时（≈{state['eta_windows']} 个 1h 窗口）"
            latest_eta = state.get("eta_s_latest")
            if latest_eta and eta and abs(latest_eta - eta) / eta > 0.1:
                tail += f"；按最近一轮 ≈{_fmt_duration(latest_eta)}（{state['eta_windows_latest']} 窗）"
        parts.append(tail)
    if not state.get("completed") and state.get("stop_reason"):
        parts.append(f"上次收尾 {state['stop_reason']}")
    if state.get("idle_minutes") is not None:
        parts.append(f"最后成功 {_fmt_duration(state['idle_minutes'] * 60)}前")
    else:
        parts.append("无成功时刻")
    parts.append(f"停滞阈值 {state['stall_minutes']:.0f} 分钟")
    text = "｜".join(parts)
    if state["status"] == "stalled":
        text += (f"\n  判定：疑似停滞（{state['idle_minutes']:.0f} 分钟没有新样本 > 阈值 "
                 f"{state['stall_minutes']:.0f}）——先查 8081 老师是否还在、再查窗口进程")
    elif state["completed"]:
        text += "\n  判定：已到 target，无需续跑"
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="夜间窗口首夜复核")
    parser.add_argument("--date", type=Date.fromisoformat, default=Date.today(),
                        help="复核哪一天凌晨的窗口，默认今天")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--replay", action="store_true", help="周一周二 12 轮回放模式")
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE.strftime("%H:%M"))
    parser.add_argument("--task", help="顺带查计划任务状态，如 AStock-Qwen-NightTrain")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--distill", action="store_true",
                        help="只看蒸馏进度：累计/近 N 轮速率/ETA/是否停滞")
    parser.add_argument("--stall-minutes", type=float, default=DEFAULT_STALL_MINUTES,
                        help=f"蒸馏多少分钟没有新样本判停滞（默认 {DEFAULT_STALL_MINUTES:.0f}）")
    parser.add_argument("--distill-sessions", type=int, default=3,
                        help="速率取最近几轮会话（默认 3）")
    args = parser.parse_args(argv)

    if args.distill:
        state = distill_state(stall_minutes=args.stall_minutes,
                              recent_sessions=args.distill_sessions)
        if args.json:
            print(json.dumps(state, ensure_ascii=False, indent=2))
        else:
            print(format_distill(state))
        if state["status"] == "unknown":
            return 2
        return 1 if state["stalled"] else 0

    max_rounds = 12 if args.replay else args.max_rounds
    deadline = datetime.combine(args.date, Time.fromisoformat(args.deadline)).astimezone()
    window_start = datetime.combine(args.date, DEFAULT_START).astimezone()
    run_dir = find_run_for_date(args.runs_root, args.date)
    task = task_state(args.task) if args.task else None

    if run_dir is None:
        print(f"[NONE] {args.date} 没有夜间 run（窗口没启动、被加载闸门拦截或计划任务被禁用）")
        if task:
            print(f"  计划任务 {args.task}：{task}")
        return 2

    report = evaluate(run_dir, max_rounds=max_rounds, deadline=deadline, window_start=window_start)
    if args.json:
        print(json.dumps({
            "run": str(run_dir), "ok": report.ok, "rounds": report.rounds_done,
            "rounds_total": report.rounds_total, "first_round": report.first_round_no,
            "max_rounds": max_rounds, "reports": report.report_files,
            "paused": report.paused,
            "last_activity": report.last_activity.isoformat() if report.last_activity else None,
            "deadline": deadline.isoformat(), "failures": report.failures,
            "warnings": report.warnings,
            "progress": report.progress,
            "task_state": task,
        }, ensure_ascii=False, indent=2))
    else:
        print(format_report(report, task))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
