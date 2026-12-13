"""scripts/forward_audit_wire_retry.py — q-681：22:35 之后补一次 forward_e2e_audit --wire。

为什么需要这个脚本
------------------
`forward_e2e_audit.py --wire` 的 MISSING 分支判据是「已过 22:35、当日仍无 eligible 记录」，
但调度链上唯一一次调用是 22:30 链收尾（`forward_ledger_daily_run.bat` 的 FORWARD_AUDIT 段），
复跑实测 `[周一 2026/12/07 22:30:32] FORWARD_AUDIT audit_rc=3` 的结论仍是
「未到 22:35 验收时点，PENDING 不写 alert/health」——**过点这件事永远没人再问一次**，
于是 `data/logs/system_health.json` 的 `forward_audit` 段恒为 null、`data/alerts` 里
从不出现 MISSING 行（证据断档被静默）。

本脚本就是那「再问一次」：22:35 之后、当日仍无 eligible 记录时，幂等调一次审计；
其余情形一律 rc=0 不动作。审计自己不重复写 alert（MISSING 行按 trade_date 去重），
本脚本再用 `data/logs/.forward_audit_wire_retry.json` 记下「这个交易日已经问过」，
连 health 段都不再重写一遍。

用法
----
    python scripts/forward_audit_wire_retry.py --data-dir data --json

接链：`ops/watchdog.py::forward_audit_wire_retry_safe` 每 5 分钟巡一次，窗口/交易日/
幂等三重门先挡掉绝大部分调用，只在当日 22:35 后真跑一次。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 直接 `python scripts/...` 跑时 sys.path[0] 是 scripts/

SHANGHAI = timezone(timedelta(hours=8))
PY = Path(sys.executable)

AUDIT_SCRIPT = ROOT / "scripts" / "forward_e2e_audit.py"
DEFAULT_STATE = ROOT / "data" / "logs" / ".forward_audit_wire_retry.json"
DEFAULT_ALERTS = ROOT / "data" / "alerts"
DEFAULT_HEALTH = ROOT / "data" / "logs" / "system_health.json"
ACCEPT_BY = time(22, 35)          # 与 forward_e2e_audit.py 的 ACCEPT_BY 同口径


def ledger_path(data_dir: Path) -> Path:
    return Path(data_dir) / "reports" / "forward_ledger" / "daily_snapshots.json"


def local_clock(dt: datetime | None = None) -> datetime:
    """统一折到 +08:00：naive 时间按本机即 +08:00 处理（与 22:30 链同口径）。"""
    when = dt or datetime.now().astimezone()
    if when.tzinfo is None:
        return when.replace(tzinfo=SHANGHAI)
    return when.astimezone(SHANGHAI)


def parse_hhmm(value: str) -> time | None:
    try:
        parts = str(value).split(":")
        if len(parts) != 2:
            return None
        hh, mm = int(parts[0]), int(parts[1])
    except (TypeError, ValueError):
        return None
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return time(hh, mm)


def is_trading_day(day: str) -> bool:
    """与 ops/watchdog._trading_day_local 同口径：真实日历优先，取不到退回周末启发式。"""
    try:
        from utils.trading_calendar import is_trading_day as _cal

        return bool(_cal(day))
    except Exception:  # noqa: BLE001 — 日历坏掉不许把巡检拖崩
        try:
            return date.fromisoformat(day).weekday() < 5
        except ValueError:
            return False


def eligible_today(day: str, data_dir: Path) -> tuple[bool | None, str]:
    """当日台账里有没有真实前瞻记录（口径唯一来源 pipeline.forward_ledger.forward_eligible）。

    返回 (有没有, 说明)。`None` 表示判不了（stdlib 环境缺 pandas）——判不了就不动手，
    免得把「不知道」写成 MISSING。
    """
    try:
        from pipeline.forward_ledger import forward_eligible
    except Exception as exc:  # noqa: BLE001 — 缺依赖时宁可不动
        return None, f"forward_eligible 不可用（{type(exc).__name__}: {exc}）"
    path = ledger_path(data_dir)
    if not path.exists():
        return False, f"台账不存在：{path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return None, f"台账读不出（{type(exc).__name__}: {exc}）"
    rows = [r for r in (payload.get("records") or []) if str(r.get("trade_date")) == day]
    for row in rows:
        try:
            if forward_eligible(row):
                return True, f"当日 {len(rows)} 条记录中有 eligible"
        except Exception:  # noqa: BLE001 — 单行坏掉不改变结论方向
            continue
    return False, f"当日 {len(rows)} 条记录均不满足 forward_eligible"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _default_runner(cmd: list[str], timeout: int = 180) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, f"{type(exc).__name__}: {exc}"
    return int(getattr(proc, "returncode", -1)), ((proc.stdout or "") + (proc.stderr or "")).strip()


def _last_json_object(text: str) -> dict | None:
    """从输出里取最后一个 JSON 对象：审计可能是单行，也可能被 indent 成多行。

    只从「行首就是 `{`」的位置起解（顶层对象在缩进 0 处，嵌套对象带缩进不会误命中），
    从后往前试，前面的提示行一律跳过。
    """
    text = text or ""
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"(?m)^\{", text))):
        try:
            payload, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def retry(*, at: datetime | None = None, data_dir: Path | None = None,
          state_path: Path | None = None, alerts_dir: Path | None = None,
          health_path: Path | None = None, audit_state_path: Path | None = None,
          accept_by: time = ACCEPT_BY, runner=None, dry_run: bool = False) -> dict:
    """窗口 → 交易日 → 幂等 → 当日无 eligible → 真跑一次审计；任何跳过都 rc=0。

    `runner(cmd) -> (rc, 输出)` 可注入；返回值里 `forward_audit` 是本次跑完后
    health 里的三态段（给 watchdog 原样带进快照用，否则 5 分钟后的快照会把它抹回 null）。
    """
    when = local_clock(at)
    day = when.date().isoformat()
    data_dir = Path(data_dir) if data_dir else ROOT / "data"
    state_path = Path(state_path) if state_path else DEFAULT_STATE
    alerts_dir = Path(alerts_dir) if alerts_dir else DEFAULT_ALERTS
    health_path = Path(health_path) if health_path else DEFAULT_HEALTH
    base = {"at": when.isoformat(timespec="seconds"), "trade_date": day}

    if when.timetz().replace(tzinfo=None, microsecond=0) < accept_by:
        return {**base, "status": "skip", "reason": "before_accept_by",
                "detail": f"未到 {accept_by.strftime('%H:%M')} 验收时点，MISSING 还判不出来"}

    state = _read_json(state_path)
    if str(state.get("date")) == day and int(state.get("attempts") or 0) >= 1:
        return {**base, "status": "skip", "reason": "already_attempted",
                "detail": f"{day} 已补问过（rc={state.get('rc')}，{state.get('at')}）"}

    if not is_trading_day(day):
        return {**base, "status": "skip", "reason": "non_trading_day",
                "detail": f"{day} 不是交易日，无当日快照属预期，不写 MISSING"}

    has, why = eligible_today(day, data_dir)
    if has is None:
        return {**base, "status": "skip", "reason": "eligibility_unavailable", "detail": why}
    if has:
        return {**base, "status": "skip", "reason": "record_exists", "detail": why}

    cmd = [str(PY), str(AUDIT_SCRIPT), "--data-dir", str(data_dir), "--date", day, "--wire",
           "--alerts-dir", str(alerts_dir), "--health-file", str(health_path),
           "--accept-by", accept_by.strftime("%H:%M"), "--json"]
    if audit_state_path is not None:
        cmd += ["--state-file", str(audit_state_path)]
    if dry_run:
        return {**base, "status": "dry_run", "reason": "would_run", "cmd": " ".join(cmd),
                "detail": why}

    rc, out = (runner or _default_runner)(cmd)
    audit = _last_json_object(out) or {}
    wire = audit.get("wire") or {}
    section = _read_json(health_path).get("forward_audit")
    _write_json(state_path, {"date": day, "attempts": 1,
                             "at": when.isoformat(timespec="seconds"), "rc": rc,
                             "action": wire.get("action"),
                             "missing": bool(audit.get("missing")),
                             "forward_audit": section})
    # rc 0(PASS)/1(FAIL)/3(PENDING→过点即 MISSING) 都算「问到了答案」，只有起不来/参数坏才算失败。
    status = "retried" if rc in (0, 1, 3) else "retry_failed"
    return {**base, "status": status, "audit_rc": rc, "action": wire.get("action"),
            "missing": bool(audit.get("missing")), "alert": wire.get("alert"),
            "verdict": audit.get("verdict"), "why": (audit.get("reason") or out)[-300:],
            "cmd": " ".join(cmd), "forward_audit": section}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="22:35 后补一次 forward_e2e_audit --wire（幂等）")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--now", default=None, help="注入当前时间（ISO8601；省略取本机）")
    ap.add_argument("--state-file", default=str(DEFAULT_STATE), help="本脚本幂等状态（每天一次）")
    ap.add_argument("--audit-state-file", default=None, help="透传给 forward_e2e_audit --state-file")
    ap.add_argument("--alerts-dir", default=str(DEFAULT_ALERTS))
    ap.add_argument("--health-file", default=str(DEFAULT_HEALTH))
    ap.add_argument("--accept-by", default=ACCEPT_BY.strftime("%H:%M"))
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令，不落盘")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    accept_by = parse_hhmm(args.accept_by)
    if accept_by is None:
        print(f"参数错误：--accept-by={args.accept_by!r} 不是 HH:MM（例 22:35）")
        return 2
    when = None
    if args.now:
        try:
            when = datetime.fromisoformat(args.now)
        except ValueError:
            print(f"参数错误：--now={args.now!r} 不是 ISO8601")
            return 2

    result = retry(at=when, data_dir=Path(args.data_dir), state_path=Path(args.state_file),
                   alerts_dir=Path(args.alerts_dir), health_path=Path(args.health_file),
                   audit_state_path=Path(args.audit_state_file) if args.audit_state_file else None,
                   accept_by=accept_by, dry_run=args.dry_run)
    if args.json:
        # 单行输出：watchdog 的 _last_json_line 按行取，多行 indent 会读不到。
        print(json.dumps(result, ensure_ascii=False))
    else:
        line = f"{result['status']} {result.get('trade_date')}：{result.get('reason') or result.get('action')}"
        if result.get("detail"):
            line += f"（{result['detail']}）"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
