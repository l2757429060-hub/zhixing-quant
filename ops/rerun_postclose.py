#!/usr/bin/env python
"""ops/rerun_postclose.py — 17:30 链没跑成时的补跑入口（q-291，默认 dry-run）。

背景：`reports/pipeline_chain_2026.md` §5.4 的补跑是一条手打命令，
谁在 21:30 前想起谁跑、跑没跑过也没人守——12-07 今晚 17:30 链大概率仍 rc=1
（线上 ps1 无 BOM，见 `reports/pipeline_gate_bom_blocker_2026.md`），补跑从「建议」变成了主路径。
本脚本把四道守卫写死在代码里，默认只打印要做什么，`--run` 才真跑。

`--check`（q-324）：把「gate 日志 / 归档 / 选股日志三处对账」固化成一条只读命令，
任意日期都能跑（历史日期不受第 1 道「只救当天」守卫限制，因为这里不写任何文件），
顺带打印同日 `--run` 会被哪道守卫拒绝、以及 `--ledger` 时的 forward ledger 断更状态。
q-122 到点后就是一条命令：先看三处对不对得上，再决定要不要补跑。

四道拒绝（任一命中就退出码 3、不打管线）：
  1 该日不是今天：补跑只救当天，历史日期禁止事后补录（口径：不得混写定时/手工归属）；
  2 该日非交易日：休市日跑管线只是空转；
  3 现在还没到 16:00：`daily_pipeline` 自己的窗口是交易日 16 点后；
  4 已经跑过/正在跑：gate 日志已记到该日「启动」，或该日已有归档/选股目录 → 再跑就是重复写入。

`--run` 时把 `{venv} python daily_pipeline.py` 的 stdout/stderr 追加到
`logs/pipeline_scheduled.log`（与 daily_pipeline.bat 同一落盘位置），并透传它的退出码。

用法::

    .venv\\Scripts\\python.exe ops/rerun_postclose.py                 # dry-run，打印命令与理由
    .venv\\Scripts\\python.exe ops/rerun_postclose.py --json          # 给机器读
    .venv\\Scripts\\python.exe ops/rerun_postclose.py --run           # 真补跑（21:30 前）
    .venv\\Scripts\\python.exe ops/rerun_postclose.py --check --date 2026-12-04 --ledger
                                                                      # 只读对账：三处 + 闸门 + ledger
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date as date_cls
from datetime import datetime, time as time_cls
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_postclose as audit  # noqa: E402  只读对账的口径唯一来源

VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PIPELINE = ROOT / "daily_pipeline.py"
SCHEDULED_LOG = ROOT / "logs" / "pipeline_scheduled.log"
WINDOW_START = time_cls(16, 0)      # 与 daily_pipeline 自身的窗口一致


def shanghai_now() -> datetime:
    try:
        from utils.trading_calendar import shanghai_now as _now

        return _now()
    except Exception:  # noqa: BLE001 — 日历坏掉也要能给结论
        return datetime.now()


def guard(day: str, *, now: datetime, gate_log: Path, data_dir: Path,
          selections_dir: Path | None = None) -> dict:
    """四道拒绝判定。只读，不执行任何东西。"""
    today = now.date().isoformat()
    if day != today:
        return {"ok": False, "code": "not_today",
                "why": f"补跑只救当天（今天 {today}），{day} 属历史日期，禁止事后补录"}

    trading = audit.is_trading_day(day)
    if trading is False:
        return {"ok": False, "code": "non_trading_day", "why": f"{day} 不是交易日，补跑只会空转"}
    if now.time() < WINDOW_START:
        return {"ok": False, "code": "before_window",
                "why": f"现在 {now:%H:%M}，daily_pipeline 的窗口是交易日 16:00 之后"}

    result = audit.audit(day, root=ROOT, gate_log=gate_log, data_dir=data_dir,
                         selections_dir=selections_dir, with_fallback=False)
    gate = result["gate_log"]
    if gate.get("started"):
        return {"ok": False, "code": "already_started",
                "why": f"gate 日志已记到 {gate['started']} 次启动（{gate.get('first_ts')}），链已跑过或在跑；"
                       "重复补跑会重复写归档",
                "gate_lines": gate["lines"]}
    if result["archive"]["count"] or result["selection"]["dirs"]:
        return {"ok": False, "code": "already_has_products",
                "why": f"该日已有归档 {result['archive']['count']} 份 / 选股目录 "
                       f"{result['selection']['dirs']} 个，不需要补跑"}
    return {"ok": True, "code": "ready",
            "why": f"{day} 是交易日、已过 16:00、gate 无启动记录、三处均无产物 → 可以补跑"}


def check(day: str, *, now: datetime, gate_log: Path, data_dir: Path,
          selections_dir: Path | None = None, with_ledger: bool = False,
          root: Path = ROOT) -> dict:
    """只读干跑：任意日期（含历史）都能跑，永不执行管线（q-324）。

    与 `guard` 的分工：guard 回答「今天这一刻能不能补跑」，只对当天有意义；
    check 回答「这一天的三处证据对不对得上」，历史日期也成立，且落盘前先看这里。
    两个结论都返回，写清楚是「对账失败」还是「被闸门拒绝」，不让两种失败混成一句 rc。
    """
    result = audit.audit(day, root=root, gate_log=gate_log, data_dir=data_dir,
                         selections_dir=selections_dir, with_fallback=False)
    gate, arch, sel = result["gate_log"], result["archive"], result["selection"]
    counts = {"gate_lines": gate["lines"], "archive": arch["count"], "selection": sel["dirs"]}
    # 三处齐全 = 每处都 ≥1 且无 error。空跑不算通过（与 audit_postclose 的口径一致）。
    payload = {
        "date": day, "at": now.isoformat(timespec="seconds"), "mode": "check",
        "counts": counts,
        "consistent": bool(result["errors"] == 0 and all(v > 0 for v in counts.values())),
        "errors": result["errors"], "warnings": result["warnings"],
        "findings": result["findings"], "audit": result,
        "rerun_guard": guard(day, now=now, gate_log=gate_log, data_dir=data_dir,
                             selections_dir=selections_dir),
    }
    if with_ledger:
        # 延迟导入：check_ledger 经 pipeline.forward_ledger 拉 pandas，普通 dry-run 不该付这个启动成本。
        from ops.check_ledger import ledger_state

        payload["ledger"] = ledger_state(root, date_cls.fromisoformat(day))
    return payload


def format_check(payload: dict) -> str:
    """一条命令的文本视图：三处表 + 一句话结论 + 闸门 + ledger。"""
    counts = payload["counts"]
    head = (f"== 三处对账 {payload['date']}（只读干跑，未执行任何管线）==")
    if payload["consistent"]:
        verdict = "三处齐全、无 error → 这天可以当成「证据完整」看"
    else:
        verdict = (f"差异 {payload['errors'] + payload['warnings']} 处"
                   f"（error {payload['errors']} / warning {payload['warnings']}），见下方 findings")
    lines = [head, "", audit.format_text(payload["audit"]), "",
             f"三处条数：gate {counts['gate_lines']} 行 / 归档 {counts['archive']} 份 / "
             f"选股目录 {counts['selection']} 个",
             f"结论：{verdict}"]
    g = payload["rerun_guard"]
    lines.append(f"补跑闸门（同日加 --run 会怎样）：{g['code']} —— {g['why']}")
    ledger = payload.get("ledger")
    if ledger:
        from ops.check_ledger import render

        lines.append(f"forward ledger：{render(ledger)}")
    return "\n".join(lines)


def command() -> list[str]:
    """补跑用的命令行（与 §5.4 等价：直跑 python 与走 ps1 闸门效果相同）。"""
    py = str(VENV_PY) if VENV_PY.is_file() else sys.executable
    return [py, str(PIPELINE)]


def run(cmd: list[str], log_path: Path = SCHEDULED_LOG) -> int:
    """执行补跑并把输出追加到 logs/pipeline_scheduled.log，返回退出码。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n=== manual rerun {shanghai_now():%Y-%m-%d %H:%M:%S} rc={proc.returncode} ===\n")
        fh.write((proc.stdout or "") + (proc.stderr or ""))
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="17:30 链补跑（默认 dry-run，四道守卫）")
    ap.add_argument("--date", default="", help="补跑日期 YYYY-MM-DD，默认今天")
    ap.add_argument("--run", action="store_true", help=f"真跑：{' '.join(['python', 'daily_pipeline.py'])}")
    ap.add_argument("--check", action="store_true",
                    help="只读对账：三处（gate/归档/选股）+ 同日闸门 + 可选 ledger，任意日期可跑")
    ap.add_argument("--ledger", action="store_true", help="配合 --check：顺带打印 forward ledger 断更状态")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--gate-log", default=str(audit.DEFAULT_GATE_LOG))
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--selections-dir", default="")
    args = ap.parse_args(argv)

    if args.check and args.run:
        print("--check 是只读对账，与 --run 互斥：先看对账，再单独跑 --run", file=sys.stderr)
        return 2
    if args.ledger and not args.check:
        print("--ledger 只在 --check 下有意义（补跑本身不判断断更）", file=sys.stderr)
        return 2

    now = shanghai_now()
    if args.date:
        try:
            day = date_cls.fromisoformat(args.date).isoformat()
        except ValueError:
            print(f"--date 非法：{args.date!r}，需要 YYYY-MM-DD", file=sys.stderr)
            return 2
    else:
        day = now.date().isoformat()

    data_dir = Path(args.data_dir) if args.data_dir else ROOT / "data"
    selections = Path(args.selections_dir) if args.selections_dir else None

    if args.check:
        payload = check(day, now=now, gate_log=Path(args.gate_log), data_dir=data_dir,
                        selections_dir=selections, with_ledger=args.ledger)
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else format_check(payload))
        return 1 if payload["errors"] else 0

    verdict = guard(day, now=now, gate_log=Path(args.gate_log), data_dir=data_dir,
                    selections_dir=selections)
    cmd = command()
    rc = 0
    if verdict["ok"] and args.run:
        rc = run(cmd)
    payload = {"date": day, "at": now.isoformat(timespec="seconds"), "guard": verdict,
               "command": cmd, "ran": bool(verdict["ok"] and args.run), "rc": rc,
               "log": str(SCHEDULED_LOG)}

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"[{now:%Y-%m-%d %H:%M:%S}] {day} → {verdict['code']}：{verdict['why']}")
        print(f"命令：{' '.join(cmd)}")
        if verdict["ok"] and not args.run:
            print("当前是 dry-run（没执行）。要在 21:30 前真补跑，加 --run。")
        elif verdict["ok"] and args.run:
            print(f"已执行，退出码 {rc}；输出追加到 {SCHEDULED_LOG}")
        else:
            print("拒绝执行（退出码 3）。")
    if not verdict["ok"]:
        return 3
    return 0 if (not args.run or rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
