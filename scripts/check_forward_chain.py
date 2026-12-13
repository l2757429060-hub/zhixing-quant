#!/usr/bin/env python3
"""scripts/check_forward_chain.py — 22:35 快照验收：一次判完三件事。

为什么单独做成脚本：12-07 22:30 是首条 A 级证据（真实前瞻快照）的开张时点，
`reports/forward_chain_2026.md` §7 把验收写成了「看日志 END 行 / 看归档 / 看 forward 计数」
三行手工命令——手工就会漏、就会忘，而且没人能证明那晚到底查没查过。

三态与退出码：

    PASS  (rc=0)  当日 END 行 record_rc=0、当日归档在位、且台账里有当日的 forward 记录
    FAIL  (rc=1)  当日 END 行 record_rc≠0（门禁 3 / 校验 2）、当日没有 END 行、
                  rc=0 但当日归档不在位、或 rc=0 但当日 forward 仍是 0
    PENDING(rc=2) 还没到验收时点（默认 22:35，快照 22:30 起跑、留 5 分钟）

「当日」三个字都不能省：拿昨天的 forward 条数给今天盖章（跨日借证据），和拿补录
冒充前瞻是同一类自欺。

只读：本脚本默认不写台账、不写日志、不触发任何落盘。`--now` 只为测试注入。

`--record` 是 q-128 加的唯一写盘口：把 PASS/FAIL 判定记进 `ops/.forward_chain_state.json`
（本机运行时状态，不入库），供 `ops/refill.py` 的探测器判断「今天这一步有没有人真的查过」。
PENDING 拒绝记账——22:35 前的预检一旦落键，当天的验收任务就再也不会被补出来。

用法::

    .venv\\Scripts\\python.exe scripts\\check_forward_chain.py
    .venv\\Scripts\\python.exe scripts\\check_forward_chain.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\check_forward_chain.py --json
    .venv\\Scripts\\python.exe scripts\\check_forward_chain.py --record   # 验收后记账
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 口径唯一来源

STATE_FILE = "ops/.forward_chain_state.json"
PIVOT = time(22, 35)
START = time(22, 30)
END_RE = re.compile(r"\[[^\]]*?(\d{4})/(\d{2})/(\d{2})[^\]]*\]\s*END\s+(.*)$")
RC_RE = re.compile(r"(record|verify|score|picks|paper)_rc=(\d+)")


def last_end(log_path: Path, date: str) -> dict[str, int] | None:
    """当日最后一条 END 行里的五个 rc；没有就 None（不是「全 0」）。"""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    want = date.replace("-", "/")
    for line in reversed(text.splitlines()):
        match = END_RE.search(line)
        if not match:
            continue
        got = f"{match.group(1)}/{match.group(2)}/{match.group(3)}"
        if got != want:
            continue
        rcs = {name: int(rc) for name, rc in RC_RE.findall(match.group(4))}
        return rcs
    return None


def archive_exists(selections_dir: Path, date: str) -> bool:
    try:
        return any(p.is_dir() and p.name.startswith(f"{date}_") for p in selections_dir.iterdir())
    except OSError:
        return False


def forward_count(ledger_path: Path, date: str) -> tuple[int, int]:
    """(当日, 全台账) 的 forward 条数；台账读不出按 (0, 0)（判 FAIL 而不是崩）。

    当日数必须按 ``trade_date`` 卡：只看总数会在「昨天已有一条 forward、今天
    rc=0 但写成了 backfill/隔天补跑」时判 PASS——那正是本条脚本要防的自欺。
    """
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, 0
    records = [r for r in (data.get("records") or []) if isinstance(r, dict)]
    try:
        eligible = [r for r in records if forward_eligible(r)]
    except Exception:  # noqa: BLE001 —— 口径函数抛错也不能把验收带崩
        return 0, 0
    today = sum(1 for r in eligible if str(r.get("trade_date") or "")[:10] == date)
    return today, len(eligible)


def judge(date: str, now: datetime, log_path: Path, selections_dir: Path,
          ledger_path: Path, pivot: time = PIVOT) -> dict:
    archive = archive_exists(selections_dir, date)
    forward, forward_total = forward_count(ledger_path, date)
    rcs = last_end(log_path, date)
    facts = {"date": date, "check_at": now.isoformat(timespec="seconds"),
             "archive": archive, "forward": forward, "forward_total": forward_total,
             "rcs": rcs}

    if now.date() == datetime.fromisoformat(date).date() and now.time() < pivot:
        return {**facts, "state": "PENDING", "rc": 2,
                "reason": f"未到验收时点 {pivot.strftime('%H:%M')}（{START.strftime('%H:%M')} 起跑，留 5 分钟）"}
    if rcs is None:
        return {**facts, "state": "FAIL", "rc": 1,
                "reason": "当日没有 END 行：22:30 那条没跑，或日志被截断"}
    if rcs.get("record", 1) != 0:
        return {**facts, "state": "FAIL", "rc": 1,
                "reason": f"record_rc={rcs.get('record')}（3=门禁拦下：当日归档缺失/零预测；2=verify 失败）"}
    if not archive:
        return {**facts, "state": "FAIL", "rc": 1,
                "reason": f"当日归档 data/reports/selections/{date}_* 不存在："
                          "record_rc=0 却找不到源归档，快照无从复核（别把它当 A 级证据）"}
    if forward < 1:
        return {**facts, "state": "FAIL", "rc": 1,
                "reason": f"record_rc=0 但当日没有 forward 记录（全台账 forward={forward_total}）："
                          "写了补录或隔天补跑（predicted_at 晚于 trade_date），不算 A 级证据"}
    return {**facts, "state": "PASS", "rc": 0,
            "reason": f"record_rc=0 且当日 forward={forward}（全台账 {forward_total}）；源归档 {date}_* 在位"}


def record(result: dict, state_path: Path) -> None:
    """把 PASS/FAIL 判定记进本机状态；PENDING 拒绝记账（会把当天验收吃掉）。

    落盘口径与 `ops/queue.py` 的 `load_forward_state` 一致：**顶层就是 {日期: 行}**，
    没有 version/records 包一层——`ops/refill.py` 的探测器按 `\"YYYY-MM-DD\" in data` 判，
    包一层就会被它当成"没记过"，同一晚反复补任务。
    先写 .tmp 再 os.replace：探测器读到半截 JSON 会误判成"没记过"。
    """
    if result.get("state") == "PENDING":
        raise ValueError("PENDING 不记账：未到 22:35 的预检不能替当天验收签字")
    try:
        data = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[str(result["date"])] = {
        "state": result["state"],
        "rc": result["rc"],
        "reason": result["reason"],
        "archive": result["archive"],
        "forward": result["forward"],
        "forward_total": result["forward_total"],
        "rcs": result["rcs"],
        "at": result["check_at"],
        "checked_at": result["check_at"],
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, state_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="22:35 forward 快照验收（只读）")
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认最近已收盘交易日")
    ap.add_argument("--log", default="data/logs/forward_ledger_daily.log", help="22:30 链路的日志")
    ap.add_argument("--selections", default="data/reports/selections", help="当日选股归档目录")
    ap.add_argument("--ledger", default="data/reports/forward_ledger/daily_snapshots.json",
                    help="forward 台账（只读）")
    ap.add_argument("--now", default=None, help="注入当前时间（测试用，ISO 格式）")
    ap.add_argument("--record", action="store_true",
                    help=f"把 PASS/FAIL 判定记进 {STATE_FILE}（PENDING 不记）")
    ap.add_argument("--state-file", default=STATE_FILE, help="记账文件（相对仓库根）")
    ap.add_argument("--json", action="store_true", help="输出结构化结果")
    args = ap.parse_args(argv)

    if args.date:
        date = args.date
    else:
        from utils.trading_calendar import latest_completed_trading_day
        date = latest_completed_trading_day().isoformat()
    now = datetime.fromisoformat(args.now) if args.now else datetime.now()

    result = judge(date, now, ROOT / args.log, ROOT / args.selections, ROOT / args.ledger)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"{result['state']} {date}：{result['reason']}")
        print(f"  归档存在={result['archive']}｜当日 forward={result['forward']}"
              f"｜全台账 forward={result['forward_total']}｜rcs={result['rcs']}")
    if args.record:
        state_path = ROOT / args.state_file
        try:
            record(result, state_path)
        except ValueError as exc:
            print(f"NOT RECORDED {date}：{exc}", file=sys.stderr)
            return 2
        print(f"已记账 {date} → {args.state_file}（{result['state']}）")
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
