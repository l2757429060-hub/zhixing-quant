#!/usr/bin/env python3
"""scripts/forward_chain_incident_line.py — 把 22:35 验收判 FAIL 的那一条落进 incidents 的模板行。

为什么单独一个脚本：`scripts/check_forward_chain.py` 只会打印 `FAIL 2026-12-07：record_rc=3…`，
要做到 incidents 里能直接抄，还得人把 rc / reason / forward / 归档在位这四样凑成一段——
手凑就会漏字段、会把 reason 抄成结论、会把「归档在位=否」写成「归档缺失」。
这个脚本只做一件事：读状态行，FAIL 就吐**一整行**（含六段），其它三态各给一句明确的话。

三态与退出码（FAIL 才是「有活要干」，其它都不是模板行）：

    FAIL    (rc=0)  打印一行，可直接追加到 reports/incidents.md 末尾；不写文件
    PENDING (rc=2)  还没到验收时点（或状态行说 PENDING）：一句话，不出行
    PASS    (rc=3)  当日验收已过：一句话，不出行（没有事故就没有事故行）
    MISSING (rc=4)  状态文件里没有当日行 / JSON 读不出 / state 值不认识：一句话，不出行

rc≠0 是刻意的：PASS/PENDING/缺行三种情况都「不该往 incidents 里写」，
把它们也返回 0 会让上游 `x && 抄进 incidents` 的流水线闭眼写进一行假事故。

只读：不写 `ops/.forward_chain_state.json`、不写 `reports/incidents.md`、不写任何文件。
`--state-file` / `--date` 只为测试注入。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_chain_incident_line.py
    .venv\\Scripts\\python.exe scripts\\forward_chain_incident_line.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\forward_chain_incident_line.py --date 2026-12-07 >> reports/incidents.md  # 人确认后自己追加
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date as _date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = "ops/.forward_chain_state.json"

RC_FAIL_LINE = 0
RC_PENDING = 2
RC_PASS = 3
RC_MISSING = 4

PIVOT_TEXT = "22:35"
UNKNOWN = "（状态行没写）"


def _one_line(value: object) -> str:
    """把任意字段压成一行：incidents 是「一行一条」，reason 里换行/竖线会把六段冲散。"""
    if value is None:
        return UNKNOWN
    text = " ".join(str(value).split())
    if not text:
        return UNKNOWN
    return text.replace("｜", "/")


def _stamp(row: dict, fallback: str) -> str:
    """时间列 `YYYY-MM-DD HH:MM`：优先验收时的 at/checked_at，取不出就用 fallback。"""
    for key in ("at", "checked_at"):
        raw = str(row.get(key) or "").strip()
        if len(raw) >= 16 and raw[4] == "-" and raw[10] in "T ":
            return f"{raw[:10]} {raw[11:16]}"
    return fallback


def _yes_no(flag: object) -> str:
    if flag is True:
        return "是"
    if flag is False:
        return "否"
    return "未知"


def render_fail_row(row: dict, day: str, fallback_stamp: str) -> str:
    """FAIL 行：照 reports/incidents.md 的六段模板，写满就能直接追加。"""
    reason = _one_line(row.get("reason"))
    rcs = row.get("rcs") if isinstance(row.get("rcs"), dict) else {}
    rc_txt = f"rc={row.get('rc')}"
    if rcs:
        rc_txt += "（" + "/".join(f"{k}={rcs[k]}" for k in sorted(rcs)) + "）"
    stamp = _stamp(row, fallback_stamp)
    return (
        f"- {stamp}｜{PIVOT_TEXT} 验收 FAIL"
        + f"｜{rc_txt}；reason={reason}；当日 forward={_one_line(row.get('forward'))}"
        + f"；归档在位={_yes_no(row.get('archive'))}"
        + f"｜处理动作=重跑 check_forward_chain（scripts/check_forward_chain.py"
        + f" --date {day} --record）；死因={reason}"
        + "｜是否已回滚=不适用（只读判定，未写台账）"
        + f"｜后续待办=按死因修复后重跑 check_forward_chain --date {day} --record"
    )


def build(payload: str | None, day: str, fallback_stamp: str) -> tuple[int, str]:
    """纯函数：给状态文件的原文和日期，返回 (rc, 一行文本)。不碰磁盘。"""
    try:
        data = json.loads(payload) if payload is not None else None
    except ValueError:
        return RC_MISSING, f"MISSING {day}：{STATE_FILE} 不是合法 JSON，读不出当日行；先修状态文件或重跑验收。"
    if not isinstance(data, dict):
        return RC_MISSING, f"MISSING {day}：{STATE_FILE} 里没有当日行（22:35 验收还没跑），先跑 check_forward_chain --record 再来取模板。"

    row = data.get(day)
    if not isinstance(row, dict):
        return RC_MISSING, (
            f"MISSING {day}：{STATE_FILE} 里没有 {day} 这一行（22:35 验收还没跑），"
            f"先跑 scripts/check_forward_chain.py --date {day} --record 再来取模板。"
        )

    state = str(row.get("state") or "").strip().upper()
    if state == "FAIL":
        return RC_FAIL_LINE, render_fail_row(row, day, fallback_stamp)
    if state == "PENDING":
        return RC_PENDING, (
            f"PENDING {day}：未到 {PIVOT_TEXT} 验收时点（reason={_one_line(row.get('reason'))}），"
            "不出 incidents 行、也不该记账。"
        )
    if state == "PASS":
        return RC_PASS, (
            f"PASS {day}：当日验收已通过（reason={_one_line(row.get('reason'))}），没有事故，不出 incidents 行。"
        )
    return RC_MISSING, (
        f"MISSING {day}：state={state or '空'} 既不是 PASS/FAIL/PENDING，按缺证据处理，不出模板行；"
        "先确认是哪一步写坏了这一行。"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FAIL 验收 → incidents 模板行（只读，只打印）")
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认本机今天")
    ap.add_argument("--state-file", default=STATE_FILE, help="验收状态文件（相对仓库根）")
    ap.add_argument("--now", default=None, help="注入当前时间（YYYY-MM-DD[THH:MM]），只影响时间列兜底")
    args = ap.parse_args(argv)

    day = args.date or (args.now[:10] if args.now else _date.today().isoformat())
    fallback_stamp = day
    if args.now and "T" in args.now and len(args.now) >= 16:
        fallback_stamp = f"{args.now[:10]} {args.now[11:16]}"

    path = ROOT / args.state_file
    try:
        payload = path.read_text(encoding="utf-8-sig")
    except OSError:
        payload = None

    rc, text = build(payload, day, fallback_stamp)
    print(text, file=sys.stdout)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
