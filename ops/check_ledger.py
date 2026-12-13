"""ops/check_ledger.py — forward ledger 断更检查器

为什么单独一个检查器：AUTONOMY §6 把「forward ledger 断更超 2 个交易日」列为必须叫醒
用户的告警，但仓库里此前没有任何代码在算这件事——主指标靠时间回答，断更就等于主指标
停摆，这是最该被自动盯住的一件事。

判定口径（只有三条，宁可漏报也不误报）：
    文件缺失 / 无记录        → red（证据链断了）
    距最新 trade_date > 2 个交易日 → red（AUTONOMY §6 阈值）
    其余                      → ok（backfill=1 的补录也算有记录，但会单独标出来）

「有记录」不等于「有真实前瞻」：predicted_at 的日期必须 ≤ trade_date 才算真实前瞻
（当日收盘后落盘是前瞻，隔天补跑就是事后补录）。GOAL.md 的 A 级证据只认这一组，
所以这里单独数 forward_records，backfill 标记错了也无法蒙混过去。

工作日只按周一至周五粗算，忽略法定节假日：宁可晚报一天，不要因为调休错报断更。

用法：
    python ops/check_ledger.py                 # 文本，红的退出码 1
    python ops/check_ledger.py --json          # 机器可读
    python ops/check_ledger.py --write-health  # 顺带把 ledger 段并入 system_health.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
SNAP = "data/reports/forward_ledger/daily_snapshots.json"
HEALTH = "data/logs/system_health.json"
MAX_GAP_DAYS = 2

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# 以脚本方式运行时 sys.path[0] 是 ops/ 本身，`import queue` 会被 ops/queue.py 顶掉，
# 连锁把 pipeline（进程池）的导入弄崩；先把 ops/ 从搜索路径里摘掉，再导入口径。
_script_dir = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path
               if not (p and os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(_script_dir)))]

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 口径唯一来源


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def business_days_between(d0: date, d1: date) -> int:
    """d0 之后到 d1（含）的工作日数；周末不算。"""
    n, cur = 0, d0
    while cur < d1:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            n += 1
    return n


def is_forward(record: dict[str, Any]) -> bool:
    """真实前瞻 = 预测生成日不晚于信号日（口径唯一在 ``forward_eligible``）。

    当日 22:30 收盘后落盘 trade_date=当日 → 前瞻（次日开盘才成交）；
    隔天甚至隔周补跑同一个 trade_date → predicted_at 日期更大 → 事后补录。
    时间戳缺失或不可解析时按「不是前瞻」处理：证据链宁可低估，不能高估。
    """
    return forward_eligible(record)


def ledger_state(root: Path = ROOT, today: date | None = None) -> dict[str, Any]:
    today = today or date.today()
    data = _read_json(root / SNAP)
    base = {"checked_at": datetime.now().isoformat(timespec="seconds"),
            "today": today.isoformat(), "source": SNAP, "max_gap_days": MAX_GAP_DAYS}
    if data is None:
        return {**base, "status": "missing", "red": True, "records": 0, "days_since": None,
                "forward_records": 0, "posthoc_records": 0, "forward_ready": False,
                "note": "快照文件缺失或不可解析：主指标证据链断了"}
    recs = data.get("records") or []
    if not recs:
        return {**base, "status": "empty", "red": True, "records": 0, "days_since": None,
                "forward_records": 0, "posthoc_records": 0, "forward_ready": False,
                "note": "快照存在但没有记录：22:30 那条链路可能从未成功落盘"}
    latest = max(recs, key=lambda r: (str(r.get("trade_date") or ""), str(r.get("predicted_at") or "")))
    td = latest.get("trade_date")
    try:
        days = business_days_between(date.fromisoformat(td), today)
    except (TypeError, ValueError):
        days = None
    pred = str(latest.get("predicted_at") or "")
    ins = latest.get("input_summary") or {}
    preds = latest.get("predictions") or {}
    stale = days is None or days > MAX_GAP_DAYS
    forward = [r for r in recs if is_forward(r)]
    latest_forward = max((str(r.get("trade_date") or "") for r in forward), default=None)
    note = (f"距最新信号日 {days} 个工作日，超过 {MAX_GAP_DAYS} 天阈值" if stale
            else "在阈值内")
    if not forward:
        note += "；真实前瞻 0 条：最新记录的 predicted_at 晚于 trade_date，属事后补录，不计入 A 级证据"
    return {
        **base,
        "status": "stale" if stale else "ok",
        "red": bool(stale),
        "records": len(recs),
        "backfill1": sum(1 for r in recs if r.get("backfill") == 1),
        "backfill_mislabelled": sum(1 for r in recs if r.get("backfill") == 0 and not is_forward(r)),
        "forward_records": len(forward),
        "posthoc_records": len(recs) - len(forward),
        "forward_ready": bool(forward),
        "latest_forward_trade_date": latest_forward,
        "latest_trade_date": td,
        "latest_predicted_at": pred or None,
        "backfill": latest.get("backfill"),
        "valid_candidates": ins.get("valid_candidates"),
        "picks": preds.get("consensus_count"),
        "days_since": days,
        "predicted_after": bool(td and pred[:10] > td),
        "note": note,
    }


def merge_health(root: Path, section: dict[str, Any]) -> Path:
    """把 ledger 段并进 system_health.json；只改 ledger 键，其余字段原样保留。"""
    path = root / HEALTH
    payload = _read_json(path) or {}
    payload["ledger"] = section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def render(state: dict[str, Any]) -> str:
    if state["status"] in ("missing", "empty"):
        return f"forward ledger {state['status'].upper()}｜{state['note']}"
    return (f"forward ledger 最新 {state['latest_trade_date']}｜backfill={state['backfill']}"
            f"｜真实前瞻={state['forward_records']}/{state['records']}"
            f"｜valid_candidates={state['valid_candidates']}｜picks={state['picks']}"
            f"｜距今 {state['days_since']} 个交易日｜{state['note']}"
            f"｜{'RED' if state['red'] else 'OK'}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward ledger 断更检查")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--today", default=None, help="基准日 YYYY-MM-DD，默认今天")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-health", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.root)
    state = ledger_state(root, date.fromisoformat(args.today) if args.today else date.today())
    if args.write_health:
        merge_health(root, state)
    print(json.dumps(state, ensure_ascii=False, indent=2) if args.json else render(state))
    return 1 if state["red"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
