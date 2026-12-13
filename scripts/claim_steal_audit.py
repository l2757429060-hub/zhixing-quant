#!/usr/bin/env python
"""scripts/claim_steal_audit.py — 抢单基线复算（q-469，只读）。

2026-12-07 的现场：240 次唤起里 66 次任务号被**别的路**先 `claim` 走（27.5%），
被派的那一路紧接着 NOT_PENDING、8/8 空转烧日预算。这个脚本把那个口径固定下来，
好在「抢单防护」上线后拿同一把尺子量前后差异（目标：被抢率 < 5%）。

口径（只从 `data/logs/journal.jsonl` 复算，不猜、不补）：
- **唤起** `action=launch`：`target` 是派出去的任务号，detail 里的 `pid NNNN` 是被唤起的
  那一路 tick 的宿主 pid（record 自带的 pid 是派工器自己的）。
- **认领** `action=claim`：`actor=tick:q-XXX` 就是认领方身份；`actor=tick` / `mainagent`
  这类没自报任务号的记 unknown（不硬猜）。
- 一条 claim 的 `target` 与本路任务号不同 → **被抢**；认领方身份缺失 → unknown。
- **空转嫌疑**：某条唤起派了任务 T，但 T 这一路当天没有任何 claim/progress/done 条目。

只读：不改队列、不写 journal、不碰槽位表（`ops/.dispatcher_slots.json` 里是别人真实
在跑的 pid，连读都按普通只读处理，不写）。

用法::

    .venv\\Scripts\\python.exe scripts/claim_steal_audit.py                    # 今天
    .venv\\Scripts\\python.exe scripts/claim_steal_audit.py --day 2026-12-07
    .venv\\Scripts\\python.exe scripts/claim_steal_audit.py --day 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts/claim_steal_audit.py --day 2026-12-07 --top 12

退出码：0 正常（含「未达标」）；2 参数错误。达标与否只打印判定——这是基线尺子，
不是流水线闸门，别拿它的退出码去卡别的东西。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
TARGET_RATE = 5.0          # 目标：被抢率 < 5%

_PID_RE = re.compile(r"pid\s+(\d+)")
_BY_RE = re.compile(r"（by ([^）]+)）")


def _rows(path: Path) -> list[dict]:
    """按行读 journal；坏行/非 JSON 跳过（journal 有历史残片，不为它中断审计）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def _norm_task(raw: str) -> str:
    """tick:q-469 / tick-q469 / q-469 → q-469；空/占位返回空串。"""
    s = str(raw or "").strip()
    for prefix in ("tick:", "tick-"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s if re.fullmatch(r"q-\d+", s) else ""


def _lane_of(rec: dict) -> str:
    """认领方身份：先认 actor，再退 detail 里的 `（by ...）`，都没有就空。"""
    actor = str(rec.get("actor") or "")
    if actor.startswith("tick:"):
        task = _norm_task(actor)
        if task:
            return task
    by = _BY_RE.search(str(rec.get("detail") or ""))
    return _norm_task(by.group(1)) if by else ""


def _launch_pid(rec: dict) -> int:
    m = _PID_RE.search(str(rec.get("detail") or ""))
    return int(m.group(1)) if m else 0


def audit(day: str, rows: list[dict]) -> dict:
    """按「唤起 → 这条号的第一次认领」配对，回答「派给我的活有没有被别人拿走」。"""
    claims = [r for r in rows
              if str(r.get("action")) == "claim"
              and str(r.get("target") or "").strip()
              and str(r.get("ts") or "")[:10] == day]
    launches = [r for r in rows
                if str(r.get("action")) == "launch"
                and str(r.get("target") or "").strip()
                and str(r.get("ts") or "")[:10] == day]
    claims.sort(key=lambda r: str(r.get("ts") or ""))
    launches.sort(key=lambda r: str(r.get("ts") or ""))
    by_target: dict[str, list[dict]] = {}
    for c in claims:
        by_target.setdefault(str(c["target"]), []).append(c)

    # ── 唤起口径：每次唤起只看「它之后该号的第一条 claim」归了谁 ──────────────
    own = stolen = unknown = idle = 0
    stolen_detail: list[dict] = []
    for ln in launches:
        task = str(ln["target"])
        ts0 = str(ln.get("ts") or "")
        first = next((c for c in by_target.get(task, []) if str(c.get("ts") or "") >= ts0), None)
        if first is None:
            idle += 1          # 派了、号当天一直没人认领：空转
            continue
        lane = _lane_of(first)
        if lane == task:
            own += 1
        elif lane:
            stolen += 1
            stolen_detail.append({
                "ts": str(first.get("ts") or ""),
                "target": task,
                "by": lane,
                "launched_pid": _launch_pid(ln),
                "launch_ts": ts0,
            })
        else:
            unknown += 1

    # ── 认领口径（另一把尺：一条 claim 的认领方是不是它自己的号）────────────
    c_own = c_stolen = c_cross = c_unknown = 0
    launched_today = {str(ln["target"]) for ln in launches}
    for c in claims:
        target = str(c["target"])
        lane = _lane_of(c)
        if not lane:
            c_unknown += 1
        elif lane == target:
            c_own += 1
        elif target in launched_today:
            c_stolen += 1      # 抢了当天派给别路的号
        else:
            c_cross += 1       # 认领的目标今天没被派过（跨日遗留 / next 回落），不算抢

    n_claims, n_launch = len(claims), len(launches)
    known = own + stolen
    rate = round(stolen / known * 100, 1) if known else 0.0
    c_known = c_own + c_stolen
    c_rate = round(c_stolen / c_known * 100, 1) if c_known else 0.0
    return {
        "day": day,
        "claims": n_claims,
        "own": own,
        "stolen": stolen,
        "unknown": unknown,
        "idle_launches": idle,
        "steal_rate": rate,
        "launches": n_launch,
        "launch_tasks": len(launched_today),
        "claim_own": c_own,
        "claim_stolen": c_stolen,
        "claim_cross": c_cross,
        "claim_unknown": c_unknown,
        "claim_steal_rate": c_rate,
        "target_rate": TARGET_RATE,
        "meets_target": rate < TARGET_RATE,
        "stolen_detail": stolen_detail,
    }


def render(res: dict, journal: Path, top: int = 10) -> str:
    def pct(n: int, d: int) -> str:
        return f"{n / d * 100:.1f}%" if d else "—"

    n = res["launches"]
    lines = [
        f"抢单审计 {res['day']}（journal: {journal}）",
        f"唤起 {n} 次（去重任务 {res['launch_tasks']} 条）",
        f"被抢 {res['stolen']}/{res['own'] + res['stolen']}（知身份口径 {res['steal_rate']}%）"
        f"｜本路拿到 {res['own']}｜认领方未知 {res['unknown']}｜空转 {res['idle_launches']} 次",
        f"按全部唤起算：{res['stolen']}/{n} = {pct(res['stolen'], n)}"
        f"（这一格与「240 次唤起里 66 次」同尺）",
        f"认领口径：{res['claims']} 次｜本路 {res['claim_own']}｜抢当天派出的号 {res['claim_stolen']}"
        f"（{res['claim_steal_rate']}%）｜跨日/回落 {res['claim_cross']}｜身份未知 {res['claim_unknown']}",
    ]
    if res["stolen_detail"]:
        lines.append(f"TOP 被抢（共 {res['stolen']} 条，列前 {min(top, res['stolen'])}）：")
        for row in res["stolen_detail"][:top]:
            pid = f"派给 pid {row['launched_pid']}" if row["launched_pid"] else "唤起未记 pid"
            lines.append(f"  {row['launch_ts']} 派 {row['target']}（{pid}）"
                         f"→ {row['ts']} 被 {row['by']} 认领")
    verdict = "达标" if res["meets_target"] else "未达标"
    lines.append(f"判定：目标 <{res['target_rate']}% → {verdict}（当前 {res['steal_rate']}%）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="抢单基线复算（只读）")
    ap.add_argument("--day", default=datetime.now().strftime("%Y-%m-%d"),
                    help="统计哪一天（YYYY-MM-DD，默认今天）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL), help="journal.jsonl 路径")
    ap.add_argument("--top", type=int, default=10, help="列几条被抢明细（默认 10）")
    ap.add_argument("--json", action="store_true", help="输出机读 JSON")
    args = ap.parse_args(argv)
    try:
        datetime.strptime(args.day, "%Y-%m-%d")
    except ValueError:
        print(f"BAD_DAY {args.day}（要 YYYY-MM-DD）", file=sys.stderr)
        return 2
    journal = Path(args.journal)
    if not journal.exists():
        print(f"NO_JOURNAL {journal}", file=sys.stderr)
        return 2
    res = audit(args.day, _rows(journal))
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(render(res, journal, max(1, args.top)))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
