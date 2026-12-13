"""research/distill_progress.py — 蒸馏线 2000 条目标的进度台账（只读，q-359）

只回答四个问题：现在到了多少条、还剩多少、近 7 日跑多快、按这个速度哪天补齐。

口径（别混）：
- **done 以样本文件行数为准**（`qwen_tuning/distill_batch/samples.jsonl`），不是拿
  `distill_window_runs.jsonl` 的累计数当真理——那份日志是窗口自己报的，窗口被强杀
  或写盘失败时会虚高；文件不在就记 0 并写明「样本文件缺失」，不拿日志数字顶替。
- 速率只认 `added` 字段（每次窗口真实新增），近 7 日为窗内增量合计 / 7（固定窗口，
  不做「只除以有跑的天数」那种好看但不可比的算法：停了一周也照样按 7 天摊）。
- 预计完成日 = 今天 + ceil(剩余/日均)；日均 ≤ 0 时写「无法预计」而不是给一个日期。

只读：不写 samples/manifest/failures，不改 manifest，不触发蒸馏；除报告文件外不落盘。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RUNS_PATH = ROOT / "data" / "logs" / "distill_window_runs.jsonl"
SAMPLES_PATH = ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch" / "samples.jsonl"
REPORT_PATH = ROOT / "reports" / "distill_progress_2026.md"
TARGET = 2000


def parse_ts(text: str) -> datetime | None:
    """接受 2026-12-07T08:07:27 与带时区两种写法；解析不了返回 None（不猜）。"""
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def load_runs(path: Path) -> tuple[list[dict], int]:
    """读窗口日志；坏行只计数、不中断（日志被并发写坏不该让台账整份失败）。"""
    recs: list[dict] = []
    bad = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            bad += 1
            continue
        ts = parse_ts(rec.get("ts", ""))
        added = rec.get("added")
        if ts is None or not isinstance(added, (int, float)):
            bad += 1
            continue
        recs.append({"ts": ts, "added": int(added), "budget_s": rec.get("budget_s"),
                     "exit": rec.get("exit"), "done_after": rec.get("done_after")})
    recs.sort(key=lambda r: r["ts"])
    return recs, bad


def count_samples(path: Path) -> tuple[int, str]:
    """样本条数 = 非空行数；文件缺失返回 (0, 说明)。只读。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, "样本文件不存在（按 0 记，不拿日志数字顶替）"
    return sum(1 for line in text.splitlines() if line.strip()), ""


def compute(runs: list[dict], done: int, target: int, now: datetime,
            days: int = 7) -> dict:
    """纯函数：给定 run 列表与当前条数，算剩余、近 N 日日均、预计完成日。"""
    window_start = now - timedelta(days=days)
    recent = [r for r in runs if r["ts"] >= window_start]
    added_recent = sum(r["added"] for r in recent)
    rate = added_recent / days if days else 0.0
    remaining = max(target - done, 0)
    if remaining == 0:
        eta, eta_days = now.date(), 0
    elif rate <= 0:
        eta, eta_days = None, None
    else:
        eta_days = int(math.ceil(remaining / rate))
        eta = (now + timedelta(days=eta_days)).date()
    return {"done": done, "target": target, "remaining": remaining,
            "added_recent": added_recent, "window_days": days, "rate": rate,
            "runs_recent": len(recent), "runs_total": len(runs),
            "eta": eta, "eta_days": eta_days,
            "pct": (done / target * 100) if target else 0.0}


def render(stats: dict, runs: list[dict], bad_lines: int, sample_note: str,
           runs_path: Path, samples_path: Path, now: datetime) -> str:
    out = ["# 蒸馏线进度台账（2026 年）", "",
           f"> 生成：{now.strftime('%Y-%m-%d %H:%M')} ｜ 只读 "
           f"`{runs_path.as_posix().split('a-share-quant-selector/')[-1]}` 与 "
           f"`{samples_path.as_posix().split('a-share-quant-selector/')[-1]}`", ""]
    out.append(f"**当前 {stats['done']}/{stats['target']} 条（{stats['pct']:.1f}%），"
               f"剩余 {stats['remaining']} 条；近 {stats['window_days']} 日新增 "
               f"{stats['added_recent']} 条、日均 {stats['rate']:.1f} 条；"
               + (f"按此速度约 {stats['eta']}（{stats['eta_days']} 天）补齐**"
                  if stats["eta"] else "**日均 ≤ 0，无法预计完成日**"))
    out += ["", "## 口径", "",
            f"- done 取样本文件非空行数（{stats['done']} 条）；{sample_note or '文件存在'}",
            f"- 速率只认窗口日志的 `added`：近 {stats['window_days']} 日内 "
            f"{stats['runs_recent']} 次窗口，合计 {stats['added_recent']} 条，按固定 "
            f"{stats['window_days']} 天摊（不是为了好看去除以「有跑的天数」）",
            f"- 窗口日志共 {stats['runs_total']} 条有效记录；坏行 {bad_lines} 条（不计入速率）"]
    out += ["", "## 历史窗口", "", "| 时间 | 预算(s) | 新增 | exit | 窗口自报累计 |",
            "| --- | --- | --- | --- | --- |"]
    for r in runs[-12:]:
        out.append(f"| {r['ts'].strftime('%Y-%m-%d %H:%M')} | {r['budget_s'] or '-'} | "
                   f"{r['added']} | {r['exit']} | {r['done_after']} |")
    if not runs:
        out.append("| - | - | - | - | 无窗口记录 |")
    out += ["", "## 读法", "",
            "- 这张表只记「跑出来多少条」，不判质量；配比偏斜/内容层拒绝率见 "
            "`reports/distill_stats_2026.md`。",
            "- done 掉头向下（样本文件被清理）与日志 `done_after` 不一致时，以文件为准并复查窗口。",
            ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="蒸馏线进度台账（只读）")
    ap.add_argument("--runs", type=Path, default=RUNS_PATH)
    ap.add_argument("--samples", type=Path, default=SAMPLES_PATH)
    ap.add_argument("--target", type=int, default=TARGET)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--now", help="基准时间（默认当前），测试用：2026-12-07T12:00:00")
    ap.add_argument("--out", type=Path, default=REPORT_PATH)
    args = ap.parse_args(argv)

    now = parse_ts(args.now) if args.now else datetime.now()
    if now is None:
        print(f"--now 解析不了：{args.now}", file=sys.stderr)
        return 2
    if now.tzinfo is not None:
        now = now.replace(tzinfo=None)

    runs, bad = load_runs(args.runs)
    done, note = count_samples(args.samples)
    stats = compute(runs, done, args.target, now, args.days)
    text = render(stats, runs, bad, note, args.runs, args.samples, now)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"{stats['done']}/{stats['target']} 剩余 {stats['remaining']} 日均 {stats['rate']:.1f} "
          f"预计 {stats['eta'] or '无法预计'} → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
