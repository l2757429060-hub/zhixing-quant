#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""scripts/forward_runbook_timeout_probe.py — runbook 超时预算实测（q-703）

夜班 runbook（``scripts/forward_first_snapshot_runbook.py``）里 ``--timeout`` 默认 300s，
但没人量过三个子校验器实际要多久：设太大，真卡住时要干等 15 分钟；设太小，一次抖动就把
证据链打成 NOT_READY。本探针只做一件事——**把每器真实耗时量出来，给一个带余量的建议值**。

- 复用 runbook 的 ``STEPS`` 与 ``run_step``（不复制器清单，避免两份口径漂移）；
- 每器连跑 ``--runs`` 次（默认 3），逐次记 wall time，按器给 p50/p90；
- 建议值口径：``ceil(max(p90×safety, floor))`` 取整到 30s，且与现默认比较给余量倍率；
- 只读：除 ``--out`` 外不写任何文件，不碰队列，不改默认 300s。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_runbook_timeout_probe.py --date 2026-12-04 --runs 3
    .venv\\Scripts\\python.exe scripts\\forward_runbook_timeout_probe.py --date 2026-12-04 --json --out data/probe/x.json

退出码：0 量完了；2 参数/无步骤；3 至少一器报 NOT_READY（计时照给，说明夹具当时判不了）。
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess  # noqa: F401 — TimeoutExpired 由 run_step 捕获，此处保留类型注释用途
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_first_snapshot_runbook as rb  # noqa: E402

#: 建议值口径（写死在这里，报告里引用同一份）。
SAFETY = 4.0      # p90 的 4 倍
FLOOR = 60.0      # 不低于 60s
QUANTUM = 30.0    # 向上取整到 30s
CURRENT_DEFAULT = 300.0


def percentile(values: Sequence[float], q: float) -> float:
    """线性插值分位数（inclusive），q∈[0,1]；空列表返回 nan。"""
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = q * (len(vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def recommend(p90: float, *, current: float = CURRENT_DEFAULT,
              safety: float = SAFETY, floor: float = FLOOR,
              quantum: float = QUANTUM) -> dict[str, Any]:
    """按 p90 给建议超时；不做「越小越好」——低于观测最坏值一律不推荐。"""
    if not math.isfinite(p90) or p90 <= 0:
        return {"candidate": None, "keep_default": True,
                "reason": "无有效耗时，保持默认"}
    raw = max(p90 * safety, floor)
    candidate = math.ceil(raw / quantum) * quantum
    keep = candidate >= current
    margin_p90 = current / p90
    return {
        "candidate": None if keep else candidate,
        "keep_default": keep,
        "p90": round(p90, 3),
        "raw": round(raw, 3),
        "current": current,
        "current_over_p90": round(margin_p90, 2),
        "reason": ("建议值 ≥ 现默认，保持 300s"
                   if keep else
                   f"p90 {p90:.1f}s × {safety:g} → {candidate:.0f}s，"
                   f"仍留 {candidate / p90:.1f}× p90 余量"),
    }


def measure(*, date: str, top_n: int = 20, runs: int = 3,
            python: str = sys.executable, timeout: float = CURRENT_DEFAULT,
            timed: Callable[[Sequence[str], float], tuple[int, str, str]] | None = None,
            steps: Sequence[rb.Step] | None = None) -> dict[str, Any]:
    """每器连跑 runs 次，返回逐次耗时、p50/p90 与状态。

    ``timed`` 与 runbook 的 runner 同签名（cmd, timeout）→ (rc, stdout, stderr)，
    计时包在调用外层，真超时也照样记下这一刻的墙钟。
    """
    step_list = list(rb.STEPS if steps is None else steps)
    if not step_list:
        return {"date": date, "runs": 0, "error": "NO_STEPS"}
    timed = timed or rb._default_runner
    per_step: dict[str, list[float]] = {s.name: [] for s in step_list}
    statuses: dict[str, list[str]] = {s.name: [] for s in step_list}
    per_run_total: list[float] = []

    for _ in range(runs):
        run_total = 0.0
        for step in step_list:
            elapsed_box: list[float] = []

            def runner(cmd, to, _box=elapsed_box):
                t0 = time.perf_counter()
                try:
                    return timed(cmd, to)
                finally:
                    _box.append(time.perf_counter() - t0)

            result = rb.run_step(step, python=python, date=date, top_n=top_n,
                                 timeout=timeout, runner=runner)
            elapsed = elapsed_box[0] if elapsed_box else float(timeout)
            per_step[step.name].append(round(elapsed, 3))
            statuses[step.name].append(result.get("status"))
            run_total += elapsed
        per_run_total.append(round(run_total, 3))

    summary = {name: {"p50": round(percentile(v, 0.5), 3),
                      "p90": round(percentile(v, 0.9), 3),
                      "min": round(min(v), 3), "max": round(max(v), 3)}
               for name, v in per_step.items()}
    total = {"p50": round(percentile(per_run_total, 0.5), 3),
             "p90": round(percentile(per_run_total, 0.9), 3),
             "min": round(min(per_run_total), 3), "max": round(max(per_run_total), 3)}
    overall_p90 = max([total["p90"], *[s["p90"] for s in summary.values()]])
    rec = recommend(overall_p90)
    any_not_ready = any(rb.NOT_READY in v for v in statuses.values())
    return {"date": date, "top_n": top_n, "runs": runs,
            "per_step": per_step, "per_run_total": per_run_total,
            "summary": summary, "total": total, "statuses": statuses,
            "recommend": rec, "advice_scope": "max(总轮 p90, 单器 p90)",
            "any_not_ready": any_not_ready}


def render(payload: dict[str, Any]) -> str:
    if payload.get("error"):
        return f"TIMEOUT PROBE：{payload['error']}"
    lines = [f"# runbook 超时实测 {payload['date']}（runs={payload['runs']}，top_n={payload['top_n']}）", ""]
    head = ("| 器 | " + " | ".join(f"run{i + 1}" for i in range(payload["runs"]))
            + " | p50 | p90 | 状态 |")
    lines += [head, "|---" * (payload["runs"] + 4) + "|"]
    for name, samples in payload["per_step"].items():
        s = payload["summary"][name]
        cells = " | ".join(f"{v:.1f}s" for v in samples)
        st = " / ".join(payload["statuses"][name])
        lines.append(f"| {name} | {cells} | {s['p50']:.1f}s | {s['p90']:.1f}s | {st} |")
    t = payload["total"]
    cells = " | ".join(f"{v:.1f}s" for v in payload["per_run_total"])
    lines.append(f"| **合计** | {cells} | {t['p50']:.1f}s | {t['p90']:.1f}s | — |")
    lines.append("")
    rec = payload["recommend"]
    if rec.get("keep_default"):
        lines.append(f"建议：**保持 --timeout {CURRENT_DEFAULT:g}s**（{rec['reason']}）")
    else:
        lines.append(f"建议：**--timeout {rec['candidate']:g}s**（{rec['reason']}；"
                     f"现默认 {CURRENT_DEFAULT:g}s = {rec['current_over_p90']}× p90）")
    lines.append("")
    lines.append("口径：分位数线性插值；runs=3 时 p90≈样本最大值，只能当量级用，不算统计保证。")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None,
         timed: Callable[[Sequence[str], float], tuple[int, str, str]] | None = None) -> int:
    ap = argparse.ArgumentParser(description="runbook 超时预算实测（只读）")
    ap.add_argument("--date", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=CURRENT_DEFAULT,
                    help="单次测量的外部上限（默认与 runbook 一致 300s）")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out", help="把结果 JSON 另存到该路径")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs 必须 ≥1")

    payload = measure(date=args.date, top_n=args.top_n, runs=args.runs,
                      python=args.python, timeout=args.timeout, timed=timed)
    if args.out:
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else render(payload))
    if payload.get("error"):
        return 2
    return 3 if payload.get("any_not_ready") else 0


if __name__ == "__main__":
    raise SystemExit(main())
