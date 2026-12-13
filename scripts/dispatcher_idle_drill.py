#!/usr/bin/env python
"""scripts/dispatcher_idle_drill.py — 空闲心跳的实时演练（q-557 验收用）

为什么有这份脚本
----------------
`dispatcher.jsonl` 是供断采样（`ops/collab_health.idle_minutes` /
`scripts/heartbeat_sampling_audit.py`）的唯一观测源。q-557 之前真正常驻的
`dispatcher.multi_loop` 一行都不写，审计量出的心跳连续覆盖只有 4.9%——
不是系统闲着，是「活着也看不见」。

`multi_loop` 不能为了验收起重启（红线：不启动第二个 dispatcher），所以这里用
**真时钟**跑同一套函数（`dispatcher.idle_heartbeat`，2 秒一轮、60 秒节流），
把心跳落到 `--out` 指定的独立目录（绝不写生产 `data/logs/dispatcher.jsonl`），
收尾用 `heartbeat_sampling_audit.build()` 算覆盖与空窗。

用法：
  python scripts/dispatcher_idle_drill.py --seconds 360
  python scripts/dispatcher_idle_drill.py --seconds 360 --out tmp/idle_drill --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dp = _load("dispatcher_under_test", "ops/dispatcher.py")
audit = _load("heartbeat_audit_under_test", "scripts/heartbeat_sampling_audit.py")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="空闲心跳实时演练（写独立目录，不碰生产日志）")
    ap.add_argument("--seconds", type=int, default=360, help="演练时长（真时钟秒）")
    ap.add_argument("--out", default="tmp/idle_drill", help="心跳落盘目录（相对仓库根）")
    ap.add_argument("--limit", type=int, default=8, help="并发上限（与 dispatcher 默认一致）")
    ap.add_argument("--json", action="store_true", help="只输出机读结果")
    args = ap.parse_args(argv)

    root = (ROOT / args.out).resolve()
    if root == (ROOT / "data").resolve() or (ROOT / "data") in root.parents:
        print("拒绝：--out 不许落在生产 data/ 下（会污染 dispatcher.jsonl）")
        return 2
    heartbeat = root / "data" / "logs" / "dispatcher.jsonl"
    if heartbeat.exists():
        heartbeat.unlink()  # 每次演练从零开始，覆盖口径才干净

    t0 = time.time()
    wrote = 0
    while time.time() - t0 < args.seconds:
        # 每轮都拿真供给快照（与 multi_loop 同源）；拿不到就跳过这一轮（假 0 会算成供断）
        try:
            snap = dp.supply_snapshot(ROOT)
        except Exception:  # noqa: BLE001 —— 演练不许因快照失败中断
            snap = {}
        state = {"busy": "0/8", "claimable": snap.get("claimable", 0),
                 "pending": snap.get("pending", 0)} if snap else {}
        if dp.idle_heartbeat(state, root=root):
            wrote += 1
        time.sleep(dp.FAST_TICK)

    rows, dup = audit.dedupe_heartbeats(audit.read_jsonl(heartbeat))
    if not rows:
        print("没有落盘任何心跳：演练失败")
        return 1
    start = audit.ch.parse_ts(rows[0]["ts"])
    end = audit.ch.parse_ts(rows[-1]["ts"])
    gaps = audit.sample_gaps(audit.idle_samples(rows, [], args.limit))
    cov = audit.coverage_report(gaps, [], start, end)
    gap_sec = [g["sec"] for g in gaps]
    result = {
        "seconds": args.seconds,
        "rows": len(rows),
        "duplicates": dup,
        "max_gap_sec": round(max(gap_sec), 1) if gap_sec else 0,
        "window_minutes": cov["window_minutes"],
        "heartbeat_coverage": cov["heartbeat_coverage"],
        "dead_minutes": cov["dead_minutes"],
        "out": str(heartbeat),
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(f"演练 {args.seconds}s：落盘 {len(rows)} 行（去重 {dup}），"
              f"最大空窗 {result['max_gap_sec']}s")
        print(f"窗口 {cov['window_minutes']} min｜心跳连续覆盖 "
              f"{(cov['heartbeat_coverage'] or 0) * 100:.1f}%｜空窗 {cov['dead_minutes']} min")
        print(f"心跳文件：{heartbeat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
