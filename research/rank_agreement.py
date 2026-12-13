"""粗筛排序 vs 事件引擎排序的一致性验证。

不重跑引擎：直接读 registry 里已经用事件引擎跑过、参数同为
300 只 / top30 / quick 区间的因子，用同一批表达式跑向量粗筛，
再比较两边综合分的秩相关与前 K 名重合度。

用法：
    python research/rank_agreement.py
    python research/rank_agreement.py --stocks 300 --top-n 30 --start 2024-07-01 --end 2025-06-30
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_discovery.evaluator import load_universe
from research.vector_backtest import load_bars, screen_one
from sidechain import evaluate
from sidechain.registry import SC_ROOT, Registry

OUT = SC_ROOT / "poc" / "rank_agreement.json"


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3:
        return 0.0
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = math.sqrt(sum((x - ma) ** 2 for x in ra))
    db = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return num / (da * db) if da and db else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stocks", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--start", default="2024-07-01")
    parser.add_argument("--end", default="2025-06-30")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    registry = Registry()
    rows = []
    for item in registry.items.values():
        bt = item.get("backtest") or {}
        params = bt.get("params") or {}
        metrics = item.get("metrics") or {}
        if not bt.get("ok") or metrics.get("score") is None:
            continue
        if params.get("stocks") != args.stocks or params.get("top_n") != args.top_n:
            continue
        if params.get("quick") is not True:
            continue
        rows.append(item)

    if len(rows) < 5:
        print(f"可用样本只有 {len(rows)} 个，无法做排序验证")
        return 1

    universe = load_universe(args.stocks, args.data_dir)
    t0 = time.monotonic()
    bars = load_bars(universe, args.start, args.end, args.data_dir)
    bars_s = time.monotonic() - t0

    results = []
    for item in rows:
        rec = {
            "id": item["id"],
            "name": item.get("name"),
            "engine_score": float(item["metrics"]["score"]),
            "engine_annual": item["metrics"].get("annual_return"),
        }
        try:
            res = screen_one(
                item["expression"], bars, start=args.start, end=args.end,
                top_n=args.top_n, direction=int(item.get("direction", 1)),
                data_dir=args.data_dir,
            )
            rec["fast_metrics"] = res["summary"]
            rec["fast_score"] = evaluate.score_metrics(res["summary"])["score"]
            rec["ok"] = True
        except Exception as exc:  # noqa: BLE001
            rec["ok"] = False
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["fast_score"] = 0.0
        results.append(rec)

    good = [r for r in results if r["ok"]]
    fast = [r["fast_score"] for r in good]
    engine = [r["engine_score"] for r in good]
    rho = spearman(fast, engine)

    def top_ids(key: str, k: int) -> set[str]:
        return {r["id"] for r in sorted(good, key=lambda x: x[key], reverse=True)[:k]}

    overlap = {}
    for k in (5, 10, 15, 20):
        if k > len(good):
            continue
        a, b = top_ids("fast_score", k), top_ids("engine_score", k)
        overlap[str(k)] = {"common": len(a & b), "fast_only": sorted(a - b), "engine_only": sorted(b - a)}

    # 粗筛把好因子漏在门外的情况：引擎分前 10% 但粗筛没进前一半
    missed = [
        r for r in sorted(good, key=lambda x: x["engine_score"], reverse=True)[: max(1, len(good) // 10)]
        if sorted(fast, reverse=True).index(r["fast_score"]) >= len(good) // 2
    ]

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": {"stocks": args.stocks, "top_n": args.top_n,
                   "start": args.start, "end": args.end},
        "n": len(good),
        "failed": len(results) - len(good),
        "bars_s": round(bars_s, 2),
        "screen_s": round(time.monotonic() - t0 - bars_s, 2),
        "spearman": round(rho, 4),
        "top_overlap": overlap,
        "engine_top_but_fast_mid": [{"id": r["id"], "name": r["name"],
                                     "engine_score": r["engine_score"],
                                     "fast_score": r["fast_score"]} for r in missed],
        "items": sorted(good, key=lambda x: x["engine_score"], reverse=True),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"样本 {len(good)} 个（失败 {len(results) - len(good)}） 耗时 {payload['screen_s']}s")
    print(f"Spearman = {rho:.4f}")
    for k, v in overlap.items():
        print(f"top{k}: 重合 {v['common']}/{k}")
    print(f"引擎前 10% 被粗筛漏掉：{len(missed)} 个")
    print(f"写入 {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
