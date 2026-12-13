"""侧链自动循环：发现一轮组合 → 回测一轮 → 归档 → 晋级的因子进 overlay → 下一轮。

跑法（在项目根目录，用主环境）：
    python -m sidechain.discover_loop --rounds 5 --combos 6
    python -m sidechain.discover_loop --hours 6 --interval 60

每轮固定顺序：发现候选 → 逐个回测 → 整批判定 → 归档 → qwen4 读归档做调优
→ 调优产出下一轮候选；周而复始。

约束（刻意保持）：
- 只写 data/reports/sidechain/ 与 sidechain/ 自己的文件；
- 不 import、不修改 strategy/ 下任何原有策略；
- 单因子回测失败只跳过该因子，不中断整轮。
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sidechain import combine, evaluate
from sidechain.backtest import (
    DEFAULT_PERIOD,
    QUICK_PERIOD,
    archive_round,
    run_one,
)
from sidechain.registry import OVERLAY, SC_ROOT, Registry, now

HEARTBEAT = SC_ROOT / "loop.json"
RUN_LOG = SC_ROOT / "rounds.jsonl"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_overlay(registry: Registry) -> dict[str, Any]:
    """promoted 因子清单：选股侧只读这个文件，原策略文件不动。"""
    items = [
        {
            "id": i["id"], "name": i.get("name"), "expression": i.get("expression"),
            "direction": i.get("direction", 1), "score": (i.get("metrics") or {}).get("score"),
            "kind": i.get("kind"), "promoted_at": i.get("updated_at"),
        }
        for i in registry.promoted()
    ]
    payload = {
        "version": 1,
        "updated_at": now(),
        "count": len(items),
        "note": "侧链只读挂载：加载本文件的代码属于新增模块，strategy/ 下原有策略实现未修改",
        "factors": items,
    }
    _write_json(OVERLAY, payload)
    return payload


def _plan_round(registry: Registry, combos: int, singles: int) -> list[dict[str, Any]]:
    """下一轮测什么：qwen4 上轮给的新候选优先，然后才是新的结构组合。"""
    from sidechain import advisor

    pending = advisor.pending_candidates(registry, limit=max(1, combos))
    pool = combine.pool(limit=16)
    existing = registry.structures() | registry.expressions() | {p.get("structure", "") for p in pending}

    planned: list[dict[str, Any]] = list(pending)
    rest = max(0, combos - len(planned))
    if pool and rest:
        planned += combine.make_combos(pool, max_combos=rest, existing=existing)
    if singles and pool:
        planned += [
            c for c in combine.single_candidates(pool, limit=singles)
            if c["structure"] not in existing
        ]
    return planned


def _promote_batch(registry: Registry, results: list[dict[str, Any]], args: argparse.Namespace) -> int:
    """整批跑完再定晋升：要有同批中位数做参照，单看绝对分会一起水涨船高。

    额外条件：交易样本足够、同父因子的组合不重复晋升（避免 overlay 里塞一堆近亲）。
    """
    if getattr(args, "no_promote", False):
        return 0
    validated = [r for r in results if r.get("status") == "validated"]
    if len(validated) < 2:
        return 0
    scores = sorted(float(r.get("score") or 0) for r in validated)
    median = scores[(len(scores) - 1) // 2]  # 取下中位数，样本少时不至于只有最高分能过
    promoted_parents = {
        frozenset(p.get("parents") or [])
        for p in registry.promoted() if p.get("parents")
    }
    count = 0
    for row in validated:
        metrics = row.get("metrics") or {}
        score = float(row.get("score") or 0)
        if score < evaluate.PROMOTE_SCORE or score < median + evaluate.PROMOTE_MARGIN:
            continue
        if int(metrics.get("trades") or 0) < evaluate.MIN_PROMOTE_TRADES:
            continue
        item = registry.get(row["id"]) or {}
        parents = frozenset(item.get("parents") or [])
        if parents and parents in promoted_parents:
            continue
        if registry.set_status(row["id"], "promoted",
                               f"综合分 {score:.2f}，高于本批中位数 {median:.2f}"):
            row["status"] = "promoted"
            count += 1
            if parents:
                promoted_parents.add(parents)
    registry.save()
    return count


def _resolve_period(args: argparse.Namespace) -> tuple[str, str]:
    """与 sidechain.backtest.run_one 的区间选择保持一致。"""
    if getattr(args, "full", False):
        return args.start or DEFAULT_PERIOD[0], args.end or DEFAULT_PERIOD[1]
    return args.start or QUICK_PERIOD[0], args.end or QUICK_PERIOD[1]


def _prescreen(
    round_no: int,
    registry: Registry,
    planned: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """向量粗筛：一次性加载行情，全部候选快速回测，只把前 K 名送进事件引擎。

    粗筛只负责排序，不产生 validated/promoted：判级永远看引擎结果。
    被淘汰的候选以 rejected 落库并写清原因，避免下一轮重复生成同一个组合。
    """
    from factor_discovery.evaluator import load_universe
    from research.vector_backtest import load_bars, screen_one

    start, end = _resolve_period(args)
    keep_n = max(1, min(int(getattr(args, "fast_keep", 6) or 6), len(planned)))
    t0 = time.monotonic()
    universe = load_universe(args.stocks, "data")
    bars = load_bars(universe, start, end, "data")

    rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(planned, 1):
        item_id = cand.get("registry_id") or f"r{round_no:03d}_{idx:02d}_{cand['name'][:28]}"
        cand["_item_id"] = item_id
        _write_json(HEARTBEAT, {
            "round": round_no, "stage": "screen",
            "current": cand["name"], "progress": f"{idx}/{len(planned)}",
            "updated_at": now(),
        })
        row: dict[str, Any] = {
            "id": item_id, "name": cand["name"],
            "expression": cand["expression"], "ok": True,
        }
        try:
            res = screen_one(
                cand["expression"], bars, start=start, end=end,
                top_n=args.top_n, direction=cand.get("direction", 1),
            )
            row["metrics"] = res["summary"]
            row["score"] = evaluate.score_metrics(res["summary"])["score"]
        except Exception as exc:  # noqa: BLE001 - 单个因子算不出来不能中断整轮
            row["ok"] = False
            row["score"] = 0.0
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    order = sorted(range(len(rows)), key=lambda i: (rows[i]["ok"], rows[i]["score"]), reverse=True)
    keep = set(order[:keep_n])
    for rank, i in enumerate(order, 1):
        rows[i]["rank"] = rank
        rows[i]["kept"] = i in keep

    kept: list[dict[str, Any]] = []
    rejected = 0
    for i, cand in enumerate(planned):
        cand["_screen"] = rows[i]
        if i in keep:
            kept.append(cand)
            continue
        existing = registry.get(rows[i]["id"])
        if existing and existing.get("status") in ("validated", "promoted"):
            continue
        registry.upsert(
            item_id=rows[i]["id"],
            name=cand["name"],
            expression=cand["expression"],
            direction=cand.get("direction", 1),
            kind=cand.get("kind", "combo"),
            parents=cand.get("parents", []),
            source=cand.get("source", ""),
            structure=cand.get("structure", ""),
            status="rejected",
            metrics={**(rows[i].get("metrics") or {}), "score": rows[i]["score"]},
            backtest={
                "ok": rows[i].get("ok", False),
                "fast_screen_only": True,
                "params": {"stocks": args.stocks, "top_n": args.top_n,
                           "start": start, "end": end, "quick": not args.full},
                "summary": rows[i].get("metrics"),
                "error": rows[i].get("error"),
            },
            note=f"向量粗筛第 {rows[i]['rank']} 名（{rows[i]['score']:.3f}），未进前 {keep_n}",
        )
        rejected += 1
    registry.save()

    info = {
        "engine_config": {
            "stocks": args.stocks, "top_n": args.top_n,
            "start": start, "end": end, "rebalance": "monthly",
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
        "planned": len(planned),
        "kept": len(kept),
        "rejected": rejected,
        "bars": len(bars.dates),
        "codes": len(bars.codes),
        "rows": rows,
    }
    return kept, info


def run_round(round_no: int, registry: Registry, args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    payload: dict[str, Any] = {"round": round_no, "started_at": now(), "results": []}
    _write_json(HEARTBEAT, {"round": round_no, "stage": "planning", "updated_at": now()})

    planned = _plan_round(registry, args.combos, args.singles)
    payload["planned"] = len(planned)
    if planned and getattr(args, "fast", False):
        keep_n = int(getattr(args, "fast_keep", 6) or 6)
        if len(planned) > keep_n:
            planned, screen_info = _prescreen(round_no, registry, planned, args)
            payload["screen"] = screen_info
            payload["screened"] = screen_info["planned"]
            payload["forwarded"] = len(planned)
    if not planned:
        payload["stats"] = {"tested": 0, "failed": 0, "validated": 0, "promoted": 0}
        payload["note"] = "候选池已经组合完，没有新结构可测"
        payload["finished_at"] = now()
        payload["elapsed_s"] = round(time.monotonic() - started, 1)
        archive_round(round_no, payload)
        _write_json(HEARTBEAT, {"round": round_no, "stage": "exhausted", "updated_at": now()})
        return payload

    tested = failed = validated = promoted = 0
    for idx, cand in enumerate(planned, 1):
        item_id = (cand.get("_item_id") or cand.get("registry_id")
                   or f"r{round_no:03d}_{idx:02d}_{cand['name'][:28]}")
        _write_json(HEARTBEAT, {
            "round": round_no, "stage": "backtest",
            "current": cand["name"], "progress": f"{idx}/{len(planned)}",
            "updated_at": now(),
        })
        record = run_one(
            item_id=item_id,
            name=cand["name"],
            expression=cand["expression"],
            direction=cand.get("direction", 1),
            stocks=args.stocks,
            top_n=args.top_n,
            quick=not args.full,
        )
        tested += 1
        verdict = evaluate.judge(record)
        score = verdict["score"]
        metrics = dict(record.get("metrics") or {})
        metrics["score"] = score
        metrics["win_rate_lower"] = verdict.get("win_rate_lower")

        registry.upsert(
            item_id=item_id,
            name=cand["name"],
            expression=cand["expression"],
            direction=cand.get("direction", 1),
            kind=cand.get("kind", "combo"),
            parents=cand.get("parents", []),
            source=cand.get("source", ""),
            structure=cand.get("structure", ""),
            status="proposed",
            metrics=metrics,
            backtest={
                "ok": record.get("ok"),
                "period": {"start": args.start, "end": args.end} if not args.full else None,
                "params": record.get("params"),
                "summary": record.get("summary"),
                "elapsed_s": record.get("elapsed_s"),
                "error": record.get("error"),
                "reasons": verdict.get("reasons"),
                "file": f"backtests/{item_id}.json",
            },
            note="; ".join(verdict.get("reasons") or []),
        )

        if not record.get("ok"):
            failed += 1
            registry.set_status(item_id, "rejected", "回测失败")
        elif verdict["verdict"] == "validated":
            validated += 1
            registry.set_status(item_id, "backtested", "回测完成")
            registry.set_status(item_id, "validated", "; ".join(verdict["reasons"]))
        else:
            registry.set_status(item_id, "backtested", "回测完成")
            registry.set_status(item_id, "rejected", "; ".join(verdict["reasons"]))

        registry.save()
        payload["results"].append({
            "id": item_id,
            "name": cand["name"],
            "kind": cand.get("kind"),
            "expression": cand["expression"],
            "metrics": metrics,
            "score": score,
            "status": (registry.get(item_id) or {}).get("status"),
            "reasons": verdict.get("reasons"),
            "trade_stats": record.get("trade_stats"),
            "trade_csv": record.get("trade_csv"),
            "screen": (
                {"score": cand["_screen"].get("score"), "rank": cand["_screen"].get("rank")}
                if cand.get("_screen") else None
            ),
        })

    stats = {
        "tested": tested, "failed": failed,
        "validated": validated, "promoted": _promote_batch(registry, payload["results"], args),
    }
    if payload.get("screen"):
        stats["screened"] = payload["screen"]["planned"]
        stats["screen_rejected"] = payload["screen"]["rejected"]
        stats["screen_elapsed_s"] = payload["screen"]["elapsed_s"]
    payload["stats"] = stats
    payload["outcome"] = evaluate.batch_stats(
        [{"ok": True, "metrics": r["metrics"]} for r in payload["results"] if r["metrics"]]
    )
    payload["finished_at"] = now()
    payload["elapsed_s"] = round(time.monotonic() - started, 1)

    folder = archive_round(round_no, payload)
    payload["archive"] = str(folder)
    overlay = build_overlay(registry)
    payload["overlay_count"] = overlay["count"]

    # 有新晋升就把侧链选股信号刷新一次（只读 overlay，不碰 strategy/）
    if stats["promoted"] and not getattr(args, "no_signals", False):
        try:
            from sidechain import select as side_select

            sig = side_select.run(top_n=args.top_n, stocks=args.stocks)
            payload["signals"] = {"as_of": sig.get("as_of"), "n": len(sig.get("candidates") or []),
                                  "path": sig.get("path")}
        except Exception as exc:  # noqa: BLE001 - 选股失败不该毁掉整轮归档
            payload["signals"] = {"error": f"{type(exc).__name__}: {exc}"}
    archive_round(round_no, payload)  # 补一次，把归档路径与 overlay 数量写进去

    # 归档完 → qwen4 读归档做战法调优 → 产出下一轮候选
    if not getattr(args, "no_advisor", False):
        _write_json(HEARTBEAT, {"round": round_no, "stage": "advisor", "updated_at": now()})
        from sidechain import advisor

        adv = advisor.run_advisor(round_no, wait_s=getattr(args, "advisor_wait", 0))
        payload["advisor"] = adv
        archive_round(round_no, payload)
        if adv.get("added"):
            print(json.dumps({"advisor_added": len(adv["added"]), "dropped": len(adv.get("dropped") or [])},
                             ensure_ascii=False), flush=True)

    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "round": round_no, "at": payload["finished_at"], **stats,
            "elapsed_s": payload["elapsed_s"], "archive": payload["archive"],
            "overlay_count": overlay["count"],
        }, ensure_ascii=False) + "\n")

    _write_json(HEARTBEAT, {
        "round": round_no, "stage": "round_done", **stats,
        "elapsed_s": payload["elapsed_s"], "overlay_count": overlay["count"],
        "updated_at": now(),
    })
    return payload


def _last_round() -> int:
    """从 rounds.jsonl 和 archive 目录取最大轮次；否则重启会从 1 开始覆盖旧归档。"""
    n = 0
    if RUN_LOG.exists():
        for line in RUN_LOG.read_text(encoding="utf-8").splitlines():
            try:
                n = max(n, int(json.loads(line).get("round") or 0))
            except Exception:  # noqa: BLE001
                continue
    for p in (SC_ROOT / "archive").glob("round_*"):
        try:
            n = max(n, int(p.name.split("_")[-1]))
        except ValueError:
            continue
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description="侧链因子发现 → 组合 → 回测 → 归档循环")
    parser.add_argument("--rounds", type=int, default=0,
                        help="跑几轮后停，0 表示不设上限（配合 --hours 做常驻循环）")
    parser.add_argument("--hours", type=float, default=0.0, help="最多跑多少小时")
    parser.add_argument("--interval", type=float, default=30.0, help="两轮之间休息秒数")
    parser.add_argument("--combos", type=int, default=6, help="每轮组合因子数量")
    parser.add_argument("--singles", type=int, default=2, help="每轮单因子对照数量")
    parser.add_argument("--stocks", type=int, default=50, help="回测股票池大小")
    parser.add_argument("--top-n", type=int, default=10, help="组合持仓数量")
    parser.add_argument("--full", action="store_true", help="用完整区间（2024-01~2025-12）回测，更快轮次用 quick")
    parser.add_argument("--no-promote", action="store_true", help="只验证不晋升，先人工看一轮")
    parser.add_argument("--no-advisor", action="store_true", help="跳过 qwen4 调优，只跑发现+回测")
    parser.add_argument("--advisor-wait", type=int, default=900,
                        help="等 qwen4 老师窗口的秒数（训练只在 teacher_sampling 阶段开 8081）")
    parser.add_argument("--no-signals", action="store_true", help="有晋升也不刷新侧链选股信号")
    parser.add_argument("--fast", action="store_true",
                        help="先向量粗筛全部候选，只把综合分前 K 名送进事件引擎复核")
    parser.add_argument("--fast-keep", type=int, default=6,
                        help="粗筛保留、进事件引擎复核的候选数量（默认 6）")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    SC_ROOT.mkdir(parents=True, exist_ok=True)
    deadline = datetime.now() + timedelta(hours=args.hours) if args.hours > 0 else None
    registry = Registry()

    round_no = _last_round()
    while True:
        round_no += 1
        registry = Registry()  # 每轮重读：qwen4 在上一轮末尾往 registry 里加的候选必须能被看见
        payload = run_round(round_no, registry, args)
        s = payload.get("stats") or {}
        print(json.dumps({
            "round": round_no, "tested": s.get("tested"), "validated": s.get("validated"),
            "promoted": s.get("promoted"), "elapsed_s": payload.get("elapsed_s"),
            "archive": payload.get("archive"),
        }, ensure_ascii=False), flush=True)

        if args.rounds and round_no >= args.rounds:
            break
        if deadline and datetime.now() >= deadline:
            break
        if s.get("tested", 0) == 0:
            break
        time.sleep(max(0.0, args.interval))

    _write_json(HEARTBEAT, {"round": round_no, "stage": "stopped", "updated_at": now()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
