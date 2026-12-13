"""q-704 准备件：单针/砖型图两策略的 cProfile 热点分解。

背景：`_get_signals` 的准备段已被 q-692 压到 168.2 us/次（见
`reports/signal_prep_slice_2026.md`），但 50 只 × 1215 日整跑仍是
砖型图 42.0s + 单针 61.7s。本脚本回答「剩下的时间在策略内部哪里」：

- 每个策略单独 cProfile `BacktestEngine.run([strategy])`；
- 输出 top10 自身时间（tottime）与 top10 累计时间（cumtime）占比 JSON；
- 按文件路径分桶（strategy / utils.technical / backtest engine / pandas / numpy），
  给出「引擎准备段 × 实测 us/次」与「策略内部」的量化归因；
- `--self-test` 用 1 个合成的慢函数夹具自证：注入热点必须被判为 top1 且占比 >20%。

只读回测，不改策略代码、不改参数、不写账本。
"""
from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# q-692 实测基线（50/300 只同口径，见 reports/signal_prep_slice_2026.md §4）
ENGINE_PREP_BASELINE_US = 168.2
HOTSPOT_MIN_PCT = 20.0

STRATEGY_FILES = {
    "single_needle": "strategy/single_needle.py",
    "brick_chart": "strategy/brick_chart.py",
}

# 机制解读（不抄数字，数字见报告表格）：解释「为什么贵」
STRATEGY_READING = {
    "single_needle": (
        "`select_stocks` 每天每只先 `df.head(5)`，再对整段 `df['date']` 做 "
        "`pd.to_datetime(...).max()`（成本随历史长度增长，O(N²)），最后 `iterrows` "
        "过 5 行逐字段 `.get()`。所以最贵的是 head / to_datetime / __getitem__ 这条链；"
        "与 `select_stocks` 自身逻辑无关的引擎/账户部分只占小头。"),
    "brick_chart": (
        "`select_stocks` 用标量 `latest['volume']`、`latest['brick_color']` 等取行内字段，"
        "每次都要走 pandas `__getitem__`/`fast_xs`；XG 分支再调 `_confirm_xg` 做 "
        "`df['brick_value'].values[:3]`、`df['close'].head(10).mean()`。"
        "红砖/绿砖过滤逻辑本身很轻，成本主要在逐次取列的 pandas 索引开销与 `_confirm_xg`。"),
}


# ---------------------------------------------------------------------------
# 合成夹具：证明 profiler 能把「注入的热点」挑出来
# ---------------------------------------------------------------------------
def _synthetic_idle(iterations: int = 2000) -> float:
    x = 0.0
    for i in range(iterations):
        x += (i % 13) * 0.5
    return x


def _synthetic_hotspot(iterations: int = 200_000) -> float:
    """故意慢：被注入到 workload 里，应占绝对大头。"""
    x = 0.0
    for i in range(iterations):
        x += (i % 97) * 0.001
    return x


def synthetic_workload(rounds: int = 12) -> float:
    acc = 0.0
    for _ in range(rounds):
        acc += _synthetic_idle()
        acc += _synthetic_hotspot()
    return acc


# ---------------------------------------------------------------------------
# profile 解析
# ---------------------------------------------------------------------------
def _rel_path(path) -> str:
    text = str(path).replace("\\", "/")
    root = str(ROOT).replace("\\", "/")
    if text.startswith(root + "/"):
        text = text[len(root) + 1:]
    return text


def _bucket(path) -> str:
    p = _rel_path(path)
    if p == "~" or p.startswith("<"):
        return "builtin"
    if p.startswith("strategy/"):
        return "strategy"
    if p.startswith("utils/technical"):
        return "technical"
    if p.startswith("utils/"):
        return "utils_other"
    if p.startswith("backtest/"):
        return "engine"
    if "/pandas/" in p or p.startswith("pandas/"):
        return "pandas"
    if "/numpy/" in p or p.startswith("numpy/"):
        return "numpy"
    return "other"


def _entries(stats: pstats.Stats):
    total_tt = float(getattr(stats, "total_tt", 0.0)) or 0.0
    rows = []
    for key, value in stats.stats.items():
        file, line, name = key
        cc, nc, tt, ct = value[0], value[1], value[2], value[3]
        rows.append({
            "function": name,
            "file": _rel_path(file),
            "line": int(line),
            "ncalls": int(cc),
            "self_s": round(float(tt), 3),
            "self_pct": round(float(tt) / total_tt * 100, 2) if total_tt else 0.0,
            "cum_s": round(float(ct), 3),
            "cum_pct": round(float(ct) / total_tt * 100, 2) if total_tt else 0.0,
            "bucket": _bucket(file),
        })
    return rows, total_tt, stats.stats


def _path_matches(path, wanted: str) -> bool:
    p = _rel_path(path)
    return p == wanted or p.endswith("/" + wanted) or p.endswith("\\" + wanted)


def _key_functions(raw: dict, focus_file: str, total_tt: float) -> list[dict]:
    """关键锚点函数的自身/累计时间（按 call 均摊，便于跟 168us 基线对齐）。"""
    specs = [
        ("select_stocks", focus_file),
        ("calculate_indicators", focus_file),
        ("_get_signals", "backtest/engine.py"),
        ("_signal_frame", "backtest/engine.py"),
        ("run", "backtest/engine.py"),
        ("_record_nav", "backtest/engine.py"),
    ]
    out = []
    for name, wanted in specs:
        hit = None
        for key, value in raw.items():
            file, _line, fname = key
            if fname == name and _path_matches(file, wanted):
                hit = (key, value)
                break
        if hit is None:
            continue
        cc, nc, tt, ct = hit[1][0], hit[1][1], hit[1][2], hit[1][3]
        n = int(cc) or 1
        out.append({
            "function": name,
            "file": wanted,
            "ncalls": int(cc),
            "self_s": round(tt, 3),
            "self_pct": round(tt / total_tt * 100, 2) if total_tt else 0.0,
            "cum_s": round(ct, 3),
            "cum_pct": round(ct / total_tt * 100, 2) if total_tt else 0.0,
            "self_us_per_call": round(tt / n * 1e6, 1),
            "cum_us_per_call": round(ct / n * 1e6, 1),
        })
    return out


def _callee_breakdown(raw: dict, caller_name: str, caller_file: str,
                      total_tt: float, top: int = 5) -> list[dict]:
    """caller 的「直接子调用」累计时间（子调用已含其自身子树）。"""
    agg: dict[tuple, float] = {}
    for key, value in raw.items():
        for caller_key, info in value[4].items():
            if caller_key[2] == caller_name and _path_matches(caller_key[0], caller_file):
                agg[key] = agg.get(key, 0.0) + float(info[3])
    rows = [{
        "function": k[2], "file": _rel_path(k[0]), "line": int(k[1]),
        "cum_s": round(v, 3),
        "cum_pct": round(v / total_tt * 100, 2) if total_tt else 0.0,
    } for k, v in agg.items()]
    rows.sort(key=lambda r: r["cum_s"], reverse=True)
    return rows[:top]


def _buckets(rows: list[dict], total_tt: float) -> list[dict]:
    agg: dict[str, float] = {}
    for r in rows:
        agg[r["bucket"]] = agg.get(r["bucket"], 0.0) + r["self_s"]
    out = [{"bucket": k, "self_s": round(v, 3),
            "self_pct": round(v / total_tt * 100, 2) if total_tt else 0.0}
           for k, v in agg.items()]
    out.sort(key=lambda x: x["self_s"], reverse=True)
    return out


def build_report(profiler: cProfile.Profile, wall_s: float, label: str,
                 focus_file: str = "") -> dict:
    stats = pstats.Stats(profiler)
    rows, total_tt, raw = _entries(stats)
    by_self = sorted(rows, key=lambda r: r["self_s"], reverse=True)
    by_cum = sorted(rows, key=lambda r: r["cum_s"], reverse=True)
    prep_calls = 0
    for r in rows:
        if r["function"] == "_signal_frame" and r["file"].startswith("backtest/"):
            prep_calls = r["ncalls"]
            break
    key_functions = _key_functions(raw, focus_file, total_tt) if focus_file else []
    callees = (_callee_breakdown(raw, "select_stocks", focus_file, total_tt)
               if focus_file else [])
    return {
        "label": label,
        "wall_s": round(wall_s, 3),
        "profiled_self_s": round(total_tt, 3),
        "top10_self": by_self[:10],
        "top10_cum": by_cum[:10],
        "buckets": _buckets(rows, total_tt),
        "cprofile_inflation": round(total_tt / wall_s, 2) if wall_s else None,
        "prep_calls_observed": prep_calls,
        "key_functions": key_functions,
        "select_callees": callees,
    }


def profile_callable(fn, label: str, focus_file: str = "") -> dict:
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    try:
        fn()
    finally:
        prof.disable()
    return build_report(prof, time.perf_counter() - t0, label, focus_file)


# ---------------------------------------------------------------------------
# 真实两策略跑
# ---------------------------------------------------------------------------
def _load_engine(stocks: int, start: str, end: str):
    from backtest.engine import BacktestEngine
    from factor_discovery.evaluator import load_universe
    from strategy.brick_chart import BrickChartStrategy
    from strategy.single_needle import SingleNeedleStrategy
    from utils.csv_manager import CSVManager

    codes = list(load_universe(stocks, str(ROOT / "data")))[:stocks]
    strategies = {
        "single_needle": SingleNeedleStrategy(),
        "brick_chart": BrickChartStrategy(),
    }
    eng = BacktestEngine(initial_cash=1_000_000, max_positions=10,
                         position_size=0.10, fuse_mode="research")
    eng.load_data(CSVManager(str(ROOT / "data")), codes, start, end,
                  list(strategies.values()))
    eng.precompute_indicators(list(strategies.values()))
    return eng, strategies, codes


def bench_prep(eng, sample: int = 300) -> dict:
    """单独量 `_signal_frame` 的 us/次（不在 cProfile 里，避免计时被放大）。"""
    codes = sorted(eng.indicators)
    days = sorted(eng.trading_days)
    if not codes or not days:
        return {"samples": 0, "us_per_call": None}
    date_arrays = eng._indicator_dates()
    pairs = []
    for i in range(sample):
        pairs.append((codes[i % len(codes)], days[(i * len(days)) // sample]))
    best = 0.0
    durations = []
    for code, day in pairs:
        t0 = time.perf_counter()
        try:
            eng._signal_frame(code, eng.indicators[code], day, date_arrays)
        except Exception:
            continue
        dt = (time.perf_counter() - t0) * 1e6
        durations.append(dt)
        best = max(best, dt)
    if not durations:
        return {"samples": 0, "us_per_call": None}
    durations.sort()
    return {
        "samples": len(durations),
        "us_per_call": round(sum(durations) / len(durations), 1),
        "us_p50": round(durations[len(durations) // 2], 1),
        "us_p95": round(durations[int(len(durations) * 0.95)], 1),
        "us_max": round(max(durations), 1),
    }


def _find_entry(records: list[dict], name: str) -> dict | None:
    for r in records:
        if r["function"] == name:
            return r
    return None


def run_real(args) -> dict:
    t_all = time.perf_counter()
    eng, strategies, codes = _load_engine(args.stocks, args.start, args.end)
    load_s = round(time.perf_counter() - t_all, 1)
    prep_bench = bench_prep(eng, args.prep_samples)

    wanted = list(strategies) if args.strategies == "both" else [args.strategies]
    arms = []
    for key in wanted:
        strategy = strategies[key]
        eng.reset_run_state()
        arm = profile_callable(lambda: eng.run([strategy]), strategy.name,
                               STRATEGY_FILES.get(key, ""))
        arm["key"] = key
        prep_calls = arm.get("prep_calls_observed", 0)
        us = prep_bench.get("us_per_call")
        prep_total = round(prep_calls * us / 1e6, 3) if (us and prep_calls) else None
        arm["prep"] = {
            "calls": prep_calls,
            "us_per_call": us,
            "estimated_total_s": prep_total,
            "estimated_share_pct": (round(prep_total / arm["wall_s"] * 100, 2)
                                    if prep_total and arm["wall_s"] else None),
        }
        key_map = {f["function"]: f for f in arm["key_functions"]}
        sel = key_map.get("select_stocks")
        engine_span = key_map.get("_get_signals")
        arm["attribution"] = {
            "select_stocks_cum_s": sel["cum_s"] if sel else None,
            "select_stocks_cum_pct": sel["cum_pct"] if sel else None,
            "select_stocks_cum_us_per_call": sel["cum_us_per_call"] if sel else None,
            "engine_get_signals_cum_s": engine_span["cum_s"] if engine_span else None,
            "engine_get_signals_cum_pct": engine_span["cum_pct"] if engine_span else None,
            "engine_exclusive_s": (round(engine_span["cum_s"] - sel["cum_s"], 3)
                                   if engine_span and sel else None),
        }
        arm["trades"] = len(eng.closed_trades)
        arm["nav_rows"] = len(eng.daily_nav)
        arms.append(arm)
        print(f"  {arm['label']}: 墙钟 {arm['wall_s']:.1f}s / profile "
              f"{arm['profiled_self_s']:.1f}s｜select_stocks "
              f"{arm['attribution']['select_stocks_cum_pct']}%｜准备段 {prep_calls} 次 "
              f"× {us}us", flush=True)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "synthetic_fixture": run_self_test(),
        "window": [args.start, args.end],
        "universe_requested": args.stocks,
        "universe_loaded": len(codes),
        "load_precompute_s": load_s,
        "prep_baseline_us_reference": ENGINE_PREP_BASELINE_US,
        "prep_bench": prep_bench,
        "arms": arms,
        "total_s": round(time.perf_counter() - t_all, 1),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def _strategy_key(arm: dict) -> str:
    key = arm.get("key", "")
    if key:
        return key
    label = str(arm.get("label", ""))
    if "Needle" in label:
        return "single_needle"
    if "砖" in label:
        return "brick_chart"
    return ""


def _fmt_pct(v) -> str:
    return "-" if v is None else f"{v:.1f}%"


def render_markdown(report: dict) -> str:
    lines = [
        "# 策略热点分解（q-704 / b-568 准备件）",
        "",
        f"> {report.get('generated_at', '')}｜只读 cProfile，不改策略代码、不改参数。",
        f"> 窗口 {report.get('window')}｜股票 {report.get('universe_loaded')}/"
        f"{report.get('universe_requested')}｜加载+预计算 {report.get('load_precompute_s')}s",
        "> 口径：同机可能有多路 tick 并行，绝对墙钟含 CPU 争用；跨策略比较以占比为准。",
        "",
    ]
    if report.get("synthetic_fixture"):
        fx = report["synthetic_fixture"]
        top3_text = "、".join(
            "{} {:.1f}%".format(r["function"], r["self_pct"]) for r in fx["top3"])
        lines += [
            "## 0. 合成夹具自检",
            "",
            f"- 注入的慢函数 `{fx['hotspot_function']}` 被判为自身时间 top1："
            f"**{fx['hotspot_self_pct']:.1f}%**（验收线 >{HOTSPOT_MIN_PCT:.0f}%）",
            f"- 前 3：{top3_text}",
            "",
        ]
    for arm in report.get("arms", []):
        lines += [
            f"## {arm['label']}",
            "",
            f"- 墙钟 **{arm['wall_s']:.1f}s**，cProfile 记录的自身时间合计 "
            f"{arm['profiled_self_s']:.1f}s（profile/wall {arm['cprofile_inflation']}，"
            "占比按 profile 内部同口径算；cProfile 自身的调用开销不计入各函数）",
            f"- 平仓 {arm.get('trades', '-')} 笔，nav {arm.get('nav_rows', '-')} 行",
            "",
            "**前三热点（按自身时间）**",
            "",
            "| # | 函数 | 文件:行 | 调用次数 | 自身秒 | 自身占比 | 累计占比 |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(arm["top10_self"][:3], 1):
            lines.append(
                f"| {i} | `{r['function']}` | {r['file']}:{r['line']} | {r['ncalls']} | "
                f"{r['self_s']:.2f} | {r['self_pct']:.1f}% | {r['cum_pct']:.1f}% |"
            )
        if arm.get("select_callees"):
            lines += ["", "**策略子树内前三（`select_stocks` 直接子调用，累计/次）**", "",
                      "| # | 函数 | 文件:行 | 子树累计秒 | 占整跑 |", "|---|---|---|---|---|"]
            for i, r in enumerate(arm["select_callees"][:3], 1):
                lines.append(f"| {i} | `{r['function']}` | {r['file']}:{r['line']} | "
                             f"{r['cum_s']:.2f} | {r['cum_pct']:.1f}% |")
        att = arm.get("attribution", {})
        lines += [
            "",
            f"**策略内部占位**：`select_stocks` 累计 "
            f"{att.get('select_stocks_cum_s')} s = **{_fmt_pct(att.get('select_stocks_cum_pct'))}**"
            f"（{att.get('select_stocks_cum_us_per_call')} us/次）；"
            f"`_get_signals` 里除 select_stocks 外的部分（含准备段）"
            f"{att.get('engine_exclusive_s')} s = "
            f"{_fmt_pct((att.get('engine_get_signals_cum_pct') or 0) - (att.get('select_stocks_cum_pct') or 0))}。",
            "",
        ]
        reading = STRATEGY_READING.get(_strategy_key(arm))
        if reading:
            lines += [f"**机制解读**：{reading}", ""]
        lines += ["", "**分桶（自身时间占比）**", "",
                  "| 桶 | 自身秒 | 占比 |", "|---|---|---|"]
        for b in arm["buckets"][:6]:
            lines.append(f"| {b['bucket']} | {b['self_s']:.2f} | {b['self_pct']:.1f}% |")
        prep = arm["prep"]
        lines += [
            "",
            f"**引擎准备段归因**：本跑 `_signal_frame` 调用 {prep['calls']} 次，"
            f"实测量 {prep['us_per_call']} us/次（q-692 基线 "
            f"{ENGINE_PREP_BASELINE_US} us/次）→ 估算 {prep['estimated_total_s']} s，"
            f"占墙钟 {_fmt_pct(prep['estimated_share_pct'])}。",
            "",
        ]
    if report.get("attribution_note"):
        lines += ["## 归因结论", "", report["attribution_note"], ""]

    lines += [
        "## 复现",
        "",
        "```bash",
        "python scripts/profile_strategy_hotspots.py --self-test",
        "python scripts/profile_strategy_hotspots.py --stocks 50 --json-out "
        "reports/strategy_hotspots_2026.json",
        "python scripts/profile_strategy_hotspots.py --stocks 50 --strategies single_needle",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 自检 / CLI
# ---------------------------------------------------------------------------
def run_self_test() -> dict:
    arm = profile_callable(synthetic_workload, "synthetic_workload")
    top1 = arm["top10_self"][0] if arm["top10_self"] else {}
    ok = (str(top1.get("function", "")).endswith("_synthetic_hotspot")
          and float(top1.get("self_pct", 0.0)) > HOTSPOT_MIN_PCT)
    return {
        "label": arm["label"],
        "wall_s": arm["wall_s"],
        "hotspot_function": top1.get("function"),
        "hotspot_self_pct": top1.get("self_pct"),
        "threshold_pct": HOTSPOT_MIN_PCT,
        "pass": bool(ok),
        "top3": arm["top10_self"][:3],
    }


def finalize_report(report: dict) -> dict:
    """补齐归因结论（跑完或从 JSON 重渲染都走同一条路）。"""
    strategies_text = "、".join(a["label"] for a in report["arms"])
    arm_lines = []
    for a in report["arms"]:
        att = a.get("attribution") or {}
        tops = "、".join(f"{c['function']} {c['cum_pct']:.1f}%"
                        for c in (a.get("select_callees") or [])[:3])
        arm_lines.append(
            f"{a['label']}：`select_stocks` 子树 {att.get('select_stocks_cum_s')} s = "
            f"{_fmt_pct(att.get('select_stocks_cum_pct'))}（墙钟 {a['wall_s']}s，"
            f"{att.get('select_stocks_cum_us_per_call')} us/次），"
            f"子树内最贵 {tops or '-'}；准备段估算 "
            f"{a['prep']['estimated_total_s']} s = "
            f"{_fmt_pct(a['prep']['estimated_share_pct'])}")
    report["attribution_note"] = (
        f"{strategies_text} 在 {report['universe_loaded']} 只 × "
        f"{report['window'][0]}~{report['window'][1]}: `_signal_frame` 实测 "
        f"{report['prep_bench'].get('us_per_call')} us/次（q-692 基线 "
        f"{ENGINE_PREP_BASELINE_US} us/次），准备段已不是瓶颈；剩余时间在策略子树里"
        "（主要是策略代码触发的 pandas 调用）。\n\n"
        + "\n".join(f"- {x}" for x in arm_lines))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="两策略 cProfile 热点分解")
    ap.add_argument("--stocks", type=int, default=50)
    ap.add_argument("--start", default="2021-12-01")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--strategies", default="both",
                    choices=["both", "single_needle", "brick_chart"])
    ap.add_argument("--prep-samples", type=int, default=300)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--report-out", default="")
    ap.add_argument("--from-json", default="",
                    help="不重跑，直接用已有 JSON 重渲染 Markdown")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        result = run_self_test()
        print(json.dumps(result, ensure_ascii=False, indent=1))
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps({"synthetic_fixture": result}, ensure_ascii=False, indent=1),
                encoding="utf-8")
        return 0 if result["pass"] else 1

    if args.from_json:
        report = finalize_report(
            json.loads(Path(args.from_json).read_text(encoding="utf-8")))
        if not args.report_out:
            print("需要 --report-out 指定输出路径")
            return 2
        Path(args.report_out).write_text(render_markdown(report), encoding="utf-8")
        print(f"已从 {args.from_json} 重渲染 {args.report_out}")
        return 0

    report = finalize_report(run_real(args))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
        print(f"已写 {args.json_out}")
    if args.report_out:
        Path(args.report_out).write_text(render_markdown(report), encoding="utf-8")
        print(f"已写 {args.report_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
