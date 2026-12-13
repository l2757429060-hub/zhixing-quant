"""strategy_lab/parity.py — L0 基线复现：副本与生产逐期对账（名单/分数/换手）

为什么需要：
    `strategy_lab/v1/` 自称「`strategy/` 的只读快照」，但"像"不等于"是"。
    任何实验（分数 EMA、缓冲带、持有期）都先要回答：**把同一份数据喂给副本和生产，
    出来的 top30 名单、合成分、双边换手，是不是逐位一样**。差一点，后面的结论全部作废。

口径（与生产选股一致，不另造一套）：
    * 股票池：`factor_discovery.evaluator.load_universe(300, data)`，与晋升回测/验证段同一个池；
    * 数据：本地日线 CSV（`data/<前缀>/<代码>.csv`），窗口内按 `as_of` 截断；
    * 指标：`utils.shared_indicators.calculate_shared_indicators` + 每个策略自己的 `calculate_indicators`；
    * 评分：各策略 `select_stocks` 的信号 → `ConsensusScorer.score(..., as_of=当天)`；
    * top30 = 合成分降序前 30；双边换手 = 相邻两期名单对称差 / 30。
    * 两边用**完全相同的输入与相同的截断方式**，只换包名（`strategy.` vs `strategy_lab.v1.`）。

判定：每期名单重合 30/30、合成分最大绝对差 ≤1e-12、双边换手差 0.0 —— 才算 PASS。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\parity.py --codes 300 --dates 20
    .venv\\Scripts\\python.exe strategy_lab\\parity.py --codes 40 --dates 2   # 冒烟
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.shared_indicators import calculate_shared_indicators  # noqa: E402

START = "2025-01-01"
END = "2026-09-04"
TOP_N = 30
SCORE_TOL = 1e-12
NAMES_CSV = ROOT / "A股全部上市公司名单_2026年5月.csv"


def package_name(prefix: str) -> str:
    """`prod` → 生产包；其它 → 副本包（`v1` / `e01_...`）。"""
    return "strategy" if prefix == "prod" else f"strategy_lab.{prefix}"


def load_names(path: Path = NAMES_CSV) -> dict[str, str]:
    """代码 → 简称。拿不到就是空表，不影响对账（两边同一份）。"""
    try:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except (OSError, ValueError):
        return {}
    code_col = next((c for c in frame.columns if "代码" in c), None)
    name_col = next((c for c in frame.columns if "简称" in c or "名称" in c), None)
    if not code_col or not name_col:
        return {}
    out = {}
    for code, name in zip(frame[code_col], frame[name_col]):
        bare = str(code).split(".")[0].zfill(6)
        out[bare] = str(name).strip()
    return out


def load_bars(code: str, data_dir: Path) -> pd.DataFrame | None:
    path = data_dir / code[:2] / f"{code}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except (OSError, ValueError):
        return None
    if "date" not in df.columns or df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df if df.empty else df.sort_values("date").reset_index(drop=True)


def month_dates(bars: dict[str, pd.DataFrame], start: str, end: str, limit: int) -> list[pd.Timestamp]:
    """窗口内每月最后一个有数据的交易日；返回最近 limit 期（按时间升序）。"""
    ref = max(bars.values(), key=len, default=None)
    if ref is None:
        return []
    dates = ref["date"][(ref["date"] >= pd.Timestamp(start)) & (ref["date"] <= pd.Timestamp(end))]
    if dates.empty:
        return []
    uniq = sorted(set(dates.dt.normalize()))
    last_per_month: dict[str, pd.Timestamp] = {}
    for day in uniq:
        last_per_month[day.strftime("%Y-%m")] = day
    ordered = sorted(last_per_month.values())
    return ordered[-limit:] if limit and limit > 0 else ordered


def _slice(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """按 as_of 截断（保留原始行序，与 selector 读 CSV 后直接截断一致）。"""
    return df[df["date"] <= as_of]


def run_package(
    prefix: str,
    bars: dict[str, pd.DataFrame],
    names: dict[str, str],
    dates: Sequence[pd.Timestamp],
) -> dict[str, Any]:
    """用某一个包（生产/副本）跑完所有期，返回每期的 top30 与合成分。"""
    pkg = package_name(prefix)
    registry_cls = importlib.import_module(f"{pkg}.strategy_registry").StrategyRegistry
    scorer_cls = importlib.import_module(f"{pkg}.consensus").ConsensusScorer

    registry = registry_cls()
    registry.auto_register_from_directory()
    strategies = dict(registry.strategies)
    scorer = scorer_cls(registry)

    per_date_results: dict[str, dict[str, list]] = {d.strftime("%Y-%m-%d"): {} for d in dates}
    per_date_indicators: dict[str, dict[str, pd.DataFrame]] = {d.strftime("%Y-%m-%d"): {} for d in dates}

    for code, raw in bars.items():
        name = names.get(code, code)
        shared = calculate_shared_indicators(raw.copy())
        for sname, strategy in strategies.items():
            try:
                df_s = strategy.calculate_indicators(shared.copy(), {})
            except Exception:  # noqa: BLE001 — 单只失败不拖垮整期（两边同样跳过）
                continue
            for as_of in dates:
                key = as_of.strftime("%Y-%m-%d")
                sub = _slice(df_s, as_of)
                if sub.empty:
                    continue
                try:
                    signals = strategy.select_stocks(sub, name) or []
                except Exception:  # noqa: BLE001
                    signals = []
                if signals:
                    per_date_results[key].setdefault(sname, []).append(
                        {"code": code, "name": name, "signals": list(signals)}
                    )
                    per_date_indicators[key][code] = sub

    periods = []
    for as_of in dates:
        key = as_of.strftime("%Y-%m-%d")
        scored = scorer.score(
            per_date_results[key], per_date_indicators[key], as_of=as_of
        ) if per_date_results[key] else []
        top = [{"code": row["code"], "score": float(row["composite_score"])} for row in scored[:TOP_N]]
        # n_scored = 本期进评分的票数（截断前）；scored_codes_n = 其中不重复代码数。
        # 二者同份落盘，读的人才能分清「名单 5 只」是信号只有 5 只还是被 TOP_N 截断（q-792）。
        periods.append({
            "date": key,
            "n_scored": len(scored),
            "scored_codes_n": len({str(row["code"]) for row in scored}),
            "top": top,
        })
    return {"package": pkg, "periods": periods}


def _truncation_consistent(n_scored: Any, top_len: int, top_n: int) -> bool:
    """`n_scored` 与名单条数必须自洽：条数只能是 `min(top_n, n_scored)`。

    n_scored 缺失（旧 payload）时不做约束，免得把没写该键的旧 JSON 判成 FAIL。
    """
    if n_scored is None:
        return True
    try:
        return top_len == min(top_n, int(n_scored))
    except (TypeError, ValueError):
        return False


def compare(prod: dict[str, Any], lab: dict[str, Any], top_n: int = TOP_N) -> dict[str, Any]:
    """逐期对账：名单重合、最大合成分差、相邻期双边换手差。

    每期同时带 `n_scored`（本期进评分的票数，截断前；取生产臂，与 top_n 区分开）、
    `n_scored_prod` / `n_scored_lab`（两臂各一份，第三方复制副本时能自己核对）。
    名单顶到 top_n 时 `top_n_prod=30` 而 `n_scored` 可能是 40+，只读 top_n 看不出截断（q-789）。
    """
    rows = []
    prev = {"prod": None, "lab": None}
    turn = {"prod": 0.0, "lab": 0.0}
    for p_row, l_row in zip(prod["periods"], lab["periods"]):
        p = {r["code"]: r["score"] for r in p_row["top"]}
        l = {r["code"]: r["score"] for r in l_row["top"]}
        overlap = len(set(p) & set(l))
        common = set(p) & set(l)
        max_diff = max((abs(p[c] - l[c]) for c in common), default=0.0)
        for side, codes in (("prod", p), ("lab", l)):
            if prev[side] is not None:
                turn[side] += len(prev[side] ^ set(codes)) / top_n
            prev[side] = set(codes)
        n_scored_prod = p_row.get("n_scored")
        n_scored_lab = l_row.get("n_scored")
        rows.append({
            "date": p_row["date"],
            "overlap": overlap,
            "n_scored": n_scored_prod,
            "n_scored_prod": n_scored_prod,
            "n_scored_lab": n_scored_lab,
            "top_n_prod": len(p),
            "top_n_lab": len(l),
            "max_score_diff": max_diff,
        })
    turn_diff = abs(turn["prod"] - turn["lab"])
    ok = (
        all(r["overlap"] == min(top_n, r["top_n_prod"], r["top_n_lab"]) for r in rows)
        and all(r["max_score_diff"] <= SCORE_TOL for r in rows)
        and turn_diff == 0.0
        and all(r["top_n_prod"] == r["top_n_lab"] for r in rows)
        and all(
            _truncation_consistent(r["n_scored_prod"], r["top_n_prod"], top_n)
            and _truncation_consistent(r["n_scored_lab"], r["top_n_lab"], top_n)
            for r in rows
        )
    )
    return {"periods": rows, "turnover": {**turn, "diff": turn_diff}, "ok": bool(ok)}


def render(payload: dict[str, Any]) -> str:
    meta, cmp_ = payload["meta"], payload["compare"]
    lines = [
        "# strategy_lab/v1 基线复现：名单 / 分数 / 换手逐位对齐",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab/parity.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['dates'][0]} ~ {meta['dates'][-1]}"
        f"｜{meta['n_dates']} 期 / {meta['n_codes']} 只 / top {meta['top_n']}"
        f"｜副本源 commit {meta['source_commit']}",
        "",
        f"## 判定：{'PASS' if cmp_['ok'] else 'FAIL'}",
        "",
        f"- 双边换手累计：生产 {cmp_['turnover']['prod']:.2f}｜副本 {cmp_['turnover']['lab']:.2f}"
        f"｜差 {cmp_['turnover']['diff']:.6f}（阈值 0.0）",
        f"- 合成分最大绝对差阈值 {meta['score_tol']:g}；名单要求每期 30/30。",
        "",
        "## 逐期对账",
        "",
        "| 期（as_of） | 名单重合 | 有分票数 n_scored（生产/副本） | 名单条数（生产/副本） | 合成分最大差 |",
        "|---|---|---|---|---|",
    ]
    for row in cmp_["periods"]:
        lines.append(
            f"| {row['date']} | {row['overlap']}/{min(meta['top_n'], row['top_n_prod'], row['top_n_lab'])} "
            f"| {row.get('n_scored_prod')}/{row.get('n_scored_lab')} "
            f"| {row['top_n_prod']}/{row['top_n_lab']} | {row['max_score_diff']:.3g} |"
        )
    lines += [
        "",
        "## 口径",
        "",
        f"- 股票池：`factor_discovery.evaluator.load_universe({meta['n_codes']}, data)`；"
        "窗口内按 as_of 截断，两边同一份 CSV、同一份指标、同一个 `ConsensusScorer`。",
        "- 只换包名（`strategy.` vs `strategy_lab.v1.`），不改参数、不改股票池、不改成本假设。",
        "- 全部为**样本内**口径：只证明副本忠实，不构成收益结论，`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="strategy_lab 基线复现对账")
    ap.add_argument("--codes", type=int, default=300, help="股票池只数（与 load_universe 一致）")
    ap.add_argument("--dates", type=int, default=20, help="取最近几期（月频）")
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--md-out", default=str(ROOT / "reports" / "strategy_lab" / "baseline_parity_2026.md"))
    ap.add_argument("--json-out", default=str(ROOT / "reports" / "strategy_lab" / "baseline_parity_2026.json"))
    args = ap.parse_args(argv)

    from factor_discovery.evaluator import load_universe

    codes = load_universe(args.codes, args.data_dir)
    names = load_names()
    bars = {}
    for code in codes:
        df = load_bars(code, Path(args.data_dir))
        if df is not None:
            bars[code] = df
    if not bars:
        print("没有可用日线", flush=True)
        return 1
    dates = month_dates(bars, args.start, args.end, args.dates)
    if not dates:
        print(f"{args.start}~{args.end} 没有交易日", flush=True)
        return 1
    print(f"池 {len(bars)} 只｜{len(dates)} 期 {dates[0].date()} ~ {dates[-1].date()}", flush=True)

    prod = run_package("prod", bars, names, dates)
    lab = run_package("v1", bars, names, dates)
    cmp_ = compare(prod, lab, args.top_n)

    snapshot = ROOT / "strategy_lab" / "v1" / "SNAPSHOT.json"
    try:
        source_commit = json.loads(snapshot.read_text(encoding="utf-8")).get("source_commit", "unknown")
    except (OSError, ValueError):
        source_commit = "unknown"

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/parity.py",
            "window": [args.start, args.end],
            "dates": [d.strftime("%Y-%m-%d") for d in dates],
            "n_dates": len(dates),
            "n_codes": len(bars),
            "top_n": args.top_n,
            "score_tol": SCORE_TOL,
            "source_commit": source_commit,
            "data_last_date": max(df["date"].iloc[-1] for df in bars.values()).strftime("%Y-%m-%d"),
        },
        "compare": cmp_,
    }
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{'PASS' if cmp_['ok'] else 'FAIL'}｜期数 {len(cmp_['periods'])}"
        f"｜换手 生产 {cmp_['turnover']['prod']:.2f} 副本 {cmp_['turnover']['lab']:.2f}"
        f"｜写入 {md_path}", flush=True,
    )
    return 0 if cmp_["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
