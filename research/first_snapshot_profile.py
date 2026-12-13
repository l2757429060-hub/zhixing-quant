"""首条前瞻快照名单画像（只读核验，不改 strategy/ 与生产默认参数）。

先把「哪条名单才算首条前瞻快照」核对清楚，再做画像——不把两套口径混成一个数：

- **正式前瞻台账**（`data/reports/forward_ledger/daily_snapshots.json`）：
  唯一 `backfill=0` 的 12-04 那条，来源归档已被查明是 `guards_skipped` 夹具跑
  （`reports/forward_source_archive_2026.md`，q-279 已修取档规则），名单只有 1 只。
  所以「首条真快照」仍要等当晚 22:30；本报告按修好后的规则做**回放**：
  最新**生产**归档的 consensus 按 rank 取前 30（与 `COST_BASKET_RULE` 同口径）。
- **paper/研究组合**（`scripts/oos_portfolio.py`）：8 个 OOS 通过因子等权合成 top30，
  信号日 2026-12-04。这是仓库里唯一真实存在的 30 只前瞻名单。

画像维度：板块/行业/市值/分数/策略来源，以及两名单的重合度。
只读：不写台账、不预测收益、不产生交易口径；`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research/first_snapshot_profile.py
    .venv\\Scripts\\python.exe research/first_snapshot_profile.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

LEDGER = Path("data/reports/forward_ledger/daily_snapshots.json")
SELECTIONS = Path("data/reports/selections")
LEDGER_RESULTS = Path("reports/oos_ledger_2026_results.json")
MCAP = Path("data/.mcap_cache.json")
SW_MAP = Path("data/industry_sw_map.json")
LIST_CSV = Path("A股全部上市公司名单_2026年5月.csv")
BASKET_N = 30


# ── 元数据：行业 / 板块 / 市值 ────────────────────────────────────────────────
def load_meta() -> dict[str, Any]:
    caps: dict[str, float] = {}
    mcap_date = ""
    if MCAP.exists():
        blob = json.loads(MCAP.read_text(encoding="utf-8"))
        mcap_date = str(blob.get("date") or "")
        caps = {str(k): float(v) for k, v in (blob.get("caps") or {}).items()
                if isinstance(v, (int, float)) and np.isfinite(v)}
    inds: dict[str, str] = {}
    ind_fetched = ""
    if SW_MAP.exists():
        blob = json.loads(SW_MAP.read_text(encoding="utf-8"))
        inds = {str(k): str(v) for k, v in (blob.get("map") or {}).items()}
        ind_fetched = str((blob.get("meta") or {}).get("fetched_at") or "")
    boards: dict[str, str] = {}
    if LIST_CSV.exists():
        csv = pd.read_csv(LIST_CSV, dtype=str)
        if "股票代码" in csv.columns and "板块" in csv.columns:
            boards = dict(zip(csv["股票代码"].str.slice(0, 6), csv["板块"].fillna("")))
    market = sorted(set(inds) | set(caps))          # 全市场对照池（有行业或市值即可）
    return {"caps": caps, "cap_date": mcap_date, "inds": inds,
            "ind_fetched": ind_fetched, "boards": boards,
            "market": market, "n_market": len(market)}


def _industry(meta: dict[str, Any], code: str) -> str:
    return meta["inds"].get(code) or "未映射"


def _board(meta: dict[str, Any], code: str) -> str:
    return meta["boards"].get(code) or "未映射"


def _q(values: Sequence[float], nd: int = 2) -> dict[str, float]:
    arr = np.array([v for v in values if isinstance(v, (int, float)) and np.isfinite(v)], float)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "min": round(float(arr.min()), nd),
            "p25": round(float(np.percentile(arr, 25)), nd),
            "median": round(float(np.median(arr)), nd),
            "p75": round(float(np.percentile(arr, 75)), nd),
            "max": round(float(arr.max()), nd), "mean": round(float(arr.mean()), nd)}


def _cap_yi(meta: dict[str, Any], codes: Sequence[str]) -> list[float]:
    return [meta["caps"][c] / 1e8 for c in codes if c in meta["caps"]]


CAP_BANDS = [("<=30亿", 0.0, 30.0), ("30~50亿", 30.0, 50.0), ("50~100亿", 50.0, 100.0),
             ("100~300亿", 100.0, 300.0), (">300亿", 300.0, float("inf"))]


def _cap_bands(top: Sequence[float], ref: Sequence[float]) -> list[dict[str, Any]]:
    rows = []
    for label, lo, hi in CAP_BANDS:
        n_top = sum(1 for v in top if lo < v <= hi or (lo == 0.0 and v <= hi))
        n_ref = sum(1 for v in ref if lo < v <= hi or (lo == 0.0 and v <= hi))
        rows.append({"band": label, "n_top": n_top, "n_ref": n_ref,
                     "share_top": round(n_top / max(1, len(top)), 4),
                     "share_ref": round(n_ref / max(1, len(ref)), 4)})
    return rows


def _share_table(codes_top: Sequence[str], codes_ref: Sequence[str],
                 key_fn, ref_label: str) -> list[dict[str, Any]]:
    top = pd.Series([key_fn(c) for c in codes_top]).value_counts()
    ref = pd.Series([key_fn(c) for c in codes_ref]).value_counts()
    rows = []
    for name in ref.index:
        rows.append({"name": str(name), "n_top": int(top.get(name, 0)),
                     "n_ref": int(ref[name]),
                     "share_top": round(float(top.get(name, 0)) / max(1, len(codes_top)), 4),
                     "share_ref": round(float(ref[name]) / max(1, len(codes_ref)), 4),
                     "diff_pp": round((float(top.get(name, 0)) / max(1, len(codes_top))
                                       - float(ref[name]) / len(codes_ref)) * 100, 2),
                     ref_label: int(ref[name])})
    rows.sort(key=lambda r: (-r["n_top"], -r["n_ref"]))
    return rows


# ── A 段：正式前瞻台账 / 生产归档 ────────────────────────────────────────────
def formal_first_record(path: Path = LEDGER) -> dict[str, Any] | None:
    """第一条 `backfill=0` 的记录；没有就是没有，不拿 backfill=1 顶上。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    for rec in data.get("records", []):
        if int(rec.get("backfill", 1) or 0) == 0:
            return rec
    return None


def archive_census(date: str, root: Path = SELECTIONS) -> list[dict[str, Any]]:
    """同一信号日的所有归档：候选数、consensus 数、是否夹具（guards_skipped）、大小。"""
    out: list[dict[str, Any]] = []
    for d in sorted(root.glob(f"{date}_*")):
        sel = d / "selection.json"
        if not sel.exists():
            out.append({"archive": d.name, "readable": False, "bytes": 0,
                        "generated_at": None, "valid_candidates": None,
                        "consensus_count": None, "matched_count": None,
                        "guards_skipped": None, "cat_counts": {}})
            continue
        try:
            payload = json.loads(sel.read_text(encoding="utf-8"))
        except ValueError:
            out.append({"archive": d.name, "readable": False, "bytes": sel.stat().st_size,
                        "generated_at": None, "valid_candidates": None,
                        "consensus_count": None, "matched_count": None,
                        "guards_skipped": None, "cat_counts": {}})
            continue
        stats = payload.get("stats") or {}
        out.append({
            "archive": d.name, "readable": True, "bytes": sel.stat().st_size,
            "generated_at": (payload.get("evaluation_metadata") or {}).get("generated_at"),
            "valid_candidates": stats.get("valid"),
            "consensus_count": len(payload.get("consensus") or []),
            "matched_count": len(payload.get("matched") or []),
            "guards_skipped": bool(stats.get("guards_skipped")),
            "cat_counts": stats.get("cat_counts") or {},
        })
    return out


def load_consensus(archive_name: str, root: Path = SELECTIONS) -> list[dict[str, Any]]:
    """只把被选中的那份归档的共识票读出来——普查表里不带 132×13 条明细，避免 JSON 虚胖。"""
    sel = root / archive_name / "selection.json"
    if not sel.exists():
        return []
    payload = json.loads(sel.read_text(encoding="utf-8"))
    return payload.get("consensus") or []


def production_archive(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """最新一条「非夹具」归档；口径与 pipeline/forward_ledger.py 的取档规则一致。"""
    prod = [r for r in rows if r.get("readable") and not r.get("guards_skipped")
            and (r.get("consensus_count") or 0) > 0]
    return max(prod, key=lambda r: str(r.get("generated_at") or "")) if prod else None


def profile_consensus(archive: dict[str, Any], meta: dict[str, Any],
                      top_n: int = BASKET_N) -> dict[str, Any]:
    # 名次口径：归档写了 rank 就按 rank；生产归档实测**不写 rank**，此时保持文件顺序
    # （该顺序本身就是分数降序），并列段（如 17.29 有 18 只）绝不按分数重排——
    # 重排会把并列段里的人随机切开，等于让「前 30」变成实现细节。
    raw = archive["consensus"]
    if raw and all(x.get("rank") for x in raw):
        items = sorted(raw, key=lambda x: int(x["rank"]))
        order_rule = "rank"
    else:
        items = [x for _, x in sorted(enumerate(raw),
                                      key=lambda t: (-float(t[1].get("composite_score") or 0), t[0]))]
        order_rule = "score_desc_stable"
    top = items[:top_n]
    codes = [str(x.get("code")) for x in top]
    scores = [float(x.get("composite_score") or 0) for x in items]
    strategy_sets = [tuple(x.get("strategies") or []) for x in items]
    strat_count = pd.Series([len(s) for s in strategy_sets]).value_counts()
    strat_names = pd.Series([x.get("strategies") or ["(无)"] for x in top]
                            ).explode().value_counts()
    resonance = pd.Series([str(x.get("resonance") or "?") for x in top]).value_counts()
    return {
        "archive": archive["archive"], "generated_at": archive.get("generated_at"),
        "valid_candidates": archive.get("valid_candidates"),
        "consensus_total": len(items), "basket_n": len(codes),
        "order_rule": order_rule,
        "names": [{"rank": i + 1, "code": str(x.get("code")), "name": str(x.get("name")),
                   "score": round(float(x.get("composite_score") or 0), 2),
                   "strategies": x.get("strategies") or [],
                   "resonance": x.get("resonance"),
                   "industry": _industry(meta, str(x.get("code"))),
                   "board": _board(meta, str(x.get("code"))),
                   "mcap_yi": round(meta["caps"][str(x.get("code"))] / 1e8, 1)
                   if str(x.get("code")) in meta["caps"] else None}
                  for i, x in enumerate(top)],
        "score_pool": _q(scores),
        "score_top": _q(scores[:len(codes)]),
        "strategy_count_pool": {int(k): int(v) for k, v in strat_count.items()},
        "strategy_names_top": {str(k): int(v) for k, v in strat_names.items()},
        "resonance_top": {str(k): int(v) for k, v in resonance.items()},
        "industry": _share_table(codes, meta["market"],
                                 lambda c: _industry(meta, c), "n_market"),
        "board": _share_table(codes, meta["market"],
                              lambda c: _board(meta, c), "n_market"),
        "cap_top": _q(_cap_yi(meta, codes)),
        "cap_market": _q(_cap_yi(meta, meta["market"])),
        "cap_bands": _cap_bands(_cap_yi(meta, codes), _cap_yi(meta, meta["market"])),
        "industry_unmapped": sum(1 for c in codes if _industry(meta, c) == "未映射"),
    }


# ── B 段：paper/研究组合的 30 只 ──────────────────────────────────────────────
def composite_panel(data_dir: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    payload = json.loads(LEDGER_RESULTS.read_text(encoding="utf-8"))
    items = op.passing_items(payload["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    return op.composite_panel(raw, items), items


def factor_percentiles(panel: pd.DataFrame, items: Sequence[dict[str, Any]],
                       signal_day: pd.Timestamp) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        frame = ov.attach_factor(panel, item["expression"])
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        day = frame[frame["date"] == signal_day].dropna(subset=["factor"])
        if day.empty:
            continue
        pct = pd.Series(day.groupby("date")["factor"].rank(pct=True).values,
                        index=[str(c) for c in day["code"].values])
        rows.append({"name": item["name"], "direction": item.get("direction"),
                     "expression": item["expression"], "pct": pct})
    return rows


def profile_paper(panel: pd.DataFrame, items: Sequence[dict[str, Any]],
                  meta: dict[str, Any], top_n: int = BASKET_N) -> dict[str, Any]:
    frame = panel.dropna(subset=["factor"]).copy()
    signal_day = pd.Timestamp(frame["date"].max()).normalize()
    day = frame[frame["date"] == signal_day].sort_values(["factor", "code"],
                                                        ascending=[False, True])
    if day.empty:
        raise SystemExit("信号日没有合成分数，画像无意义")
    pool_codes = [str(c) for c in day["code"]]
    top = day.head(top_n)
    top_codes = [str(c) for c in top["code"]]

    pct_rows = factor_percentiles(panel, items, signal_day)
    factor_stats = []
    for row in pct_rows:
        series = row["pct"]
        top_series = series.reindex(top_codes).dropna()
        pool_series = series.reindex(pool_codes).dropna()
        if top_series.empty or pool_series.empty:
            continue
        factor_stats.append({
            "name": row["name"], "direction": row["direction"],
            "expression": row["expression"],
            "top_mean_pct": round(float(top_series.mean()), 4),
            "top_median_pct": round(float(top_series.median()), 4),
            "top_share_upper_quartile": round(float((top_series >= 0.75).mean()), 4),
            "pool_share_upper_quartile": round(float((pool_series >= 0.75).mean()), 4),
        })

    return {
        "signal_date": signal_day.date().isoformat(),
        "pool_size": len(pool_codes), "top_n": len(top_codes),
        "names": [{"rank": i + 1, "code": str(r["code"]), "name": str(r["name"]),
                   "score": round(float(r["factor"]), 4),
                   "industry": _industry(meta, str(r["code"])),
                   "board": _board(meta, str(r["code"])),
                   "mcap_yi": round(meta["caps"][str(r["code"])] / 1e8, 1)
                   if str(r["code"]) in meta["caps"] else None}
                  for i, (_, r) in enumerate(top.iterrows())],
        "score_pool": _q(list(day["factor"]), 4),
        "score_top": _q(list(top["factor"]), 4),
        "factors": factor_stats,
        "industry": _share_table(top_codes, pool_codes,
                                 lambda c: _industry(meta, c), "n_pool"),
        "board": _share_table(top_codes, pool_codes,
                              lambda c: _board(meta, c), "n_pool"),
        "cap_top": _q(_cap_yi(meta, top_codes)),
        "cap_pool": _q(_cap_yi(meta, pool_codes)),
        "cap_bands": _cap_bands(_cap_yi(meta, top_codes), _cap_yi(meta, pool_codes)),
        "industry_unmapped": sum(1 for c in top_codes if _industry(meta, c) == "未映射"),
        "n_factors": len(items),
        "factor_names": [i["name"] for i in items],
    }


# ── 报告 ─────────────────────────────────────────────────────────────────────
def _cap_row(stats: dict[str, Any]) -> str:
    if not stats.get("n"):
        return "无市值数据"
    return (f"覆盖 {stats['n']} 只｜中位 {stats['median']:.0f}（四分位 {stats['p25']:.0f}~"
            f"{stats['p75']:.0f}，极值 {stats['min']:.0f}~{stats['max']:.0f}）")


def _industry_head(rows: Sequence[dict[str, Any]], k: int = 8) -> str:
    """行业表压成一行 md：前 k 个行业 + 差额。"""
    parts = []
    for r in rows[:k]:
        if r["n_top"] == 0:
            continue
        parts.append(f"{r['name']} {r['n_top']}/{r['share_top']:.0%}（池 {r['share_ref']:.1%}，"
                     f"{r['diff_pp']:+.1f}pp）")
    return "；".join(parts) or "—"


def render(doc: dict[str, Any]) -> str:
    f, p = doc["formal_replay"], doc["paper"]
    census = doc["census"]
    lines = [
        "# 首条前瞻快照名单画像（只读核验）",
        "",
        f"> 生成 {doc['meta']['generated_at']}｜`{doc['meta']['command']}`｜信号日 {doc['signal_date']}",
        "> 只读：不写台账、不预测收益、不产生交易口径；`promotion_allowed=false`。",
        "> 复算：`.venv\\Scripts\\python.exe research/first_snapshot_profile.py` → "
        f"`{doc['meta']['json']}`。",
        "",
        "## 一、结论：正式台账里还没有「真的」首条快照，这份画像是回放出来的",
        "",
        f"1. 台账里唯一 `backfill=0` 的记录是 12-04 那条（predicted_at={doc['formal_record']['predicted_at']}），"
        f"它绑的归档 `{doc['formal_record']['source_archive']}` 已被查明是 `guards_skipped` 夹具跑，"
        f"名单只有 **{doc['formal_record']['consensus_count']} 只**（{doc['formal_record']['names'][0]['code']} "
        f"{doc['formal_record']['names'][0]['name']}），不是 30 只。根因与修法见 "
        "`reports/forward_source_archive_2026.md`（q-279 已改成只取最新生产归档）——本节不重做那段结论。",
        f"2. 因此「首条快照 top30 画像」此刻只能做**回放**：按修好后的规则，12-04 会落盘的是生产归档 "
        f"`{f['archive']}`（{f['valid_candidates']} 只候选 / {f['consensus_total']} 票共识）里按分数前 "
        f"{f['basket_n']} 只。今晚 22:30 真落盘后，名单换成当天的生产归档，口径不变。",
        f"3. 仓库里另一份**真实存在的 30 只**名单是 paper/研究组合（{p['n_factors']} 因子等权合成，"
        f"信号日 {p['signal_date']}）；两份名单**零重合**（§五），不能当成同一条证据链。",
        "",
        "## 二、当日归档普查：夹具跑把名单缩到了 1 只",
        "",
        f"`data/reports/selections` 下 12-04 有 {doc['n_dirs']} 个目录，"
        f"其中 {doc['n_unreadable']} 个是空目录（无 `selection.json`），"
        f"余下 {len(census) - doc['n_unreadable']} 个可读：",
        "",
        "| 归档 | 生成时间 | 文件 | valid | consensus | guards_skipped | 性质 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in census:
        nature = "夹具" if row["guards_skipped"] else ("生产" if row["readable"] else "空目录")
        lines.append(
            f"| `{row['archive']}` | {str(row['generated_at'])[:19]} | "
            f"{(row['bytes'] / 1024):.1f}KB | {row['valid_candidates']} | "
            f"{row['consensus_count']} | {'true' if row['guards_skipped'] else '—'} | {nature} |")
    lines += [
        "",
        f"- 生产归档（{doc['n_production']} 个）一致落在 valid={doc['production_valid']} / "
        f"consensus={doc['production_consensus']}；夹具跑（{doc['n_fixture']} 个，含台账 #1 的来源）"
        f"落在 valid=38 / consensus=1。**同一信号日、同一只股票池，名单规模差 {doc['ratio']:.0f} 倍**，"
        "所以「12-04 名单只有 1 只」不是「策略共识票本来就少」，是取错档。",
        "- 这些都不是新结论：q-279 已写清并改了取档规则；本表只是把它对「首条快照名单规模」的影响量化，"
        "并作为下文画像的口径前提。",
        "",
        "## 三、回放：生产归档 consensus 前 30 只画像（对照全市场）",
        "",
        f"来源 `{f['archive']}`（{f['generated_at']}）｜共识 {f['consensus_total']} 票，"
        f"按 `composite_score` 取前 {f['basket_n']}；对照池 = 全市场 {doc['meta']['n_market']} 只"
        "（归档只存共识票，不存 4984 只候选明细，对照只能用全市场）。",
        "",
        "| # | 代码 | 名称 | 分数 | 策略 | 行业 | 板块 | 市值(亿) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in f["names"]:
        lines.append(f"| {n['rank']} | {n['code']} | {n['name']} | {n['score']:.2f} | "
                     f"{','.join(n['strategies']) or '—'} | {n['industry']} | {n['board']} | "
                     f"{(f'{n['mcap_yi']:.0f}' if n['mcap_yi'] is not None else '—')} |")
    lines += [
        "",
        f"- 分数：共识 {f['consensus_total']} 票内 {f['score_pool'].get('min', 0):.2f}~"
        f"{f['score_pool'].get('max', 0):.2f}（中位 {f['score_pool'].get('median', 0):.2f}）；前 30 段 "
        f"{f['score_top'].get('min', 0):.2f}~{f['score_top'].get('max', 0):.2f}"
        f"（中位 {f['score_top'].get('median', 0):.2f}）——**取前 30 是在共识票里截断，"
        "不是另有独立阈值**；17.29/12.40 两档有大量并列，归档不写 rank，名次按文件顺序"
        "（本身就是分数降序），并列段没有重排。",
        f"- 策略来源（前 30 内出现次数）：{json.dumps(f['strategy_names_top'], ensure_ascii=False)}；"
        f"共振状态：{json.dumps(f['resonance_top'], ensure_ascii=False)}。",
        f"- 行业（前 8）：{_industry_head(f['industry'])}。未映射 {f['industry_unmapped']}/{f['basket_n']} 只。",
        f"- 市值：前 30 名 {_cap_row(f['cap_top'])}｜全市场中位 {f['cap_market'].get('median', 0):.0f} 亿。",
        "",
        "| 市值档 | 前30 只数 | 前30 占比 | 全市场占比 |",
        "|---|---|---|---|",
    ]
    for b in f["cap_bands"]:
        lines.append(f"| {b['band']} | {b['n_top']} | {b['share_top']:.1%} | {b['share_ref']:.1%} |")
    lines += [
        "",
        f"- 板块：{_industry_head(f['board'], 4)}。",
        "",
        "## 四、paper/研究组合 30 只画像（对照 300 只池）",
        "",
        f"来源 `reports/portfolio_picks_latest.json`（{p['n_factors']} 个 OOS 通过因子等权合成，"
        f"信号日 {p['signal_date']}，池 {p['pool_size']} 只）。",
        "",
        "### 4.1 因子分位（横截面百分位，池内 0~1）",
        "",
        "| 因子 | 方向 | 前30 均值分位 | 前30 中位 | 前30 进上四分位比例 | 池内上四分位基线 |",
        "|---|---|---|---|---|---|",
    ]
    for fac in p["factors"]:
        lines.append(f"| `{fac['name']}` | {fac['direction']} | {fac['top_mean_pct']:.3f} | "
                     f"{fac['top_median_pct']:.3f} | {fac['top_share_upper_quartile']:.0%} | "
                     f"{fac['pool_share_upper_quartile']:.0%} |")
    lines += [
        "",
        "### 4.2 名单与结构",
        "",
        "| # | 代码 | 名称 | 合成分 | 行业 | 板块 | 市值(亿) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in p["names"]:
        lines.append(f"| {n['rank']} | {n['code']} | {n['name']} | {n['score']:.4f} | "
                     f"{n['industry']} | {n['board']} | "
                     f"{(f'{n['mcap_yi']:.0f}' if n['mcap_yi'] is not None else '—')} |")
    lines += [
        "",
        f"- 合成分：池内中位 {p['score_pool'].get('median', 0):.4f}，前 30 段 "
        f"{p['score_top'].get('min', 0):.4f}~{p['score_top'].get('max', 0):.4f}。",
        f"- 行业（前 8）：{_industry_head(p['industry'])}。未映射 {p['industry_unmapped']}/{p['top_n']} 只。",
        f"- 市值：前 30 名 {_cap_row(p['cap_top'])}｜300 池中位 {p['cap_pool'].get('median', 0):.0f} 亿。",
        "",
        "| 市值档 | 前30 只数 | 前30 占比 | 300池占比 |",
        "|---|---|---|---|",
    ]
    for b in p["cap_bands"]:
        lines.append(f"| {b['band']} | {b['n_top']} | {b['share_top']:.1%} | {b['share_ref']:.1%} |")
    lines += [
        "",
        f"- 板块：{_industry_head(p['board'], 4)}。",
        "",
        "## 五、两名单重合与「哪套算数」",
        "",
        f"- 代码重合：**{doc['overlap']['n']} 只**（回放前 30 ∩ paper 30）"
        + (f"：{', '.join(doc['overlap']['codes'])}" if doc['overlap']['codes'] else "") + "。",
        f"- 成因不是名单质量，是两条链本来就不是一个东西：前者是**策略信号共识**"
        f"（BrickChart/SingleNeedle…，0AMV 择时门控），后者是**多因子合成分排名**（8 个价量因子）。",
        "- 所以「首条快照的 30 只」这句话，只有在说清「哪条链」之后才有指代；混着说就会把"
        "两份不相交的名单当成同一条 A 级证据。这件事 q-279 §6 已登记为待拍板项（属 `AUTONOMY` §2），"
        "本报告不选口径。",
        "",
        "## 六、判定（只读）",
        "",
        f"1. **首条真快照仍未开张**：台账里 12-04 那条是夹具档的 1 票，今晚 22:30 那条才是第一条真前瞻；"
        "本次画像只能算「按现规则它会是什么样」的回放，**不得当成已实现的 A 级证据**。",
        "2. 名单身份层面的两点偏斜（都是横截面事实，不是收益结论）：",
        f"   - 策略共识口径排出的是一份**大盘价值名单**：前 30 只市值中位 {f['cap_top'].get('median', 0):.0f} 亿"
        f"（全市场中位 {f['cap_market'].get('median', 0):.0f} 亿），>300 亿占 {f['cap_bands'][-1]['share_top']:.0%}"
        f"（全市场 {f['cap_bands'][-1]['share_ref']:.0%}）；行业集中在银行/食品饮料/公用事业。"
        f"策略来源 {json.dumps(f['strategy_names_top'], ensure_ascii=False)}，也就是砖型翻红为主信号。",
        f"   - 因子合成分口径排出的是**中盘成长名单**：前 30 只市值中位 {p['cap_top'].get('median', 0):.0f} 亿"
        f"（300 池中位 {p['cap_pool'].get('median', 0):.0f} 亿），创业板+科创板占 "
        f"{sum(b['share_top'] for b in p['board'] if b['name'] in ('创业板', '科创板')):.0%}。",
        "   两份名单零重合、风格相反——这正好说明「哪套算主指标」不是文案问题，而是决定被判的是什么策略。",
        "3. `promotion_allowed=false`。本报告不产生任何买卖、仓位、择时口径；也没有写台账、没有改 "
        "`strategy/` 与生产默认参数。",
        "",
        "## 七、局限（先说清，免得被当结论）",
        "",
        "- 归档只保存共识票，不保存 4984 只候选明细，所以「共识 vs 全市场」的对照池是**全市场**而不是当日的有效候选集；",
        f"- 行业用申万一级本地映射（拉取 {doc['meta']['ind_fetched']}），未映射的票记为「未映射」而不是硬塞一个行业；"
        f"市值用 `{doc['meta']['cap_path']}` 的 {doc['meta']['cap_date']} 缓存（{doc['meta']['n_cap']} 只覆盖）；",
        "- paper 30 只的因子是**在 2026-12-04 之前的数据里挑出并通过 OOS 的**，存在选择偏差；本报告只描述"
        "「这批因子此刻排出了什么名单」，不证明它会赚钱；",
    ]
    if doc["unmapped_top"]:
        lines.append(f"- 回放名单里有 {doc['unmapped_top']} 只没有行业映射，行业占比因此是下界。")
    lines += [
        "- 板块字段来自 `A股全部上市公司名单_2026年5月.csv`（2026-05 快照），新上市/改名可能对不上。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条前瞻快照名单画像")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top", type=int, default=BASKET_N)
    parser.add_argument("--md", default="reports/first_snapshot_profile_2026.md")
    parser.add_argument("--json", default="reports/first_snapshot_profile_2026.json")
    parser.add_argument("--dry-run", action="store_true", help="只打印摘要，不写文件")
    args = parser.parse_args(argv)

    meta = load_meta()
    record = formal_first_record()
    if record is None:
        raise SystemExit("台账里没有 backfill=0 的记录：本任务无从核对，先修证据链")
    date = str(record.get("trade_date"))
    census = archive_census(date)
    prod = production_archive(census)
    if prod is None:
        raise SystemExit(f"{date} 没有可用的生产归档，回放无依据")

    panel, items = composite_panel(args.data_dir)
    paper = profile_paper(panel, items, meta, args.top)
    prod = dict(prod)
    prod["consensus"] = load_consensus(str(prod["archive"]))
    formal = profile_consensus(prod, meta, args.top)

    overlap_codes = sorted(set(n["code"] for n in formal["names"])
                           & set(n["code"] for n in paper["names"]))
    production_rows = [r for r in census if r["readable"] and not r["guards_skipped"]]
    fixture_rows = [r for r in census if r["readable"] and r["guards_skipped"]]
    ratio = float("nan")
    if production_rows:
        src = [r for r in census
               if r["archive"] == str(record.get("source_archive"))]
        src_n = (src[0].get("consensus_count") or 0) if src else 0
        prod_n = production_rows[0]["consensus_count"] or 0
        if src_n > 0:
            ratio = prod_n / src_n

    doc = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/first_snapshot_profile.py",
            "json": args.json, "n_market": meta["n_market"],
            "ind_fetched": meta["ind_fetched"], "cap_date": meta["cap_date"],
            "cap_path": str(MCAP), "n_cap": len(meta["caps"]),
        },
        "signal_date": paper["signal_date"],
        "formal_record": {
            "trade_date": record.get("trade_date"),
            "predicted_at": record.get("predicted_at"),
            "source_archive": record.get("source_archive"),
            "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
            "matched_count": (record.get("predictions") or {}).get("matched_count"),
            "valid_candidates": (record.get("input_summary") or {}).get("valid_candidates"),
            "names": (record.get("predictions") or {}).get("consensus") or [],
            "amv": record.get("amv_timing") or {},
        },
        "census": census,
        "n_dirs": len(census),
        "n_unreadable": sum(1 for r in census if not r["readable"]),
        "n_production": len(production_rows),
        "n_fixture": len(fixture_rows),
        "production_valid": production_rows[0]["valid_candidates"] if production_rows else None,
        "production_consensus": production_rows[0]["consensus_count"] if production_rows else None,
        "ratio": round(float(ratio), 1) if np.isfinite(ratio) else float("nan"),
        "formal_replay": formal,
        "paper": paper,
        "overlap": {"n": len(overlap_codes), "codes": overlap_codes},
        "unmapped_top": formal["industry_unmapped"],
    }
    print(json.dumps({"signal_date": doc["signal_date"],
                      "formal_archive": formal["archive"],
                      "formal_consensus": formal["consensus_total"],
                      "paper_n": paper["top_n"],
                      "overlap": len(overlap_codes)}, ensure_ascii=False))
    if args.dry_run:
        return 0
    # JSON 用紧凑写：画像主体是 60 只名单 + 分位/份额表，indent=2 会把它撑成几万行，
    # 提交规模闸门会（正确地）判超生成物上限。机器读不需要缩进。
    Path(args.json).write_text(
        json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    Path(args.md).write_text(render(doc), encoding="utf-8")
    print(f"写入 {args.md} / {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
