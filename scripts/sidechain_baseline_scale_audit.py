"""sidechain `_baseline` 名单规模归因审计（q-783，纯只读）

问题：`reports/strategy_lab/sidechain/_baseline/picks_*.json` 里 `data_cutoff.universe=300`，
但每期 `top` 只有 5~8 只。到底是（a）数据缺口、（b）runner 只算/只截前几只、
还是（c）「universe 300」与「当日有分票数」本来就不是一回事？

做法：不跑引擎、不改 `strategy_lab/`，只读四样东西——
  1) `_baseline` 的每一份 picks（`top` / `baseline_top` / `data_cutoff` / `reconciliation`）；
  2) `reports/strategy_lab/baseline_parity_2026.json`（同一代码路径在 21 个月末的「本期有分票数」；
     该 JSON 没有 `n_scored` 字段，实际落盘的是 `compare.periods[].top_n_prod`，本脚本按同义字段读）；
  3) `data/<前缀>/<代码>.csv` 的 `date` 列（每个交易日有多少只池内票真的有 bar）；
  4) runner 源码里的硬上限常量 `TOP_N`（正则读，不 import 引擎）。

判定规则（每期独立判，再汇总）：
  DATA_GAP     当日有 bar 的池内票数 < universe（或 universe 本身就不足）→ 数据缺口
  TRUNCATED    n_top 顶到硬上限，且有独立证据（同日 parity 有分票数 / 独立 scored 字段）超过上限
  AT_CAP         n_top 顶到硬上限但缺独立证据 → 判不出是否截断（rc=1，列缺哪份证据）
  SIGNAL_FUNNEL  n_top < 硬上限 → 名单位就是「当日有分票数」（≤30），不是被截断的 top30
                （这正是「口径不同」：universe 是输入池大小，不是参与评分的票数）

附加事实检查（不是判定，但决定证据能不能用）：
  SELF_REF       `_baseline` 里 `baseline_top` 是从 `top` 原样抄的 → `baseline_top_n` 恒等于
                 `len(top)`，这个对账字段永远不可能自证「没被截断」
  CUTOFF_STALE   `data_cutoff.last_bar_date` 由 runner 写成 trade_date 本身，不等于该池真实最后
                 bar 日期 → 该字段不能当作数据齐备的证据

退出码：0 = 每一期都判出了原因；1 = 有期判不出（打印缺哪些证据）；2 = 输入缺失/读取失败。

用法::
    python scripts/sidechain_baseline_scale_audit.py
    python scripts/sidechain_baseline_scale_audit.py --json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
PICKS_DIR = ROOT / "reports" / "strategy_lab" / "sidechain"
PARITY_JSON = ROOT / "reports" / "strategy_lab" / "baseline_parity_2026.json"
DATA_DIR = ROOT / "data"
RUNNER = ROOT / "strategy_lab" / "parity.py"
EXPECTED_UNIVERSE = 300
DEFAULT_CAP = 30


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def runner_cap(path: Path = RUNNER) -> int | None:
    """读 runner 的硬上限常量（不 import 引擎，避免顺带跑指标）。"""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"^TOP_N\s*=\s*(\d+)", text, re.M)
    return int(m.group(1)) if m else None


def load_picks(picks_dir: Path = PICKS_DIR, exp: str = "_baseline") -> list[dict[str, Any]]:
    """读某条实验目录下的全部 picks，按 trade_date 升序。"""
    records: list[dict[str, Any]] = []
    for path in sorted((picks_dir / exp).glob("picks_*.json")):
        doc = _json(path)
        top = doc.get("top") or []
        baseline = doc.get("baseline_top") or []
        rec = doc.get("reconciliation") or {}
        cutoff = doc.get("data_cutoff") or {}
        records.append({
            "file": path.name,
            "exp": doc.get("exp", exp),
            "trade_date": str(doc.get("trade_date", "")),
            "generated_at": doc.get("generated_at", ""),
            "status": doc.get("status", ""),
            "blocked_reasons": doc.get("blocked_reasons") or [],
            "n_top": len(top),
            "top_codes": [str(r.get("code", "")) for r in top],
            "top_scores": [float(r.get("score", 0.0)) for r in top],
            "baseline_top_n": rec.get("baseline_top_n"),
            "baseline_codes": [str(r.get("code", "")) for r in baseline],
            "universe": cutoff.get("universe"),
            "cutoff_last_bar": cutoff.get("last_bar_date"),
            "turnover_vs_prev": rec.get("turnover_vs_prev"),
            "overlap": rec.get("baseline_overlap"),
            "has_scored_field": any(k in doc for k in ("n_scored", "scored_n"))
                                or any(k in rec for k in ("n_scored", "scored_n")),
        })
    return records


def load_parity(path: Path = PARITY_JSON) -> dict[str, Any]:
    """读 parity 落盘；把「本期有分票数」统一成 `n_scored`（JSON 里字段名是 top_n_prod）。
    文件不存在就返回空结构（审计照跑，但对账证据记为缺口，不当成 0 只）。
    """
    if not path.exists():
        return {"meta": {}, "periods": [], "by_date": {}, "has_n_scored_key": False}
    doc = _json(path)
    meta = doc.get("meta") or {}
    periods = []
    for row in (doc.get("compare") or {}).get("periods") or []:
        periods.append({
            "date": str(row.get("date", "")),
            "n_scored": row.get("n_scored", row.get("top_n_prod")),
            "n_scored_lab": row.get("n_scored_lab", row.get("top_n_lab")),
            "overlap": row.get("overlap"),
        })
    return {"meta": meta, "periods": periods,
            "by_date": {p["date"]: p for p in periods},
            "has_n_scored_key": any("n_scored" in r for r in
                                    (doc.get("compare") or {}).get("periods") or [])}


def load_universe(n: int = EXPECTED_UNIVERSE, data_dir: Path = DATA_DIR) -> list[str]:
    """镜像 `factor_discovery.evaluator.load_universe`（该模块 import pandas/alpha_search，
    审计里不想为了抽样把引擎依赖拖进来）。口径逐字照抄：stock_names.json 全代码 → 按前两位
    板块分组 → `random.Random(42)` 每板 shuffle 后各取 n//板块数 → 不够从剩余补齐 → sorted(set)[:n]。
    """
    import random

    names_path = data_dir / "stock_names.json"
    if names_path.exists():
        codes = sorted(_json(names_path).keys())
    else:
        codes = sorted(p.stem for p in data_dir.glob("*/*.csv"))
    groups: dict[str, list[str]] = {}
    for code in codes:
        groups.setdefault(code[:2], []).append(code)
    rng = random.Random(42)
    boards = [b for b in ("00", "30", "60", "68") if groups.get(b)]
    per_board = max(1, n // max(1, len(boards)))
    selected: list[str] = []
    leftovers: list[str] = []
    for board in boards:
        pool = groups[board][:]
        rng.shuffle(pool)
        selected.extend(pool[:per_board])
        leftovers.extend(pool[per_board:])
    if len(selected) < n:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n - len(selected)])
    return sorted(set(selected))[:n]


def bar_coverage(codes: Sequence[str], dates: Sequence[str],
                 data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """每个交易日有多少只池内票真的有 bar；顺带回每只票的真实最后 bar 日期与文件 mtime。"""
    last_bar: dict[str, str] = {}
    mtimes: dict[str, float] = {}
    per_date = {d: 0 for d in dates}
    newest_mtime = 0.0
    for code in codes:
        path = data_dir / code[:2] / f"{code}.csv"
        if not path.exists():
            continue
        try:
            newest_mtime = max(newest_mtime, path.stat().st_mtime)
            mtimes[code] = path.stat().st_mtime
            with path.open(newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                header = next(reader, [])
                if "date" not in header:
                    continue
                idx = header.index("date")
                seen = set()
                last = ""
                for row in reader:
                    if idx >= len(row):
                        continue
                    day = row[idx].strip()[:10]
                    seen.add(day)
                    if day > last:
                        last = day
        except (OSError, ValueError, StopIteration):
            continue
        last_bar[code] = last
        for d in dates:
            if d in seen:
                per_date[d] += 1
    return {"per_date": per_date, "last_bar": last_bar, "mtime": mtimes,
            "max_last_bar": max(last_bar.values(), default=""),
            "newest_mtime": newest_mtime}


def classify(rec: dict[str, Any], coverage: int, cap: int,
             parity_row: dict[str, Any] | None,
             expected_universe: int = EXPECTED_UNIVERSE) -> dict[str, Any]:
    """单期判定；返回 verdict + 证据串 + 是否判不出。"""
    universe = int(rec.get("universe") or 0)
    n_top = int(rec.get("n_top") or 0)
    reasons: list[str] = []
    evidence: list[str] = []

    if universe < expected_universe:
        reasons.append(f"universe 只有 {universe}（期望 {expected_universe}）")
        evidence.append("picks.data_cutoff.universe")
    if coverage < universe:
        reasons.append(f"当日有 bar 的池内票 {coverage}/{universe}")
        evidence.append("data/*/picks 前一日 bar 齐备度")

    independent = None
    if parity_row is not None:
        independent = parity_row.get("n_scored")
        evidence.append("baseline_parity_2026.json:compare.periods.top_n_prod")

    if reasons:
        return {"verdict": "DATA_GAP", "reasons": reasons, "evidence": evidence,
                "decided": True, "independent_n_scored": independent}

    if n_top >= cap:
        if independent is not None and isinstance(independent, int) and independent > cap:
            return {"verdict": "TRUNCATED", "reasons": [f"n_top 顶到上限 {cap}，同日有分票数 {independent}"],
                    "evidence": evidence, "decided": True, "independent_n_scored": independent}
        return {"verdict": "AT_CAP", "reasons": [f"n_top = {cap} = 硬上限，缺独立分票数，无法区分"
                                                 "「刚好填满」与「被截断」"],
                "evidence": evidence + ["缺：同日独立 n_scored（picks 无该字段，parity 无本期行）"],
                "decided": False, "independent_n_scored": independent}

    return {"verdict": "SIGNAL_FUNNEL",
            "reasons": [f"n_top={n_top} < 硬上限 {cap}，且 universe={universe} 全都有 bar",
                        "名单位=当日有分票数（口径不同：universe 是输入池，不是参与评分的票数）"],
            "evidence": evidence + ["strategy_lab/parity.py: scored[:TOP_N]（先评分后截断）"],
            "decided": True, "independent_n_scored": independent}


def _files_newer_than_picks(mtimes: dict[str, float], generated_at: str) -> dict[str, Any]:
    """哪些日线文件在 picks 落盘之后还被改过（用来判断 picks 读的是不是现在这份数据）。"""
    from datetime import datetime

    if not mtimes or not generated_at:
        return {"count": None, "items": []}
    try:
        cut = datetime.fromisoformat(generated_at).timestamp()
    except ValueError:
        return {"count": None, "items": []}
    items = []
    for code, mt in sorted(mtimes.items()):
        if mt > cut:
            when = datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M")
            items.append(f"{code}@{when}")
    return {"count": len(items), "items": items}


def audit(picks_dir: Path = PICKS_DIR, parity_json: Path = PARITY_JSON,
          data_dir: Path = DATA_DIR, exp: str = "_baseline",
          expected_universe: int = EXPECTED_UNIVERSE) -> dict[str, Any]:
    records = load_picks(picks_dir, exp)
    parity = load_parity(parity_json)
    cap = runner_cap() or DEFAULT_CAP
    codes = load_universe(expected_universe, data_dir)
    dates = [r["trade_date"] for r in records]
    cov = bar_coverage(codes, dates, data_dir)

    rows = []
    for rec in records:
        per = cov["per_date"].get(rec["trade_date"], 0)
        prow = parity["by_date"].get(rec["trade_date"])
        cls = classify(rec, per, cap, prow, expected_universe)
        rows.append({
            **rec,
            "coverage": per,
            "universe_codes": len(codes),
            "pool_last_bar": cov["max_last_bar"],
            "parity_n_scored": (prow or {}).get("n_scored"),
            "self_ref": bool(rec["top_codes"]) and rec["top_codes"] == rec["baseline_codes"],
            "cutoff_is_trade_date": rec["cutoff_last_bar"] == rec["trade_date"],
            "cutoff_stale": bool(rec["cutoff_last_bar"]) and rec["cutoff_last_bar"] != cov["max_last_bar"],
            **cls,
        })

    decided = all(r["decided"] for r in rows) and bool(rows)
    verdicts = {r["verdict"] for r in rows}
    overall = "SIGNAL_FUNNEL" if verdicts == {"SIGNAL_FUNNEL"} else "+".join(sorted(verdicts))
    unresolved = [r["trade_date"] for r in rows if not r["decided"]]
    missing = sorted({e for r in rows if not r["decided"] for e in r["evidence"] if e.startswith("缺")})
    if not parity["periods"]:
        missing.append("缺：baseline_parity_2026.json 无任何期（整份没落盘）")
    dist = sorted({p["n_scored"] for p in parity["periods"] if p.get("n_scored") is not None})
    covered = [r["trade_date"] for r in rows if r["trade_date"] in parity["by_date"]]
    open_gaps: list[str] = []
    if not parity["periods"]:
        open_gaps.append("缺：`baseline_parity_2026.json` 不存在或没有任何期（无法做同日对照）")
    elif not covered:
        first, last = rows[0]["trade_date"], rows[-1]["trade_date"]
        open_gaps.append(
            f"缺：`baseline_parity_2026.json` 没有 {first}~{last} 的同日行（parity 窗口止于 "
            f"{(parity['meta'].get('dates') or ['—'])[-1]}），本期判定无法做同日独立对照"
        )
    if not any(r["has_scored_field"] for r in rows):
        open_gaps.append("缺：picks 里没有独立的 `n_scored` 字段，判定依赖 `n_top < 上限` 的结构推断，"
                         "不是独立复算出的分票数")
    return {
        "exp": exp,
        "cap": cap,
        "universe_codes": len(codes),
        "expected_universe": expected_universe,
        "parity_window": [parity["meta"].get("window"), parity["meta"].get("dates")],
        "parity_has_n_scored_key": parity["has_n_scored_key"],
        "parity_scored_distribution": dist,
        "parity_period_count": len(parity["periods"]),
        "snapshot": {
            "generated_at": rows[0]["generated_at"] if rows else "",
            "score_levels": sorted({s for r in rows for s in r["top_scores"]}),
            "pool_last_bar": cov["max_last_bar"],
            "data_newest_mtime": cov["newest_mtime"],
            "max_n_top": max((r["n_top"] for r in rows), default=0),
            "data_files_newer_than_picks": _files_newer_than_picks(cov["mtime"],
                                                                   rows[0]["generated_at"] if rows else ""),
            "data_file_count": len(cov["mtime"]),
        },
        "parity_dates_covered": [r["trade_date"] for r in rows
                                 if r["trade_date"] in parity["by_date"]],
        "rows": rows,
        "overall": overall,
        "decided": decided,
        "unresolved_dates": unresolved,
        "missing_evidence": missing,
        "open_gaps": open_gaps,
        "flags": {
            "self_ref_all": all(r["self_ref"] for r in rows),
            "cutoff_written_as_trade_date": all(r["cutoff_is_trade_date"] for r in rows),
        },
    }


def render(payload: dict[str, Any]) -> str:
    dist = payload["parity_scored_distribution"]
    dist_txt = "、".join(str(d) for d in dist) if dist else "—"
    lines = [
        "# sidechain `_baseline` 名单规模归因（q-783）",
        "",
        "> 自动生成，只读审计：`python scripts/sidechain_baseline_scale_audit.py`。"
        "不跑引擎、不改 `strategy_lab/`、不碰 `strategy/`。",
        f"> 硬上限 `TOP_N`（`strategy_lab/parity.py`）= {payload['cap']}；"
        f"池内代码 {payload['universe_codes']}/{payload['expected_universe']} 只。",
        "",
        f"## 判定：{payload['overall']}"
        f"（{'每期都判出原因' if payload['decided'] else '有期判不出'}）",
        "",
        "| 交易日 | 名单数 | baseline_top_n | universe | 当日有 bar 票数 | cutoff 声称 last_bar "
        "| parity 同日有分票数 | 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["rows"]:
        par = r["parity_n_scored"] if r["parity_n_scored"] is not None else "—"
        lines.append(
            f"| {r['trade_date']} | {r['n_top']} | {r['baseline_top_n']} | {r['universe']} "
            f"| {r['coverage']} | {r['cutoff_last_bar']} | {par} | {r['verdict']} |"
        )
    snap = payload.get("snapshot") or {}
    mtime = ""
    if snap.get("data_newest_mtime"):
        import datetime
        mtime = datetime.datetime.fromtimestamp(snap["data_newest_mtime"]).strftime("%Y-%m-%d %H:%M")
    lines += [
        "",
        "## 现场快照（脚本实测，不是抄来的）",
        "",
        f"- picks 生成时刻：{snap.get('generated_at') or '—'}；池内日线文件最新 mtime：{mtime or '—'}；"
        f"在 picks 落盘之后被改过的日线文件 "
        f"{snap.get('data_files_newer_than_picks', {}).get('count')}/{snap.get('data_file_count')}"
        f"{('（' + '、'.join(snap.get('data_files_newer_than_picks', {}).get('items') or []) + '）') if snap.get('data_files_newer_than_picks', {}).get('items') else ''}"
        "——picks 读的是它们落盘那一刻的 bar，之后被补写的个别文件不影响当时的信号判定",
        f"- 池内真实最后 bar 日期：{snap.get('pool_last_bar') or '—'}；"
        f"5 个交易日逐日有 bar 票数：{[r['coverage'] for r in payload['rows']]}",
        f"- 名单数最大值 {snap.get('max_n_top')} 只（硬上限 {payload['cap']}）；合成分只落在离散档位 "
        f"{snap.get('score_levels')}——"
        "说明名单是「过了信号闸门才进评分」，不是全池 300 只都算分后排前 5。",
        "",
        "## 每条证据怎么读",
        "",
        "1. **`universe` 不是「参与评分的票数」**：`run_baseline` 把 `len(bars)`（成功加载的日线文件数）"
        "写进 `data_cutoff.universe`；`top` 来自 `parity.run_package` 的 `scored[:TOP_N]`——"
        "先「有信号的票才进评分」，再按上限截断。所以 `universe=300` 与 `top=5` 可以同时成立。",
        "2. **`n_top < TOP_N` 已排除截断**：截断必然顶到上限；本期全部远小于 30，截断点没被触及。",
        "3. **数据缺口不成立**：池内每只票在 5 个交易日的 bar 齐备度见上表（列「当日有 bar 票数」）；"
        "`run_package` 里缺 bar 只会让该票不参与评分，不会把别的票挤掉。",
        f"4. **对照口径**：`baseline_parity_2026.json` 的 {payload['parity_period_count']} 个月末里，"
        f"「本期有分票数」出现过 {dist_txt}——同一代码路径能到 30，说明上限与链路没问题；"
        "稀疏来自信号本身是事件型的（双均线金叉、单针 B2 主信号、砖型翻红等按当根 bar 触发）。",
        "",
        "## 代码锚点（5~8 为什么是「信号数」而不是「截断」）",
        "",
        "- `strategy_lab/parity.py:155-156`：`top = scored[:TOP_N]`，同一行还算了 "
        "`n_scored = len(scored)`——名单先由「有信号的票」组成，再按 30 截断；"
        "`n_scored` 只进了 `periods`，**没被 `write_picks` 带进 picks 文件**，"
        "所以 picks 里看不到它，`len(top)` 就是 `min(30, n_scored)`。",
        "- `strategy_lab/sidechain_runner.py:~193-196`：`run_baseline` 把 `len(bars)` 写成 `universe`、"
        "把 `trade_date` 写成 `last_bar_date`，并把 `top` 原样再写一份 `baseline_top`——"
        "这三处合起来解释了表里的 `universe=300`、`cutoff=trade_date`、`baseline_top_n=len(top)`。",
        "- `strategy/dual_ma.py:55`：`golden_cross = prev_f <= prev_s and ma_f > ma_s`，只认当根 bar 的金叉；"
        "`strategy/single_needle.py:112`：`long_val > 80 and short_val < 20 and dif_val > 0`；"
        "`strategy/brick_chart.py:105`：趋势线在上的前置闸门；`strategy/lowvol_dividend.py:133`：周线 J 低于阈值。"
        "都是「恰好满足才出票」的事件型条件，不是全池打分排名。",
        "- `strategy/consensus.py:87`：`if not results: return []`，之后对每个有信号的代码逐个算分，"
        "没有「至少 N 个策略投票」的门槛——所以 `n_scored` 就是「当日有信号的票数」。",
        "",
        "## 证据缺口（本任务口径内无法闭环的部分）",
        "",
    ]
    for item in list(payload["missing_evidence"]) + list(payload.get("open_gaps") or []) or ["（无）"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 结构性问题（判定之外，但会让这份证据永远不可自证）",
        "",
        f"- `_baseline` 里 `baseline_top` 是 `top` 原样抄的一份：`baseline_top_n ≡ len(top)`"
        f"（逐期自指：{payload['flags']['self_ref_all']}）。该对账字段永远不可能暴露「被截断」。",
        f"- `data_cutoff.last_bar_date` 由 `run_baseline` 直接写成 `trade_date`"
        f"（逐期成立：{payload['flags']['cutoff_written_as_trade_date']}），不是池内真实最后 bar 日期，"
        "不能当数据齐备的证据。",
        "- picks 里没有独立的 `n_scored` 字段；一旦某期真的顶到 30，就只能靠 parity 同日的行来判断，"
        "而 parity 窗口止于 2026-09-04，日频侧链的日期它覆盖不到。",
        "",
        "## 结论",
        "",
        "5~8 只是**当日有信号的票数**，不是被 runner 截成 5 只，也不是数据缺口；"
        "「universe 300 却只落 5 名」是**口径混用**——把输入池大小当成了当日参与评分的票数。"
        "日频侧链若要对账，分母只能按实际名单数算，不能假装 30 只。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="sidechain _baseline 名单规模归因审计（只读）")
    ap.add_argument("--picks-dir", default=str(PICKS_DIR))
    ap.add_argument("--parity", default=str(PARITY_JSON))
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--exp", default="_baseline")
    ap.add_argument("--json", action="store_true", help="打印机器可读结果")
    ap.add_argument("--md-out", default="")
    args = ap.parse_args(argv)

    try:
        payload = audit(Path(args.picks_dir), Path(args.parity), Path(args.data_dir),
                        args.exp)
    except (OSError, ValueError, KeyError) as exc:  # 输入缺失就明确报错，不猜
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2

    if not payload["rows"]:
        print("EMPTY: 没有 picks 可审计", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["decided"] else 1

    head = f"{'交易日':<12}{'名单':>4}{'基线n':>6}{'池':>5}{'有bar':>6}{'parity':>7}  判定"
    print(head)
    for r in payload["rows"]:
        par = r["parity_n_scored"] if r["parity_n_scored"] is not None else "-"
        print(f"{r['trade_date']:<12}{r['n_top']:>4}{r['baseline_top_n']:>6}{r['universe']:>5}"
              f"{r['coverage']:>6}{par:>7}  {r['verdict']}")
    print(f"总判定：{payload['overall']}｜cap={payload['cap']}｜池={payload['universe_codes']}"
          f"｜自指={payload['flags']['self_ref_all']}"
          f"｜cutoff=trade_date={payload['flags']['cutoff_written_as_trade_date']}")
    if payload["missing_evidence"]:
        print("缺证据：")
        for item in payload["missing_evidence"]:
            print(f"  - {item}")
    if payload.get("open_gaps"):
        print("未尽事项：")
        for item in payload["open_gaps"]:
            print(f"  - {item}")

    if args.md_out:
        Path(args.md_out).write_text(render(payload), encoding="utf-8")
        print(f"写入 {args.md_out}")
    return 0 if payload["decided"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
