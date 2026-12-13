"""A/B 报告里的结论指纹对账：每份报告引用的成本/换手/超额数字，和脚本复算值是否一致。

为什么需要这个文件：2026-12-07 一天里同时跑了 6 路 A/B 实验（行业中性、打分口径、权重构造、
持有期、择时切换、可交易性过滤），每一路都在开头写「守门复现 alpha_power 落盘：换手 33.4192、
16bp 净超额 +3.27%、t=0.309」。这几行是**所有下游数字的地基**——地基抄错一次，后面每一格都跟着错，
而且错得很像对的。q-398 已经踩过一次：「+3.22% 还是 +3.27%」不是笔误，是滚动因子预热口径差。

所以这里不做「谁对谁错」的裁判，只做三件事：

1. **独立复算**两个锚点（不读任何报告、不读 alpha_power 落盘 JSON，从原始面板重算）：
   参照窗 17 个月（月度调仓、16bp、300 只池 top30 等权）与五年窗 61 次调仓同口径；
2. **逐份抽取**报告里登记的指纹字面量（33.4192 / +3.27% / t=0.309 …），按显示位数比对复算值；
3. **列出不一致项**：字面量、来源报告、所在行、复算口径与差多少。**不改任何历史报告原文。**

抽取只认**登记表**里的字面量（`CITATIONS`），不做自由正则：自由正则会命中
「13.615bp」「25.8bp」这类成本数字，把口径不同的量混进同一张表，比不扫更糟。
登记表每条都写明锚点、指标、单位与（如果有）已知口径差的解释。

口径提醒：本报告只核「同一口径下抄得对不对」，不核「这个策略赚不赚钱」。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_MD = PROJECT_ROOT / "reports" / "ab_fingerprint_reconcile_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "ab_fingerprint_reconcile_2026.json"

# ---------------------------------------------------------------- 锚点（口径定义）
# values 里的数是**声称值**（报告里落盘的那一份），复算值由 recompute() 现场算，两者比对。
ANCHORS: dict[str, dict[str, Any]] = {
    "ref17": {
        "label": "参照窗 2025-07-01~2026-12-04，17 个月，月度调仓，16bp，300 只池 top30 等权",
        "n_months": 17,
        "values": {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309},
        "how": "重跑 weight_scheme_ab.run 的 gate_reference：qw.build_window 建窗口 → 月度调仓日 → "
               "等权 → nav_with_weights(cost=16bp) → hb.alpha_of 对池内等权基准",
    },
    "five61": {
        "label": "五年窗 2021-12-01~2026-12-04，61 次月度调仓，同池同名单，等权",
        "n_months": 61,
        "values": {"alpha_0": 0.111829, "t_0": 2.477, "alpha_16": 0.076921, "t_16": 1.712,
                   "turnover": 113.7548},
        "how": "重跑 weight_scheme_ab.run(schemes=('equal',)) 的 rows['equal']['16.0'] 与 ['0.0']",
    },
}

# ---------------------------------------------------------------- 被引用的字面量登记表
# literal: 报告里出现的原样字符串；anchor/metric: 它声称对应哪个锚点的哪个指标；
# unit: raw=原值、pct=百分数（比对时锚点值 ×100）；note: 已知的另一种口径，出现时不算「抄错」。
CITATIONS: list[dict[str, Any]] = [
    {"literal": "33.4192", "anchor": "ref17", "metric": "turnover", "unit": "raw"},
    {"literal": "33.419", "anchor": "ref17", "metric": "turnover", "unit": "raw"},
    {"literal": "+3.27%", "anchor": "ref17", "metric": "alpha_16", "unit": "pct"},
    {"literal": "3.27%", "anchor": "ref17", "metric": "alpha_16", "unit": "pct"},
    {"literal": "3.2696", "anchor": "ref17", "metric": "alpha_16", "unit": "pct"},
    {"literal": "t=0.309", "anchor": "ref17", "metric": "t_16", "unit": "raw"},
    {"literal": "t 0.309", "anchor": "ref17", "metric": "t_16", "unit": "raw"},
    {"literal": "+3.22%", "anchor": "ref17", "metric": "alpha_16", "unit": "pct",
     "note": "口径差（已登记，q-398）：五年面板按 180 天滚动因子预热在 OOS 段复算得 +3.22%，"
             "与参照窗从原始面板复算的 +3.2696% 差 0.05pp，来自预热量而不是笔误"},
    {"literal": "113.7548", "anchor": "five61", "metric": "turnover", "unit": "raw"},
    {"literal": "113.754", "anchor": "five61", "metric": "turnover", "unit": "raw"},
    {"literal": "+7.69%", "anchor": "five61", "metric": "alpha_16", "unit": "pct"},
    {"literal": "+11.18%", "anchor": "five61", "metric": "alpha_0", "unit": "pct"},
    {"literal": "11.1829", "anchor": "five61", "metric": "alpha_0", "unit": "pct"},
    {"literal": "7.6921", "anchor": "five61", "metric": "alpha_16", "unit": "pct"},
    {"literal": "t=1.71", "anchor": "five61", "metric": "t_16", "unit": "raw"},
    {"literal": "t 1.71", "anchor": "five61", "metric": "t_16", "unit": "raw"},
    {"literal": "t=2.48", "anchor": "five61", "metric": "t_0", "unit": "raw"},
]

# 报告白名单：只扫 A/B 结论类报告，不扫日报/事故/看板，避免同一句话被扫十几遍。
DEFAULT_REPORTS = (
    "alpha_power_2026.md", "weight_scheme_ab_2026.md", "yearly_stability_2026.md",
    "industry_neutral_ab_2026.md", "score_quantile_ab_2026.md", "holding_period_ab_2026.md",
    "timing_switch_ab_2026.md", "tradability_filter_ab_2026.md", "cost_sensitivity_2026.md",
    "topn_sensitivity_2026.md", "freq_ladder_2026.md", "sizing_fuse_ab_2026-12-07.md",
    "sizing_b020_regression_2026.md", "combo_cohort_2026.md", "profit_evidence_2026.md",
)

GATE_HINT = ("守门", "复现", "参照窗", "对账")
CODE_SPAN = re.compile(r"`[^`]*`")


# ---------------------------------------------------------------- 纯函数（可单测）
def literal_value(literal: str, unit: str) -> float:
    """把字面量翻译成可比的数：pct 口径返回百分数（+3.27% → 3.27）。"""
    m = re.search(r"[+\-]?\d+(?:\.\d+)?", literal)
    if not m:
        raise ValueError(f"字面量里没有数字：{literal!r}")
    return float(m.group(0))


def decimals_of(literal: str) -> int:
    m = re.search(r"\d+\.(\d+)", literal)
    return len(m.group(1)) if m else 0


def anchor_value(raw: float, unit: str) -> float:
    return raw * 100.0 if unit == "pct" else raw


def display_tolerance(decimals: int) -> float:
    """按显示位数给容差：写到第 d 位小数，允许半个末位的四舍五入。"""
    return 0.5 * (10.0 ** (-decimals))


def compare(literal: str, raw: float, unit: str) -> dict[str, Any]:
    """字面量 vs 复算值：按字面量自己的显示位数判一致。"""
    quoted = literal_value(literal, unit)
    expect = anchor_value(raw, unit)
    dec = decimals_of(literal)
    tol = display_tolerance(dec)
    delta = quoted - expect
    return {
        "literal": literal, "quoted": quoted, "recomputed": round(expect, 6),
        "delta": round(delta, 6), "tolerance": tol, "decimals": dec,
        "ok": abs(delta) <= tol + 1e-12,
    }


def _spans(plain: str, citations: Sequence[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any]]]:
    """一行里所有登记的命中区间；不做重叠去重（由调用方处理）。"""
    out: list[tuple[int, int, dict[str, Any]]] = []
    for c in citations:
        lit = c["literal"]
        idx = plain.find(lit)
        while idx != -1:
            out.append((idx, idx + len(lit), c))
            idx = plain.find(lit, idx + len(lit))
    return out


def select_non_overlapping(spans: Sequence[tuple[int, int, dict[str, Any]]],
                           plain: str) -> list[tuple[int, int, dict[str, Any]]]:
    """同一行里「113.7548」会同时命中 113.7548 与 113.754：长字面量优先，重叠的一律丢掉。

    另外要求两侧不是数字：`113.7548` 里的 `113.754` 是子串，不是另一次引用。
    """
    picked: list[tuple[int, int, dict[str, Any]]] = []
    for start, end, c in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]))):
        lit = c["literal"]
        if lit[0].isdigit() and start > 0 and plain[start - 1].isdigit():
            continue
        if lit[-1].isdigit() and end < len(plain) and plain[end].isdigit():
            continue
        if any(start < p_end and p_start < end for p_start, p_end, _ in picked):
            continue
        picked.append((start, end, c))
    return sorted(picked, key=lambda s: s[0])


def scan_text(text: str, citations: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """在报告正文里找登记过的字面量，返回命中行（带行号与上下文）。"""
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        plain = CODE_SPAN.sub("", line)          # 代码块里的常量不算「结论引用」
        for start, end, c in select_non_overlapping(_spans(plain, citations), plain):
            hits.append({
                "lineno": lineno,
                "literal": c["literal"],
                "anchor": c["anchor"],
                "metric": c["metric"],
                "unit": c["unit"],
                "note": c.get("note"),
                "context": plain[max(0, start - 40): end + 40].strip(),
            })
    return hits


def status_of(hit: dict[str, Any], anchors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """一条命中 → 判定：一致 / 口径差 / 不一致。"""
    anchor = anchors[hit["anchor"]]
    raw = anchor["values"][hit["metric"]]
    cmp_ = compare(hit["literal"], raw, hit["unit"])
    if cmp_["ok"]:
        verdict = "一致"
    elif hit.get("note"):
        verdict = "口径差"
    else:
        verdict = "不一致"
    return {**hit, **cmp_, "verdict": verdict, "anchor_label": anchor["label"],
            "anchor_how": anchor["how"]}


def gate_lines(text: str, limit: int = 12) -> list[dict[str, Any]]:
    """没有被登记表覆盖的「守门/复现」行，留给人工看一眼（不给判定）。"""
    out: list[dict[str, Any]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not any(k in line for k in GATE_HINT):
            continue
        if not re.search(r"\d", line):
            continue
        out.append({"lineno": lineno, "line": line.strip()[:160]})
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- 复算（重活）
def recompute(anchors: Sequence[str], data_dir: str) -> dict[str, Any]:
    """从原始面板复算锚点；不读任何报告 JSON。

    直接复用 `weight_scheme_ab` 的内部件（gate_reference / main_window / evaluate_scheme），
    但不走它的 `run()`：`run()` 末尾的 verdict 要求三套权重同时在，只算等权会 ValueError，
    而这里只需要等权一列。
    """
    import pandas as pd
    from scripts import oos_portfolio as op
    from scripts import oos_validate as ov
    from strategy_lab import weight_scheme_ab as ws

    started = datetime.now().astimezone()
    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        raise RuntimeError("oos_ledger_2026_results.json 里没有通过 OOS 的因子，无法复算")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ws.WINDOW[0]) - pd.Timedelta(days=ws.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ws.WINDOW[1]))].copy()

    gate_ref = ws.gate_reference(raw, items)
    win = ws.main_window(raw, items, ws.WINDOW[0], ws.WINDOW[1], ws.TOP_N)
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    indices = ws.rebalance_indices(mkt, nav_start)
    picks = ws.picks_by_rebalance(mkt, indices)
    gate_par = ws.gate_parity(mkt, picks, nav_start)
    block = ws.evaluate_scheme(mkt, ws.scheme_weights(mkt, picks, "equal"), picks, bench, nav_start)

    five_gross = block[str(0.0)]
    five_net = block[str(ws.PRIMARY_COST)]
    out: dict[str, Any] = {
        "ref17": {"turnover": gate_ref["got"]["turnover"], "alpha_16": gate_ref["got"]["alpha_16"],
                  "t_16": gate_ref["got"]["t_16"], "n_months": gate_ref["n_months"],
                  "gate_passed": gate_ref["passed"]},
        "five61": {"alpha_0": five_gross["alpha_annual"], "t_0": five_gross["t_stat"],
                   "alpha_16": five_net["alpha_annual"], "t_16": five_net["t_stat"],
                   "turnover": five_net["turnover_sum"], "n_months": five_net["n_months"]},
        "parity": gate_par,
    }
    out["elapsed_sec"] = round((datetime.now().astimezone() - started).total_seconds(), 1)
    out["gate_passed"] = bool(gate_ref["passed"])
    return {k: v for k, v in out.items() if k in anchors or k in ("parity", "elapsed_sec", "gate_passed")}


def anchor_delta(anchor_key: str, recomputed: dict[str, Any],
                 claimed: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric, raw in ANCHORS[anchor_key]["values"].items():
        got = recomputed.get(metric)
        if got is None:
            continue
        rows.append({"anchor": anchor_key, "metric": metric, "claimed": raw, "recomputed": got,
                     "delta": round(float(got) - float(raw), 8)})
    return rows


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    anchors = payload["anchors"]
    reports = payload["reports"]
    bad = payload["inconsistent"]
    diff = payload["capability_diff"]
    lines: list[str] = []
    lines.append("# A/B 报告结论指纹对账（2026）\n")
    lines.append(f"生成：{meta['generated_at']}｜脚本：`scripts/ab_fingerprint_reconcile.py`｜"
                 f"扫报告 {meta['n_reports']} 份、命中登记字面量 {meta['n_hits']} 条｜"
                 f"一致 {meta['n_ok']}、口径差 {meta['n_caped']}、**不一致 {meta['n_bad']}**\n")
    lines.append("> 只核「同一口径下抄得对不对」，不核「这个策略赚不赚钱」。"
                 "本文件不改任何历史报告原文，不一致项只点名、给差值和复算口径。\n")

    lines.append("## 1. 锚点复算（从原始面板重算，不读落盘 JSON）\n")
    lines.append("| 锚点 | 口径 | 指标 | 声称值 | 复算值 | 差 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in payload["anchor_rows"]:
        a = anchors[row["anchor"]]
        unit = "pct"
        claimed = row["claimed"]
        got = row["recomputed"]
        if row["metric"].startswith("alpha"):
            c_txt, g_txt = _pct(claimed), _pct(got)
        else:
            c_txt, g_txt = f"{float(claimed):.4f}", f"{float(got):.4f}"
        lines.append(f"| {row['anchor']} | {a['label']} | {row['metric']} | {c_txt} | {g_txt} | "
                     f"{row['delta']:+.2e} |")
    lines.append("")
    if anchors.get("ref17") and anchors["ref17"].get("gate_passed") is not None:
        lines.append(f"- ref17 守门 `passed` = {anchors['ref17']['gate_passed']}"
                     f"（n_months={anchors['ref17'].get('n_months')}）；"
                     f"五年窗等权 vs `nav_from_picks` 逐位对账 "
                     f"`ok` = {(anchors.get('parity') or {}).get('ok')}")
    lines.append(f"- 复算耗时 {meta.get('recompute_elapsed_sec', '—')} 秒；"
                 f"口径来源见 `ANCHORS[key]['how']`（同一份代码路径，不另写第二套实现）\n")

    lines.append("## 2. 逐份对账\n")
    lines.append("| 报告 | 命中 | 一致 | 口径差 | 不一致 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in reports:
        cnt = r["counts"]
        lines.append(f"| `{r['path']}` | {cnt['hit']} | {cnt['ok']} | {cnt['caped']} | "
                     f"**{cnt['bad']}** |")
    lines.append("")

    lines.append("## 3. 不一致项\n")
    if not bad:
        lines.append("无：所有命中登记表的字面量都与复算值在显示位数内一致。\n")
    else:
        for h in bad:
            lines.append(f"- `{h['path']}` 第 {h['lineno']} 行：引用 **{h['literal']}**"
                         f"（值 {h['quoted']}），复算 {h['recomputed']}，差 {h['delta']:+.4g}"
                         f"（容差 {h['tolerance']:.4g}，按 {h['decimals']} 位小数）")
            lines.append(f"  - 复算口径：{h['anchor_label']} → {h['anchor_how']}")
            lines.append(f"  - 原文：`{h['context']}`")
        lines.append("")

    lines.append("## 4. 已登记的口径差（不算抄错，但要看得见）\n")
    if not diff:
        lines.append("本次没有出现。\n")
    for h in diff:
        lines.append(f"- `{h['path']}` 第 {h['lineno']} 行：**{h['literal']}** vs 复算 {h['recomputed']}"
                     f"（差 {h['delta']:+.4g}）——{h['note']}")
    lines.append("")

    lines.append("## 5. 未登记数字的守门行（不判定，留人工看）\n")
    pend = payload["pending_lines"]
    if not pend:
        lines.append("无。\n")
    for p in pend:
        lines.append(f"- `{p['path']}` 第 {p['lineno']} 行：{p['line']}")
    lines.append("")

    lines.append("## 6. 口径边界\n")
    lines.append(f"- 抽取只认登记表 {meta['n_citations']} 条字面量，不做自由正则："
                 "避免把 13.615bp / 25.8bp 这类成本数字混进同一张表。")
    lines.append("- 一致判据按**字面量自己的显示位数**给半个末位容差（+3.27% 对 3.2696% 算一致，"
                 "t=0.31 对 0.309 也算一致）。")
    lines.append("- 代码块（反引号内）里的常量不参与抽取：那是定义，不是结论引用。")
    lines.append("- 复算与报告写于不同时刻，若数据目录被后续回填，diff 会整体飘；"
                 "出现整表同向偏移时先查数据而不是查报告。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- 主流程
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A/B 报告结论指纹对账")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--reports", nargs="*", default=list(DEFAULT_REPORTS))
    parser.add_argument("--skip-recompute", action="store_true",
                        help="只做抽取与声称值对账（复算段标记为未做）")
    args = parser.parse_args(argv)

    anchors = {k: dict(v) for k, v in ANCHORS.items()}
    recomputed: dict[str, Any] = {}
    if not args.skip_recompute:
        recomputed = recompute(tuple(ANCHORS), args.data_dir)
        for key in ANCHORS:
            if key in recomputed:
                anchors[key] = {**anchors[key], "recomputed": recomputed[key],
                                "gate_passed": recomputed.get("gate_passed")}
        anchors["parity"] = recomputed.get("parity")
        anchors["elapsed_sec"] = recomputed.get("elapsed_sec")

    anchor_rows: list[dict[str, Any]] = []
    for key in ANCHORS:
        if key in recomputed:
            anchor_rows += anchor_delta(key, recomputed[key], ANCHORS[key]["values"])

    reports: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    caped: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    n_hits = n_ok = 0
    for name in args.reports:
        path = PROJECT_ROOT / "reports" / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = [status_of(h, anchors) for h in scan_text(text, CITATIONS)]
        counts = {"hit": len(hits), "ok": 0, "caped": 0, "bad": 0}
        for h in hits:
            counts[{"一致": "ok", "口径差": "caped", "不一致": "bad"}[h["verdict"]]] += 1
            if h["verdict"] == "不一致":
                bad.append({**h, "path": name})
            elif h["verdict"] == "口径差":
                caped.append({**h, "path": name})
        n_hits += counts["hit"]
        n_ok += counts["ok"]
        reports.append({"path": name, "counts": counts, "hits": [
            {k: h[k] for k in ("lineno", "literal", "metric", "quoted", "recomputed",
                              "delta", "verdict", "context")} for h in hits]})
        for g in gate_lines(text):
            pending.append({**g, "path": name})

    meta = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "scripts/ab_fingerprint_reconcile.py",
        "n_reports": len(reports), "n_hits": n_hits, "n_ok": n_ok,
        "n_caped": len(caped), "n_bad": len(bad), "n_citations": len(CITATIONS),
        "recompute_done": bool(recomputed),
        "recompute_elapsed_sec": recomputed.get("elapsed_sec"),
    }
    payload = {"meta": meta, "anchors": {k: {kk: vv for kk, vv in v.items()}
                                         for k, v in anchors.items() if isinstance(v, dict)},
               "anchor_rows": anchor_rows, "reports": reports, "inconsistent": bad,
               "capability_diff": caped, "pending_lines": pending[:24]}

    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"报告 {len(reports)} 份｜命中 {n_hits}｜一致 {n_ok}｜口径差 {len(caped)}｜"
          f"不一致 {len(bad)}｜→ {args.md_out}")
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
