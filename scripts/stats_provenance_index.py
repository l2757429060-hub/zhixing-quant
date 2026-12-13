#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计口径索引：把 reports/*.json 里的 t / IR / n_months 抽成可对账的一页表。

同一个 t=0.309、IR=0.26、n_months=17 在报告间反复引用，但「t 是月频还是日频」
「IR 年化了没有」「n_months 数的是样本月数还是窗口参数」每次都要翻脚本才说清。
口径混用不会报错，只会让结论在两次引用之间悄悄变形。本脚本只读，三件事：
1. 抽取 文件 + JSON 路径 + 值 + 区间（windows.<key> / window / meta.window / 文件唯一窗口）；
2. 校验 同一节点 t、IR、n_months 的自洽：t = SR_m*√n，IR = SR_m*k，
   k≈√12 → IR 年化；k≈1 → 未年化；其它 → 不可比（疑似日频 t 配月度 n）；
3. 汇总成口径签名 + 跨区间字段，任一节点不可比即 rc=1（给后续 tick 当闸门）。

用法：python scripts/stats_provenance_index.py [--check] [--reports-dir X --json-out Y --md-out Z]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(ROOT, "reports")
DEFAULT_JSON = os.path.join(ROOT, "reports", "stats_provenance_2026.json")
DEFAULT_MD = os.path.join(ROOT, "reports", "stats_provenance_2026.md")

# 明确不是 t 统计量的字段（名字像但语义不同）
T_EXCLUDE = {
    "t_passed", "t_detail", "tiers", "tier", "turnover", "turnover_sum",
    "turnover_budget", "turn", "turns", "trades", "trials",
}
# 派生 t：差值/配对/自助的 t，量纲是「两臂之差」，不能与水平 t 同表比较
T_DERIVED_NAMES = {"delta_t", "paired_t", "t_boot", "t_diff", "t_delta", "paired_t_stat"}
T_DERIVED_PARENTS = {"spread", "spread_indep", "entered", "dropped", "delta", "diff", "ab"}
IR_KEYS = {"ir", "info_ratio"}
N_MONTHS_KEYS = {"n_months", "months", "n_month", "n_obs_months", "month_count"}
# 不是样本月数：功效计算的目标月数 / 最少月数
N_MONTHS_EXCLUDE = {"required_months", "needed_months", "target_months", "months_required",
                    "months_needed", "min_months", "breakeven_months"}

ANNUAL_K = math.sqrt(12.0)
K_ANNUAL_TOL = (3.2, 3.75)     # √12 附近
K_RAW_TOL = (0.85, 1.25)       # 未年化附近


def classify_key(key: str, parent: str = "") -> Optional[str]:
    """把字段名认领成 t / t_derived / ir / n_months，其余返回 None。"""
    if not isinstance(key, str):
        return None
    low = key.strip().lower()
    if not low:
        return None
    if low in T_EXCLUDE:
        return None
    if low in N_MONTHS_EXCLUDE:
        return None
    if low in IR_KEYS or low.startswith("ir_") or low.endswith("_ir") or "info_ratio" in low:
        return "ir"
    if low in N_MONTHS_KEYS or low.endswith("_months") or "n_months" in low:
        return "n_months"
    is_t_name = low == "t" or low.startswith("t_") or low.endswith("_t") or "t_stat" in low
    if is_t_name:
        if (low in T_DERIVED_NAMES or parent.strip().lower() in T_DERIVED_PARENTS
                or any(tag in low for tag in ("diff", "delta", "paired", "boot"))):
            return "t_derived"
        return "t"
    return None


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


@dataclass
class Entry:
    file: str
    path: str
    kind: str
    key: str
    value: float
    span: Optional[List[str]] = None


@dataclass
class Triple:
    file: str
    path: str
    span: Optional[List[str]]
    n_key: str
    n: float
    t_key: str
    t: float
    ir_key: str
    ir: float
    k: Optional[float]
    verdict: str          # annualized / raw / sign_flip / incomparable / degenerate
    t_implied: Optional[float]
    rel_diff: Optional[float]
    span_months: Optional[int] = None   # 声明区间按自然月算有多长
    span_gap: Optional[int] = None      # n_months 与区间月数的差

    @property
    def signature(self) -> Tuple[str, str, str, str]:
        return (self.t_key, self.ir_key, self.n_key, self.verdict)


def _valid_window(w: Any) -> bool:
    return isinstance(w, list) and len(w) == 2 and all(isinstance(x, str) for x in w) and bool(w[0])


def collect_windows(obj: Any, out: List[List[str]]) -> None:
    """把一份报告里出现的所有 window（含 windows.<key>.window / meta.window）收齐。"""
    if isinstance(obj, dict):
        w = obj.get("window")
        if _valid_window(w):
            out.append([w[0], w[1]])
        for k, v in obj.items():
            collect_windows(v, out)
    elif isinstance(obj, list):
        for v in obj[:50]:
            collect_windows(v, out)


def find_span(obj: Dict[str, Any], ancestors: List[Dict[str, Any]], path: str,
              file_default: Optional[List[str]]) -> Optional[List[str]]:
    """区间优先级：路径作用域匹配的 windows.<key> > 最近祖先的 window/ meta.window > 文件唯一 window。"""
    comps = {p.split("[")[0] for p in path.split(".") if p}
    dicts = [x for x in ancestors if isinstance(x, dict)]
    if isinstance(obj, dict):
        dicts.append(obj)

    # 1) 多窗口文件：windows.<key>.window，且 key 出现在本条路径里
    for a in reversed(dicts):
        wins = a.get("windows")
        if isinstance(wins, dict):
            for key, val in wins.items():
                if isinstance(val, dict) and key in comps and _valid_window(val.get("window")):
                    return [val["window"][0], val["window"][1]]

    # 2) 最近祖先自己的 window，或祖先 meta.window
    for a in reversed(dicts):
        w = a.get("window")
        if _valid_window(w):
            return [w[0], w[1]]
        meta = a.get("meta")
        if isinstance(meta, dict) and _valid_window(meta.get("window")):
            return [meta["window"][0], meta["window"][1]]

    # 3) 文件里只有一个 window：全文件同区间
    return file_default


def walk(obj: Any, file: str, path: str, ancestors: List[Dict[str, Any]],
         entries: List[Entry], triples: List[Triple],
         file_default: Optional[List[str]] = None) -> None:
    if isinstance(obj, dict):
        parent = re.sub(r"\[\d+\]$", "", path).split(".")[-1] if path else ""
        # 先在本节点收集三类键
        found: Dict[str, List[Tuple[str, float]]] = {"t": [], "ir": [], "n_months": []}
        for k, v in obj.items():
            kind = classify_key(k, parent)
            if kind is None:
                continue
            sub_path = f"{path}.{k}".strip(".")
            if kind == "t":
                if is_number(v):
                    found["t"].append((k, float(v)))
                    entries.append(Entry(file, sub_path, kind, k, float(v),
                                         find_span(obj, ancestors, sub_path, file_default)))
            elif kind == "t_derived" and is_number(v):
                entries.append(Entry(file, sub_path, kind, k, float(v),
                                     find_span(obj, ancestors, sub_path, file_default)))
            elif kind in ("ir", "n_months") and is_number(v):
                found[kind].append((k, float(v)))
                entries.append(Entry(file, sub_path, kind, k, float(v),
                                     find_span(obj, ancestors, sub_path, file_default)))

        if found["t"] and found["ir"] and found["n_months"]:
            span = find_span(obj, ancestors, path, file_default)
            for t_key, t_v in found["t"]:
                for ir_key, ir_v in found["ir"]:
                    for n_key, n_v in found["n_months"]:
                        triples.append(build_triple(file, path, span, n_key, n_v, t_key, t_v, ir_key, ir_v))

        for k, v in obj.items():
            walk(v, file, f"{path}.{k}".strip("."), ancestors + [obj], entries, triples, file_default)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            walk(v, file, f"{path}[{i}]", ancestors + [obj], entries, triples, file_default)


def month_span(span: Optional[List[str]]) -> Optional[int]:
    if not span or len(span) != 2 or not span[0] or not span[1]:
        return None
    m1 = re.match(r"(\d{4})-(\d{2})", span[0])
    m2 = re.match(r"(\d{4})-(\d{2})", span[1])
    if not m1 or not m2:
        return None
    return (int(m2.group(1)) - int(m1.group(1))) * 12 + (int(m2.group(2)) - int(m1.group(2))) + 1


def build_triple(file: str, path: str, span, n_key: str, n: float,
                 t_key: str, t: float, ir_key: str, ir: float) -> Triple:
    if n <= 0:
        return Triple(file, path, span, n_key, n, t_key, t, ir_key, ir, None, "degenerate", None, None)
    raw_sr = t / math.sqrt(n)            # 假设 t 由月频序列得出：SR_m = t/√n
    if raw_sr == 0:
        return Triple(file, path, span, n_key, n, t_key, t, ir_key, ir, None, "degenerate", None, None)
    k = ir / raw_sr
    t_implied = ir * math.sqrt(n / 12.0) # IR 年化时反推 t
    rel = abs(t_implied - t) / abs(t) if t else None
    if k < 0:
        verdict = "sign_flip"            # IR 取了绝对值 / 两列符号约定不同
    elif K_ANNUAL_TOL[0] <= k <= K_ANNUAL_TOL[1]:
        verdict = "annualized"
    elif K_RAW_TOL[0] <= k <= K_RAW_TOL[1]:
        verdict = "raw"
    else:
        verdict = "incomparable"
    sm = month_span(span)
    gap = abs(n - sm) if (sm and n_key == "n_months") else None
    return Triple(file, path, span, n_key, n, t_key, t, ir_key, ir, k, verdict, t_implied, rel, sm, gap)


def load_reports(reports_dir: str) -> Tuple[List[Entry], List[Triple], List[str]]:
    entries: List[Entry] = []
    triples: List[Triple] = []
    skipped: List[str] = []
    files = sorted(f for f in os.listdir(reports_dir) if f.endswith(".json"))
    for name in files:
        full = os.path.join(reports_dir, name)
        try:
            with open(full, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            skipped.append(name)
            continue
        # 不索引自己的产物（否则下一轮会把索引当报告，条目自增殖）
        if isinstance(data, dict) and data.get("generated_by") == "scripts/stats_provenance_index.py":
            continue
        windows: List[List[str]] = []
        collect_windows(data, windows)
        uniq = sorted({tuple(w) for w in windows})
        file_default = list(uniq[0]) if len(uniq) == 1 else None
        walk(data, name, "", [], entries, triples, file_default)
    return entries, triples, skipped


def summarize(triples: List[Triple]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[str, str, str, str], List[Triple]] = {}
    for tr in triples:
        groups.setdefault(tr.signature, []).append(tr)
    rows = []
    for sig, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n_vals = sorted({round(i.n, 1) for i in items})
        files = sorted({i.file for i in items})
        k_vals = [i.k for i in items if i.k is not None]
        rows.append({
            "signature": {"t": sig[0], "ir": sig[1], "n_months": sig[2], "verdict": sig[3]},
            "count": len(items),
            "files": files[:8],
            "n_files": len(files),
            "n_months_values": n_vals[:10],
            "k_median": round(sorted(k_vals)[len(k_vals) // 2], 3) if k_vals else None,
        })
    return rows


CN_VERDICT = {
    "annualized": "IR 年化（k≈√12），t 与 n_months 自洽",
    "raw": "IR 未年化（k≈1），月频原始信息比",
    "sign_flip": "IR 与 t 符号相反（IR 疑似取绝对值），比较时只看量级",
    "incomparable": "不可比：t 与 n_months 不是同一采样频率（疑似日频 t / 月度 n）",
    "degenerate": "退化：n≤0 或 SR=0，无法反推",
}


def cross_span_rows(entries: List[Entry], min_spans: int = 2) -> List[Dict[str, Any]]:
    """同一字段名在不同报告里挂了不同区间：引用时必须带区间，否则就是口径混用。"""
    groups: Dict[Tuple[str, str], List[Entry]] = {}
    for e in entries:
        if e.kind == "t_derived":
            continue
        groups.setdefault((e.kind, e.key), []).append(e)
    rows = []
    for (kind, key), items in groups.items():
        spans = {tuple(it.span) for it in items if it.span}
        if len(spans) >= min_spans:
            n_vals = sorted({round(it.value, 6) for it in items})
            ex: List[Tuple[str, Optional[List[str]], float]] = []
            seen = set()
            for it in items:
                sig = (it.file, tuple(it.span) if it.span else None)
                if sig in seen:
                    continue
                seen.add(sig)
                ex.append((it.file, it.span, round(it.value, 4)))
                if len(ex) >= 3:
                    break
            rows.append({
                "kind": kind, "key": key, "n_spans": len(spans), "n_files": len({i.file for i in items}),
                "examples": ex,
                "n_distinct_values": len(n_vals),
            })
    rows.sort(key=lambda r: (-r["n_spans"], -r["n_files"], r["key"]))
    return rows


def render_md(entries: List[Entry], triples: List[Triple], rows: List[Dict[str, Any]],
              skipped: List[str], cross_rows: List[Dict[str, Any]]) -> str:
    n_files = len({e.file for e in entries})
    bad = [t for t in triples if t.verdict == "incomparable"]
    flips = [t for t in triples if t.verdict == "sign_flip"]
    derived = [e for e in entries if e.kind == "t_derived"]
    lines: List[str] = []
    lines.append("# 统计口径索引 2026（t / IR / n_months 出处与口径）")
    lines.append("")
    lines.append("> 生成：`python scripts/stats_provenance_index.py`；只读扫 `reports/*.json`，不改任何报告。")
    lines.append(f"> 本轮扫到 **{n_files} 份报告、{len(entries)} 个口径数值（其中派生 t {len(derived)} 个）、"
                 f"{len(triples)} 个 t+IR+n_months 三件套**；不可比 **{len(bad)}**、符号相反 **{len(flips)}**。")
    lines.append("")
    lines.append("## 1. 口径词典（引用数字前先对这张表）\n\n"
                 "| 符号 | 本文定义 | 年化规则 | 误用会怎样 |\n|---|---|---|---|\n"
                 "| `t`（水平）| 月度超额均值 / 月度标准差 × √n_months | 不年化 | 拿日频 t 当月度 t 会高估约 √21≈4.6 倍 |\n"
                 "| `delta_t` / `paired_t` / `t_boot`（派生）| 两臂之差 / 配对差值的 t | 不年化 |"
                 " 与水平 t 同表比较会把「差多少」误读成「有没有」 |\n"
                 "| `info_ratio`（k≈√12）| SR_m × √12，SR_m = 月均超额/月标准差 | 年化 | 与未年化 IR 混引会差 3.46 倍 |\n"
                 "| `info_ratio`（k≈1）| SR_m 原值，未年化 | 不年化 | 同上，反向 |\n"
                 "| `n_months` | 参与统计的月数（首尾不足月各计 1）；`period_months` / 部分 `months` 是调仓/持有期参数，不是样本量 | — | 当样本量代入 t 会算错自由度 |\n"
                 "| `required_months` | 达到目标功效所需月数，**不是样本量** | — | 当 n_months 代入会把 t 算小 9 倍 |\n\n"
                 "自洽关系（本脚本据此判 PASS/FAIL）：`t = SR_m × √n_months`，`IR = SR_m × k`，"
                 "所以 `t ≈ IR × √(n_months/12)` 当且仅当 IR 年化。")
    lines.append("")
    lines.append("## 2. 口径签名表（同签名 = 同一套算法，可以互引）\n\n"
                 "| # | t 字段 | IR 字段 | n 字段 | 判定 | 三件套数 | 文件数 | n_months 取值 | k 中位 | 代表文件 |\n"
                 "|---|---|---|---|---|---|---|---|---|---|")
    for idx, r in enumerate(rows, 1):
        sig = r["signature"]
        lines.append("| {i} | `{t}` | `{ir}` | `{n}` | {v} | {c} | {nf} | {nv} | {k} | {f} |".format(
            i=idx, t=sig["t"], ir=sig["ir"], n=sig["n_months"],
            v=CN_VERDICT.get(sig["verdict"], sig["verdict"]),
            c=r["count"], nf=r["n_files"],
            nv=", ".join(str(x) for x in r["n_months_values"]),
            k=r["k_median"] if r["k_median"] is not None else "-",
            f=", ".join(f"`{x}`" for x in r["files"][:3]) + ("…" if r["n_files"] > 3 else ""),
        ))
    lines.append("")
    lines.append("## 3. 同名指标跨区间（引用必须带区间，否则就是混引）\n")
    if not cross_rows:
        lines.append("无：每个字段名只挂一个区间。")
    else:
        lines.append("| 字段 | 类型 | 不同区间数 | 文件数 | 示例（文件：区间 → 值） |")
        lines.append("|---|---|---|---|---|")
        for r in cross_rows[:12]:
            ex = "；".join(
                "{f}：{s} → {v}".format(f=f, s=("~".join(x for x in (sp or ["?"]))), v=v)
                for f, sp, v in r["examples"][:3]
            )
            lines.append(f"| `{r['key']}` | {r['kind']} | {r['n_spans']} | {r['n_files']} | {ex} |")
        if len(cross_rows) > 12:
            lines.append(f"| … | | | | 其余 {len(cross_rows) - 12} 个字段见 JSON 索引 |")
        lines.append("")
        lines.append("> 这些字段在不同报告里对应**不同窗口**（如 17 个月 OOS 窗 vs 60 个月整窗、"
                     "2024 独立窗 vs 2025-07 起的参照窗）；`months` 在 hold_band/gap_band 里是持有期参数、"
                     "在 score_quantile_ab 里是样本月数——同名不同义，最容易被顺手混引。")
    lines.append("")
    lines.append("## 4. 不可比 / 符号相反节点（引用前必须回脚本确认）")
    lines.append("")
    if not bad and not flips:
        lines.append("无。所有三件套都能用 `t ≈ IR × √(n/12)`（年化）或 `IR ≈ t/√n`（未年化）对上。")
    else:
        lines.append("| 文件 | 路径 | n | t | IR | k | 判定 |")
        lines.append("|---|---|---|---|---|---|---|")
        for tr in sorted(bad + flips, key=lambda x: (x.verdict, x.file, x.path))[:25]:
            lines.append("| `{f}` | `{p}` | {n} | {t} | {ir} | {k} | {v} |".format(
                f=tr.file, p=tr.path or "(root)", n=tr.n, t=round(tr.t, 4), ir=round(tr.ir, 4),
                k=round(tr.k, 2) if tr.k is not None else "-",
                v=CN_VERDICT.get(tr.verdict, tr.verdict),
            ))
        if len(bad) + len(flips) > 25:
            lines.append(f"| … | 其余 {len(bad) + len(flips) - 25} 个见 JSON 索引 | | | | | |")
        lines.append("")
        lines.append("> 符号相反不等于算错：多数是 IR 只报了量级。但引用时不能写「t 负、IR 正」当两条证据。")
    lines.append("")
    lines.append("## 5. n_months 与声明区间不符（样本量口径的硬伤）")
    lines.append("")
    span_bad = sorted({(t.file, t.path, t.n_key, t.n, t.span_months): t
                       for t in triples
                       if t.span_gap is not None and t.span_gap > 2}.values(),
                      key=lambda x: (-(x.span_gap or 0), x.file))
    if not span_bad:
        lines.append("无：每个 `n_months` 与它所在节点的窗口月数差 ≤2。")
    else:
        lines.append("| 文件 | 路径 | n_months | 区间月数 | 差 | 区间 |")
        lines.append("|---|---|---|---|---|---|")
        for tr in span_bad[:20]:
            lines.append("| `{f}` | `{p}` | {n} | {sm} | {g} | {s} |".format(
                f=tr.file, p=tr.path or "(root)", n=tr.n, sm=tr.span_months, g=tr.span_gap,
                s="~".join(tr.span) if tr.span else "未标注",
            ))
        if len(span_bad) > 20:
            lines.append(f"| … | 其余 {len(span_bad) - 20} 个见 JSON 索引 | | | | |")
        lines.append("")
        lines.append("> 差 ≤2 个月通常是首尾不足月；差 ≥3 说明这个 n_months 要么不是样本月数"
                     "（是窗口参数或子区间），要么窗口标注错了。两种都不能直接当自由度用。")
    lines.append("")
    lines.append("## 6. 引用规则（写报告时照抄）\n\n"
                 "1. 引 `t` 必带三件：区间 + n_months + 采样频率（写“月频 t”，别只写“t=0.309”）。\n"
                 "2. 引 `IR` 必标年化与否；本仓库 `alpha_power` / `yearly_stability` 的 `info_ratio` 是年化口径。\n"
                 "3. `delta_t` / `paired_t` 只用于「A 比 B 强多少」，不得当水平显著性引用。\n"
                 "4. 详见 `reports/stats_provenance_2026.json`：每个数值的 文件+JSON 路径+区间 都在里面，可 grep。\n"
                 "5. 新增报告字段沿用 `t_stat` / `info_ratio` / `n_months` 三个名字，签名表会自动归组。\n")
    if skipped:
        lines.append(f"未解析（非 JSON 或损坏）：{', '.join(skipped)}")
        lines.append("")
    return "\n".join(lines)


def write_json(path: str, entries: List[Entry], triples: List[Triple], rows: List[Dict[str, Any]],
               cross_rows: List[Dict[str, Any]]) -> None:
    """每个报告一行（entries 按文件聚合），triples 一行一条：既省行数又能按文件 grep。"""
    by_file: Dict[str, List[Entry]] = {}
    for e in entries:
        by_file.setdefault(e.file, []).append(e)
    compact = {"ensure_ascii": False, "separators": (",", ":")}

    out: List[str] = ["{"]
    out.append('"generated_by":"scripts/stats_provenance_index.py",')
    out.append('"reports_dir":"reports",')
    out.append(f'"entry_count":{len(entries)},')
    out.append(f'"triple_count":{len(triples)},')
    out.append(f'"incomparable_count":{sum(1 for t in triples if t.verdict == "incomparable")},')
    out.append(f'"sign_flip_count":{sum(1 for t in triples if t.verdict == "sign_flip")},')
    out.append(f'"span_mismatch_count":{sum(1 for t in triples if t.span_gap is not None and t.span_gap > 2)},')
    out.append('"entry_layout":"[json_path, kind, key, value, span]",')
    out.append('"entries":{')
    names = sorted(by_file)
    for i, name in enumerate(names):
        rows_ = [[e.path, e.kind, e.key, e.value, e.span] for e in by_file[name]]
        out.append(" " + json.dumps(name, **compact) + ":" + json.dumps(rows_, **compact)
                   + ("," if i < len(names) - 1 else ""))
    out.append("},")
    out.append('"triples":[')
    for i, t in enumerate(triples):
        item = {"file": t.file, "path": t.path, "span": t.span, "n_key": t.n_key, "n": t.n,
                "t_key": t.t_key, "t": t.t, "ir_key": t.ir_key, "ir": t.ir, "k": t.k,
                "verdict": t.verdict, "t_implied": t.t_implied, "rel_diff": t.rel_diff,
                "span_months": t.span_months, "span_gap": t.span_gap}
        out.append(json.dumps(item, **compact) + ("," if i < len(triples) - 1 else ""))
    out.append("],")
    out.append('"signatures":' + json.dumps(rows, **compact) + ",")
    out.append('"cross_span":' + json.dumps(
        [{"kind": r["kind"], "key": r["key"], "n_spans": r["n_spans"], "n_files": r["n_files"],
         "examples": [{"file": f, "span": s, "value": v} for f, s, v in r["examples"]]}
         for r in cross_rows], **compact))
    out.append("}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports-dir", default=DEFAULT_DIR)
    ap.add_argument("--json-out", default=DEFAULT_JSON)
    ap.add_argument("--md-out", default=DEFAULT_MD)
    ap.add_argument("--check", action="store_true", help="只检查不写文件；不可比节点存在则 rc=1")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.reports_dir):
        print(f"reports dir not found: {args.reports_dir}", file=sys.stderr)
        return 2
    entries, triples, skipped = load_reports(args.reports_dir)
    rows = summarize(triples)
    cross_rows = cross_span_rows(entries)
    bad = [t for t in triples if t.verdict == "incomparable"]
    flips = [t for t in triples if t.verdict == "sign_flip"]
    print(f"files_with_stats={len({e.file for e in entries})} entries={len(entries)} "
          f"triples={len(triples)} incomparable={len(bad)} sign_flip={len(flips)} "
          f"signatures={len(rows)} cross_span_fields={len(cross_rows)} skipped={len(skipped)}")
    for tr in bad[:10]:
        print(f"  INCOMPARABLE {tr.file} {tr.path} n={tr.n} t={tr.t} ir={tr.ir} k={tr.k}")
    if args.check:
        return 1 if bad else 0
    write_json(args.json_out, entries, triples, rows, cross_rows)
    with open(args.md_out, "w", encoding="utf-8") as fh:
        fh.write(render_md(entries, triples, rows, skipped, cross_rows))
    print(f"wrote {args.json_out} and {args.md_out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
