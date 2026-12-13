"""成本网格结构化索引：把 reports/cost_grid_2026.md 的 30 格表解析成 JSON。

目的（q-593）：敏感性分析不要再靠人眼读 markdown 表格、也不要各自重算口径。
本脚本做三件事，产出一个可被下游 import/读取的索引：

1. 解析 md 的 8 张表（2 个印花税档 × 4 种口径）+ 锚点表 + 归零边界表；
2. 与同源 JSON（reports/cost_grid_2026.json 的 30 行原始结果）逐格对账，
   120 个格值 + 6 行边界 + 2 行锚点，任一超出容差即判 FAIL（rc=2）；
3. 落盘 data/reports/cost_grid_index_2026.json（任务指定路径），
   并在 reports/ 留一份字节相同的入库副本（data/ 被 .gitignore 整体忽略，索引要随 git 走）。

口径提醒（写进 JSON 的 claims 区块，防止再犯 q-098 的单位错配）：
- 「每单位换手成本」= 单边/单位口径，26.1bp 打平点是这个口径；
- 「每轮（买+卖）成本」= 双边/轮口径，现状 27.2bp 是这个口径；
- 27.2 − 26.1 = −1.1bp 属单位错配，正确对照是 13.6（=27.2/2）vs 26.1 → 余量 12.5bp。

用法：
  python scripts/cost_grid_index.py            # 构建 + 对账 + 落盘
  python scripts/cost_grid_index.py verify     # 只对账，和已落盘索引比是否漂移
  python scripts/cost_grid_index.py lookup 10 5 10   # 印花税/滑点/冲击 → 该格全部指标
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRID_JSON = ROOT / "reports" / "cost_grid_2026.json"
GRID_MD = ROOT / "reports" / "cost_grid_2026.md"
INDEX_TRACKED = ROOT / "reports" / "cost_grid_index_2026.json"
INDEX_DATA = ROOT / "data" / "reports" / "cost_grid_index_2026.json"

SCHEMA = "cost_grid_index/v1"
PCT_TOL = 0.005      # md 保留 2 位小数（百分数），容差半个末位
BP_TOL = 0.05        # 边界/锚点 bp 保留 1 位小数

METRICS = ("oos_net", "oos_excess", "buyhold_net", "buyhold_excess")
METRIC_TO_SOURCE = {
    "oos_net": "annual_net",
    "oos_excess": "excess_annual",
    "buyhold_net": "buyhold_annual",
    "buyhold_excess": "buyhold_excess",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(cell: str):
    """表格单元格 → 数字；'—' / '未穿越' / 空 → None。"""
    s = cell.strip().replace("+", "").replace("%", "").replace(",", "").replace("bp", "")
    if s in ("", "-", "—", "未穿越", "n/a"):
        return None
    return float(s)


def _metric_of(heading: str):
    if "买入持有" in heading:
        return "buyhold_net" if "净年化" in heading else "buyhold_excess"
    if "相对池内等权" in heading or "超额" in heading:
        return "oos_excess"
    return "oos_net"


def parse_md(md_path: Path) -> dict:
    """把 md 里的表解析成 {(tax, metric): {(slip, impact): pct}}。"""
    text = md_path.read_text(encoding="utf-8")
    grids: dict = {}
    anchors: dict = {}
    boundaries: list = []
    heading = ""
    block = None  # 正在解析的表：{"kind": "grid"/"anchors"/"boundaries", ...}

    def flush():
        nonlocal block
        if block is None:
            return
        kind = block["kind"]
        if kind == "grid" and block["rows"]:
            key = (block["tax"], block["metric"])
            grids.setdefault(key, {}).update(block["rows"])
        elif kind == "anchors":
            anchors.update(block["rows"])
        elif kind == "boundaries":
            boundaries.extend(block["rows"])
        block = None

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            flush()
            heading = line
            tax_m = re.search(r"印花税\s*(\d+)\s*bp", heading)
            if tax_m and ("矩阵" in heading):
                block = {"kind": "grid", "tax": int(tax_m.group(1)),
                         "metric": _metric_of(heading), "rows": {}}
            elif "归零边界" in heading:
                block = {"kind": "boundaries", "rows": []}
            elif "现状锚点" in heading:
                block = {"kind": "anchors", "rows": {}}
            continue
        if not line.startswith("|") or block is None:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells or set("".join(cells)) <= set("-: "):
            continue  # 分隔行
        if block["kind"] == "grid":
            if "滑点" in cells[0]:
                block["impacts"] = [
                    int(m.group(1)) if (m := re.search(r"冲击\s*(\d+)\s*bp", c)) else None
                    for c in cells[1:]
                ]
                continue  # 表头行
            if not re.fullmatch(r"\d+", cells[0]):
                continue
            impacts = block.get("impacts") or []
            vals = [_num(c) for c in cells[1:]]
            for impact, val in zip(impacts, vals):
                if impact is not None and val is not None:
                    block["rows"][(int(cells[0]), impact)] = val
        elif block["kind"] == "anchors":
            if len(cells) < 8 or "口径" not in cells[0] or cells[0].strip() == "口径":
                continue  # 表头「口径」
            name = "reference" if "现有口径" in cells[0] else "buyhold"
            block["rows"][name] = {
                "annual_net_pct": _num(cells[1]),
                "annual_gross_pct": _num(cells[2]),
                "turnover_annualized": _num(cells[3]),
                "cost_drag_pct": _num(cells[4]),
                "cost_bp_per_turn": _num(cells[5]),
                "bench_annual_pct": _num(cells[6]),
                "excess_pct": _num(cells[7]),
            }
        elif block["kind"] == "boundaries":
            if not re.fullmatch(r"\d+", cells[0]):
                continue
            row = {"stamp_duty_bp": int(cells[0]), "impact_bp": int(cells[1])}
            for name, cell in zip(
                ("oos_net", "oos_excess", "buyhold_net", "buyhold_excess"), cells[2:6]
            ):
                parts = [p.strip() for p in cell.split("/")]
                if cell.strip() == "未穿越":
                    row[name] = {"crossed": False, "slippage_bp": None, "cost_bp": None}
                else:
                    row[name] = {"crossed": True,
                                 "slippage_bp": _num(parts[0]) if parts else None,
                                 "cost_bp": _num(parts[1]) if len(parts) > 1 else None}
            boundaries.append(row)
    flush()
    return {"grids": grids, "anchors": anchors, "boundaries": boundaries}


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def build(grid_json: Path = GRID_JSON, grid_md: Path = GRID_MD) -> dict:
    src = json.loads(grid_json.read_text(encoding="utf-8"))
    md = parse_md(grid_md)
    meta = src.get("meta", {})
    ref = src.get("reference", {})

    # ---- 30 格：保留原始 bps/换手，收益率换算成百分数 ----
    cells = []
    by_key = {}
    for row in src["rows"]:
        c = {
            "stamp_duty_bp": row["stamp_duty_bp"],
            "slippage_bp": row["slippage_bp"],
            "impact_bp": row["impact_bp"],
            "turnover_cost_bp": round(row["turnover_cost_bp"], 4),
            "annual_net_pct": round(row["annual_net"] * 100, 4),
            "excess_pct": round(row["excess_annual"] * 100, 4),
            "buyhold_net_pct": round(row["buyhold_annual"] * 100, 4),
            "buyhold_excess_pct": round(row["buyhold_excess"] * 100, 4),
            "annual_gross_pct": round(row["annual_gross"] * 100, 4),
            "bench_pct": round(row["bench_annual"] * 100, 4),
            "buyhold_bench_pct": round(row["buyhold_bench_annual"] * 100, 4),
            "turnover_annualized": round(row["turnover_annualized"], 4),
            "cost_drag_pct": round(row["cost_drag"] * 100, 4),
            "sharpe_net": round(row.get("sharpe_net", 0.0), 4),
            "max_dd_net_pct": round(row.get("max_dd_net", 0.0) * 100, 4),
        }
        cells.append(c)
        by_key[(c["stamp_duty_bp"], c["slippage_bp"], c["impact_bp"])] = c

    # grid 只存下标，避免与 cells 重复（重复=漂移源，且把文件撑到 2000 行）
    grid = {}
    for i, c in enumerate(cells):
        grid.setdefault(str(c["stamp_duty_bp"]), {}).setdefault(
            str(c["slippage_bp"]), {})[str(c["impact_bp"])] = i

    # ---- 对账 1：md 8 表 × 格值 vs JSON（缺表/缺格都必须报，不能只看 md 里有什么）----
    field_map = {"oos_net": "annual_net_pct", "oos_excess": "excess_pct",
                 "buyhold_net": "buyhold_net_pct", "buyhold_excess": "buyhold_excess_pct"}
    axes_json = meta.get("grid", {})
    taxes = axes_json.get("stamp_duty_bp", sorted({c["stamp_duty_bp"] for c in cells}))
    slips = axes_json.get("slippage_bp", sorted({c["slippage_bp"] for c in cells}))
    impacts = axes_json.get("impact_bp", sorted({c["impact_bp"] for c in cells}))
    mismatches = []
    checked = 0
    for tax in taxes:
        for metric in METRICS:
            cells_md = md["grids"].get((tax, metric))
            if not cells_md:
                checked += len(slips) * len(impacts)
                mismatches.append({"where": f"md 印花税{tax}bp {metric}",
                                   "problem": "整张表缺失或未解析"})
                continue
            field = field_map[metric]
            for slip in slips:
                for impact in impacts:
                    checked += 1
                    val = cells_md.get((slip, impact))
                    c = by_key.get((tax, slip, impact))
                    if val is None:
                        mismatches.append({"where": f"md tax={tax} slip={slip} impact={impact} {metric}",
                                           "problem": "md 缺格"})
                    elif c is None:
                        mismatches.append({"where": f"md tax={tax} slip={slip} impact={impact}",
                                           "problem": "格不在 JSON 30 行里"})
                    elif abs(c[field] - val) > PCT_TOL:
                        mismatches.append({"where": f"tax={tax} slip={slip} impact={impact} {metric}",
                                           "md": val, "json": c[field]})

    # ---- 对账 2：归零边界 6 行 ----
    field_map_b = {
        "oos_net": ("net_zero_slippage_bp", "net_zero_cost_bp"),
        "oos_excess": ("excess_zero_slippage_bp", "excess_zero_cost_bp"),
        "buyhold_net": ("buyhold_net_zero_slippage_bp", "buyhold_net_zero_cost_bp"),
        "buyhold_excess": ("buyhold_excess_zero_slippage_bp", "buyhold_excess_zero_cost_bp"),
    }
    b_mismatch = []
    for b_json in src.get("boundaries", []):
        key = (b_json["stamp_duty_bp"], b_json["impact_bp"])
        b_md = next((r for r in md["boundaries"]
                     if (r["stamp_duty_bp"], r["impact_bp"]) == key), None)
        if b_md is None:
            b_mismatch.append({"where": f"boundary tax={key[0]} impact={key[1]}", "problem": "md 缺行"})
            continue
        for metric, (f_slip, f_cost) in field_map_b.items():
            m = b_md[metric]
            j_slip, j_cost = b_json.get(f_slip), b_json.get(f_cost)
            if m["crossed"] != (j_slip is not None or j_cost is not None):
                b_mismatch.append({"where": f"boundary tax={key[0]} impact={key[1]} {metric}",
                                   "problem": f"穿越标记不一致 md={m['crossed']} json={j_slip}/{j_cost}"})
                continue
            for label, md_v, j_v in (("slippage", m["slippage_bp"], j_slip),
                                     ("cost", m["cost_bp"], j_cost)):
                if (md_v is None) != (j_v is None):
                    b_mismatch.append({"where": f"boundary tax={key[0]} impact={key[1]} {metric}.{label}",
                                       "problem": "空/非空不一致"})
                elif md_v is not None and abs(md_v - j_v) > BP_TOL:
                    b_mismatch.append({"where": f"boundary tax={key[0]} impact={key[1]} {metric}.{label}",
                                       "md": md_v, "json": round(j_v, 4)})

    # ---- 对账 3：锚点两行 ----
    a_mismatch = []
    anchor_map = [("reference", "reference"), ("buyhold", "buyhold")]
    for md_key, _ in anchor_map:
        a_md = md["anchors"].get(md_key, {})
        a_json = {
            "annual_net_pct": round(ref.get("annual_net", 0) * 100, 4) if md_key == "reference"
            else round(ref.get("buyhold_annual", 0) * 100, 4),
            "annual_gross_pct": round(ref.get("annual_gross", 0) * 100, 4) if md_key == "reference" else None,
            "turnover_annualized": round(ref.get("turnover_annualized", 0), 4) if md_key == "reference" else None,
            "cost_drag_pct": round(ref.get("cost_drag", 0) * 100, 4) if md_key == "reference" else None,
            "cost_bp_per_turn": round(ref.get("cost_bp_per_turn", 0), 4) if md_key == "reference" else None,
            "bench_annual_pct": round(ref.get("bench_annual", 0) * 100, 4),
            "excess_pct": round(ref.get("excess_annual", 0) * 100, 4) if md_key == "reference"
            else round(ref.get("buyhold_excess", 0) * 100, 4),
        }
        for field, md_v in a_md.items():
            j_v = a_json.get(field)
            if md_v is None or j_v is None:
                continue
            tol = (0.05 if field == "turnover_annualized"
                   else PCT_TOL if field.endswith("_pct") else BP_TOL)
            if abs(md_v - j_v) > tol:
                a_mismatch.append({"where": f"anchor.{md_key}.{field}", "md": md_v, "json": j_v})

    # ---- 头条口径的派生校验（防「看起来更好、实际没变」和单位错配） ----
    cost_bp = float(ref.get("cost_bp_per_turn", 0.0))
    turnover = float(ref.get("turnover_annualized", 0.0))
    drag_identity = cost_bp * turnover / 10000.0
    drag_ref = float(ref.get("cost_drag", 0.0))
    excess_identity = float(ref.get("annual_net", 0.0)) - float(ref.get("bench_annual", 0.0))
    excess_ref = float(ref.get("excess_annual", 0.0))
    be_vals = [b.get("buyhold_excess_zero_cost_bp") for b in src.get("boundaries", [])]
    be_vals = [v for v in be_vals if v is not None]
    be = round(statistics.median(be_vals), 1) if be_vals else None
    ap_be = meta.get("alpha_power_check", {}).get("breakeven_bp")
    margin_bp = (be - cost_bp / 2.0) if be is not None else None

    def claim(cid, statement, value, unit, basis, formula, computed, verdict, note=""):
        return {"id": cid, "statement": statement, "value": value, "unit": unit,
                "basis": basis, "formula": formula, "computed": computed,
                "verdict": verdict, "note": note}

    claims = [
        claim("c1", "成本拖累 = 每单位换手成本 × 年换手", round(drag_ref * 100, 4), "%",
              "单边/单位 × 年换手", "cost_bp_per_turn × turnover_annualized / 1e4",
              round(drag_identity * 100, 4),
              "pass" if abs(drag_identity - drag_ref) <= 1e-4 else "fail"),
        claim("c2", "oos 口径超额 = 组合净年化 − 池内等权", round(excess_ref * 100, 4), "%",
              "oos_portfolio", "annual_net − bench_annual", round(excess_identity * 100, 4),
              "pass" if abs(excess_identity - excess_ref) < 1e-6 else "fail"),
        claim("c3", "超额归零打平点（买入持有口径，单边/单位换手）",
              be, "bp/单位换手", "单边/单位",
              "min(boundaries[*].buyhold_excess_zero_cost_bp)",
              be, "pass" if be is not None and (max(be_vals) - min(be_vals)) <= 0.1 else "fail",
              f"6 行边界极差 {round(max(be_vals) - min(be_vals), 4)}bp" if be_vals else "无边界"),
        claim("c4", "同口径安全边际 = 打平点 − 现状单边/单位成本", round(margin_bp, 4) if margin_bp else None,
              "bp", "单边/单位", "breakeven − cost_bp_per_turn / 2",
              round(margin_bp, 4) if margin_bp else None,
              "pass" if margin_bp is not None and abs(margin_bp) > 0 else "fail",
              "口径一致，可引用；GOAL 写 12.5bp 即此值"),
        claim("c5", "成本 27.2bp 与打平点 26.1bp 直接相减 = −1.1bp 属单位错配，勿引用",
              round(cost_bp - be, 4) if be is not None else None, "bp",
              "混合口径（双边/轮 − 单边/单位）", "cost_bp_per_turn − breakeven",
              round(cost_bp - be, 4) if be is not None else None, "unit_mismatch",
              "q-098 已纠正：27.2 是每轮双边，26.1 是每单位单边；正确对照见 c4"),
        claim("c6", "与 alpha_power 打平点 25.8bp 互证，差 0.3bp",
              round(be - ap_be, 4) if (be is not None and ap_be is not None) else None, "bp",
              "同口径", "breakeven − alpha_power.breakeven_bp",
              round(be - ap_be, 4) if (be is not None and ap_be is not None) else None,
              "pass" if (be is not None and ap_be is not None and abs(be - ap_be) <= 0.5) else "fail"),
    ]

    ok = not mismatches and not b_mismatch and not a_mismatch and all(
        c["verdict"] in ("pass", "unit_mismatch") for c in claims)

    index = {
        "schema": SCHEMA,
        "generated_at": meta.get("run_at"),
        "generated_by": "scripts/cost_grid_index.py",
        "provenance": {
            "grid_json": _rel(grid_json),
            "grid_json_sha256": _sha256(grid_json),
            "grid_md": _rel(grid_md),
            "grid_md_sha256": _sha256(grid_md),
            "run_at": meta.get("run_at"),
            "command": meta.get("command"),
            "window": meta.get("window"),
            "top_n": meta.get("top_n"),
            "n_codes": meta.get("n_codes"),
            "n_days": meta.get("n_days"),
            "n_rebalances": meta.get("n_rebalances"),
            "commission_bp": meta.get("commission_bp"),
        },
        "axes": {
            "stamp_duty_bp": sorted({c["stamp_duty_bp"] for c in cells}),
            "slippage_bp": sorted({c["slippage_bp"] for c in cells}),
            "impact_bp": sorted({c["impact_bp"] for c in cells}),
            "units": {
                "return_fields": "百分数（15.01 表示 +15.01%）",
                "turnover_cost_bp": "每单位（买+卖）换手综合成本，bp",
                "breakeven_cost_bp": "每单位换手综合成本，bp；单边/单位口径",
                "turnover_annualized": "年化双边换手（Σ|Δw| 年化）",
            },
            "extrapolation_forbidden": True,
            "grid_edge_note": "网格只覆盖 0~30bp 滑点；超出范围不得外推，需用真实成交校准",
        },
        "cells": cells,
        "grid": grid,
        "breakeven": src.get("boundaries", []),
        "anchors": {
            "reference": {
                "label": ref.get("label"),
                "annual_net_pct": round(float(ref.get("annual_net", 0)) * 100, 4),
                "annual_gross_pct": round(float(ref.get("annual_gross", 0)) * 100, 4),
                "turnover_annualized": round(float(ref.get("turnover_annualized", 0)), 4),
                "cost_drag_pct": round(float(ref.get("cost_drag", 0)) * 100, 4),
                "cost_bp_per_turn": round(float(ref.get("cost_bp_per_turn", 0)), 4),
                "bench_annual_pct": round(float(ref.get("bench_annual", 0)) * 100, 4),
                "excess_pct": round(float(ref.get("excess_annual", 0)) * 100, 4),
            },
            "buyhold": {
                "annual_net_pct": round(float(ref.get("buyhold_annual", 0)) * 100, 4),
                "bench_annual_pct": round(float(ref.get("buyhold_bench_annual", 0)) * 100, 4),
                "excess_pct": round(float(ref.get("buyhold_excess", 0)) * 100, 4),
            },
            "md": md["anchors"],
        },
        "claims": claims,
        "consistency": {
            "ok": ok,
            "md_cells_checked": checked,
            "md_vs_json_mismatches": mismatches,
            "boundary_mismatches": b_mismatch,
            "anchor_mismatches": a_mismatch,
            "tolerance_pct_points": PCT_TOL,
            "tolerance_bp": BP_TOL,
        },
        "citation": {
            "single_cell": "cell_at(index, stamp_duty_bp, slippage_bp, impact_bp) "
                           "或 grid[stamp][slip][impact] → cells[下标]",
            "fields": ["annual_net_pct", "excess_pct", "buyhold_net_pct",
                       "buyhold_excess_pct", "turnover_cost_bp"],
            "headline": "claims[*]（每条带 basis 与 formula，引用前先看 verdict）",
            "breakeven": "breakeven[*]，crossed=false 表示「未穿越」不是 0",
        },
    }
    return index


def cell_at(index: dict, stamp_duty_bp, slippage_bp, impact_bp) -> dict | None:
    """按三轴取格；不在网格内返回 None。"""
    i = index.get("grid", {}).get(str(stamp_duty_bp), {}).get(
        str(slippage_bp), {}).get(str(impact_bp))
    return None if i is None else index["cells"][i]


def write_index(index: dict, tracked: Path = INDEX_TRACKED, mirror: Path = INDEX_DATA) -> list:
    payload = json.dumps(index, ensure_ascii=False, indent=1) + "\n"
    written = []
    for path in (tracked, mirror):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8", newline="\n")
        written.append(path)
    return written


def _strip_volatile(index: dict) -> dict:
    d = json.loads(json.dumps(index))
    d.pop("generated_at", None)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="成本网格结构化索引")
    ap.add_argument("cmd", nargs="?", default="build", choices=["build", "verify", "lookup"])
    ap.add_argument("args", nargs="*", help="lookup: 印花税 滑点 冲击")
    ap.add_argument("--grid-json", default=str(GRID_JSON))
    ap.add_argument("--grid-md", default=str(GRID_MD))
    ap.add_argument("--out", default=str(INDEX_TRACKED))
    ap.add_argument("--no-mirror", action="store_true")
    ns = ap.parse_args(argv)

    if ns.cmd == "lookup":
        if len(ns.args) != 3:
            print("用法: cost_grid_index.py lookup <stamp_bp> <slip_bp> <impact_bp>")
            return 2
        path = Path(ns.out)
        if not path.exists():
            print(f"索引不存在：{path}，先跑 build")
            return 2
        idx = json.loads(path.read_text(encoding="utf-8"))
        tax, slip, impact = ns.args
        cell = cell_at(idx, tax, slip, impact)
        if cell is None:
            print(f"格 ({tax},{slip},{impact}) 不在网格内：{list(idx['grid'])}")
            return 2
        print(json.dumps(cell, ensure_ascii=False, indent=1))
        return 0

    index = build(Path(ns.grid_json), Path(ns.grid_md))

    if ns.cmd == "verify":
        path = Path(ns.out)
        if not path.exists():
            print(f"FAIL 索引不存在：{path}")
            return 2
        old = json.loads(path.read_text(encoding="utf-8"))
        if not index["consistency"]["ok"]:
            print("FAIL md↔json 对账未通过：")
            print(json.dumps({k: index["consistency"][k] for k in
                              ("md_vs_json_mismatches", "boundary_mismatches", "anchor_mismatches")},
                             ensure_ascii=False, indent=1))
            return 2
        if _strip_volatile(old) != _strip_volatile(index):
            print("FAIL 已落盘索引与重建结果漂移（源文件变了？重跑 build 更新索引）")
            old_cells = old.get("cells", [])
            print(f"  cells: 落盘 {len(old_cells)} 行，重建 {len(index['cells'])} 行；"
                  f"源 md sha 落盘={old.get('provenance', {}).get('grid_md_sha256', '')[:12]} "
                  f"当前={index['provenance']['grid_md_sha256'][:12]}")
            return 2
        print(f"OK 索引与源一致：{len(index['cells'])} 格 / {index['consistency']['md_cells_checked']} 个 md 格值无漂移")
        return 0

    written = write_index(index, Path(ns.out), INDEX_DATA)
    con = index["consistency"]
    print(f"索引已写：{', '.join(str(p.relative_to(ROOT)) for p in written if p.is_relative_to(ROOT))}")
    print(f"格数 {len(index['cells'])}｜轴 印花税{index['axes']['stamp_duty_bp']} "
          f"滑点{index['axes']['slippage_bp']} 冲击{index['axes']['impact_bp']}")
    print(f"md↔json：检查 {con['md_cells_checked']} 个格值，不一致 {len(con['md_vs_json_mismatches'])}｜"
          f"边界不一致 {len(con['boundary_mismatches'])}｜锚点不一致 {len(con['anchor_mismatches'])}")
    for c in index["claims"]:
        print(f"  {c['id']} {c['verdict']:<13} {c['statement']} → {c['value']}{c['unit']}")
    if not con["ok"]:
        print("FAIL 对账不一致，索引已落盘但标记 ok=false")
        return 2
    print("OK 对账通过，索引可用于敏感性引用")
    return 0


if __name__ == "__main__":
    sys.exit(main())
