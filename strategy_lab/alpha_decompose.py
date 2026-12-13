"""strategy_lab/alpha_decompose.py — 超额来自行业配置还是选股？（q-414）

问题：top30 五年超额 +11%（毛）到底是「押对了行业」还是「在行业内选对了票」？
两者要的分工完全不同：前者归宏观/轮动，后者才是选股 alpha 的立身之本。
本脚本用 Brinson 三因子把**同一段持仓序列**的超额拆开：

    R_p − R_b = Σ_i (w_p,i − w_b,i)·R_b,i         ← 行业配置 allocation
              + Σ_i  w_b,i·(R_p,i − R_b,i)        ← 个股选择 selection
              + Σ_i (w_p,i − w_b,i)·(R_p,i − R_b,i) ← 交互 interaction

口径（全部复用现有实现，不另造面板）：
- 持仓：与 `alpha_power` / `cost_sensitivity` 同一套——合成分 top30、月度首个交易日调仓、
  五年窗 2021-12-01~2026-12-04；区间内等权买入持有；
- 基准：池内等权买入持有（全部可交易代码，等权、无调仓）；
- 行业：``data/industry_sw_map.json`` 申万一级（akshare 现势快照，**非 PIT**，
  所以行业归属有前视风险，只当「现在的行业标签」用，报告里写明）；
- 缺价：区间端点任一缺价 → 该票本期收益记 0、权重不重分配（保守，不放大剩余票）；
- 未持有行业的「选择项」严格记 0（见 ``brinson_terms`` 的约定），否则拆分会假性放大选择项；
- 不扣成本：成本对所有票一视同仁，不改变三因子的相对占比；报告只给毛口径。

逐年给：总超额、配置/选择/交互三项及各自占 |超额| 的比例；
行业级给：五年累计贡献最大的行业（配置 vs 选择分开看）。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\alpha_decompose.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import industry_cap as ic  # noqa: E402
from strategy_lab import cost_sensitivity as cs  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "alpha_decompose_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "alpha_decompose_2026.json"
DEFAULT_MAP = PROJECT_ROOT / "data" / "industry_sw_map.json"

WINDOW = ws.WINDOW
TOP_N = ws.TOP_N
WARMUP_DAYS = ws.WARMUP_DAYS
IDENTITY_TOL = 1e-12


# ---------------------------------------------------------------- Brinson（纯函数）
def brinson_terms(weights_p: Mapping[str, float], weights_b: Mapping[str, float],
                  returns_p: Mapping[str, float], returns_b: Mapping[str, float],
                  held_p: Sequence[str] | None = None,
                  held_b: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    """逐行业三因子（BHB 口径，带「是否真的持有」标记）。

    行业键取三张表的并集。**关键约定**：组合在某行业一只票都没有（``held_p`` 不含它）时，
    该行业的「选择项」必须记 0——不能把 ``r_p=0`` 代进去，否则会凭空多出一笔
    ``−w_b·r_b`` 的假选择、再用同额的假交互对冲，三项和不变但**拆分全错**（本脚本初版踩过）。
    对应的正确落法：组合不持有该行业 → 全部基准暴露算**配置**（``−w_b·r_b``）；
    基准里没有该行业（只有组合有）→ 全部算**交互**（``w_p·r_p``）。

    ``held_p`` / ``held_b`` 缺省时按「权重大于 0 的行业」推断。
    """
    keys = set(weights_p) | set(weights_b) | set(returns_p) | set(returns_b)
    if held_p is None:
        held_p = [k for k, v in weights_p.items() if float(v) > 0]
    if held_b is None:
        held_b = [k for k, v in weights_b.items() if float(v) > 0]
    in_p, in_b = set(held_p), set(held_b)
    out: dict[str, dict[str, float]] = {}
    for key in keys:
        wp = float(weights_p.get(key, 0.0))
        wb = float(weights_b.get(key, 0.0))
        rp = float(returns_p.get(key, 0.0))
        rb = float(returns_b.get(key, 0.0))
        allocation = (wp - wb) * rb
        selection = wb * (rp - rb) if key in in_p else 0.0
        interaction = (wp - wb) * (rp - rb) if (key in in_p and key in in_b) else 0.0
        if key in in_p and key not in in_b:
            interaction = wp * rp          # 基准没有这个行业（w_b=0, r_b=0），偏离全归交互
        out[key] = {"allocation": allocation, "selection": selection,
                    "interaction": interaction}
    return out


def sum_terms(terms: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """把逐行业三项加成总量。"""
    return {k: float(sum(v.get(k, 0.0) for v in terms.values()))
            for k in ("allocation", "selection", "interaction")}


def excess_of(terms: Mapping[str, Mapping[str, float]]) -> float:
    """三因子之和（= R_p − R_b，按 Brinson 恒等式）。"""
    total = sum_terms(terms)
    return total["allocation"] + total["selection"] + total["interaction"]


def shares(total: Mapping[str, float]) -> dict[str, float | None]:
    """占「三因子绝对值之和」的比例（超额可能为负，用绝对值做分母才不会出现负份额）。"""
    denom = sum(abs(float(total.get(k, 0.0)) or 0.0)
                for k in ("allocation", "selection", "interaction"))
    if denom <= 0:
        return {k: None for k in ("allocation", "selection", "interaction")}
    return {k: float(total.get(k, 0.0)) / denom
            for k in ("allocation", "selection", "interaction")}


def group_means(codes: Sequence[str], returns: Mapping[str, float],
                industry: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """按行业聚合：成员数、等权收益、行业权重（= 成员数 / 总成员数）。"""
    counts: dict[str, int] = {}
    sums: dict[str, float] = {}
    for code in codes:
        key = industry.get(code, "未分类")
        counts[key] = counts.get(key, 0) + 1
        sums[key] = sums.get(key, 0.0) + float(returns.get(code, 0.0))
    total = float(len(codes)) or 1.0
    out: dict[str, dict[str, Any]] = {}
    for key, n in counts.items():
        out[key] = {"n": n, "w": n / total, "r": sums[key] / n if n else 0.0}
    return out


def period_return(p0: float, p1: float) -> float:
    """区间收益；端点缺价/非正 → 0（不插值、不重分配，见模块说明）。"""
    if not (np.isfinite(p0) and np.isfinite(p1)) or p0 <= 0:
        return 0.0
    return float(p1 / p0 - 1.0)


def decompose_period(mkt: Any, i_start: int, i_end: int,
                     picks: Sequence[str], industry: Mapping[str, str]) -> dict[str, Any]:
    """一期 Brinson：组合=抽中的 top30，基准=全池等权买入持有。"""
    codes_p = [c for c in picks if c in mkt.cidx]
    codes_b = list(mkt.codes)
    rets = {c: period_return(float(mkt.price[i_start, mkt.cidx[c]]),
                             float(mkt.price[i_end, mkt.cidx[c]])) for c in codes_b}
    gp = group_means(codes_p, rets, industry)
    gb = group_means(codes_b, rets, industry)
    terms = brinson_terms({k: v["w"] for k, v in gp.items()},
                          {k: v["w"] for k, v in gb.items()},
                          {k: v["r"] for k, v in gp.items()},
                          {k: v["r"] for k, v in gb.items()},
                          held_p=sorted(gp), held_b=sorted(gb))
    r_p = float(np.mean([rets.get(c, 0.0) for c in codes_p])) if codes_p else 0.0
    r_b = float(np.mean([rets.get(c, 0.0) for c in codes_b]))
    total = sum_terms(terms)
    return {"terms": terms, "total": total, "r_p": r_p, "r_b": r_b,
            "excess": r_p - r_b, "n_picks": len(codes_p),
            "identity_gap": abs((total["allocation"] + total["selection"]
                                 + total["interaction"]) - (r_p - r_b))}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, map_path: str | Path = DEFAULT_MAP,
        top_n: int = TOP_N) -> dict[str, Any]:
    win = cs.load_window(data_dir, WINDOW[0], WINDOW[1], top_n)
    mkt, nav_start, picks = win["mkt"], win["nav_start"], win["picks"]
    industry = ic.load_industry_map(map_path if Path(map_path).exists() else DEFAULT_MAP)

    index_by_date = {d: i for i, d in enumerate(mkt.dates)}
    dates = sorted(picks)
    periods: list[dict[str, Any]] = []
    for k, d in enumerate(dates):
        i0 = index_by_date[d]
        i1 = index_by_date[dates[k + 1]] if k + 1 < len(dates) else len(mkt.dates) - 1
        if i1 <= i0:
            continue
        rec = decompose_period(mkt, i0, i1, picks[d], industry)
        rec["start"] = d.date().isoformat()
        rec["end"] = mkt.dates[i1].date().isoformat()
        periods.append(rec)

    yearly: dict[str, dict[str, Any]] = {}
    for rec in periods:
        y = rec["start"][:4]
        blk = yearly.setdefault(y, {"allocation": 0.0, "selection": 0.0,
                                    "interaction": 0.0, "excess": 0.0, "periods": 0})
        for key in ("allocation", "selection", "interaction", "excess"):
            blk[key] += rec["total"][key] if key != "excess" else rec["excess"]
        blk["periods"] += 1

    industry_rows: dict[str, dict[str, float]] = {}
    for rec in periods:
        for key, term in rec["terms"].items():
            row = industry_rows.setdefault(key, {"allocation": 0.0, "selection": 0.0,
                                                 "interaction": 0.0, "periods": 0})
            for name in ("allocation", "selection", "interaction"):
                row[name] += term[name]
            row["periods"] += 1

    total = sum_terms({str(i): rec["total"] for i, rec in enumerate(periods)})
    excess_sum = float(sum(r["excess"] for r in periods))
    identity_gap = max((r["identity_gap"] for r in periods), default=0.0)
    unmapped_codes = sorted({c for c in mkt.codes if c not in industry})

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW),
            "n_codes": win["n_codes"],
            "top_n": top_n,
            "periods": len(periods),
            "industry_map": str(map_path),
            "industry_map_is_pit": False,
            "unmapped_codes": len(unmapped_codes),
            "promotion_allowed": False,
            "cost_basis": "毛（不扣成本；成本对所有票一致，不改变三因子相对占比）",
        },
        "total": {k: round(v, 8) for k, v in total.items()},
        "shares": {k: (None if v is None else round(v, 6)) for k, v in shares(total).items()},
        "excess_sum": round(excess_sum, 8),
        "identity_gap_max": identity_gap,
        "identity_ok": bool(identity_gap <= IDENTITY_TOL),
        "yearly": {y: {k: (round(v, 8) if isinstance(v, float) else v)
                       for k, v in blk.items()} for y, blk in sorted(yearly.items())},
        "industries": sorted(
            [{"industry": k, **{n: round(v[n], 8) for n in
                                ("allocation", "selection", "interaction")}}
             for k, v in industry_rows.items()],
            key=lambda r: abs(r["allocation"]) + abs(r["selection"]), reverse=True),
        "verdict": verdict(total, excess_sum, len(periods)),
    }


def verdict(total: Mapping[str, float], excess_sum: float, n_periods: int) -> dict[str, Any]:
    """事先写死判据：只看「选股 vs 配置」谁占主导，不写成可盈利。"""
    a = float(total.get("allocation", 0.0))
    s = float(total.get("selection", 0.0))
    i = float(total.get("interaction", 0.0))
    dominant = "行业配置" if abs(a) > abs(s) else "个股选择"
    return {"code": "attribution_only",
            "text": (f"{n_periods} 期累计毛超额 {excess_sum * 100:+.2f}%，其中行业配置 "
                     f"{a * 100:+.2f}%、个股选择 {s * 100:+.2f}%、交互 {i * 100:+.2f}%；"
                     f"主导项是**{dominant}**（|配置| {abs(a) * 100:.2f}% vs "
                     f"|选择| {abs(s) * 100:.2f}%）。样本内归因，不是收益预测。")}


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _pct_abs(v: Any, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def render(payload: Mapping[str, Any]) -> str:
    meta = payload["meta"]
    lines: list[str] = []
    lines.append("# 超额拆解：行业配置 vs 个股选择（q-414）")
    lines.append("")
    lines.append(f"生成 {meta['generated_at']}｜窗口 {meta['window'][0]}~{meta['window'][1]}"
                 f"｜{meta['n_codes']} 只池｜top{meta['top_n']}｜{meta['periods']} 期月度区间"
                 f"｜行业映射申万一级（PIT={meta['industry_map_is_pit']}，未收录 "
                 f"{meta['unmapped_codes']} 只）｜口径：{meta['cost_basis']}")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    lines.append(payload["verdict"]["text"])
    lines.append("")
    lines.append(f"恒等式核对：逐期最大 |Σ三项 − (R_p−R_b)| = {payload['identity_gap_max']:.2e}"
                 f"（容差 {IDENTITY_TOL:g}）→ {'PASS' if payload['identity_ok'] else 'FAIL'}")
    lines.append("")
    lines.append("## 五年累计")
    lines.append("")
    lines.append("| 项 | 贡献 | 占绝对值份额 |")
    lines.append("|---|---|---|")
    for key, label in (("allocation", "行业配置"), ("selection", "个股选择"),
                       ("interaction", "交互项")):
        lines.append(f"| {label} | {_pct(payload['total'][key])} "
                     f"| {_pct_abs(payload['shares'][key])} |")
    lines.append(f"| **合计（= 毛超额）** | **{_pct(payload['excess_sum'])}** | 100.0% |")
    lines.append("")
    lines.append("## 逐年")
    lines.append("")
    lines.append("| 年 | 期数 | 毛超额 | 行业配置 | 个股选择 | 交互 | 配置/选择/交互 份额 |")
    lines.append("|---|---|---|---|---|---|---|")
    for y, blk in payload["yearly"].items():
        abs_sum = (abs(blk["allocation"]) + abs(blk["selection"]) + abs(blk["interaction"]))
        if abs_sum > 0:
            share_txt = (f"{abs(blk['allocation']) / abs_sum * 100:.1f}% / "
                         f"{abs(blk['selection']) / abs_sum * 100:.1f}% / "
                         f"{abs(blk['interaction']) / abs_sum * 100:.1f}%")
        else:
            share_txt = "—"
        lines.append(f"| {y} | {blk['periods']} | {_pct(blk['excess'])} "
                     f"| {_pct(blk['allocation'])} | {_pct(blk['selection'])} "
                     f"| {_pct(blk['interaction'])} | {share_txt} |")
    lines.append("")
    lines.append("## 行业贡献 Top 12（五年累计，按 |配置|+|选择| 排序）")
    lines.append("")
    lines.append("| 行业 | 行业配置 | 个股选择 | 交互 |")
    lines.append("|---|---|---|---|")
    for row in payload["industries"][:12]:
        lines.append(f"| {row['industry']} | {_pct(row['allocation'])} "
                     f"| {_pct(row['selection'])} | {_pct(row['interaction'])} |")
    lines.append("")
    lines.append("## 读法 / 边界")
    lines.append("")
    lines.append("- 配置项 = 超配/低配某行业 × 该行业基准收益；选择项 = 行业权重照基准时，"
                 "在行业内选票带来的增量；交互项是两者同时偏离的部分。")
    lines.append("- 基准是**池内等权**而非指数权重，所以「配置」衡量的是「相对池内行业分布的超配」，"
                 "不是相对沪深 300 的超配。")
    lines.append("- 行业映射是现势快照（非 PIT），五年里真实行业归属变化未还原，"
                 "配置项的绝对值会被这一层噪声影响；只用于判断「主导项是谁」，不用于精确拆分。")
    lines.append("- 区间收益按等权买入持有、端点缺价记 0，未扣成本、未做停牌处理。")
    lines.append("- `promotion_allowed=false`，不改生产参数、不碰 `strategy/`。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="超额拆解：行业配置 vs 个股选择（q-414）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--map", default=str(DEFAULT_MAP))
    ap_.add_argument("--out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)
    payload = run(args.data_dir, args.map)
    Path(args.out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
    print(f"窗口 {WINDOW[0]}~{WINDOW[1]}｜{payload['meta']['periods']} 期"
          f"｜毛超额 {_pct(payload['excess_sum'])}"
          f"｜配置 {_pct(payload['total']['allocation'])}"
          f"｜选择 {_pct(payload['total']['selection'])}"
          f"｜交互 {_pct(payload['total']['interaction'])}")
    print(f"恒等式 {'PASS' if payload['identity_ok'] else 'FAIL'}"
          f"（{payload['identity_gap_max']:.2e}）")
    print(payload["verdict"]["text"])
    print(f"报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
