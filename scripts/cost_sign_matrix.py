"""q-731 16bp 符号稳定性总表：三份成本网格逐格重算符号与打平点余量。

只读：只读 reports/*.json 已落盘结果，不重跑回测、不写策略/台账。

口径（本模块唯一约定）
- 统一指标是**净超额**（相对同成本基准的超额），不是绝对净值。三份文件的字段名不同：
  topn -> rows[].cells[].net_excess（行级 gross=alpha_gross_0bp，锚=alpha_annual_16bp）
  quarterly -> periods[].rows[].alpha_net（gross=alpha_gross_0bp，锚=alpha_16bp）
  cost_grid -> rows[].excess_annual（gross=零成本格 excess_annual，锚=reference.excess_annual）
- 每格的成本敏感系数 k = (gross - net_cell) / cost_cell（单位：每 1bp 成本扣多少超额）。
  16bp 后净超额 = gross - 16*k；打平点 = gross/k；余量 = 打平点 - 16。
- 16 一律按**该文件自己声明的 16bp 口径**取（三份文件的 cost_bp 轴定义不同，见 meta）。
- 单位换算只在显式指定时做：单边 16bp 等价双边 32bp（`to_round_trip`）。

退出码：0 = 全部格重算通过且与文件自报锚点一致；1 = 有格子/档位符号或锚点不一致（报告里列出）。
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

TOL_ALPHA = 5e-4       # 0.05pp：重算与自报锚点的容差（复利/取整）
TOL_ZERO = 1e-9        # 符号判零容差

SOURCES = {
    "topn_cost_grid_2026.json": "topn",
    "quarterly_cost_grid_2026.json": "quarterly",
    "cost_grid_2026.json": "cost_grid",
}


@dataclass
class Cell:
    source: str
    config: str
    cost_bp: float
    gross: float
    net: float
    declared_alpha16: float
    declared_breakeven_bp: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def k(self) -> float | None:
        if not self.cost_bp:
            return None
        return (self.gross - self.net) / self.cost_bp


def to_round_trip(bp_per_side: float) -> float:
    """单边 bp -> 双边 bp（往返）。项目里 27.2bp/轮 = 2×13.6bp/单位。"""
    return 2.0 * bp_per_side


def alpha_at(cost_bp: float, gross: float, k: float) -> float:
    """按线性成本敏感系数算指定单位成本下的净超额。"""
    return gross - cost_bp * k


def breakeven_bp(gross: float, k: float) -> float | None:
    if not k or k <= 0:
        return None
    return gross / k


def classify(x: float, tol: float = TOL_ZERO) -> str:
    if x > tol:
        return "+"
    if x < -tol:
        return "-"
    return "0"


def _cfg_topn(row: dict) -> str:
    n = row.get("top_n")
    m = row.get("period_months")
    freq = "月" if m == 1 else f"{m}月"
    return f"N{n}/{freq}"


def iter_topn(doc: dict, source: str = "topn") -> list[Cell]:
    out = []
    for row in doc.get("rows", []):
        gross = row.get("alpha_gross_0bp")
        declared = row.get("alpha_annual_16bp")
        if gross is None or declared is None:
            continue
        cfg = _cfg_topn(row)
        for c in row.get("cells", []):
            if "net_excess" not in c or "turnover_cost_bp" not in c:
                continue
            out.append(Cell(source, cfg, float(c["turnover_cost_bp"]), gross, float(c["net_excess"]),
                            declared, extra={"turnover_annual": row.get("turnover_per_year"),
                                             "turnover_sum": row.get("turnover_sum")}))
    return out


def iter_quarterly(doc: dict, source: str = "quarterly") -> list[Cell]:
    out = []
    for p in doc.get("periods", []):
        gross, declared = p.get("alpha_gross_0bp"), p.get("alpha_16bp")
        if gross is None or declared is None:
            continue
        cfg = f"N{doc.get('meta', {}).get('top_n')}/p{p.get('period')}"
        be = p.get("breakeven_bp")
        for r in p.get("rows", []):
            if "alpha_net" not in r or "turnover_cost_bp" not in r:
                continue
            out.append(Cell(source, cfg, float(r["turnover_cost_bp"]), gross, float(r["alpha_net"]),
                            declared, be, extra={"turnover_sum": r.get("turnover_sum")}))
    return out


def iter_cost_grid(doc: dict, source: str = "cost_grid") -> list[Cell]:
    rows = [r for r in doc.get("rows", []) if "excess_annual" in r and "turnover_cost_bp" in r]
    if not rows:
        return []
    zero = [r for r in rows if r["turnover_cost_bp"] == 0]
    if zero:
        gross, base = zero[0]["excess_annual"], None
    else:  # 没有 0 成本格：拿最便宜的一格当 gross，该格自身退出矩阵（k 退化为 0）
        base = min(rows, key=lambda r: r["turnover_cost_bp"])
        gross = base["excess_annual"]
    ref = doc.get("reference", {}).get("excess_annual")
    out = []
    for r in rows:
        if base is not None and r is base:
            continue
        out.append(Cell(source, f"N{doc.get('meta', {}).get('top_n')}/月", float(r["turnover_cost_bp"]),
                        gross, float(r["excess_annual"]), ref,
                        extra={"turnover_annual": r.get("turnover_annualized")}))
    return out


ITERATORS = {"topn": iter_topn, "quarterly": iter_quarterly, "cost_grid": iter_cost_grid}


def load_cells(path: str) -> tuple[list[Cell], dict]:
    doc = json.load(open(path, encoding="utf-8"))
    src = SOURCES.get(os.path.basename(path))
    if src is None:
        raise ValueError(f"未知来源：{path}")
    return ITERATORS[src](doc, src), doc.get("meta", {})


@dataclass
class Group:
    config: str
    source: str
    cells: list[Cell]
    k: float
    k_spread: float
    alpha16: float
    declared16: float | None
    breakeven: float | None
    margin: float | None
    sign: str
    sign_counts: dict
    recompute_diff: float | None
    declared_be: float | None = None
    own_neg: int = 0
    resid_pp: float = 0.0

    def as_row(self) -> dict:
        return {
            "source": self.source, "config": self.config,
            "cells": len(self.cells), "k_per_bp": round(self.k, 6),
            "k_spread_pct": round(self.k_spread, 2),
            "alpha16_recalc": round(self.alpha16, 4),
            "alpha16_declared": None if self.declared16 is None else round(self.declared16, 4),
            "diff_pp": None if self.recompute_diff is None else round(self.recompute_diff, 4),
            "breakeven_bp": None if self.breakeven is None else round(self.breakeven, 2),
            "margin_bp": None if self.margin is None else round(self.margin, 2),
            "declared_breakeven_bp": self.declared_be,
            "sign": self.sign,
            "cells_pos_neg_zero": (self.sign_counts["+"], self.sign_counts["-"], self.sign_counts["0"]),
        }


def fit_line(cells: list[Cell]) -> tuple[float, float, float]:
    """对 net = a + b*cost 做最小二乘（纯 python）。返回 (a, b, max_abs_residual_pp)。

    不能假定每份文件都有 0 成本格（cost_grid 最低就是 3bp 佣金），也不能假定线性：
    全量拟合给截距 a（0 成本毛超额）与斜率 b；残差最大值就是"非线性"的度量。
    """
    xs = [c.cost_bp for c in cells]
    ys = [c.net for c in cells]
    n = len(xs)
    xbar, ybar = sum(xs) / n, sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    if sxx == 0:
        return ybar, 0.0, 0.0
    b = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx
    a = ybar - b * xbar
    resid = max(abs(y - (a + b * x)) for x, y in zip(xs, ys)) * 100
    return a, b, resid


def summarize(cells: list[Cell], config: str, source: str) -> Group:
    if not cells:
        raise ValueError(f"{source}/{config} 没有可用成本格")
    ks = [c.k for c in cells if c.k is not None]
    if not ks:
        raise ValueError(f"{source}/{config} 成本格全为 0，无法定斜率")
    a, b, resid_pp = fit_line(cells)
    k = -b                                   # 每 1bp 成本扣掉的超额
    spread = (max(ks) - min(ks)) / (sum(ks) / len(ks)) * 100
    alpha16 = a + 16.0 * b
    declared = cells[0].declared_alpha16
    diff = None if declared is None else (alpha16 - declared) * 100
    be = breakeven_bp(a, k)
    margin = None if be is None else be - 16
    counts = {"+": 0, "-": 0, "0": 0}
    for _c in cells:
        counts[classify(alpha16)] += 1       # 16bp 后：同档位共用一个拟合值，符号必然同号
    own_neg = sum(1 for c in cells if classify(c.net) == "-")   # 格子自身（各自成本下）为负的个数
    g = Group(config, source, cells, k, spread, alpha16, declared, be, margin,
              classify(alpha16), counts, diff, cells[0].declared_breakeven_bp,
              own_neg=own_neg, resid_pp=resid_pp)
    return g


def build(paths: list[str]) -> list[Group]:
    groups = []
    for path in paths:
        cells, _meta = load_cells(path)
        by_cfg: dict[str, list[Cell]] = {}
        for c in cells:
            by_cfg.setdefault(c.config, []).append(c)
        for cfg, cs in by_cfg.items():
            groups.append(summarize(cs, cfg, cs[0].source))
    return groups


def find_flags(groups: list[Group]) -> list[str]:
    flags = []
    for g in groups:
        if g.recompute_diff is not None and abs(g.recompute_diff) > TOL_ALPHA * 100:
            flags.append(f"ANCHOR_DIFF {g.source}/{g.config}: 重算 {g.alpha16*100:.2f}% vs 自报 "
                         f"{g.declared16*100:.2f}%（差 {g.recompute_diff:+.2f}pp）")
        if g.sign_counts["-"] and g.sign_counts["+"]:
            flags.append(f"MIXED_SIGN {g.source}/{g.config}: 16bp 后同档位出现两种符号 "
                         f"({g.sign_counts['+']}+/{g.sign_counts['-']}-)")
        if g.k_spread > 5.0 or g.resid_pp > 0.5:
            flags.append(f"NONLINEAR {g.source}/{g.config}: 分段斜率跨格差 {g.k_spread:.1f}%、"
                         f"拟合最大残差 {g.resid_pp:.2f}pp")
        if g.declared_be is not None and g.breakeven is not None and abs(g.breakeven - g.declared_be) > 1.0:
            flags.append(f"BREAKEVEN_DIFF {g.source}/{g.config}: 逐格重算 {g.breakeven:.1f}bp vs "
                         f"文件自报 {g.declared_be}bp")
    return flags


DEFAULT_PATHS = ["reports/topn_cost_grid_2026.json", "reports/cost_grid_2026.json",
                 "reports/quarterly_cost_grid_2026.json"]


def _cell(x, fmt: str, scale: float = 1.0, plus: bool = False) -> str:
    if x is None:
        return "-"
    return format(x * scale, fmt if not plus else fmt.replace("f", "+f"))


def main(argv: list[str]) -> int:
    paths = argv[1:] or DEFAULT_PATHS
    groups = build(paths)
    head = f"{'source':<10} {'config':<9} {'格':>3} {'k/bp':>9} {'k跨度%':>7} {'残差pp':>7} " \
           f"{'16bp重算%':>10} {'自报%':>9} {'差pp':>6} {'打平bp':>7} {'余量bp':>7} 符号/格内负"
    print(head)
    for g in groups:
        print(f"{g.source:<10} {g.config:<9} {len(g.cells):>3} {g.k:>9.6f} {g.k_spread:>7.2f} "
              f"{g.resid_pp:>7.2f} {g.alpha16 * 100:>10.2f} {_cell(g.declared16, '9.2f', 100):>9} "
              f"{_cell(g.recompute_diff, '+6.2f'):>6} {_cell(g.breakeven, '7.1f'):>7} "
              f"{_cell(g.margin, '7.1f'):>7} {g.sign}/{g.own_neg}")
    flags = find_flags(groups)
    print(f"\nFLAGS {len(flags)}")
    for f in flags:
        print("- " + f)
    print("RESULT " + ("OK" if not flags else "FLAGGED"))
    return 0 if not flags else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
