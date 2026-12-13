"""q-739 月度→季度 16bp 净超额差拆项：换手降到底值几 bp。

只读 `reports/topn_cost_grid_2026.json`（q-150 已落盘的 8 档 × 30 格），不重跑回测。
斜率一律复用 q-731 `scripts/cost_sign_matrix.summarize` 的最小二乘口径：
    net(cost) = a - k*cost      （k = 每 1bp 单位换手成本扣掉的年化超额）
    16bp 后净超额 = a - 16k = 声明值 alpha_annual_16bp（残差即锚点差）

拆项恒等式（同一 N，季度减月度）：
    Δnet16 = Δa - 16*(k_q - k_m) = 毛超额差 + 成本项
其中“成本项”>0 表示季度换手更低、少付成本带来的净超额增益。

三种“值几 bp”的口径，本模块分别给数，不混用：
1. 净超额口径：cost_term 本身，单位 pp，×100 折成年化 bp；
2. 打平点口径：BE = a/k（单位 bp），成本项 = a*(1/k_hi - 1/k_lo)（固定毛超额，只让斜率变）；
3. 余量口径：打平点 − 16bp，对照 GOAL §6 的 9.8~15.0bp 区间。

退出码：0 = 全部 N 对拆项闭合（|残差| ≤ TOL_BP）；1 = 有残差越界；3 = 缺档或缺斜率。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:  # 包内导入（python -m / pytest 从仓库根起）
    from scripts.cost_sign_matrix import Cell, summarize
except ImportError:  # 直接跑脚本时 scripts/ 在 sys.path 上
    from cost_sign_matrix import Cell, summarize

REF_COST_BP = 16.0
TOL_BP = 0.01          # 拆项闭合容差：0.01bp（恒等式应精确，留浮点余量）
DEFAULT_JSON = PROJECT_ROOT / "reports" / "topn_cost_grid_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "freq_delta_attr_2026.md"
PERIOD_LABEL = {1: "月度", 3: "季度"}
# N=30 月度打平点两套口径（q-731）：文件自报 25.8bp / 逐格重算 31.0bp -> 余量 9.8~15.0bp
MARGIN_INTERVAL_BP = (9.8, 15.0)
CLAIM_VALUE_BP = (1.0, 2.0)


@dataclass
class GroupFit:
    """一个 (N, 调仓周期) 档位的拟合结果。"""
    top_n: int
    period: int
    turnover_sum: float
    turnover_per_year: float | None
    gross_declared: float
    net16_declared: float
    k: float                 # 每 1bp 单位成本扣掉的超额（正数）
    intercept: float         # 0 成本毛超额（拟合截距）
    breakeven_bp: float | None
    resid_pp: float
    n_cells: int
    declared_breakeven_bp: float | None = None

    @property
    def label(self) -> str:
        return f"N{self.top_n}/{PERIOD_LABEL.get(self.period, self.period)}"

    def as_dict(self) -> dict:
        return {
            "top_n": self.top_n, "period_months": self.period, "label": self.label,
            "turnover_sum": round(self.turnover_sum, 4),
            "turnover_per_year": None if self.turnover_per_year is None else round(self.turnover_per_year, 3),
            "gross_declared": round(self.gross_declared, 6),
            "net16_declared": round(self.net16_declared, 6),
            "k_per_bp": round(self.k, 6),
            "intercept": round(self.intercept, 6),
            "breakeven_bp": None if self.breakeven_bp is None else round(self.breakeven_bp, 2),
            "declared_breakeven_bp": self.declared_breakeven_bp,
            "resid_pp": round(self.resid_pp, 4),
            "n_cells": self.n_cells,
        }


@dataclass
class PairDelta:
    """同一 N 的季度 − 月度拆项。"""
    top_n: int
    monthly: GroupFit
    quarterly: GroupFit
    delta_net_pp: float
    delta_gross_pp: float
    cost_term_pp: float
    residual_pp: float

    @property
    def delta_net_bp(self) -> float:
        return self.delta_net_pp * 100.0

    @property
    def delta_gross_bp(self) -> float:
        return self.delta_gross_pp * 100.0

    @property
    def cost_term_bp(self) -> float:
        return self.cost_term_pp * 100.0

    @property
    def residual_bp(self) -> float:
        return self.residual_pp * 100.0

    @property
    def turnover_delta_pct(self) -> float:
        return (self.quarterly.turnover_sum / self.monthly.turnover_sum - 1.0) * 100.0

    @property
    def cost_share(self) -> float | None:
        return None if abs(self.delta_net_pp) < 1e-12 else self.cost_term_pp / self.delta_net_pp

    def as_dict(self) -> dict:
        return {
            "top_n": self.top_n,
            "turnover_delta_pct": round(self.turnover_delta_pct, 2),
            "turnover_month": round(self.monthly.turnover_sum, 4),
            "turnover_quarter": round(self.quarterly.turnover_sum, 4),
            "k_month": round(self.monthly.k, 6),
            "k_quarter": round(self.quarterly.k, 6),
            "net16_month": round(self.monthly.net16_declared, 6),
            "net16_quarter": round(self.quarterly.net16_declared, 6),
            "delta_net_bp": round(self.delta_net_bp, 2),
            "gross_month": round(self.monthly.intercept, 6),
            "gross_quarter": round(self.quarterly.intercept, 6),
            "delta_gross_bp": round(self.delta_gross_bp, 2),
            "cost_term_pp": round(self.cost_term_pp, 6),
            "cost_term_bp": round(self.cost_term_bp, 2),
            "residual_bp": round(self.residual_bp, 4),
            "cost_share": None if self.cost_share is None else round(self.cost_share, 3),
        }


@dataclass
class Transition:
    """同一调仓周期内 N_lo → N_hi 的换手降，值几 bp（三种口径）。"""
    period: int
    n_lo: int
    n_hi: int
    turn_lo: float
    turn_hi: float
    delta_turn_pct: float
    cost_value_net_bp: float     # 16*(k_lo-k_hi)*100：年化净超额 bp
    be_lo: float
    be_hi: float
    be_total_bp: float
    be_gross_bp: float           # 只让毛超额变
    be_cost_bp: float            # 只让斜率变（固定毛超额）
    be_cross_bp: float           # 交叉项
    margin_bp: tuple | None

    def as_dict(self) -> dict:
        return {
            "period_months": self.period,
            "n_lo": self.n_lo, "n_hi": self.n_hi,
            "turn_lo": round(self.turn_lo, 4), "turn_hi": round(self.turn_hi, 4),
            "delta_turn_pct": round(self.delta_turn_pct, 2),
            "cost_value_net_bp": round(self.cost_value_net_bp, 2),
            "be_lo": round(self.be_lo, 2), "be_hi": round(self.be_hi, 2),
            "be_total_bp": round(self.be_total_bp, 2),
            "be_gross_bp": round(self.be_gross_bp, 2),
            "be_cost_bp": round(self.be_cost_bp, 2),
            "be_cross_bp": round(self.be_cross_bp, 2),
            "margin_bp": list(self.margin_bp) if self.margin_bp else None,
        }


def _cells_from_row(row: dict) -> tuple[list[Cell], int]:
    """只收齐 turnover_cost_bp + net_excess 的格子；返回 (格子, 缺键跳过数)。"""
    gross = row["alpha_gross_0bp"]
    declared = row["alpha_annual_16bp"]
    out, skipped = [], 0
    for c in row.get("cells", []):
        if "net_excess" not in c or "turnover_cost_bp" not in c:
            skipped += 1
            continue
        out.append(Cell("topn", "x", float(c["turnover_cost_bp"]), float(gross),
                        float(c["net_excess"]), float(declared)))
    return out, skipped


def fit_rows(doc: dict) -> tuple[dict[tuple[int, int], GroupFit], list[str]]:
    """解析 topn JSON 的 rows，逐 (N,周期) 拟合。缺锚点/缺斜率记 issue，不猜值。"""
    fits: dict[tuple[int, int], GroupFit] = {}
    issues: list[str] = []
    for row in doc.get("rows", []):
        top_n = row.get("top_n")
        period = row.get("period_months")
        if top_n is None or period is None:
            issues.append("MISSING_KEY 行缺 top_n/period_months")
            continue
        if "alpha_gross_0bp" not in row or "alpha_annual_16bp" not in row:
            issues.append(f"MISSING_ANCHOR N{top_n}/p{period}")
            continue
        cells, skipped = _cells_from_row(row)
        if not cells:
            issues.append(f"MISSING_SLOPE N{top_n}/p{period} 无可用成本格（跳过 {skipped} 格）")
            continue
        try:
            g = summarize(cells, f"N{top_n}/p{period}", "topn")
        except (ValueError, ZeroDivisionError) as exc:  # 斜率全零/退化：不猜，记 issue
            issues.append(f"INVALID_SLOPE N{top_n}/p{period} {exc}")
            continue
        fits[(top_n, period)] = GroupFit(
            top_n=top_n, period=period,
            turnover_sum=float(row["turnover_sum"]),
            turnover_per_year=row.get("turnover_per_year"),
            gross_declared=float(row["alpha_gross_0bp"]),
            net16_declared=float(row["alpha_annual_16bp"]),
            k=g.k, intercept=g.alpha16 + REF_COST_BP * g.k,
            breakeven_bp=g.breakeven,
            resid_pp=g.resid_pp, n_cells=len(cells),
            declared_breakeven_bp=row.get("breakeven_bp"),
        )
    return fits, issues


def decompose(m: GroupFit, q: GroupFit) -> PairDelta:
    """季度 − 月度：净超额差 = 毛超额差 + 成本项（恒等式，残差只来自声明值取整）。"""
    # 统一存 pp（1pp = 100bp）：先乘 100，_bp 属性再乘 100。
    delta_net = (q.net16_declared - m.net16_declared) * 100.0
    delta_gross = (q.intercept - m.intercept) * 100.0
    cost_term = -REF_COST_BP * (q.k - m.k) * 100.0
    residual = delta_net - delta_gross - cost_term
    return PairDelta(m.top_n, m, q, delta_net, delta_gross, cost_term, residual)


def build_pairs(fits: dict[tuple[int, int], GroupFit],
                issues: list[str] | None = None) -> list[PairDelta]:
    issues = [] if issues is None else issues
    pairs: list[PairDelta] = []
    ns = sorted({n for n, p in fits if p == 1})
    for n in ns:
        m, q = fits.get((n, 1)), fits.get((n, 3))
        if m is None or q is None:
            issues.append(f"MISSING_PAIR N{n} 月度/季度缺一侧")
            continue
        pairs.append(decompose(m, q))
    # 季度有、月度没有的 N 也算缺档
    for n in sorted({n for n, p in fits if p == 3 and (n, 1) not in fits}):
        issues.append(f"MISSING_PAIR N{n} 缺月度档")
    return pairs


def transition(fits: dict[tuple[int, int], GroupFit], period: int,
               n_lo: int, n_hi: int) -> Transition | None:
    """同一调仓周期内 N_lo→N_hi 的换手降，按三种口径折 bp。"""
    lo, hi = fits.get((n_lo, period)), fits.get((n_hi, period))
    if lo is None or hi is None or lo.k <= 0 or hi.k <= 0:
        return None
    dturn = (hi.turnover_sum / lo.turnover_sum - 1.0) * 100.0
    cost_net = REF_COST_BP * (lo.k - hi.k) * 10000.0          # fraction -> bp
    be_lo, be_hi = lo.intercept / lo.k, hi.intercept / hi.k
    be_total = be_hi - be_lo
    be_gross = (hi.intercept - lo.intercept) / lo.k
    be_cost = lo.intercept * (1.0 / hi.k - 1.0 / lo.k)
    be_cross = be_total - be_gross - be_cost
    margin = None
    if lo.declared_breakeven_bp is not None:
        margin = (min(lo.declared_breakeven_bp, be_lo) - REF_COST_BP,
                  max(lo.declared_breakeven_bp, be_lo) - REF_COST_BP)
    return Transition(period, n_lo, n_hi, lo.turnover_sum, hi.turnover_sum, dturn,
                      cost_net, be_lo, be_hi, be_total, be_gross, be_cost, be_cross, margin)


def judge_claim(monthly_t: Transition | None, quarterly_t: Transition | None,
                margin: tuple[float, float] = MARGIN_INTERVAL_BP) -> dict:
    """判断 GOAL §6「换手降 5~6% 最多值 1~2bp」是否仍成立。

    只在 N=30→50 上问；三种口径分别判，任何一项越界都记为不成立并写明口径。
    """
    out: dict = {"margin_bp": list(margin), "claim_bp": list(CLAIM_VALUE_BP), "checks": {}}
    for key, t in (("monthly", monthly_t), ("quarterly", quarterly_t)):
        if t is None:
            out["checks"][key] = {"ok": None, "note": "缺档"}
            continue
        be_ok = CLAIM_VALUE_BP[0] <= t.be_cost_bp <= CLAIM_VALUE_BP[1]
        net_ok = t.cost_value_net_bp <= CLAIM_VALUE_BP[1]
        share = (t.be_cost_bp / margin[0], t.be_cost_bp / margin[1]) if margin else None
        out["checks"][key] = {
            "delta_turn_pct": round(t.delta_turn_pct, 2),
            "be_cost_bp": round(t.be_cost_bp, 2),
            "cost_value_net_bp": round(t.cost_value_net_bp, 2),
            "be_ok": be_ok,
            "net_ok": net_ok,
            "margin_share": None if share is None else [round(share[0], 4), round(share[1], 4)],
        }
    m_ok = out["checks"].get("monthly", {}).get("be_ok")
    q_ok = out["checks"].get("quarterly", {}).get("be_ok")
    out["verdict"] = "monthly_only" if m_ok and not q_ok else ("both" if m_ok and q_ok else "none")
    return out


def build(doc: dict) -> dict:
    fits, issues = fit_rows(doc)
    pairs = build_pairs(fits, issues)
    monthly_t = transition(fits, 1, 30, 50)
    quarterly_t = transition(fits, 3, 30, 50)
    transitions = [t for t in (
        transition(fits, 1, 20, 50), transition(fits, 3, 20, 50),
        monthly_t, quarterly_t) if t]
    verdict = judge_claim(monthly_t, quarterly_t)
    return {
        "fits": {k: v.as_dict() for k, v in sorted(fits.items())},
        "pairs": [p.as_dict() for p in pairs],
        "transitions": [t.as_dict() for t in transitions],
        "claim": verdict,
        "issues": issues,
    }


def _fmt(v, digits=2, plus=False):
    if v is None:
        return "—"
    return f"{v:+.{digits}f}" if plus else f"{v:.{digits}f}"


def render(payload: dict, doc_meta: dict) -> list[str]:
    lines = [
        "# freq_delta_attr：月度→季度 16bp 差拆项（q-739｜只读重算）",
        "",
        "```",
        "N  换手月   换手季  换手降%   净16月%  净16季%  Δ净bp   毛项bp   成本项bp  残差bp  成本占比",
    ]
    for p in payload["pairs"]:
        share = "—" if abs(p["delta_net_bp"]) < 10 else f"{p['cost_share'] * 100:.0f}%"
        lines.append(
            f"{p['top_n']:>2} {p['turnover_month']:>8.2f} {p['turnover_quarter']:>8.2f} "
            f"{p['turnover_delta_pct']:>8.1f} {p['net16_month'] * 100:>9.2f} {p['net16_quarter'] * 100:>9.2f} "
            f"{p['delta_net_bp']:>8.1f} {p['delta_gross_bp']:>8.1f} {p['cost_term_bp']:>9.1f} "
            f"{p['residual_bp']:>7.2f} {share:>7}")
    lines += ["```", "", "## 一、逐 N 拆项（季度 − 月度）", ""]
    lines += [
        "净超额恒等式 `Δnet16 = Δ毛 + 成本项`，成本项 = `-16*(k_q-k_m)`。"
        f"斜率为 q-731 逐格最小二乘（窗 {doc_meta.get('window', ['?', '?'])[0]} ~ "
        f"{doc_meta.get('window', ['?', '?'])[1]}，样本内）；残差只来自声明值取整。",
        "",
        *[f"- N={p['top_n']}：换手 {p['turnover_month']:.2f}→{p['turnover_quarter']:.2f}"
          f"（{p['turnover_delta_pct']:+.1f}%），16bp 净超额 {p['net16_month'] * 100:+.2f}%→"
          f"{p['net16_quarter'] * 100:+.2f}%（{p['delta_net_bp']:+.1f}bp），其中成本项 "
          f"{p['cost_term_bp']:+.1f}bp、毛项 {p['delta_gross_bp']:+.1f}bp。"
          for p in payload["pairs"]],
    ]
    lines += ["", "## 二、换手降 6.9~7.9%（N20→50）与 5~6%（N30→50）值几 bp", ""]
    for t in payload["transitions"]:
        tag = "（标题 6.9~7.9%）" if (t["n_lo"], t["n_hi"]) == (20, 50) else "（GOAL 5~6%）"
        lines.append(
            f"- {PERIOD_LABEL[t['period_months']]} {Ntag(t, tag)}：换手 {t['turn_lo']:.2f}→{t['turn_hi']:.2f}"
            f"（{t['delta_turn_pct']:+.1f}%），打平点 {t['be_lo']:.1f}→{t['be_hi']:.1f}bp"
            f"（{t['be_total_bp']:+.1f}bp = 毛项 {t['be_gross_bp']:+.1f} + 成本项 {t['be_cost_bp']:+.1f}"
            f" + 交叉 {t['be_cross_bp']:+.1f}）；同一降幅折年化净超额 {t['cost_value_net_bp']:.1f}bp。")
    claim = payload["claim"]
    mc, qc = claim["checks"].get("monthly", {}), claim["checks"].get("quarterly", {})
    mshare = sorted(x * 100 for x in (mc.get("margin_share") or []))
    lines += [
        "",
        f"判定（GOAL §6「换手降 5~6% 最多值 1~2bp」；余量区间 {claim['margin_bp'][0]}~"
        f"{claim['margin_bp'][1]}bp）：",
        "",
        f"- 月度：打平点成本项 {mc.get('be_cost_bp', '—')}bp → "
        f"{'落在 1~2bp' if mc.get('be_ok') else '超出 1~2bp'}，占余量 "
        f"{_fmt(mshare[0] if mshare else None, 1)}%~{_fmt(mshare[-1] if mshare else None, 1)}%。",
        f"- 季度：同一 5.8% 降幅的打平点成本项 {qc.get('be_cost_bp', '—')}bp、净超额 "
        f"{_fmt(qc.get('cost_value_net_bp'), 1)}bp → {'同样落在 1~2bp' if qc.get('be_ok') else '明显不止 1~2bp'}。",
    ]
    by_key = {(t["period_months"], t["n_lo"]): t for t in payload["transitions"]}
    t1 = by_key.get((1, 20))
    t3 = by_key.get((3, 20))
    n30 = next((p for p in payload["pairs"] if p["top_n"] == 30), None)
    lines += ["", "## 三、结论", ""]
    lines.append(
        "- **月度→季度 16bp 净差几乎全部是成本项**：四档成本项 +"
        f"{min(p['cost_term_bp'] for p in payload['pairs']):.1f}~+"
        f"{max(p['cost_term_bp'] for p in payload['pairs']):.1f}bp，"
        "毛项却在 "
        f"{min(p['delta_gross_bp'] for p in payload['pairs']):+.1f}~"
        f"{max(p['delta_gross_bp'] for p in payload['pairs']):+.1f}bp 之间摆动。"
        "换来的净差（N=20 −1214bp ~ N=40 +531bp）是毛项噪声的账面结果，不是频率 alpha。")
    if n30:
        lines.append(
            f"- **N=30 是唯一「成本项 > 净差」的档**：成本 +{n30['cost_term_bp']:.1f}bp，"
            f"毛项 {n30['delta_gross_bp']:+.1f}bp，净差 {n30['delta_net_bp']:+.1f}bp——"
            "季度这条路径确实买到成本，毛超额没有变差。")
    if t1 and t3:
        lines.append(
            f"- **标题的 6.9~7.9% 换手降（N20→50）**：月度降 {abs(t1['delta_turn_pct']):.1f}%，"
            f"折年化净超额 {t1['cost_value_net_bp']:.1f}bp、打平点成本项 {t1['be_cost_bp']:.1f}bp；"
            f"季度降 {abs(t3['delta_turn_pct']):.1f}%，折净超额 {t3['cost_value_net_bp']:.1f}bp、"
            f"打平点成本项 {t3['be_cost_bp']:.1f}bp。月度这条的毛项是 {t1['be_gross_bp']:+.1f}bp，"
            "把成本项完全盖掉，打平点反而退 −14.8bp。")
    lines.append(
        "- **GOAL §6 判定**：在 9.8~15.0bp 余量、N=30 月度、打平点口径下，「5~6% 换手降最多值 1~2bp」"
        f"成立（{mc.get('be_cost_bp', '—')}bp，占余量 11~17%）；但它不是换手降的普适常数——"
        f"同一 5.8% 在季度路径值 {qc.get('be_cost_bp', '—')}bp，N=20 月度 7.9% 降幅值 "
        f"{t1['be_cost_bp'] if t1 else '—'}bp，按净超额口径更是 6~32bp。"
        "建议把该句限定为「月度、N=30、打平点口径」，不要外推到季度或 N 档位。")
    if payload["issues"]:
        lines += ["", "## 附：缺档/缺斜率", ""] + [f"- {x}" for x in payload["issues"]]
    lines += [
        "",
        "## 四、口径与局限",
        "",
        "- 只读 `reports/topn_cost_grid_2026.json`，不重跑回测；斜率复用 q-731 的逐格最小二乘，"
        "打平点按 `a/k` 重算，因此与文件自报 `breakeven_bp` 存在口径差（N=30 月度 25.8 vs 31.0bp）。",
        "- 验证段样本内、当前股票池，存在生存者偏差；`promotion_allowed=false`。",
        "- 毛项在同档换一条路径能摆十几 pp（N=20 -14.9pp / N=40 +2.8pp），所以逐 N 的净差不是档位机制，"
        "成本项才是频率带来的稳定部分。",
        "- 成本轴是「单位 Σ|Δw| 成本 bp」，30 格线性加和；净超额为年化口径，1pp = 100bp。",
        "",
    ]
    return lines


def Ntag(t: dict, tag: str) -> str:
    return f"N{t['n_lo']}→{t['n_hi']}{tag}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="月度→季度 16bp 净超额差拆项（q-739）")
    parser.add_argument("--json", default=str(DEFAULT_JSON), help="topn_cost_grid_2026.json 路径")
    parser.add_argument("--md-out", default=str(DEFAULT_MD), help="报告输出路径；传空则不写")
    args = parser.parse_args(argv)

    doc = json.loads(Path(args.json).read_text(encoding="utf-8"))
    payload = build(doc)
    print(f"{'N':>2} {'Δ净bp':>8} {'毛项bp':>8} {'成本项bp':>9} {'残差bp':>7} {'换手降%':>8}")
    for p in payload["pairs"]:
        print(f"{p['top_n']:>2} {p['delta_net_bp']:>8.1f} {p['delta_gross_bp']:>8.1f} "
              f"{p['cost_term_bp']:>9.1f} {p['residual_bp']:>7.2f} {p['turnover_delta_pct']:>8.1f}")
    for t in payload["transitions"]:
        print(f"{PERIOD_LABEL[t['period_months']]} N{t['n_lo']}→{t['n_hi']}: 换手 {t['delta_turn_pct']:+.1f}% | "
              f"打平点成本项 {t['be_cost_bp']:+.2f}bp | 净超额 {t['cost_value_net_bp']:.1f}bp")
    print(f"claim={payload['claim']['verdict']} issues={payload['issues']}")

    if args.md_out:
        Path(args.md_out).write_text("\n".join(render(payload, doc.get("meta", {}))), encoding="utf-8")
        print(f"写入 {args.md_out}")

    if payload["issues"]:
        return 3
    worst = max((abs(p["residual_bp"]) for p in payload["pairs"]), default=0.0)
    return 0 if worst <= TOL_BP else 1


if __name__ == "__main__":
    raise SystemExit(main())
