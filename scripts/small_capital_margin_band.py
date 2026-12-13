"""q-737 小资金安全边际区间化：把 9.8~15.0bp 余量落到 2/5/7/10 万本金。

只读：只读 reports/small_capital_breakeven_2026.json 已落盘结果，不重跑回测、不改 GOAL 数字、
不写策略/台账、不覆盖任何历史报告。

口径（本模块唯一约定）
- 区间来自 q-731（`reports/cost_sign_matrix_2026.md` §三.4）：N30 月度、16bp/单位成本下
  打平点 25.8~31.0bp/单位（下界=topn 报告自报 25.8，上界=逐格重算 31.0），
  即「余量 9.8~15.0bp」。这里的 16bp 是**每单位 Σ|Δw|** 的成本轴。
- small_capital 的 `total_bp` 是**每轮买卖**（买 1.0 + 卖 1.0）的真实费率，1 轮 = 2 单位，
  所以 每单位成本 = total_bp / 2，「吃掉余量」= 每单位成本 − 16。
- 判定（端点含）：吃掉 ≤ 9.8 → 两界都在区间内；9.8 < x ≤ 15.0 → 只破下界、上界还在；
  x > 15.0 → 两界都破（已越界）。
- 区间只对月度路径成立：季度打平点 122.11bp/单位 与月度 30.98 不是同一条换手账，
  平移 band 会直接错，故季度一律判「band 不适用」而不是硬算。

退出码：0 = 全部档位判定完毕且 band 与落盘锚点一致；1 = 有口径不一致（band 漂移/锚点差）；
2 = 输入文件缺失或结构不合法（未跑回测，只报错）。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict

DEFAULT_JSON = "reports/small_capital_breakeven_2026.json"
DEFAULT_OUT = "reports/small_capital_margin_band_2026.md"
DEFAULT_JSON_OUT = "reports/small_capital_margin_band_2026.json"
DEFAULT_TIERS = (20000, 50000, 70000, 100000)
ROUND_UNITS = 2.0            # 1 轮（买 1.0 + 卖 1.0）= 2 单位 Σ|Δw|
GRID_COST_BP = 16.0          # q-731 成本网格的 16bp/单位假设
BAND_LO_BP = 9.8             # 25.8 - 16
BAND_HI_BP = 15.0            # 31.0 - 16
BAND_TOL_BP = 0.05           # band 上界与落盘 breakeven_unit_bp 的容差（30.98 vs 31.0）
MIN_FEE_YUAN = 5.0
COMMISSION_RATE = 0.0003
LEGS = 30                    # top 30 等权，每笔 = 本金/30
EPS = 1e-9

INSIDE, LO_BREACHED, OUTSIDE = "inside", "lo_breached", "outside"


def load_report(path: str) -> dict:
    """读已落盘 JSON。缺文件 -> FileNotFoundError；结构不合法 -> ValueError。"""
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or "periods" not in doc or "meta" not in doc:
        raise ValueError(f"{path} 不是 small_capital 落盘结构（缺 meta/periods）")
    if doc["meta"].get("promotion_allowed") is not False:
        # 只读审计的前提是这份结果本来就不允许进生产；否则说明口径被改过
        raise ValueError("promotion_allowed 不是 false：落盘口径被动过，拒绝复用")
    return doc


def period_by_months(doc: dict, months: int) -> dict:
    for p in doc["periods"]:
        if int(p.get("period_months", -1)) == months:
            return p
    raise KeyError(f"落盘里没有 period_months={months} 的路径")


def row_for_capital(period: dict, capital: int) -> dict:
    for r in period.get("rows", []):
        if int(r.get("capital_yuan", -1)) == int(capital):
            return r
    tiers = sorted(int(r.get("capital_yuan", 0)) for r in period.get("rows", []))
    raise KeyError(f"period_months={period.get('period_months')} 没有本金 {capital} 档；已有：{tiers}")


def per_unit_cost_bp(row: dict, round_units: float = ROUND_UNITS) -> float:
    """每轮真实费率 -> 每单位成本（bp）。缺 total_bp 直接报错，不做静默回退。"""
    if "total_bp" not in row:
        raise KeyError("row 缺 total_bp，不能推算每单位成本")
    return float(row["total_bp"]) / float(round_units)


def consumed_bp(unit_cost_bp: float, grid_cost_bp: float = GRID_COST_BP) -> float:
    """区间被吃掉多少 bp（= 每单位成本 − 16bp 网格假设）。"""
    return unit_cost_bp - grid_cost_bp


def classify(consumed: float, lo: float = BAND_LO_BP, hi: float = BAND_HI_BP) -> str:
    """端点含：consumed == lo 仍算两界都在；consumed == hi 只破下界。"""
    if consumed <= lo + EPS:
        return INSIDE
    if consumed <= hi + EPS:
        return LO_BREACHED
    return OUTSIDE


def breach(consumed: float, bound: float) -> float:
    """对某一条界线的越界量（正=已越界，负=还有余量）。"""
    return consumed - bound


def floor_penalty_per_unit(row: dict, round_units: float = ROUND_UNITS) -> float:
    if "commission_penalty_bp" not in row:
        raise KeyError("row 缺 commission_penalty_bp，不能拆出 5 元下限那一项")
    return float(row["commission_penalty_bp"]) / float(round_units)


def floor_bind_capital(legs: int = LEGS, rate: float = COMMISSION_RATE,
                       min_fee: float = MIN_FEE_YUAN) -> float:
    """5 元佣金下限开始咬人的本金线：每笔 = 本金/legs，费率=rate。"""
    if legs <= 0 or rate <= 0:
        raise ValueError("legs/rate 必须为正")
    return float(min_fee) / (float(rate) / float(legs))


def crossing_capital(rows: list[dict], target_consumed: float,
                     round_units: float = ROUND_UNITS,
                     grid_cost_bp: float = GRID_COST_BP) -> dict | None:
    """反算「吃掉余量 = target」对应的本金：相邻两档按 1/本金 线性插值。

    佣金项按 1/本金 放大，本金轴上线性插值会系统性高估，所以插值变量用 1/本金。
    行必须按本金单调（余量随本金单调不增），否则报错而不是硬插。
    """
    pts = [(float(r["capital_yuan"]), consumed_bp(per_unit_cost_bp(r, round_units), grid_cost_bp))
           for r in rows]
    pts.sort()
    for (c1, d1), (c2, d2) in zip(pts, pts[1:]):
        if d2 > d1 + 1e-6:
            raise ValueError(f"余量随本金非单调：{c1:.0f}->{d1:.3f}, {c2:.0f}->{d2:.3f}")
    for (c1, d1), (c2, d2) in zip(pts, pts[1:]):
        if d1 >= target_consumed >= d2 and abs(d2 - d1) > 1e-9:
            w = (d1 - target_consumed) / (d1 - d2)   # d2 < d1：分母取 d1-d2 才落在 [0,1]
            inv = (1.0 / c1) + w * ((1.0 / c2) - (1.0 / c1))
            return {"capital": 1.0 / inv, "between": [c1, c2], "target_consumed_bp": target_consumed}
    return None


def anchor_row(period: dict, floor_capital: float) -> dict:
    """无下限锚点：下限惩罚已压到与全表最小档持平（≤min+0.1bp）的最小本金。

    不能直接用「≥ floor_bind_capital 的最小档」：50 万正好卡在 5 元线上，
    佣金仍比 3bp/边高 1bp 量级，拿它当「无下限」会把结构性口径差和残余下限混在一起。
    """
    rows = [r for r in period.get("rows", []) if float(r.get("capital_yuan", 0)) >= floor_capital - 1.0]
    if not rows:
        raise KeyError("没有 ≥ 下限咬人线的本金档，无法取无下限锚点")
    penalties = {float(r["capital_yuan"]): floor_penalty_per_unit(r) for r in rows}
    min_pen = min(penalties.values())
    plateau = [c for c, p in penalties.items() if p <= min_pen + 0.1]
    return min((r for r in rows if float(r["capital_yuan"]) in plateau),
               key=lambda r: float(r["capital_yuan"]))


@dataclass
class Verdict:
    capital: int
    total_bp: float
    unit_cost_bp: float
    consumed_bp: float
    breach_lo_bp: float
    breach_hi_bp: float
    floor_penalty_bp_per_unit: float
    band_state: str

    @property
    def label(self) -> str:
        return {INSIDE: "区间内（两界都满足）",
                LO_BREACHED: "只破下界（上界仍在带内）",
                OUTSIDE: "已越界（两界都破）"}[self.band_state]


def evaluate(doc: dict, tiers=DEFAULT_TIERS, band=(BAND_LO_BP, BAND_HI_BP),
             months: int = 1, grid_cost_bp: float = GRID_COST_BP) -> dict:
    lo, hi = band
    floor_capital = floor_bind_capital()
    period = period_by_months(doc, months)
    unit_breakeven = period.get("breakeven_unit_bp")
    if unit_breakeven is None:
        raise KeyError("period 缺 breakeven_unit_bp，无法核对 band 上界")
    band_drift = float(unit_breakeven) - (grid_cost_bp + hi)   # 30.98 - 31.0 = -0.02
    anchor = anchor_row(period, floor_capital)
    verdicts = []
    for cap in tiers:
        row = row_for_capital(period, cap)
        unit_cost = per_unit_cost_bp(row)
        cons = consumed_bp(unit_cost, grid_cost_bp)
        verdicts.append(Verdict(
            capital=int(cap),
            total_bp=float(row["total_bp"]),
            unit_cost_bp=unit_cost,
            consumed_bp=cons,
            breach_lo_bp=breach(cons, lo),
            breach_hi_bp=breach(cons, hi),
            floor_penalty_bp_per_unit=floor_penalty_per_unit(row),
            band_state=classify(cons, lo, hi),
        ))
    rows = period.get("rows", [])
    cross_lo = crossing_capital(rows, lo, grid_cost_bp=grid_cost_bp)
    cross_hi = crossing_capital(rows, hi, grid_cost_bp=grid_cost_bp)
    first_out = next((v for v in verdicts if v.band_state == OUTSIDE), None)
    first_breach = next((v for v in verdicts if v.band_state != INSIDE), None)
    return {
        "meta": {
            "source": DEFAULT_JSON,
            "period_months": months,
            "band_margin_bp": [lo, hi],
            "grid_cost_bp": grid_cost_bp,
            "tiers": [int(t) for t in tiers],
            "breakeven_unit_bp": float(unit_breakeven),
            "breakeven_round_bp": period.get("breakeven_round_bp"),
            "band_drift_bp": band_drift,
            "floor_bind_capital": floor_capital,
            "floor_bind_capital_meta": doc["meta"].get("floor_bind_capital"),
            "anchor_capital": int(anchor["capital_yuan"]),
            "anchor_total_bp": float(anchor["total_bp"]),
            "anchor_unit_cost_bp": per_unit_cost_bp(anchor),
            "anchor_consumed_bp": consumed_bp(per_unit_cost_bp(anchor), grid_cost_bp),
            "anchor_floor_penalty_bp": floor_penalty_per_unit(anchor),
            "crossing_lo_bp": lo, "crossing_hi_bp": hi,
            "crossing_main_capital": (period.get("crossing") or {}).get("capital"),
            "promotion_allowed": doc["meta"].get("promotion_allowed"),
        },
        "verdicts": [{**asdict(v), "label": v.label} for v in verdicts],
        "crossing": {"lo": cross_lo, "hi": cross_hi},
        "flags": [],
        "first_breached_tier": None if first_breach is None else first_breach.capital,
        "first_outside_tier": None if first_out is None else first_out.capital,
    }


def find_flags(res: dict) -> list[str]:
    flags = []
    m = res["meta"]
    if abs(m["band_drift_bp"]) > BAND_TOL_BP:
        flags.append(f"BAND_DRIFT 月度 breakeven_unit_bp {m['breakeven_unit_bp']:.2f} 与 band 上界 "
                     f"{m['grid_cost_bp'] + m['band_margin_bp'][1]:.2f} 差 {m['band_drift_bp']:+.2f}bp"
                     f"（>{BAND_TOL_BP}bp）")
    if m["floor_bind_capital_meta"] is not None and \
            abs(float(m["floor_bind_capital_meta"]) - m["floor_bind_capital"]) > 1.0:
        flags.append(f"FLOOR_ANCHOR 落盘 floor_bind_capital={m['floor_bind_capital_meta']} 与"
                     f"重算 {m['floor_bind_capital']:.0f} 不一致")
    for v in res["verdicts"]:
        # 判定要能被两把尺子同时解释：每单位成本 = 16 + 吃掉余量
        if abs((GRID_COST_BP + v["consumed_bp"]) - v["unit_cost_bp"]) > 1e-6:
            flags.append(f"DECOMP {v['capital']}: 16 + 吃掉余量 ≠ 每单位成本")
        if v["band_state"] != classify(v["consumed_bp"]):
            flags.append(f"STATE {v['capital']}: 判定与吃掉余量不一致")
    hi_c = res["crossing"].get("hi")
    main_c = m["crossing_main_capital"]
    if hi_c and main_c and abs(hi_c["capital"] - float(main_c)) > 0.02 * float(main_c):
        flags.append(f"CROSSING_ANCHOR 上界 15.0bp 反算 {hi_c['capital']:,.0f} 元 与落盘 "
                     f"crossing {float(main_c):,.0f} 元差 >2%（band 上界应≈主打平点）")
    return flags


def fmt(x, digits=2, plus=False) -> str:
    if x is None:
        return "-"
    return f"{x:+.{digits}f}" if plus else f"{x:.{digits}f}"


def render_markdown(res: dict) -> str:
    m = res["meta"]
    lo, hi = m["band_margin_bp"]
    lines = []
    lines.append("# 小资金安全边际区间化：9.8~15.0bp 余量落到 2/5/7/10 万本金（q-737）")
    lines.append("")
    lines.append("> 自动生成，勿手改。重跑：`python scripts/small_capital_margin_band.py`"
                 "（`.venv`）")
    lines.append(f"> 输入：`{m['source']}`（q-443 落盘，只读）；区间：q-731 `cost_sign_matrix_2026.md` §三.4"
                 f"（N30 月度 16bp/单位 打平点 25.8~31.0 → 余量 {lo}~{hi}bp）")
    lines.append(f"> 月度 breakeven_unit_bp={m['breakeven_unit_bp']:.2f}（与 band 上界 "
                 f"{m['grid_cost_bp'] + hi:.2f} 差 {m['band_drift_bp']:+.2f}bp）｜"
                 f"无下限锚点 {m['anchor_capital']:,} 元 = {m['anchor_unit_cost_bp']:.2f}bp/单位")
    lines.append(f"> 样本内、非 PIT，`promotion_allowed={str(m['promotion_allowed']).lower()}`，不构成收益预测。")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    out = [v for v in res["verdicts"] if v["band_state"] == OUTSIDE]
    tight = [v for v in res["verdicts"] if v["band_state"] == LO_BREACHED]
    lines.append(f"1. **2/5/7/10 万四档在月度路径下全部已越界**（{len(out)}/4 档两界都破"
                 f"{'，' + str(len(tight)) + ' 档只破下界' if tight else ''}）。对本金 10 万，"
                 f"吃掉余量 {res['verdicts'][-1]['consumed_bp']:.2f}bp 只比上界 15.0 多 "
                 f"{res['verdicts'][-1]['breach_hi_bp']:.2f}bp；7 万 +{res['verdicts'][2]['breach_hi_bp']:.2f}bp、"
                 f"5 万 +{res['verdicts'][1]['breach_hi_bp']:.2f}bp、2 万 +{res['verdicts'][0]['breach_hi_bp']:.2f}bp。")
    lo_c = res["crossing"].get("lo")
    hi_c = res["crossing"].get("hi")
    if lo_c and hi_c:
        lines.append(f"2. **5 元下限开始吃掉区间的分界 ≈ {lo_c['capital']:,.0f} 元**（区间下界 9.8bp 先没；"
                     f"落在 {lo_c['between'][0]:,.0f}~{lo_c['between'][1]:,.0f} 之间按 1/本金 插值）；"
                     f"到 **≈ {hi_c['capital']:,.0f} 元**上界 15.0bp 也被吃光，区间彻底消失。"
                     f"所以「9.8~15.0bp 余量」只在约 {lo_c['capital'] / 10000:.1f} 万本金以上才整段存在。")
    lines.append(f"3. **无下限锚点自己就吃掉一截**：{m['anchor_capital']:,} 元（5 元下限残余仅 "
                 f"{m['anchor_floor_penalty_bp']:.2f}bp/单位）每单位真实成本 {m['anchor_unit_cost_bp']:.2f}bp，"
                 f"比 16bp 网格假设高 "
                 f"{m['anchor_consumed_bp']:.2f}bp——这一截与佣金下限无关（印花税 + 1 tick 按成交价折算），"
                 f"所以真实费率下的可用余量本来只剩 {lo - m['anchor_consumed_bp']:.2f}~"
                 f"{hi - m['anchor_consumed_bp']:.2f}bp，不是 9.8~15.0bp。")
    lines.append(f"4. **区间只对月度成立**：季度路径打平点 122.11bp/单位（换手 10.43 vs 33.42），"
                 f"与月度 30.98 不是同一条换手账，把 band 平移到季度会直接错——本表不判季度，"
                 f"季度口径见 `small_capital_breakeven_2026.md` §季度路径。")
    lines.append("")
    lines.append("## 一、四档本金 × 区间上下界（月度路径）")
    lines.append("")
    lines.append("| 本金 | 每轮总成本 bp | 每单位成本 bp | 吃掉余量 bp | 对下界 9.8 越界 | 对上界 15.0 越界 | 判定 | 其中下限惩罚 bp/单位 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    anchor_line = (f"| {m['anchor_capital']:,}（锚点） | {m['anchor_total_bp']:.2f} | "
                   f"{m['anchor_unit_cost_bp']:.2f} | "
                   f"{m['anchor_consumed_bp']:.2f} | {breach(m['anchor_consumed_bp'], lo):+.2f} | "
                   f"{breach(m['anchor_consumed_bp'], hi):+.2f} | 区间内（参考，非四档） | "
                   f"{m['anchor_floor_penalty_bp']:.2f} |")
    for v in res["verdicts"]:
        lines.append(f"| {v['capital']:,} | {v['total_bp']:.2f} | {v['unit_cost_bp']:.2f} | "
                     f"{v['consumed_bp']:.2f} | {v['breach_lo_bp']:+.2f} | {v['breach_hi_bp']:+.2f} | "
                     f"{v['label']} | {v['floor_penalty_bp_per_unit']:.2f} |")
    lines.append(anchor_line)
    lines.append("")
    lines.append("读法：「每单位成本」= 每轮 total_bp / 2（1 轮 = 买 1.0 + 卖 1.0 = 2 单位 Σ|Δw|）；"
                 "「吃掉余量」= 每单位成本 − 16bp；两条界线是 9.8bp（悲观尺子：打平点 25.8）与 "
                 "15.0bp（乐观尺子：打平点 31.0）。「下限惩罚」只量化 5 元最低佣金那一项，不含印花与滑点。")
    lines.append("")
    lines.append("## 二、下限在哪一档开始吃掉区间")
    lines.append("")
    lo_c, hi_c = res["crossing"].get("lo"), res["crossing"].get("hi")
    if lo_c:
        lines.append(f"- 区间下界（9.8bp）在 **≈ {lo_c['capital']:,.0f} 元以下开始被吃**"
                     f"（插值落在 {lo_c['between'][0]:,.0f}~{lo_c['between'][1]:,.0f} 两档之间，"
                     f"按 1/本金 插值：佣金项随 1/本金 放大，本金轴上直插会高估临界点）。"
                     f"高于它，两界都完整。")
    if hi_c:
        lines.append(f"- 区间上界（15.0bp）在 **≈ {hi_c['capital']:,.0f} 元以下被吃光**"
                     f"（{hi_c['between'][0]:,.0f}~{hi_c['between'][1]:,.0f}）。低于它两界都不成立，即「已越界」；"
                     f"这个数与落盘 `crossing.capital`={float(m['crossing_main_capital']):,.0f} 元只差 "
                     f"{abs(hi_c['capital'] - float(m['crossing_main_capital'])):,.0f} 元"
                     f"（{abs(hi_c['capital'] - float(m['crossing_main_capital'])) / float(m['crossing_main_capital']) * 100:.1f}%），"
                     f"互相印证。")
    lines.append(f"- 四档落点（对上界 15.0 的越界量）：2 万 {res['verdicts'][0]['breach_hi_bp']:+.2f}bp、"
                 f"5 万 {res['verdicts'][1]['breach_hi_bp']:+.2f}bp、7 万 "
                 f"{res['verdicts'][2]['breach_hi_bp']:+.2f}bp、10 万 "
                 f"{res['verdicts'][3]['breach_hi_bp']:+.2f}bp。**10 万是四档里唯一还在 1bp 量级的**，"
                 f"其余三档是 7~61bp 的硬越界。")
    lines.append(f"- 三个区间段要分清：本金 ≥ {lo_c['capital']:,.0f} 元时 **band 整段都在**；"
                 f"{hi_c['capital']:,.0f}~{lo_c['capital']:,.0f} 元是 **灰区**（下界已破、上界还剩 0~5.2bp）；"
                 f"< {hi_c['capital']:,.0f} 元 **两界全破**。5 元下限的咬人线 "
                 f"{m['floor_bind_capital']:,.0f} 元（= 5 / (0.03% × 1/30)）落在第一段里，"
                 f"所以「下限一咬就整段失效」是错的——从 50 万到 16.7 万，下限在咬但区间还守得住，"
                 f"真正把区间压没的是 1/本金 的佣金惩罚叠加 4.3bp 的结构性口径差。")
    lines.append("")
    lines.append("## 三、能被这张表支持与不能支持的")
    lines.append("")
    lines.append("- **能**：同样一份落盘数据，用两把打平点尺子（25.8 / 31.0）读四档本金，判定方向一致（全越界），"
                 f"只有 10 万的越界量随尺子从 {res['verdicts'][-1]['breach_lo_bp']:.2f}bp 变到 "
                 f"{res['verdicts'][-1]['breach_hi_bp']:.2f}bp——这正是 q-731「余量应写成区间」的直接后果。")
    lines.append(f"- **不能**：把上表当成「10 万不能跑」的结论。10 万越上界只有 "
                 f"{res['verdicts'][-1]['breach_hi_bp']:.2f}bp，落在 ±1bp 的读数噪声内；"
                 f"但 7 万起（{res['verdicts'][2]['breach_hi_bp']:+.2f}bp）就不是噪声了。"
                 f"也不能把季度路径套进这条 band。")
    lines.append("- **不在本表内**：佣金档位能否谈到更低（万二/万一）、是否拆单把笔数变少（下限线右移）、"
                 "涨跌停/停牌/冲击——这些都会改动下限惩罚幅度，需另立任务。")
    lines.append("")
    lines.append("## 四、复现")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe scripts/small_capital_margin_band.py")
    lines.append(".venv\\Scripts\\python.exe -m pytest tests/test_small_capital_margin_band.py -q")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-737 小资金安全边际区间化")
    ap.add_argument("--json", default=DEFAULT_JSON, help="small_capital 落盘 JSON（只读）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown 输出路径（空字符串=不写）")
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT, help="机器可读输出路径（空=不写）")
    ap.add_argument("--tiers", default=",".join(str(t) for t in DEFAULT_TIERS))
    ap.add_argument("--band-lo", type=float, default=BAND_LO_BP)
    ap.add_argument("--band-hi", type=float, default=BAND_HI_BP)
    args = ap.parse_args(argv)

    try:
        doc = load_report(args.json)
    except FileNotFoundError:
        print(f"ERROR 输入缺失：{args.json}")
        return 2
    except ValueError as exc:
        print(f"ERROR 输入不合法：{exc}")
        return 2
    tiers = tuple(int(x) for x in str(args.tiers).split(",") if x.strip())
    try:
        res = evaluate(doc, tiers=tiers, band=(args.band_lo, args.band_hi))
    except (KeyError, ValueError) as exc:
        print(f"ERROR 评估失败：{exc}")
        return 2
    res["flags"] = find_flags(res)

    print(f"band 余量 {args.band_lo}~{args.band_hi}bp｜月度 breakeven {res['meta']['breakeven_unit_bp']:.2f}bp/单位"
          f"（漂移 {res['meta']['band_drift_bp']:+.2f}）｜锚点 {res['meta']['anchor_capital']:,} 元")
    head = f"{'本金':>8} {'每轮bp':>8} {'每单位bp':>9} {'吃掉余量':>9} {'越下界':>8} {'越上界':>8} 判定"
    print(head)
    for v in res["verdicts"]:
        print(f"{v['capital']:>8,} {v['total_bp']:>8.2f} {v['unit_cost_bp']:>9.2f} {v['consumed_bp']:>9.2f} "
              f"{v['breach_lo_bp']:>+8.2f} {v['breach_hi_bp']:>+8.2f} {v['label']}")
    for key, label in (("lo", "9.8"), ("hi", "15.0")):
        c = res["crossing"].get(key)
        print(f"crossing@{label}bp " + (f"≈{c['capital']:,.0f} 元（{c['between'][0]:,.0f}~"
                                       f"{c['between'][1]:,.0f}）" if c else "不在落盘档位范围内"))
    print(f"FLAGS {len(res['flags'])}")
    for f in res["flags"]:
        print("- " + f)
    print("RESULT " + ("OK" if not res["flags"] else "FLAGGED"))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(res))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if not res["flags"] else 1


if __name__ == "__main__":
    sys.exit(main())
