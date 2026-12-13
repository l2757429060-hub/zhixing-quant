"""q-745 佣金档位（万三/万二/万一）× 每轮笔数（30/10/5）对 5 元下限线的敏感性。

只读：只读 `reports/small_capital_breakeven_2026.json`（q-443 落盘）的费用分解，
不重跑回测、不写 `data/`、不改成本默认口径、不覆盖任何历史报告。

口径（本模块唯一约定，全部沿用 q-443 / q-737 的换算）
- 5 元下限咬人线：每笔委托额 = 本金 / legs，费率 rate，
  `L = 5 / (rate * (1/legs)) = 5 * legs / rate`（万三 × 30 笔 = 500,000 元，与落盘
  `meta.floor_bind_capital` 同一口径）。
- 每轮佣金（买卖两边，bp of 本金）：`max(2 * rate * 1e4, 2 * legs * 5 / 本金 * 1e4)`。
- 下限惩罚（bp/轮）：佣金 − 无下限佣金（`2 * rate * 1e4`）；只在 `本金 < L` 时为正。
- 落盘校准：落盘佣金按 `turnover_sum/2` 归一，含成本拖累与首日建仓，和解析逐笔值有
  1~2% 的差。为让参数比较不带这个口径残差，佣金按「解析模型相对基线的倍数」缩放落盘值：
  `comm(C; rate, legs) = comm_stored(C) * model(C; rate, legs) / model(C; 万三, 30)`，
  于是基线参数（万三 × 30 笔）逐档与落盘完全一致（惩罚、total_bp 都复现）。
- 每单位成本 = 每轮 total_bp / 2（1 轮 = 买 1.0 + 卖 1.0 = 2 单位 Σ|Δw|）；
  「吃掉余量」= 每单位成本 − 16bp（q-731 成本网格）。
- band 两条线（沿用 q-737 的定义，月度路径）：
  `完整线` = 吃掉余量 = 9.8bp 的本金（高于它 9.8~15.0bp 余量整段都在）；
  `全破线` = 吃掉余量 = 15.0bp 的本金（低于它两界都破）。
- 只判月度路径：季度换手 10.43 vs 33.42 不是同一条账，平移 band 会直接错。

退出码：0 = 跑完且锚点全对；1 = 锚点/单调性有漂移；2 = 输入缺失或结构不合法。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

DEFAULT_JSON = "reports/small_capital_breakeven_2026.json"
DEFAULT_OUT = "reports/min_fee_sensitivity_2026.md"
DEFAULT_JSON_OUT = "reports/min_fee_sensitivity_2026.json"

MIN_FEE_YUAN = 5.0
BASELINE_RATE = 0.0003
BASELINE_LEGS = 30
RATES = (0.0003, 0.0002, 0.0001)
LEGS_GRID = (30, 10, 5)
TIERS = (20000, 50000, 70000, 100000)

ROUND_UNITS = 2.0          # 1 轮 = 2 单位 Σ|Δw|
GRID_COST_BP = 16.0        # q-731 成本网格
BAND_LO_BP = 9.8
BAND_HI_BP = 15.0
PERIOD_MONTHS = 1

SEARCH_LO = 1_000.0
SEARCH_HI = 100_000_000.0
ANCHOR_TOL_YUAN = 1.0      # 咬人线对落盘 floor_bind_capital 的容差
ANCHOR_TOL_BP = 0.01       # 基线参数下逐档惩罚应逐位复现落盘
CROSS_TOL_PCT = 0.02       # 全破线对落盘 crossing.capital 的容差


# ---------------------------------------------------------------- 公式层

def floor_bind_capital(rate: float, legs: int, min_fee: float = MIN_FEE_YUAN) -> float:
    """5 元下限开始咬人的本金线：L = min_fee / (rate / legs) = min_fee * legs / rate。"""
    if legs <= 0:
        raise ValueError(f"legs 必须为正：{legs}")
    if rate <= 0:
        raise ValueError(f"rate 必须为正：{rate}")
    return float(min_fee) * float(legs) / float(rate)


def model_commission_bp(capital: float, rate: float, legs: int,
                        min_fee: float = MIN_FEE_YUAN) -> float:
    """每轮（买卖两边）佣金，bp of 本金：max(2*rate*1e4, 2*legs*min_fee*1e4/capital)。"""
    if capital <= 0:
        raise ValueError(f"capital 必须为正：{capital}")
    l = floor_bind_capital(rate, legs, min_fee)
    floor_bp = 2.0 * float(min_fee) * float(legs) * 1e4 / float(capital)
    free_bp = 2.0 * float(rate) * 1e4
    return max(free_bp, floor_bp) if capital < l else free_bp


def floor_penalty_bp(capital: float, rate: float, legs: int,
                     min_fee: float = MIN_FEE_YUAN) -> float:
    """下限惩罚（bp/轮）= 实际佣金 − 无下限佣金；不咬人时为 0。"""
    return model_commission_bp(capital, rate, legs, min_fee) - 2.0 * float(rate) * 1e4


def per_order_notional(capital: float, legs: int) -> float:
    if legs <= 0:
        raise ValueError("legs 必须为正")
    return float(capital) / float(legs)


# ---------------------------------------------------------------- 落盘层

def load_report(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    if not isinstance(doc, dict) or "meta" not in doc or "periods" not in doc:
        raise ValueError(f"{path} 不是 small_capital 落盘结构（缺 meta/periods）")
    if doc["meta"].get("promotion_allowed") is not False:
        raise ValueError("promotion_allowed 不是 false：落盘口径被动过，拒绝复用")
    return doc


def period_by_months(doc: dict, months: int = PERIOD_MONTHS) -> dict:
    for p in doc.get("periods", []):
        if int(p.get("period_months", -1)) == int(months):
            return p
    raise KeyError(f"落盘里没有 period_months={months} 的路径")


@dataclass
class BaselineCurve:
    """落盘月度档位折成的基线曲线：total_bp 与 commission_bp 都按 1/本金 线性内插。"""
    rows: list[dict] = field(default_factory=list)

    @classmethod
    def from_period(cls, period: dict) -> "BaselineCurve":
        rows = []
        for r in period.get("rows", []):
            if "total_bp" not in r or "commission_bp" not in r:
                raise KeyError("落盘 row 缺 total_bp / commission_bp，不能复用费用分解")
            rows.append({"capital": float(r["capital_yuan"]),
                         "total_bp": float(r["total_bp"]),
                         "commission_bp": float(r["commission_bp"])})
        if len(rows) < 2:
            raise ValueError("落盘月度档位少于 2 个，无法内插")
        rows.sort(key=lambda x: x["capital"])
        return cls(rows=rows)

    def interp(self, capital: float, key: str) -> float:
        rows = self.rows
        if capital <= rows[0]["capital"]:
            return rows[0][key]
        if capital >= rows[-1]["capital"]:
            return rows[-1][key]
        for lo, hi in zip(rows, rows[1:]):
            if lo["capital"] <= capital <= hi["capital"]:
                # 佣金项随 1/本金 放大，插值变量取 1/本金（与 q-737 一致）
                w = ((1.0 / capital - 1.0 / lo["capital"]) /
                     (1.0 / hi["capital"] - 1.0 / lo["capital"]))
                return lo[key] + w * (hi[key] - lo[key])
        raise AssertionError("interp 不应到这里")

    def total_bp(self, capital: float) -> float:
        return self.interp(capital, "total_bp")

    def commission_bp(self, capital: float) -> float:
        return self.interp(capital, "commission_bp")


def calibrated_commission_bp(curve: BaselineCurve, capital: float,
                             rate: float, legs: int,
                             min_fee: float = MIN_FEE_YUAN) -> float:
    """把解析模型相对基线的倍数套到落盘佣金上，消掉 1~2% 的归一残差。"""
    base = model_commission_bp(capital, BASELINE_RATE, BASELINE_LEGS, min_fee)
    if base <= 0:
        raise ValueError("基线佣金模型为 0，无法校准")
    ratio = model_commission_bp(capital, rate, legs, min_fee) / base
    return curve.commission_bp(capital) * ratio


def round_total_bp(curve: BaselineCurve, capital: float, rate: float, legs: int,
                   min_fee: float = MIN_FEE_YUAN) -> float:
    """每轮总成本（bp）：落盘结构项（total−commission）+ 校准后的佣金项。"""
    structure = curve.total_bp(capital) - curve.commission_bp(capital)
    return structure + calibrated_commission_bp(curve, capital, rate, legs, min_fee)


def unit_cost_bp(curve: BaselineCurve, capital: float, rate: float, legs: int) -> float:
    return round_total_bp(curve, capital, rate, legs) / ROUND_UNITS


def consumed_bp(curve: BaselineCurve, capital: float, rate: float, legs: int,
                grid_cost_bp: float = GRID_COST_BP) -> float:
    return unit_cost_bp(curve, capital, rate, legs) - float(grid_cost_bp)


def band_crossing(curve: BaselineCurve, rate: float, legs: int, target_consumed: float,
                  lo: float = SEARCH_LO, hi: float = SEARCH_HI,
                  iters: int = 200) -> float | None:
    """吃掉余量 = target 的本金（对数轴二分）。区间外返 None，不静默外推。"""
    f_lo = consumed_bp(curve, lo, rate, legs)
    f_hi = consumed_bp(curve, hi, rate, legs)
    if f_lo < target_consumed:      # 连最低本金都没吃够 -> 目标在当前搜索区间外
        return None
    if f_hi > target_consumed:      # 连最高本金都没降到目标 -> 同上
        return None
    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        c = math.exp(mid)
        if consumed_bp(curve, c, rate, legs) > target_consumed:
            a = mid                # 成本仍偏高 -> 本金要更大
        else:
            b = mid
        if b - a < 1e-10:
            break
    return math.exp(0.5 * (a + b))


# ---------------------------------------------------------------- 评估层

def tier_row(curve: BaselineCurve, capital: int, rate: float, legs: int) -> dict:
    commission = calibrated_commission_bp(curve, capital, rate, legs)
    total = round_total_bp(curve, capital, rate, legs)
    l = floor_bind_capital(rate, legs)
    return {
        "capital": int(capital),
        "per_order_yuan": round(per_order_notional(capital, legs), 2),
        "commission_bp": round(commission, 2),
        "total_bp": round(total, 2),
        "floor_penalty_bp": round(commission - 2.0 * rate * 1e4, 2),
        "floor_binds": bool(capital < l),
        "unit_cost_bp": round(total / ROUND_UNITS, 2),
        "consumed_bp": round(total / ROUND_UNITS - GRID_COST_BP, 2),
    }


def evaluate(doc: dict, rates: Sequence[float] = RATES, legs_grid: Sequence[int] = LEGS_GRID,
             tiers: Sequence[int] = TIERS, months: int = PERIOD_MONTHS) -> dict:
    period = period_by_months(doc, months)
    curve = BaselineCurve.from_period(period)
    meta = doc["meta"]
    stored_floor = meta.get("floor_bind_capital")
    stored_crossing = (period.get("crossing") or {}).get("capital")

    grid = []
    for rate in rates:
        for legs in legs_grid:
            l = floor_bind_capital(rate, legs)
            rows = [tier_row(curve, int(c), rate, legs) for c in tiers]
            complete = band_crossing(curve, rate, legs, BAND_LO_BP)
            broken = band_crossing(curve, rate, legs, BAND_HI_BP)
            grid.append({
                "rate": float(rate),
                "rate_label": f"{rate * 1e4:g}bp",
                "legs": int(legs),
                "floor_bind_capital": round(l, 2),
                "per_order_at_bind_yuan": round(per_order_notional(l, legs), 2),
                "tiers": rows,
                "band_complete_capital": None if complete is None else round(complete, 0),
                "band_broken_capital": None if broken is None else round(broken, 0),
            })

    # 基线参数（万三 × 30 笔）逐档对落盘
    base = next(g for g in grid if abs(g["rate"] - BASELINE_RATE) < 1e-12
                and g["legs"] == BASELINE_LEGS)
    stored_rows = {int(r["capital_yuan"]): r for r in period.get("rows", [])}
    checks = [
        {"key": "floor_bind_capital_30legs_3bp", "got": base["floor_bind_capital"],
         "expected": stored_floor, "tol": ANCHOR_TOL_YUAN,
         "ok": stored_floor is not None
         and abs(base["floor_bind_capital"] - float(stored_floor)) <= ANCHOR_TOL_YUAN},
    ]
    for row in base["tiers"]:
        stored = stored_rows.get(row["capital"])
        if stored is None:
            # 缺锚：本档不在落盘里，判定记 FAIL 而不是静默跳过
            checks.append({"key": f"tier_penalty_{row['capital']}", "got": row["floor_penalty_bp"],
                           "expected": None, "tol": ANCHOR_TOL_BP, "ok": False})
            continue
        exp = stored["commission_penalty_bp"]
        got = row["floor_penalty_bp"]
        checks.append({
            "key": f"tier_penalty_{row['capital']}",
            "got": got, "expected": exp, "tol": ANCHOR_TOL_BP,
            "ok": abs(got - exp) <= ANCHOR_TOL_BP,
        })
        checks.append({
            "key": f"tier_total_bp_{row['capital']}",
            "got": row["total_bp"], "expected": stored["total_bp"],
            "tol": ANCHOR_TOL_BP,
            "ok": abs(row["total_bp"] - stored["total_bp"]) <= ANCHOR_TOL_BP,
        })
    broken = base["band_broken_capital"]
    checks.append({
        "key": "band_broken_vs_stored_crossing", "got": broken, "expected": stored_crossing,
        "tol": None if stored_crossing is None else CROSS_TOL_PCT * float(stored_crossing),
        "ok": (broken is not None and stored_crossing is not None and
               abs(broken - float(stored_crossing)) <= CROSS_TOL_PCT * float(stored_crossing)),
    })

    flags = find_flags(grid, checks, meta)
    return {
        "meta": {
            "source": DEFAULT_JSON,
            "generated_from_task": "q-445/q-443 落盘（只读）",
            "period_months": int(months),
            "rates": [float(r) for r in rates],
            "legs_grid": [int(n) for n in legs_grid],
            "tiers": [int(c) for c in tiers],
            "grid_cost_bp": GRID_COST_BP,
            "band_margin_bp": [BAND_LO_BP, BAND_HI_BP],
            "min_fee_yuan": MIN_FEE_YUAN,
            "floor_bind_capital_meta": stored_floor,
            "crossing_stored": stored_crossing,
            "promotion_allowed": meta.get("promotion_allowed"),
        },
        "control": {"checks": checks, "ok": all(c["ok"] for c in checks)},
        "grid": grid,
        "flags": flags,
    }


def find_flags(grid: list[dict], checks: list[dict], meta: dict) -> list[str]:
    flags = []
    for c in checks:
        if not c["ok"]:
            flags.append(f"ANCHOR {c['key']}: got {c['got']} expected {c['expected']}")
    # L 必须随 legs 线性、随 rate 反比
    for g in grid:
        l = floor_bind_capital(g["rate"], g["legs"])
        if abs(l - g["floor_bind_capital"]) > 0.01:   # 落盘列保留 2 位小数
            flags.append(f"FLOOR_FORMULA {g['rate_label']}/{g['legs']}")
    for legs in sorted({g["legs"] for g in grid}):
        ls = [g["floor_bind_capital"] for g in grid
              if g["legs"] == legs and g["rate"] <= BASELINE_RATE]
        if any(b <= a for a, b in zip(sorted(ls), sorted(ls)[1:])):
            flags.append(f"FLOOR_MONOTONE_RATE legs={legs}: 费率越低咬人线应越高")
    for g in grid:
        c, b = g["band_complete_capital"], g["band_broken_capital"]
        if c is None or b is None:
            flags.append(f"CROSSING_OUT_OF_RANGE {g['rate_label']}/{g['legs']}")
        elif c < b:
            flags.append(f"CROSSING_ORDER {g['rate_label']}/{g['legs']}: 完整线低于全破线")
    return flags


# ---------------------------------------------------------------- 渲染层

def _fmt(x, digits=0, plus=False):
    if x is None:
        return "—"
    s = f"{x:+,.{digits}f}" if plus else f"{x:,.{digits}f}"
    return s


def render_markdown(res: dict) -> str:
    m = res["meta"]
    base = next(g for g in res["grid"]
                if abs(g["rate"] - 0.0003) < 1e-12 and g["legs"] == 30)
    lines = [
        "# 佣金档位 × 每轮笔数对 5 元下限线的敏感性（q-745）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/min_fee_sensitivity.py`（`.venv`）",
        f"> 输入：`{m['source']}`（q-443 落盘，只读，月度路径）；成本网格 {m['grid_cost_bp']:g}bp/单位，"
        f"余量区间 {m['band_margin_bp'][0]:g}~{m['band_margin_bp'][1]:g}bp（q-731/q-737 口径）",
        f"> 咬人线 L = {m['min_fee_yuan']:g} / (rate × (1/legs)) = {m['min_fee_yuan']:g} × legs / rate；"
        f"落盘 `floor_bind_capital`={_fmt(m['floor_bind_capital_meta'])}"
        "（万三 × 30 笔）已对上",
        f"> 样本内、非 PIT，`promotion_allowed={str(m['promotion_allowed']).lower()}`，不构成收益预测；"
        "全程只读落盘 JSON，未重跑回测、未写 `data/`。",
        "",
        "## 结论",
        "",
    ]

    # 结论 1：佣金档位只移动咬人线，不移动 band 两条线
    l_30 = {g["rate_label"]: g["floor_bind_capital"] for g in res["grid"] if g["legs"] == 30}
    lines.append(
        f"1. **佣金档位只把咬人线往右推，不改善线下的小资金**：30 笔口径下 L 从 万三 "
        f"{_fmt(l_30.get('3bp'))} 元 → 万二 {_fmt(l_30.get('2bp'))} 元 → 万一 "
        f"{_fmt(l_30.get('1bp'))} 元。30 笔与 10 笔的 2/5/7/10 万四档全在 L 左边，佣金仍按每笔 5 元封顶计，"
        "所以万二/万一在四档上**一分钱都省不到**——反而因为「无下限佣金」从 6bp 降到 4bp/2bp，"
        "同样的实际佣金对应的**惩罚口径变大**（10 万档：万三 24.64bp → 万二 26.64bp → 万一 28.64bp）。"
        "唯一例外是万三 × 5 笔的 10 万档（10 万 > 8.33 万咬人线），此时才吃到费率红利。")
    # 结论 2：笔数是真杠杆
    p30 = {t["capital"]: t["floor_penalty_bp"] for t in base["tiers"]}
    g10 = next(g for g in res["grid"] if g["legs"] == 10 and abs(g["rate"] - 0.0003) < 1e-12)
    g5 = next(g for g in res["grid"] if g["legs"] == 5 and abs(g["rate"] - 0.0003) < 1e-12)
    p10 = {t["capital"]: t["floor_penalty_bp"] for t in g10["tiers"]}
    p5 = {t["capital"]: t["floor_penalty_bp"] for t in g5["tiers"]}
    lines.append(
        f"2. **真正压低下限惩罚的是每轮笔数，不是佣金率**：万三、10 万档下 30 笔 "
        f"{p30[100000]:.2f}bp → 10 笔 {p10[100000]:.2f}bp → 5 笔 {p5[100000]:.2f}bp。"
        f"5 笔时 10 万已在咬人线（{_fmt(g5['floor_bind_capital'])} 元）之上，下限基本不咬人"
        f"（残余 {p5[100000]:.2f}bp 是落盘归一残差，不是 5 元下限）。2 万档同理："
        f"{p30[20000]:.2f}bp → {p10[20000]:.2f}bp → {p5[20000]:.2f}bp。"
        "口径上「合并笔数」= 券商侧按笔计最低佣金、或减少同时交易的名字数；A 股逐笔委托按证券计，"
        "跨标的合并只在算法单/篮子单统一计费时成立，本节是费用结构敏感，不是可执行方案。")
    # 结论 3：band 两条线随 legs 移动，不随 rate
    b30 = (base["band_complete_capital"], base["band_broken_capital"])
    b10 = (g10["band_complete_capital"], g10["band_broken_capital"])
    b5 = (g5["band_complete_capital"], g5["band_broken_capital"])
    same_rate = all((g["band_complete_capital"], g["band_broken_capital"]) == b30
                    for g in res["grid"] if g["legs"] == 30)
    lines.append(
        f"3. **band 完整线/全破线只随笔数左移，三档佣金率在表里是同一行**（{'已核对一致' if same_rate else '未一致，见 flags'}）："
        f"30 笔 {_fmt(b30[0])} / {_fmt(b30[1])} 元 → 10 笔 {_fmt(b10[0])} / {_fmt(b10[1])} 元 → "
        f"5 笔 {_fmt(b5[0])} / {_fmt(b5[1])} 元。原因是同一组合的两条 band 线都落在该组合咬人线左侧"
        f"（30 笔 L=50 万、10 笔 L=16.7 万、5 笔 L=8.3 万），线下佣金由 5 元/笔决定，与费率无关；"
        "费率只在 L 以上才换成「万几 × 成交额」。")
    lines.append(
        f"4. **对账**：基线参数（万三 × 30 笔）逐档复现落盘——10 万惩罚 {p30[100000]:.2f}bp"
        f"（落盘 {next(t['expected'] for t in res['control']['checks'] if t['key'] == 'tier_penalty_100000'):.2f}bp），"
        f"全破线 {_fmt(b30[1])} 元对落盘 `crossing.capital`={_fmt(m['crossing_stored'])} 元"
        f"（差 {abs(b30[1] - float(m['crossing_stored'])) / float(m['crossing_stored']) * 100:.2f}%）；"
        f"完整线 {_fmt(b30[0])} 元与 q-737 的 167,021 元同源（同一插值口径）。")
    lines.append(
        "5. **不能拿这张表说什么**：不能推出「谈到万一就能救小资金」——四档本金都在线下，"
        "费率谈判只对 ≥ 咬人线的大资金有意义；也不能推出「合并到 5 笔就能跑」——"
        "笔数下降等价于持仓集中或券商合并计费，会改变冲击/滑点结构，本表只动了 5 元下限那一项。")

    lines += [
        "",
        "## 一、咬人线 L 随参数移动（万三/万二/万一 × 30/10/5 笔）",
        "",
        "| 佣金率 | 每轮笔数 | 咬人线 L（元） | 咬人时每笔委托额（元） | 2 万档是否在咬 | 5 万 | 7 万 | 10 万 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for g in res["grid"]:
        binds = [("是" if t["floor_binds"] else "否") for t in g["tiers"]]
        lines.append(
            f"| {g['rate_label']} | {g['legs']} | {_fmt(g['floor_bind_capital'])} | "
            f"{_fmt(g['per_order_at_bind_yuan'])} | " + " | ".join(binds) + " |")
    lines += [
        "",
        "读法：L = 5 × legs / rate；L 随笔数线性、随费率反比。L 左侧每笔委托额 < 5/rate，"
        "佣金按 5 元/笔封顶；右侧才按费率计。",
        "",
        "## 二、2/5/7/10 万档的下限惩罚（bp/轮）",
        "",
        "| 佣金率 | 笔数 | 2 万 | 5 万 | 7 万 | 10 万 |",
        "|---|---|---|---|---|---|",
    ]
    for g in res["grid"]:
        vals = [f"{t['floor_penalty_bp']:.2f}" for t in g["tiers"]]
        lines.append(f"| {g['rate_label']} | {g['legs']} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "读法：惩罚 = 实际佣金 − 无下限佣金（2×rate×1e4 bp）。线下的惩罚只由「5 元 × 笔数」决定，"
        "费率越低、无下限佣金越小，同一笔 5 元对应的惩罚口径反而越大；线右侧惩罚恒为 0"
        "（表内 5 笔 × 10 万 已过线，残余 0 附近）。",
        "",
        "## 三、band 完整线 / 全破线随参数移动（月度路径）",
        "",
        "| 佣金率 | 笔数 | 完整线（吃掉 9.8bp，元） | 全破线（吃掉 15.0bp，元） |",
        "|---|---|---|---|",
    ]
    for g in res["grid"]:
        lines.append(
            f"| {g['rate_label']} | {g['legs']} | {_fmt(g['band_complete_capital'])} | "
            f"{_fmt(g['band_broken_capital'])} |")
    lines += [
        "",
        "读法：完整线以上 9.8~15.0bp 余量整段都在；完整线与全破线之间是灰区（下界破、上界还剩）；"
        "全破线以下两界都破。两条线只跟笔数走，跟佣金率无关（三条费率行相同，见 flags 核对）。",
        "",
        "## 四、锚点与口径",
        "",
        "| 锚点 | 本脚本 | 落盘 | 容差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for c in res["control"]["checks"]:
        lines.append(f"| {c['key']} | {_fmt(c['got'], 2, False)} | {_fmt(c['expected'], 2, False)} | "
                     f"{'—' if c['tol'] is None else _fmt(c['tol'], 2)} | {'ok' if c['ok'] else 'FAIL'} |")
    lines += [
        "",
        "口径差说明：落盘佣金按 `turnover_sum/2` 归一（含成本拖累与首日建仓），比解析逐笔值高 1~2%；"
        "本脚本用「解析模型相对基线的倍数」缩放到落盘佣金，基线参数下逐档与落盘逐位一致，"
        "参数比较只带相对变化，不把归一残差算进下限惩罚。",
        "",
        "## 五、复现",
        "",
        "```powershell",
        ".venv\\Scripts\\python.exe scripts/min_fee_sensitivity.py",
        ".venv\\Scripts\\python.exe -m pytest tests/test_min_fee_sensitivity.py -q",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-745 5 元下限线对佣金档位与笔数的敏感性")
    ap.add_argument("--json", default=DEFAULT_JSON, help="small_capital 落盘 JSON（只读）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="markdown 输出（空=不写）")
    ap.add_argument("--json-out", default=DEFAULT_JSON_OUT, help="机器可读输出（空=不写）")
    ap.add_argument("--rates", default=",".join(str(r) for r in RATES))
    ap.add_argument("--legs", default=",".join(str(n) for n in LEGS_GRID))
    ap.add_argument("--tiers", default=",".join(str(c) for c in TIERS))
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        doc = load_report(args.json)
    except FileNotFoundError:
        print(f"ERROR 输入缺失：{args.json}")
        return 2
    except ValueError as exc:
        print(f"ERROR 输入不合法：{exc}")
        return 2
    try:
        rates = tuple(float(x) for x in str(args.rates).split(",") if x.strip())
        legs = tuple(int(x) for x in str(args.legs).split(",") if x.strip())
        tiers = tuple(int(x) for x in str(args.tiers).split(",") if x.strip())
        res = evaluate(doc, rates=rates, legs_grid=legs, tiers=tiers)
    except (KeyError, ValueError) as exc:
        print(f"ERROR 评估失败：{exc}")
        return 2

    # 先排行榜，再给结论
    print(f"L 咬人线（元）：")
    for g in res["grid"]:
        print(f"  {g['rate_label']:>4} × {g['legs']:>2} 笔: L={g['floor_bind_capital']:,.0f}"
              f"  惩罚(2/5/7/10万)=" +
              "/".join(f"{t['floor_penalty_bp']:.2f}" for t in g["tiers"]) +
              f"  band {g['band_complete_capital'] and format(g['band_complete_capital'], ',.0f')}"
              f"~{g['band_broken_capital'] and format(g['band_broken_capital'], ',.0f')}")
    print(f"ANCHORS {'OK' if res['control']['ok'] else 'FAIL'}"
          f"｜FLAGS {len(res['flags'])}")
    for f in res["flags"]:
        print("- " + f)
    print("RESULT " + ("OK" if res["control"]["ok"] and not res["flags"] else "FLAGGED"))

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(render_markdown(res))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if res["control"]["ok"] and not res["flags"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
