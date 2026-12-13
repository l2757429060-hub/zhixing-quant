"""容量约束：用 ADV20 估 top30 组合的资金上限，以及容量-换手权衡（q-102 / b-057）。

回答三个问题：

1. ``C* = min_i(TOP_N × 5% × ADV20_i)`` 的口径是什么、当前 paper 组合的 C* 是多少元；
2. 现在这套换手（年度单边 12.0）在 C* 附近意味着多大的盘口参与率；
3. 成本预算按 16bp（``scripts/alpha_power.py`` 的假设口径）不变，容量往上走时
   换手必须压到多少，才能让年成本拖累不涨。

口径与 ``scripts/cost_grid.py`` / ``scripts/oos_validate.py`` 一致：
ADV20 = 近 20 个交易日成交额（amount，元）均值并 ``shift(1)``（截至前一交易日，不偷看当日）；
单票仓位上限 = 5% × ADV20；top_n = 30；再平衡 = 月度；换手 = 单边。

冲击项是**模型假设**，不是实测：``impact_bp = κ × sqrt(p / 1%)``，κ 取 10bp / 20bp
两档（平方根冲击律的经验量级，报告里写明这是下界估计）。真实冲击的价量关系、
涨跌停与停牌限制都未建模。

输出 ``reports/capacity_2026.md`` 与 ``reports/capacity_2026.json``。样本内工程口径，
不是实盘收益，也不是收益承诺。

用法::

    .venv\\Scripts\\python.exe scripts\\capacity.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import capacity as cm  # noqa: E402
from research.capacity import (  # noqa: E402
    breakeven_turnover,
    cap_notional,
    cost_per_turnover,
    impact_bp,
    participation,
    portfolio_capacity,
    required_turnover,
    tick_cost_bp,
)
from scripts import oos_validate as ov  # noqa: E402

TOP_N = ov.TOP_N                    # 30，与晋升/横评对齐
CAP_PCT = ov.CAPACITY_PCT           # 5% ADV，与 oos_validate 的容量截断同一口径
ADV_WINDOW = ov.ADV_WINDOW          # 20 日
BASE_COST_BP = cm.BASE_COST_BP      # 16bp：alpha_power 的成本假设（per 单位换手）
BREAKEVEN_BP = 26.1                 # cost_grid 买入持有口径的超额归零边界（reports/cost_grid_2026.md）
CROSS_CHECK_BP = cm.CROSS_CHECK_BP   # 25.8bp：alpha_power 独立实现的打平点，只作互证（两套差 0.3bp）
MEASURED_COST_BP = 27.2             # 现状口径实测（1 tick 滑点、无印花税/冲击）
TICK_YUAN = ov.SLIPPAGE_TICK        # 0.01 元，A 股最小价位；滑点按股价折算
IMPACT_KAPPAS = (10.0, 20.0)        # bp per sqrt(participation/1%)，两档下界
REBALANCES_PER_YEAR = 12.0          # 月度再平衡
PICKS_FILE = "reports/portfolio_picks_latest.json"
OOS_PORTFOLIO_FILE = "reports/oos_portfolio_2026.json"


# ── 数据准备 ────────────────────────────────────────────────────────────────
def load_picks(path: str = PICKS_FILE) -> tuple[str, list[dict[str, Any]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    picks = payload.get("picks") or []
    return str(payload.get("signal_date") or ""), picks


def adv_table(panel: pd.DataFrame, picks: Sequence[dict[str, Any]],
              as_of: str | None = None) -> pd.DataFrame:
    """取每只 pick 在信号日的 adv20（已 shift(1)，是截至前一交易日的口径）。"""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    last = pd.Timestamp(as_of) if as_of else pd.Timestamp(frame["date"].max())
    rows = frame[frame["date"] == last][["code", "name", "close", "amount", "adv20"]]
    table = rows.set_index("code")
    out = []
    for p in picks:
        code = str(p["code"])
        if code not in table.index:
            continue
        row = table.loc[code]
        out.append({
            "rank": int(p.get("rank") or 0),
            "code": code,
            "name": str(p.get("name") or row.get("name") or ""),
            "close": float(row["close"]) if np.isfinite(row["close"]) else float("nan"),
            "amount": float(row["amount"]) if np.isfinite(row["amount"]) else float("nan"),
            "adv20": float(row["adv20"]) if np.isfinite(row["adv20"]) else float("nan"),
        })
    return pd.DataFrame(out)


def historical_capacity(path: str = OOS_PORTFOLIO_FILE) -> dict[str, Any]:
    """验证段最紧一档（oos_portfolio 已算过的 C*），只做交叉核对，不重算。"""
    p = Path(path)
    if not p.exists():
        return {}
    payload = json.loads(p.read_text(encoding="utf-8"))
    oos = payload.get("oos") or {}
    return {
        "capacity_capital_yuan": oos.get("capacity_capital_yuan"),
        "turnover_annualized": oos.get("turnover_annualized"),
        "turnover_avg": oos.get("turnover_avg"),
        "n_rebalances": oos.get("n_rebalances"),
        "limited_share": oos.get("limited_share"),
        "window": f"{oos.get('start')}~{oos.get('end')}",
    }


# ── 报表 ────────────────────────────────────────────────────────────────────
def _wan(yuan: Any, nd: int = 1) -> str:
    if isinstance(yuan, (int, float)) and math.isfinite(float(yuan)):
        return f"{float(yuan) / 10000:,.{nd}f} 万"
    return "—"


def _yi(yuan: Any, nd: int = 2) -> str:
    if isinstance(yuan, (int, float)) and math.isfinite(float(yuan)):
        return f"{float(yuan) / 1e8:,.{nd}f} 亿"
    return "—"


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    cur = payload["current"]
    hist = payload["historical"]
    scen = payload["scenarios"]
    bd = payload.get("cost_breakdown") or {}

    def _b(key: str, nd: int = 1) -> str:
        """成本拆解字段的格式化（缺字段时打「—」，不让旧 payload 崩）。"""
        v = (payload.get("cost_breakdown") or {}).get(key)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return f"{float(v):.{nd}f}"
        return "—"

    lines = [
        "# 容量约束：ADV20 口径下的资金上限与容量-换手权衡（2026）",
        "",
        f"- 生成时间：{meta['run_at']}；命令 `{meta['command']}`。",
        f"- 组合：`{meta['picks_file']}` 的 30 只 paper 候选（信号日 {cur['signal_date']}），"
        f"与 `scripts/oos_portfolio.py` 同一批。",
        f"- **这是样本内/工程口径的容量估算，不是实盘收益、不是交易指令；冲击项是模型假设，不是实测。**",
        "",
        "## 结论（读这段就够）",
        "",
        f"- **当前 30 只组合的容量上限 C\\* ≈ {_wan(cur['c_star'], 0)}"
        f"（{cur['c_star']:,.0f} 元 / {cur['c_star'] / 1e8:.4f} 亿元）**，"
        f"由 **{cur['binding']['name']}（{cur['binding']['code']}）** 卡住：它的单票 5% ADV20 上限只有 "
        f"{_wan(cur['binding']['pos_cap'], 0)}，按 30 只等权反推组合最多 {_wan(cur['c_star'], 0)}。",
        f"- 验证段 18 次再平衡里最紧的一档是 {_wan(hist.get('capacity_capital_yuan'), 0)}"
        f"（`oos_portfolio_2026.json`，跨全窗口的最小值）；当前快照"
        f"{'高于' if (isinstance(cur['c_star'], (int, float)) and isinstance(hist.get('capacity_capital_yuan'), (int, float)) and cur['c_star'] > hist['capacity_capital_yuan']) else '不高于'}"
        f"这个历史最紧值——容量不是常数，换一批票就会换一个天花板。",
        f"- 现在年度单边换手 {scen['base_turnover']:.2f}（每次再平衡单边 {scen['one_way']:.4f}），"
        f"用到 C\\* 的 {scen['utilizations'][-1]:.0%} 时单票盘口参与率 "
        f"{scen['rows'][-1]['participation']:.2%}——**已贴着 5% 的容量线成交**。",
        f"- 成本预算按 16bp 不变时，容量用到 100% 需要把年度单边换手从 "
        f"{scen['base_turnover']:.2f} 压到 **{scen['rows'][-1]['required_turnover_k10']:.2f}（κ=10）"
        f"/ {scen['rows'][-1]['required_turnover_k20']:.2f}（κ=20）**；"
        f"按 {BREAKEVEN_BP}bp 归零边界只留 {BREAKEVEN_BP - BASE_COST_BP:.1f}bp 冲击预算，则只允许 "
        f"{scen['rows'][-1]['breakeven_turnover_k10']:.2f} / "
        f"{scen['rows'][-1]['breakeven_turnover_k20']:.2f}——**结论是容量与换手只能二选一**。",
        f"- **现状口径（{MEASURED_COST_BP}bp）已越过 {BREAKEVEN_BP}bp 边界 "
        f"{MEASURED_COST_BP - BREAKEVEN_BP:.1f}bp**：其中 tick 滑点占 {scen.get('tick_bp_mean', float('nan')):.1f}bp"
        " 且与规模无关。所以「先扩容」是伪命题，先降成本单价（降频/换掉低价票）才有余量，见第四节。",
        "",
        "## 一、口径",
        "",
        f"- `C* = min_i(TOP_N × {CAP_PCT:.0%} × ADV20_i)`，TOP_N={TOP_N}；"
        f"ADV20 = 近 {ADV_WINDOW} 个交易日成交额（amount，元）均值再 `shift(1)`，即截至前一交易日，不偷看当日。",
        "- 来源实现不另写：ADV20 直接用 `scripts/oos_validate._read_stock_panel` 的同一列；"
        "容量上限与 `oos_validate.run_simulation` 的 `capacity_capital_yuan` 定义一致；"
        "换手与成本口径与 `scripts/cost_grid.py` 一致（单边换手、买卖两边计费）。",
        f"- 16bp 是 `scripts/alpha_power.py` 的成本假设；{BREAKEVEN_BP}bp 是 `scripts/cost_grid.py` "
        f"买入持有口径的超额归零边界（`alpha_power` 独立实现给 {CROSS_CHECK_BP}bp，互证差 0.3bp）。"
        f"冲击项按平方根律 `impact_bp = κ×sqrt(p/1%)`，κ=10/20bp per 1% 参与率两档，"
        "**是下界估计，不是实测**；真实冲击的价量关系、涨跌停、停牌均未建模。",
        "",
        "## 二、当前组合：哪只票卡住容量",
        "",
        f"信号日 {cur['signal_date']}，30 只候选中 {cur['n_valid']} 只能取到有效 ADV20"
        f"（{cur['n_missing']} 只缺失按 NaN 跳过，不参与取 min）。",
        "",
        "| 排名 | 代码 | 名称 | 收盘价(元) | ADV20 | 单票仓位上限(5% ADV) | 对应组合 C |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in cur["tightest"]:
        lines.append(
            f"| {r['rank']} | {r['code']} | {r['name']} | {r['close']:.2f} | {_yi(r['adv20'])} | "
            f"{_wan(r['pos_cap'], 0)} | {_wan(r['cap'], 0)} |")
    lines += [
        "",
        f"最紧的 {len(cur['tightest'])} 只按 ADV 从小到大排。C\\* 取其中最小的一档；"
        f"中位数 {_wan(cur['median_cap'], 0)}，说明天花板与「最不流动的那只」强相关，"
        "换仓换进一只小票就能把容量砍一半。",
        "",
        "### 5% 参与率换成 3% / 10% 的口径敏感性",
        "",
        "| 单票参与率上限 | 组合 C* | 相对 5% 口径 |",
        "|---|---|---|",
    ]
    for row in cur["pct_grid"]:
        lines.append(f"| {row['pct']:.0%} | {_wan(row['c_star'], 0)} | {row['ratio']:.2f}× |")
    lines += [
        "",
        "## 三、容量-换手权衡（16bp 预算不变）",
        "",
        "口径：单票一次再平衡的成交额 = 单边换手 × C/30；参与率 p = 单边换手×5%×utilization"
        "（utilization = C/C\\*，假设当日一次性成交）。冲击按 `κ×sqrt(p/1%)`，"
        "解 `T×(16bp + impact(T)) = T0×16bp` 得到允许换手 T。",
        "",
        f"当前锚点：T0 = {scen['base_turnover']:.4f}（年度单边），每次再平衡单边 {scen['one_way']:.4f}，"
        f"对应年成本拖累 {scen['base_drag_pct']:.2%}。",
        "",
        "| C/ C* | 单票参与率 | 冲击 κ=10bp | 冲击 κ=20bp | 允许换手 κ=10 | 允许换手 κ=20 | 打平点内允许换手 κ=10 | κ=20 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in scen["rows"]:
        lines.append(
            f"| {r['utilization']:.0%} | {r['participation']:.2%} | {r['impact_k10']:.1f}bp | "
            f"{r['impact_k20']:.1f}bp | {r['required_turnover_k10']:.2f} | "
            f"{r['required_turnover_k20']:.2f} | {r['breakeven_turnover_k10']:.2f} | "
            f"{r['breakeven_turnover_k20']:.2f} |")
    lines += [
        "",
        "- 「允许换手」= 年成本拖累不超过 16bp 假设那一档（T0×16bp）。"
        f"「打平点内允许换手」= 每单位综合成本不超过 {BREAKEVEN_BP}bp（`cost_grid` 的买入持有超额归零边界；"
        f"`alpha_power` 独立实现给 {CROSS_CHECK_BP}bp，两套差 0.3bp 互证），"
        f"即冲击只能吃 {BREAKEVEN_BP - BASE_COST_BP:.1f}bp。",
        f"- **现状口径已经越界**：`cost_grid` 实测每单位换手 {MEASURED_COST_BP}bp，比 {BREAKEVEN_BP}bp 边界高 "
        f"{MEASURED_COST_BP - BREAKEVEN_BP:.1f}bp。也就是说，在「1 tick 滑点 + 月度全换」的现状下，"
        "任何容量档位都没有冲击预算；先降成本单价，扩容才有意义（拆解见第四节）。",
        f"- 两套口径别混用：本节表的「打平点内」一律按 16bp 基数 + 冲击 ≤ {BREAKEVEN_BP}bp 算（模型口径）；"
        f"按现状实测 {MEASURED_COST_BP}bp，冲击预算为 "
        f"{BREAKEVEN_BP - MEASURED_COST_BP:.1f}bp，即任何容量档位都不成立。",
        "- 利用率超过 100% 后 5% ADV 的仓位上限开始截断（`limited_share` 上升），"
        "组合拿不满 30 只等权，实际资金部署率下降——所以 C\\* 是硬天花板，不是软提示。",
        "",
        "### 为什么 5% ADV 与 16bp 会打架",
        "",
        f"- 5% ADV 约束的是**仓位**（能拿多少），16bp 约束的是**换手成本**（一次换多少）。"
        f"年度单边换手 {scen['base_turnover']:.2f} 意味着每次再平衡要换掉 "
        f"{scen['one_way']:.1%} 的仓位；在 C\\* 上，这已经把单票参与率推到 "
        f"{scen['rows'][-1]['participation']:.2%}，冲击不再可忽略。",
        "- 想同时守住容量上限和 16bp，只有降换手一条路（降到上表的允许换手）；"
        "降频（季度）能把 T 直接砍到 1/3，但 `reports/hold_band_2026.md` 与 "
        "`reports/score_stability_2026.md` 已说明打分半衰期只有 3.6 个交易日，"
        "降频后选票信息所剩不多——这是同一枚硬币的两面。",
        "",
        "## 四、成本侧拆解：27.2bp 里有多少与规模无关",
        "",
        "| 组成 | bp | 与规模的关系 |",
        "|---|---|---|",
        f"| 1 tick 滑点（30 只等权均值） | {_b('tick_bp_mean')} | 只与股价有关，**与规模无关** |",
        f"| 佣金（每单位买卖合计） | {_b('commission_bp')} | 固定 |",
        f"| 残差（价差 / 冲击 / 低价股离散） | {_b('residual_bp')} | 部分与规模有关 |",
        f"| 现状实测合计 | {_b('measured_total_bp')} | — |",
        "",
        "- 单只 tick 滑点范围 "
        f"{_b('tick_bp_min')}~{_b('tick_bp_max')}bp，跨度就是股价的跨度；"
        "低价票的 tick 成本可以到高价票的十几倍。",
    ]
    worst = (payload.get("cost_breakdown") or {}).get("worst") or []
    if worst:
        lines.append("- tick 最贵的三只：" + "；".join(
            f"{w['code']} {w['name']}（收盘 {w['close']:.2f} 元 → {w['tick_bp']:.1f}bp）" for w in worst) + "。")
    lines += [
        "- 含义一：**容量做大不会让 tick 变便宜**，它只会把低价票的 tick 暴露放大——"
        "所以「先控容量」不如「先换掉低价/低流动性持仓」。",
        "- 含义二：容量最紧的票往往同时是低价票（低 ADV + 低股价），两头挨打；"
        "把这类票从名单里剔掉既是容量动作，也是成本动作，但它属于策略层改动（`strategy_lab/`）。",
        f"- **口径提醒**：{MEASURED_COST_BP}bp 是 `cost_grid` 用「年化净值差 / 年换手」折算的几何口径，"
        "不是逐项相加；本表只把可归因的 tick 部分摘出来，残差里含年化口径差与低价股权重，"
        "**不要拿残差当实测冲击**。冲击仍按第三节的 κ 假设单独建模。",
        "",
        "## 五、边界与未建模项",
        "",
        "- ADV20 用成交额，不含集合竞价/大宗/北向拆分；真实可成交额通常小于 ADV20。",
        "- 参与率假设「当日一次性成交」；分 5 日执行可把 p 降到 1/5，但会引入执行期价格漂移"
        "（本报告未计）。",
        "- 冲击 κ 是假设而非标定；真实值需要用 `scripts/forward_slippage.py` 的盘口对账"
        "（12-08 开盘后才有真数据）来校。24 个交易日后应回填本节。",
        "- 容量上限按「最紧一只」取 min，没有考虑同时多只票同时触顶的联合约束；"
        "实际组合容量会比 C\\* 更小一点。",
        "",
        "## 六、对下一步的含义",
        "",
        f"- 以当前 C\\* ≈ {_wan(cur['c_star'], 0)} 计，这套系统在「5% ADV + 月度调仓 + 30 只等权」"
        "框架下的资金天花板是千万级，不是亿级；任何「规模做大」的假设都要先过这张表。",
        "- 若目标是更大资金，必须放弃「30 只等权 + 月度全换」：要么扩池降单票权重，"
        "要么降换手/拉长持有期，要么接受容量截断（资金部署率下降）。三者都要重跑成本网格，"
        "不能只看 C\\* 一个数。",
        "",
    ]
    return "\n".join(lines)


def build_payload(*, data_dir: str, picks_file: str, as_of: str | None) -> dict[str, Any]:
    _, picks = load_picks(picks_file)
    if not picks:
        raise ValueError(f"{picks_file} 没有 picks")
    codes = sorted({str(p["code"]) for p in picks})
    panel = ov.load_raw_panel(codes, data_dir)
    table = adv_table(panel, picks, as_of)
    if table.empty:
        raise ValueError("picks 在信号日取不到行情")

    signal_date = as_of or str(pd.Timestamp(panel["date"].max()).date())
    cap = portfolio_capacity(table["adv20"].tolist())
    if cap["binding_index"] is None:
        raise ValueError("没有有效 ADV20，无法估容量")

    table = table.copy()
    # pos_cap = 单票仓位上限（5% ADV 的名义额）；cap = 反推的组合 C*（30×pos_cap）
    table["pos_cap"] = [CAP_PCT * float(a) if math.isfinite(float(a)) else float("nan")
                        for a in table["adv20"]]
    table["cap"] = [cap_notional(a) for a in table["adv20"]]
    table = table.sort_values(["adv20", "code"], na_position="last").reset_index(drop=True)
    tight = table.head(min(10, len(table))).to_dict("records")
    binding = table.iloc[0].to_dict()

    hist = historical_capacity()
    pct_grid = []
    base_c = cap["c_star"]
    for pct in (0.03, 0.05, 0.10):
        got = portfolio_capacity(table["adv20"].tolist(), TOP_N, pct)
        pct_grid.append({"pct": pct, "c_star": got["c_star"],
                         "ratio": (got["c_star"] / base_c) if math.isfinite(base_c) and base_c else float("nan")})

    # 换手锚点优先用 oos_portfolio 的实际值；缺失时退回 12（月度全换）
    base_turnover = float(hist.get("turnover_annualized") or 12.0)
    one_way = float(hist.get("turnover_avg") or base_turnover / REBALANCES_PER_YEAR)
    utilizations = (0.25, 0.50, 0.75, 1.00)
    rows = []
    for u in utilizations:
        p = participation(one_way, u)
        row = {
            "utilization": u,
            "participation": p,
            "impact_k10": impact_bp(p, 10.0),
            "impact_k20": impact_bp(p, 20.0),
        }
        for kappa in IMPACT_KAPPAS:
            row[f"required_turnover_k{int(kappa)}"] = required_turnover(u, base_turnover, kappa)
            row[f"breakeven_turnover_k{int(kappa)}"] = breakeven_turnover(
                u, kappa, breakeven_bp=BREAKEVEN_BP)
        rows.append(row)

    # 成本侧拆解：27.2bp 里 tick 占多少（与规模无关），剩下才是容量相关的冲击空间
    tick_rows = [
        {"code": str(r["code"]), "name": str(r["name"]), "close": float(r["close"]),
         "tick_bp": tick_cost_bp(r["close"])}
        for _, r in table.iterrows()
        if math.isfinite(float(r["close"])) and float(r["close"]) > 0
    ]
    ticks = [r["tick_bp"] for r in tick_rows if math.isfinite(r["tick_bp"])]
    tick_mean = float(np.mean(ticks)) if ticks else float("nan")
    commission_bp = round(ov.COMMISSION_RATE * 10000.0, 6)
    breakdown = {
        "tick_bp_mean": tick_mean,
        "tick_bp_min": float(np.min(ticks)) if ticks else float("nan"),
        "tick_bp_max": float(np.max(ticks)) if ticks else float("nan"),
        "commission_bp": commission_bp,
        "measured_total_bp": MEASURED_COST_BP,
        "residual_bp": (MEASURED_COST_BP - tick_mean - commission_bp
                        if math.isfinite(tick_mean) else float("nan")),
        "worst": sorted([r for r in tick_rows if math.isfinite(r["tick_bp"])],
                        key=lambda r: -r["tick_bp"])[:3],
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/capacity.py",
            "top_n": TOP_N,
            "capacity_pct": CAP_PCT,
            "adv_window": ADV_WINDOW,
            "base_cost_bp": BASE_COST_BP,
            "breakeven_bp": BREAKEVEN_BP,
            "cross_check_bp": CROSS_CHECK_BP,
            "measured_cost_bp": MEASURED_COST_BP,
            "impact_kappas_bp": list(IMPACT_KAPPAS),
            "picks_file": picks_file,
            "data_dir": data_dir,
        },
        "current": {
            "signal_date": signal_date,
            "n_picks": len(table),
            "n_valid": int(cap["n_valid"]),
            "n_missing": int(len(table) - cap["n_valid"]),
            "c_star": cap["c_star"],
            "median_cap": cap["median"],
            "binding": {"rank": int(binding["rank"]), "code": str(binding["code"]),
                        "name": str(binding["name"]), "adv20": float(binding["adv20"]),
                        "pos_cap": float(binding["pos_cap"]), "cap": float(binding["cap"])},
            "tightest": [{"rank": int(r["rank"]), "code": str(r["code"]), "name": str(r["name"]),
                          "close": float(r["close"]), "adv20": float(r["adv20"]),
                          "pos_cap": float(r["pos_cap"]), "cap": float(r["cap"])}
                         for r in tight if math.isfinite(float(r["adv20"]))],
            "pct_grid": pct_grid,
        },
        "historical": hist,
        "cost_breakdown": breakdown,
        "scenarios": {
            "base_turnover": base_turnover,
            "one_way": one_way,
            "base_drag_pct": base_turnover * BASE_COST_BP / 10000.0,
            "utilizations": list(utilizations),
            "rows": rows,
            "tick_bp_mean": tick_mean,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ADV20 容量上限与容量-换手权衡")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--picks", default=PICKS_FILE)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--md-out", default="reports/capacity_2026.md")
    parser.add_argument("--json-out", default="reports/capacity_2026.json")
    args = parser.parse_args(argv)

    payload = build_payload(data_dir=args.data_dir, picks_file=args.picks, as_of=args.as_of)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render_markdown(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    cur = payload["current"]
    print(f"信号日 {cur['signal_date']}｜C* {cur['c_star'] / 1e4:,.0f} 万 "
          f"（卡在 {cur['binding']['name']} {cur['binding']['code']}）")
    for r in payload["scenarios"]["rows"]:
        print(f"  C/C*={r['utilization']:.0%} p={r['participation']:.2%} "
              f"T* k10={r['required_turnover_k10']:.2f} k20={r['required_turnover_k20']:.2f}")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
