"""成本假设平移对 alpha 显著性意味着什么（q-511 / b-397）。

只读 `reports/alpha_power_2026.json`：17 条月度超额（已扣 16bp/单位 Σ|Δw|）与
年化换手 33.4192。把某一档成本与 16bp 的差，按

    Δμ_月 = (16 - cost_bp) × turnover_sum / 12 / 1e4

线性摊到月度 μ 上，重算三档成本（16 / 13.615 / 27.2 bp/单位换手）下的 μ、t、p
与「t 达到 1.96 所需月数」。σ 不变、净值不动、不碰 strategy/。

单位口径（与 `scripts/combo_cohort.buyhold_nav` 的 `unit_cost` 一致）：
成本按每单位 Σ|Δw|（双边换手之和）计。27.23bp/轮买卖 = 13.615bp/单位，
所以 27.2bp/单位 那一档是把每轮成本当每单位收的**压力档**（实收翻倍）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_shift_significance_2026.md"

Z_ALPHA = 1.959964   # 双侧 5%
Z_POWER = 0.841621   # 80% 把握
T_TARGET = 1.96      # 验收口径：t 达到 1.96 所需月数

# (成本档 bp/单位, 标签, 说明)
TIERS: tuple[tuple[float, str, str], ...] = (
    (16.0, "假设档", "下游所有报告的现行口径（`combo_cohort.unit_cost` 默认 0.0016，按 Σ|Δw| 计）"),
    (13.615, "实测档", "佣金 3bp/边 + 1 tick，27.23bp/轮 ÷ 2；不含卖出印花"),
    (27.2, "压力档", "把每轮成本当每单位收（实收翻倍），近似含税全成本上限"),
)
REFERENCE_TIER = (0.0, "零成本参考", "理论上限，非现实档：只用来回答「成本归零能否救显著」")


def monthly_cost_bp(cost_bp: float, turnover_sum: float) -> float:
    """把每单位换手的成本摊到每个月：cost_bp × turnover_sum / 12。"""
    return cost_bp * turnover_sum / 12.0


def shift_mu(mean_monthly: float, base_cost_bp: float, cost_bp: float,
             turnover_sum: float) -> float:
    """把月度 μ 从 base_cost_bp 平移到 cost_bp；成本升 → μ 降。"""
    return mean_monthly + (base_cost_bp - cost_bp) * turnover_sum / 12.0 / 1e4


def t_stat(mu_monthly: float, sd_monthly: float, n_months: int) -> float:
    """单样本 t：μ / (σ/√n)。"""
    if n_months < 1 or sd_monthly <= 0:
        return float("nan")
    return mu_monthly / (sd_monthly / math.sqrt(n_months))


def months_to_t(mu_monthly: float, sd_monthly: float, t_target: float = T_TARGET) -> int | None:
    """按当前 μ/σ，t 达到 t_target 需要多少个月：n = (t·σ/μ)^2（向上取整）。

    μ≤0 时方向就不对，永远到不了正的 1.96，返回 None。
    """
    if mu_monthly is None or sd_monthly is None or mu_monthly <= 0 or sd_monthly <= 0:
        return None
    return int(math.ceil((t_target * sd_monthly / mu_monthly) ** 2))


def months_for_power(mu_monthly: float, sd_monthly: float,
                     z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> int | None:
    """80% 把握把 μ 与 0 分开所需月数（与 alpha_power.required_months 同式）。"""
    if mu_monthly is None or sd_monthly is None or mu_monthly <= 0 or sd_monthly <= 0:
        return None
    return int(math.ceil(((z_alpha + z_power) * sd_monthly / mu_monthly) ** 2))


def two_sided_p(t: float) -> float | None:
    if not math.isfinite(t):
        return None
    return round(2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / math.sqrt(2.0)))), 4)


def _row(payload: dict[str, Any], cost_bp: float, label: str, note: str) -> dict[str, Any]:
    a = payload["alpha"]
    c = payload["cost"]
    base = float(c["current_cost_bp"])
    mu0 = float(a["mean_monthly"])
    sd = float(a["std_monthly"])
    n = int(a["n_months"])
    turn = float(c["turnover_sum"])
    mu = shift_mu(mu0, base, cost_bp, turn)
    t = t_stat(mu, sd, n)
    return {
        "cost_bp": cost_bp,
        "round_bp": cost_bp * 2.0,
        "label": label,
        "note": note,
        "monthly_cost_bp": monthly_cost_bp(cost_bp, turn),
        "delta_mu_bp": (base - cost_bp) * turn / 12.0,
        "mu_monthly": mu,
        "alpha_annual": mu * 12.0,
        "t_stat": t,
        "p_two_sided": two_sided_p(t),
        "n_months_to_t196": months_to_t(mu, sd),
        "n_months_power80": months_for_power(mu, sd),
    }


def analyze(payload: dict[str, Any], tiers: Sequence[tuple[float, str, str]] = TIERS,
            include_reference: bool = True) -> dict[str, Any]:
    """三档成本平移 + 敏感性；零偏移必须复现落盘 t（差 >0.005 标红）。"""
    a = payload["alpha"]
    c = payload["cost"]
    base = float(c["current_cost_bp"])
    mu0 = float(a["mean_monthly"])
    sd = float(a["std_monthly"])
    n = int(a["n_months"])
    turn = float(c["turnover_sum"])
    published_t = float(a["t_stat"])

    rows = [_row(payload, b, label, note) for b, label, note in tiers]
    if include_reference:
        rows.append(_row(payload, REFERENCE_TIER[0], REFERENCE_TIER[1], REFERENCE_TIER[2]))

    base_row = next(r for r in rows if math.isclose(r["cost_bp"], base))
    base_diff = abs(base_row["t_stat"] - published_t)

    mu_per_cost_bp = turn / 12.0            # 每 1bp 成本对应的月度 μ 变动（bp）
    se = sd / math.sqrt(n)                  # 月度均值标准误
    t_per_cost_bp = (mu_per_cost_bp / 1e4) / se
    mu_needed_t196 = T_TARGET * se          # 样本 n=17 时达到 t=1.96 所需的月度 μ
    cost_needed_t196 = base - (mu_needed_t196 - mu0) / (mu_per_cost_bp / 1e4)
    gross_annual = float(a["alpha_annual"]) + base * turn / 1e4
    breakeven_bp = gross_annual / turn * 1e4 if turn > 0 else None

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_shift_significance.py",
            "source": "reports/alpha_power_2026.json",
            "n_months": n,
            "turnover_sum": turn,
            "base_cost_bp": base,
            "t_target": T_TARGET,
            "z_alpha": Z_ALPHA,
            "z_power": Z_POWER,
            "promotion_allowed": False,
            "read_only": True,
        },
        "base": {
            "mean_monthly": mu0,
            "std_monthly": sd,
            "alpha_annual": float(a["alpha_annual"]),
            "t_published": published_t,
            "t_recomputed": base_row["t_stat"],
            "t_diff": base_diff,
            "t_check_pass": base_diff <= 0.005,
            "gross_annual": gross_annual,
            "breakeven_bp": breakeven_bp,
        },
        "rows": rows,
        "sensitivity": {
            "mu_bp_per_cost_bp": mu_per_cost_bp,
            "t_per_cost_bp": t_per_cost_bp,
            "mu_monthly_needed_for_t196": mu_needed_t196,
            "mu_monthly_needed_for_t196_bp": mu_needed_t196 * 1e4,
            "cost_bp_needed_for_t196": cost_needed_t196,
            "t_at_zero_cost": t_stat(mu0 + base * turn / 12.0 / 1e4, sd, n),
            "mu_at_breakeven": shift_mu(mu0, base, breakeven_bp, turn) if breakeven_bp else None,
        },
    }


def render(p: dict[str, Any]) -> str:
    m = p["meta"]
    b = p["base"]
    s = p["sensitivity"]
    rows = [r for r in p["rows"] if r["cost_bp"] != 0.0]
    ref = next((r for r in p["rows"] if r["cost_bp"] == 0.0), None)

    def n_or_dash(v: int | None) -> str:
        return f"{v:,}" if v else "不存在（μ≤0）"

    def y_or_dash(v: int | None) -> str:
        return f"{v / 12:.1f} 年" if v else "—"

    t3 = rows[-1]
    t2 = rows[-2] if len(rows) >= 2 else rows[-1]
    lines = [
        "# 成本假设三档平移后的 alpha 显著性（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_shift_significance.py`",
        f"> 生成时间：{m['run_at']}｜源：`{m['source']}`（{m['n_months']} 条月度超额、"
        f"年化换手 {m['turnover_sum']:.2f}）｜`promotion_allowed=false`｜只读换算",
        "",
        "## 一句话",
        "",
        f"- 三档成本只**平移月度 μ、不改 σ**：16bp 下 t={b['t_published']:.3f}（= 落盘值，"
        f"重算差 {b['t_diff']:.4f}）；降到 13.615bp 后 μ 月均 +{rows[1]['mu_monthly']:.2%}、"
        f"t={rows[1]['t_stat']:.3f}；升到 27.2bp 后 μ 月均 {rows[2]['mu_monthly']:.2%}、"
        f"t={rows[2]['t_stat']:.3f}，**样本内方向直接翻负**。",
        f"- 1bp 成本假设 ≈ 月度 μ 挪 {s['mu_bp_per_cost_bp']:.2f}bp ≈ t 挪 {s['t_per_cost_bp']:.3f}。"
        f"也就是说 t=0.309 的全部「显著性」只相当于 **{b['t_published'] / s['t_per_cost_bp']:.1f}bp** 的"
        f"成本校准区间——正好是 16bp 到打平点 {b['breakeven_bp']:.1f}bp 的那段距离。",
        f"- 即便把成本压到 **0**（参考档，非现实），17 个月样本的 t 也只有 "
        f"{s['t_at_zero_cost']:.3f}，仍到不了 1.96；要 t=1.96 需月均超额 "
        f"{s['mu_monthly_needed_for_t196']:.2%}（{s['mu_monthly_needed_for_t196_bp']:.1f}bp/月，"
        f"≈现值的 {s['mu_monthly_needed_for_t196'] / b['mean_monthly']:.1f} 倍），"
        "成本侧给不了。**显著性不足不是成本口径问题，成本只改符号和幅度。**",
        f"- 所以三档成本给出的不是一个「更好/更差」的结论，而是一条护栏：在成本口径钉死之前，"
        "t 的第三位、以及任何「接近显著」的说法都没有意义。",
        "",
        "## 口径与数据源",
        "",
        f"- 基座：`{m['source']}`，月度超额 **已经扣过 16bp/单位换手**（"
        f"`scripts/combo_cohort.buyhold_nav` 的 `unit_cost=0.0016`），σ_month={b['std_monthly']:.6f}、"
        f"n={m['n_months']}。所以成本平移要先回到这 16bp 基准，再按差额摊。",
        f"- 单位：成本按每单位 Σ|Δw|（双边换手之和）计。27.23bp/轮买卖 = 13.615bp/单位"
        "（`reports/small_capital_breakeven_2026.md`）；因此 27.2bp 档是**把每轮成本当每单位收**"
        "的压力档，不是另一套单位。",
        "- 三档换算公式（同一式，可直接核对）：",
        "",
        "```",
        "Δμ_月   = (16 - cost_bp) × turnover_sum / 12 / 1e4",
        "μ(cost) = μ_16 + Δμ_月",
        "t       = μ(cost) / (σ_month / sqrt(n))",
        "n*(t=1.96) = ceil((1.96 × σ_month / μ(cost))^2)      # μ≤0 → 不存在",
        "```",
        "",
        "## 三档结果（同一 17 个月样本，σ 不变）",
        "",
        "| 档位 | 成本 bp/单位 | 每轮等效 bp | 月度成本 bp | Δμ vs 16bp | 月均 μ | 年化 | t | 双侧 p | n*(t=1.96) | n*(80% 把握) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {r['cost_bp']:.3f} | {r['round_bp']:.2f} | {r['monthly_cost_bp']:.2f} | "
            f"{r['delta_mu_bp']:+.2f}bp | {r['mu_monthly']:+.2%} | {r['alpha_annual']:+.2%} | "
            f"{r['t_stat']:+.3f} | {r['p_two_sided'] if r['p_two_sided'] is not None else '—'} | "
            f"{n_or_dash(r['n_months_to_t196'])} | {n_or_dash(r['n_months_power80'])} |")
    if ref:
        lines += [
            "",
            f"> 参考档（0bp）：t={ref['t_stat']:.3f}、n*(t=1.96)={n_or_dash(ref['n_months_to_t196'])}，"
            f"只用于回答「成本归零能不能救显著」，不参与三档结论。",
        ]
    lines += [
        "",
        f"三档说明：16.0 = {TIERS[0][2]}；13.615 = {TIERS[1][2]}；27.2 = {TIERS[2][2]}。",
        "",
        "## 敏感性：1bp 成本值多少",
        "",
        "| 项目 | 数值 |",
        "|---|---|",
        f"| 每 1bp 成本对应的月度 μ | {s['mu_bp_per_cost_bp']:.3f} bp |",
        f"| 每 1bp 成本对应的 t | {s['t_per_cost_bp']:.4f} |",
        f"| 成本打平点（μ=0，绝对口径） | {b['breakeven_bp']:.2f} bp/单位 |",
        f"| 打平点处 μ 残差 | {s['mu_at_breakeven']:+.6f}（≈0） |",
        f"| n=17 达到 t=1.96 所需月均 μ | {s['mu_monthly_needed_for_t196']:.2%}（{s['mu_monthly_needed_for_t196_bp']:.1f}bp/月） |",
        f"| 达到该 μ 所需成本档 | {s['cost_bp_needed_for_t196']:.1f} bp/单位（负值 = 现实不存在） |",
        f"| 成本归零时 t | {s['t_at_zero_cost']:.3f} |",
        "",
        f"- 三档里唯一「变好」的 13.615bp 是**口径更窄**（佣金+1 tick、不含卖出印花）造成的，"
        f"不是成本本身更低；`reports/small_capital_breakeven_2026.md` 里补上印花后约 26bp/单位，"
        "正好落在 27.2 压力档附近。所以不要把 13.615 读成「真实成本比假设低 2.4bp、alpha 白捡」——"
        "两档计的不是同一批费用。",
        "",
        "## 线性摊薄假设（成立条件与失效条件）",
        "",
        "- 假设 1：**换手与成本无关**。成本变化不改名单、不改权重，turnover_sum 固定 33.42。"
        "若真实成本高到改变成交（如冲击成本导致部分单子不成交），这一条失效，平移量会偏小。",
        "- 假设 2：**成本严格正比于 Σ|Δw|**，没有固定费用、没有最低佣金。小资金（<50 万）"
        "触发 5 元佣金下限时，单位成本随本金缩小而抬升，本表的三档都不适用"
        "（见 `reports/small_capital_breakeven_2026.md`）。",
        "- 假设 3：**σ 与 μ 独立**。本表只平移 μ，σ_month 固定；真实成本若与波动同向变化（高波动月滑点更大），"
        "t 的变化会比线性换算更剧烈。",
        "- 假设 4：n* 用 iid 正态月度超额；真实月度序列有波动聚集与 regime shift，"
        "所需月数只会更不稳定，不会更少。",
        "- 因此本表是**口径换算**，不是成本模型，也不是收益预测；任何一档都不构成「这套策略能赚多少」的判断。",
        "",
        "## 结论（只读，不改任何默认口径）",
        "",
        f"- 16 → 13.615bp：t {b['t_published']:.3f} → {rows[1]['t_stat']:.3f}，"
        f"n*(t=1.96) {n_or_dash(rows[1]['n_months_to_t196'])} 个月（≈{y_or_dash(rows[1]['n_months_to_t196'])}），"
        f"80% 把握口径 {n_or_dash(rows[1]['n_months_power80'])} 个月；量级没变，仍远超可等待范围。",
        f"- 16 → 27.2bp：μ {rows[2]['alpha_annual']:+.2%}/年、t {rows[2]['t_stat']:+.3f}，"
        "样本内超额归零以下——**同一份 17 个月数据，只换成本档就能翻转符号**。",
        f"- 成本打平点 {b['breakeven_bp']:.2f}bp/单位与 `alpha_power_2026.json` 的 25.8bp 一致"
        f"（毛利年化 {b['gross_annual']:.2%} ÷ 换手）；三档中 27.2 已在打平点之上。",
        "- 本报告**不改**任何下游默认成本（仍 16bp），也不改 `alpha_power` 的显著性结论；"
        "它只是把「成本假设动一下，t 和 n* 怎么挪」写成可核对的一张表。",
        "",
        "## 复现",
        "",
        "- `python research/cost_shift_significance.py`（读 `reports/alpha_power_2026.json`，写本文件）",
        "- 单测：`python -m pytest tests/test_cost_shift_significance.py -q`",
        "- 只读：不重跑回测、不改净值、不碰 `strategy/`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="成本假设三档平移后的 alpha 显著性")
    ap.add_argument("--alpha-json", default=str(ALPHA_JSON))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    args = ap.parse_args(argv)

    payload_in = json.loads(Path(args.alpha_json).read_text(encoding="utf-8"))
    payload = analyze(payload_in)
    if not payload["base"]["t_check_pass"]:
        print(f"WARN 零偏移 t 复现偏差 {payload['base']['t_diff']:.4f} > 0.005，"
              "源 json 或口径可能已变", flush=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")

    b = payload["base"]
    print(f"零偏移 t 复现：{b['t_recomputed']:.3f}（落盘 {b['t_published']:.3f}，"
          f"差 {b['t_diff']:.4f}）", flush=True)
    for r in payload["rows"]:
        n196 = f"{r['n_months_to_t196']:,}" if r["n_months_to_t196"] else "—"
        print(f"  {r['label']} {r['cost_bp']:.3f}bp：μ={r['mu_monthly']:+.2%}/月、"
              f"t={r['t_stat']:+.3f}、n*(1.96)={n196}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
