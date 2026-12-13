"""超额显著性的样本量 / 功效诊断（q-227）。

只回答一个问题：**按现在这点 alpha 和这点波动，要攒多少个月的独立记录，t 值才到 1.96？**
再顺手回答它的反面：**如果只看 6 个月（A 级证据窗口），最小能判出多大的 IR？**

输入只读 `reports/alpha_power_2026.json`（17 个月月度净超额序列，16bp 成本档）；
输出 `reports/power_analysis_2026.md`。不改任何台账、不改成本口径、不动 strategy/。

公式（月度序列、单样本 t）：
    t = mean / (sd / sqrt(n)) = IR_monthly * sqrt(n)
    n|t=1.96          = (1.96 / IR_monthly)^2
    n|80% power, 5%   = ((1.959964 + 0.841621) / IR_monthly)^2
    IR_monthly|n 个月  = 1.96 / sqrt(n)
    IR_annual         = IR_monthly * sqrt(12)

成本档换算：alpha_power 的月度超额是**已扣 16bp/单位**的净值，
换到 13.615bp 档相当于把少扣的部分加回去：
    Δmean_monthly = turnover_sum * (0.0016 - 0.0013615) / 12
波动不随成本档变（成本是确定性平移，不是随机项），所以 sd 原样沿用。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ALPHA_JSON = ROOT / "reports" / "alpha_power_2026.json"
OUT_MD = ROOT / "reports" / "power_analysis_2026.md"

Z_ALPHA = 1.959964          # 双侧 5%
Z_POWER = 0.841621          # 80% 把握
CURRENT_COST = 0.0016       # alpha_power 的现行单边成本 16bp/单位 Σ|Δw|
NEW_COST = 0.0013615        # q-190 归一口径 13.615bp/单位
WINDOW_MONTHS = 6           # A 级证据窗口（GOAL §1：最早期望 6 个月外推）
N_TRADING_DAYS = 250
PROMOTION_ALLOWED = False


def load_alpha(path: Path | str = ALPHA_JSON) -> dict[str, Any]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    months = [float(m["excess"]) for m in d["monthly"]]
    if len(months) < 2:
        raise ValueError("alpha_power 月度序列不足 2 条")
    return {"monthly": months, "payload": d}


def mean_sd(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var)


def t_stat(xs: list[float]) -> float:
    m, sd = mean_sd(xs)
    return m / (sd / math.sqrt(len(xs)))


def ir_monthly(mean_monthly: float, sd_monthly: float) -> float:
    return mean_monthly / sd_monthly if sd_monthly > 0 else float("inf")


def months_for_t(mean_monthly: float, sd_monthly: float,
                 t_target: float = Z_ALPHA) -> int:
    """t 值刚好到 t_target 所需的独立月份数（向上取整）。"""
    ir = ir_monthly(mean_monthly, sd_monthly)
    if ir <= 0:
        return 10 ** 6           # 方向不为正：多少个月都到不了
    return int(math.ceil((t_target / ir) ** 2))


def months_for_power(mean_monthly: float, sd_monthly: float,
                     z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> int:
    """双侧 5%、80% 把握下所需的独立月份数。"""
    ir = ir_monthly(mean_monthly, sd_monthly)
    if ir <= 0:
        return 10 ** 6
    return int(math.ceil(((z_alpha + z_power) / ir) ** 2))


def min_detectable_ir(months: int, t_target: float = Z_ALPHA) -> dict[str, float]:
    """n 个月窗口内、t 刚好到阈值时的最小 IR（月度与年化）。"""
    m_ir = t_target / math.sqrt(months)
    return {"monthly": m_ir, "annual": m_ir * math.sqrt(12)}


def cost_rows(months: list[float], turnover_sum: float) -> list[dict[str, Any]]:
    """16bp 与 13.615bp 两档：只平移月度均值，波不动。"""
    m, sd = mean_sd(months)
    rows = []
    for label, cost in (("16bp（alpha_power 现行档）", CURRENT_COST),
                        ("13.615bp（q-190 归一档）", NEW_COST)):
        delta = turnover_sum * (CURRENT_COST - cost) / 12
        mu = m + delta
        rows.append({
            "label": label,
            "cost_bp": round(cost * 1e4, 3),
            "mean_monthly": mu,
            "sd_monthly": sd,
            "delta_vs_16bp": delta,
            "ir_monthly": ir_monthly(mu, sd),
            "ir_annual": ir_monthly(mu, sd) * math.sqrt(12),
            "t_now": mu / (sd / math.sqrt(len(months))),
            "months_to_t196": months_for_t(mu, sd),
            "months_for_80pct_power": months_for_power(mu, sd),
        })
    return rows


def _rel(path: Path | str) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def run(path: Path | str = ALPHA_JSON, *,
        window_months: int = WINDOW_MONTHS) -> dict[str, Any]:
    data = load_alpha(path)
    xs = data["monthly"]
    payload = data["payload"]
    turnover_sum = float((payload.get("cost") or {}).get("turnover_sum") or 0.0)
    if turnover_sum <= 0:
        raise ValueError("alpha_power.cost.turnover_sum 缺失，无法换算成本档")
    m, sd = mean_sd(xs)
    current = cost_rows(xs, turnover_sum)[0]
    window = min_detectable_ir(window_months)
    return {
        "as_of": payload.get("meta", {}).get("run_at"),
        "source": _rel(path),
        "n_months": len(xs),
        "sample_mean_monthly": m,
        "sample_sd_monthly": sd,
        "sample_t": t_stat(xs),
        "turnover_sum_annual": turnover_sum,
        "rows": cost_rows(xs, turnover_sum),
        "window_months": window_months,
        "window_min_ir": window,
        "ir_gap_vs_now": (window["annual"] / current["ir_annual"]
                          if current["ir_annual"] > 0 else float("inf")),
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _pct(v: float, digits: int = 2) -> str:
    return f"{v:+.{digits}%}"


def render(result: dict[str, Any]) -> str:
    rows = result["rows"]
    cur, new = rows[0], rows[1]
    w = result["window_min_ir"]
    n = result["n_months"]
    lines = [
        "# 超额显著性的样本量与功效（q-227）",
        "",
        f"> 输入：`{result['source']}`（{n} 个月月度净超额，"
        f"样本内 mean {_pct(result['sample_mean_monthly'], 3)}/月、sd {result['sample_sd_monthly']:.4f}、"
        f"t={result['sample_t']:.3f}）。**这是样本内估计，不是未来收益预测。**",
        "",
        "## 一、结论（三条）",
        "",
        f"1. 按现状（16bp 档、IR 月度 {cur['ir_monthly']:.3f}），t 值到 1.96 要 **{cur['months_to_t196']} 个月**；"
        f"要到 80% 把握证伪/证实则要 **{cur['months_for_80pct_power']} 个月**。",
        f"2. 只在 {result['window_months']} 个月的 A 级窗口里判，最小可判 IR 是 **{w['monthly']:.3f}/月"
        f"（年化 {w['annual']:.2f}）**——是现状年化 IR {cur['ir_annual']:.2f} 的 "
        f"**{result['ir_gap_vs_now']:.1f} 倍**。也就是说：6 个月内按现状几乎不可能判出显著。",
        f"3. 成本从 16bp 降到 13.615bp 只把所需月份从 {cur['months_to_t196']} 压到 {new['months_to_t196']}"
        f"（省 {cur['months_to_t196'] - new['months_to_t196']} 个月），**量级还是几十年**；"
        "降成本改变不了「样本长度」这条约束。",
        "",
        "## 二、口径与公式（可复算）",
        "",
        "- 月度 t：`t = mean / (sd / sqrt(n))`，等价于 `IR_monthly * sqrt(n)`。",
        "- 只需显著：`n = (1.96 / IR_monthly)^2`；80% 把握：`n = ((1.96+0.8416) / IR_monthly)^2`。",
        f"- 成本档换算：月度均值平移 `Δ = 年化换手 Σ|Δw| × (16bp − 档位bp) / 12`"
        f"（年化换手 {result['turnover_sum_annual']:.4f}，来自 alpha_power.cost）；波动不随成本档变。",
        "- 年化 IR = 月度 IR × sqrt(12)；本月度序列是**已扣 16bp**的净超额。",
        "",
        "## 三、两档成本下的样本量",
        "",
        "| 成本档 | 月度净超额 | 月度 IR | 年化 IR | 现状 t | n（t→1.96） | n（80% 把握） |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | {_pct(r['mean_monthly'], 3)} | {r['ir_monthly']:.3f} | "
            f"{r['ir_annual']:.2f} | {r['t_now']:.3f} | {r['months_to_t196']} | "
            f"{r['months_for_80pct_power']} |")
    lines += [
        "",
        f"两档只差 Δ={new['delta_vs_16bp'] * 1e4:+.2f}bp/月（样本内同一段行情，仅成本平移），"
        "所以「13.6bp 更好」是真的，但不足以把结论从「判不出」变成「判得出」。",
        "",
        "> 与 `alpha_power_2026.md` 的 1396 差 1 个月：那边用落盘四舍五入后的 "
        "0.002725/0.036339 两个数，这里直接用 17 条月度序列算（mean 0.0027245、sd 0.0363393）。"
        "差 1 个月不影响任何量级判断。",
        "",
        f"## 四、{result['window_months']} 个月窗口能判出的最小 IR",
        "",
        "| 窗口 | t 阈值 | 最小月度 IR | 最小年化 IR | 现状年化 IR | 结论 |",
        "|---|---|---|---|---|---|",
        f"| {result['window_months']} 个月 | 1.96 | {w['monthly']:.3f} | {w['annual']:.2f} | "
        f"{cur['ir_annual']:.2f} | 现状只有 {result['ir_gap_vs_now']:.1f}× 的差距，6 个月内判不出显著 |",
        "",
        "反过来读：要在 6 个月内判出「显著为正」，年化 IR 至少要 2.7 量级——"
        "这不是靠多攒几周 paper 记录能补上的，只能靠提高区分度（IR）或改判据（绝对收益/回撤/机会成本）。",
        "",
        "## 五、不要误读",
        "",
        "- 表里的月度净超额、IR、t 全部来自 17 个月**样本内**序列，既不是 forward ledger 的实盘外推，"
        "也不是对 2026-12 之后的预测；`backfill=0` 的真实前瞻记录目前是 0 条。",
        "- 「需要 N 个月」是**独立月度样本**的算术结果；真实相邻月有自相关，等效独立样本只会更少、"
        "所需日历月只会更多，不会更少。",
        "- 若真实 alpha 为 0（现行 t=0.309 与 0 不可区分），任何样本量都判不出「显著为正」——"
        "n 公式的分母是估计出来的 IR，不是承诺。",
        f"- `promotion_allowed={str(result['promotion_allowed']).lower()}`：本条不构成任何绩效结论，不改策略、不改成本口径。",
        "",
        "## 六、复现",
        "",
        "- `python research/power_analysis.py`；单测 `tests/test_power_analysis.py`。",
        "- 只读 `reports/alpha_power_2026.json`，只写本报告；跑前跑后该 JSON 的 sha256 由单测对账。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="超额显著性的样本量/功效诊断（只读 alpha_power，写报告）")
    ap.add_argument("--alpha", default=str(ALPHA_JSON))
    ap.add_argument("--out", default=str(OUT_MD))
    ap.add_argument("--window", type=int, default=WINDOW_MONTHS, help="A 级窗口月数（默认 6）")
    args = ap.parse_args(argv)
    result = run(args.alpha, window_months=args.window)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(result), encoding="utf-8")
    print(f"WROTE {out}")
    for r in result["rows"]:
        print(f"{r['label']}: IR {r['ir_monthly']:.3f}/月，n(t→1.96)={r['months_to_t196']}，"
              f"n(80%)={r['months_for_80pct_power']}")
    print(f"{result['window_months']} 个月最小可判 IR：{result['window_min_ir']['monthly']:.3f}/月"
          f"（年化 {result['window_min_ir']['annual']:.2f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
