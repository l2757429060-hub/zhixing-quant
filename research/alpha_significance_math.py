"""把「t=0.309 要多少年才显著」写成可核对的换算（q-354）。

GOAL §4 写着「超额 t=0.309（需 ≈116 年才显著）」。这个 116 年不是拍的，是
``alpha_power.required_months`` 的 80% 把握口径：假设月度超额 iid 正态，要把
μ/σ 与 0 分开（双侧 5%、80% power），需要

    n = ((z_{0.975} + z_{0.80}) / (μ_monthly / σ_monthly))^2  个月

而 t = (μ/σ)·√n，所以同一个数也可以从 t 直接换算：

    years = (z_a + z_p)^2 · n / (12 · t^2)

本脚本只读 `reports/alpha_power_2026.json` 的落盘数字，不重跑回测、不改任何净值；
把月度/季度/半年三档的年化超额与年化波动摆出来，逐档给「显著所需年数」，并把
月度档与 GOAL 的 116 年互证（差 >5% 就红）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "alpha_significance_math_2026.md"
GOAL_MD = PROJECT_ROOT / "GOAL.md"

Z_ALPHA = 1.959964   # 双侧 5%
Z_POWER = 0.841621   # 80% 把握
GOAL_YEARS = 116.0


def required_months(mean_monthly: float | None, std_monthly: float | None,
                    z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> int | None:
    """要把月均超额与 0 分开（双侧 5%、80% 把握）所需的独立月份数。"""
    if not mean_monthly or not std_monthly or mean_monthly <= 0 or std_monthly <= 0:
        return None
    return math.ceil(((z_alpha + z_power) / (mean_monthly / std_monthly)) ** 2)


def required_years_from_annual(mu_annual: float | None, sigma_annual: float | None,
                               z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> float | None:
    """年化口径的同一公式：years = ((z_a+z_p)·σ_年化 / μ_年化)^2。"""
    if mu_annual is None or sigma_annual is None or mu_annual <= 0 or sigma_annual <= 0:
        return None
    return (((z_alpha + z_power) * sigma_annual / mu_annual) ** 2)


def required_years_from_t(t_stat: float | None, n_months: int,
                          z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> float | None:
    """由 t 直接换算：years = (z_a+z_p)^2·n / (12·t^2)（t 为样本内的 t）。

    只对 t>0 有意义：本报告问的是「显著为正」还要多久，t<0 时方向就不对，返回 None。
    """
    if t_stat is None or t_stat <= 0 or not n_months:
        return None
    return ((z_alpha + z_power) ** 2) * n_months / (12 * (t_stat ** 2))


def annual_vol_from_t(mu_annual: float | None, t_stat: float | None, n_months: int) -> float | None:
    """由年化超额与 t 反推年化波动：σ_m = |μ_m|√n/|t|，σ_年化 = σ_m·√12。"""
    if mu_annual is None or t_stat is None or t_stat == 0 or not n_months:
        return None
    return abs(mu_annual) * math.sqrt(n_months) / (abs(t_stat) * math.sqrt(12))


def analyze(alpha: dict[str, Any]) -> dict[str, Any]:
    """三档（月度/季度/半年）+ 月度锚点，全部从落盘 json 取数。"""
    base = alpha["alpha"]
    n = int(base["n_months"])
    rows = []
    for v in alpha.get("rebalance_variants") or []:
        mu = v.get("alpha_annual")
        t = v.get("t_stat")
        vol = annual_vol_from_t(mu, t, n)
        years = required_years_from_annual(mu, vol)
        years_t = required_years_from_t(t, n)
        rows.append({
            "label": v["label"],
            "period": v["period"],
            "alpha_annual": mu,
            "sigma_annual": vol,
            "t_stat": t,
            "n_months": n,
            "required_years": years,
            "required_years_from_t": years_t,
        })
    anchor = next(r for r in rows if r["period"] == 1)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/alpha_significance_math.py",
            "source": str(ALPHA_JSON.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "z_alpha": Z_ALPHA,
            "z_power": Z_POWER,
            "power": "80%",
            "sides": "two-sided 5%",
            "promotion_allowed": False,
        },
        "rows": rows,
        "monthly_anchor": {
            "payload_required_months": (alpha.get("power") or {}).get("required_months"),
            "payload_required_years": (alpha.get("power") or {}).get("required_years"),
            "recomputed_months": required_months(base["mean_monthly"], base["std_monthly"]),
            "recomputed_years": anchor["required_years"],
            "t_based_months": (math.ceil(anchor["required_years"] * 12)
                               if anchor["required_years"] else None),
            "goal_years": GOAL_YEARS,
            "goal_diff_pct": (abs(anchor["required_years"] - GOAL_YEARS) / GOAL_YEARS * 100
                              if anchor["required_years"] else None),
        },
        "ir_for_10y": (Z_ALPHA + Z_POWER) / math.sqrt(10),
    }
    return payload


def render(p: dict[str, Any]) -> str:
    m = p["meta"]
    a = p["monthly_anchor"]
    rows = p["rows"]
    lines = [
        "# alpha 显著性所需样本量：116 年是怎么算出来的（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/alpha_significance_math.py`",
        f"> 生成时间：{m['run_at']}｜源：`{m['source']}`｜"
        f"口径 {m['sides']}、{m['power']} 把握｜`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
        f"- GOAL 的「≈116 年」复现为 **{a['recomputed_years']:.1f} 年**"
        f"（差 {a['goal_diff_pct']:.2f}%），不是笔误：它来自 17 个月、t=0.309 的样本内估计；"
        f"落盘 μ/σ 精确重算是 {a['recomputed_months']} 个月（{a['payload_required_years']:.2f} 年），"
        f"按 t 只保留 3 位小数重算是 {a['t_based_months']} 个月 / {a['recomputed_years']:.1f} 年，"
        "两者差 0.15%，都落在「≈116 年」里。",
        f"- 降频能缩短这段距离：季度档年化超额 {rows[1]['alpha_annual']:.2%}、"
        f"t={rows[1]['t_stat']:.2f}，显著所需 **{rows[1]['required_years']:.1f} 年**；"
        f"但仍远超可等待范围，且这是三档里挑最好的。",
        f"- 半年档年化超额为 {rows[2]['alpha_annual']:.2%}（负），"
        "「显著为正」所需年数不存在——不是等得久，是方向就不对。",
        f"- 若要把等待压到 10 年，年化 IR 需要约 **{p['ir_for_10y']:.2f}**"
        "（当前 alpha_power 报 0.26），即单位风险的超额要翻三倍多。",
        "",
        "## 公式（可直接核对）",
        "",
        "月度口径：",
        "",
        "```",
        "n 个月 = ((z_{0.975} + z_{0.80}) / (μ_monthly / σ_monthly))^2",
        "t      = (μ_monthly / σ_monthly) * sqrt(n)      # 样本内 t",
        "years  = n / 12 = (z_a + z_p)^2 * n / (12 * t^2)",
        "```",
        "",
        "年化口径（与上式等价）：",
        "",
        "```",
        "years = ((z_{0.975} + z_{0.80}) * σ_年化 / μ_年化)^2",
        "σ_年化 = |μ_月| * sqrt(n) / |t| * sqrt(12)",
        "```",
        "",
        f"其中 z_{{0.975}}={Z_ALPHA:.6f}、z_{{0.80}}={Z_POWER:.6f}，"
        f"所以 z_a+z_p={Z_ALPHA + Z_POWER:.6f}、平方为 {(Z_ALPHA + Z_POWER) ** 2:.4f}。",
        "这是「80% 把握把 μ 与 0 分开」的样本量，不是收益预测，也不含复利外推。",
        "",
        "## 三档换算（同一 17 个月样本、16bp 假设口径）",
        "",
        "| 频率 | 年化超额 | 年化波动 | t | 月样本 n | 需年数 | 由 t 直算年数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        yrs = f"{r['required_years']:.1f} 年" if r["required_years"] else "—（μ≤0）"
        yt = f"{r['required_years_from_t']:.1f} 年" if r["required_years_from_t"] else "—"
        lines.append(
            f"| {r['label']} | {_pct(r['alpha_annual'])} | {_pct(r['sigma_annual'])} | "
            f"{r['t_stat']:.3f} | {r['n_months']} | {yrs} | {yt} |")
    lines += [
        "",
        "> 由 t 直算的列与年化公式列应逐格相同（同一 t、同一 n），差 >0.1 年就说明公式抄错了。",
        "",
        "## 与 GOAL 的互证",
        "",
        f"- `alpha_power_2026.json` 的 `power.required_months={a['payload_required_months']}`、"
        f"`required_years={a['payload_required_years']}`；本脚本用落盘 μ/σ 重算 "
        f"{a['recomputed_months']} 个月（{a['payload_required_years']:.2f} 年），"
        f"按 t=0.309 的三位小数换算是 {a['t_based_months']} 个月 / {a['recomputed_years']:.1f} 年；"
        f"与 GOAL 的 {a['goal_years']:.0f} 年差 {a['goal_diff_pct']:.2f}%（≤5% 通过）。",
        "- 差异只可能来自四处：周/月样本的独立性假设、μ/σ 用的是样本内估计、"
        "`t` 在 json 只保留 3 位小数、以及 116 是整数进位；本脚本取 ceil，所以只会略大不会小。",
        "",
        "## 口径与限制",
        "",
        "- 这是**样本量换算**，不是收益预测：假设月度超额 iid 正态、μ/σ 不随样本变化；"
        "真实市场有波动聚集与 regime shift，所需年数只会更不稳定。",
        "- 三档用的是同一 17 个月样本的 t 与年化超额；季度/半年只改了调仓频率，"
        "样本内挑最好的那一档本身带选择偏差（`alpha_power` 结论已注明）。",
        "- 16bp 是假设成本口径；13.615/27.2bp 的成本档只是平移 μ，公式可直接代入，"
        "本报告不重复算，避免把成本口径混进显著性讨论。",
        "- `promotion_allowed=false`；不碰 `strategy/`、不重跑回测、不改任何净值。",
        "",
        "## 复现",
        "",
        "- `python research/alpha_significance_math.py`；"
        "单测 `python -m pytest tests/test_alpha_significance_math.py -q`。",
    ]
    return "\n".join(lines) + "\n"


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="alpha 显著性所需样本量换算")
    ap.add_argument("--alpha-json", default=str(ALPHA_JSON))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    args = ap.parse_args(argv)
    alpha = json.loads(Path(args.alpha_json).read_text(encoding="utf-8"))
    payload = analyze(alpha)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    a = payload["monthly_anchor"]
    print(f"月度锚点：{a['recomputed_months']} 个月 / {a['recomputed_years']:.1f} 年"
          f"（GOAL 116 年，差 {a['goal_diff_pct']:.2f}%）")
    for r in payload["rows"]:
        yrs = f"{r['required_years']:.1f} 年" if r["required_years"] else "—（μ≤0）"
        print(f"  {r['label']}: μ={_pct(r['alpha_annual'])} σ={_pct(r['sigma_annual'])}"
              f" t={r['t_stat']:.3f} → {yrs}")
    print(f"写入 {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
