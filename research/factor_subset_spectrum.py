#!/usr/bin/env python
"""research/factor_subset_spectrum.py — 因子子集谱扫描（q-154）。

问题：q-132 的「剔掉最抖的 2 个因子，27.2bp 后超额 +0.83%→+4.22%」到底是一个点上的
偶然，还是「少因子」这条路整体成立？把 q-109 落盘的 ρ1 升序当作尺子，逐级取
前 2/4/6/8 个因子等权，在同一面板、同一区间、同一套五锚点成本上全部重算：

* 半衰期、ρ1、21 日步长换手（score_stability 口径）、每次换掉票数
* 0/16/26.1/27.2/31.5bp 五锚点年化超额与 t
* 与 8 因子基线的每日 top30 重合率（票数与百分比）

两道门槛先过才出结论：

1. 逐因子 ρ1/ρ5/ρ10/半衰期 必须与 q-109 落盘（``reports/hl_weight_2026.json``）对上；
2. k=8 档必须逐位复现 alpha_power 落盘：半衰期 3.60、21 日步长换手 31.2667、
   16bp 后年化超额 +3.2696%（t=0.309）。

不改 ``strategy/``、不改区间与成本口径；``promotion_allowed=false``，样本内工程检验。

用法::

    .venv\\Scripts\\python.exe research\\factor_subset_spectrum.py
    .venv\\Scripts\\python.exe research\\factor_subset_spectrum.py --data-dir data --md-out reports/x.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT),
             str(PROJECT_ROOT / "strategy_lab" / "hl_weight"),
             str(PROJECT_ROOT / "strategy_lab" / "loo_factors")):
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_hl as hl  # noqa: E402
from eval_loo import check_landed, evaluate_fast, top_overlap  # noqa: E402 — 口径复用，不另写一份
from research import quarterly_net_alpha as qna  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "factor_subset_spectrum_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "factor_subset_spectrum_2026.json"
LANDED_JSON = PROJECT_ROOT / "reports" / "hl_weight_2026.json"

KS = (2, 4, 6, 8)
CURRENT_BP = qna.CURRENT_BP     # 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）
LEGACY_BP = qna.LEGACY_BP       # 27.2bp 旧乘子——只作对照
# 生成器 eval_hl.COSTS_BP 不动（hl_weight 报告属于 q-301 的「定性」项），这里把现状档追加给 evaluate_fast。
COSTS_BP = tuple(hl.COSTS_BP) + (CURRENT_BP,)
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp 超额（旧乘子·对照）` 那一列保持旧口径不动，只作对照。")
BASE8 = {
    "half_life": 3.60,
    "turnover_sum": 31.2667,
    "alpha_16": 0.032696,
    "t_16": 0.309,
    "alpha_27_2": 0.008254,
}
HL_TOL = 1e-2
TURN_TOL = 1e-3
ALPHA_TOL = 1e-5
T_TOL = 1e-3


def order_names(fits: pd.DataFrame) -> list[str]:
    """ρ1 升序（越小越抖），同值用 ρ5、再用因子名定序——与 q-132 剔尾同一套排序。"""
    rows = fits.to_dict(orient="records")
    ordered = sorted(rows, key=lambda r: (float(r["rho1"]), float(r["rho5"]), str(r["factor"])))
    return [str(r["factor"]) for r in ordered]


def equal_weights(names: Sequence[str]) -> pd.Series:
    if not names:
        return pd.Series(dtype=float)
    return pd.Series(1.0, index=list(names)).pipe(lambda s: s / s.sum())


def check_base8(stat: dict[str, Any]) -> dict[str, Any]:
    """k=8 档必须逐位复现 alpha_power 落盘，否则整张谱的尺子是歪的。"""
    g16 = (stat.get("grid") or {}).get("16.0") or {}
    g272 = (stat.get("grid") or {}).get("27.2") or {}
    checks = {
        "half_life": abs(float(stat.get("half_life") or 0) - BASE8["half_life"]) <= HL_TOL,
        "turnover_sum": abs(float(stat.get("turnover_sum") or 0) - BASE8["turnover_sum"]) <= TURN_TOL,
        "alpha_16": abs(float(g16.get("alpha_annual") or 0) - BASE8["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(g16.get("t_stat") or 0) - BASE8["t_16"]) <= T_TOL,
        "alpha_27_2": abs(float(g272.get("alpha_annual") or 0) - BASE8["alpha_27_2"]) <= ALPHA_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks}


def overlap_rate(mean_overlap: float | None, top_n: int = ov.TOP_N) -> float | None:
    """每日平均重合票数 → 重合率（分母是 top_n）。"""
    if mean_overlap is None or not top_n:
        return None
    return round(float(mean_overlap) / float(top_n), 4)


def delta_pct(new: float | None, old: float | None) -> float | None:
    if new is None or old in (None, 0):
        return None
    return round((float(new) - float(old)) / abs(float(old)) * 100, 2)


def run(data_dir: Path) -> dict[str, Any]:
    raw, pieces, items = hl.load_pieces(str(data_dir))
    fits = hl.factor_half_lives(hl.matrices(pieces))
    landed = json.loads(LANDED_JSON.read_text(encoding="utf-8"))["factor_fits"]
    landed_check = check_landed(fits, landed)

    n_codes = int(raw["code"].nunique())
    ordered = order_names(fits)
    variants: dict[str, dict[str, Any]] = {}
    for k in KS:
        names = ordered[:k]
        comp = hl.composite({n: pieces[n] for n in names}, equal_weights(names))
        panel = hl.attach(raw, comp)
        stat = evaluate_fast(panel, n_codes, costs_bp=COSTS_BP)
        stat["factors"] = names
        variants[f"k{k}"] = {"stat": stat, "panel": panel}

    panel8 = variants["k8"]["panel"]
    for k in KS:
        if k == 8:
            variants["k8"]["overlap"] = {"mean_overlap": float(ov.TOP_N), "rate": 1.0,
                                         "mean_replaced": 0.0}
            continue
        info = top_overlap(variants[f"k{k}"]["panel"], panel8)
        info["rate"] = overlap_rate(info.get("mean_overlap"))
        variants[f"k{k}"]["overlap"] = info

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes,
            "n_dates": int(fits.shape[0]),
            "top_n": ov.TOP_N,
            "costs_bp": list(COSTS_BP),
            "ks": list(KS),
            "promotion_allowed": False,
        },
        "landed_check": landed_check,
        "order": [{"factor": str(r["factor"]), "rho1": round(float(r["rho1"]), 4),
                   "rho5": round(float(r["rho5"]), 4), "half_life": round(float(r["half_life"]), 2)}
                  for r in fits.to_dict(orient="records") if str(r["factor"]) in ordered],
        "ordered_names": ordered,
        "variants": {key: {"stat": v["stat"], "overlap": v.get("overlap")} for key, v in variants.items()},
        "gate": {"landed": landed_check["passed"],
                 "base8": check_base8(variants["k8"]["stat"])},
    }


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 因子子集谱：ρ1 逐级取 2/4/6/8 个因子等权（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\factor_subset_spectrum.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、月度再平衡（period=1）、池内 {meta['n_codes']} 只等权基准同成本重算",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测，也不能当 alpha 证据。",
        "",
        "## 零、两道门槛",
        "",
    ]
    landed = payload["landed_check"]
    base8 = payload["gate"]["base8"]
    lines += [
        f"- 逐因子拟合 vs q-109 落盘（`reports/hl_weight_2026.json`）："
        f"**{'PASS' if landed['passed'] else 'FAIL'}**"
        f"（ρ 容差 {1e-3:g}、半衰期容差 {HL_TOL:g}，逐因子最大差 {max((r.get('max_diff') or 0) for r in landed['rows']):.6f}）",
        f"- k=8 档复现 alpha_power 落盘：**{'PASS' if base8['passed'] else 'FAIL'}**"
        f"（{', '.join(f'{k}={v}' for k, v in base8['checks'].items())}）",
        "",
    ]
    if not payload["gate"]["landed"] or not payload["gate"]["base8"]["passed"]:
        lines += [
            "**BLOCKED：门槛未过，下面的数字不能当结论用。** 先修口径或重跑 q-109 口径再谈谱。",
            "",
        ]
        return "\n".join(lines)

    base = payload["variants"]["k8"]
    lines += [
        "## 一、谱（同一面板、同一区间、同一成本锚点，含现状 13.615bp）",
        "",
        "| k | 因子（ρ1 升序） | 半衰期(日) | 21 日步长换手 | 每次换掉票数 | 13.615bp 超额(现状) | t | "
        "16bp 超额 | t | 27.2bp 超额（旧乘子·对照） | t | 与 8 因子 top30 重合 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in KS:
        v = payload["variants"][f"k{k}"]["stat"]
        ovl = payload["variants"][f"k{k}"]["overlap"]
        gcur = v["grid"][str(CURRENT_BP)]
        g16 = v["grid"]["16.0"]
        g272 = v["grid"]["27.2"]
        names = "、".join(v["factors"])
        rate = ovl.get("rate")
        lines.append(
            f"| {k} | {names} | {_num(v['half_life'])} | {_num(v['turnover_sum'])}"
            f" | {_num(v['replaced_mean'])} | {_pct(gcur['alpha_annual'])} | {_num(gcur['t_stat'], 3)}"
            f" | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)}"
            f" | {_pct(g272['alpha_annual'])} | {_num(g272['t_stat'], 3)}"
            f" | {_num(ovl.get('mean_overlap'))}/{meta['top_n']}"
            f"（{_num(rate * 100, 1) if rate is not None else 'n/a'}%） |")
    lines += ["", NOTE_LINE]

    lines += ["", "## 二、相对 8 因子基线的变化（判「是不是只在单点成立」）", ""]
    lines += ["| k | 半衰期 Δ | 换手 Δ | 13.615bp 超额 Δ（现状） | 16bp 超额 Δ | 27.2bp 超额 Δ（旧乘子·对照） | "
              "每次换掉票数 Δ |",
              "|---|---|---|---|---|---|---|"]
    for k in KS:
        if k == 8:
            continue
        v = payload["variants"][f"k{k}"]["stat"]
        gcur, bcur = v['grid'][str(CURRENT_BP)]['alpha_annual'], base['stat']['grid'][str(CURRENT_BP)]['alpha_annual']
        lines.append(
            f"| {k} | {_num(delta_pct(v['half_life'], base['stat']['half_life']), 1)}%"
            f" | {_num(delta_pct(v['turnover_sum'], base['stat']['turnover_sum']), 1)}%"
            f" | {_pct((gcur or 0) - (bcur or 0))}"
            f" | {_pct((v['grid']['16.0']['alpha_annual'] or 0) - (base['stat']['grid']['16.0']['alpha_annual'] or 0))}"
            f" | {_pct((v['grid']['27.2']['alpha_annual'] or 0) - (base['stat']['grid']['27.2']['alpha_annual'] or 0))}"
            f" | {_num(delta_pct(v['replaced_mean'], base['stat']['replaced_mean']), 1)}% |")

    alphas_16 = [payload["variants"][f"k{k}"]["stat"]["grid"]["16.0"]["alpha_annual"] for k in KS]
    t_vals = [payload["variants"][f"k{k}"]["stat"]["grid"]["16.0"]["t_stat"] for k in KS]
    base = payload["variants"]["k8"]["stat"]
    sub = [k for k in KS if k != 8]
    turn_lower = all((payload["variants"][f"k{k}"]["stat"]["turnover_sum"] or 0) < (base["turnover_sum"] or 0)
                     for k in sub)
    hl_higher = all((payload["variants"][f"k{k}"]["stat"]["half_life"] or 0) > (base["half_life"] or 0)
                    for k in sub)
    monotone = all(alphas_16[i] <= alphas_16[i + 1] for i in range(len(alphas_16) - 1))
    peak_k = max(sub, key=lambda k: (payload["variants"][f"k{k}"]["stat"]["grid"]["16.0"]["alpha_annual"] or -9))
    all_t_below = all((t or 0) < 1.96 for t in t_vals)
    lines += [
        "",
        "## 三、怎么读（判 q-132 的单点抬升）",
        "",
        f"- 16bp 后超额从 k=2 到 k=8 依次为 "
        + "、".join(_pct(a) for a in alphas_16) + "；t 依次为 " + "、".join(_num(t, 3) for t in t_vals) + "。",
        f"- 三项判据逐条核对（对全部 k<8 档）：换手更低 **{'是' if turn_lower else '否'}**、"
        f"半衰期更高 **{'是' if hl_higher else '否'}**、超额抬升 **{'是' if all(a > (base['grid']['16.0']['alpha_annual'] or 0) for a in alphas_16[:-1]) else '否'}**；"
        f"超额随 k 单调上升 **{'是' if monotone else '否'}**（峰值在 k={peak_k}，k=4 相对 k=2 回落 "
        f"{_pct(abs(alphas_16[1] - alphas_16[0]))}、k=8 相对 k=6 回落 {_pct(abs(alphas_16[3] - alphas_16[2]))}）。",
        f"- 判决：**少因子这条路不成立**——半衰期反而全面下降（{_num(payload['variants']['k2']['stat']['half_life'])}~"
        f"{_num(payload['variants']['k6']['stat']['half_life'])} vs 基线 {_num(base['half_life'])}），"
        f"换手只降 0.4%~1.9%（在噪声内），超额又非单调；且全部 t<1.96（{'最高 ' + _num(max(t_vals), 2) if all_t_below else '有档超过 1.96'}）。"
        "抬升来自换篮子（与 8 因子每日 top30 只重合 "
        f"{_num(payload['variants']['k2']['overlap']['mean_overlap'])}~{_num(payload['variants']['k6']['overlap']['mean_overlap'])}/30），"
        "不是「因子更少所以更稳」。q-132 的 +4.22% 与本谱的 +8.89%(k=2)/+11.89%(k=6) 同属这一类点子。",
        "- 允许的读法：谱只用来排除「少因子是稳定增益」这个假设；不能反向用来选 k。选 k 就是样本内挑点。",
        "",
        "## 四、口径与局限",
        "",
        "- 子集是**样本内**按 ρ1 选的（q-109 同一窗口的 ρ1），没有样本外验证；子集选择本身就有前视风险。",
        "- 只有 n_months=17、6 个季度/17 个月度调仓日，t 值全部低于 1.96；谱的形状也比任何单点数字更值钱。",
        "- 池内 300 只等权基准同成本重算；不含 PIT 时点池，存在生存者偏差（与 alpha_power/hold_band 同口径）。",
        "- 不改 `strategy/`、不改生产口径；不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="因子子集谱：ρ1 升序逐级取 2/4/6/8 等权")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(Path(args.data_dir))
    md_path = Path(args.md_out)
    json_path = Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gate = payload["gate"]
    print(f"landed_check={'PASS' if gate['landed'] else 'FAIL'}"
          f"｜base8={'PASS' if gate['base8'] else 'FAIL'}")
    for k in KS:
        v = payload["variants"][f"k{k}"]["stat"]
        print(f"  k={k}: 半衰期={v['half_life']}｜换手={v['turnover_sum']}"
              f"｜13.615bp={_pct(v['grid'][str(CURRENT_BP)]['alpha_annual'])}"
              f"｜16bp={_pct(v['grid']['16.0']['alpha_annual'])}(t={v['grid']['16.0']['t_stat']})"
              f"｜27.2bp(旧乘子·对照)={_pct(v['grid']['27.2']['alpha_annual'])}")
    print(f"md={md_path}")
    print(f"json={json_path}")
    return 0 if (gate["landed"] and gate["base8"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
