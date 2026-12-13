"""research/quarter_phase_bootstrap.py — 季度三相位差的配对 bootstrap（q-348）

问题：q-312 把季度调仓日整体挪一个月，三条相位的 16bp 净超额是 −6.57% / +5.73% / −0.80%。
差距 12.3pp 看着大，但 17 个月里每条路径只换仓 5–6 次。q-312 只做了「相对基期」的 1000 次
重采样，**没有做三条相位两两之间的差**，也没有给配对 t。本脚本补齐这两块：

1. 三条相位（offset −1 / 0 / +1）两两做配对 block bootstrap（2000 次、块长 3、固定种子）；
2. 给 95% CI 与配对 t；任一 CI 跨 0，报告首行必须写「相位差不可区分」；
3. 换仓次数（7/7、6/6、7/7）与换手一并列出，提醒「少换一次仓」本身就是差异来源。

口径与 q-312 完全同一路径（`hold_band.nav_with_band(period_offset=...)`，成本 16bp / 13.615bp），
对照组要求 offset=0 的 16bp 净超额与换手逐位复现 `alpha_power_2026.json` 的季度档，
对不上则整份报告作废。样本内、非前瞻；promotion_allowed=false。

    python research/quarter_phase_bootstrap.py            # 跑一遍并打印
    python research/quarter_phase_bootstrap.py --md-out reports/quarter_phase_bootstrap_2026.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import bootstrap_diff as bd  # noqa: E402
from research import quarterly_anchor_offset as qao  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402,F401 —— 保留同一导入面，便于对照复核
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarter_phase_bootstrap_2026.md"

OFFSETS = (-1, 0, 1)
BASELINE_OFFSET = 0
COSTS_BP = (16.0, 13.615)
N_BOOT = 2000            # 工单要求 ≥2000；q-312 的 1000 次只用来说明「相差 1000 次有没有变」
PRIMARY_BLOCK = 3
SEED = 20261207
ALPHA_TOL = 1e-6
TURN_TOL = 5e-4


def _pct(v: Any, digits: int = 2) -> str:
    return "?" if v is None else f"{float(v) * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    return "?" if v is None else f"{float(v) * 100:+.{digits}f}pp"


def _num(v: Any, digits: int = 2) -> str:
    return "?" if v is None else f"{float(v):.{digits}f}"


# ── 纯函数：两两配对差 ────────────────────────────────────────────────────


def diff_row(a_pairs: Sequence[tuple[str, float]], b_pairs: Sequence[tuple[str, float]],
             cost_bp: float, n_boot: int = N_BOOT, block: int = PRIMARY_BLOCK,
             seed: int = SEED) -> dict[str, Any]:
    """a − b 的逐月配对差：点估计、95% CI、配对 t、是否跨 0。

    `a_pairs` / `b_pairs` 是 (月份标签, 逐月超额) 的有序序列；标签不一致直接抛错（不静默截断）。
    """
    months, a_vals, b_vals = bd.align_excess(a_pairs, b_pairs)
    boot = bd.paired_block_bootstrap(a_vals, b_vals, n_boot=n_boot, block=block, seed=seed)
    stats = bd.paired_stats(a_vals, b_vals)
    crosses = bool(boot["ci_low"] <= 0 <= boot["ci_high"])
    return {"months": months, "cost_bp": float(cost_bp), "boot": boot, "stats": stats,
            "crosses_zero": crosses}


def indistinguishable(rows: Sequence[dict[str, Any]]) -> bool:
    """只要有一组两两差的 CI 跨 0，就不能说相位之间有可区分的差异。"""
    return any(bool(r.get("crosses_zero")) for r in rows)


def first_line(rows: Sequence[dict[str, Any]]) -> str:
    """报告首行：判决只说「可区分 / 不可区分」，不给排名。"""
    n = len(rows)
    n_cross = sum(1 for r in rows if r.get("crosses_zero"))
    if n_cross:
        return f"> **结论：相位差不可区分**——{n} 组两两差里 {n_cross} 组 95% CI 跨 0，样本不足以排序。"
    return f"> **结论：相位差可区分**——{n} 组两两差 95% CI 全部不跨 0（仍属样本内，不是晋升依据）。"


# ── 主流程 ───────────────────────────────────────────────────────────────


def build_phase(data_dir: str = "data", top_n: int | None = None) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}
    rows = {off: qao.anchor_row(mkt, bench, top_n, off, SEED, N_BOOT) for off in OFFSETS}
    base = rows[BASELINE_OFFSET]
    control_ref = qao._load_alpha_power_quarterly()
    got_alpha = base["by_cost"][str(16.0)].get("alpha_annual")
    control = {
        "alpha_got": got_alpha,
        "alpha_expected": control_ref.get("alpha_annual"),
        "turnover_got": base["turnover_sum"],
        "turnover_expected": control_ref.get("turnover_sum"),
        "ok": bool(got_alpha is not None
                   and abs(float(got_alpha) - float(control_ref["alpha_annual"])) < ALPHA_TOL
                   and abs(float(base["turnover_sum"]) - float(control_ref["turnover_sum"])) < TURN_TOL),
    }
    return {"rows": rows, "control": control, "top_n": top_n, "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)]}


def analyze(built: dict[str, Any]) -> dict[str, Any]:
    rows = built["rows"]
    pair_rows: list[dict[str, Any]] = []
    for i, a in enumerate(OFFSETS):
        for b in OFFSETS[i + 1:]:
            for cost in COSTS_BP:
                d = diff_row(rows[a]["_pairs"][str(cost)], rows[b]["_pairs"][str(cost)], cost)
                d.update({"a": a, "b": b})
                pair_rows.append(d)
    phases = [{
        "offset": off,
        "months": rows[off]["months"],
        "turnover_sum": rows[off]["turnover_sum"],
        "traded": rows[off]["rebalance_traded"],
        "scheduled": rows[off]["rebalance_scheduled"],
        "by_cost": rows[off]["by_cost"],
    } for off in OFFSETS]
    return {"control": built["control"], "phases": phases, "pairs": pair_rows,
            "meta": {"top_n": built["top_n"], "n_codes": built["n_codes"],
                     "window": built["window"], "n_boot": N_BOOT, "block": PRIMARY_BLOCK,
                     "seed": SEED, "costs_bp": list(COSTS_BP),
                     "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                     "promotion_allowed": False}}


def render(payload: dict[str, Any]) -> str:
    pairs = payload["pairs"]
    phases = payload["phases"]
    meta = payload["meta"]
    ctl = payload["control"]
    L: list[str] = []
    L.append("# 季度三相位差的配对 bootstrap（q-348）")
    L.append("")
    L.append(first_line(pairs))
    L.append("")
    L.append("> 自动生成，勿手改。重跑：`python research/quarter_phase_bootstrap.py`")
    L.append(f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
             f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准")
    L.append(f"> 配对 block bootstrap {meta['n_boot']} 次、块长 {meta['block']}、种子 {meta['seed']}；"
             "统计量 =（相位 A 年化均值 − 相位 B 年化均值），年化 = 月均 ×12。")
    L.append("> 成本单位 bp / 单位 Σ|Δw|：16bp 旧假设、13.615bp 现状（= 27.2bp/轮买卖）。")
    L.append("> **样本内、非前瞻**；`promotion_allowed=false`。")
    L.append("")
    L.append("## 对照组对账（相位 0 必须与 alpha_power 季度档逐位一致）")
    L.append("")
    L.append("| 项目 | 本脚本（offset=0） | `alpha_power_2026.json` period=3 | 判定 |")
    L.append("|---|---|---|---|")
    L.append(f"| 16bp 净超额 | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} | "
             f"{'通过' if ctl['ok'] else '**未通过**'} |")
    L.append(f"| 双边换手 Σ\\|Δw\\| | {_num(ctl['turnover_got'], 4)} | "
             f"{_num(ctl['turnover_expected'], 4)} | 差 {abs(float(ctl['turnover_got']) - float(ctl['turnover_expected'])):.6f} |")
    L.append("")
    if not ctl["ok"]:
        L.append("**对照组未通过：下面的两两差全部作废。**")
        return "\n".join(L) + "\n"
    L.append("## 三条相位的主表")
    L.append("")
    L.append("| 相位 | 换仓月（验证段内） | 双边换手 | 16bp 净超额 | t | 13.615bp 净超额 | 实际换仓/应调仓 |")
    L.append("|---|---|---|---|---|---|---|")
    for p in phases:
        b16 = p["by_cost"]["16.0"]
        bc = p["by_cost"]["13.615"]
        L.append(f"| {qao.OFFSET_LABELS[p['offset']]}（{p['offset']:+d}） | {'、'.join(p['months'])} | "
                 f"{_num(p['turnover_sum'])} | {_pct(b16.get('alpha_annual'))} | {_num(b16.get('t_stat'))} | "
                 f"{_pct(bc.get('alpha_annual'))} | {p['traded']}/{p['scheduled']} |")
    L.append("")
    L.append("## 两两配对差（A − B）")
    L.append("")
    L.append("| 相位对 | 成本档 | 点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t | 判读 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in pairs:
        boot = r["boot"]
        width = boot["ci_high"] - boot["ci_low"]
        verdict = "跨 0（不可区分）" if r["crosses_zero"] else "不跨 0（样本内可区分）"
        L.append(f"| {r['a']:+d} − {r['b']:+d} | {r['cost_bp']:g}bp | {_pp(boot['diff_annual'])} | "
                 f"[{_pp(boot['ci_low'])}, {_pp(boot['ci_high'])}] | {width * 100:.1f}% | "
                 f"{boot['p_diff_positive']:.2f} | {_num(r['stats']['t_stat'])} | {verdict} |")
    L.append("")
    n_cross = sum(1 for r in pairs if r["crosses_zero"])
    L.append(f"- {len(pairs)} 组两两差里 {n_cross} 组 CI 跨 0；"
             + ("任何『某条相位更优』的说法都缺样本支撑。" if n_cross else "但区间不跨 0 也不等于可实盘——样本仍是样本内。"))
    L.append("- 配对 t 是朴素 t（差值月均 / 标准误），只作辅助读数；判决看 CI。")
    L.append("- 三条相位共用同一批股票与同一套打分，成本口径（16bp / 13.615bp）不变；"
             "差异同时受『换仓次数 5–6 次』与『17 个月样本』支配。")
    L.append("")
    L.append("## 口径与局限")
    L.append("")
    L.append("- 与 q-312 同一路径：`period_offset` 只把调仓相位整体挪一个月，选票/缓冲带/成本/基准一个字没改；"
             "对照组 offset=0 与 `alpha_power` 季度档逐位一致。")
    L.append("- 块长只取 3：17 期样本上块长 1/3/6 的区间宽度差异已在 q-312 表里给过，"
             "本脚本只固定主结果块长，不再重复敏感性。")
    L.append("- 验证段样本内、当前股票池（无 PIT），存在生存者偏差；不是收益预测。")
    L.append("- `promotion_allowed=false`，不得作为晋升或实盘依据。")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="季度三相位差的配对 bootstrap")
    ap_.add_argument("--data-dir", default="data")
    ap_.add_argument("--top-n", type=int, default=None)
    ap_.add_argument("--md-out", default="")
    ap_.add_argument("--json-out", default="")
    args = ap_.parse_args(argv)

    built = build_phase(args.data_dir, args.top_n)
    payload = analyze(built)
    text = render(payload)
    if args.md_out:
        Path(args.md_out).write_text(text, encoding="utf-8")
        print(f"WROTE {args.md_out}")
    else:
        print(text)
    if args.json_out:
        slim = {"meta": payload["meta"], "control": payload["control"], "phases": payload["phases"],
                "pairs": [{k: v for k, v in r.items() if k != "months"} for r in payload["pairs"]]}
        Path(args.json_out).write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"WROTE {args.json_out}")
    return 0 if payload["control"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
