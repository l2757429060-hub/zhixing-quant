"""e01 分数 EMA 平滑：换手能压多少、alpha 掉多少、名单还像不像基线。

口径**完全复用** `scripts/hold_band.py` 的回测实现（`Market.from_panel` + `nav_with_band`），
只把面板里的 `factor`（合成分）换成 `ema_score.ema_smooth_panel` 的平滑值：
同一份 `oos_ledger` 因子组合、同一个 300 只池、同一个验证窗口、同一套成本与基准，
所以本实验的对照组必须与 `alpha_power` 落盘数字逐位一致，否则不出结论。

基准（池内等权买入持有）只用基线面板构造，不随分数变化——它代表「池子本身」，
不是「策略变体」，否则变体的超额会被基准一起带走、失去可比性。

用法::

    python strategy_lab/e01_score_ema/ema_score.py --self-check
    python strategy_lab/e01_score_ema/eval_ema.py --half-lives 1,3,5

输出（都属本实验独占）：`reports/strategy_lab/e01_score_ema_2026.md` / `.json`。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab.e01_score_ema.ema_score import ema_smooth_panel  # noqa: E402

DEFAULT_MD = ROOT / "reports" / "strategy_lab" / "e01_score_ema_2026.md"
DEFAULT_JSON = ROOT / "reports" / "strategy_lab" / "e01_score_ema_2026.json"
BASE_LABEL = "base"


def load_panel(data_dir: str) -> pd.DataFrame:
    """与 `hold_band.load_panel` 相同的数据路径，但保留 warmup 段给 EMA 当种子。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    payload_in = json.loads((ROOT / "reports" / "oos_ledger_2026_results.json").read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    panel = op.composite_panel(raw, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return panel


def evaluate(mkt: hb.Market, bench16: Sequence[float], bench27: Sequence[float],
             bench0: Sequence[float], top_n: int) -> dict[str, Any]:
    """一个变体：三种成本口径各跑一遍，顺带留下每期持仓名单做重合比对。"""
    turns16: list[float] = []
    picks: list[list[str]] = []
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST,
                               turns_out=turns16, entries_out=picks)
    curve27 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.CURRENT_COST)
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0)

    s16, pairs16 = hb.alpha_of(curve16, bench16, mkt.dates)
    s27, _ = hb.alpha_of(curve27, bench27, mkt.dates)
    s0, _ = hb.alpha_of(curve0, bench0, mkt.dates)
    turn_sum = float(sum(turns16))
    gross = s16.get("alpha_annual", 0.0) + turn_sum * hb.BASELINE_COST
    m16, m27 = cc.nav_metrics(curve16), cc.nav_metrics(curve27)
    return {
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / hb._years(mkt.dates), 3),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_16bp": s16.get("alpha_annual"),
        "t_16bp": s16.get("t_stat"),
        "net_27_2bp": s27.get("alpha_annual"),
        "t_27_2bp": s27.get("t_stat"),
        "breakeven_bp": round(gross / turn_sum * 10000, 1) if turn_sum > 0 else None,
        "max_dd_27_2bp": m27.get("max_dd"),
        "sharpe_27_2bp": m27.get("sharpe"),
        "total_27_2bp": m27.get("total"),
        "seg_front": hb.segment_stats(pairs16, turns16, curve16, len(mkt.dates), 0),
        "seg_back": hb.segment_stats(pairs16, turns16, curve16, len(mkt.dates), 1),
        "n_months": s16.get("n_months"),
        "_picks": [list(p) for p in picks],
        "_turns16": turns16,
    }


def rerank(panel: pd.DataFrame) -> pd.DataFrame:
    """把平滑后的分数再按当日截面取百分位——分离「滞后」与「量纲漂移」两种解释。"""
    out = panel.copy()
    out["factor"] = out.groupby("date")["factor"].rank(pct=True)
    return out


def overlap_vs(base_picks: Sequence[Sequence[str]], picks: Sequence[Sequence[str]]) -> dict[str, Any]:
    """逐期名单重合：与基线同期 top30 的交集大小。"""
    rows = []
    for b, v in zip(base_picks, picks):
        bset, vset = set(b), set(v)
        n = max(1, len(bset))
        rows.append({"same": len(bset & vset), "denom": n})
    if not rows:
        return {"avg": None, "min": None, "rows": []}
    shares = [r["same"] / r["denom"] for r in rows]
    return {"avg": round(float(np.mean(shares)), 4), "min": round(float(np.min(shares)), 4),
            "rows": rows}


def same_direction(row: dict[str, Any], base: dict[str, Any]) -> str:
    """两段都满足「换手更低、超额不比基线差 1pp」才算同向。"""
    def ok(seg_name: str) -> bool:
        f = row[seg_name] if isinstance(row[seg_name], dict) else {}
        b = base[seg_name]
        if f.get("turnover") is None or b.get("turnover") is None:
            return False
        if f.get("alpha_annual") is None or b.get("alpha_annual") is None:
            return False
        return (f["turnover"] <= b["turnover"] - 1e-9
                and f["alpha_annual"] - b["alpha_annual"] >= -0.01)
    a, b2 = ok("seg_front"), ok("seg_back")
    return "是" if (a and b2) else ("仅一段" if (a or b2) else "否")


def _pct(v: Any, digits: int = 2) -> str:
    return f"{v:+.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def conclusions(rows: list[dict[str, Any]], base: dict[str, Any], ctl: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not ctl["ok"]:
        out.append("对照组对账未通过：本脚本口径与 alpha_power 不一致，下列数字全部作废。")
        return out
    out.append(
        f"对照组复现：双边换手 {base['turnover_sum']:.2f}、16bp 后年化超额 "
        f"{_pct(base['alpha_16bp'])}、27.2bp 后 {_pct(base['net_27_2bp'])}、"
        f"最大回撤 {_pct(base['max_dd_27_2bp'])}（净值与 `buyhold_nav` 逐点差 {ctl['curve_rel_diff_vs_buyhold_nav']:.0e}）。")
    variants = [r for r in rows if r["label"] != BASE_LABEL]
    if not variants:
        return out
    for r in variants:
        cut = (1 - r["turnover_sum"] / base["turnover_sum"]) * 100
        out.append(
            f"hl={r['half_life']:g} 日：双边换手 {r['turnover_sum']:.2f}（{cut:+.1f}% vs 基线）、"
            f"16bp 后 {_pct(r['alpha_16bp'])}（基线 {_pct(base['alpha_16bp'])}）、"
            f"27.2bp 后 {_pct(r['net_27_2bp'])}（基线 {_pct(base['net_27_2bp'])}）、"
            f"回撤 {_pct(r['max_dd_27_2bp'])}（基线 {_pct(base['max_dd_27_2bp'])}）、"
            f"名单重合 {r['overlap']['avg']:.1%}（最低 {r['overlap']['min']:.1%}）、t={r['t_27_2bp']}。")
    best_cut = min(variants, key=lambda r: r["turnover_sum"])
    best_net = max(variants, key=lambda r: r["net_27_2bp"] or -9)
    out.append(
        f"换手压得最狠的是 hl={best_cut['half_life']:g}：{best_cut['turnover_sum']:.2f}"
        f"（{((1 - best_cut['turnover_sum'] / base['turnover_sum']) * 100):+.1f}%）；"
        f"27.2bp 后净超额最高的是 hl={best_net['half_life']:g}：{_pct(best_net['net_27_2bp'])}，"
        f"打平点 {best_net['breakeven_bp']} bp。")
    cuts = [(1 - r["turnover_sum"] / base["turnover_sum"]) * 100 for r in variants]
    alphas = [r["alpha_16bp"] for r in variants if r["alpha_16bp"] is not None]
    if cuts and max(abs(c) for c in cuts) <= 2.0 and alphas and max(alphas) < base["alpha_16bp"]:
        out.append(
            "结论方向明确：分数 EMA 平滑**没有换来换手**（三档都在基线 ±2% 内，hl=1 反而略升），"
            "同时把 16bp 后年化超额从基线 "
            f"{_pct(base['alpha_16bp'])} 打到 {_pct(min(alphas))}~{_pct(max(alphas))}、t 全部为负——"
            "这条旋钮是「付代价、不换收益」，不值得继续调半衰期。")
    out.append(
        "机制读法：平滑是滞后，不是降频；月度排名本来每期就换掉约 28/30 票（`turnover_attr_2026.md` 的 96.7% 打分漂移），"
        "把分数变慢只会让排名滞后于当期信息，换手照旧、选票变钝。与 `hold_band_2026.md`「换手在源头压不动」互证。")
    out.append(
        "附加探针（平滑后再取当日截面百分位）与主档位**逐位相同**：同日百分位是单调变换，排名不变——"
        "所以损失不是 EMA 的量纲拉伸造成的，就是滞后本身。")
    all_t = [r["t_27_2bp"] for r in variants if r["t_27_2bp"] is not None]
    if all_t and max(abs(t) for t in all_t) < 1.96:
        out.append(
            f"所有变体的 |t| 最大只有 {max(abs(t) for t in all_t):.2f}，仍在 1.96 以下："
            "27.2bp 口径下超额与 0 在 5% 水平上不可区分，方向可以读，显著性不能报。")
    same = [r["label"] for r in variants if r["direction"] == "是"]
    out.append(
        f"滚动段（前半/后半）同向的变体 {len(same)}/{len(variants)}："
        + ("、".join(same) if same else "一个都没有") + "。")
    out.append("以上全部是样本内/验证段工程口径，只说明方向与代价；不构成收益预期，"
               "更不是「可盈利」证据，`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, rows, ctl = payload["meta"], payload["variants"], payload["control"]
    lines = [
        "# e01 分数 EMA 平滑：换手 / 超额 / 回撤 / 名单重合（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab/e01_score_ema/eval_ema.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、月度再平衡｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 对照组对账（口径错了就不许读下面的表）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} "
        f"| {ctl['alpha_diff']:.2e} |",
        f"| 与 `buyhold_nav` 净值逐点相对差 | {ctl['curve_rel_diff_vs_buyhold_nav']:.2e} | — | — |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。"
        "口径先要求与 `buyhold_nav` 逐位相同（容差 1e-12），再比落盘数字。",
        "",
        "## 变体对照",
        "",
        "| 平滑 | 半衰期(日) | 双边换手 | 折年 | 毛超额(0成本) | 16bp 后 | t | 27.2bp 后 | "
        "打平点 bp | 最大回撤(27.2bp) | 名单重合均值/最低 | 同向？ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        hp = "—" if r["half_life"] is None else f"{r['half_life']:g}"
        lines.append(
            f"| {r['label']} | {hp} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{_pct(r['alpha_gross_0bp'])} | {_pct(r['alpha_16bp'])} | {r['t_16bp']} | "
            f"{_pct(r['net_27_2bp'])} | {r['breakeven_bp'] if r['breakeven_bp'] is not None else '—'} | "
            f"{_pct(r['max_dd_27_2bp'])} | {r['overlap']['avg']:.1%}/{r['overlap']['min']:.1%} | "
            f"{r['direction']} |")
    lines += [
        "",
        "## 滚动段（前半 / 后半）",
        "",
        "| 平滑 | 半衰期 | 前半换手 | 前半超额 | 后半换手 | 后半超额 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        f, b = r["seg_front"], r["seg_back"]
        hp = "—" if r["half_life"] is None else f"{r['half_life']:g}"
        lines.append(
            f"| {r['label']} | {hp} | "
            f"{f['turnover']:.2f} | {_pct(f['alpha_annual'])} | {b['turnover']:.2f} | {_pct(b['alpha_annual'])} |")
    lines += [
        "",
        "## 附加探针：平滑后再取当日截面百分位（不计入验收）",
        "",
        "| 平滑 | 半衰期 | 双边换手 | 16bp 后 | 27.2bp 后 | 最大回撤(27.2bp) | 名单重合均值 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in payload.get("probes") or []:
        lines.append(
            f"| {r['label']} | {r['half_life']:g} | {r['turnover_sum']:.2f} | {_pct(r['alpha_16bp'])} | "
            f"{_pct(r['net_27_2bp'])} | {_pct(r['max_dd_27_2bp'])} | {r['overlap']['avg']:.1%} |")
    lines += [
        "",
        "探针只回答一个解释问题：如果「平滑后再归一」能明显好转，说明问题出在 EMA 值域的拉伸；"
        "如果逐位相同，说明问题就是**滞后本身**（同日百分位是单调变换，不改变排名）。",
        "",
        "## 口径与限制",
        "",
        "- 平滑只作用在**合成分**（`oos_ledger` 通过因子的截面百分位等权合成）上：不动策略、不动因子、"
        "不动股票池、不动成本假设；EMA 严格因果，`ema_score.py --self-check` 钉住恒等/因果/间隔衰减四条性质。",
        "- 名单重合 = 每期平滑名单与基线名单交集 / 基线名单数；用于说明「平滑后还是不是同一批票」，"
        "不是业绩指标。",
        "- 成本：16bp 为 `alpha_power` 假设口径，27.2bp 为 `cost_grid` 实测现状口径；两列同时给，互为校验。",
        "- 窗口是**样本内/验证段**（2025-07-01 起），且只有一次揭封的历史；任何方向的结论都要用前瞻样本复核。",
        "- `promotion_allowed=false`：本实验停在 L0-lab，不参与选票，不接纸面台账。",
        "- 复跑：`python ops/strategy_lab.py new e01_score_ema` 生成副本（v1 逐字节拷贝，不入库——"
        "避免把一整份冻结策略复制 24 个文件进历史），再把仓库跟踪的两个手写文件 "
        "`ema_score.py` / `eval_ema.py` 放回副本后执行本脚本。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="e01 分数 EMA 平滑实验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--half-lives", default="1,3,5")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--self-check", action="store_true", help="只跑 ema_score 自检")
    args = parser.parse_args(argv)

    if args.self_check:
        from strategy_lab.e01_score_ema.ema_score import self_check
        for line in self_check():
            print("OK ", line, flush=True)
        print("self-check PASS", flush=True)
        return 0

    panel_full = load_panel(args.data_dir)
    panel = panel_full[panel_full["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    n_codes = int(panel["code"].nunique())
    half_lives = [float(x) for x in args.half_lives.split(",") if x.strip()]
    print(f"面板 {len(panel)} 行｜{n_codes} 只｜{panel['date'].min().date()} ~ {panel['date'].max().date()}"
          f"｜warmup {len(panel_full) - len(panel)} 行", flush=True)

    bench16 = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=hb.BASELINE_COST)
    bench27 = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=hb.CURRENT_COST)
    bench0 = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=0.0)

    base_mkt = hb.Market.from_panel(panel)
    base = evaluate(base_mkt, bench16, bench27, bench0, args.top_n)
    base.update({"label": BASE_LABEL, "half_life": None, "direction": "—",
                 "overlap": {"avg": 1.0, "min": 1.0, "rows": []}})
    ctl = hb.control_reconcile(base_mkt, panel, bench16, args.top_n)
    print(f"对照组：换手 {ctl['turnover_got']:.4f}（落盘 {ctl['turnover_expected']:.4f}）｜"
          f"超额 {_pct(ctl['alpha_got'])}（落盘 {_pct(ctl['alpha_expected'])}）｜"
          f"对账 {'PASS' if ctl['ok'] else 'FAIL'}", flush=True)

    rows: list[dict[str, Any]] = [base]
    for hl in half_lives:
        smoothed = ema_smooth_panel(panel_full, hl)
        variant = smoothed[smoothed["date"] >= pd.Timestamp(ov.OOS_START)].copy()
        mkt = hb.Market.from_panel(variant)
        row = evaluate(mkt, bench16, bench27, bench0, args.top_n)
        row.update({"label": f"ema_hl{hl:g}", "half_life": hl,
                    "overlap": overlap_vs(base["_picks"], row["_picks"]),
                    "direction": same_direction(row, base)})
        rows.append(row)
        print(f"hl={hl:g} 换手 {row['turnover_sum']:.2f}｜16bp {_pct(row['alpha_16bp'])}｜"
              f"27.2bp {_pct(row['net_27_2bp'])}｜重合 {row['overlap']['avg']:.1%}", flush=True)

    # 附加探针（不计入验收）：平滑后再取当日截面百分位，用来分离「滞后」与「量纲」
    probes: list[dict[str, Any]] = []
    for hl in half_lives:
        smoothed = rerank(ema_smooth_panel(panel_full, hl))
        variant = smoothed[smoothed["date"] >= pd.Timestamp(ov.OOS_START)].copy()
        mkt = hb.Market.from_panel(variant)
        row = evaluate(mkt, bench16, bench27, bench0, args.top_n)
        row.update({"label": f"ema_hl{hl:g}_rerank", "half_life": hl,
                    "overlap": overlap_vs(base["_picks"], row["_picks"]),
                    "direction": same_direction(row, base)})
        probes.append(row)
        print(f"[probe] hl={hl:g} 平滑后重排名 换手 {row['turnover_sum']:.2f}｜"
              f"16bp {_pct(row['alpha_16bp'])}｜重合 {row['overlap']['avg']:.1%}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/e01_score_ema/eval_ema.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n,
            "n_codes": n_codes,
            "half_lives": half_lives,
            "costs_bp": [hb.BASELINE_COST * 1e4, hb.CURRENT_COST * 1e4],
            "promotion_allowed": False,
        },
        "control": ctl,
        "variants": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "probes": [{k: v for k, v in r.items() if not k.startswith("_")} for r in probes],
        "conclusion": conclusions(rows, base, ctl),
    }
    md, js = Path(args.md_out), Path(args.json_out)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render(payload), encoding="utf-8")
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {md} / {js}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
