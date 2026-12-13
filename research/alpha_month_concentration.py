"""月度超额集中度（q-272）：17 个月的正超额是不是靠少数几个月份扛起来的。

问题：参照窗 2025-07~2026-12 的 17 个月里，月度超额均值 +0.27%、年化 +3.27%，
但胜率只有 47.1%、最好一个月 +9.25%、最差一个月 -4.48%。均值接近 0 的分布里，
"年化为正"完全可能是 3 个月顶出来的。本脚本只回答一件事：
**把这 3 个月拿掉，剩下的 14 个月还剩下多少超额、t 还立不立得住。**

口径（与 `alpha_power_2026` 逐位对齐，不另算一套）：
- 序列来源 = `reports/alpha_power_2026.json` 的 `monthly` 段（月度超额，已是 16bp 扣费后的净额）；
- 统计量 = `scripts.alpha_power.alpha_stats`（同一函数，同一公式：t = mean/(sd/√n)）；
- 读入后先做锚点对账（n/mean/annual/t/hit_rate），任一漂移即 raise，不静默出报告；
  `--recompute` 会按 `alpha_power` 的原始管线重算整条序列，再与落盘 JSON 逐位比对，
  用来证明落盘数字不是手抄的。

只读既有结果与本地行情；不改 strategy/、不改因子池、不改成本口径、不改判据。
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402

SOURCE_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
OUT_MD = PROJECT_ROOT / "reports" / "alpha_month_concentration_2026.md"

#: 落盘 JSON 的 alpha 段（2026-12-06 15:34 生成），任何一格漂移都不出报告
ANCHORS = {
    "n_months": 17,
    "mean_monthly": 0.002725,
    "alpha_annual": 0.032696,
    "t_stat": 0.309,
    "hit_rate": 0.4706,
    "turnover_sum": 33.4192,
}
ANCHOR_TOL = {
    "n_months": 0.0,
    "mean_monthly": 1e-6,
    "alpha_annual": 2e-5,
    "t_stat": 2e-3,
    "hit_rate": 5e-4,
    "turnover_sum": 5e-4,
}
PROMOTION_ALLOWED = False


def load_series(path: Path = SOURCE_JSON) -> list[tuple[str, float]]:
    """读出参照窗的月度超额序列（月份按自然顺序）。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("monthly") or []
    if not rows:
        raise ValueError(f"{path} 里没有 monthly 段")
    return [(str(r["month"]), float(r["excess"])) for r in rows]


def check_anchors(payload: dict[str, Any], tol: dict[str, float] = ANCHOR_TOL) -> None:
    """序列 → 统计量 → 与落盘锚点逐位对账；对不上就 raise，不静默。"""
    got = {
        "n_months": payload["n_months"],
        "mean_monthly": payload["mean_monthly"],
        "alpha_annual": payload["alpha_annual"],
        "t_stat": payload["t_stat"],
        "hit_rate": payload["hit_rate"],
        "turnover_sum": payload["turnover_sum"],
    }
    drift = []
    for key, ref in ANCHORS.items():
        if abs(float(got[key]) - float(ref)) > float(tol[key]):
            drift.append(f"{key}={got[key]}（应 {ref}）")
    if drift:
        raise AssertionError("锚点漂移：" + "；".join(drift))


def concentration(rows: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """正/负月数、正负合计、最好 k 个月的份额、中位数、覆盖曲线。"""
    if not rows:
        raise ValueError("序列为空")
    vals = [v for _, v in rows]
    pos = [(m, v) for m, v in rows if v > 0]
    neg = [(m, v) for m, v in rows if v < 0]
    pos_sum = sum(v for _, v in pos)
    neg_sum = sum(v for _, v in neg)
    net_sum = sum(vals)
    ranked = sorted(rows, key=lambda kv: kv[1], reverse=True)
    topk = {}
    for k in (1, 2, 3, 5):
        s = sum(v for _, v in ranked[:k])
        topk[k] = {
            "months": [m for m, _ in ranked[:k]],
            "sum": round(s, 6),
            "share_of_net": round(s / net_sum, 4) if net_sum else None,
            "share_of_positive": round(s / pos_sum, 4) if pos_sum else None,
        }
    # 覆盖曲线：从大到小累计，回答「几个就解释掉一半 / 八成净值」
    cover = {"50": None, "80": None}
    if net_sum > 0:
        cum = 0.0
        for i, (_, v) in enumerate(ranked, start=1):
            cum += v
            for line in ("80", "50"):
                if cover[line] is None and cum >= net_sum * float(line) / 100.0:
                    cover[line] = i
    med = sorted(vals)[len(vals) // 2] if len(vals) % 2 else (
        (sorted(vals)[len(vals) // 2 - 1] + sorted(vals)[len(vals) // 2]) / 2.0)
    return {
        "n": len(vals),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "n_zero": len(vals) - len(pos) - len(neg),
        "pos_sum": round(pos_sum, 6),
        "neg_sum": round(neg_sum, 6),
        "net_sum": round(net_sum, 6),
        "median_monthly": round(med, 6),
        "top": topk,
        "cover": cover,
        "best": ranked[0],
        "worst": ranked[-1],
    }


def drop_best(rows: Sequence[tuple[str, float]], k: int) -> dict[str, Any]:
    """剔除最好的 k 个月后，用同一套 alpha_stats 重算。"""
    if k <= 0:
        keep = list(rows)
    else:
        ranked = sorted(rows, key=lambda kv: kv[1], reverse=True)
        drop = {m for m, _ in ranked[:k]}
        keep = [(m, v) for m, v in rows if m not in drop]
    stats = ap.alpha_stats(keep)
    stats["dropped"] = [m for m, _ in sorted(rows, key=lambda kv: kv[1], reverse=True)[:k]]
    stats["net_sum"] = round(sum(v for _, v in keep), 6)
    return stats


def recompute_series() -> list[tuple[str, float]]:
    """按 `alpha_power` 的原始管线重算月度超额（仅供 --recompute 对账）。"""
    from scripts import combo_cohort as cc  # noqa: E402
    from scripts import oos_portfolio as op  # noqa: E402
    from scripts import oos_validate as ov  # noqa: E402
    import pandas as pd  # noqa: E402

    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        raise ValueError("没有通过 OOS 的因子，无法重算")
    codes = ov.load_universe(ov.UNIVERSE_N, "data")
    raw = ov.load_raw_panel(codes, "data")
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    close = panel.dropna(subset=["factor", "close"]).copy()
    close["date"] = pd.to_datetime(close["date"]).dt.normalize()
    pivot = close.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    dates = list(pivot.where(pivot > 0).sort_index().index)
    n_codes = int(panel["code"].nunique())
    curve_combo = cc.buyhold_nav(panel, top_n=ov.TOP_N, mode="buyhold", turns_out=[])
    curve_bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold")
    return ap.excess(ap.monthly_returns(dates, curve_combo),
                     ap.monthly_returns(dates, curve_bench))


def series_stats(rows: Sequence[tuple[str, float]], turnover_sum: float) -> dict[str, Any]:
    stats = ap.alpha_stats(rows)
    be = ap.breakeven_unit_cost(stats.get("alpha_annual"), turnover_sum, current_cost=0.0016)
    stats["turnover_sum"] = round(turnover_sum, 4)
    stats["breakeven_bp"] = round(be * 10000.0, 1) if be else None
    return stats


def _pct(v: Any, digits: int = 2, sign: bool = True) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}" if sign else f"{v:.{digits}%}"
    return "—"


def _share(v: Any) -> str:
    return f"{v:.1%}" if isinstance(v, (int, float)) else "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    c = payload["concentration"]
    base = payload["base"]
    trims = payload["trim"]
    rows = payload["rows"]
    top3 = c["top"][3]
    cover_note = ("（曲线在本窗退化：最好的单月已是净额的 "
                  f"{c['top'][1]['share_of_net']:.2f} 倍，50%/80% 都在第 1 个月就越过）"
                  if c["cover"]["50"] == 1 else "")
    lines = [
        "# 月度超额集中度：17 个月的正超额是不是靠少数月份",
        "",
        f"> 自动生成，勿手改。重跑：`python research/alpha_month_concentration.py`",
        f"> 生成时间：{meta['run_at']}｜{meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、月度调仓、16bp 单边成本｜序列源 `{meta['source']}`",
        "> 样本内拆解；`promotion_allowed=false`，不是收益预测，不碰 `strategy/`。",
        "",
        "## 一句话",
        "",
        f"- 17 个月里 **{c['n_pos']} 正 {c['n_neg']} 负**，净超额合计 {_pct(c['net_sum'])}"
        f"（月均 {_pct(base['mean_monthly'])}，年化 {_pct(base['alpha_annual'])}，t={base['t_stat']}）。",
        f"- 最好的 3 个月（{'、'.join(top3['months'])}）合计 {_pct(top3['sum'])}，"
        f"是净超额合计的 **{top3['share_of_net']:.2f} 倍**，占全部正超额的 {_share(top3['share_of_positive'])}；"
        f"中位月 {_pct(c['median_monthly'])}（×12 = {_pct(c['median_monthly'] * 12)}/年）。",
        f"- 剔除最好 1 / 2 / 3 个月后，年化净超额变成 "
        f"{_pct(trims[1]['alpha_annual'])} / {_pct(trims[2]['alpha_annual'])} / {_pct(trims[3]['alpha_annual'])}"
        f"（t = {trims[1]['t_stat']} / {trims[2]['t_stat']} / {trims[3]['t_stat']}）。",
        f"- **判读**：alpha 不是「每月稳定赚一点」，而是「多数月份小亏、靠少数月份翻身」——"
        f"中位月是负的，均值全靠右尾撑。这解释了 t=0.309 与「要 {payload['power']['required_months']} 个月」："
        f"分布右偏、方差被两端撑大，均值再正也压不住噪声。",
    ]
    if trims[3]["alpha_annual"] is not None and trims[3]["alpha_annual"] <= 0:
        lines.append(
            "- 换句话说：**净超额的正号完全取决于那几个大月是否发生**"
            f"（拿掉最好的 3 个月后是 {_pct(trims[3]['alpha_annual'])}/年）；"
            "这不是「稳赚小钱」，而是「押对行情段」。"
            "同一含义落到证据链上：月度频率才可能看到这个量级，5 日/20 日结算的小窗口"
            "在多数时候只会看到噪声——paper 台账判读要按月攒，别用一两周的正负下结论。")
    lines += [
        "",
        "## 对账（必须与 `alpha_power_2026.json` 逐位对上）",
        "",
        "| 字段 | 本脚本 | 落盘 | 容差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for key, ref in ANCHORS.items():
        got = payload["anchors"][key]
        ok = "通过" if abs(float(got) - float(ref)) <= float(ANCHOR_TOL[key]) else "失败"
        tol_txt = "0" if float(ANCHOR_TOL[key]) == 0.0 else f"{ANCHOR_TOL[key]:g}"
        lines.append(f"| {key} | {got} | {ref} | {tol_txt} | {ok} |")
    lines += [
        "",
        "统计量全部由 `scripts.alpha_power.alpha_stats` 现算，不是从报告里抄的；"
        "任一行失败本报告的集中度结论作废。",
        "落盘 `monthly` 是 6 位小数的舍入值，逐月相加后与落盘的 `alpha_annual` 有 ≤2e-6 的舍入差"
        "（本脚本 0.032694 vs 落盘 0.032696），这不是口径差异。",
    ]
    if meta.get("recomputed"):
        lines.append(
            "本次生成带 `--recompute`：按 `alpha_power` 原始管线（universe→raw_panel→composite→"
            "`combo_cohort.buyhold_nav`→月度超额）重算整条序列，与落盘 JSON 逐位一致（6 位小数全等）。")
    lines += [
        "",
        "## 一、逐月超额（参照窗 17 个月）",
        "",
        "| 月份 | 月度超额 | 占净额 | 占正额 | 累计净超额 | 标记 |",
        "|---|---|---|---|---|---|",
    ]
    cum = 0.0
    pos_sum = c["pos_sum"]
    net = c["net_sum"]
    best_m = c["best"][0]
    worst_m = c["worst"][0]
    for m, v in rows:
        cum += v
        share_net = f"{v / net:+.1%}" if net else "—"
        share_pos = f"{v / pos_sum:.1%}" if pos_sum else "—"
        flag = "最好" if m == best_m else ("最差" if m == worst_m else ("正" if v > 0 else "负"))
        lines.append(f"| {m} | {_pct(v)} | {share_net} | {share_pos} | {_pct(cum)} | {flag} |")
    lines += [
        f"| 合计 | {_pct(net)} | — | — | — | {c['n_pos']} 正 {c['n_neg']} 负 |",
        "",
        "「占正额」只在正月份上有意义（负月份显示的是负份额，不要累加）。",
        "",
        "## 二、集中度指标",
        "",
        "| 项目 | 数值 |",
        "|---|---|",
        f"| 月份数 | {c['n']} |",
        f"| 正值月数 / 负值月数 | {c['n_pos']} / {c['n_neg']} |",
        f"| 胜率（超额>0 占比） | {c['n_pos'] / c['n']:.1%} |",
        f"| 正超额合计 | {_pct(c['pos_sum'])} |",
        f"| 负超额合计 | {_pct(c['neg_sum'])} |",
        f"| 净超额合计 | {_pct(c['net_sum'])} |",
        f"| 月均 / 中位 | {_pct(base['mean_monthly'])} / {_pct(c['median_monthly'])} |",
        f"| 最好月 / 最差月 | {_pct(c['best'][1])}（{c['best'][0]}） / {_pct(c['worst'][1])}（{c['worst'][0]}） |",
        f"| 最好 1 个月 | {_pct(c['top'][1]['sum'])}，占净额 {c['top'][1]['share_of_net']:.2f} 倍，占正额 {_share(c['top'][1]['share_of_positive'])} |",
        f"| 最好 2 个月 | {_pct(c['top'][2]['sum'])}，占净额 {c['top'][2]['share_of_net']:.2f} 倍，占正额 {_share(c['top'][2]['share_of_positive'])} |",
        f"| 最好 3 个月 | {_pct(c['top'][3]['sum'])}，占净额 {c['top'][3]['share_of_net']:.2f} 倍，占正额 {_share(c['top'][3]['share_of_positive'])} |",
        f"| 覆盖 50% / 80% 净额所需月份 | {c['cover']['50']} / {c['cover']['80']}{cover_note} |",
        "",
        "「占净额」超过 1 倍说明这几个月的超额比整段净值还大——其余月份合计是往回吐的。",
        "",
        "## 三、剔除最好 k 个月（同一套 alpha_stats）",
        "",
        "| 剔除 | 剩余月数 | 年化净超额 | t 值 | p 值 | 胜率 | 信息比率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in (0, 1, 2, 3):
        s = trims[k]
        label = "不剔除" if k == 0 else f"最好 {k} 个月" + (
            f"（{'、'.join(s['dropped'])}）" if s.get("dropped") else "")
        lines.append(
            f"| {label} | {s['n_months']} | {_pct(s['alpha_annual'])} | {s['t_stat']} | "
            f"{s['p_two_sided']} | {s['hit_rate']:.1%} | {s['info_ratio']} |")
    lines += [
        "",
        "「年化净超额」= 剩余月份月均 × 12，已是 16bp 扣费后口径；"
        "t 仍按 t = 月均 /(月波动/√n)。**表里的负 t 是机械结果**：按超额从大到小定向删右尾，"
        "均值必然被拉负，所以它不能读成「剔除后显著亏损」的统计证据，只说明右尾有多重。",
        "",
        "## 四、与换手集中度互为对照",
        "",
        "- 换手侧（`reports/quarter_turnover_timing_2026.md`，参照窗）：月度 18 个调仓日、合计双边换手 33.4192，"
        "最大单日只占 6.0%，覆盖 50% 要 9 个调仓日——**换手在时间上很均匀**。",
        f"- 收益侧（本报告）：净超额 {_pct(c['net_sum'])}，最好 3 个月就占净额 {top3['share_of_net']:.2f} 倍，"
        f"覆盖 50% 只要 {c['cover']['50']} 个月——**收益在时间上极不均匀**。",
        "- 两条轴放在一起看：成本按「换手 × 次数」均匀计价（每期都付），收益却按「行情段」集中到账（少数月份）。"
        "这意味着任何「按月份均值做预算」的容量/成本规划都会高估稳定现金流；"
        "q-269（季度换手的月度集中度）补的是换手侧的另一半，两侧结论不能互相替代。",
        "",
        "## 口径与局限",
        "",
        "- 序列取自 `alpha_power_2026.json`（2026-12-06 15:34 生成，窗口 2025-07-01~2026-12-04），"
        "本脚本不重算收益，只做集中度与剔除后的重算；`--recompute` 可重跑管线逐位比对。",
        "- 参照窗是既有 OOS 验证段，但因子与规则此前已被看过，不是盲测；"
        "股票池是今天的 300 只，没有 PIT 时点池与退市票，存在生存者偏差。",
        "- 剔除最好 k 个月是**事后归因**，不是「把大月删掉就能提高胜率」的策略建议；"
        "删月份不改变未来命中的概率，只改变对「已实现分布形状」的描述。",
        "- 17 个月样本太短，删除 3 个月后剩 14 个月，任何 t 都不具备判决力；"
        "本报告只回答「年化 +3.27% 靠不靠少数月份」这一个问题。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def build_payload(rows: Sequence[tuple[str, float]], stored: dict[str, Any], *,
                  source: Path, recomputed: bool) -> dict[str, Any]:
    turnover_sum = float(stored["cost"]["turnover_sum"])
    base = series_stats(rows, turnover_sum)
    base["turnover_sum"] = round(turnover_sum, 4)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/alpha_month_concentration.py",
            "source": str(Path(source).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "recomputed": bool(recomputed),
            "top_n": int(stored["meta"]["top_n"]),
            "n_codes": int(stored["meta"]["n_codes"]),
            "window": stored["meta"]["window"],
            "n_factors": int(stored["meta"]["n_factors"]),
            "promotion_allowed": PROMOTION_ALLOWED,
        },
        "anchors": {k: base[k] for k in ANCHORS},
        "rows": [[m, round(v, 6)] for m, v in rows],
        "base": base,
        "concentration": concentration(rows),
        "trim": {k: drop_best(rows, k) for k in (0, 1, 2, 3)},
        "power": {
            "required_months": ap.required_months(base.get("mean_monthly"), base.get("std_monthly")),
        },
    }
    payload["power"]["required_years"] = (
        round(payload["power"]["required_months"] / 12.0, 2)
        if payload["power"]["required_months"] else None)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="月度超额集中度（q-272）")
    parser.add_argument("--source", default=str(SOURCE_JSON), help="月度超额序列来源 JSON")
    parser.add_argument("--md-out", default=str(OUT_MD))
    parser.add_argument("--recompute", action="store_true",
                        help="按 alpha_power 管线重算序列并与落盘 JSON 逐位比对")
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    args = parser.parse_args(argv)

    source = Path(args.source)
    stored = json.loads(source.read_text(encoding="utf-8"))
    rows = load_series(source)
    if args.recompute:
        fresh = recompute_series()
        if [(m, round(v, 6)) for m, v in fresh] != [(m, round(v, 6)) for m, v in rows]:
            raise AssertionError("重算序列与落盘 JSON 不一致：口径已漂移，拒绝出报告")
        print("重算序列与落盘 JSON 逐位一致", flush=True)

    payload = build_payload(rows, stored, source=source, recomputed=bool(args.recompute))
    check_anchors(payload["anchors"])
    text = render(payload)
    if not args.dry_run:
        Path(args.md_out).write_text(text, encoding="utf-8")
        print(f"写入 {args.md_out}", flush=True)
    c = payload["concentration"]
    print(f"月份 {c['n']}｜{c['n_pos']} 正 {c['n_neg']} 负｜净 {c['net_sum']:+.4%}｜"
          f"最好 3 个月占净额 {c['top'][3]['share_of_net']:.2f} 倍｜"
          f"剔除 3 个月年化 {payload['trim'][3]['alpha_annual']:+.4%}"
          f"（t={payload['trim'][3]['t_stat']}）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
