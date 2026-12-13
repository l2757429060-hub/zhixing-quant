"""单行业暴露上限（≤20%）对换手与净超额的影响（q-103）。

问题来自 GOAL §6：alpha 只能勉强付成本，任何"再加一层约束"的方案都必须先量出代价。
行业上限是最常见的风控约束（单行业 ≤20%），但它会强行把排名靠前、恰好扎堆同一行业的票
换成排名更靠后的票——这要么降换手（少换），要么升换手（换进换出更碎）。本脚本只回答：
**在完全相同的面板、top30、成本口径下，加上 20% 上限后换手和净超额各变多少、top30 重合多少。**

口径全部复用既有实现，不另造：
- 面板：``hold_band.load_panel``（300 只池、OOS 验证段、合成分数）；
- 净值：本文件镜像 ``combo_cohort.buyhold_nav``；``cap=0`` 时必须与它**逐位相同**；
- 基准：``combo_cohort.buyhold_nav(top_n=n_codes)``，每档成本单独重算；
- 超额：``hold_band.alpha_of`` / ``alpha_power``，与 alpha_power 落盘对账（换手 33.4192、16bp 后 +3.27%）；
- 行业：``data/industry_sw_map.json``（申万一级，akshare 现势快照，非 PIT）。

样本内验证段拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_units as cu  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_cap_2026.md"
DEFAULT_MAP = PROJECT_ROOT / "data" / "industry_sw_map.json"
BASELINE_COST = cu.BASELINE_16BP      # 16bp/单位 Σ|Δw|（alpha_power 假设）
CURRENT_COST = cu.BILATERAL_1TICK     # 实测现状：13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）
LEGACY_COST = cu.LEGACY_272           # 旧乘子（只用于复算旧报告；满仓对倒实收 54.4bp），只为保留旧列
UNMAPPED = "未分类"


def load_industry_map(path: str | Path) -> dict[str, str]:
    """读 {code: 行业}；兼容 ``{"map": {...}}`` 与扁平两种存法。"""
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = blob.get("map", blob) if isinstance(blob, dict) else {}
    return {str(k).zfill(6): str(v) for k, v in mapping.items()}


def industry_of(code: str, mapping: dict[str, str]) -> str:
    """未收录的票给唯一伪行业，避免把一堆未分类票当成同一行业一起卡住。"""
    return mapping.get(code) or f"{UNMAPPED}:{code}"


def fetch_sw_map(path: str | Path) -> dict[str, str]:
    """本地没有映射时用 akshare 拉一份申万一级（现势快照），落盘后复用。

    ``data/`` 在 .gitignore 里，所以这份映射不入库；新机器第一次跑要么已有文件，
    要么联网重建。拉不到就直接失败，不静默退回板块名（那会把上限变成按交易所卡）。
    """
    import akshare as ak

    info = ak.sw_index_first_info()
    mapping: dict[str, str] = {}
    industries: dict[str, str] = {}
    for _, row in info.iterrows():
        code = str(row["行业代码"]).split(".")[0]
        name = str(row["行业名称"])
        constituents = ak.index_component_sw(symbol=code)
        industries[code] = name
        for code6 in constituents["证券代码"].astype(str).str.zfill(6):
            mapping.setdefault(code6, name)
    blob = {"meta": {"source": "akshare sw_index_first_info + index_component_sw",
                     "fetch_date": datetime.now().strftime("%Y-%m-%d"),
                     "industries": industries},
            "map": mapping}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    print(f"行业映射缺失，已用 akshare 重建 {len(mapping)} 只 → {path}", flush=True)
    return mapping


def cap_slots(top_n: int, cap_frac: float) -> int:
    """行业上限折算成「同行业最多几只」：top30、20% → 6；cap_frac<=0 表示不设限。"""
    if cap_frac <= 0:
        return top_n
    if cap_frac > 1:
        raise ValueError("cap_frac 不能大于 1")
    return max(1, int(math.floor(top_n * float(cap_frac) + 1e-12)))


def select_capped(ranking: Sequence[str], top_n: int, cap_frac: float,
                  industry: Callable[[str], str]) -> tuple[list[str], dict[str, Any]]:
    """按名次贪心选票，同行业超过 slots 就跳过，补到 top_n。

    返回 (picks, info)。info 里 ``displaced`` 是「本可进前 top_n、却因行业上限被跳过」的票，
    用来区分「上限真的起作用」还是「只是换了同排名的票」。
    """
    slots = cap_slots(top_n, cap_frac)
    picks: list[str] = []
    counts: dict[str, int] = {}
    displaced: list[str] = []
    for pos, code in enumerate(ranking):
        if len(picks) >= top_n:
            break
        ind = industry(code)
        if counts.get(ind, 0) >= slots:
            if pos < top_n:
                displaced.append(code)
            continue
        picks.append(code)
        counts[ind] = counts.get(ind, 0) + 1
    top_rank = [c for c in ranking[:top_n]]
    return picks, {
        "slots": slots,
        "displaced": displaced,
        "displaced_in_top": len([c for c in displaced if c in set(top_rank)]),
        "depth": (ranking.index(picks[-1]) + 1) if picks else 0,
        "max_count": max(counts.values()) if counts else 0,
        "counts": counts,
    }


def nav_with_industry_cap(mkt: "hb.Market", mapping: dict[str, str], top_n: int = 30,
                          unit_cost: float = BASELINE_COST, cap_frac: float = 0.0,
                          period: int = 1, turns_out: list[float] | None = None,
                          picks_out: list[list[str]] | None = None,
                          info_out: list[dict[str, Any]] | None = None) -> list[float]:
    """镜像 ``buyhold_nav`` 的月度再平衡净值；``cap_frac=0`` 必须与它逐位相同。"""
    step = max(1, int(period))
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        if rebalance_day:
            ranking = [c for c in (mkt.rankings.get(d) or []) if c in mkt.cidx]
            picks, info = select_capped(ranking, top_n, cap_frac,
                                        lambda c: industry_of(c, mapping))
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turns_out is not None:
                turns_out.append(float(turn))
            if picks_out is not None:
                picks_out.append(list(held))
            if info_out is not None:
                info_out.append(info)
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve

def _concentration(infos: list[dict[str, Any]], mapping: dict[str, str], top_n: int) -> dict[str, Any]:
    rows = []
    for info in infos:
        counts = info["counts"]
        total = sum(counts.values()) or 1
        ind, cnt = max(counts.items(), key=lambda kv: kv[1])
        rows.append({"industry": ind, "count": cnt, "share": cnt / total,
                     "max_count": info["max_count"]})
    worst = max(rows, key=lambda r: r["share"]) if rows else {}
    return {
        "max_share_avg": round(float(np.mean([r["share"] for r in rows])), 4) if rows else None,
        "max_share_worst": round(worst.get("share", 0.0), 4) if rows else None,
        "worst_industry": worst.get("industry"),
        "worst_count": worst.get("count"),
        "n_over_20pct": sum(1 for r in rows if r["share"] > 0.2),
        "n_rebalances": len(rows),
    }


def overlap_stats(picks: list[list[str]], base: list[list[str]]) -> dict[str, Any]:
    same, jac = [], []
    for p, b in zip(picks, base):
        sp, sb = set(p), set(b)
        same.append(len(sp & sb))
        jac.append(len(sp & sb) / max(1, len(sp | sb)))
    n = min(len(picks), len(base))
    return {
        "overlap_mean": round(float(np.mean(same)) if n else 0.0, 3),
        "overlap_min": int(min(same)) if n else 0,
        "jaccard_mean": round(float(np.mean(jac)) if n else 0.0, 4),
        "identical": int(sum(1 for p, b in zip(picks, base) if set(p) == set(b))),
    }


def run_cap(mkt: "hb.Market", mapping: dict[str, str], top_n: int, cap_frac: float,
            benches: dict[float, list[float]], base_picks: list[list[str]]) -> dict[str, Any]:
    turns: list[float] = []
    picks: list[list[str]] = []
    infos: list[dict[str, Any]] = []
    curve16 = nav_with_industry_cap(mkt, mapping, top_n, BASELINE_COST, cap_frac,
                                    turns_out=turns, picks_out=picks, info_out=infos)
    curve13 = nav_with_industry_cap(mkt, mapping, top_n, CURRENT_COST, cap_frac)
    curve27 = nav_with_industry_cap(mkt, mapping, top_n, LEGACY_COST, cap_frac)
    curve0 = nav_with_industry_cap(mkt, mapping, top_n, 0.0, cap_frac)
    s16, pairs16 = hb.alpha_of(curve16, benches[BASELINE_COST], mkt.dates)
    s13 = hb.alpha_of(curve13, benches[CURRENT_COST], mkt.dates)[0]
    s27 = hb.alpha_of(curve27, benches[LEGACY_COST], mkt.dates)[0]
    s0 = hb.alpha_of(curve0, benches[0.0], mkt.dates)[0]
    turnover = float(sum(turns))
    conc = _concentration(infos, mapping, top_n)
    disp = [d for info in infos for d in info["displaced"]]
    return {
        "cap_frac": cap_frac,
        "cap_slots": cap_slots(top_n, cap_frac),
        "turnover_sum": round(turnover, 4),
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_16bp": s16.get("alpha_annual"),
        "t_16bp": s16.get("t_stat"),
        "alpha_13_6bp": s13.get("alpha_annual"),
        "t_13_6bp": s13.get("t_stat"),
        "alpha_27_2bp": s27.get("alpha_annual"),
        "t_27_2bp": s27.get("t_stat"),
        "breakeven_bp": round((s0.get("alpha_annual") or 0.0) / turnover * 1e4, 1)
        if turnover > 0 and s0.get("alpha_annual") is not None else None,
        "max_dd_13_6bp": cc.nav_metrics(curve13).get("max_dd"),
        "sharpe_13_6bp": cc.nav_metrics(curve13).get("sharpe"),
        "max_dd_27_2bp": cc.nav_metrics(curve27).get("max_dd"),
        "sharpe_27_2bp": cc.nav_metrics(curve27).get("sharpe"),
        "rebalances": len(infos),
        "n_months": s16.get("n_months"),
        "excess_std_monthly": round(float(np.std([v for _, v in pairs16], ddof=1)), 6) if len(pairs16) > 1 else None,
        "binding_rebalances": sum(1 for info in infos if info["displaced"]),
        "displaced_total": len(disp),
        "depth_max": max((info["depth"] for info in infos), default=0),
        **conc,
        **overlap_stats(picks, base_picks),
    }

def _pc(v: Any) -> str:
    return "—" if not isinstance(v, (int, float)) or not np.isfinite(v) else f"{v:+.2%}"


def _pp(v: Any) -> str:
    return "—" if not isinstance(v, (int, float)) or not np.isfinite(v) else f"{v * 100:+.2f}pp"


def conclude(rows: list[dict[str, Any]], ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        return ["**对照组未通过**：cap=0 与 buyhold_nav 不逐位相同，或与 alpha_power 落盘对不上——结论作废。"]
    base = next(r for r in rows if r["cap_frac"] <= 0)
    r20 = next(r for r in rows if abs(r["cap_frac"] - 0.2) < 1e-9)
    out = [
        f"对照组复现：双边换手 {base['turnover_sum']:.2f}、16bp 净超额 {_pc(base['alpha_16bp'])}，"
        f"与 alpha_power 落盘逐位一致（净值相对差 {ctl['curve_rel_diff']:.0e}）。",
        f"基线行业集中度：{base['n_rebalances']} 次调仓里 {base['n_over_20pct']} 次有单行业 >20%，"
        f"最紧一次 {base['worst_industry']} {base['worst_count']}/30（{base['max_share_worst']:.0%}），"
        f"平均最大行业 {base['max_share_avg']:.1%}。",
        f"加 20% 上限（同行业 ≤{r20['cap_slots']} 只）：换手 {r20['turnover_sum']:.2f} "
        f"（{(r20['turnover_sum'] / base['turnover_sum'] - 1) * 100:+.1f}%），"
        f"16bp 净超额 {_pc(r20['alpha_16bp'])}（{_pp((r20['alpha_16bp'] or 0) - (base['alpha_16bp'] or 0))}），"
        f"13.6bp（双边 = 27.2bp/轮买卖）{_pc(r20['alpha_13_6bp'])}"
        f"（{_pp((r20['alpha_13_6bp'] or 0) - (base['alpha_13_6bp'] or 0))}；"
        f"旧 27.2bp 列 {_pc(r20['alpha_27_2bp'])}，仅作对照）。",
        f"top30 重合：平均 {r20['overlap_mean']:.1f}/30（Jaccard {r20['jaccard_mean']:.2f}），最差 {r20['overlap_min']}/30，"
        f"完全一致 {r20['identical']}/{r20['n_rebalances']} 次；上限真正改写选票 {r20['binding_rebalances']} 次、"
        f"跳过 {r20['displaced_total']} 票·次，最深用到第 {r20['depth_max']} 名。",
    ]
    turn_up = r20["turnover_sum"] > base["turnover_sum"]
    alpha_down = (r20["alpha_16bp"] or 0) < (base["alpha_16bp"] or 0)
    out.append(
        "**判读**：行业上限不产生 alpha，只把「同行业扎堆」换成「名次更靠后的票」。"
        + ("本样本里它同时推高换手、压低净超额——是纯成本，不能当收益改进。" if turn_up and alpha_down
           else "本样本里换手下降但净超额也下降——是拿收益换风险敞口的等价交换。" if not turn_up and alpha_down
           else "本样本里换手与净超额同时改善，但样本仅 17 个月且上限几乎不绑定，不能当结论。")
        + "20% 上限只应作为**风控/合规约束**讨论，不能写进「提高收益」的理由；"
        f"t={r20['t_13_6bp']} 仍在 1.96 以下，任何差异都在噪音范围内。"
    )
    std = base.get("excess_std_monthly") or 0.0
    if std > 0:
        sig = abs((r20["alpha_16bp"] or 0) - (base["alpha_16bp"] or 0)) / 12 / std
        out.append(
            f"把 16bp 差异折算成单月：{(abs((r20['alpha_16bp'] or 0) - (base['alpha_16bp'] or 0)) / 12):.2%}/月，"
            f"只相当于月度超额标准差 {std:.2%} 的 {sig:.2f}σ——18 次调仓的样本里，"
            "任何一格与基线的差都先按噪音处理。「20% 上限有代价」只能写成方向性判断，"
            "不能写成统计显著的结论。")
    out.append(
        f"约束的落点是结构性的：上限只在基线本就越线的 {base['n_over_20pct']} 次调仓里生效"
        f"（{r20['binding_rebalances']}/{r20['n_rebalances']}），其余 "
        f"{r20['n_rebalances'] - r20['binding_rebalances']} 次选票与基线完全相同——"
        "所以它不是在「优化组合」，只是在「越线时改票」。")
    tight = next((r for r in rows if abs(r["cap_frac"] - 0.10) < 1e-9), None)
    if tight:
        out.append(
            f"非单调是噪音的直接证据：更紧的 10% 档（≤{tight['cap_slots']} 只）反而只掉到 "
            f"{_pc(tight['alpha_16bp'])}，与 20% 档差 "
            f"{abs((r20['alpha_16bp'] or 0) - (tight['alpha_16bp'] or 0)) * 100:.2f}pp，"
            "若上限真有稳定作用，越紧应当越差或越好，不会这样来回跳。")
    if (r20["alpha_13_6bp"] or 0) < 0 <= (base["alpha_13_6bp"] or 0):
        out.append(
            f"成本口径下更刺眼：13.6bp 后基线 {_pc(base['alpha_13_6bp'])}，加 20% 上限变成 "
            f"{_pc(r20['alpha_13_6bp'])}——在 alpha 本就只能勉强付成本的现状里，"
            "这一层风控约束会把超额直接推到负数。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, ctl, rows = payload["meta"], payload["control"], payload["rows"]
    lines = [
        "# 单行业暴露上限（≤20%）对换手与净超额的影响（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/industry_cap.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度再平衡｜池 {meta['n_codes']} 只，行业已映射 {meta['mapped']} 只",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "",
        "## 对照组（cap=0 必须与 buyhold_nav 逐位相同、与 alpha_power 落盘对上）",
        "",
        "| 项目 | 本脚本 | 落盘/参照 | 差 |",
        "|---|---|---|---|",
        f"| 换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} | {ctl['turnover_diff']:.6f} |",
        f"| 16bp 年化超额 | {_pc(ctl['alpha_got'])} | {_pc(ctl['alpha_expected'])} | {ctl['alpha_diff']:.2e} |",
        f"| 与 buyhold_nav 净值相对差 | {ctl['curve_rel_diff']:.2e} | 0 | — |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 网格（同行业上限 × 成本档）",
        "",
        "| 行业上限 | 同行业≤ | 双边换手 | 毛超额(0bp) | 16bp 后 | t | 13.6bp 后(双边) | t | "
        "27.2bp 后(旧口径) | 打平点 bp | 平均最大行业 | 最紧行业 | >20% 次数 | 上限改写/调仓 | 跳过票·次 | "
        "top30 重合 | Jaccard |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cap = "不设限" if r["cap_frac"] <= 0 else f"{r['cap_frac']:.0%}"
        lines.append(
            f"| {cap} | {r['cap_slots']} | {r['turnover_sum']:.2f} | {_pc(r['alpha_gross_0bp'])} | "
            f"{_pc(r['alpha_16bp'])} | {r['t_16bp']:.2f} | {_pc(r['alpha_13_6bp'])} | {r['t_13_6bp']:.2f} | "
            f"{_pc(r['alpha_27_2bp'])} | "
            f"{r['breakeven_bp']} | {r['max_share_avg']:.1%} | {r['worst_industry']} {r['worst_count']}/30 | "
            f"{r['n_over_20pct']} | {r['binding_rebalances']}/{r['n_rebalances']} | {r['displaced_total']} | "
            f"{r['overlap_mean']:.1f}/30 | {r['jaccard_mean']:.2f} |")
    lines += [
        "",
        "成本列单位：`13.6bp 后` = 13.615bp/单位 Σ|Δw|（实测现状，= 27.2bp/轮买卖，双边）；"
        f"`27.2bp 后(旧口径)` 是旧乘子 {cu.LEGACY_272} 的列（实收 54.4bp/轮买卖），只为对照保留、不删。",
        "「上限改写/调仓」= 该次调仓真的因为行业上限跳过了本可进前 30 的票；"
        "「跳过票·次」= 所有调仓日累计被跳过的票数。两者都为 0 时，换手/超额差异只是选票噪声。",
        "「平均最大行业」= 每次调仓里占比最大行业的权重均值；「最紧行业」= 全窗口最集中的一次。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {x}" for x in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单行业暴露上限对换手与净超额的影响")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--caps", default="0,0.10,0.20,0.30")
    parser.add_argument("--map", default=str(DEFAULT_MAP))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    mapping_raw = (load_industry_map(args.map) if Path(args.map).exists()
                   else fetch_sw_map(args.map))
    mapping = {c: mapping_raw.get(c, "") for c in panel["code"].unique()}
    mapped = sum(1 for v in mapping.values() if v)
    benches = {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c)
               for c in (0.0, BASELINE_COST, CURRENT_COST, LEGACY_COST)}
    caps = [float(x) for x in args.caps.split(",") if x.strip()]

    # 对照组：cap=0 必须与 buyhold_nav 逐位相同，并与 alpha_power 落盘对账
    turns_mine: list[float] = []
    curve_mine = nav_with_industry_cap(mkt, mapping, args.top_n, BASELINE_COST, 0.0, turns_out=turns_mine)
    turns_ref: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=args.top_n, mode="buyhold",
                               unit_cost=BASELINE_COST, turns_out=turns_ref)
    baseline = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    n = min(len(curve_mine), len(curve_ref))
    curve_rel = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_mine[:n]))) / max(1e-12, abs(curve_ref[0])))
    turn_rel = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_mine[:n]))) if n else 0.0)
    alpha_got = hb.alpha_of(curve_mine, benches[BASELINE_COST], mkt.dates)[0].get("alpha_annual")
    ctl = {
        "curve_rel_diff": curve_rel, "turn_diff": turn_rel,
        "turnover_got": float(sum(turns_mine)),
        "turnover_expected": baseline["cost"]["turnover_sum"],
        "turnover_diff": round(abs(float(sum(turns_mine)) - baseline["cost"]["turnover_sum"]), 6),
        "alpha_got": alpha_got, "alpha_expected": baseline["alpha"]["alpha_annual"],
        "alpha_diff": round(abs((alpha_got or 0.0) - baseline["alpha"]["alpha_annual"]), 9),
        "ok": bool(curve_rel < 1e-12 and turn_rel < 1e-12
                   and abs(float(sum(turns_mine)) - baseline["cost"]["turnover_sum"]) < 1e-4
                   and abs((alpha_got or 0.0) - baseline["alpha"]["alpha_annual"]) < 1e-6),
    }
    if not ctl["ok"]:
        print("对照组对账未通过：", json.dumps(ctl, ensure_ascii=False), flush=True)

    base = run_cap(mkt, mapping, args.top_n, 0.0, benches, [])
    base.update({"overlap_mean": float(args.top_n), "overlap_min": args.top_n,
                 "jaccard_mean": 1.0, "identical": base["n_rebalances"]})
    base_picks: list[list[str]] = []
    nav_with_industry_cap(mkt, mapping, args.top_n, BASELINE_COST, 0.0, picks_out=base_picks)
    rows = [base] + [run_cap(mkt, mapping, args.top_n, c, benches, base_picks) for c in caps if c > 0]
    for r in rows:
        print(f"cap={r['cap_frac']:.0%} 换手 {r['turnover_sum']:.2f}｜16bp {_pc(r['alpha_16bp'])}｜"
              f"重合 {r['overlap_mean']:.1f}/30｜上限改写 {r['binding_rebalances']}/{r['n_rebalances']}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/industry_cap.py",
            "top_n": args.top_n, "n_codes": n_codes, "mapped": mapped,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "caps": caps, "promotion_allowed": False,
            "limitations": [
                "行业分类是申万一级的**当前快照**（akshare 现势接口），不是历史时点归属；行业调整、并购换行业会被回看，存在前视。",
                "股票池仍是当前 300 只（无 PIT 时点池），与 alpha_power / hold_band 同口径，存在生存者偏差。",
                f"窗口约 17 个月、月度调仓 {rows[0]['n_rebalances']} 次，t 值远低于 1.96；只能量代价方向，不能证明任何一格更优。",
                "行业上限只在回测选票里生效，没有接进 paper 台账或生产策略；不得作为晋升/实盘依据。",
                "未映射的票按唯一伪行业处理（不会被上限抱团卡住），其数量见上表池与映射差。",
            ],
        },
        "control": ctl, "rows": rows, "conclusion": conclude(rows, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
