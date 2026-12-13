"""`slow_factor_halflife.py` 的报告渲染层：只把 payload 变成 Markdown。

拆出来是为了让计算层（`slow_factor_halflife.py`）能单独跑、单独测，报告措辞改动不碰计算；
两边共用同一份 payload，渲染层不读数据、不重算任何指标。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from research.slow_factor_halflife import B051, HL_MAX, SLOW, SLOW_LABEL, WARMUP


def _num(v: Any, d: int = 2) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _pct(v: Any, d: int = 1) -> str:
    return f"{v * 100:.{d}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _pp(v: Any, d: int = 2) -> str:
    return f"{v * 100:+.{d}f}pp" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _signed(v: Any, d: int = 3) -> str:
    return f"{v:+.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _hl(v: dict[str, Any] | None) -> str:
    if not v:
        return "—"
    return f"≥{HL_MAX}" if v.get("half_life_capped") else _num(v.get("half_life_days"), 1)


def _pick(variants: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(v for v in variants if v["name"] == name)


def _pick_opt(variants: Sequence[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((v for v in variants if v.get("name") == name and not v.get("skipped")), None)


def render(payload: dict[str, Any]) -> str:
    meta, vs, g, sg = payload["meta"], payload["variants"], payload["gate"], payload["singles"]
    base, slow, blend = _pick(vs, "baseline8"), _pick(vs, "slow4"), _pick(vs, "blend_5050")
    ema_b = _pick(vs, "baseline8_ema10")
    hi, orth = _pick_opt(vs, "slowHighIC"), _pick_opt(vs, "slowHighIC_orth")
    hic, bc = payload.get("high_ic") or {}, payload.get("b051_check") or {}
    ic_shift = (slow["ic_mean"] - base["ic_mean"]) if slow["ic_mean"] and base["ic_mean"] else None
    turn_drop = (slow["monthly_turnover"] - base["monthly_turnover"]) / base["monthly_turnover"]
    best = max(sg["ic"].items(), key=lambda kv: kv[1]["ic_mean"] or -9)
    best_one = _pick_opt(vs, f"single_{best[0]}")
    extra = []                                     # 新增两臂的要点；缺臂（老 payload）时整段不出，避免 KeyError
    if best_one:
        strong = max(SLOW, key=lambda c: (_pick_opt(vs, f"single_{c}") or {}).get("top_fwd_mean") or -9)
        strong_one = _pick_opt(vs, f"single_{strong}")
        extra.append(
            f"- **单路自己的名单寿命就够长**：{SLOW_LABEL[best[0]]} 单独一排半衰期 {_hl(best_one)} 日、"
            f"h=10 留存 {_pct(best_one['profile']['10']['mean'])}、IC {_num(best_one['ic_mean'], 3)}；"
            f"四路等权合成 {_hl(slow)} 日反而比它短——等权把寿命最弱的 "
            f"{SLOW_LABEL['longrev']}（{_hl(_pick_opt(vs, 'single_longrev'))} 日）平均了进来。"
            + (f"而前瞻毛收益最高的是单路 {SLOW_LABEL[strong]}（{_pp(strong_one['top_fwd_mean'])}，"
               f"IC 只有 {_num(strong_one['ic_mean'], 3)}）——寿命与收益不是同一件事。"
               if strong_one else ""))
    if hi:
        extra.append(
            f"- **高 IC 子集**（门槛 {_num(hic.get('threshold'), 2)}，入选 "
            f"{len(hic.get('members') or [])} 路：{'、'.join(SLOW_LABEL[c] for c in hic.get('members') or []) or '无'}）"
            f"半衰期 {_hl(hi)} 日、10 日留存 {_pct(hi['profile']['10']['mean'])}、IC {_num(hi['ic_mean'], 3)}、"
            f"换手 {_num(hi['monthly_turnover'])}；对照 b-051 四路等权 {_hl(slow)} 日 / "
            f"{_pct(slow['profile']['10']['mean'])} / {_num(slow['ic_mean'], 3)} / {_num(slow['monthly_turnover'])}。"
            f"**寿命更长但前瞻毛收益更低**（{_pp(hi['top_fwd_mean'])} vs {_pp(slow['top_fwd_mean'])}）；"
            f"同窗口里挑高 IC 属于事后选择，这组数字天然偏高，不能当独立证据（见结论）。")
        if orth:
            extra.append(
                f"- **正交化组合**（不设 IC 门槛，按 IC 降序贪心、与已选秩相关 ≤{_num(hic.get('orth_max_corr'), 2)}："
                f"{'、'.join(SLOW_LABEL[c] for c in hic.get('orth_members') or [])}）半衰期 {_hl(orth)} 日、"
                f"IC {_num(orth['ic_mean'], 3)}、换手 {_num(orth['monthly_turnover'])}、"
                f"top30 前瞻毛收益 {_pp(orth['top_fwd_mean'])}。")
    concl_extra = []
    if hi:
        hl_gap = (hi["half_life_days"] or HL_MAX) - (slow["half_life_days"] or HL_MAX)
        ic_gap = (hi["ic_mean"] or 0) - (slow["ic_mean"] or 0)
        pp_gap = (hi["top_fwd_mean"] or 0) - (slow["top_fwd_mean"] or 0)
        turn_gap = ((hi["monthly_turnover"] or 0) - (slow["monthly_turnover"] or 0)) / (slow["monthly_turnover"] or 1)
        concl_extra.append(
            f"- **「只留高 IC」买到的是寿命，不是 alpha**：剔到 IC≥{_num(hic.get('threshold'), 2)} 的 "
            f"{len(hic.get('members') or [])} 路后，半衰期 {_hl(hi)} 日（比四路等权 {_signed(hl_gap, 1)} 日）、"
            f"换手 {_num(hi['monthly_turnover'])}（{_pct(turn_gap, 1)}），但 IC "
            f"{_num(hi['ic_mean'], 3)}（{_signed(ic_gap)}，噪声量级）、top30 前瞻毛收益 "
            f"{_pp(hi['top_fwd_mean'])}（{_pp(pp_gap)}）。被剔掉的 {SLOW_LABEL['longrev']} 寿命最短、"
            f"毛收益也最低（{_pp((_pick_opt(vs, 'single_longrev') or {}).get('top_fwd_mean'))}），剔掉它提寿命是机械结果；"
            "而门槛本身是同一段样本内的 IC 事后挑的，属选择偏差——样本内不可判，要判只能挪到样本外重算（未做）。")
    if orth and best_one:
        concl_extra.append(
            f"- **正交化是拿寿命换毛收益**：避开重样（|ρ|≤{_num(hic.get('orth_max_corr'), 2)}）之后 "
            f"{_hl(orth)} 日、IC {_num(orth['ic_mean'], 3)}、top 毛收益 {_pp(orth['top_fwd_mean'])}；"
            f"对照单路最持久的 {SLOW_LABEL[best[0]]}（{_hl(best_one)} 日 / {_num(best_one['ic_mean'], 3)} / "
            f"{_pp(best_one['top_fwd_mean'])}）——多出来的收益来自规模那一路，它 IC 最低（"
            f"{_num(sg['ic']['smallcap']['ic_mean'], 3)}）却几乎不动排名（换手 "
            f"{_num((_pick_opt(vs, 'single_smallcap') or {}).get('monthly_turnover'))}）。倾向：四路不是四个独立信号，"
            "而是「低换手 = 寿命」「规模 = 收益」两件事的各两种说法。")
    lines = [
        "# 慢因子叠加能否把打分半衰期拉到 10 天：下界估计（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/slow_factor_halflife.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / top {meta['top_n']}"
        f"｜前瞻 {meta['fwd_h']} 日",
        "",
        "## 一句话",
        "",
        f"- **能到，而且远超 10 天**：纯慢因子的排名半衰期 {_hl(slow)} 个交易日（基线 "
        f"{_num(base['half_life_days'], 1)} 天），10 日留存 {_pct(base['profile']['10']['mean'])} → "
        f"{_pct(slow['profile']['10']['mean'])}，ρ(10) {_num(base['profile']['10']['rho'])} → "
        f"{_num(slow['profile']['10']['rho'])}。10 天不是天花板，是这条路的起点。",
        f"- **alpha 不是白拿的，只是账记在别处**：21 日前瞻 IC {_num(base['ic_mean'], 3)} → "
        f"{_num(slow['ic_mean'], 3)}（{_signed(ic_shift)}），top30 前瞻毛收益 {_pp(base['top_fwd_mean'])} → "
        f"{_pp(slow['top_fwd_mean'])}。样本内「慢」反而更强——**这正是最该怀疑的地方**（见结论末三条）。",
        f"- **组合没有叠加出新信息**：四路里最强的是单路 {SLOW_LABEL[best[0]]} IC "
        f"{_num(best[1]['ic_mean'], 3)}，与 slow4 的 {_num(slow['ic_mean'], 3)} 基本同源；低波与低换手的"
        f"秩相关 {_num(sg['corr']['lowvol60']['lowturn20'])}，本质是同一件事的两种说法。",
        *extra,
        f"- 与 b-051（`slow_factor_halflife_2026.md`，q-096）对账："
        f"{'通过，五组数字全在容差内，同一口径。' if bc.get('ok') else '**不通过**：' + '；'.join(bc.get('fails') or [])}",
        f"- 折中档 `blend_5050` 半衰期 {_hl(blend)} 天、IC {_num(blend['ic_mean'], 3)}、换手 "
        f"{_num(blend['monthly_turnover'])}，刚好擦到 10 天；EMA 平滑 `baseline8_ema10` {_hl(ema_b)} 天"
        "只能证明「拖着分数走」也算持久性。",
        f"- 基线复现闸门：{'通过（留存与 ρ 全部对上 score_stability）' if g['ok'] else '**不通过**：' + '；'.join(g['fails'])}。",
        "",
        "## 方法",
        "",
        "- 同一面板/窗口/top30：留存率 = 两日 top30 交集 / 30；ρ = 两日共同可比票上合成分的 Spearman；"
        f"半衰期 = ρ 首次跌破 0.5（线性插值，网格拉到 {HL_MAX} 日，整段不破就记 ≥{HL_MAX}）。",
        "- 四路慢因子（全部因果）：低波 = -20 日收益标准差；规模 = -log(当日总市值)；"
        "低换手 = -20 日平均换手率；长期反转 = -(close/250 日均价 - 1)。",
        f"- 新增两臂：`single_*` = 每一路慢因子**单独**成帧（与 slow4 同一份 common 列、同一窗口）；"
        f"`slowHighIC` = 单路 21 日前瞻 IC ≥ {_num(hic.get('threshold'), 2)} 的等权合成，"
        f"`slowHighIC_orth` = 按 IC 降序贪心加因子、与已选 |ρ| ≤ {_num(hic.get('orth_max_corr'), 2)}（不设 IC 门槛）。"
        "**门槛是同窗口 IC 事后挑的，属样本内选择，两臂数字自带选择偏差**（结论里单独说明）。",
        f"- 与 b-051（q-096）对账：同一 `slow4` 变体必须复现 {_num(B051['half_life_days'], 1)} 日 / 留存 "
        f"{_pct(B051['retention'][10])} / IC {_num(B051['ic_mean'], 3)}，容差内才算同一口径。",
        "- 代价口径：t+21 日收盘收益的截面 Spearman IC（逐日平均）+ top30 等权前瞻毛收益。"
        "**样本内工程度量，不是收益、不外推**。",
        f"- 股票池 {meta['n_codes']} 只（`stock_names.json` 抽 300 只，7 只因不足 {WARMUP} 根日线剔除；"
        "无退市票，见结论第 2 条）。",
        "",
        "## 留存与自相关",
        "",
        "| 变体 | h=1 留存 | h=5 | h=10 | h=20 | ρ(1) | ρ(5) | ρ(10) | ρ(20) | 半衰期(日) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in vs:
        p = v["profile"]
        lines.append(
            f"| {v['name']} | {_pct(p['1']['mean'])} | {_pct(p['5']['mean'])} | {_pct(p['10']['mean'])} "
            f"| {_pct(p['20']['mean'])} | {_num(p['1']['rho'])} | {_num(p['5']['rho'])} "
            f"| {_num(p['10']['rho'])} | {_num(p['20']['rho'])} | {_hl(v)} |"
        )
    lines += ["", "## 代价：月度换手与前瞻 IC", "",
              "| 变体 | 21 日换手 Σ\\|Δw\\| | 每期换掉票数 | 21 日前瞻 IC | IC>0 占比 | top30 前瞻毛收益均值 | 中位 |",
              "|---|---|---|---|---|---|---|"]
    for v in vs:
        lines.append(
            f"| {v['name']} | {_num(v['monthly_turnover'])} | {_num(v['replaced_mean'], 1)} "
            f"| {_num(v['ic_mean'], 3)} | {_pct(v['ic_pos_share'], 0)} "
            f"| {_pp(v['top_fwd_mean'])} | {_pp(v['top_fwd_median'])} |"
        )
    lines += ["", "## 单路慢因子与共线性", "", "| 因子 | 21 日前瞻 IC | top30 前瞻毛收益 |", "|---|---|---|"]
    for c in SLOW:
        lines.append(f"| {SLOW_LABEL[c]} | {_num(sg['ic'][c]['ic_mean'], 3)} | {_pp(sg['ic'][c]['top_fwd_mean'])} |")
    lines += ["", "四路横截面秩相关（Spearman）：", "",
              "| | " + " | ".join(SLOW_LABEL[c] for c in SLOW) + " |",
              "|---|" + "---|" * len(SLOW)]
    for r in SLOW:
        lines.append(f"| {SLOW_LABEL[r]} | " + " | ".join(_num(sg['corr'][r][c]) for c in SLOW) + " |")
    lines += ["", "## 单路慢因子各自的名单寿命（同口径）", "",
              "| 单路因子 | h=1 留存 | h=5 | h=10 | h=20 | ρ(1) | ρ(10) | ρ(20) | 半衰期(日) | 21 日换手 | 21 日前瞻 IC |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in SLOW:
        one = _pick_opt(vs, f"single_{c}")
        if not one:
            lines.append(f"| {SLOW_LABEL[c]} | — | — | — | — | — | — | — | — | — | — |")
            continue
        p = one["profile"]
        lines.append(
            f"| {SLOW_LABEL[c]} | {_pct(p['1']['mean'])} | {_pct(p['5']['mean'])} | {_pct(p['10']['mean'])} "
            f"| {_pct(p['20']['mean'])} | {_num(p['1']['rho'])} | {_num(p['10']['rho'])} | {_num(p['20']['rho'])} "
            f"| {_hl(one)} | {_num(one['monthly_turnover'])} | {_num(one['ic_mean'], 3)} |"
        )
    lines += ["", "## 高 IC 子集 vs b-051 四路等权", "",
              f"门槛：单路 IC ≥ {_num(hic.get('threshold'), 2)}；正交臂：与已选因子 |ρ| ≤ "
              f"{_num(hic.get('orth_max_corr'), 2)}，按 IC 降序贪心。",
              "",
              "| 组合 | 成分 | h=10 留存 | h=20 留存 | ρ(10) | ρ(20) | 半衰期(日) | 21 日换手 | 21 日前瞻 IC | top30 前瞻毛收益 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("slow4（b-051 口径）", "、".join(SLOW_LABEL[c] for c in SLOW), slow)]
    if hi:
        rows.append((f"slowHighIC（≥{_num(hic.get('threshold'), 2)}）",
                     "、".join(SLOW_LABEL[c] for c in hic.get("members") or []) or "无", hi))
    if orth:
        rows.append(("slowHighIC_orth", "、".join(SLOW_LABEL[c] for c in hic.get("orth_members") or []), orth))
    for name, comp, v in rows:
        p = v["profile"]
        lines.append(
            f"| {name} | {comp} | {_pct(p['10']['mean'])} | {_pct(p['20']['mean'])} | {_num(p['10']['rho'])} "
            f"| {_num(p['20']['rho'])} | {_hl(v)} | {_num(v['monthly_turnover'])} | {_num(v['ic_mean'], 3)} "
            f"| {_pp(v['top_fwd_mean'])} |"
        )
    lines += ["", "## 结论", "",
              f"- **半衰期这个问题已经答死**：ρ(20) 还有 {_num(slow['profile']['20']['rho'])}，h=20 留存 "
              f"{_pct(slow['profile']['20']['mean'])}（随机重合基线只有 10%）。慢信号的记忆长度是「月」级，"
              "不是「周」级，10 天目标远不够。",
              f"- **换手是副产品**：21 日换手 {_num(base['monthly_turnover'])} → {_num(slow['monthly_turnover'])}"
              f"（{_pct(turn_drop, 1)}），排名自己少动，不需要人为加缓冲带；叠缓冲带反而会拖平本来有效的排序。",
              f"- **机械平滑不是同一个东西**：`baseline8_ema10` 半衰期 {_hl(ema_b)} 天、IC "
              f"{_num(ema_b['ic_mean'], 3)}——平滑只把旧分数拖着走，信息没变多；慢因子的持久性来自因子本身"
              "变化率低，两者不能互相替代。",
              *concl_extra,
              "- **代价不是 alpha，而是下面三条（必须一起读）**：",
              "  1. 四路慢因子**没过 OOS 门禁**。基线 8 个是 `oos_ledger` 里 verdict.passed 的；慢因子是本次"
              "首次提出，样本内 IC 再高也只是候选，下一步必须先按 `oos_validate` 口径过门。",
              "  2. **幸存者偏差**：股票池是当前在册 300 只的随机抽样，不含退市；小市值/低波/长期反转在这种池子里"
              "天然占便宜，IC 会被高估。真实可交易池必须含退市票才准。",
              "  3. **估值与股息缺席**：`data/pit_finance/facts.csv` 只覆盖 13 只、无股息字段，全池 PE/PB/股息"
              "时间序列不存在，估值只能用「长期均价偏离」代理。所以本报告是**可得集合的下界**：补齐真估值后"
              "可能更强也可能更弱，补齐之前不许假设。",
              "- **下一步**：优先把 `slow4` 与「低换手 + 规模」两路一起送 `oos_validate` 同一套门（含退市票池）——"
              "前者测全、后者是「寿命一条 + 收益一条」的最小组合；两路都未过门，不许预先假设谁更好。"
              "过了才有资格谈「替换基线」，再过 `strategy_lab` 阶梯；没过就写 incidents，"
              "不许拿本报告的样本内 IC 当进展。",
              "", "## 口径提醒", "",
              "- 本报告只答「慢因子能不能把排名记更久、代价多少」，**不含收益、不外推、不构成策略建议**。",
              "- 样本内（2025-07-01 ~ 2026-12-04）工程测量；`promotion_allowed=false`，进生产只能走 "
              "`strategy_lab/` 阶梯（AUTONOMY §1.3.1）。", ""]
    return "\n".join(lines)
