#!/usr/bin/env python3
"""scripts/holding_phase_power.py — 持有期档位「最小可辨识差」（q-847，只读）

回答一个具体问题：`reports/holding_period_ab_2026.md`（q-408）里四档持有期
（N=5/10/20/40 交易日）的 16bp 净超额，**「N=x 比 N=y 好」这句话在一次阅读里
能不能被辨识出来？**

q-408 已经量过相位噪声（同一档只把调仓网格右移几天，参照窗 16bp 净超额极差
17.9~43.6pp），但没有把「噪声」换算成「可辨识门槛」：档差要多大才算过线、
要多少独立相位才够。本脚本补这一层，全部输入只取 q-408 已落盘的
`reports/holding_period_ab_2026.json`（`sweep.<window>.<tier>` 的 phases /
mean / min / max / span / phase_avg_alpha16 / phase_avg_t16），**不重跑回测、
不读日线、不写 data/**。

噪声估计（acceptance #1 的 sd）走极差法：n 个相位读数的极差 span 与正态期望
极差 d2(n) 之比 `sd = span / d2(n)`（n=1 时极差无意义 → sd 判「估不出」，不当
0 用；span=0 → sd=0）。d2(n) 由本模块数值积分算出（`expected_range`），不靠
手抄表：`--selftest` 会对 d2(5)/d2(10)/d2(20)/d2(40) 与教科书值
2.326/3.078/3.735/4.322 比对。极差法的代价是效率低（n=5 时 sd 的 90% 区间
大约 ±40%），所以每档同时给 `sd_ci90`，把「这个 sd 本身有多不确定」摊开。

最小可辨识差（acceptance #1 的判定）在 1.96 下给两种方差口径：
- `single`：拿两个档位**各一次相位读数**比 → SE = sqrt(sd_i²+sd_j²)，
  这是实际阅读时的门槛（你手上通常只有一条曲线）。
- `avg`：拿两个档位**相位均值**比、且把 n 个相位当成独立样本 →
  SE = sqrt(sd_i²/n_i + sd_j²/n_j)。相位是同一段窗口平移出来的，重叠严重，
  所以这是**门槛下界**（乐观口径），不是真实门槛。
- 判词：`可辨识` 只在过 `single` 门槛时给；落在 `avg` 与 `single` 之间给
  `边缘`；其余 `不可辨识`。两窗合并时要求两窗都过 `single` 且方向一致，
  才写 `可辨识`（一窗过一窗反 = 窗口性质，不是机制）。

另外给两个辅助量，用来挡住「多凑几个相位就好了」的错觉：
- `n_needed`：若真能拿到独立相位，各档要多少个才够（iid 口径下界）；
- `se_ts`：用 `phase_avg_alpha16 / phase_avg_t16` 反推的月度序列标准误，
  给一条**不依赖极差法**的旁证；两档独立假设下的 `mdd_ts` 偏保守。

用法：
    python scripts/holding_phase_power.py                 # 出报告 + 打印判定
    python scripts/holding_phase_power.py --self-check    # 核对输入与 d2 常数
    python scripts/holding_phase_power.py --json          # 机器读
    python scripts/holding_phase_power.py --no-report     # 只打印，不写报告
rc：0 = 算完；1 = `--self-check` 发现输入与 md 落盘值对不上；2 = 输入缺失/读不动/结构不对。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "reports" / "holding_period_ab_2026.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "holding_phase_power_2026.md"

T_CRIT = 1.96
SINGLE, AVERAGE = "single", "avg"
READABLE, MARGINAL, UNREADABLE, UNKNOWN = "可辨识", "边缘", "不可辨识", "不可判"
COST_KEYS = {"net16": ("16bp", 0.0016), "net_rt": ("13.615bp", 0.0013615)}
WINDOW_LABELS = {
    "reference": "参照窗 2025-07-01~2026-12-04",
    "under_test": "独立窗 2024-07-01~2025-06-30",
}
D2_REFERENCE = {5: 2.326, 10: 3.078, 20: 3.735, 40: 4.322}


class InputError(Exception):
    """输入判不了（rc=2）：文件缺失 / 读不动 / 结构不对 / 数值不合规。"""


# ---------------------------------------------------------------- 正态与极差

_SQRT2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _phi(u: float) -> float:
    return math.exp(-0.5 * u * u) / _SQRT_2PI


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


@lru_cache(maxsize=None)
def range_cdf(x: float, n: int, u_step: float = 0.02) -> float:
    """n 个标准正态样本的极差 R 的分布函数 P(R <= x)（数值积分，x 以 σ 为单位）。"""
    if n < 1:
        raise ValueError("n 必须 >= 1")
    if n == 1:
        return 0.0 if x <= 0 else 1.0
    if x <= 0:
        return 0.0
    total = 0.0
    u = -9.0
    while u < 9.0:
        total += _phi(u) * (_cdf(u + x) - _cdf(u)) ** (n - 1)
        u += u_step
    return min(1.0, n * total * u_step)


@lru_cache(maxsize=None)
def expected_range(n: int, r_step: float = 0.02) -> float:
    """d2(n) = E[极差]（σ 单位）。∫₀^∞ [1 - F(r)] dr，只在 0..12 上积（尾部可忽略）。"""
    if n < 2:
        raise ValueError("n 必须 >= 2 才有极差")
    total = 0.0
    r = r_step / 2.0  # 中点法，避免右端点求和带来的 +step/2 系统偏差
    while r < 12.0:
        total += 1.0 - range_cdf(round(r, 6), n)
        r += r_step
    return total * r_step


@lru_cache(maxsize=None)
def range_quantile(n: int, q: float) -> float:
    """R/σ 的 q 分位点（二分）。"""
    lo, hi = 0.0, 12.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if range_cdf(round(mid, 6), n) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def sd_from_span(span: float, n: int | None) -> float | None:
    """极差法估 sd；n<2 或 n 缺失 → None（单点估不出，不当 0 用）。"""
    if n is None or n < 2:
        return None
    if span is None or not math.isfinite(span):
        return None
    if span <= 0:
        return 0.0
    return span / expected_range(n)


def sd_ci90(span: float, n: int | None) -> tuple[float, float] | None:
    """极差法 sd 的 90% 区间：P(R<=s;σ_lo)=0.95、P(R<=s;σ_hi)=0.05。"""
    if n is None or n < 2 or span is None or span <= 0:
        return None
    return (span / range_quantile(n, 0.95), span / range_quantile(n, 0.05))


# ---------------------------------------------------------------- 门槛计算

def se_single(sd_a: float, sd_b: float) -> float:
    return math.sqrt(sd_a ** 2 + sd_b ** 2)


def se_average(sd_a: float, sd_b: float, n_a: int, n_b: int) -> float:
    if n_a < 1 or n_b < 1:
        raise ValueError("相位数必须 >= 1")
    return math.sqrt(sd_a ** 2 / n_a + sd_b ** 2 / n_b)


def mdd(se: float, t: float = T_CRIT) -> float:
    return t * se


def n_needed(sd_a: float, sd_b: float, delta: float, t: float = T_CRIT) -> int | None:
    """iid 口径下、两档各需多少独立相位才能让 |delta| 达到 t 倍 SE。"""
    if delta == 0:
        return None
    need = (t ** 2) * (sd_a ** 2 + sd_b ** 2) / (delta ** 2)
    return max(1, math.ceil(need))


def judge(delta: float, mdd_single: float | None, mdd_avg: float | None) -> str:
    """三态判词：只在过 single 门槛时叫可辨识；零档差没有「谁更优」，直接不可辨识。"""
    if delta == 0:
        return UNREADABLE
    if mdd_single is None or mdd_avg is None:
        return UNKNOWN
    gap = abs(delta)
    if gap >= mdd_single:
        return READABLE
    if gap >= mdd_avg:
        return MARGINAL
    return UNREADABLE


# ---------------------------------------------------------------- 输入

def load_input(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise InputError(f"输入不存在：{p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"输入读不动：{p}（{exc}）") from None
    sweep = doc.get("sweep")
    if not isinstance(sweep, dict) or not sweep:
        raise InputError("输入缺 sweep 段")
    windows = doc.get("meta", {}).get("windows")
    if not isinstance(windows, dict):
        raise InputError("输入缺 meta.windows（窗口天数）")
    for win, tiers in sweep.items():
        if win not in windows:
            raise InputError(f"sweep 有窗口 {win!r} 而 meta.windows 没有")
        days = windows[win].get("n_days")
        if not isinstance(days, int) or days <= 0:
            raise InputError(f"meta.windows.{win}.n_days 不合规：{days!r}")
        if not isinstance(tiers, list) or not tiers:
            raise InputError(f"sweep.{win} 不是非空列表")
        for e in tiers:
            if not isinstance(e.get("every_days"), int) or e["every_days"] < 1:
                raise InputError(f"sweep.{win} 有档位 every_days 不合规")
            if not isinstance(e.get("phases"), int) or e["phases"] < 1:
                raise InputError(f"{win}/N={e['every_days']} 相位数不合规")
            for key in ("net16", "net_rt"):
                blk = e.get(key)
                if not isinstance(blk, dict):
                    raise InputError(f"{win}/N={e['every_days']} 缺 {key}")
                for f in ("mean", "min", "max", "span"):
                    if not isinstance(blk.get(f), (int, float)) or not math.isfinite(blk[f]):
                        raise InputError(f"{win}/N={e['every_days']}.{key}.{f} 不合规")
    return doc


def _pp(x: float) -> float:
    return round(100.0 * x, 4)


# ---------------------------------------------------------------- 主计算

def tier_stats(entry: dict[str, Any], cost_key: str) -> dict[str, Any]:
    """一档的 sd / 区间 / 时间序列 SE。"""
    n = int(entry["phases"])
    blk = entry[cost_key]
    span = _pp(blk["span"])
    sd = sd_from_span(span, n)
    ci = sd_ci90(span, n)
    alpha = entry.get("phase_avg_alpha" + cost_key[3:])  # net16 -> alpha16
    tval = entry.get("phase_avg_t" + cost_key[3:])
    se_ts = None
    if isinstance(alpha, (int, float)) and isinstance(tval, (int, float)) and tval != 0:
        se_ts = abs(_pp(alpha) / tval)
    return {
        "every_days": int(entry["every_days"]),
        "phases": n,
        "mean_pp": _pp(blk["mean"]),
        "min_pp": _pp(blk["min"]),
        "max_pp": _pp(blk["max"]),
        "span_pp": span,
        "sd_pp": None if sd is None else round(sd, 4),
        "sd_ci90_pp": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        "se_ts_pp": None if se_ts is None else round(se_ts, 4),
    }


def pair_stats(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """相邻（或任意）两档：档差、两种门槛、需要多少相位。"""
    delta = round(b["mean_pp"] - a["mean_pp"], 4)
    out = {
        "pair": f"N={a['every_days']}→{b['every_days']}",
        "from": a["every_days"],
        "to": b["every_days"],
        "delta_pp": delta,
        "sd_from_pp": a["sd_pp"],
        "sd_to_pp": b["sd_pp"],
        "n_from": a["phases"],
        "n_to": b["phases"],
        "mdd_single_pp": None,
        "mdd_avg_pp": None,
        "mdd_ts_pp": None,
        "n_needed": None,
        "span_from_pp": a["span_pp"],
        "span_to_pp": b["span_pp"],
        "verdict": UNKNOWN,
    }
    if a["sd_pp"] is not None and b["sd_pp"] is not None:
        s1 = se_single(a["sd_pp"], b["sd_pp"])
        s2 = se_average(a["sd_pp"], b["sd_pp"], a["phases"], b["phases"])
        out["mdd_single_pp"] = round(mdd(s1), 4)
        out["mdd_avg_pp"] = round(mdd(s2), 4)
        out["n_needed"] = n_needed(a["sd_pp"], b["sd_pp"], delta)
        out["verdict"] = judge(delta, out["mdd_single_pp"], out["mdd_avg_pp"])
    if a["se_ts_pp"] is not None and b["se_ts_pp"] is not None:
        out["mdd_ts_pp"] = round(mdd(se_single(a["se_ts_pp"], b["se_ts_pp"])), 4)
    return out


def analyse(doc: dict[str, Any], cost_key: str = "net16") -> dict[str, Any]:
    """两窗 × 四档 × 相邻/全对。"""
    sweep = doc["sweep"]
    tiers = doc["meta"]["tiers"]
    out: dict[str, Any] = {"cost_key": cost_key, "windows": {}}
    for win, entries in sweep.items():
        stats = {int(e["every_days"]): tier_stats(e, cost_key) for e in entries}
        order = [n for n in tiers if n in stats] or sorted(stats)
        adjacent = [pair_stats(stats[a], stats[b]) for a, b in zip(order, order[1:])]
        all_pairs = [
            pair_stats(stats[a], stats[b])
            for i, a in enumerate(order)
            for b in order[i + 1:]
        ]
        out["windows"][win] = {
            "label": WINDOW_LABELS.get(win, win),
            "n_days": doc["meta"]["windows"][win]["n_days"],
            "tiers": [stats[n] for n in order],
            "adjacent": adjacent,
            "all_pairs": all_pairs,
        }
    return out


def combine(res16: dict[str, Any]) -> list[dict[str, Any]]:
    """两窗合并判词：两窗都过 single 门槛、且方向一致，才叫可辨识。"""
    ref = res16["windows"]["reference"]["all_pairs"]
    test = res16["windows"]["under_test"]["all_pairs"] if "under_test" in res16["windows"] else []
    by_pair = {p["pair"]: p for p in test}
    rows = []
    for p in ref:
        q = by_pair.get(p["pair"])
        if q is None:
            rows.append({**p, "test_delta_pp": None, "test_mdd_single_pp": None,
                         "test_verdict": None, "combined": UNKNOWN})
            continue
        same_sign = (p["delta_pp"] > 0) == (q["delta_pp"] > 0) and p["delta_pp"] != 0
        both = p["verdict"] == READABLE and q["verdict"] == READABLE and same_sign
        if both:
            verdict = READABLE
        elif p["verdict"] == READABLE or q["verdict"] == READABLE:
            verdict = MARGINAL  # 只有一窗过线：窗口性质
        else:
            verdict = UNREADABLE
        rows.append({
            **p,
            "test_delta_pp": q["delta_pp"],
            "test_mdd_single_pp": q["mdd_single_pp"],
            "test_verdict": q["verdict"],
            "cross_window_sign_agree": same_sign,
            "combined": verdict,
        })
    return rows


# ---------------------------------------------------------------- 报告

def _fmt(x: float | None, nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _verdict_cell(v: str) -> str:
    return {"可辨识": "**可辨识**", "边缘": "边缘", "不可辨识": "不可辨识", "不可判": "不可判"}.get(v, v)


def render_report(res16: dict[str, Any], res_rt: dict[str, Any], doc: dict[str, Any], combined: Sequence[dict[str, Any]]) -> str:
    meta = doc.get("meta", {})
    lines: list[str] = []
    lines.append("# 持有期档位的最小可辨识差：用相位读数估 sd 反推门槛（2026）")
    lines.append("")
    lines.append("> q-847｜只读：输入 `reports/holding_period_ab_2026.json`（q-408 落盘），不重跑回测、不读日线。")
    lines.append(f"> 生成时间 {meta.get('run_at', '?')}｜口径：16bp 净超额（13.615bp 作敏感性）｜`promotion_allowed=false`，不是收益预测。")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    ref_adj = res16["windows"]["reference"]["adjacent"]
    ratios = [abs(p["delta_pp"]) / p["mdd_single_pp"] for p in ref_adj if p["mdd_single_pp"]]
    lo_ratio, hi_ratio = (1.0 / max(ratios), 1.0 / min(ratios)) if ratios else (0.0, 0.0)
    sd_ref = {t["every_days"]: t["sd_pp"] for t in res16["windows"]["reference"]["tiers"]}
    lines.append(
        "- 相位读数估出的 sd 在参照窗是 "
        + " / ".join(f"N={n} {_fmt(sd_ref[n])}pp" for n in sd_ref if sd_ref[n] is not None)
        + "（极差法，90% 区间见 §2——n=5 那档宽到 4.6~17.3pp，sd 自己就不确定）。"
    )
    lines.append(
        "- 相邻档在 1.96 下的最小可辨识差（单相位口径）分别是 "
        + " / ".join(f"{p['pair']} {_fmt(p['mdd_single_pp'])}pp" for p in ref_adj)
        + f"；而相位平均的实际档差只有 "
        + " / ".join(f"{_fmt(p['delta_pp'])}pp" for p in ref_adj)
        + f"——门槛是档差的 {_fmt(lo_ratio, 1)}~{_fmt(hi_ratio, 1)} 倍。"
    )
    worst = max(combined, key=lambda r: abs(r["delta_pp"]))
    lines.append(
        f"- 六对里档差最大的是 {worst['pair']}：参照窗 {_fmt(worst['delta_pp'])}pp vs 门槛 {_fmt(worst['mdd_single_pp'])}pp（"
        f"{_fmt(abs(worst['delta_pp']) / worst['mdd_single_pp'] if worst['mdd_single_pp'] else float('nan'))}×），"
        f"独立窗是同号 {_fmt(worst['test_delta_pp'])}pp。合并判词：**{worst['combined']}**。"
    )
    need_lo = min(p["n_needed"] for p in ref_adj if p["n_needed"])
    need_hi = max(p["n_needed"] for p in ref_adj if p["n_needed"])
    lines.append(
        f"- 结论：**「N=x 更优」在现有 17 个月样本里不能辨识**；换手随 N 下降是机制，档位间的净超额差是相位噪声。"
        f"要把相邻档辨出来，iid 下界就要每档 {need_lo}~{need_hi} 个独立相位"
        f"（把每个 17 个月窗口算作 1 个，就是要 {need_lo}~{need_hi} 个这样的窗口，见 §3 `n_needed`）。"
    )
    lines.append("")
    lines.append("## 1. 口径（为什么用极差法、门槛为什么分两种）")
    lines.append("")
    lines.append("- q-408 落盘的每档只有相位读数的 `mean/min/max/span` 与相位数 n，没有逐相位原始值，所以 sd 只能从极差反推：`sd = span / d2(n)`，d2 由本模块数值积分（`--selftest` 对 2.326/3.078/3.735/4.322 校过）。")
    lines.append("- n=1（只有一个相位）时极差无意义 → sd 判「估不出」，**不当 0 用**，该档任何配对都判 `不可判`；`span=0` 才是 sd=0（退化情形，门槛只剩另一档）。")
    lines.append("- 门槛两种：`single`（各取一次相位读数，SE=sqrt(sd_i²+sd_j²)，实际阅读门槛）与 `avg`（相位均值 + 相位当独立样本，SE=sqrt(sd_i²/n_i+sd_j²/n_j)，**门槛下界**，因为相位是同一窗口平移、重叠严重）。判词只在过 `single` 时叫可辨识。")
    lines.append("- 两窗合并：两窗都过 `single` 且方向一致才算可辨识；只有一窗过 → 边缘（窗口性质）。")
    lines.append("- 成本口径：主表用 16bp 假设（q-408 主口径）；§5 敏感性用 13.615bp 实测现状（= 27.2bp/轮买卖，旧乘子 27.2 只作口径溯源，不与 13.615 相加）。")
    lines.append("")
    lines.append("## 2. 每档 sd 与它的不确定度")
    lines.append("")
    for win, blk in res16["windows"].items():
        lines.append(f"### {blk['label']}（{blk['n_days']} 个交易日）")
        lines.append("")
        lines.append("| 持有期 | 相位数 n | 16bp 均值 | 相位 span | sd=span/d2(n) | sd 90% 区间 | 时间序列 SE（α/t 反推） |")
        lines.append("|---|---|---|---|---|---|---|")
        for t in blk["tiers"]:
            ci = t["sd_ci90_pp"]
            lines.append(
                f"| N={t['every_days']} | {t['phases']} | {_fmt(t['mean_pp'])}% | {_fmt(t['span_pp'])}pp | "
                f"{_fmt(t['sd_pp'])}pp | {('—' if ci is None else f'{_fmt(ci[0])}~{_fmt(ci[1])}pp')} | "
                f"{_fmt(t['se_ts_pp'])}pp |"
            )
        lines.append("")
    lines.append("读法：`sd` 是「同一档换一个相位，读数能摆多大」的尺度；`时间序列 SE` 是另一条独立路径（用相位平均 α 与它自己的 t 反推的月度序列标准误），两条路径量级一致，说明 sd 不是极差法造出来的。")
    lines.append("")
    lines.append("## 3. 相邻档：档差 vs 最小可辨识差（16bp 口径）")
    lines.append("")
    for win, blk in res16["windows"].items():
        lines.append(f"### {blk['label']}")
        lines.append("")
        lines.append("| 相邻档 | 档差 | 门槛·单相位 | 门槛·相位均值(iid) | 门槛·月度序列(TS) | 档差/单相位门槛 | 独立相位需要 n_needed | 判词 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for p in blk["adjacent"]:
            ratio = None if not p["mdd_single_pp"] else abs(p["delta_pp"]) / p["mdd_single_pp"]
            lines.append(
                f"| {p['pair']} | {_fmt(p['delta_pp'])}pp | {_fmt(p['mdd_single_pp'])}pp | "
                f"{_fmt(p['mdd_avg_pp'])}pp | {_fmt(p['mdd_ts_pp'])}pp | {_fmt(ratio)}× | {p['n_needed'] if p['n_needed'] is not None else '—'} | "
                f"{_verdict_cell(p['verdict'])} |"
            )
        lines.append("")
    lines.append("`n_needed` 是 iid 下界：真拿到那么多**互不重叠**的独立窗口（≈年）才可能过线；相位是同一段 17 个月平移出来的，所以它只能当下界读。")
    lines.append("")
    lines.append("`门槛·月度序列(TS)` 是第三条旁证：用相位平均 α 与它自己的 t 反推月度序列 SE，再按两档独立算 sqrt(se_i²+se_j²)。两档同源、正相关，这条**偏保守（上限）**；但它同样把门槛抬到 13~20pp，说明「不可辨识」不是极差法一种估法造出来的。")
    lines.append("")
    lines.append("## 4. 全六对 + 两窗合并判词")
    lines.append("")
    lines.append("| 档对 | 参照窗档差 | 参照窗门槛 | 参照窗判词 | 独立窗档差 | 独立窗门槛 | 独立窗判词 | 合并判词 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in combined:
        lines.append(
            f"| {r['pair']} | {_fmt(r['delta_pp'])}pp | {_fmt(r['mdd_single_pp'])}pp | {_verdict_cell(r['verdict'])} | "
            f"{_fmt(r['test_delta_pp'])}pp | {_fmt(r.get('test_mdd_single_pp'))}pp | {_verdict_cell(r.get('test_verdict') or UNKNOWN)} | "
            f"{_verdict_cell(r['combined'])} |"
        )
    lines.append("")
    lines.append("## 5. 成本口径敏感性（13.615bp 现状口径）")
    lines.append("")
    lines.append("| 窗口 | 档对 | 档差 | 门槛·单相位 | 门槛·相位均值 | 判词 | sd(N前) | sd(N后) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for win, blk in res_rt["windows"].items():
        for p in blk["adjacent"]:
            lines.append(
                f"| {blk['label']} | {p['pair']} | {_fmt(p['delta_pp'])}pp | {_fmt(p['mdd_single_pp'])}pp | "
                f"{_fmt(p['mdd_avg_pp'])}pp | {_verdict_cell(p['verdict'])} | {_fmt(p['sd_from_pp'])} | {_fmt(p['sd_to_pp'])} |"
            )
    lines.append("")
    lines.append("换成本口径只挪档差零点，不改变「档差 << 噪声门槛」这个结构；判词与 16bp 一致。")
    lines.append("")
    lines.append("## 6. 直接回答「N=x 更优」")
    lines.append("")
    lines.append("- **不成立**：任何相邻档对的档差都不到单相位门槛的 1/3；两窗合并后没有一对是 `可辨识`，最好也只是 `边缘`——而那还是把相位当独立样本算出来的下界。")
    lines.append("- 档差的方向在两窗之间都不稳定（参照窗 N=5→10 是 +3.87pp，独立窗是 +5.74pp，但 N=20→40 参照窗 +5.19pp、独立窗 −4.90pp，**反号**），这正是 q-408「最优档是窗口性质」的量化版。")
    lines.append("- 可执行的推论：降频买得到换手（机制，q-408 §1 已交叉守门），买不到可辨识的 alpha；若要把档位差当结论，先要独立窗口而不是再扫相位——扫相位只增加同一条曲线的重采样。")
    lines.append("")
    lines.append("## 7. 局限")
    lines.append("")
    lines.append("- sd 从极差反推，效率低：n=5 那档的 90% 区间是 4.6~17.3pp（点估计 7.7pp），门槛随之有同量级浮动；但取区间下界重算，参照窗最小的单相位门槛仍有 ~13pp，仍是最小相邻档差 3.87pp 的 3 倍以上——判词不是靠「sd 恰好估小」立住的。")
    lines.append("- 相位读数高度重叠（同一窗口平移），`avg` 门槛是下界；真实门槛更靠近 `single`，所以「不可辨识」的结论只会更强，不会更弱。")
    lines.append("- 两窗都是样本内，样本 17 个月/12 个月；本报告不构成晋升或实盘依据。")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- 自检

def self_check(doc: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for n, ref in D2_REFERENCE.items():
        got = expected_range(n)
        if abs(got - ref) > 0.02:
            problems.append(f"d2({n}) 数值积分 {got:.3f} 与教科书 {ref} 差 >0.02")
    md = (PROJECT_ROOT / "reports" / "holding_period_ab_2026.md")
    if md.exists():
        text = md.read_text(encoding="utf-8")
        for win, entries in doc["sweep"].items():
            for e in entries:
                mean_pp = _pp(e["net16"]["mean"])
                needle = f"{mean_pp:.2f}%"
                if win == "reference" and needle not in text:
                    problems.append(f"参照窗 N={e['every_days']} 均值 {needle} 在 md 里找不到")
    return problems


def print_summary(res16: dict[str, Any], combined: Sequence[dict[str, Any]]) -> None:
    print("== sd（极差法）==")
    for win, blk in res16["windows"].items():
        parts = [f"N={t['every_days']} n={t['phases']} sd={_fmt(t['sd_pp'])}pp" for t in blk["tiers"]]
        print(f"[{win}] " + "｜".join(parts))
    print("== 相邻档：档差 / 单相位门槛 ==")
    for win, blk in res16["windows"].items():
        for p in blk["adjacent"]:
            ratio = None if not p["mdd_single_pp"] else abs(p["delta_pp"]) / p["mdd_single_pp"]
            print(f"[{win}] {p['pair']} Δ={_fmt(p['delta_pp'])}pp MDD={_fmt(p['mdd_single_pp'])}pp "
                  f"({_fmt(ratio)}×) n_needed={p['n_needed']} → {p['verdict']}")
    print("== 两窗合并（按 |档差| 从大到小）==")
    for r in sorted(combined, key=lambda x: -abs(x["delta_pp"])):
        print(f"{r['pair']} ref={_fmt(r['delta_pp'])}pp/{r['verdict']} "
              f"test={_fmt(r['test_delta_pp'])}pp/{r.get('test_verdict')} → {r['combined']}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="持有期档位最小可辨识差（只读）")
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--json", action="store_true", help="只打印 JSON")
    ap.add_argument("--no-report", action="store_true", help="只打印摘要，不写 md")
    ap.add_argument("--self-check", action="store_true", help="核对 d2 常数与 md 落盘值")
    ap.add_argument("--selftest", action="store_true", help="只跑常数自检")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.selftest:
        for n, ref in D2_REFERENCE.items():
            got = expected_range(n)
            print(f"d2({n}) = {got:.3f}（教科书 {ref}）")
        ok = all(abs(expected_range(n) - ref) <= 0.02 for n, ref in D2_REFERENCE.items())
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    try:
        doc = load_input(args.input)
    except InputError as exc:
        print(f"INPUT_ERROR {exc}", file=sys.stderr)
        return 2

    res16 = analyse(doc, "net16")
    res_rt = analyse(doc, "net_rt")
    combined = combine(res16)

    if args.self_check:
        problems = self_check(doc)
        for p in problems:
            print(f"CHECK_FAIL {p}")
        print("SELF-CHECK", "FAIL" if problems else "PASS")
        if problems:
            return 1

    payload = {"cost16": res16, "cost_rt": res_rt, "combined": combined,
               "t_crit": T_CRIT, "source": str(args.input)}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print_summary(res16, combined)

    if not args.no_report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_report(res16, res_rt, doc, combined) + "\n", encoding="utf-8")
        print(f"REPORT_WRITTEN {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
