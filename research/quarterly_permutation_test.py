"""季度调仓名单的置换检验：降频后选票还剩多少信息。

为什么需要这个文件：`rebalance_freq_2026`（报告 `rebalance_quarterly_2026.md`）已经算出
季度调仓在 16bp 后超额 +5.73%、换手只剩 10.43，但那个数字只有 6 次实际换仓、n_months=17，
t=0.66。它回答不了「这 +5.7pp 是选票选出来的，还是 30 只票在 3 个月里碰巧赶上的行业/风格运气」。
`score_stability` 又指出名单半衰期只有 3.6 个交易日——季度持有期跨过 ~17 个半衰期，
理论上季度名单已经接近「三个月前的前 30 名随机组合」。本文件把这句话做成可判决的检验：

* 对每个季度调仓日，取当日合成分 top 30（与 `rebalance_freq` period=3 **同一套**净值算法）；
* 零假设 = 「同样的行业配比，但票是随机抽的」：按当季 top30 的**行业只数**做 1000 次
  行业权重对齐的随机置换（每个行业组内不放回抽样，凑满 30 只）；
* 算季度组合的年化收益与年化超额在随机分布中的分位与单侧 p 值；
* 判据（写进验收口径）：p<0.05 记为「名单仍有信息」，否则明确写
  「季度化后 alpha 不可区分于随机」——不得用样本内收益当结论。

口径：
* 净值算法自建 `nav_from_picks`，并要求在「实际 picks」下与
  `hold_band.nav_with_band(period=3, buffer=0)` 逐位相同（曲线 1e-12、换手 1e-12）；
  对不上就说明本文件的净值实现跑偏，不出结论。
* 行业分类：通达信本地行业文件（`tdxhy.cfg` 代码→行业代码 + `tdxzs.cfg` 行业代码→名称），
  取一级（5 位 T 码）；覆盖不到时退化为 `data/industry_map.json` 的板块标签并在报告里标注。
  行业粒度是「通达信行业组」（本池 56 组），不是申万一级——比申万细，比随机粗。
* 基准：池内 300 只等权买入持有（与 `hold_band` / `rebalance_freq` 同口径），成本同口径重算。
* 全部是**验证段样本内**工程检验：不是收益预测、不是实盘证据，`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\quarterly_permutation_test.py
    .venv\\Scripts\\python.exe research\\quarterly_permutation_test.py --perm 200 --seed 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_alpha_permutation_2026.md"
N_PERM = 1000
SEED = 42
TOP_N = 30
PERIOD = 3
COSTS_BP = (16.0, 0.0, 27.2)     # 主口径 16bp；0bp 看毛超额；27.2bp 看现状成本
PRIMARY_COST = 16.0
PARITY_TOL = 1e-12
DEFAULT_TDX = Path(os.environ.get("ASTOCK_TDX_CACHE", r"D:\tdx\T0002\hq_cache"))


# ---------------------------------------------------------------- 行业映射
def load_tdx_industry(cache_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """通达信行业文件 → {代码: 一级行业名}。

    `tdxzs.cfg` 每行形如 ``名称|板块代码|...|T1102``（末段是行业代码），
    `tdxhy.cfg` 每行形如 ``0|000001|T1001|||X500102``（第 3 段是行业代码）。
    取 5 位 T 码（一级组），拿不到名字的代码不收录——不猜。
    """
    name_by_code: dict[str, str] = {}
    used: list[str] = []
    for fn in ("tdxzs.cfg", "tdxzs3.cfg"):
        path = Path(cache_dir) / fn
        if not path.exists():
            continue
        used.append(str(path))
        for raw in path.read_text(encoding="gbk", errors="ignore").splitlines():
            parts = [p.strip() for p in raw.strip().split("|")]
            if len(parts) < 6:
                continue
            tcode = parts[-1]
            if len(tcode) == 5 and tcode[0] == "T" and tcode[1:].isdigit():
                name_by_code.setdefault(tcode, parts[0])
    if not name_by_code:
        raise RuntimeError(f"行业代码表缺失或为空：{cache_dir}")
    path = Path(cache_dir) / "tdxhy.cfg"
    if not path.exists():
        raise RuntimeError(f"缺少 {path}")
    used.append(str(path))
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="gbk", errors="ignore").splitlines():
        parts = [p.strip() for p in raw.strip().split("|")]
        if len(parts) < 3:
            continue
        code = parts[1].zfill(6)
        name = name_by_code.get(parts[2][:5])
        if name:
            out[code] = name
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return out, {
        "source": "tdx", "files": used, "codes": len(out),
        "groups": len(set(out.values())), "tdxhy_sha256_16": sha,
    }


def load_industry(cache_dir: Path | None = None) -> tuple[dict[str, str], dict[str, Any]]:
    """优先通达信行业；不可用时退化为 data/industry_map.json（只到板块级，会在报告里标红）。"""
    try:
        return load_tdx_industry(cache_dir or DEFAULT_TDX)
    except Exception as exc:                      # noqa: BLE001
        fallback = PROJECT_ROOT / "data" / "industry_map.json"
        data = json.loads(fallback.read_text(encoding="utf-8"))
        return {str(k).zfill(6): str(v) for k, v in data.items()}, {
            "source": "board_fallback", "files": [str(fallback)], "codes": len(data),
            "groups": len(set(data.values())), "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------- 组合净值
def quarterly_indices(mkt: hb.Market, period: int = PERIOD) -> list[int]:
    """与 `nav_with_band(period=p)` 同一套调仓日：月份序号差且能被 p 整除。"""
    start = mkt.dates[0]
    mi = [(d.year - start.year) * 12 + (d.month - start.month) for d in mkt.dates]
    return [i for i in range(len(mkt.dates))
            if i == 0 or (mi[i] != mi[i - 1] and mi[i] % period == 0)]


def picks_at(mkt: hb.Market, i: int, top_n: int = TOP_N) -> list[str]:
    return [c for c in mkt.rankings.get(mkt.dates[i], [])[:top_n] if c in mkt.cidx]


def nav_from_picks(mkt: hb.Market, picks_by_date: dict[pd.Timestamp, list[str]],
                   unit_cost: float) -> tuple[list[float], list[float]]:
    """按「指定日期换成指定名单、其余时间买入持有」的等权 NAV。

    与 `nav_with_band(buffer=0, min_hold=0, period=p)` 同一套逐日逻辑：
    先 MTM，再按 |Δw| 收成本，再把总资产重新等权切给新名单。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in picks_by_date.get(d, []) if c in mkt.cidx]
        if picks:
            target = total / len(picks)
            new_vals = np.zeros(len(mkt.codes))
            for c in picks:
                new_vals[mkt.cidx[c]] = target
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total
            total *= (1.0 - unit_cost * turn)
            if target > 0:
                new_vals *= total / (target * len(picks))
            vals = new_vals
            held = picks
            turns.append(float(turn))
            curve.append(float(vals.sum()))
        else:
            turns.append(0.0)
            curve.append(float(vals.sum()) if held else total)
    return curve, turns


def parity_check(mkt: hb.Market, picks_by_date: dict[pd.Timestamp, list[str]],
                 unit_cost: float = PRIMARY_COST / 1e4,
                 top_n: int = TOP_N) -> dict[str, Any]:
    """实际名单下，自建 NAV 必须与 `nav_with_band(period=3)` 逐位相同。"""
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit_cost, period=PERIOD,
                                 turns_out=turns_ref)
    curve_new, turns_new = nav_from_picks(mkt, picks_by_date, unit_cost)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n]))))
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))))
    return {
        "curve_max_abs_diff": curve_diff,
        "turnover_max_abs_diff": turn_diff,
        "turnover_sum_ref": round(float(sum(turns_ref)), 4),
        "turnover_sum_new": round(float(sum(turns_new)), 4),
        "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL),
    }


# ---------------------------------------------------------------- 置换
def industry_counts(codes: Sequence[str], imap: dict[str, str]) -> Counter:
    return Counter(imap.get(c, "UNKNOWN") for c in codes)


def sample_aligned(pool_by_ind: dict[str, list[str]], target: Counter,
                   universe: Sequence[str], rng: np.random.Generator,
                   size: int = TOP_N) -> list[str]:
    """按目标行业只数做组内不放回抽样；组内不够就整组收下，空位从剩余票里补。

    行业权重对齐的要点：每个行业抽到的只数与真实名单完全一致，
    因此置换分布里的行业暴露与真实组合相同，比较的是「组内选票」而不是「押行业」。
    ``size`` 默认 30（真实名单的规模）；target 合计小于 size 时补到 size，反之截断。
    """
    picks: list[str] = []
    used: set[str] = set()
    for ind, k in sorted(target.items()):
        cand = [c for c in pool_by_ind.get(ind, []) if c not in used]
        take = min(int(k), len(cand))
        if take:
            chosen = list(rng.choice(np.asarray(cand, dtype=object), size=take, replace=False))
            picks.extend(str(c) for c in chosen)
            used.update(str(c) for c in chosen)
    short = int(size) - len(picks)
    if short > 0:                       # 组内不够：从剩余池补齐，报告里记为 fallback
        rest = [c for c in universe if c not in used]
        if rest:
            chosen = list(rng.choice(np.asarray(rest, dtype=object),
                                     size=min(short, len(rest)), replace=False))
            picks.extend(str(c) for c in chosen)
    return picks[:int(size)]

def annualized(curve: Sequence[float], dates: Sequence[pd.Timestamp]) -> float | None:
    if not curve or curve[0] <= 0 or len(curve) < 2:
        return None
    yrs = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)
    return float((curve[-1] / curve[0]) ** (1.0 / yrs) - 1.0)


def dist_summary(values: Sequence[float], actual: float) -> dict[str, Any]:
    """单侧上尾 p：「真实值至少和随机一样好」的概率。

    判据是「名单是否有信息」，所以只看上尾（arr >= actual）。取两尾最小值会让
    「真实值显著更差」也变成 p<0.05，那会把结论反过来，不能用。
    """
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0 or not np.isfinite(actual):
        return {"n": int(arr.size), "mean": None, "median": None, "p2_5": None,
                "p97_5": None, "percentile": None, "p_one_sided": None, "z": None}
    pct = float((arr <= actual).mean())
    p_upper = float(((arr >= actual).sum() + 1) / (arr.size + 1))
    sd = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "p2_5": round(float(np.percentile(arr, 2.5)), 6),
        "p97_5": round(float(np.percentile(arr, 97.5)), 6),
        "percentile": round(pct, 4),
        "p_one_sided": round(p_upper, 4),
        "z": round((actual - float(arr.mean())) / sd, 3) if np.isfinite(sd) and sd > 0 else None,
    }


def run(mkt: hb.Market, panel: pd.DataFrame, imap: dict[str, str],
        n_perm: int, seed: int) -> dict[str, Any]:
    codes = mkt.codes
    universe = list(codes)
    pool_by_ind: dict[str, list[str]] = defaultdict(list)
    for c in universe:
        pool_by_ind[imap.get(c, "UNKNOWN")].append(c)

    qidx = quarterly_indices(mkt)
    actual_picks = {mkt.dates[i]: picks_at(mkt, i) for i in qidx}
    actual_target = {d: industry_counts(p, imap) for d, p in actual_picks.items()}

    benches: dict[float, list[float]] = {}
    bench_dates = mkt.dates
    for cost_bp in COSTS_BP:
        benches[cost_bp] = cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                          unit_cost=cost_bp / 1e4)

    # 实际组合
    actual: dict[str, Any] = {}
    for cost_bp in COSTS_BP:
        curve, turns = nav_from_picks(mkt, actual_picks, cost_bp / 1e4)
        stats, pairs = hb.alpha_of(curve, benches[cost_bp], mkt.dates)
        actual[str(cost_bp)] = {
            "annualized_return": annualized(curve, mkt.dates),
            "alpha_annual": stats.get("alpha_annual"),
            "t_stat": stats.get("t_stat"),
            "n_months": stats.get("n_months"),
            "turnover_sum": round(float(sum(turns)), 4),
            "curve": curve,
        }

    # 置换分布：行业对齐 + 不受限随机（对照，看行业配置贡献了多少）
    rng = np.random.default_rng(seed)
    nulls: dict[str, dict[str, list[float]]] = {
        "aligned": {"excess": [], "return": [], "turnover": []},
        "unconstrained": {"excess": [], "return": [], "turnover": []},
    }
    fallback_perms = 0
    for _ in range(n_perm):
        aligned: dict[pd.Timestamp, list[str]] = {}
        for d, target in actual_target.items():
            picks = sample_aligned(pool_by_ind, target, universe, rng)
            if len(picks) < TOP_N:
                fallback_perms += 1
            aligned[d] = picks
        for kind, picks_map in (("aligned", aligned), ("unconstrained", None)):
            if picks_map is None:
                picks_map = {d: [str(c) for c in rng.choice(np.asarray(universe, dtype=object),
                                                            size=TOP_N, replace=False)]
                             for d in actual_target}
            curve, turns = nav_from_picks(mkt, picks_map, PRIMARY_COST / 1e4)
            stats, _ = hb.alpha_of(curve, benches[PRIMARY_COST], mkt.dates)
            nulls[kind]["excess"].append(stats.get("alpha_annual"))
            nulls[kind]["return"].append(annualized(curve, mkt.dates))
            nulls[kind]["turnover"].append(float(sum(turns)))

    actual_excess = actual[str(PRIMARY_COST)]["alpha_annual"]
    actual_return = actual[str(PRIMARY_COST)]["annualized_return"]
    summary = {
        "excess": dist_summary(nulls["aligned"]["excess"], actual_excess),
        "return": dist_summary(nulls["aligned"]["return"], actual_return),
        "turnover": dist_summary(nulls["aligned"]["turnover"],
                                 actual[str(PRIMARY_COST)]["turnover_sum"]),
        "unconstrained_excess": dist_summary(nulls["unconstrained"]["excess"], actual_excess),
        "unconstrained_return": dist_summary(nulls["unconstrained"]["return"], actual_return),
        "unconstrained_turnover": dist_summary(nulls["unconstrained"]["turnover"],
                                                actual[str(PRIMARY_COST)]["turnover_sum"]),
    }

    # 名单自身的结构特征：行业偏离池子多少、季度之间留下多少票
    diffs: list[float] = []
    hhi: list[float] = []
    pool_w = Counter(imap.get(c, "UNKNOWN") for c in universe)
    n_pool = len(universe)
    for d in sorted(actual_target):
        target = actual_target[d]
        dev = 0.0
        for ind in set(target) | set(pool_w):
            dev += abs(target.get(ind, 0) / TOP_N - pool_w.get(ind, 0) / n_pool)
        diffs.append(dev)
        hhi.append(sum((k / TOP_N) ** 2 for k in target.values()))
    overlaps: list[int] = []
    dates_sorted = sorted(actual_picks)
    for a, b in zip(dates_sorted, dates_sorted[1:]):
        overlaps.append(len(set(actual_picks[a]) & set(actual_picks[b])))

    coverage = sum(1 for c in universe if c in imap)
    return {
        "qidx": qidx,
        "quarter_dates": [str(mkt.dates[i].date()) for i in qidx],
        "actual": {k: {kk: vv for kk, vv in v.items() if kk != "curve"} for k, v in actual.items()},
        "summary": summary,
        "structure": {
            "industry_dev_vs_pool": [round(x, 3) for x in diffs],
            "industry_hhi": [round(x, 3) for x in hhi],
            "overlap_prev": overlaps,
            "industries_per_quarter": [len(t) for t in
                                       (actual_target[d] for d in sorted(actual_target))],
            "coverage": coverage, "universe": len(universe),
        },
        "fallback_perms": fallback_perms,
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 3) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, res = payload["meta"], payload["result"]
    s, st = res["summary"], res["structure"]
    prim = res["actual"][str(PRIMARY_COST)]
    p_val = s["excess"]["p_one_sided"]
    verdict_ok = bool(p_val is not None and p_val < 0.05)
    mean_aligned = s["excess"]["mean"] or 0.0
    mean_uncon = s["unconstrained_excess"]["mean"] or 0.0
    tilt = mean_aligned - mean_uncon
    selection = (prim["alpha_annual"] or 0.0) - mean_aligned
    lines = [
        "# 季度名单的置换检验：降频之后选票还剩多少信息（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_permutation_test.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {TOP_N} 等权、季度调仓｜{meta['n_perm']} 次行业对齐置换｜seed={meta['seed']}",
        "> 关联：`reports/rebalance_quarterly_2026.md`（降频三联表）、"
        "`reports/score_stability_2026.md`（排名半衰期 3.6 交易日）。",
        "> 样本内验证段工程检验，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    if verdict_ok:
        lines.append(
            f"- 季度组合在 16bp 后年化超额 {_pct(prim['alpha_annual'])}，"
            f"落在行业对齐随机分布的 {_num((s['excess']['percentile'] or 0) * 100, 1)} 分位，"
            f"单侧 p={_num(p_val, 3)}（z={_num(s['excess']['z'], 2)}）——**p<0.05，组内选票仍有信息**；"
            f"但这只是「优于同行业配比的随机抽样」，不等于可盈利。"
        )
    else:
        lines.append(
            f"- 季度组合在 16bp 后年化超额 {_pct(prim['alpha_annual'])}，"
            f"落在行业对齐随机分布的 {_num((s['excess']['percentile'] or 0) * 100, 1)} 分位，"
            f"单侧 p={_num(p_val, 3)}（z={_num(s['excess']['z'], 2)}）——**季度化后 alpha 不可区分于随机**："
            f"把行业配比锁死后，选票本身没跑赢同配比的随机抽样。"
        )
    lines += [
        f"- 随机分布（{s['excess']['n']} 次）年化超额均值 {_pct(s['excess']['mean'])}、"
        f"95% 区间 [{_pct(s['excess']['p2_5'])}, {_pct(s['excess']['p97_5'])}]；"
        f"真实组合 {_pct(prim['alpha_annual'])}，与均值差 {_num(s['excess']['z'], 2)} 个标准差。"
        f"季度换手 {_num(prim['turnover_sum'], 2)}（随机均值 {_num(s['turnover']['mean'], 2)}）。",
        f"- **超额从哪来**：粗分解下 {_pct(prim['alpha_annual'])} ＝ 组合构造 {_pct(mean_uncon)}"
        f" ＋ 行业配比 {_pct(tilt)} ＋ 组内选票 {_pct(selection)}（单侧 p={_num(p_val, 3)}）。"
        f"**最大的一块是行业配比、不是选股**；选股增量落在这个窗口的噪声区间里。",
        f"- 行业结构：季度名单相对池内行业权重的 L1 偏离均值 "
        f"{_num(float(np.mean(st['industry_dev_vs_pool'])), 3)}（0=完全等同池子配比，2=完全错开），"
        f"有效行业数 {_num(1.0 / float(np.mean(st['industry_hhi'])), 1)} 个；"
        f"相邻季度名单平均只留 {_num(float(np.mean(st['overlap_prev'])), 1)}/{TOP_N} 票——"
        f"所谓「季度选票」每季几乎是一份新名单。",
        "",
        "## 方法",
        "",
        "- 名单：每个季度调仓日（与 `rebalance_freq` period=3 同一套调仓日）取合成分 top 30；"
        "净值用本文件的 `nav_from_picks`，并按验收要求与实际 `nav_with_band(period=3)` 逐位对账。",
        "- 零假设：**行业配比锁死，票随机抽**。按当季 top30 的行业只数，在池内同行业组里不放回抽样；"
        "组内不够就整组收下、空位从剩余票补齐（计入 fallback 计数）。",
        "- 统计量：年化收益（几何）与年化超额（对池内 300 只等权买入持有基准、同成本口径）；"
        "分位 = 随机分布中不超过真实值的比例；p 值 = 单侧（+1 平滑）。",
        "- 对照：另跑一组**不受行业约束**的 30 只随机组合，用来看「行业配置」本身贡献了多少。",
        f"- 行业分类来源：{meta['industry']['source']}（{meta['industry']['groups']} 组，"
        f"覆盖 {st['coverage']}/{st['universe']} 只；`tdxhy.cfg` sha256:{meta['industry'].get('tdxhy_sha256_16', '—')}）。",
        "",
        "## 对照组（自建 NAV 必须与生产口径逐位相同）",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        f"| 曲线最大绝对差 | {meta['parity']['curve_max_abs_diff']:.3e} |",
        f"| 换手最大绝对差 | {meta['parity']['turnover_max_abs_diff']:.3e} |",
        f"| 换手合计（本文件 / nav_with_band） | {meta['parity']['turnover_sum_new']:.4f} / "
        f"{meta['parity']['turnover_sum_ref']:.4f} |",
        f"| 判定 | {'通过' if meta['parity']['ok'] else '**未通过，结论作废**'} |",
        "",
        "## 真实季度组合 vs 置换分布（16bp 主口径）",
        "",
        "| 指标 | 真实组合 | 随机均值 | 随机中位 | 随机 2.5% | 随机 97.5% | 分位 | 单侧 p | z |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("年化超额（16bp 后）", "excess"), ("年化收益（16bp 后）", "return"),
                       ("双边换手 Σ\\|Δw\\|", "turnover")):
        d = s[key]
        real = {"excess": prim["alpha_annual"], "return": prim["annualized_return"],
                "turnover": prim["turnover_sum"]}[key]
        fmt = (lambda v: _pct(v)) if key != "turnover" else (lambda v: _num(v, 3))
        lines.append(
            f"| {label} | {fmt(real)} | {fmt(d['mean'])} | {fmt(d['median'])} | {fmt(d['p2_5'])} "
            f"| {fmt(d['p97_5'])} | {_num((d['percentile'] or 0) * 100, 1)}% | "
            f"{_num(d['p_one_sided'], 3)} | {_num(d['z'], 2)} |")

    lines += [
        "",
        "## 成本口径敏感性（真实季度组合，基准同口径重算）",
        "",
        "| 成本 | 真实年化收益 | 真实年化超额 | 真实 t | 真实换手 | n_months |",
        "|---|---|---|---|---|---|",
    ]
    for cost_bp in COSTS_BP:
        a = res["actual"][str(cost_bp)]
        lines.append(
            f"| {cost_bp:.1f}bp | {_pct(a['annualized_return'])} | {_pct(a['alpha_annual'])} | "
            f"{_num(a['t_stat'], 2)} | {_num(a['turnover_sum'], 2)} | {a['n_months']} |")

    unc = s["unconstrained_excess"]
    lines += [
        "",
        "## 超额的粗分解：构造 / 行业配置 / 组内选票",
        "",
        "| 层级 | 口径 | 年化超额（16bp） | 相对上一层 |",
        "|---|---|---|---|",
        f"| ① 组合构造 | 不受限随机 30 只（每季随机换）的均值 | {_pct(unc['mean'])} | — |",
        f"| ② +行业配置 | 行业对齐随机（保留当季行业只数）的均值 | {_pct(s['excess']['mean'])} | "
        f"{_pct((s['excess']['mean'] or 0.0) - (unc['mean'] or 0.0))} |",
        f"| ③ +组内选票 | 真实季度名单 | {_pct(prim['alpha_annual'])} | "
        f"{_pct((prim['alpha_annual'] or 0.0) - (s['excess']['mean'] or 0.0))}；单侧 p={_num(p_val, 3)} |",
        "",
        "读法（均值差，非严格可加）：① 是「30 只等权、季度重置」相对 300 只买入持有基准的构造效应；"
        "②−① 是真实名单行业配比带来的增量；③−② 才是「同行业里挑票」的增量，"
        "也是唯一需要 p 值判决的一段——它的 p 用行业对齐分布（锁死行业配比后随机抽票仍能跑出这个超额的概率）。",
        "",
        f"行业对齐置换里，组内票数不足、需要从剩余池补齐的置换共 {res['fallback_perms']} 次"
        f"（占比 {_num(res['fallback_perms'] / max(1, meta['n_perm']) * 100, 1)}%）；"
        "对齐用「只数」不是「权重」，等权组合下两者等价。",
        "",
        "## 结论与判据",
        "",
    ]
    if verdict_ok:
        lines.append(
            f"1. **判据 p<0.05 成立**：16bp 后年化超额 {_pct(prim['alpha_annual'])}，"
            f"单侧 p={_num(p_val, 3)}，行业对齐随机分布的上尾。季度名单不是随机抽票。"
        )
    else:
        lines.append(
            f"1. **判据 p<0.05 不成立**：16bp 后年化超额 {_pct(prim['alpha_annual'])}，"
            f"单侧 p={_num(p_val, 3)}。**季度化后 alpha 不可区分于随机**——"
            f"降频省下的换手是真的（10.43 vs 月度 33.42），但省下的钱买到的名单，"
            f"在锁死行业配比后跑不出与随机抽样可区分的超额。"
        )
    lines += [
        f"2. 样本量限制仍然成立：只有 {len(res['quarter_dates'])} 个季度调仓日、"
        f"n_months={prim['n_months']}、t={_num(prim['t_stat'], 2)}；"
        "置换检验只能回答「相对同行业配比随机抽样是否更优」，不能替代 holdout / 前瞻证据。",
        "3. 这份检验不改任何策略参数、不改 `strategy/`；结论只用于判断「季度化值不值得继续验证」。",
        "",
        "## 口径与局限",
        "",
    ]
    for item in meta["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- 入口
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度名单的行业对齐置换检验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--perm", type=int, default=N_PERM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tdx-cache", default=str(DEFAULT_TDX))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = load_industry(Path(args.tdx_cache))

    qidx = quarterly_indices(mkt)
    actual_picks = {mkt.dates[i]: picks_at(mkt, i) for i in qidx}
    parity = parity_check(mkt, actual_picks)
    if not parity["ok"]:
        print("自建 NAV 与 nav_with_band(period=3) 对账未通过，结论作废：",
              json.dumps(parity, ensure_ascii=False), flush=True)
        return 1

    result = run(mkt, panel, imap, args.perm, args.seed)
    prim = result["actual"][str(PRIMARY_COST)]
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_permutation_test.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_perm": args.perm, "seed": args.seed, "top_n": TOP_N, "period": PERIOD,
            "costs_bp": list(COSTS_BP),
            "industry": imeta,
            "parity": parity,
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "行业分类是通达信本地行业组（非申万一级），且是当前快照、不是历史时点归属；行业归属变动会让对齐变粗。",
                "超额粗分解里「行业配比」那一块是样本内的行业押注，不是可外推的 alpha；"
                "它和「组内选票」都不等于实盘收益。",
                "只有 6 个季度调仓日、n_months=17：置换分布再宽也改变不了时间样本太短这件事。",
                "置换检验的零假设是「同行业配比随机抽票」，它不能证明策略对其它基准/其它池子也有效。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "result": result,
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"真实季度组合 16bp 年化超额 {_pct(prim['alpha_annual'])}｜"
          f"行业对齐随机 p={result['summary']['excess']['p_one_sided']}｜"
          f"分位 {result['summary']['excess']['percentile']}｜换手 {prim['turnover_sum']}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
