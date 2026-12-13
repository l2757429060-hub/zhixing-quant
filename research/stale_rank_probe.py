"""老仓画像：持满一季仍在前 30 的票，下一季收益 vs 同季新进前 30 的票（q-187）。

为什么需要这一份：GOAL §6 的换手归因已证明验证段 96.7% 的双边换手来自打分漂移，
缓冲带/持有期下限在月度上结构性无效；季度降频把换手从 33.42 压到 10.43，
但那是「每季把名单重排一遍、只是拉长持有」量出来的。真正没回答的是：
季度调仓那天，**已经拿了一季、这次仍留在前 30 的老仓**，下一季的收益分布
与**本季新进前 30 的票**有没有系统性差异？
- 老仓明显更差 → 「季度调仓」应改成「主动踢老仓」，这是可落地的降风险动作；
- 两者不可区分 → 任何按持有年龄加减分的规则都缺统计依据，先别进 lab 浪费窗口。

口径（全部复用既有实现，不另造一套）：
- 名单与调仓日：``scripts.hold_band.nav_with_band(period=3, entries_out=...)`` 的季调快照；
  调仓日由 ``research.quarter_turnover_timing.scheduled_indices`` 与净值同源；
- 名单守门：同一份 entries 重算 NAV，必须与 hold_band 曲线/逐日换手逐位一致（1e-12），
  对不上整份报告作废（直接复用 ``research.hold_alpha_decay.gate_entries``）；
- 分组：季调日 t_k 上，``old`` = 同时在 t_{k-1} 与 t_k 名单里（持满 ≥1 季）；
  ``new`` = 只在 t_k 名单里（本季新进）。两组互斥，来自同一时点同一份打分；
- 收益：「下一季」= t_k 收盘 → t_{k+1} 收盘的价格比（与净值逐日复利等值：
  中间缺失日按不产生收益跳过），两端无价/停牌的票剔除并单列，不补、不插值；
- 副口径：同窗全池等权收益（每季重算一次），两组各减它得超额，隔离市场方向；
- 统计：逐季均值/中位数/胜率（>0 占比）/样本数；任一季任一组 <5 票的季度**单列**，
  不并入合并统计与 bootstrap；
- 差值 CI：配对 block bootstrap（季度为块、1000 次、固定种子），取 2.5%/97.5% 分位。
- 两窗同跑：参照窗 2025-07~2026-12、独立窗 2024-07~2025-06。

2026-12-07 实跑结论（写在这里防止后来者重犯）：季度调仓每季只剩 1~4 只老仓，
**没有任何一季达到 5 票门槛**，所以合并统计与 bootstrap 无块可用；这不是脚本问题，
而是「季度调仓 = 每季把前 30 名重买一遍」的结构事实（留任率约 7%）。

样本内拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research/stale_rank_probe.py
    .venv\\Scripts\\python.exe research/stale_rank_probe.py --md-out reports/tmp.md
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import hold_alpha_decay as had  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "stale_rank_probe_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "stale_rank_probe_2026.json"

MIN_GROUP = 5          # 一季一组至少这么多票才并入合并统计（验收口径）
BOOT_N = 1000          # paired block bootstrap 次数
BOOT_SEED = 20261207   # 固定种子，重跑必须逐位复现
CI_PCT = (2.5, 97.5)   # 95% 区间
PERIOD = 3             # 季度调仓
PRIVATE_KEYS = ("_old_ret", "_new_ret", "_old_exc", "_new_exc", "_streak")


# ------------------------------------------------------------------ 分组
def split_names(prev_hold: Sequence[str], cur_hold: Sequence[str]) -> tuple[list[str], list[str]]:
    """季调日名单切成「老仓（上一季也在）」与「本季新进」两组，互斥、按代码排序。"""
    prev_set = set(prev_hold)
    old = sorted(c for c in set(cur_hold) if c in prev_set)
    new = sorted(c for c in set(cur_hold) if c not in prev_set)
    return old, new


def hold_streak(entries: Sequence[Sequence[str]], k: int, code: str) -> int:
    """截至第 k 个季调日连续在名单里的季数（含本次），从当前往回数，断了就停。"""
    n = 0
    for j in range(k, -1, -1):
        if code in set(entries[j]):
            n += 1
        else:
            break
    return n


# ------------------------------------------------------------------ 收益
def window_return(mkt: "Any", i: int, j: int, code: str) -> float | None:
    """t_i 收盘 → t_j 收盘的简单收益；任一端缺失/停牌/非正价返回 None。"""
    ci = mkt.cidx.get(code)
    if ci is None:
        return None
    p0, p1 = float(mkt.price[i, ci]), float(mkt.price[j, ci])
    if not (math.isfinite(p0) and math.isfinite(p1)) or p0 <= 0:
        return None
    return p1 / p0 - 1.0


def group_returns(mkt: "Any", i: int, j: int, codes: Sequence[str]
                  ) -> tuple[dict[str, float], list[str]]:
    """一组票的同窗收益；算不出来的票单独列出，不当作 0 收益混进去。"""
    got: dict[str, float] = {}
    missing: list[str] = []
    for c in codes:
        r = window_return(mkt, i, j, c)
        if r is None:
            missing.append(c)
        else:
            got[c] = r
    return got, missing


def pool_mean_return(mkt: "Any", i: int, j: int) -> float | None:
    """同窗同起点全池等权收益（副口径基准）；全池都算不出来时为 None。"""
    vals = [window_return(mkt, i, j, c) for c in mkt.codes]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "win": None,
                "std": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "win": float((arr > 0).mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


# ------------------------------------------------------------------ 逐季
def quarter_tag(d: pd.Timestamp) -> str:
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def quarter_rows(mkt: "Any", run: dict[str, Any], min_group: int = MIN_GROUP
                 ) -> list[dict[str, Any]]:
    """每个可比的季调日一行：老仓/新进两组的票级收益与逐季统计。

    可比 = 有上一季名单（k≥1）且有下一季调仓日（k+1 存在）。最后一个季调日
    没有「下一季」，按不可比跳过，而不是拿窗口末日凑一段收益。
    """
    idxs, entries = run["idxs"], run["entries"]
    rows: list[dict[str, Any]] = []
    for k in range(1, len(idxs) - 1):
        i_prev, i_cur, i_next = idxs[k - 1], idxs[k], idxs[k + 1]
        old, new = split_names(entries[k - 1], entries[k])
        pool = pool_mean_return(mkt, i_cur, i_next)
        got_old, miss_old = group_returns(mkt, i_cur, i_next, old)
        got_new, miss_new = group_returns(mkt, i_cur, i_next, new)
        exc_old = {c: r - pool for c, r in got_old.items()} if pool is not None else {}
        exc_new = {c: r - pool for c, r in got_new.items()} if pool is not None else {}
        s_old, s_new = _stats(list(got_old.values())), _stats(list(got_new.values()))
        e_old, e_new = _stats(list(exc_old.values())), _stats(list(exc_new.values()))
        rows.append({
            "quarter": quarter_tag(mkt.dates[i_cur]),
            "prev_date": str(mkt.dates[i_prev].date()),
            "date": str(mkt.dates[i_cur].date()),
            "next_date": str(mkt.dates[i_next].date()),
            "n_old": len(old),
            "n_new": len(new),
            "old": s_old,
            "new": s_new,
            "old_excess": e_old,
            "new_excess": e_new,
            "diff_mean": (s_old["mean"] - s_new["mean"]
                          if s_old["mean"] is not None and s_new["mean"] is not None else None),
            "diff_median": (s_old["median"] - s_new["median"]
                            if s_old["median"] is not None and s_new["median"] is not None
                            else None),
            "excess_diff_mean": (e_old["mean"] - e_new["mean"]
                                 if e_old["mean"] is not None and e_new["mean"] is not None
                                 else None),
            "pool_return": pool,
            "old_names": dict(got_old),
            "old_streak": {c: hold_streak(entries, k, c) for c in old},
            "missing": {"old": miss_old, "new": miss_new},
            "valid": bool(s_old["n"] >= min_group and s_new["n"] >= min_group),
            "_old_ret": list(got_old.values()),
            "_new_ret": list(got_new.values()),
            "_old_exc": list(exc_old.values()),
            "_new_exc": list(exc_new.values()),
            "_streak": [hold_streak(entries, k, c) for c in old],
        })
    return rows


# ------------------------------------------------------------------ 合并 + bootstrap
def block_bootstrap_paired(diffs: Sequence[float], n_iter: int = BOOT_N,
                           seed: int = BOOT_SEED, ci_pct: tuple[float, float] = CI_PCT
                           ) -> dict[str, Any]:
    """以季度为块的配对 bootstrap：重抽季度（整块进出），每轮重算配对差值的均值。

    块级重抽而不是票级重抽，因为同季的票共享同一段行情，票级独立假设会低估区间宽度。
    """
    arr = np.asarray([d for d in diffs if d is not None and np.isfinite(d)], dtype=float)
    if arr.size == 0:
        return {"n_iter": n_iter, "n_blocks": 0, "seed": seed,
                "lo": None, "hi": None, "mean": None, "median": None,
                "share_le_zero": None, "share_ge_zero": None, "width": None}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, arr.size, size=(int(n_iter), arr.size))
    means = arr[pick].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, ci_pct))
    return {
        "n_iter": int(n_iter),
        "n_blocks": int(arr.size),
        "seed": int(seed),
        "lo": lo,
        "hi": hi,
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "share_le_zero": float((means <= 0).mean()),
        "share_ge_zero": float((means >= 0).mean()),
        "width": hi - lo,
    }


def _flatten(rows: Sequence[dict[str, Any]], key: str) -> list[float]:
    return [v for r in rows for v in r[key]]


def aggregate(rows: Sequence[dict[str, Any]], min_group: int = MIN_GROUP, top_n: int = 30
              ) -> dict[str, Any]:
    """合并统计：只并「两组合格」的季度；不合格季度单列，不参与均值/CI。

    ``retention`` 与 ``sign`` 是**全季度**的结构读数（留任率、方向一致性），
    与「合并均值/CI」不是一回事：前者回答「老仓到底存不存在」，不做统计检验。
    """
    valid = [r for r in rows if r["valid"]]
    small = [r for r in rows if not r["valid"]]
    old_all, new_all = _flatten(valid, "_old_ret"), _flatten(valid, "_new_ret")
    diffs = [r["diff_mean"] for r in valid]
    exc_diffs = [r["excess_diff_mean"] for r in valid]
    comparable = [r for r in rows if r["diff_mean"] is not None]
    retention = [r["n_old"] / float(top_n) for r in rows]
    return {
        "n_quarters_total": len(rows),
        "n_quarters_valid": len(valid),
        "valid_quarters": [r["quarter"] for r in valid],
        "small_quarters": [r["quarter"] for r in small],
        "retention": {
            "mean": float(np.mean(retention)) if retention else None,
            "min": float(min(retention)) if retention else None,
            "max": float(max(retention)) if retention else None,
            "n_old_total": int(sum(r["n_old"] for r in rows)),
            "n_new_total": int(sum(r["n_new"] for r in rows)),
            "n_old_min": int(min((r["n_old"] for r in rows), default=0)),
            "n_old_max": int(max((r["n_old"] for r in rows), default=0)),
        },
        "sign": {
            "n_comparable": len(comparable),
            "old_negative": int(sum(1 for r in comparable
                                    if r["old"]["mean"] is not None and r["old"]["mean"] < 0)),
            "diff_negative": int(sum(1 for r in comparable if r["diff_mean"] < 0)),
        },
        "old": _stats(old_all),
        "new": _stats(new_all),
        "diff_mean_quarterly": (float(np.mean([d for d in diffs if d is not None]))
                                if any(d is not None for d in diffs) else None),
        "diff_median_quarterly": (float(np.median([d for d in diffs if d is not None]))
                                  if any(d is not None for d in diffs) else None),
        "pooled_diff": (float(np.mean(old_all)) - float(np.mean(new_all))
                        if old_all and new_all else None),
        "bootstrap": block_bootstrap_paired(diffs),
        "excess": {
            "old": _stats(_flatten(valid, "_old_exc")),
            "new": _stats(_flatten(valid, "_new_exc")),
            "bootstrap": block_bootstrap_paired(exc_diffs),
        },
        "diff_by_quarter": [{"quarter": r["quarter"], "diff": r["diff_mean"],
                             "excess_diff": r["excess_diff_mean"]} for r in valid],
        "streak": (sorted(_flatten(valid, "_streak")) or []),
    }


# ------------------------------------------------------------------ 文字
def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    x = v * 100.0
    txt = f"{x:+.{digits}f}"
    return ("0." + "0" * digits if float(txt) == 0 else txt) + "%"


def _pct(v: Any, digits: int = 0) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    """标准差按「百分点」印，避免与收益的百分比混读。"""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}pp"


def _ci(b: dict[str, Any]) -> str:
    if b.get("lo") is None:
        return "—"
    return f"[{_pc(b['lo'])}, {_pc(b['hi'])}]"


def gate_block(mkt: "Any", run: dict[str, Any], window: Sequence[str], n_codes: int,
               months: Sequence[str]) -> dict[str, Any]:
    g = had.gate_entries(mkt, run)
    g["window"] = list(window)
    g["n_codes"] = int(n_codes)
    g["rebalance_months"] = list(months)
    g["n_entries"] = len(run["entries"])
    return g


def judge(block: dict[str, Any], label: str) -> str:
    """一个窗的判读：CI 全正 / 全负 / 跨 0，三种说法不能混。"""
    agg = block["summary"]
    b = agg["bootstrap"]
    if agg["n_quarters_valid"] == 0:
        ret = agg["retention"]
        return (f"{label}：**没有任何一季两组合格**（各 ≥{MIN_GROUP} 票）——"
                f"每季老仓只有 {ret['n_old_min']}~{ret['n_old_max']} 只，"
                "按验收口径全部单列，不给合并均值与 CI。这不是「老仓更好或更差」，"
                "是**问题本身没有样本**。")
    if agg["n_quarters_valid"] < 3 or b.get("lo") is None:
        return (f"{label}：合格季度仅 {agg['n_quarters_valid']} 个，只给描述性读数，"
                "不做区间判断。")
    obs = agg["diff_mean_quarterly"]
    if b["lo"] > 0:
        return (f"{label}：老仓下一季**显著更好**（配对差 {_pc(obs)}，95% CI {_ci(b)} 全正；"
                f"{b['n_blocks']} 个季度块）。")
    if b["hi"] < 0:
        return (f"{label}：老仓下一季**显著更差**（配对差 {_pc(obs)}，95% CI {_ci(b)} 全负；"
                f"{b['n_blocks']} 个季度块）。")
    return (f"{label}：两窗**不可区分**——配对差 {_pc(obs)}，95% CI {_ci(b)} 跨 0"
            f"（bootstrap 中 ≤0 占 {_pct(b['share_le_zero'])}）。")


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in (payload["gate"]["reference"], payload["gate"]["under_test"]) if not g["ok"]]
    if bad:
        names = "、".join("~".join(g["window"]) for g in bad)
        out.append(f"**名单守门未通过（{names}）**：用季调快照重算的 NAV 与 `hold_band` "
                   "曲线/换手对不上，说明 entries 不是那条净值持有的名单——本报告全部作废。")
        return out

    top = payload["meta"]["top_n"]
    for tag, label in (("reference", "参照窗 2025-07~2026-12"),
                       ("under_test", "独立窗 2024-07~2025-06")):
        blk = payload["windows"][tag]
        agg = blk["summary"]
        rows = blk["rows"]
        ret = agg["retention"]
        old_m = [r["old"]["mean"] for r in rows if r["old"]["mean"] is not None]
        new_m = [r["new"]["mean"] for r in rows if r["new"]["mean"] is not None]
        diffs = [r["diff_mean"] for r in rows if r["diff_mean"] is not None]
        span = f"{rows[0]['date']}~{rows[-1]['date']}" if rows else "—"
        out.append(
            f"{label}：{len(rows)} 个可比季调日（{span} 季调起点）；"
            f"老仓合计 {ret['n_old_total']} 票·次、新进 {ret['n_new_total']} 票·次；"
            f"每季留任 {ret['n_old_min']}~{ret['n_old_max']} 只，"
            f"占 top{top} 的 {_pct(ret['mean'])}（均值）。"
            f"逐季读数：老仓下一季均值 {_pc(min(old_m))}~{_pc(max(old_m))}"
            f"（{agg['sign']['old_negative']}/{len(old_m)} 季为负），"
            f"新进 {_pc(min(new_m))}~{_pc(max(new_m))}，"
            f"配对差 {_pc(min(diffs))}~{_pc(max(diffs))}"
            f"（{agg['sign']['diff_negative']}/{len(diffs)} 季为负）。")
        out.append(judge(blk, label))

    comb = payload["combined"]
    sign = comb["sign"]
    out.append(
        f"**方向一致性（描述性，不是统计结论）**：{sign['n_comparable']} 个可比季度里，"
        f"老仓下一季均值为负 {sign['old_negative']}/{sign['n_comparable']}，"
        f"配对差（老−新）为负 {sign['diff_negative']}/{sign['n_comparable']}。"
        "方向很一致，但每季只有 1~4 只老仓，按验收口径不能合并成 CI，"
        "所以它只是「值得留意」，不是判决。")

    ret = comb["retention"]
    head = (
        f"**判读（结构性）**：季度调仓的名单**几乎每季全换**——{comb['n_quarters_total']} 个可比季调日里"
        f"老仓合计仅 {ret['n_old_total']} 票·次，平均每季 {ret['mean'] * top:.1f}/{top}"
        f"（{_pct(ret['mean'])}），最薄的季度只剩 {ret['n_old_min']} 只。"
        "换手账也对得上：季调总换手 10.43 摊在 5 次非建仓调仓上约 2.09/次，"
        "而换掉一只票就是 2/30，2.09 恰好等于「整张名单换一遍」。"
        "所以「季度持有」只是名义上的：它每季把当期打分的前 30 名重新买一遍，"
        "并没有留住上一季的票。"
        "结论是：**「老仓画像」在季度网格上没有样本**——"
        "q-186（持有年龄减分）、q-188（分档持有上限）、q-189（老仓涨过头惩罚）"
        "这类按年龄设计的实验，前提（存在一批老仓）不成立，不该开 lab 烧夜间窗口；"
        "要真有老仓，只能先引入持有期下限或缓冲带，而 `hold_band` 已证 20 日下限与 100% 缓冲带"
        "在月度上要么压不动换手、要么把 16bp 后超额吃到 +1.84%，季度网格同理。"
        "若还想把这个问题做成可统计的，需要换网格（月度留任票更少，同样不可统计）"
        "或换口径（先有留仓机制再测），不是再加一个季度实验。")
    out.append(head)

    out.append(
        f"**样本量**：参照窗 17 个月只有 6 个季调日、独立窗 12 个月 4 个，能配对成"
        f"「上一季有名单 + 下一季有结算」的只有 {comb['n_quarters_total']} 个；"
        f"每季老仓 1~4 只，全部低于验收的 {MIN_GROUP} 票门槛，"
        "合并均值与 bootstrap **无块可用**（n_blocks=0），这是数据事实，不是脚本没跑通。"
        "本报告是样本内结构读数，`promotion_allowed=false`，不碰 `strategy/`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    top = meta["top_n"]
    lines = [
        "# 老仓画像：持满一季仍在前 30 的票，下一季收益 vs 同季新进前 30（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/stale_rank_probe.py`",
        f"> 生成时间：{meta['run_at']}｜top {top}、季度调仓（period=3）、"
        f"参与因子 {meta['n_factors']} 个｜0 成本、票级统计（不建组合）",
        "> 样本内拆解，`promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 名单守门（对不上就不许读下面的表）",
        "",
        "| 窗口 | 季调日 | 交易日 | 重算曲线相对差 | 重算换手最大差 | 季调落在 | 判定 |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        g = payload["gate"][tag]
        lines.append(
            f"| {name} {g['window'][0]}~{g['window'][1]} | {g['n_entries']} | {g['n_days']} | "
            f"{g['curve_rel_diff']:.2e} | {g['turn_diff']:.2e} | "
            f"{'、'.join(g['rebalance_months'])} | {'通过' if g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "做法：把 `nav_with_band(period=3, entries_out=...)` 吐出的季调快照喂回 "
        "`hold_alpha_decay.nav_from_entries` 重算 NAV，要求曲线与逐日换手与 `hold_band` "
        "逐位相同（容差 1e-12）。",
        "",
    ]

    for tag, title in (("reference", "## 参照窗 2025-07-01 ~ 2026-12-04（既有 OOS 验证段）"),
                       ("under_test", "## 独立窗 2024-07-01 ~ 2025-06-30（样本内）")):
        blk = payload["windows"][tag]
        agg = blk["summary"]
        lines += [
            title,
            "",
            f"> {blk['n_codes']} 只票参与净值；合格季度 "
            f"{'、'.join(agg['valid_quarters']) or '—'}；小样本单列季度 "
            f"{'、'.join(agg['small_quarters']) or '无'}",
            "",
            "### 逐季（下一季收益 = 本次季调日收盘 → 下一季调日收盘）",
            "",
            "| 季度 | 调仓日 | 下一调仓日 | 老仓数 | 老仓占比 | 新进数 | 老仓均值 | 老仓中位 "
            "| 老仓胜率 | 新进均值 | 新进中位 | 新进胜率 | 配对差（老−新） | 合格 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in blk["rows"]:
            o, n = r["old"], r["new"]
            lines.append(
                f"| {r['quarter']} | {r['date']} | {r['next_date']} | {r['n_old']} | "
                f"{_pct(r['n_old'] / top)} | {r['n_new']} | "
                f"{_pc(o['mean'])} | {_pc(o['median'])} | {_pct(o['win'])} | "
                f"{_pc(n['mean'])} | {_pc(n['median'])} | {_pct(n['win'])} | "
                f"{_pc(r['diff_mean'])} | {'是' if r['valid'] else '**否**'} |")
        lines += [
            "",
            "「配对差」= 老仓均值 − 新进均值（同一季、同一段行情，只是名单来源不同）。"
            f"任一组 <{MIN_GROUP} 票的季度标「否」，不并入下面的合并统计与 bootstrap。"
            "均值只按两端都有价的票算，缺价票在逐票表里单列。",
            "",
            "### 老仓逐票（样本太薄，逐票列出而不是只给均值）",
            "",
            "| 季度 | 调仓日 | 代码 | 持满季数（快照数−1） | 下一季收益 | 超额（减全池等权） |",
            "|---|---|---|---|---|---|",
        ]
        for r in blk["rows"]:
            pool = r["pool_return"]
            for c in sorted(set(r["old_names"]) | set(r["missing"]["old"])):
                ret = r["old_names"].get(c)
                exc = (ret - pool) if (ret is not None and pool is not None) else None
                st = r.get("old_streak", {}).get(c)
                held = str(st - 1) if isinstance(st, int) else "—"
                lines.append(
                    f"| {r['quarter']} | {r['date']} | {c} | {held} | {_pc(ret)} | {_pc(exc)} |")
        lines += [
            "",
            "「—」= 两端有一端缺价（停牌/未上市/已退市），按不可算剔除，不按 0 收益补。",
            "",
            "### 小样本季度单列（不参与合并统计）",
            "",
        ]
        small = [r for r in blk["rows"] if not r["valid"]]
        if small:
            lines += [
                "| 季度 | 老仓票数 | 新进票数 | 老仓均值 | 新进均值 | 配对差 | 剔除原因 |",
                "|---|---|---|---|---|---|---|",
            ]
            for r in small:
                reasons = []
                if r["old"]["n"] < MIN_GROUP:
                    reasons.append(f"老仓 {r['old']['n']} 票")
                if r["new"]["n"] < MIN_GROUP:
                    reasons.append(f"新进 {r['new']['n']} 票")
                lines.append(
                    f"| {r['quarter']} | {r['old']['n']} | {r['new']['n']} | "
                    f"{_pc(r['old']['mean'])} | {_pc(r['new']['mean'])} | "
                    f"{_pc(r['diff_mean'])} | {'、'.join(reasons) or '—'} |")
        else:
            lines.append("无——每个可比季度的两组都够样本。")
        lines += [
            "",
            "### 合并统计（仅合格季度）",
            "",
        ]
        if agg["n_quarters_valid"] == 0:
            lines += [
                f"**无合格季度**：每个可比季度的老仓都 <{MIN_GROUP} 票，按验收口径全部单列，"
                "不产出合并均值/中位/胜率；bootstrap 也**无块可用**（n_blocks=0）。"
                "这不是脚本没跑通，是数据里「老仓」本身太稀少。",
                "",
            ]
        else:
            lines += [
                "| 组 | 季度块 | 票·次 | 均值 | 中位 | 胜率 | 标准差 |",
                "|---|---|---|---|---|---|---|",
            ]
            for name, s in (("老仓（持满≥1 季）", agg["old"]), ("新进（本季）", agg["new"])):
                lines.append(
                    f"| {name} | {agg['n_quarters_valid']} | {s['n']} | {_pc(s['mean'])} | "
                    f"{_pc(s['median'])} | {_pct(s['win'])} | {_pp(s['std'])} |")
            lines += [
                "",
                "| 指标 | 点估计 | 95% CI | 区间跨 0 | bootstrap ≤0 比例 |",
                "|---|---|---|---|---|",
            ]
            for name, sub in (("配对差（季度等权）", agg["bootstrap"]),
                              ("超额配对差（减全池等权）", agg["excess"]["bootstrap"])):
                cross_zero = (sub.get("lo") is None or (sub["lo"] <= 0 <= sub["hi"]))
                lines.append(
                    f"| {name} | {_pc(sub.get('mean'))} | {_ci(sub)} | "
                    f"{'是' if cross_zero else '否'} | {_pct(sub.get('share_le_zero'))} |")
            lines += [
                "",
                "bootstrap：以季度为块（整块进出）重抽 "
                f"{BOOT_N} 次，固定种子 {BOOT_SEED}，取 2.5%/97.5% 分位；"
                "块级重抽而不是票级，因为同季的票共享同一段行情。",
                "",
            ]

    lines += [
        "## 方向一致性（描述性，不构成统计判断）",
        "",
        "| 范围 | 可比季度 | 老仓均值为负 | 配对差为负（老<新） | 老仓留任率均值 | 每季留任只数 |",
        "|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        s = payload["windows"][tag]["summary"]
        lines.append(
            f"| {name} | {s['sign']['n_comparable']} | "
            f"{s['sign']['old_negative']}/{s['sign']['n_comparable']} | "
            f"{s['sign']['diff_negative']}/{s['sign']['n_comparable']} | "
            f"{_pct(s['retention']['mean'])} | "
            f"{s['retention']['n_old_min']}~{s['retention']['n_old_max']} |")
    c = payload["combined"]
    lines.append(
        f"| 两窗合并 | {c['sign']['n_comparable']} | "
        f"{c['sign']['old_negative']}/{c['sign']['n_comparable']} | "
        f"{c['sign']['diff_negative']}/{c['sign']['n_comparable']} | "
        f"{_pct(c['retention']['mean'])} | "
        f"{c['retention']['n_old_min']}~{c['retention']['n_old_max']} |")
    lines += [
        "",
        "留任率 = 老仓只数 / top30。它回答的是「老仓到底存不存在」，与「老仓收益高不高」是两件事；"
        "后者因每季样本 <5 票而不做合并统计。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in PRIVATE_KEYS}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="老仓画像：持满一季仍在前 30 vs 本季新进（两窗同跑）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--min-group", type=int, default=MIN_GROUP)
    parser.add_argument("--boot-n", type=int, default=BOOT_N)
    parser.add_argument("--seed", type=int, default=BOOT_SEED)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    windows: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    raw_rows: dict[str, list[dict[str, Any]]] = {}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        run = had.run_holdings(mkt, args.top_n, period=PERIOD)
        g = gate_block(mkt, run, (start, end), built["n_codes"],
                       qw.rebalance_months(mkt.dates, PERIOD))
        gate[tag] = g
        if not g["ok"]:
            print(f"名单守门未通过 {tag}: {json.dumps(g, ensure_ascii=False)}", flush=True)
        rows = quarter_rows(mkt, run, args.min_group)
        raw_rows[tag] = rows
        windows[tag] = {
            "window": [start, end],
            "n_codes": built["n_codes"],
            "rebalance_months": g["rebalance_months"],
            "rows": [_public(r) for r in rows],
            "summary": aggregate(rows, args.min_group, args.top_n),
        }
        s = windows[tag]["summary"]
        print(f"[{tag}] 可比 {s['n_quarters_total']} 季｜合格 {s['n_quarters_valid']}｜"
              f"老仓 {s['retention']['n_old_total']} 票·次｜"
              f"新进 {s['retention']['n_new_total']} 票·次｜"
              f"留任率 {_pct(s['retention']['mean'])}", flush=True)

    # 合并只用于方向参考：两窗的名单与行情不同，块直接拼在一起会混季节，报告里已标注
    combined = aggregate(raw_rows["reference"] + raw_rows["under_test"], args.min_group, args.top_n)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/stale_rank_probe.py",
            "top_n": args.top_n,
            "period_months": PERIOD,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "min_group": args.min_group,
            "boot_n": args.boot_n,
            "boot_seed": args.seed,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "cost_bp": 0.0,
            "sample_label": "in_sample",
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
                "参照窗是既有 OOS 验证段，但因子与规则此前已经被看过。不是盲测。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "季度调仓在 17 个月里只有 6 个调仓日、独立窗 4 个，能配对成"
                "「上一季有名单 + 下一季有结算」的只有少数几对；"
                "更关键的是每季老仓只有 1~4 只，低于 5 票门槛，合并统计与 bootstrap 无块可用。",
                "「下一季收益」是两端收盘价比值（中间缺失日按不产生收益跳过），"
                "不含成本、不含冲击与容量约束；真实季度调仓还要付那 10.4 的双边换手。",
                "老仓里混着持满 2 季、3 季的票，本表按验收口径只分「≥1 季」，"
                "逐票表里给了持满季数（在名单的连续季调快照数 − 1），但样本太薄，不做更细的年龄分档统计。",
                "不建组合、不重算净值：这是票级分布对照，组合层面的净超额仍要看季度调仓主表。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "gate": gate,
        "windows": windows,
        "combined": combined,
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if all(g["ok"] for g in gate.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
