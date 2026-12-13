"""慢因子叠加能否把打分半衰期从 3.6 天拉到 10 天：下界估计。

`score_stability_2026.md` 实测 top30 半衰期只有 3.6 个交易日，`hold_band_2026.md` 又证明
缓冲带/持有期下界无效——换手在源头压不动。最后一条没验过的路是**换因子**：低波、规模、
低换手、长期反转（估值/股息本该在列，但全池 300 只的 PE/PB/股息时间序列不存在）。
本文件只算数和出 payload，报告措辞在 `research/slow_factor_report.py`：
1) 只用可得慢因子重算综合分，半衰期到多少、10 天目标能不能过；
2) 代价：样本内 21 日前瞻 IC 与 top30 前瞻毛收益差多少（工程度量，不是收益）。

三个对照：`baseline8` = 8 个 OOS 通过因子，必须复现 score_stability 的
55.3/22.7/8.3/5.4 与 ρ 0.83/0.34/-0.03/-0.18（闸门不通过就不出结论）；
`blend_5050` = 两者混合；`*_ema10` = 10 日 EMA 机械平滑上界（不增信息，只买持久性）。

口径与 `score_stability` 一致：窗口 2025-07-01~2026-12-04、top 30、横截面百分位等权、
留存=|交集|/30、ρ=Spearman、半衰期=ρ 首次跌破 0.5。不含收益结论，不改 `strategy/`。

用法::

    .venv\\Scripts\\python.exe research\\slow_factor_halflife.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "slow_factor_halflife_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "slow_factor_halflife_2026.json"
BASE_RETENTION = {1: 0.553, 5: 0.227, 10: 0.083, 20: 0.054}   # score_stability_2026.md
BASE_RHO = {1: 0.83, 5: 0.34, 10: -0.03, 20: -0.18}
GATE_TOL = 0.05                     # 留存与 ρ 的复现容差
FWD_H, EMA_SPAN, HL_MAX, WARMUP = 21, 10, 120, 290
SLOW = ("lowvol60", "smallcap", "lowturn20", "longrev")      # 符号已在计算时取反
IC_THRESHOLD = 0.08                 # 「高 IC」门槛：单路 21 日前瞻 IC ≥0.08 才进子集
ORTH_MAX_CORR = 0.5                 # 正交臂：与已选因子秩相关绝对值 >0.5 就不再加
# b-051（q-096，2026-12-07 00:39）落盘的 slow4 数字，本报告必须复现它才算同一口径。
B051 = {"half_life_days": 81.9,
        "retention": {1: 0.939, 5: 0.844, 10: 0.760, 20: 0.629},
        "rho": {1: 1.00, 5: 0.97, 10: 0.93, 20: 0.85},
        "monthly_turnover": 13.33, "ic_mean": 0.111}
SLOW_LABEL = {"lowvol60": "低波(-20日波动)", "smallcap": "规模(-log市值)",
              "lowturn20": "低换手(-20日换手)", "longrev": "长期反转(-(P/MA250-1))"}


def load_panel(data_dir: str, codes: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """逐股读日线（保留 market_cap），算四路慢因子的原始值。全部因果，无未来函数。"""
    frames = []
    for code in sorted(set(codes)):
        path = Path(data_dir) / code[:2] / f"{code}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=["date", "close", "turnover", "market_cap"])
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df = df.sort_values("date")
        df = df[(df["close"] > 0) & df["market_cap"].notna()]
        if len(df) < WARMUP:
            continue
        df["lowvol60"] = -df["close"].pct_change().rolling(60, min_periods=40).std()
        df["smallcap"] = -np.log(df["market_cap"].astype(float).clip(lower=1.0))
        df["lowturn20"] = -df["turnover"].rolling(20, min_periods=10).mean()
        df["longrev"] = -(df["close"] / df["close"].rolling(250, min_periods=200).mean() - 1.0)
        df["code"] = code
        frames.append(df[["date", "code", "close", *SLOW]])
    if not frames:
        raise ValueError("股票池没有可用行情")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    return panel.reset_index(drop=True)


def rank_wide(panel: pd.DataFrame, col: str, min_cross: int = ov.MIN_CROSS_SECTION) -> pd.DataFrame:
    """某列横截面百分位排名 → date × code 宽表；截面不足的日子整行置 NaN。"""
    wide = panel.pivot_table(index="date", columns="code", values=col, aggfunc="last")
    wide = wide.where(np.isfinite(wide)).sort_index()
    wide = wide.where(wide.notna().sum(axis=1) >= min_cross, np.nan)
    return wide.rank(axis=1, pct=True)


def composite_from(panel: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """多列横截面排名等权平均。"""
    pieces = [rank_wide(panel, c) for c in cols]
    return sum(pieces) / len(pieces)


def forward_returns(panel: pd.DataFrame, h: int = FWD_H) -> pd.DataFrame:
    """逐股 h 日前瞻收盘收益（只用于测量，不进入选票逻辑）。"""
    wide = panel.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    return (wide.where(np.isfinite(wide)).sort_index().shift(-h) / wide - 1.0)


def ic_and_top(frame: pd.DataFrame, fwd: pd.DataFrame, top_n: int = ov.TOP_N,
               min_cross: int = ov.MIN_CROSS_SECTION) -> dict[str, Any]:
    """合成分对 h 日前瞻收益的截面 IC（Spearman）与 top30 等权前瞻毛收益。"""
    ics, tops = [], []
    for day in frame.index.intersection(fwd.index):
        s, f = frame.loc[day].dropna(), fwd.loc[day].dropna()
        both = s.index.intersection(f.index)
        if len(both) < min_cross:
            continue
        rho = float(s[both].rank().corr(f[both].rank()))
        if np.isfinite(rho):
            ics.append(rho)
        top = [c for c in s.sort_values(ascending=False).index[:top_n] if c in f.index]
        if top:
            tops.append(float(f[top].mean()))
    return {
        "ic_mean": round(float(np.mean(ics)), 4) if ics else None,
        "ic_pos_share": round(float(np.mean([v > 0 for v in ics])), 3) if ics else None,
        "top_fwd_mean": round(float(np.mean(tops)), 5) if tops else None,
        "top_fwd_median": round(float(np.median(tops)), 5) if tops else None,
    }


def measure(name: str, frame: pd.DataFrame, fwd: pd.DataFrame) -> dict[str, Any]:
    """留存/ρ/半衰期/月度换手/IC/top 前瞻收益；半衰期网格拉到 HL_MAX，整段不破 0.5 记 capped。"""
    frame = frame.dropna(how="all")
    t0 = time.time()
    print(f"  · measure {name} …", flush=True)
    fit = ss.fit_half_life(frame, ov.TOP_N, upto=HL_MAX)
    turn = ss.monthly_turnover(frame, ss.STEP, ov.TOP_N)
    print(f"  · done {name} {time.time() - t0:.1f}s", flush=True)
    return {
        "name": name, "n_dates": int(frame.shape[0]), "n_codes": int(frame.shape[1]),
        "profile": ss.profile(frame, ss.HORIZONS, ov.TOP_N),
        "half_life_days": fit["half_life_days"],
        "half_life_capped": fit["half_life_days"] is None,
        "monthly_turnover": turn["turn_sum"], "replaced_mean": turn["replaced_mean"],
        **ic_and_top(frame, fwd, ov.TOP_N),
    }


def gate(m: dict[str, Any]) -> dict[str, Any]:
    """基线复现闸门：留存与 ρ 都要落在 score_stability 的数附近（±GATE_TOL）。"""
    prof, fails = m["profile"], []
    for table, key, name in ((BASE_RETENTION, "mean", "retention"), (BASE_RHO, "rho", "rho")):
        for h, ref in table.items():
            got = prof[str(h)][key]
            if got is None or abs(got - ref) > GATE_TOL:
                fails.append(f"{name}@{h} {got} vs {ref}")
    return {"ok": not fails, "fails": fails, "half_life_ref": 3.6, "half_life_got": m["half_life_days"]}


def singles_payload(panel: pd.DataFrame, fwd: pd.DataFrame) -> dict[str, Any]:
    """单路慢因子的 IC / top 前瞻收益 + 四路横截面秩相关——判断「四路是不是一件事」。"""
    ranks = {c: rank_wide(panel, c) for c in SLOW}
    out = {c: ic_and_top(ranks[c], fwd, ov.TOP_N) for c in SLOW}
    stacked = pd.concat({c: v.stack() for c, v in ranks.items()}, axis=1).dropna()
    corr = stacked.corr(method="spearman").round(3)
    return {"ic": out, "corr": {r: {k: float(v) for k, v in corr.loc[r].items()} for r in corr.index}}


def select_high_ic(ic: dict[str, Any], corr: dict[str, dict[str, float]],
                   threshold: float = IC_THRESHOLD,
                   orth_max: float = ORTH_MAX_CORR) -> dict[str, Any]:
    """按单路 IC 挑子集：`members` = IC≥门槛；`orth_members` = 按 IC 降序贪心、
    与已选因子秩相关绝对值都 ≤orth_max 的那几路（用来分开「高 IC」与「高 IC 但不重样」）。"""
    order = sorted(SLOW, key=lambda c: -(ic[c]["ic_mean"] if ic[c]["ic_mean"] is not None else -9))
    members = [c for c in order if (ic[c]["ic_mean"] or -9) >= threshold]
    orth: list[str] = []
    for c in order:
        if all(abs(corr[c][p]) <= orth_max for p in orth):
            orth.append(c)
    return {"threshold": threshold, "orth_max_corr": orth_max,
            "members": members, "orth_members": orth,
            "ic_by_factor": {c: ic[c]["ic_mean"] for c in SLOW}}


def b051_check(m: dict[str, Any]) -> dict[str, Any]:
    """与 b-051 的 slow4 对账：留存 ±0.02、ρ ±0.03、换手 ±0.5、IC ±0.01、半衰期 ±2 日。"""
    prof, fails = m["profile"], []
    for h, ref in B051["retention"].items():
        got = prof[str(h)]["mean"]
        if got is None or abs(got - ref) > 0.02:
            fails.append(f"retention@{h} {got} vs {ref}")
    for h, ref in B051["rho"].items():
        got = prof[str(h)]["rho"]
        if got is None or abs(got - ref) > 0.03:
            fails.append(f"rho@{h} {got} vs {ref}")
    for key, ref, tol in (("monthly_turnover", B051["monthly_turnover"], 0.5),
                          ("ic_mean", B051["ic_mean"], 0.01)):
        got = m.get(key)
        if got is None or abs(got - ref) > tol:
            fails.append(f"{key} {got} vs {ref}")
    hl = m.get("half_life_days")
    if hl is None or abs(hl - B051["half_life_days"]) > 2:
        fails.append(f"half_life {hl} vs {B051['half_life_days']}")
    return {"ok": not fails, "fails": fails, "ref": "reports/slow_factor_halflife_2026.md（b-051 / q-096）"}


def _pick_name(variants: Sequence[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(v for v in variants if v.get("name") == name)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="慢因子半衰期下界估计")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--ic-threshold", type=float, default=IC_THRESHOLD,
                        help="「高 IC」子集门槛：单路 21 日前瞻 IC ≥ 该值才入选（默认 0.08）")
    args = parser.parse_args(argv)

    from research.slow_factor_report import render   # 延迟导入：渲染层反向引用本模块的常量

    items = op.passing_items(json.loads(Path(args.results).read_text(encoding="utf-8"))["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    print(f"[1/4] 池 {len(codes)} 只，加载面板 {ov.OOS_START}~{ov.OOS_END}", flush=True)
    panel = load_panel(args.data_dir, codes, ov.OOS_START, ov.OOS_END)
    print(f"[2/4] 面板 {panel.shape} 就绪", flush=True)


    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    bp = op.composite_panel(raw, items)
    base_frame = ss.score_frame(bp[bp["date"] >= pd.Timestamp(ov.OOS_START)])

    slow_frame = composite_from(panel, SLOW)
    fwd = forward_returns(panel, FWD_H)
    common = base_frame.columns.intersection(slow_frame.columns).intersection(fwd.columns)
    b, s, f = base_frame[common], slow_frame[common], fwd[common]
    sg = singles_payload(panel, fwd[common])
    pick = select_high_ic(sg["ic"], sg["corr"], args.ic_threshold)
    print(f"[3/4] 单路 IC={ {c: sg['ic'][c]['ic_mean'] for c in SLOW} }，高 IC 子集 {pick['members']}", flush=True)
    # 单路：同一份 common 列上逐因子测，跟 slow4 完全同口径才可比
    one = {c: rank_wide(panel, c)[common] for c in SLOW}
    hi = sum(one[c] for c in pick["members"]) / len(pick["members"]) if pick["members"] else None
    orth = sum(one[c] for c in pick["orth_members"]) / len(pick["orth_members"])
    vs = [
        measure("baseline8", b, f),
        measure("slow4", s, f),
        measure("blend_5050", (b.rank(axis=1) + s.rank(axis=1)) / 2, f),
        measure("baseline8_ema10", b.ewm(span=EMA_SPAN, adjust=False, min_periods=5).mean(), f),
        measure("slow4_ema10", s.ewm(span=EMA_SPAN, adjust=False, min_periods=5).mean(), f),
    ]
    vs += [measure(f"single_{c}", one[c], f) for c in SLOW]
    vs += [{"name": "slowHighIC", "skipped": True}] if hi is None else [measure("slowHighIC", hi, f)]
    vs += [measure("slowHighIC_orth", orth, f)]
    g = gate(vs[0])
    bc = b051_check(_pick_name(vs, "slow4"))

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/slow_factor_halflife.py",
            "window": [ov.OOS_START, ov.OOS_END], "warmup": WARMUP,
            "n_dates": int(vs[1]["n_dates"]), "n_codes": int(vs[1]["n_codes"]),
            "n_factors_baseline": len(items), "slow_factors": list(SLOW),
            "top_n": ov.TOP_N, "fwd_h": FWD_H, "ema_span": EMA_SPAN, "hl_max": HL_MAX,
        },
        "gate": g, "b051_check": bc,
        "high_ic": pick, "variants": vs, "singles": sg,
        "promotion_allowed": False,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"gate={'ok' if g['ok'] else 'FAIL ' + ';'.join(g['fails'])}")
    print(f"b051={'ok' if bc['ok'] else 'FAIL ' + ';'.join(bc['fails'])}")
    print(f"highIC threshold={pick['threshold']} members={pick['members']} orth={pick['orth_members']}")
    for v in vs:
        if v.get("skipped"):
            print(f"{v['name']:16s} skipped（无因子过 IC 门槛）")
            continue
        print(f"{v['name']:16s} hl={v['half_life_days']} turn={v['monthly_turnover']} "
              f"ic={v['ic_mean']} topfwd={v['top_fwd_mean']}")
    print(f"写入 {args.md_out} / {args.json_out}")
    if not g["ok"]:
        return 2
    return 0 if bc["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
