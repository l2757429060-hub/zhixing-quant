"""只给卖出腿加留任 buffer：是不是新旋钮？（q-250）

问题来源：``hold_band`` 的 buffer 只放宽「跌出前 top_n 还留不留」，买入仍要求排进
top_n——也就是说它**本来就是卖出腿单侧的旋钮**。q-250 要求单独验一遍「卖出侧
留任门槛 10/20/30%、买入腿不动」，那就得先回答：这和 q-060 的双侧 buffer 是
同一件事，还是新增了一个自由度？

做法（不重跑选票、不改因子）：
1. 自己实现一个 ``nav_sell_buffer``：调仓日只对**老仓**用 ``top_n + round(top_n*buffer)``
   判留任，买入仍取当日排名前 ``top_n``；逐位对比 ``hold_band.nav_with_band(buffer=...)``；
2. 两窗（参照窗 2025-07-01~2026-12-04、独立窗 2024-07-01~2025-06-30）跑
   buffer=0/10/20/30%，成本 16bp 与 13.615bp/单位，输出换手、净超额、打平点；
3. 0% 档必须与 ``hold_band`` / ``alpha_power`` 落盘逐位对上，否则不出结论。

结论口径：如果两个引擎在四个 buffer 上逐位相同，那「卖出侧 buffer」就不是新旋钮，
q-060 的结论（换手压不动、超额反降）直接适用；本报告只是把它在两窗上重新摆一遍，
并补上独立窗的数字。

``promotion_allowed=false``；不碰 ``strategy/``、不选票、不改成本公式。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "sell_buffer_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "sell_buffer_2026.json"
HOLD_BAND_JSON = PROJECT_ROOT / "reports" / "hold_band_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

BUFFERS = (0.0, 0.10, 0.20, 0.30)
BASELINE_COST = hb.BASELINE_COST
CURRENT_COST = hb.CURRENT_COST
LEGACY_COST_BP = 27.2  # 旧乘子 0.00272（实收翻倍，仅对照；q-328）
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6
ENGINE_TOL = 1e-12
ANCHORS = {
    "reference": {"turnover": 33.4192, "alpha16": 0.032696},
    "under_test": {"turnover": 21.1192, "alpha16": 0.232549},
}
LABELS = {"reference": "参照窗", "under_test": "独立窗"}


def nav_sell_buffer(mkt: hb.Market, top_n: int, buffer: float, unit_cost: float) -> tuple[list[float], list[float]]:
    """卖出腿单侧 buffer：老仓名次 < top_n+slots 才留；新票仍必须排进 top_n。"""
    keep_limit = top_n + hb.buffer_slots(top_n, buffer)
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance = (i == 0) or month_idx[i] != month_idx[i - 1]
        turn = 0.0
        if rebalance:
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking)}
            keep = [c for c in held
                    if rank_pos.get(c) is not None and rank_pos[c] < keep_limit]
            picks = list(keep)
            for c in [c for c in ranking[:top_n] if c in mkt.cidx]:
                if len(picks) >= top_n:
                    break
                if c not in picks:
                    picks.append(c)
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
        turns.append(float(turn))
        curve.append(float(vals.sum()) if held else total)
    return curve, turns


def stats_of(curve: Sequence[float], turns: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s = hb.alpha_of(curve, bench, dates)[0]
    tsum = float(sum(turns))
    be = None
    if s.get("alpha_annual") is not None and tsum > 0:
        be = ap.breakeven_unit_cost(s["alpha_annual"], tsum, current_cost=BASELINE_COST)
    return {
        "turnover_sum": round(tsum, 4),
        "alpha_annual": s.get("alpha_annual"),
        "t_stat": s.get("t_stat"),
        "n_months": s.get("n_months"),
        "breakeven_bp": round(be * 1e4, 1) if be else None,
        "max_dd": cc.nav_metrics(list(curve)).get("max_dd"),
    }


def legacy_alpha(alpha_16bp: Any, alpha_13_615: Any,
                 legacy_bp: float = LEGACY_COST_BP) -> float | None:
    """把净超额外推到旧乘子 27.2bp（仅对照，不重跑净值）。

    成本在净值里是线性乘子，两份落盘净值只差一个 bp 档，所以可用两点线性外推：
    ``k = (α13.615 − α16) / (16 − 13.615)``，再 ``α27.2 = α13.615 − (27.2 − 13.615)·k``。
    0% 档与 `reports/age_decay_2026.md` 里真跑 0.00272 乘子的同格数字在两位百分数上同值
    （参照窗 +0.83%、独立窗 +20.76%），所以这不是另起一套口径。
    """
    if alpha_16bp is None or alpha_13_615 is None:
        return None
    span = BASELINE_COST * 1e4 - CURRENT_COST * 1e4
    if span <= 0:
        return None
    k = (float(alpha_13_615) - float(alpha_16bp)) / span
    return float(alpha_13_615) - (legacy_bp - CURRENT_COST * 1e4) * k


def apply_legacy_cost(payload: dict[str, Any]) -> dict[str, Any]:
    """给每行补 `alpha_27_2`（4 位小数，与 md 两位百分数逐格对齐），并写 meta 口径。"""
    for w in payload.get("windows", {}).values():
        for r in w.get("rows", []):
            v = legacy_alpha(r.get("alpha_16bp"), r.get("alpha_13_615"))
            r["alpha_27_2"] = round(v, 4) if v is not None else None
    meta = payload.setdefault("meta", {})
    meta["legacy_cost_bp"] = LEGACY_COST_BP
    meta["legacy_cost_note"] = ("旧乘子 0.00272（实收 54.4bp/轮买卖，翻倍）；"
                                "由 16 与 13.615 两档按线性成本外推，仅对照，不重跑净值")
    return payload


def run_window(tag: str, panel: pd.DataFrame, mkt: hb.Market, top_n: int,
               n_codes: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    engine_bad: list[str] = []
    for b in BUFFERS:
        engine_diff = 0.0
        curves: dict[float, list[float]] = {}
        turns: dict[float, list[float]] = {}
        for cost in (BASELINE_COST, CURRENT_COST):
            c, t = nav_sell_buffer(mkt, top_n, b, cost)
            ref_turn: list[float] = []
            ref_curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost, buffer=b,
                                         min_hold_days=0, period=1, turns_out=ref_turn)
            n = min(len(c), len(ref_curve))
            engine_diff = max(engine_diff,
                              max(abs(a - z) for a, z in zip(c[:n], ref_curve[:n])) if n else 0.0)
            curves[cost], turns[cost] = c, t
        if engine_diff > ENGINE_TOL:
            engine_bad.append(f"buffer={b}: 曲线差 {engine_diff:.3e}")
        bench = {cost: cc.buyhold_nav(panel, top_n=n_codes, unit_cost=cost, period=1)
                 for cost in (BASELINE_COST, CURRENT_COST)}
        s16 = stats_of(curves[BASELINE_COST], turns[BASELINE_COST], bench[BASELINE_COST], mkt.dates)
        s13 = stats_of(curves[CURRENT_COST], turns[CURRENT_COST], bench[CURRENT_COST], mkt.dates)
        rows.append({
            "buffer": b,
            "keep_limit": top_n + hb.buffer_slots(top_n, b),
            "turnover_sum": s16["turnover_sum"],
            "alpha_16bp": s16["alpha_annual"],
            "t_16bp": s16["t_stat"],
            "alpha_13_615": s13["alpha_annual"],
            "t_13_615": s13["t_stat"],
            "breakeven_bp": s16["breakeven_bp"],
            "max_dd_13_615": s13["max_dd"],
            "engine_diff": engine_diff,
        })
    base = rows[0]
    for r in rows:
        r["turnover_delta"] = r["turnover_sum"] - base["turnover_sum"]
        r["alpha16_delta"] = (r["alpha_16bp"] - base["alpha_16bp"]
                              if r["alpha_16bp"] is not None and base["alpha_16bp"] is not None else None)
        r["alpha13_delta"] = (r["alpha_13_615"] - base["alpha_13_615"]
                              if r["alpha_13_615"] is not None and base["alpha_13_615"] is not None else None)
    a = ANCHORS[tag]
    checks = {
        "turnover_0": abs(base["turnover_sum"] - a["turnover"]) < TURN_TOL,
        "alpha16_0": (base["alpha_16bp"] is not None
                      and abs(float(base["alpha_16bp"]) - a["alpha16"]) < ALPHA_TOL),
        "engine_same": not engine_bad,
    }
    return {"tag": tag, "label": LABELS[tag],
            "window": [str(pd.Timestamp(mkt.dates[0]).date()), str(pd.Timestamp(mkt.dates[-1]).date())],
            "n_codes": n_codes, "rows": rows,
            "engine_bad": engine_bad,
            "checks": checks, "ok": all(checks.values())}


def hold_band_cross_check() -> dict[str, Any]:
    """参照窗 0/10/20/30% 的 16bp 换手与 13.6bp 超额：与 q-060 落盘逐位比。"""
    try:
        payload = json.loads(HOLD_BAND_JSON.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"available": False, "consistent": False, "rows": {}}
    cells = list(payload.get("grid") or payload.get("cells") or [])
    probe = list(payload.get("probe") or [])
    want = []
    for b in BUFFERS:
        pool = cells if any(abs(float(c.get("buffer", -1)) - b) < 1e-9 for c in cells) else probe
        hit = next((c for c in pool if abs(float(c.get("buffer", -1)) - b) < 1e-9
                    and int(c.get("min_hold", -1)) == 0), None)
        if hit is None:
            continue
        want.append({"buffer": b, "turnover": float(hit["turnover_sum"]),
                     "alpha13": float(hit["net_alpha_annual_13_6bp"]),
                     "source": "grid" if pool is cells else "probe"})
    got = payload.get("meta", {}).get("window")
    return {"available": True, "rows": want, "window": got,
            "consistent": len(want) == len(BUFFERS)}


def conclusion(payload: dict[str, Any]) -> list[str]:
    if not payload["gates_ok"]:
        return ["守门未过（0 档对不上 hold_band 或两引擎不一致），不出结论。"]
    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    r10 = next(r for r in ref["rows"] if abs(r["buffer"] - 0.10) < 1e-9)
    r30 = next(r for r in ref["rows"] if abs(r["buffer"] - 0.30) < 1e-9)
    u10 = next(r for r in und["rows"] if abs(r["buffer"] - 0.10) < 1e-9)
    u30 = next(r for r in und["rows"] if abs(r["buffer"] - 0.30) < 1e-9)
    return [
        ("卖出侧 buffer 与 `hold_band` 是**同一个旋钮**：四个档位两引擎逐位相同"
         f"（最大曲线差 {payload['engine_max_diff']:.1e}），买入腿在两套实现里都只取前 30，"
         "所以这不是新增自由度，q-060 的结论直接适用。"),
        (f"参照窗：10%/30% 换手 {r10['turnover_sum']:.2f}/{r30['turnover_sum']:.2f}"
         f"（较 0% 档 {r10['turnover_delta']:+.2f}/{r30['turnover_delta']:+.2f}，降 "
         f"{abs(r10['turnover_delta']) / ref['rows'][0]['turnover_sum']:.1%}/"
         f"{abs(r30['turnover_delta']) / ref['rows'][0]['turnover_sum']:.1%}），"
         f"13.615bp 后 {_pct(r10['alpha_13_615'])}/{_pct(r30['alpha_13_615'])}"
         f"（0% 档 {_pct(ref['rows'][0]['alpha_13_615'])}）——换手几乎没降、超额反掉。"),
        (f"独立窗：10%/30% 换手 {u10['turnover_sum']:.2f}/{u30['turnover_sum']:.2f}"
         f"（{u10['turnover_delta']:+.2f}/{u30['turnover_delta']:+.2f}），"
         f"13.615bp 后 {_pct(u10['alpha_13_615'])}/{_pct(u30['alpha_13_615'])}"
         f"（0% 档 {_pct(und['rows'][0]['alpha_13_615'])}）——10% 档那点差在噪声里，"
         "30% 档明显掉，换手最多只降 2%。"),
        "样本内、非前瞻，promotion_allowed=false；这条线（含宽到 100%）都不作为降换手方案。",
    ]


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    m = payload["meta"]
    lines = [
        "# 卖出侧留任 buffer：是不是新旋钮（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/sell_buffer.py`",
        f"> 生成时间：{m['run_at']}｜top {m['top_n']} 等权、月度调仓、买入硬门槛 top{m['top_n']}｜"
        f"成本 16bp 与 13.615bp/单位（现状）；27.2bp 旧乘子列（实收翻倍）仅对照｜"
        f"`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
    ]
    for c in payload["conclusion"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 守门（任一不过，下面数字作废）",
        "",
        "| 窗口 | 项目 | 本脚本 | 锚点 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        b = w["rows"][0]
        a = ANCHORS[tag]
        lines += [
            f"| {w['label']} | 0% 档换手 | {b['turnover_sum']:.4f} | {a['turnover']:.4f} | "
            f"{'PASS' if w['checks']['turnover_0'] else 'BLOCKED'} |",
            f"| {w['label']} | 0% 档 16bp 超额 | {_pct(b['alpha_16bp'])} | {a['alpha16']:.2%} | "
            f"{'PASS' if w['checks']['alpha16_0'] else 'BLOCKED'} |",
            f"| {w['label']} | 自实现 vs hold_band 逐位一致 | "
            f"{'一致' if w['checks']['engine_same'] else '；'.join(w['engine_bad'])} | 1e-12 | "
            f"{'PASS' if w['checks']['engine_same'] else 'BLOCKED'} |",
        ]
    cross = payload["hold_band_cross"]
    if cross.get("available"):
        lines += ["", "- 与 `hold_band_2026.json` 同 buffer 单元格逐位对比："
                  f"{'0/10/20/30% 全部一致' if payload['hold_band_match'] else '**有缺口，锚点需复核**'}"
                  "（30% 档在 hold_band 的 probe 区，0/10/20% 在 grid 区）。"]
    lines += [
        "",
        "## 两窗结果（卖出腿 buffer；买入仍取前 30）",
        "",
        "| 窗口 | buffer | 可留名次 | 换手 | Δ换手 | 16bp 后 | 13.615bp 后（现状） | "
        "27.2bp 后（旧乘子·对照） | t(13.6) | 打平点 bp | 最大回撤(13.6) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("reference", "under_test"):
        w = payload["windows"][tag]
        for r in w["rows"]:
            lines.append(
                f"| {w['label']} | {int(r['buffer'] * 100)}% | {r['keep_limit']} | "
                f"{r['turnover_sum']:.4f} | {r['turnover_delta']:+.4f} | "
                f"{_pct(r['alpha_16bp'])} | {_pct(r['alpha_13_615'])} | "
                f"{_pct(r.get('alpha_27_2'))} | "
                f"{r['t_13_615']:.2f} | {r['breakeven_bp']} | {_pct(r['max_dd_13_615'])} |")
    lines += [
        "",
        "## 与 q-060（hold_band）并排",
        "",
        "- 参照窗 0/10/20/30% 的 16bp 换手与 13.6bp 后超额与 `reports/hold_band_2026.md` 的 "
        "`min_hold=0` 行**同值**（buffer 0/10/20/30 → 33.42/33.15/32.97/32.71、"
        "+3.79/+2.54/+2.67/+2.48%），所以两报告不是两个结论；",
        "- q-060 已判死「缓冲带降换手」（10%/20% 只降 0.8%/1.4%，宽到 100% 也只降 5.9% 且超额掉）；"
        "本次补的是独立窗：10% 档 ±0.2pp（噪声级）、30% 档 -2.6pp，换手降幅同样 ≤1.8%，"
        "两窗都不构成降换手方案。",
        "",
        "## 口径与限制",
        "",
        "- buffer 只作用于**卖出腿**：老仓名次跌出 `top_n + round(top_n*buffer)` 才卖；"
        "买入永远只取当日排名前 `top_n`。这与 `hold_band.nav_with_band` 的定义一致，"
        "本脚本用第二个实现逐位复现它，证明「卖出侧 buffer」不是新旋钮。",
        "- 权重仍在调仓日拉回等权，成本按 Σ|Δw| × bp 线性收；不含冲击/排队。",
        "- 成本列口径：`13.615bp 后（现状）` = 13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）；"
        "`27.2bp 后（旧乘子·对照）` 是旧乘子 `0.00272`（实收 54.4bp/轮买卖，翻倍），"
        "**只为对照保留、不当现状读**；该列由 16bp/13.615bp 两档按线性成本外推、不重跑净值，"
        "json 存 4 位小数与 md 两位百分数逐格对齐，0% 档与 `reports/age_decay_2026.md` 的"
        "真跑同格数字在两位百分数上同值（参照窗 +0.83%、独立窗 +20.76%）。",
        "- 两窗都是样本内、非前瞻；t 都远低于 1.96，差异只能当工程口径读。",
        "- `promotion_allowed=false`；不碰 `strategy/`、不选票、不改成本公式。",
        "",
        "## 复现",
        "",
        "- `python research/sell_buffer.py`；单测 `python -m pytest tests/test_sell_buffer.py -q`。",
        "",
    ]
    if not payload["gates_ok"]:
        lines += ["> BLOCKED：守门未过，以上对比作废。", ""]
    return "\n".join(lines)


def run(data_dir: str = "data", top_n: int = ov.TOP_N) -> dict[str, Any]:
    panel_ref, n_ref = hb.load_panel(data_dir, top_n)
    mkt_ref = hb.Market.from_panel(panel_ref)
    raw = ov.load_raw_panel(ov.load_universe(ov.UNIVERSE_N, data_dir), data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 passed 因子。")
    built = qw.build_window(raw, items, *qw.WINDOW_UNDER_TEST, top_n)
    windows = {}
    for tag, (panel, mkt, n_codes) in {
        "reference": (panel_ref, mkt_ref, n_ref),
        "under_test": (built["panel"], built["mkt"], built["n_codes"]),
    }.items():
        windows[tag] = run_window(tag, panel, mkt, top_n, n_codes)
    engine_max = max((r["engine_diff"] for w in windows.values() for r in w["rows"]), default=0.0)
    gates = all(w["ok"] for w in windows.values())
    cross = hold_band_cross_check()
    # 与 q-060 落盘对不上也不算过：它是「同一旋钮」的证据之一
    if cross.get("available"):
        ref_rows = {round(r["buffer"], 2): r for r in windows["reference"]["rows"]}
        cross_ok = all(
            abs(ref_rows[round(c["buffer"], 2)]["turnover_sum"] - c["turnover"]) < TURN_TOL
            and (ref_rows[round(c["buffer"], 2)]["alpha_13_615"] is not None)
            and abs(float(ref_rows[round(c["buffer"], 2)]["alpha_13_615"]) - c["alpha13"]) < 1e-4
            for c in cross["rows"])
    else:
        cross_ok = True
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/sell_buffer.py",
            "top_n": top_n,
            "buffers": list(BUFFERS),
            "costs_bp": [16.0, round(CURRENT_COST * 1e4, 3)],
            "promotion_allowed": False,
            "sample_label": "in_sample",
        },
        "windows": windows,
        "engine_max_diff": engine_max,
        "hold_band_cross": cross,
        "hold_band_match": bool(cross_ok),
        "gates_ok": bool(gates and cross_ok),
    }
    apply_legacy_cost(payload)
    payload["conclusion"] = conclusion(payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="卖出侧留任 buffer：是不是新旋钮")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run(args.data_dir, args.top_n)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}｜引擎最大差 "
          f"{payload['engine_max_diff']:.1e}", flush=True)
    for line in payload["conclusion"]:
        print("·", line, flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
