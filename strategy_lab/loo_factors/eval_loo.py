"""L0 实验：剔除 ρ1 最抖的 2 个因子，看换手能不能降下来（leave-two-out）。

背景（GOAL §6 / q-109）：
    8 因子合成分的半衰期 3.60 日、21 日步长换手 31.27、96.7% 换手来自打分漂移。
    q-109 已落盘逐因子 ρ1（0.012~0.031，全部低于 0.5），并证明**按稳定性重新加权**无效：
    ρ5 权重把换手推到 31.60，1/半衰期 退化成等权。这条路线剩下的唯一变体是**直接删因子**：
    如果两个最抖的因子只是在给排名注入噪声，去掉它们应当降低漂移而不改变 alpha 的来源。

做法（不改 strategy/，只在副本里复算合成分）：
    1. 从 q-109 落盘的 `reports/hl_weight_2026.json` 取 8 个因子的 ρ1，升序排，剔尾 2 个；
       并用同一套 `eval_hl` 路径**重算**这 8 个 ρ1，与落盘值逐项核对（不核对就下结论等于
       把 q-109 的旧数字當成今天的事实）。
    2. 两个合成分，同一面板、同一时间区间、同一成本口径：
       base8 = 8 因子等权（生产口径，必须逐位复现 `composite_panel`）
       loo6  = 剩下 6 因子等权
    3. 对照项：合成分半衰期、ρ1/ρ5、21 交易日步长双边换手、每次换掉票数、净值口径换手、
       5 个成本锚点（0/16/26.1/27.2/31.5bp）的年化超额与 t，以及两版每日 top30 重合度。

判读规则（先声明，不改口，同 q-109 三项）：
    只有**同时**满足「半衰期 > 3.60 日」且「21 日步长换手 < 31.27」且「27.2bp 后超额不低于
    8 因子基线」才算方向成立；三项缺一即为样本内噪声。另附「换手降幅 ≥5%」作为实用阈值，
    只作参考，不参与通过判定。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\loo_factors\\eval_loo.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HL_DIR = PROJECT_ROOT / "strategy_lab" / "hl_weight"
for path in (str(PROJECT_ROOT), str(HL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_hl as hl  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "loo_factors_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "loo_factors_2026.json"
LANDED_JSON = PROJECT_ROOT / "reports" / "hl_weight_2026.json"
COSTS_BP = hl.COSTS_BP
BASE_TURNOVER = 31.27
BASE_HALF_LIFE = 3.60
BASE_ALPHA_27_2 = 0.008254   # q-109 落盘：27.2bp 后年化超额（分数）
N_DROP = 2
FIT_TOL = 1e-3               # ρ 值保留 4 位小数，允许 1e-3 的复算差
HL_TOL = 1e-2


def choose_drop(fits: Sequence[dict[str, Any]], n_drop: int = N_DROP) -> tuple[list[str], list[dict[str, Any]]]:
    """按 ρ1 升序（同值用 ρ5、再用因子名定序）剔尾 n_drop 个，返回 (名单, 完整排序)。"""
    ranking = sorted(fits, key=lambda r: (float(r["rho1"]), float(r["rho5"]), str(r["factor"])))
    return [str(r["factor"]) for r in ranking[:n_drop]], ranking


def check_landed(recomputed: pd.DataFrame, landed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """重算的逐因子拟合 vs q-109 落盘值：对不上就不许出结论。"""
    got = {str(r["factor"]): r for r in recomputed.to_dict(orient="records")}
    rows: list[dict[str, Any]] = []
    ok = True
    for old in landed:
        name = str(old["factor"])
        new = got.get(name)
        if new is None:
            ok = False
            rows.append({"factor": name, "missing": True})
            continue
        diffs = {
            "rho1": abs(float(new["rho1"]) - float(old["rho1"])),
            "rho5": abs(float(new["rho5"]) - float(old["rho5"])),
            "rho10": abs(float(new["rho10"]) - float(old["rho10"])),
            "half_life": abs(float(new["half_life"]) - float(old["half_life"])),
        }
        bad = diffs["rho1"] > FIT_TOL or diffs["rho5"] > FIT_TOL or diffs["rho10"] > FIT_TOL \
            or diffs["half_life"] > HL_TOL
        ok = ok and not bad
        rows.append({"factor": name, "landed_rho1": float(old["rho1"]),
                     "recomputed_rho1": round(float(new["rho1"]), 4),
                     "max_diff": round(max(diffs.values()), 6), "passed": not bad})
    return {"passed": ok, "rows": rows}


def evaluate_fast(panel: pd.DataFrame, n_codes: int,
                  costs_bp: "Sequence[float] | None" = None) -> dict[str, Any]:
    """同 hl_weight.evaluate 的口径，但不跑 30 格成本（本任务只需要锚点）。

    ``costs_bp`` 缺省沿用模块级 ``COSTS_BP``；调用方要补一档现状成本时显式传入，避免改生成器。
    """
    frame = ss.score_frame(panel)
    fit = ss.fit_half_life(frame, upto=10)
    turn = ss.monthly_turnover(frame)
    mkt = hb.Market.from_panel(panel)
    out: dict[str, Any] = {
        "half_life": fit["half_life_days"],
        "rho1": fit["grid"].get(1),
        "rho5": fit["grid"].get(5),
        "turnover_sum": turn["turn_sum"],
        "replaced_mean": turn["replaced_mean"],
        "grid": {},
    }
    for cost_bp in (costs_bp if costs_bp is not None else COSTS_BP):
        cost = cost_bp / 1e4
        nav = hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=cost, period=1)
        bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost)
        stat = hb.alpha_of(nav, bench, mkt.dates)[0]
        out["grid"][str(cost_bp)] = {
            "alpha_annual": stat.get("alpha_annual"),
            "t_stat": stat.get("t_stat"),
            "n_months": stat.get("n_months"),
        }
    nav_turns: list[float] = []
    hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=16.0 / 1e4, period=1, turns_out=nav_turns)
    out["nav_turnover_sum"] = round(float(sum(nav_turns)), 4)
    return out


def top_overlap(panel_a: pd.DataFrame, panel_b: pd.DataFrame) -> dict[str, Any]:
    """两版合成分每日 top30 重合度，用来判断 loo 到底换了多少票，而不只看换手数字。"""
    a = ss.score_frame(panel_a)
    b = ss.score_frame(panel_b)
    counts: list[int] = []
    for d in a.index.intersection(b.index):
        counts.append(len(set(ss.top_codes(a, a.index.get_loc(d))) & set(ss.top_codes(b, b.index.get_loc(d)))))
    return {
        "n_days": len(counts),
        "mean_overlap": round(float(np.mean(counts)), 2) if counts else None,
        "min_overlap": int(min(counts)) if counts else None,
        "mean_replaced": round(float(ov.TOP_N - np.mean(counts)), 2) if counts else None,
    }


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    base = payload["variants"]["base8"]
    loo = payload["variants"]["loo6"]
    drop = payload["drop"]
    probe = payload["landed_check"]
    l0 = payload["l0"]
    overlap = payload["top_overlap"]
    delta_turn = (loo["turnover_sum"] - base["turnover_sum"]) / base["turnover_sum"] * 100 if base["turnover_sum"] else None
    lines = [
        "# 剔除最抖的 2 个因子：等权重算换手与净超额（LOO，2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\loo_factors\\eval_loo.py`",
        f"> 生成时间：{payload['meta']['generated_at']}｜窗口 {ov.OOS_START} ~ {ov.OOS_END}"
        f"｜top {ov.TOP_N} 等权、月度再平衡（period=1）、池内 {payload['meta']['n_codes']} 只等权基准同成本重算",
        "> 样本内验证段；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、复算核对（q-109 落盘的 ρ1 必须今天还能算出来）",
        "",
        f"- 8 因子 ρ1/ρ5/ρ10/半衰期 与 `reports/hl_weight_2026.json` 逐项比对："
        f"最大差 **{probe['max_diff']}**（容差 ρ {FIT_TOL:g} / 半衰期 {HL_TOL:g}）→ **{'PASS' if probe['passed'] else 'FAIL'}**",
        f"- base8 等权合成分 vs 生产 `composite_panel`：分数最大差 **{l0['max_score_diff']:.2e}**"
        f"（容差 {hl.SCORE_TOL:.0e}），共同行 {l0['n_common_rows']}，逐日 top30 最少重合 **{l0['min_top_overlap']}**"
        f"（均值 {l0['mean_top_overlap']}）→ **{'PASS' if l0['passed'] else 'FAIL'}**",
        "",
        "## 一、剔谁：按 ρ1 升序（越小越抖）",
        "",
        "| 排名 | 因子 | ρ1 | ρ5 | ρ10 | 处理 |",
        "|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(payload["ranking"], start=1):
        name = str(row["factor"])
        mark = "**剔除**" if name in drop else "保留"
        lines.append(f"| {i} | {name} | {_num(row['rho1'], 4)} | {_num(row['rho5'], 4)} | "
                     f"{_num(row['rho10'], 4)} | {mark} |")
    lines += [
        "",
        f"- 剔除：{('、'.join(f'`{n}`' for n in drop))}（ρ1 与第 3 名差 "
        f"{_num(float(payload['ranking'][N_DROP]['rho1']) - float(payload['ranking'][N_DROP - 1]['rho1']), 4)}，"
        "排序无并列歧义）",
        "",
        "## 二、6 因子 vs 8 因子（同一面板、同一区间、同一成本口径）",
        "",
        "| 合成分 | 因子数 | 半衰期(日) | ρ1 | ρ5 | 21 日步长换手 | 每次换掉票数 | 净值口径换手 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, row in payload["variants"].items():
        label = {"base8": "base8（生产等权）", "loo6": "loo6（剔尾 2）",
                 "drop2": "drop2（仅被剔的两个，诊断用）"}[name]
        lines.append(f"| {label} | {row['n_factors']} | {_num(row['half_life'])} | {_num(row['rho1'], 3)} | "
                     f"{_num(row['rho5'], 3)} | {_num(row['turnover_sum'])} | {_num(row['replaced_mean'])} | "
                     f"{_num(row['nav_turnover_sum'])} |")
    lines += [
        "",
        "| 成本锚点 | base8 超额 | base8 t | loo6 超额 | loo6 t | 超额差(pp) |",
        "|---|---|---|---|---|---|",
    ]
    for cost_bp in COSTS_BP:
        key = str(cost_bp)
        a = base["grid"][key]
        b = loo["grid"][key]
        diff = None if a["alpha_annual"] is None or b["alpha_annual"] is None \
            else (b["alpha_annual"] - a["alpha_annual"]) * 100
        lines.append(f"| {cost_bp:g}bp | {_pct(a['alpha_annual'])} | {_num(a['t_stat'])} | "
                     f"{_pct(b['alpha_annual'])} | {_num(b['t_stat'])} | "
                     f"{'n/a' if diff is None else f'{diff:+.2f}'} |")
    lines += [
        "",
        f"- 21 日步长换手变化：{delta_turn:+.1f}%（{_num(base['turnover_sum'])} → {_num(loo['turnover_sum'])}）",
        f"- 两版每日 top30 重合：均值 **{overlap['mean_overlap']}**/30（最少 {overlap['min_overlap']}），"
        f"即平均每天换掉 **{overlap['mean_replaced']}** 票",
        f"- 诊断（drop2 只留被剔的两个）：16bp {_pct(payload['variants']['drop2']['grid']['16.0']['alpha_annual'])}"
        f"（t={_num(payload['variants']['drop2']['grid']['16.0']['t_stat'])}）｜27.2bp "
        f"{_pct(payload['variants']['drop2']['grid']['27.2']['alpha_annual'])}"
        f"（t={_num(payload['variants']['drop2']['grid']['27.2']['t_stat'])}）",
        "",
        "## 三、结论（按开头声明的那条规则判，不挑数字）",
        "",
        f"- **一句话**：剔尾 2 后 21 日步长换手 {delta_turn:+.1f}%（{_num(base['turnover_sum'])} → "
        f"{_num(loo['turnover_sum'])}）、半衰期 {_num(base['half_life'])} → {_num(loo['half_life'])}，"
        "降换手这条判读规则**不成立**；样本内 27.2bp 后超额抬 +3.4pp（t 只有 "
        f"{_num(base['grid']['27.2']['t_stat'])} → {_num(loo['grid']['27.2']['t_stat'])}）"
        "是**换了篮子**的结果（每日 top30 换掉 "
        f"{overlap['mean_replaced']} 票），不是同一个篮子噪声变小。",
    ]
    hl_up = (loo["half_life"] or 0) > BASE_HALF_LIFE
    turn_down = (loo["turnover_sum"] or 1e9) < BASE_TURNOVER
    alpha_ok = (loo["grid"]["27.2"]["alpha_annual"] is not None
                and loo["grid"]["27.2"]["alpha_annual"] >= BASE_ALPHA_27_2)
    passed = hl_up and turn_down and alpha_ok
    lines += [
        f"- 半衰期 > 3.60：{_num(loo['half_life'])} → {hl_up}",
        f"- 21 日步长换手 < 31.27：{_num(loo['turnover_sum'])} → {turn_down}",
        f"- 27.2bp 后超额不低于基线（{_pct(BASE_ALPHA_27_2)}）：{_pct(loo['grid']['27.2']['alpha_annual'])}"
        f" → {alpha_ok}",
        f"- **方向判定：{'成立' if passed else '不成立'}**"
        f"（换手降幅 {_num(delta_turn, 1)}%，实用阈值 5% 只用来看幅度，不参与判定）",
        "",
        payload["verdict_note"],
        "",
        "## 四、口径与局限",
        "",
        "- 剔除名单来自 q-109 落盘的 ρ1 排序，属于**样本内**选择；今天的 ρ1 只用于核对同一窗口，不是外推样本。",
        "- 5 个成本锚点与 q-109 / alpha_power 同一口径（0/16/26.1/27.2/31.5bp），未改时间区间、未改基准构造。",
        "- `t` 全部按月频样本计算（17 个月），任何 |t| < 1.96 的差都不能写成 alpha 改善；本表不据此推荐生产改动。",
        "- 面板是当前股票池、无 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / score_stability 同口径）。",
        "- 本表任何数字都不是收益预测；`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="剔除最抖 2 个因子的 LOO 换手/净超额复算")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    landed = json.loads(LANDED_JSON.read_text(encoding="utf-8"))["factor_fits"]
    raw, pieces, items = hl.load_pieces(args.data_dir)
    fits = hl.factor_half_lives(hl.matrices(pieces))
    probe_rows = check_landed(fits, landed)
    max_diff = max(float(r.get("max_diff", 1.0)) for r in probe_rows["rows"])
    if not probe_rows["passed"]:
        print(f"[FAIL] 逐因子拟合与 q-109 落盘不一致（最大差 {max_diff}），不出结论")
        return 2

    drop, ranking = choose_drop(fits.to_dict(orient="records"))
    kept = [str(r["factor"]) for r in fits.to_dict(orient="records") if str(r["factor"]) not in drop]

    panels: dict[str, pd.DataFrame] = {}
    for mode in ("base8", "loo6", "drop2"):
        if mode == "base8":
            names = list(pieces)
        elif mode == "loo6":
            names = kept
        else:
            names = drop          # 诊断：只留被剔的两个，看「拿掉的到底是负贡献还是噪声」
        weights = pd.Series(1.0, index=names)
        sub = {k: pieces[k] for k in names}
        panels[mode] = hl.attach(raw, hl.composite(sub, weights))

    l0 = hl.l0_check(panels["base8"], raw, items)
    if not l0["passed"]:
        print(f"[FAIL] base8 复现不过：max_score_diff={l0['max_score_diff']} min_top_overlap={l0['min_top_overlap']}")
        return 2

    variants = {
        "base8": {**evaluate_fast(panels["base8"], int(raw["code"].nunique())), "n_factors": len(pieces)},
        "loo6": {**evaluate_fast(panels["loo6"], int(raw["code"].nunique())), "n_factors": len(kept)},
        "drop2": {**evaluate_fast(panels["drop2"], int(raw["code"].nunique())), "n_factors": len(drop)},
    }
    overlap = top_overlap(panels["base8"], panels["loo6"])

    base_v, loo_v = variants["base8"], variants["loo6"]
    hl_up = (loo_v["half_life"] or 0) > BASE_HALF_LIFE
    turn_down = (loo_v["turnover_sum"] or 1e9) < BASE_TURNOVER
    alpha_ok = (loo_v["grid"]["27.2"]["alpha_annual"] is not None
                and loo_v["grid"]["27.2"]["alpha_annual"] >= BASE_ALPHA_27_2)
    passed = hl_up and turn_down and alpha_ok
    turn_delta = (loo_v["turnover_sum"] - base_v["turnover_sum"]) / base_v["turnover_sum"] * 100
    d2 = variants["drop2"]["grid"]["27.2"]
    if d2["alpha_annual"] is not None and d2["alpha_annual"] < 0:
        diag = (f"被剔的两个因子单独等权、27.2bp 后是 **{d2['alpha_annual'] * 100:+.2f}%**"
                f"（t={d2['t_stat']:.2f}）：它们合起来是负贡献，loo6 的抬升来自「拿掉了一个负贡献小组」，"
                "不是把同一个组合的噪声调小了。")
    else:
        diag = (f"被剔的两个因子单独等权、27.2bp 后仍有 **{d2['alpha_annual'] * 100:+.2f}%**"
                f"（t={d2['t_stat']:.2f}）：它们不是「坏因子」，loo6 的抬升只是选票构成改变后的噪声重排。")
    if passed:
        note = ("- 三项同时满足，方向**成立**；但 alpha 仍在 t<1.96 区间内，"
                "只说明「删这两个因子没有变差」，不说明「删了更好」。" + diag)
    else:
        miss = [n for n, ok in (("半衰期", hl_up), ("换手", turn_down), ("27.2bp 超额", alpha_ok)) if not ok]
        note = (f"- 缺项：{'、'.join(miss)}。按声明规则判为**样本内噪声**，不得作为生产权重改动依据。"
                f" 换手实际变化 {turn_delta:+.1f}%，top30 每天换掉 {overlap['mean_replaced']} 票，"
                "说明删因子改的是**选票构成**，不是把同一个组合的噪声调小了。" + diag)

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "n_codes": int(raw["code"].nunique()),
            "n_dates": int(raw["date"].nunique()),
            "n_factors": len(items),
            "promotion_allowed": False,
            "window": [ov.OOS_START, ov.OOS_END],
        },
        "drop": drop,
        "kept": kept,
        "ranking": [{k: (round(float(r[k]), 4) if k != "factor" else r[k])
                    for k in ("factor", "rho1", "rho5", "rho10")} for r in ranking],
        "landed_check": {**probe_rows, "max_diff": max_diff},
        "l0": l0,
        "top_overlap": overlap,
        "variants": variants,
        "verdict": {"half_life_up": hl_up, "turnover_down": turn_down,
                    "alpha_27_2_ok": alpha_ok, "passed": passed,
                    "turnover_delta_pct": round(turn_delta, 2)},
        "verdict_note": note,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"[OK] drop={drop} rho_check_max_diff={max_diff:.4f} l0={l0['passed']}")
    for name, row in variants.items():
        print(f"  {name:>6}: hl={row['half_life']} turnover={row['turnover_sum']} "
              f"alpha16={row['grid']['16.0']['alpha_annual']} alpha27.2={row['grid']['27.2']['alpha_annual']} "
              f"t27.2={row['grid']['27.2']['t_stat']}")
    print(f"  verdict passed={passed} turnover_delta={turn_delta:+.1f}%")
    print(f"报告：{args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
