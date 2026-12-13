"""把 OOS 台账里「通过」的 promoted 因子合成等权排名组合，再跑同一套 OOS 模拟。

单因子通过 ≠ 组合能盈利，所以这里只回答一个问题：**这批通过因子合起来，
在 2025-07-01~2026-12-04 的独立验证段里，扣费后还有没有正超额？**

口径完全复用 ``scripts/oos_validate.py``（同一股票池、top 30 等权、monthly
再平衡、双边万三 + 1 tick 滑点 + 单票 5% ADV 容量截断），只把“单因子分数”
换成“多因子横截面百分位排名的等权平均”，避免不同因子量纲互相压倒。

输出：``reports/oos_portfolio_2026.md`` 与 ``reports/oos_portfolio_2026.json``。
这是**样本外**口径，不是实盘收益、不含印花税与最低佣金，也不构成收益承诺。

用法::

    .venv\\Scripts\\python.exe scripts\\oos_portfolio.py
    .venv\\Scripts\\python.exe scripts\\oos_portfolio.py --results reports/oos_ledger_2026_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_validate as ov  # noqa: E402


def passing_items(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """只取 verdict.passed 的因子；没有 verdict 的记录不算通过。"""
    out = []
    for item in results:
        verdict = item.get("verdict") or {}
        if verdict.get("passed") is True:
            out.append(item)
    return out


def composite_panel(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """每个因子做横截面百分位排名（乘 direction）后等权平均，返回带 factor 列的面板。"""
    pieces: list[pd.Series] = []
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        series = frame.set_index(["code", "date"])["factor"]
        ranked = series.groupby(level="date").rank(pct=True)
        pieces.append(ranked * int(item.get("direction") or 1))
    composite = pd.concat(pieces, axis=1).mean(axis=1, skipna=True)
    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return panel.merge(composite.rename("factor"), left_on=["code", "date"],
                       right_index=True, how="left")


def judge(res: ov.SimResult) -> dict[str, Any]:
    """与 oos_validate 同一套通过门禁（OOS 净口径）。"""
    if res.error:
        return {"passed": False, "cause": "insufficient_sample", "reason": res.error}
    if res.n_days < ov.MIN_OOS_DAYS or res.n_rebalances < ov.MIN_REBALANCES:
        return {"passed": False, "cause": "insufficient_sample",
                "reason": f"样本不足：{res.n_days} 天 / {res.n_rebalances} 次再平衡"}
    if res.avg_candidates < ov.MIN_CROSS_SECTION:
        return {"passed": False, "cause": "insufficient_sample",
                "reason": f"截面不足：日均 {res.avg_candidates} 只"}
    if not np.isfinite(res.annual_net) or res.annual_net < ov.PASS_MIN_ANNUAL:
        cause = "cost" if (np.isfinite(res.annual_gross) and res.annual_gross >= ov.PASS_MIN_ANNUAL) else "decay"
        return {"passed": False, "cause": cause,
                "reason": f"净年化 {res.annual_net:.4f} 未达 {ov.PASS_MIN_ANNUAL:.2%}（毛 {res.annual_gross:.4f}）"}
    if not np.isfinite(res.max_dd_net) or res.max_dd_net < ov.PASS_MAX_DD:
        return {"passed": False, "cause": "decay",
                "reason": f"回撤 {res.max_dd_net:.4f} 深于 {ov.PASS_MAX_DD:.2%}"}
    return {"passed": True, "cause": "", "reason": ""}


def picks_table(panel: pd.DataFrame, top_n: int = 30) -> tuple[pd.Timestamp, list[dict[str, Any]]]:
    """用最新一个交易日的合成分数取前 top_n，作为 paper 组合候选（不是交易指令）。"""
    frame = panel.dropna(subset=["factor"]).copy()
    if frame.empty:
        return pd.Timestamp("1970-01-01"), []
    last = pd.Timestamp(frame["date"].max())
    day = frame[frame["date"] == last].sort_values(["factor", "code"], ascending=[False, True])
    picks = []
    for rank, (_, row) in enumerate(day.head(top_n).iterrows(), 1):
        picks.append({"rank": rank, "code": str(row["code"]), "name": str(row.get("name") or ""),
                      "score": round(float(row["factor"]), 4)})
    return last, picks


def pool_provenance(payload: dict[str, Any], results_path: str,
                    items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """picks 的来源凭证：用的是哪份池、哪个 run_at、哪几个因子（指纹可对账）。

    22:30 的预检只能看 mtime 旧不旧，看不出「picks 是不是这份池算的」。把池的路径、
    run_at 与因子集合指纹写进 picks，事后审计才能证明「picks 与池子同源」，而不是
    两份各自更新的文件恰好同一天。
    """
    meta = payload.get("meta") or {}
    blob = json.dumps([[x.get("name"), x.get("expression"), x.get("direction")] for x in items],
                      ensure_ascii=False, sort_keys=True)
    return {
        "path": str(results_path),
        "run_at": meta.get("run_at"),
        "oos_window": meta.get("oos_window"),
        "n_factors": len(items),
        "factors": [x.get("name") for x in items],
        "fingerprint": hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16],
    }


def render_picks(last: pd.Timestamp, picks: Sequence[dict[str, Any]], n_factors: int,
                 provenance: dict[str, Any] | None = None) -> str:
    lines = [
        "# 合成因子 paper 组合候选（研究用，非交易指令）",
        "",
        f"- 信号日：{last.date().isoformat()}（最新一根日线）；参与因子 {n_factors} 个（OOS 已通过的 promoted）。",
        "- 口径：横截面百分位排名等权合成后取前 30；**不是买卖建议、不含仓位与风控**，只用于事后兑现打分。",
        "- 兑现方式：按下一交易日收盘入场、5/20 个交易日后按 `pipeline/forward_score.py` 口径打分。",
    ]
    if provenance:
        lines.append(f"- 同源凭证：因子池 `{provenance['path']}`（run_at={provenance['run_at']}，"
                     f"指纹 {provenance['fingerprint']}，{provenance['n_factors']} 个因子）。")
    lines += [
        "",
        "| 排名 | 代码 | 名称 | 合成分数 |",
        "|---|---|---|---|",
    ]
    for p in picks:
        lines.append(f"| {p['rank']} | {p['code']} | {p['name']} | {p['score']:.4f} |")
    lines.append("")
    return "\n".join(lines)


def _pct(value: Any) -> str:
    return f"{value:.2%}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def stamp_duty(res: dict[str, Any], rate: float = 0.001) -> dict[str, float]:
    """卖出印花税敏感性：按「单边换手≈卖出次数」估，不计入主口径。"""
    turnover = res.get("turnover_annualized")
    annual = res.get("annual_net")
    if not isinstance(turnover, (int, float)) or not isinstance(annual, (int, float)):
        return {"rate": rate, "drag": float("nan"), "annual_net_after": float("nan")}
    drag = rate * float(turnover)
    return {"rate": rate, "drag": drag, "annual_net_after": float(annual) - drag}


def render_markdown(payload: dict[str, Any]) -> str:
    meta, res, verdict, used = payload["meta"], payload["oos"], payload["verdict"], payload["factors"]
    lines = [
        "# 通过因子的组合级 OOS 复核（2026）",
        "",
        f"- 运行时间：{meta['run_at']}；命令 `{meta['command']}`。",
        f"- 参与因子：{len(used)} 个（OOS 台账 verdict.passed=true），等权横截面百分位排名合成。",
        f"- 口径：复用 `scripts/oos_validate.py` —— top {meta['top_n']} 等权、{meta['rebalance']} 再平衡、"
        f"双边万三 + {meta['slippage_tick']} 元滑点 + 单票 {meta['capacity_pct']:.0%} ADV；"
        f"验证段 {meta['oos_window'][0]} ~ {meta['oos_window'][1]}。",
        "- **这是样本外净口径的工程复核，不是实盘收益、不是收益承诺；未含印花税与最低佣金五元。**",
        "",
        "## 参与因子",
        "",
        "| 因子 | 单因子 OOS 净年化 | 单因子夏普(净) | 方向 |",
        "|---|---|---|---|",
    ]
    for item in used:
        lines.append(f"| {item['name']} | {_pct(item.get('annual_net'))} | "
                     f"{item.get('sharpe_net', float('nan')):.4f} | {item.get('direction')} |")
    lines += [
        "",
        "## 组合结果（OOS 净口径）",
        "",
        f"- 净年化 **{_pct(res['annual_net'])}**｜毛年化 {_pct(res['annual_gross'])}｜"
        f"夏普(净) {res['sharpe_net']:.4f}｜最大回撤(净) {_pct(res['max_dd_net'])}",
        f"- 成本拖累 {_pct(res['cost_drag'])}｜年均单边换手 {res['turnover_annualized']:.4f}｜"
        f"容量资金规模 {res['capacity_capital_yuan'] / 10000:.1f} 万元｜容量截断 {res['limited_share']:.2%}",
        f"- 印花税敏感性（未计入上表）：按卖出 {payload['stamp_duty']['rate']:.1%}、单边换手 "
        f"{res['turnover_annualized']:.2f} 倍估算，再拖累约 {_pct(payload['stamp_duty']['drag'])}，"
        f"对应净年化约 {_pct(payload['stamp_duty']['annual_net_after'])}",
        f"- 样本：{res['n_days']} 个交易日 / {res['n_rebalances']} 次再平衡 / 日均可选 {res['avg_candidates']} 只",
        "",
        f"## 判定：{'通过' if verdict['passed'] else '不通过'}"
        + (f"（死因 {verdict['cause']}）" if verdict["cause"] else ""),
        f"- 依据：{verdict['reason'] or '净年化 ≥ 2% 且回撤不深于 -45%'}",
        "",
        "## 边界说明",
        "",
        "- 组合只由“单因子 OOS 已通过”的因子构成，存在选择偏差：这些因子本来就是按 2026-12-04 之前的数据挑出来的；",
        "  因此本报告只能证明「这批因子的组合在验证段扣费后仍为正」，不能证明未来收益。",
        "- 换手与成本按统一假设估算；真实成交价、冲击成本、涨跌停与停牌限制未建模。",
        "",
    ]
    return "\n".join(lines)


def _write_picks(last: pd.Timestamp, picks: Sequence[dict[str, Any]], n_factors: int,
                 provenance: dict[str, Any] | None = None) -> None:
    """写 picks 两件套；单独拆出来是为了让 --picks-only 不改写 OOS 报表。"""
    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/portfolio_picks_latest.md").write_text(
        render_picks(last, picks, n_factors, provenance), encoding="utf-8")
    payload = {
        "signal_date": last.date().isoformat(), "n_factors": n_factors,
        "note": "研究用 paper 组合，非交易指令；用于事后兑现打分",
        "picks": picks,
    }
    if provenance:
        payload["pool"] = provenance
    Path("reports/portfolio_picks_latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"paper 组合 {len(picks)} 只（信号日 {last.date()}）", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="通过因子的组合级 OOS 复核")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default="reports/oos_portfolio_2026.md")
    parser.add_argument("--json-out", default="reports/oos_portfolio_2026.json")
    parser.add_argument("--picks", action="store_true",
                        help="额外输出最新交易日的 paper 组合候选到 reports/portfolio_picks_latest.md/json")
    parser.add_argument("--picks-only", action="store_true",
                        help="只重算候选并写 picks 文件，不重跑组合模拟、不改写 OOS 报表")
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子，组合复核无意义", flush=True)
        return 1
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    print(f"面板 {len(raw)} 行 / {raw['code'].nunique()} 只 / {len(items)} 个通过因子", flush=True)
    prov = pool_provenance(payload_in, args.results, items)
    print(f"同源因子池：{prov['path']} run_at={prov['run_at']} 指纹={prov['fingerprint']}"
          f"（{prov['n_factors']} 个因子）", flush=True)

    panel = composite_panel(raw, items)
    if args.picks_only:
        last, picks = picks_table(panel, ov.TOP_N)
        _write_picks(last, picks, len(items), prov)
        return 0
    res = ov.run_simulation(panel, direction=1, start=ov.OOS_START, end=ov.OOS_END, window="oos")
    verdict = judge(res)

    used = [{"name": x["name"], "direction": x.get("direction"),
             "expression": x["expression"],
             "annual_net": (x.get("oos") or {}).get("annual_net"),
             "sharpe_net": (x.get("oos") or {}).get("sharpe_net")} for x in items]
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/oos_portfolio.py",
            "top_n": ov.TOP_N, "rebalance": ov.REBALANCE, "slippage_tick": ov.SLIPPAGE_TICK,
            "capacity_pct": ov.CAPACITY_PCT, "oos_window": [ov.OOS_START, ov.OOS_END],
            "universe_n": ov.UNIVERSE_N, "n_factors": len(items),
        },
        "oos": ov._sim_to_dict(res),
        "verdict": verdict,
        "stamp_duty": stamp_duty(ov._sim_to_dict(res)),
        "factors": used,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render_markdown(payload), encoding="utf-8")
    print(f"组合 OOS 净年化 {res.annual_net:.4f} 夏普 {res.sharpe_net:.4f} 回撤 {res.max_dd_net:.4f} "
          f"-> {'通过' if verdict['passed'] else '不通过 ' + str(verdict['cause'])}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    if args.picks:
        last, picks = picks_table(panel, ov.TOP_N)
        _write_picks(last, picks, len(items), prov)
    return 0


if __name__ == "__main__":
    sys.exit(main())
