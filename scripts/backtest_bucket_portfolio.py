#!/usr/bin/env python
"""4/3/3 三仓桶组合回测（月频、向量化、按真实换手计成本）。

口径：
- A 仓 40%（4/10）：R1/R2 稳健产品代理 = 现金按 --cash-yield 年化计息。
  数据里没有货币/理财/债券行情，这个数字是假设，不是产品收益。
- B 仓 30%（3/10）：LowVolTrendStrategy 选 3 只，每只 10%。
- C 仓 30%（3/10）：PolicyLeaderStrategy 选 3 只，每只 10%。
  默认 proxy 口径（大市值+趋势+高弹性）；--c-mode policy 需要真实行业映射，缺数据直接失败。
- 成本：单边 0.25%（佣金+滑点+印花摊薄），只对进出场名收，续持不收。
- --gate ma20：大盘等权指数收盘 > 自身 MA20 才允许 C 仓建仓，否则 C 仓空仓。

样本：按 00/30/60/68 各抽 --per-prefix 只（seed=42），当前存续股票池，
不是 point-in-time 全市场，存在幸存者偏差；结论只作研究证据，promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strategy.bucket_portfolio import add_features, lowvol_pass, policy_pass
from utils.csv_manager import CSVManager

ONE_SIDE = 0.0025
BOARD_NAMES = {"沪市主板", "深市主板", "创业板", "科创板", "北交所", "未知"}
POLICY_INDUSTRIES = ["电子", "半导体", "电力设备", "国防军工", "计算机", "通信",
                     "机械设备", "医药生物", "有色金属", "基础化工"]


def sample_codes(per_prefix: int, seed: int = 42) -> list[str]:
    names = json.loads((ROOT / "data" / "stock_names.json").read_text(encoding="utf-8"))
    groups: dict[str, list[str]] = {}
    for code in sorted(names):
        groups.setdefault(code[:2], []).append(code)
    rng = random.Random(seed)
    out: list[str] = []
    for prefix in ("00", "30", "60", "68"):
        pool = groups.get(prefix, [])
        out.extend(rng.sample(pool, min(per_prefix, len(pool))))
    return out


def load_panel(codes: list[str], end: str) -> pd.DataFrame:
    mgr = CSVManager(str(ROOT / "data"))
    frames = []
    for code in codes:
        try:
            df = mgr.read_stock(code)
        except Exception:
            continue
        if df is None or df.empty or len(df) < 320:
            continue
        f = add_features(df)
        f["code"] = code
        frames.append(f)
    if not frames:
        raise SystemExit("no data loaded")
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel[(panel["date"] >= "2020-06-01") & (panel["date"] <= end)]
    return panel


def forward_returns(prices: pd.DataFrame, d: pd.Timestamp, horizon: int = 20) -> pd.Series:
    dates = prices.index
    i = dates.get_loc(d)
    j = min(i + horizon, len(dates) - 1)
    return prices.iloc[j] / prices.iloc[i] - 1


def run(panel: pd.DataFrame, args) -> dict:
    industry = {}
    if args.c_mode == "policy":
        path = ROOT / "data" / "industry_map.json"
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        industry = {c: v for c, v in raw.items() if v and v not in BOARD_NAMES}
        if not industry:
            raise SystemExit("c-mode=policy 需要真实行业映射，industry_map.json 只有板块名；fail-closed")

    prices = panel.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    ret1 = prices.pct_change()
    eqi = (1 + ret1.mean(axis=1).fillna(0)).cumprod()
    regime = eqi > eqi.rolling(20).mean()

    lp = {"max_vol": 0.30, "min_amount": 3e7, "min_price": 2.0}
    pp = {"mode": args.c_mode, "min_vol": 0.30, "max_vol": 0.70, "min_cap": 1e10,
          "min_amount": 5e7, "min_price": 2.0, "industries": POLICY_INDUSTRIES}

    panel["ym"] = panel["date"].dt.to_period("M")
    last_days = panel.groupby("ym")["date"].max()
    snap = panel[panel["date"].isin(set(last_days))].copy()
    snap = snap.dropna(subset=["ma_long", "vol_long", "mom_long", "amt_avg", "cap", "close"])
    snap = snap[(snap["close"] > 2) & (snap["amt_avg"] > 3e7) & (snap["close"] > snap["ma_long"])]

    rows, prev_b, prev_c = [], set(), set()
    for ym, g in snap.groupby("ym"):
        if len(g) < 20:
            continue
        d = g["date"].max()
        fwd = forward_returns(prices, d)
        g = g.copy()
        g["fwd"] = g["code"].map(fwd)
        g["ok_b"] = g.apply(lambda r: lowvol_pass(r, lp), axis=1)
        if args.c_mode == "off":
            g["ok_c"] = False
        else:
            g["ok_c"] = g.apply(lambda r: policy_pass(r, pp, industry.get(r["code"])), axis=1)
        b = g[g["ok_b"]].nsmallest(3, "vol_long")
        c_allowed = bool(regime.get(d, False)) if args.gate == "ma20" else True
        c = g[g["ok_c"]].nlargest(3, "cap") if c_allowed else g.iloc[0:0]

        ent_b = len(set(b["code"]) - prev_b)
        ext_b = len(prev_b - set(b["code"]))
        ent_c = len(set(c["code"]) - prev_c)
        ext_c = len(prev_c - set(c["code"]))
        prev_b, prev_c = set(b["code"]), set(c["code"])

        cost = 0.1 * ONE_SIDE * (ent_b + ext_b + ent_c + ext_c)
        b_ret = float((b["fwd"] * 0.1).sum()) if len(b) else 0.0
        c_ret = float((c["fwd"] * 0.1).sum()) if len(c) else 0.0
        port = 0.4 * (args.cash_yield / 12) + b_ret + c_ret - cost
        rows.append({"ym": str(ym), "n_b": len(b), "n_c": len(c),
                     "b_contrib": round(b_ret, 6), "c_contrib": round(c_ret, 6),
                     "cost": round(cost, 6), "port_ret": round(port, 6),
                     "regime": bool(regime.get(d, False))})
    res = pd.DataFrame(rows)
    res["year"] = res["ym"].str[:4]
    res = res[res["ym"].astype(str) >= args.start[:7]].reset_index(drop=True)

    def stats(p: pd.Series) -> dict:
        nav = (1 + p).cumprod()
        yearly = p.groupby(res["year"]).sum()
        return {
            "cum_return": round(float(nav.iloc[-1] - 1), 4),
            "max_drawdown": round(float((nav / nav.cummax() - 1).min()), 4),
            "monthly_mean": round(float(p.mean()), 4),
            "yearly": {k: round(float(v), 4) for k, v in yearly.items()},
            "yearly_positive": int((yearly > 0).sum()),
            "n_months": int(len(p)),
        }

    out = {
        "spec": vars(args) | {"weights": [0.4, 0.3, 0.3], "one_side_cost": ONE_SIDE,
                              "sample_codes": len(panel["code"].unique())},
        "portfolio": stats(res["port_ret"]),
        "portfolio_no_cash_yield": stats(res["port_ret"] - 0.4 * (args.cash_yield / 12)),
        "b_sleeve_only": stats(res["b_contrib"]),
        "c_sleeve_only": stats(res["c_contrib"]),
        "avg_holdings": {"b": round(float(res["n_b"].mean()), 2),
                         "c": round(float(res["n_c"].mean()), 2)},
        "avg_monthly_cost": round(float(res["cost"].mean()), 4),
        "months": res.to_dict(orient="records"),
        "limitations": ["当前存续股票池，非 point-in-time，存在幸存者偏差",
                        "R1/R2 仓是收益率假设，不是真实产品数据",
                        "C 仓 proxy 口径不等于政策行业验证；无行业数据时不能用它下政策结论",
                        "样本 240 只、月频、单一成本模型，promotion_allowed=false"],
    }
    return out


def write_markdown(d: dict, path: Path) -> None:
    p, b, c = d["portfolio"], d["b_sleeve_only"], d["c_sleeve_only"]
    lines = [
        "# 4/3/3 三仓桶策略回测（2026-12-06）", "",
        "> 研究证据，不是实盘收益承诺。promotion_allowed=false。", "",
        f"- 口径：A 仓 40% 现金年化 {d['spec']['cash_yield']:.1%}；B 仓 30% 低波 3 只；"
        f"C 仓 30% 龙头 3 只（mode={d['spec']['c_mode']}，闸门={d['spec']['gate']}）。",
        f"- 样本 {d['spec']['sample_codes']} 只（00/30/60/68 各 {d['spec']['per_prefix']}，seed=42），"
        f"{p['n_months']} 个月，单边成本 {ONE_SIDE:.2%}。", "",
        "## 组合结果", "",
        "| 指标 | 组合 | 仅 B 仓 | 仅 C 仓 |", "|---|---:|---:|---:|",
        f"| 累计收益 | {p['cum_return']:.2%} | {b['cum_return']:.2%} | {c['cum_return']:.2%} |",
        f"| 最大回撤 | {p['max_drawdown']:.2%} | {b['max_drawdown']:.2%} | {c['max_drawdown']:.2%} |",
        f"| 月均收益 | {p['monthly_mean']:.2%} | {b['monthly_mean']:.2%} | {c['monthly_mean']:.2%} |",
        f"| 正收益年份 | {p['yearly_positive']} | {b['yearly_positive']} | {c['yearly_positive']} |",
        "", "## 分年", "",
        "| 年份 | 组合 | 仅 B 仓 | 仅 C 仓 |", "|---|---:|---:|---:|",
    ]
    for y in p["yearly"]:
        lines.append(f"| {y} | {p['yearly'][y]:.2%} | {b['yearly'].get(y, 0):.2%} | {c['yearly'].get(y, 0):.2%} |")
    lines += [
        "", f"- 平均持仓：B {d['avg_holdings']['b']}/3，C {d['avg_holdings']['c']}/3；"
        f"平均月成本 {d['avg_monthly_cost']:.2%}。",
        "", "## 边界", "",
    ]
    lines += [f"- {x}" for x in d["limitations"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-prefix", type=int, default=60)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-09-30")
    ap.add_argument("--cash-yield", type=float, default=0.02)
    ap.add_argument("--c-mode", choices=["proxy", "policy", "off"], default="proxy")
    ap.add_argument("--gate", choices=["none", "ma20"], default="ma20")
    ap.add_argument("--output", default="reports/bucket_433_2026-12-06.json")
    args = ap.parse_args()

    panel = load_panel(sample_codes(args.per_prefix), args.end)
    out = run(panel, args)
    out_path = ROOT / args.output
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out, out_path.with_suffix(".md"))
    p, b, c = out["portfolio"], out["b_sleeve_only"], out["c_sleeve_only"]
    print(f"portfolio cum={p['cum_return']:.2%} mdd={p['max_drawdown']:.2%} "
          f"yearly_positive={p['yearly_positive']}/{len(p['yearly'])}")
    print(f"B-only cum={b['cum_return']:.2%}  C-only cum={c['cum_return']:.2%}")
    print("saved", out_path)


if __name__ == "__main__":
    main()
