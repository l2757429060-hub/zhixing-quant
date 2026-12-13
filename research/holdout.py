"""密封留出集（sealed holdout）—— 训练/调参期不可见结果的评测隔离层。

对应 AUTONOMY.md §7 留出集规则：

- 数据与结果分离：``panel/`` 存密封区间行情/因子输入（回测方可读）；
  ``sealed/`` 存结果与指标，仅月度揭封任务可读。
- sealed 内每个产物带 sha256 与时间戳，登记 ``sealed/manifest.json``。
- 揭封入口：``python -m research.holdout --reveal --month YYYY-MM``，
  输出 ``reports/holdout_YYYYMM.md``，只写「通过/不通过 + 死因」，
  不写可被反向优化的细粒度分数。

红线：本模块不修改任何现有 loader；密封区间、股票池、成本假设属 C 级，
agent 不得自行更改，代码内冻结为常量 HOLDOUT_INTERVAL。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_discovery.expression import ExpressionError, FactorExpression  # noqa: E402
from utils.csv_manager import CSVManager

# ── 冻结配置（C 级：区间 / 股票池 / 成本假设不得由 agent 自行更改）─────────

HOLDOUT_INTERVAL: dict[str, Any] = {
    "start": "2020-01-01",
    "end": "2020-12-31",
    "universe_rule": "全量已存个股（CSVManager.list_all_stocks），密封区间内有 K 线者入面板",
    "label": "未见（依据仓库留存的挖掘/调参产物核对，provisional）",
    "is_truly_unseen": "provisional",
    "caveat": (
        "核对范围：factor_discovery 训练 2021-01-01~2023-12-31 / 验证 2024 / 测试 2025；"
        "swarm 调参 2024-01-01~2025-05-14（oos 2025-01-01 起）；"
        "sidechain 归档回测 2024-07-01~2025-06-30；overnight 校验 2021-2023。"
        "2020 未出现在上述留存结果中。保留疑点：strategy/walkforward.py 默认 "
        "start_date=2020-01-01（无留存报告产物）；scripts/validate_0amv_oos.py 在 AMV "
        "序列上以 2019-2024 为拟合段、2020-01-01 起切 fold；个别调试脚本引用 2019。"
        "无法证明历史上从未被交互式跑过，故不作绝对样本外承诺。"
    ),
    "coverage": {
        "trading_days": 243,
        "stocks_with_bars": 3901,
        "bars": 622386,
        "note": (
            "2019-01-01~2019-12-31 仅 8 票 / 244 交易日 / 1372 条，覆盖不足已弃用；"
            "2021-01-01~2021-06-30 落在 factor_discovery 训练段 2021-2023 内，已用过，不选。"
        ),
    },
}

REVEAL_ENV = "HOLDOUT_REVEAL"
MANIFEST_NAME = "manifest.json"
PANEL_CSV = "panel_2020.csv"

# 训练/调参源码目录：密封性静态扫描只覆盖这些路径
TRAINING_SCAN_DIRS = (
    "strategy",
    "factor_discovery",
    "swarm",
    "qwen_tuning",
    "overnight",
    "backtest",
    "ml_factor",
    "pipeline",
    "core",
    "ai_selector",
    "sidechain",
    "simulation",
)

# sealed 路径在训练代码中出现即视为密封性被破坏的标记
SEALED_MARKERS = (
    "holdout/sealed",
    "holdout\\sealed",
    "sealed/manifest",
    "holdout.sealed",
)

PANEL_COLUMNS = [
    "date", "code", "open", "high", "low", "close",
    "volume", "amount", "turnover", "market_cap",
]

# ── OOS 评估口径（与 scripts/oos_validate.py 同一把尺子；成本假设属 C 级，agent 不得自改）──

EVAL_TOP_N = 30
EVAL_REBALANCE = "monthly"
INITIAL_CASH = 1_000_000.0
TRADING_DAYS = 252
COMMISSION_RATE = 0.0003        # 双边万三，每边
SLIPPAGE_TICK = 0.01            # 1 tick，单位元
CAPACITY_PCT = 0.05             # 单票仓位 ≤ 5% ADV
ADV_WINDOW = 20
MIN_OOS_DAYS = 60
MIN_REBALANCES = 3
MIN_CROSS_SECTION = 20
PASS_MIN_ANNUAL = 0.02
PASS_MAX_DD = -0.45
CAPACITY_LIMIT_SHARE = 0.20
MIN_EVALUABLE_FOR_VERDICT = 3
PASS_MAJORITY_SHARE = 0.5
OVERLAY_REL = Path("data") / "reports" / "sidechain" / "overlay.json"

COST_ASSUMPTIONS = {
    "commission_per_side": COMMISSION_RATE,
    "slippage_tick_yuan": SLIPPAGE_TICK,
    "capacity_pct_of_adv": CAPACITY_PCT,
    "adv_window": ADV_WINDOW,
    "note": "未含印花税与最低佣金五元；口径与 scripts/oos_validate.py 一致。",
}

METRIC_DEFINITIONS = {
    "annual_net": "扣费后净值按 252 交易日复利年化收益率；annual_gross 为扣费前同口径。",
    "max_dd_net": "扣费后净值序列相对历史峰值的最大回撤（负值）。",
    "sharpe_net": "日净值收益均值/标准差 × √252，无风险利率取 0。",
    "turnover_annualized": "年均单边换手（单边成交额/组合净值）。",
    "limited_share": "被 5% ADV20 容量上限截断的槽位占比。",
    "panel": "样本区间、股票数与 K 线计数来自 panel/interval.json 与面板 CSV 实读。",
}

WARMUP_CAVEAT = (
    "面板仅含密封区间（2020-01-01~2020-12-31）日线；长窗口因子在区间前段预热不足，"
    "早期因子值记 NaN，评估未读取区间外原始行情补预热。"
)


# ── 路径 ────────────────────────────────────────────────────────────────


def _dirs(base: str | Path | None = None) -> tuple[Path, Path, Path]:
    root = Path(base) if base else ROOT
    panel_dir = root / "data" / "holdout" / "panel"
    sealed_dir = root / "data" / "holdout" / "sealed"
    reports_dir = root / "reports"
    return panel_dir, sealed_dir, reports_dir


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_bytes(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _require_reveal_access() -> None:
    """sealed 访问护栏：除月度揭封/封存进程外，一律拒绝读取或写入。"""
    if os.environ.get(REVEAL_ENV) != "1":
        raise PermissionError(
            "sealed 目录仅月度揭封任务可读（设置环境变量 HOLDOUT_REVEAL=1）；"
            "训练/调参路径不得访问 data/holdout/sealed。"
        )


# ── manifest（仅揭封护栏内可读写）───────────────────────────────────────


def load_manifest(sealed_dir: Path) -> dict[str, Any]:
    _require_reveal_access()
    path = sealed_dir / MANIFEST_NAME
    if not path.exists():
        return {
            "version": 1,
            "interval": HOLDOUT_INTERVAL,
            "created_at": None,
            "updated_at": None,
            "entries": [],
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _save_manifest(sealed_dir: Path, manifest: dict[str, Any]) -> None:
    _require_reveal_access()
    sealed_dir.mkdir(parents=True, exist_ok=True)
    (sealed_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


# ── 面板（panel：回测方可读的密封区间输入）───────────────────────────────


def build_panel(*, base: str | Path | None = None) -> dict[str, Any]:
    """从现有个股 CSV 快照密封区间行情到 panel/（只读复用现有 loader，不改 loader）。"""
    panel_dir, _, _ = _dirs(base)
    panel_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(base) / "data" if base else ROOT / "data"
    mgr = CSVManager(str(data_root))

    start, end = HOLDOUT_INTERVAL["start"], HOLDOUT_INTERVAL["end"]
    out_csv = panel_dir / PANEL_CSV
    stocks = 0
    rows = 0

    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(PANEL_COLUMNS)
        for code in mgr.list_all_stocks():
            df = mgr.read_stock(code)
            if df is None or df.empty:
                continue
            df = df.copy()
            df["date"] = df["date"].astype(str).str[:10]
            win = df[(df["date"] >= start) & (df["date"] <= end)]
            if win.empty:
                continue
            stocks += 1
            for _, r in win.iterrows():
                writer.writerow([r["date"], code] +
                                [_safe_num(r.get(col)) for col in PANEL_COLUMNS[2:]])
                rows += 1

    meta = {
        **HOLDOUT_INTERVAL,
        "panel_file": PANEL_CSV,
        "built_at": _now(),
        "stocks": stocks,
        "rows": rows,
    }
    (panel_dir / "interval.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"stocks": stocks, "rows": rows, "panel_file": str(out_csv)}


def _safe_num(value: Any) -> Any:
    if value is None:
        return ""
    try:
        if isinstance(value, float):
            if value != value:  # NaN
                return ""
        return value
    except Exception:
        return value


# ── 面板 OOS 评估（只读 panel/；评估路径不接触 sealed/ 历史结果）──────────────


def load_panel(base: str | Path | None = None) -> dict[str, Any]:
    """读取密封面板（panel/ 内 CSV + interval.json），返回面板 DataFrame 与元信息。

    隔离红线：本函数只打开 ``data/holdout/panel/`` 下的文件，
    不读取 ``sealed/`` 内任何历史结果数值。
    """
    panel_dir, _, _ = _dirs(base)
    csv_path = panel_dir / PANEL_CSV
    meta_path = panel_dir / "interval.json"
    if not csv_path.exists():
        raise FileNotFoundError(f"密封面板缺失：{csv_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    df = pd.read_csv(csv_path, encoding="utf-8", dtype={"code": str})
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover", "market_cap"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df["ret"] = df.groupby("code")["close"].pct_change()
    df["adv20"] = df.groupby("code")["amount"].transform(
        lambda s: s.rolling(ADV_WINDOW, min_periods=5).mean().shift(1)
    )
    return {"panel": df, "meta": meta}


def load_promoted_factors(base: str | Path | None = None) -> list[dict[str, Any]]:
    """从 sidechain overlay 登记簿读取当前 promoted 因子清单（非 sealed 产物）。"""
    root = Path(base) if base else ROOT
    overlay_path = root / OVERLAY_REL
    if not overlay_path.exists():
        raise FileNotFoundError(f"因子登记簿缺失：{overlay_path}")
    data = json.loads(overlay_path.read_text(encoding="utf-8"))
    factors: list[dict[str, Any]] = []
    for item in data.get("factors", []):
        factors.append({
            "id": item["id"],
            "name": item.get("name", ""),
            "expression": item.get("expression", ""),
            "direction": int(item.get("direction", 1)),
            "kind": item.get("kind", ""),
        })
    return factors


def _attach_factor(panel: pd.DataFrame, expression: str) -> pd.DataFrame:
    expr = FactorExpression(expression)
    out = panel.copy().reset_index(drop=True)
    out["factor"] = np.nan
    for _code, sub in out.groupby("code"):
        out.loc[sub.index, "factor"] = expr.eval(sub)
    return out


def _max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return float("nan")
    return float((nav / nav.cummax() - 1.0).min())


def _annualize(total_return: float, n_days: int) -> float:
    if n_days <= 0 or not np.isfinite(total_return):
        return float("nan")
    if total_return <= -1:
        return -1.0
    return float((1.0 + total_return) ** (TRADING_DAYS / n_days) - 1.0)


def _sharpe(curve: list[float]) -> float:
    nav = pd.Series(curve)
    daily = nav.pct_change().dropna()
    if len(daily) < 2 or daily.std() <= 0 or not np.isfinite(daily.mean()):
        return float("nan")
    return round(float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)), 4)


def _run_simulation(
    panel: pd.DataFrame, *, direction: int, start: str, end: str
) -> dict[str, Any]:
    """等权 top_n 月度再平衡模拟，返回净/毛口径指标（口径对齐 oos_validate）。"""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["factor"] = pd.to_numeric(frame["factor"], errors="coerce")
    frame = frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]
    res: dict[str, Any] = {
        "n_days": 0,
        "n_rebalances": 0,
        "avg_candidates": 0.0,
        "annual_net": float("nan"),
        "annual_gross": float("nan"),
        "max_dd_net": float("nan"),
        "turnover_avg": 0.0,
        "turnover_annualized": 0.0,
        "sharpe_net": float("nan"),
        "limited_slots": 0,
        "total_slots": 0,
        "limited_share": 0.0,
        "error": None,
    }
    if frame.empty:
        res["error"] = "窗口内无行情"
        return res
    valid = frame[
        np.isfinite(frame["factor"]) & (frame["close"] > 0) & (frame["volume"] > 0)
    ]
    if valid.empty:
        res["error"] = "过滤后无有效因子值"
        return res

    period = valid["date"].dt.to_period("M" if EVAL_REBALANCE == "monthly" else "W")
    rebalance_days = sorted(valid.groupby(period)["date"].min().tolist())
    if not rebalance_days:
        res["error"] = "没有满足条件的再平衡日"
        return res

    dates = sorted(valid["date"].unique())
    res["n_days"] = len(dates)
    res["n_rebalances"] = len(rebalance_days)

    holdings: dict[str, float] = {}
    nav_gross = 1.0
    nav_net = 1.0
    gross_curve: list[float] = []
    net_curve: list[float] = []
    turnover_series: list[float] = []
    candidate_counts: list[int] = []
    limited_slots = 0
    total_slots = 0
    min_cap_notional = float("inf")
    by_day = {d: g for d, g in valid.groupby("date")}
    rebalance_set = set(rebalance_days)

    for d in dates:
        day = by_day.get(pd.Timestamp(d))
        if day is None:
            continue
        if holdings:
            held = day[day["code"].isin(holdings.keys())]
            ret_map = dict(zip(held["code"], held["ret"].fillna(0.0)))
            r_p = sum(w * float(ret_map.get(c, 0.0)) for c, w in holdings.items())
        else:
            r_p = 0.0
        nav_gross *= 1.0 + r_p
        nav_net *= 1.0 + r_p

        if pd.Timestamp(d) in rebalance_set:
            rows = day.copy()
            candidate_counts.append(len(rows))
            rows["score"] = direction * rows["factor"]
            rows = rows.sort_values(["score", "code"], ascending=[False, True])
            top = rows.head(EVAL_TOP_N)

            new_weights: dict[str, float] = {}
            for _, row in top.iterrows():
                code = str(row["code"])
                w_target = 1.0 / EVAL_TOP_N
                adv = float(row["adv20"]) if np.isfinite(row["adv20"]) else np.nan
                desired_notional = INITIAL_CASH * w_target
                w_cap = w_target
                limited = False
                if np.isfinite(adv) and adv > 0:
                    capacity_notional = CAPACITY_PCT * adv
                    if capacity_notional < min_cap_notional:
                        min_cap_notional = capacity_notional
                    if desired_notional > capacity_notional:
                        w_cap = capacity_notional / INITIAL_CASH
                        limited = True
                new_weights[code] = w_cap
                total_slots += 1
                if limited:
                    limited_slots += 1

            old_codes = set(holdings)
            new_codes = set(new_weights)
            buy_frac = 0.0
            sell_frac = 0.0
            slippage_frac = 0.0
            day_codes = set(day["code"])
            for code in old_codes | new_codes:
                w_old = holdings.get(code, 0.0)
                w_new = new_weights.get(code, 0.0)
                delta = w_new - w_old
                if delta > 0:
                    buy_frac += delta
                elif delta < 0:
                    sell_frac += -delta
                if abs(delta) > 0 and code in day_codes:
                    price_series = day.loc[day["code"] == code, "close"]
                    price = float(price_series.iloc[0]) if len(price_series) else np.nan
                    if np.isfinite(price) and price > 0:
                        slippage_frac += abs(delta) * SLIPPAGE_TICK / price

            commission = COMMISSION_RATE * (buy_frac + sell_frac)
            nav_net *= 1.0 - (commission + slippage_frac)
            turnover_series.append(0.5 * (buy_frac + sell_frac))
            holdings = new_weights

        gross_curve.append(nav_gross)
        net_curve.append(nav_net)

    res["avg_candidates"] = round(float(np.mean(candidate_counts)), 1) if candidate_counts else 0.0
    res["limited_slots"] = limited_slots
    res["total_slots"] = total_slots
    res["limited_share"] = round(limited_slots / total_slots, 4) if total_slots else 0.0

    net_total = net_curve[-1] - 1.0 if net_curve else float("nan")
    gross_total = gross_curve[-1] - 1.0 if gross_curve else float("nan")
    res["annual_net"] = round(_annualize(net_total, res["n_days"]), 4)
    res["annual_gross"] = round(_annualize(gross_total, res["n_days"]), 4)
    res["max_dd_net"] = round(_max_drawdown(pd.Series(net_curve)), 4)
    res["turnover_avg"] = round(float(np.mean(turnover_series)), 4) if turnover_series else 0.0
    years = res["n_days"] / TRADING_DAYS
    res["turnover_annualized"] = (
        round(res["turnover_avg"] * res["n_rebalances"] / years, 4) if years > 0 else 0.0
    )
    res["sharpe_net"] = _sharpe(net_curve)
    return res


def _judge(res: dict[str, Any]) -> dict[str, Any]:
    """单因子门禁判定；死因仅四类：decay / cost / capacity / insufficient_sample。"""
    if res["error"]:
        return {"passed": False, "cause": "insufficient_sample",
                "reason": f"数据不足：{res['error']}"}
    sample_ok = (
        res["n_days"] >= MIN_OOS_DAYS
        and res["n_rebalances"] >= MIN_REBALANCES
        and res["avg_candidates"] >= MIN_CROSS_SECTION
    )
    if not sample_ok:
        return {"passed": False, "cause": "insufficient_sample",
                "reason": f"数据不足：交易日 {res['n_days']}<{MIN_OOS_DAYS}；"
                          f"再平衡 {res['n_rebalances']}<{MIN_REBALANCES}；"
                          f"截面 {res['avg_candidates']:.0f}<{MIN_CROSS_SECTION}"}
    if res["limited_share"] >= CAPACITY_LIMIT_SHARE:
        return {"passed": False, "cause": "capacity",
                "reason": f"容量受限：{res['limited_slots']}/{res['total_slots']} 槽位"
                          f"（{res['limited_share'] * 100:.1f}%）被 5% ADV 截断"}
    if np.isfinite(res["annual_gross"]) and res["annual_gross"] <= 0:
        return {"passed": False, "cause": "decay",
                "reason": f"信号衰减：扣费前年化 {res['annual_gross'] * 100:.2f}% ≤ 0"}
    if np.isfinite(res["annual_gross"]) and res["annual_gross"] > 0 and res["annual_net"] <= 0:
        return {"passed": False, "cause": "cost",
                "reason": f"成本侵蚀：毛年化 {res['annual_gross'] * 100:.2f}%，"
                          f"净年化 {res['annual_net'] * 100:.2f}%"}
    if res["annual_net"] >= PASS_MIN_ANNUAL and res["max_dd_net"] >= PASS_MAX_DD:
        return {"passed": True, "cause": None,
                "reason": f"净年化 {res['annual_net'] * 100:.2f}%，"
                          f"回撤 {res['max_dd_net'] * 100:.2f}%，达门禁"}
    return {"passed": False, "cause": "decay",
            "reason": f"边际走弱：净年化 {res['annual_net'] * 100:.2f}% 未达 "
                      f"{PASS_MIN_ANNUAL * 100:.0f}% 门禁，回撤 {res['max_dd_net'] * 100:.2f}%"}


def evaluate_holdout(
    *, base: str | Path | None = None, factors: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """在密封面板上逐个评估 promoted 因子，产出台账与顶层判决（不写 sealed/）。"""
    loaded = load_panel(base=base)
    panel = loaded["panel"]
    if factors is None:
        factors = load_promoted_factors(base=base)
    start, end = HOLDOUT_INTERVAL["start"], HOLDOUT_INTERVAL["end"]

    results: list[dict[str, Any]] = []
    for item in factors:
        record: dict[str, Any] = {
            "id": item["id"],
            "name": item.get("name", ""),
            "kind": item.get("kind", ""),
            "direction": int(item.get("direction", 1)),
            "expression": item.get("expression", ""),
        }
        try:
            attached = _attach_factor(panel, record["expression"])
            sim = _run_simulation(attached, direction=record["direction"], start=start, end=end)
            record["metrics"] = sim
            record["verdict"] = _judge(sim)
        except ExpressionError as exc:
            record["metrics"] = None
            record["verdict"] = {"passed": False, "cause": "insufficient_sample",
                                 "reason": f"数据不足：表达式求值失败：{exc}"}
        except Exception as exc:  # 单因子失败不中断整批，如实标注
            record["metrics"] = None
            record["verdict"] = {"passed": False, "cause": "insufficient_sample",
                                 "reason": f"数据不足：{type(exc).__name__}: {exc}"}
        results.append(record)

    evaluable = [r for r in results if r["metrics"] is not None]
    passed = [r for r in evaluable if r["verdict"]["passed"]]

    def _median(key: str) -> float:
        vals = [r["metrics"][key] for r in evaluable if np.isfinite(r["metrics"][key])]
        return round(float(np.nanmedian(vals)), 4) if vals else float("nan")

    panel_desc = {
        "start": str(panel["date"].min().date()),
        "end": str(panel["date"].max().date()),
        "n_stocks": int(panel["code"].nunique()),
        "n_bars": int(len(panel)),
        "n_trading_days": int(panel["date"].nunique()),
        "avg_candidates": round(
            float(np.mean([r["metrics"]["avg_candidates"] for r in evaluable])), 1
        ) if evaluable else 0.0,
    }
    aggregate = {
        "n_factors": len(results),
        "n_evaluable": len(evaluable),
        "n_pass": len(passed),
        "n_fail": len(evaluable) - len(passed),
        "pass_share": round(len(passed) / len(evaluable), 4) if evaluable else float("nan"),
        "median_annual_net": _median("annual_net"),
        "median_sharpe_net": _median("sharpe_net"),
        "median_max_dd_net": _median("max_dd_net"),
    }

    if len(evaluable) < MIN_EVALUABLE_FOR_VERDICT:
        verdict = {"passed": False, "cause": "insufficient_sample",
                   "reason": f"样本不足：可评估因子 {len(evaluable)}<{MIN_EVALUABLE_FOR_VERDICT}"}
    elif aggregate["pass_share"] >= PASS_MAJORITY_SHARE:
        verdict = {"passed": True, "cause": None,
                   "reason": f"可评估因子 {len(evaluable)} 个，通过 {len(passed)} 个"
                             f"（{aggregate['pass_share'] * 100:.1f}%），达多数门禁"}
    else:
        cause_counts: dict[str, int] = {}
        for r in evaluable:
            if not r["verdict"]["passed"]:
                c = r["verdict"]["cause"]
                cause_counts[c] = cause_counts.get(c, 0) + 1
        dominant = max(cause_counts, key=cause_counts.get) if cause_counts else "decay"
        verdict = {"passed": False, "cause": dominant,
                   "reason": f"可评估因子 {len(evaluable)} 个，通过 {len(passed)} 个"
                             f"（{aggregate['pass_share'] * 100:.1f}%）；主因 {dominant}；"
                             f"净年化中位 {aggregate['median_annual_net'] * 100:.2f}%"}

    return {"panel": panel_desc, "aggregate": aggregate, "factors": results,
            "verdict": verdict, "interval_meta": loaded["meta"]}


def panel_fingerprint(base: str | Path | None = None) -> dict[str, Any]:
    """面板指纹：panel CSV 与 interval.json 的 sha256 + 计数/区间（只读 panel/）。"""
    panel_dir, _, _ = _dirs(base)
    csv_path = panel_dir / PANEL_CSV
    meta_path = panel_dir / "interval.json"

    def _sha(path: Path) -> str | None:
        return _sha256_bytes(path.read_bytes()) if path.exists() else None

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    fp: dict[str, Any] = {
        "panel_file": PANEL_CSV,
        "panel_sha256": _sha(csv_path),
        "interval_sha256": _sha(meta_path),
        "stocks": meta.get("stocks"),
        "rows": meta.get("rows"),
        "built_at": meta.get("built_at"),
    }
    if csv_path.exists():
        dates = pd.to_datetime(pd.read_csv(csv_path, usecols=["date"], encoding="utf-8")["date"])
        fp["date_min"] = str(dates.min().date())
        fp["date_max"] = str(dates.max().date())
    return fp


def build_sealed_payload(
    evaluation: dict[str, Any], *, month: str, panel_fingerprint: dict[str, Any]
) -> dict[str, Any]:
    """把评估结果组装成封存 payload；细粒度指标只落在 sealed，不进揭封报告。"""
    v = evaluation["verdict"]
    factors_out: list[dict[str, Any]] = []
    for r in evaluation["factors"]:
        m = r["metrics"] or {}
        factors_out.append({
            "id": r["id"],
            "name": r["name"],
            "kind": r["kind"],
            "direction": r["direction"],
            "expression": r["expression"],
            "n_days": m.get("n_days", 0),
            "n_rebalances": m.get("n_rebalances", 0),
            "avg_candidates": m.get("avg_candidates", 0.0),
            "annual_net": m.get("annual_net"),
            "annual_gross": m.get("annual_gross"),
            "max_dd_net": m.get("max_dd_net"),
            "sharpe_net": m.get("sharpe_net"),
            "turnover_annualized": m.get("turnover_annualized", 0.0),
            "limited_slots": m.get("limited_slots", 0),
            "total_slots": m.get("total_slots", 0),
            "limited_share": m.get("limited_share", 0.0),
            "verdict": r["verdict"]["passed"],
            "cause": r["verdict"]["cause"],
            "reason": r["verdict"]["reason"],
        })
    return {
        "month": month,
        "verdict": "pass" if v["passed"] else "fail",
        "death_cause": "" if v["passed"] else v["reason"],
        "metrics": {
            "panel": evaluation["panel"],
            "aggregate": evaluation["aggregate"],
            "factors": factors_out,
        },
        "meta": {
            "evaluated_at": _now(),
            "interval": HOLDOUT_INTERVAL,
            "panel_fingerprint": panel_fingerprint,
            "cost_assumptions": COST_ASSUMPTIONS,
            "metric_definitions": METRIC_DEFINITIONS,
            "warmup_caveat": WARMUP_CAVEAT,
        },
    }


def run_and_seal(
    *, month: str, base: str | Path | None = None, note: str = "",
    factors: list[dict[str, Any]] | None = None,
    allow_replace: bool = False, replace_reason: str = "",
) -> dict[str, Any]:
    """跑评估并封存真实结果；评估阶段只读 panel/，封存阶段才写 sealed/。"""
    evaluation = evaluate_holdout(base=base, factors=factors)
    fingerprint = panel_fingerprint(base=base)
    payload = build_sealed_payload(evaluation, month=month, panel_fingerprint=fingerprint)
    entry = seal_result(
        month, payload, note=note, kind="result", base=base,
        allow_replace=allow_replace, replace_reason=replace_reason,
    )
    return {"entry": entry, "evaluation": evaluation, "payload": payload}


# ── 封存（sealed：结果与指标，哈希 + 时间戳登记 manifest）─────────────────


# 报告作废标记：封存件被替换后，旧报告不能再被引用，但也不许被静默覆盖或删除。
RETIRED_MARK = "【封存件已替换·本报告作废】"


def _archive_existing(
    sealed_dir: Path, manifest: dict[str, Any], existing: dict[str, Any], *, reason: str
) -> Path:
    """覆盖前把旧产物字节与 sha256 归档到 sealed/archive/<时间戳>/，留痕可追溯。

    条目状态（revealed / revealed_at）一并抄进归档条目：2026-12 事故里替换占位基线时
    把旧条目的揭封状态整个抹掉，事后只能靠秒级时间戳反推（q-113）。
    """
    old_path = sealed_dir / existing["artifact"]
    if not old_path.exists():
        raise FileNotFoundError(f"待归档产物缺失：{existing['artifact']}")
    stamp = (existing.get("sealed_at") or "unknown").replace(":", "").replace("+", "-")
    archive_dir = sealed_dir / "archive" / stamp
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / existing["artifact"]
    archive_path.write_bytes(old_path.read_bytes())
    manifest.setdefault("archived_entries", []).append({
        "artifact": existing["artifact"],
        "sha256": existing["sha256"],
        "size_bytes": existing["size_bytes"],
        "sealed_at": existing.get("sealed_at"),
        "revealed": bool(existing.get("revealed")),
        "revealed_at": existing.get("revealed_at"),
        "archived_at": _now(),
        "reason": reason,
        "archived_path": str(archive_path.relative_to(sealed_dir)),
    })
    return archive_path


def _retire_existing_report(
    reports_dir: Path, *, month: str, old_entry: dict[str, Any],
    new_sha256: str, reason: str,
) -> Path | None:
    """封存件被替换时，把已公开的同月报告标作废（保留原文，不删除、不重写结论）。

    2026-12 的事故：报告 20:28 公开（24 因子），产物 23:53 被真实评估（26 因子）替换，
    报告却什么都没变，任何人引用它都是在引用错版本。所以替换前必须让旧报告自证失效：
    在标题下插入作废横幅，写明旧/新产物 sha256 与原因；重复替换只插一次。
    """
    path = reports_dir / f"holdout_{month}.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if RETIRED_MARK in text:
        return path
    banner = (
        f"> **{RETIRED_MARK}**：本报告引用的封存件 `{old_entry['artifact']}`"
        f"（sha256 `{old_entry['sha256']}`，{old_entry.get('size_bytes')} B，"
        f"封存于 {old_entry.get('sealed_at')}）已被替换为新版"
        f"（sha256 `{new_sha256}`，{_now()}，原因：{reason or '未注明'}）。"
        f"本报告结论不得再引用；新版须走正规揭封流程重新出报告。\n\n"
    )
    lines = text.splitlines(keepends=True)
    if lines and lines[0].startswith("# "):
        text = lines[0].rstrip("\n") + "\n\n" + banner + "".join(lines[1:]).lstrip("\n")
    else:
        text = banner + text
    path.write_text(text, encoding="utf-8")
    return path


def seal_result(
    month: str,
    payload: dict[str, Any],
    *,
    note: str = "",
    kind: str = "result",
    base: str | Path | None = None,
    allow_replace: bool = False,
    replace_reason: str = "",
) -> dict[str, Any]:
    """把一个 OOS 结果/指标产物写入 sealed/，登记 sha256 与时间戳。

    留痕规则：已揭封（revealed）产物不可覆盖；未揭封产物默认也不覆盖，
    仅在显式 ``allow_replace=True``（如替换占位基线）时允许，且旧产物先归档。
    替换时同步处置公开报告：同月 ``reports/holdout_<month>.md`` 存在则插作废横幅，
    不留「报告还是旧版结论、产物已经换了一版」的静默窗口（q-113 / 2026-12 事故）。
    """
    _require_reveal_access()
    _, sealed_dir, reports_dir = _dirs(base)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    artifact = f"{kind}_{month}.json"
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    sha = _sha256_bytes(body)
    ts = _now()

    manifest = load_manifest(sealed_dir)
    existing = next((e for e in manifest["entries"] if e["artifact"] == artifact), None)
    if existing is not None:
        if existing.get("revealed"):
            raise PermissionError(f"已揭封产物 {artifact} 不可覆盖；重封请新建版本化产物。")
        if not allow_replace:
            raise PermissionError(
                f"产物 {artifact} 已存在；按留痕规则不得直接覆盖"
                "（替换占位基线需显式 allow_replace=True）。"
            )
        _archive_existing(sealed_dir, manifest, existing,
                          reason=replace_reason or "替换占位基线")

    (sealed_dir / artifact).write_bytes(body)
    if existing is not None and kind == "result":
        _retire_existing_report(
            reports_dir, month=month, old_entry=existing, new_sha256=sha,
            reason=replace_reason or "替换占位基线",
        )

    entries = [e for e in manifest["entries"] if e["artifact"] != artifact]
    entry = {
        "artifact": artifact,
        "kind": kind,
        "sha256": sha,
        "size_bytes": len(body),
        "sealed_at": ts,
        "note": note,
        "source": "research.holdout.seal_result",
        "revealed": False,
    }
    entries.append(entry)
    manifest["entries"] = entries
    manifest["interval"] = HOLDOUT_INTERVAL
    manifest["updated_at"] = ts
    if not manifest.get("created_at"):
        manifest["created_at"] = ts
    _save_manifest(sealed_dir, manifest)
    return entry


# ── 揭封校验 ────────────────────────────────────────────────────────────


def verify_sealed(sealed_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """校验 manifest 哈希一致性，并检出未登记的孤儿文件。"""
    manifest = load_manifest(sealed_dir)
    problems: list[str] = []
    entries = manifest.get("entries", [])

    for entry in entries:
        path = sealed_dir / entry["artifact"]
        if not path.exists():
            problems.append(f"缺失文件 {entry['artifact']}")
            continue
        actual = _sha256_bytes(path.read_bytes())
        if actual != entry["sha256"]:
            problems.append(f"哈希不一致 {entry['artifact']}")

    registered = {e["artifact"] for e in entries}
    if sealed_dir.exists():
        for path in sealed_dir.iterdir():
            if path.is_dir():  # archive/ 归档目录不参与孤儿文件校验
                continue
            if path.name == MANIFEST_NAME:
                continue
            if path.name not in registered:
                problems.append(f"未登记文件 {path.name}")
    return entries, problems


def mark_revealed(month: str, *, base: str | Path | None = None) -> dict[str, Any]:
    """月度揭封完成后登记 revealed 标记；该产物此后不可被覆盖。"""
    _, sealed_dir, _ = _dirs(base)
    manifest = load_manifest(sealed_dir)
    artifact = f"result_{month}.json"
    entry = next((e for e in manifest["entries"] if e["artifact"] == artifact), None)
    if entry is None:
        raise FileNotFoundError(f"密封结果缺失：{artifact}")
    entry["revealed"] = True
    entry["revealed_at"] = _now()
    _save_manifest(sealed_dir, manifest)
    return entry


def plan_panel_refresh(
    *, base: str | Path | None = None, raw_repaired: bool = False
) -> dict[str, Any]:
    """比对当前面板指纹与最近封存记录，给出重建/重封触发条件与处置动作。

    触发条件：
    - ``panel_missing``：面板 CSV / interval.json 缺失或不可读；
    - ``panel_drift``：当前面板哈希与最近封存记录里登记的面板指纹不一致；
    - ``raw_repaired``：上游行情修复/补数完成（由操作者显式传入）。

    处置规则：既有 sealed 产物一律保留，不覆盖、不删除；已揭封产物不可变；
    重封前旧产物先归档到 ``sealed/archive/``，新版本以版本化产物落盘。
    """
    panel_dir, sealed_dir, _ = _dirs(base)
    current = panel_fingerprint(base=base)
    manifest = load_manifest(sealed_dir)
    entries = manifest.get("entries", [])

    last: dict[str, Any] | None = None
    for e in entries:
        if e.get("kind") == "result":
            if last is None or e.get("sealed_at", "") > last.get("sealed_at", ""):
                last = e

    last_fp: dict[str, Any] | None = None
    if last is not None:
        path = sealed_dir / last["artifact"]
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            last_fp = (data.get("meta") or {}).get("panel_fingerprint")

    panel_missing = not (panel_dir / PANEL_CSV).exists()
    panel_drift = bool(
        last_fp and last_fp.get("panel_sha256") != current.get("panel_sha256")
    )
    triggers: list[str] = []
    if panel_missing:
        triggers.append("panel_missing")
    if panel_drift:
        triggers.append("panel_drift")
    if raw_repaired:
        triggers.append("raw_repaired")

    actions = [
        "build_panel(): 从现有个股 CSV 快照重建密封面板（只读复用 loader，不改 loader）",
        "保留既有 sealed 产物：不覆盖、不删除；已揭封产物不可变",
        "重封前将旧产物字节与 sha256 归档到 sealed/archive/<时间戳>/，manifest 留痕",
        "新版本以版本化产物落 sealed/，历史条目与哈希继续可追溯",
        "区间/股票池/成本假设变更属 §1.3 请示区，agent 不得自行更改",
    ]
    return {
        "current": current,
        "last_seal": last,
        "last_panel_fingerprint": last_fp,
        "triggers": triggers,
        "actions": actions,
        "refresh_required": bool(triggers),
    }


def _render_report(
    month: str,
    verdict: str,
    death_cause: str,
    entries: list[dict[str, Any]],
    problems: list[str],
    *,
    artifact: str | None = None,
    artifact_sha256: str | None = None,
    size_bytes: int | None = None,
    evaluated_at: str | None = None,
) -> str:
    """渲染揭封报告。

    报告头必须绑定它引用的那一版封存件（artifact / sha256 / size_bytes /
    evaluated_at）：2026-12 的事故就是报告只写了秒级「揭封时间」，产物被替换后
    无人能自证报告对应哪一版（reports/holdout_manifest_gap_2026.md）。
    """
    lines = [
        f"# Holdout 揭封报告 {month}",
        "",
        f"- 揭封时间：{_now()}",
        f"- 密封区间：{HOLDOUT_INTERVAL['start']} ~ {HOLDOUT_INTERVAL['end']}",
        f"- 区间标注：{HOLDOUT_INTERVAL['label']}",
    ]
    if artifact:
        lines += [
            f"- 产物文件：sealed/{artifact}",
            f"- artifact_sha256：{artifact_sha256 or '未登记'}",
            f"- size_bytes：{size_bytes if size_bytes is not None else '未登记'}",
            f"- evaluated_at：{evaluated_at or '未记录（payload 无 meta.evaluated_at）'}",
        ]
    else:
        lines.append("- 产物：未找到对应封存件（无法绑定哈希）")
    lines += [
        f"- 结论：{verdict}",
        f"- 死因：{death_cause}",
        f"- 密封完整性：登记 {len(entries)} 个产物；问题 {len(problems)} 项"
        + (f"（{'；'.join(problems)}）" if problems else ""),
        "",
        "> 按 AUTONOMY §7，本报告只给出通过/不通过与死因，"
        "不披露可被反向优化的细粒度分数。",
        "",
    ]
    return "\n".join(lines)


def reveal(month: str, *, base: str | Path | None = None) -> dict[str, Any]:
    """月度揭封入口：校验密封完整性 → 取结论与死因 → 写 reports/holdout_<month>.md。

    揭封一旦出了报告，就必须在 manifest 上落 ``revealed``：2026-12 事故里报告
    已经公开、manifest 却仍是 revealed=false，闸门拒绝读取，而报告躺了两天没人发现。
    所以这里不再静默跳过——有产物就强制 mark_revealed，失败直接抛错（见
    ``test_reveal_mark_failure_is_not_silent``）。
    """
    os.environ.setdefault(REVEAL_ENV, "1")  # 本进程即月度揭封任务
    _, sealed_dir, reports_dir = _dirs(base)
    entries, problems = verify_sealed(sealed_dir)

    artifact = f"result_{month}.json"
    target = next((e for e in entries if e["artifact"] == artifact), None)
    verdict = "不通过"
    death_cause: str
    evaluated_at: str | None = None

    if target is None:
        death_cause = f"密封结果缺失：sealed/{artifact} 未登记或不存在"
    else:
        data = json.loads((sealed_dir / artifact).read_text(encoding="utf-8"))
        verdict = "通过" if data.get("verdict") == "pass" else "不通过"
        death_cause = str(data.get("death_cause") or "未记录死因")
        evaluated_at = (data.get("meta") or {}).get("evaluated_at")

    if problems:
        verdict = "不通过"
        prefix = "密封完整性校验失败：" + "；".join(problems)
        death_cause = f"{prefix}；原死因：{death_cause}" if death_cause else prefix

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"holdout_{month}.md"
    report_path.write_text(
        _render_report(
            month, verdict, death_cause, entries, problems,
            artifact=artifact if target is not None else None,
            artifact_sha256=(target or {}).get("sha256"),
            size_bytes=(target or {}).get("size_bytes"),
            evaluated_at=evaluated_at,
        ),
        encoding="utf-8",
    )
    revealed_entry: dict[str, Any] | None = None
    if target is not None:
        # 有产物就标记；mark_revealed 找不到条目会抛 FileNotFoundError，不吞。
        revealed_entry = mark_revealed(month, base=base)
    return {
        "month": month,
        "verdict": verdict,
        "death_cause": death_cause,
        "report": str(report_path),
        "problems": problems,
        "artifact": artifact if target is not None else None,
        "artifact_sha256": (target or {}).get("sha256"),
        "size_bytes": (target or {}).get("size_bytes"),
        "evaluated_at": evaluated_at,
        "revealed": revealed_entry is not None,
        "revealed_at": (revealed_entry or {}).get("revealed_at"),
    }


# ── 密封性静态扫描（供测试调用）───────────────────────────────────────────


def training_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirname in TRAINING_SCAN_DIRS:
        sd = root / dirname
        if not sd.exists():
            continue
        files.extend(
            p for p in sd.rglob("*.py")
            if "__pycache__" not in p.parts
        )
    return files


def scan_sealed_references(root: Path) -> list[str]:
    """扫描训练/调参源码是否引用 sealed 路径或导入本模块。"""
    hits: list[str] = []
    for path in training_source_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = str(path.relative_to(root))
        for marker in SEALED_MARKERS:
            if marker in text:
                hits.append(f"{rel}: 引用密封路径标记 {marker}")
        if "research.holdout" in text or "from research import holdout" in text:
            hits.append(f"{rel}: 导入 research.holdout")
    return hits


# ── CLI ─────────────────────────────────────────────────────────────────


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="密封留出集（sealed holdout）")
    parser.add_argument("--reveal", action="store_true", help="月度揭封")
    parser.add_argument("--build-panel", action="store_true", help="快照密封区间面板")
    parser.add_argument("--seal", action="store_true", help="封存一个结果产物")
    parser.add_argument("--evaluate", action="store_true",
                        help="在密封面板上跑 OOS 评估（只读 panel/，不落 sealed/）")
    parser.add_argument("--refresh-plan", action="store_true",
                        help="面板刷新/重封计划（需 HOLDOUT_REVEAL=1 读 manifest 元信息）")
    parser.add_argument("--month", default="", help="揭封/封存月份 YYYY-MM")
    parser.add_argument("--note", default="", help="封存备注")
    parser.add_argument("--kind", default="result")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.reveal:
        if not args.month:
            raise SystemExit("--reveal 需要 --month YYYY-MM")
        out = reveal(args.month)
        print(f"[holdout] {out['verdict']}｜{out['death_cause']}")
        print(f"[holdout] 报告：{out['report']}")
        return 0

    if args.build_panel:
        info = build_panel()
        print(f"[holdout] 面板：{info['stocks']} 票 / {info['rows']} 行 -> {info['panel_file']}")
        return 0

    if args.evaluate:
        ev = evaluate_holdout()
        p, a, v = ev["panel"], ev["aggregate"], ev["verdict"]
        print(f"[holdout] 面板 {p['start']}~{p['end']}｜{p['n_stocks']} 票 / "
              f"{p['n_bars']} 行 / {p['n_trading_days']} 天")
        print(f"[holdout] 因子 {a['n_factors']}｜可评估 {a['n_evaluable']}｜"
              f"通过 {a['n_pass']}｜净年化中位 {a['median_annual_net']}")
        print(f"[holdout] 顶层判决：{'通过' if v['passed'] else '不通过'}｜{v['reason']}")
        return 0

    if args.refresh_plan:
        plan = plan_panel_refresh()
        print(f"[holdout] 触发条件：{', '.join(plan['triggers']) or '无'}")
        for action in plan["actions"]:
            print(f"[holdout] - {action}")
        return 0

    if args.seal:
        if not args.month:
            raise SystemExit("--seal 需要 --month YYYY-MM")
        raise SystemExit("--seal 请在代码/测试中调用 seal_result()，避免 CLI 直接落指标")

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
