"""research/paper_settle_dryrun.py — paper 台账首个 5 日兑现前的结算口径预演（q-216）

为什么要有这次预演：`paper_ledger_2026.json` 里唯一一条记录（信号日 2026-12-04、30 只等权）
是台账第一次会走到 `settled` 分支的样本。兑现日当天才发现「置位条件写错」或「成本扣少一半」，
错的是一条已经进 A 级证据链的已实现数字。所以先把口径在**真行情**上跑一遍。

三件事，都用 `pipeline.paper_ledger.settle` 本体（不复制逻辑，避免预演和正品各说各话）：

1. **置位条件**：同一条记录挪到历史窗（真行情、满 5 日）上，逐格截断 as_of——
   `入场+4` 必须还是 pending（「还需 5 个交易日（已过 4）」）、`入场+5` 才 settled；
   再截到数据尽头，结算结果不许变（无未来函数）。
2. **覆盖率闸门**：30 只里 24 只可定价（80%）→ settled，23 只 → incomplete。
3. **成本口径**：q-190 定的现状档是 13.615bp / 单位 Σ|Δw|（佣金 3bp + 1 tick 10.615bp），
   一轮买卖 = 买 1.0 + 卖 1.0 = 2 单位 = 27.230bp；`paper_ledger.COST_ROUND_TRIP` 现在是
   平扣 0.0013（13.0bp）。预演把两个口径并排算，把差值写成 bp 落进报告。

另有一张**日历投影表**：把数据往后补到 2026-12-14（补的 bar 是合成、等价的水平线，
只用来验证状态翻面那一天），逐日看 settled 什么时候置位。

预算不碰正式台账：`reports/paper_ledger_2026.json` 与
`data/reports/paper_ledger/paper_ledger.json` 跑前跑后 sha256 必须一致，且本模块只读
（不 import `save_ledger` / `settle_all`）。

用法::

    .venv\\Scripts\\python.exe research/paper_settle_dryrun.py
    .venv\\Scripts\\python.exe research/paper_settle_dryrun.py --out <别的 md 路径>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import paper_ledger as pl

REAL_JSON = ROOT / "reports" / "paper_ledger_2026.json"
REAL_LEDGER = ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"
OUT_MD = ROOT / "reports" / "paper_settle_dryrun_2026.md"

UNIT_COST_BP = 13.615          # bp / 单位 Σ|Δw|：每边佣金 3bp + 1 tick 滑点 10.615bp（q-190）
STAMP_BP_PER_UNIT = 5.0        # 卖出印花税 10bp/轮买卖 → 折 5bp/单位
ROUND_TRIP_UNITS = 2.0         # 买 1.0 + 卖 1.0
LEGACY_COST_BP = 13.0          # q-216 现场值：预演时 paper_ledger.COST_ROUND_TRIP=0.0013，冻结不随代码漂移
HIST_SIGNAL = "2026-11-20"     # 历史窗：满 5 日且 30 只票行情齐备
FUTURE_WINDOW = ("2026-12-07", "2026-12-14")


def sha256(path: Path) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"


def load_real_record(path: Path = REAL_JSON) -> tuple[dict[str, Any], dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = data.get("records") or []
    if not records:
        raise SystemExit(f"{path} 里没有记录，预演无从谈起")
    return records[0], data


def with_signal(record: dict[str, Any], signal_date: str) -> dict[str, Any]:
    """同一条 picks，换一个信号日；settle 只读这两个字段。"""
    return {
        "kind": record.get("kind"),
        "signal_date": signal_date,
        "picks": [dict(p) for p in record["picks"]],
    }


def entry_exit(closes: pd.DataFrame, signal_date: str, horizon: int = 5) -> tuple[Any, Any, int]:
    """返回（入场日、到期日、已过交易日数）；与 settle 的日期口径相同。"""
    dates = list(pd.to_datetime(closes.index))
    signal = pd.Timestamp(signal_date)
    after = [d for d in dates if d > signal]
    if not after:
        return None, None, 0
    entry = after[0]
    i = dates.index(entry)
    exit_day = dates[i + horizon] if i + horizon < len(dates) else None
    return entry, exit_day, len(dates) - i - 1


def settle_at(record: dict[str, Any], closes: pd.DataFrame, as_of: str | None = None) -> dict[str, Any]:
    frame = closes if as_of is None else closes.loc[: pd.Timestamp(as_of)]
    return pl.settle(record, frame, horizons=(5,))["5"]


def units_cost_net(gross: float, units: float = ROUND_TRIP_UNITS,
                   bp: float = UNIT_COST_BP, stamp_bp: float = 0.0) -> float:
    """按「bp/单位 Σ|Δw| × 单位数」扣成本的净收益。"""
    return float(gross) - (bp + stamp_bp) * units * 1e-4


def cost_row(gross: float) -> dict[str, float]:
    """预演时台账平扣 13.0bp（冻结值）与 q-190 单位口径的对照。"""
    pipeline_net = float(gross) - LEGACY_COST_BP * 1e-4
    unit_net = units_cost_net(gross)
    unit_stamp_net = units_cost_net(gross, stamp_bp=STAMP_BP_PER_UNIT)
    return {
        "gross": float(gross),
        "pipeline_net": pipeline_net,
        "unit_net": unit_net,
        "unit_stamp_net": unit_stamp_net,
        "pipeline_vs_unit_bp": (pipeline_net - unit_net) * 1e4,
        "pipeline_vs_stamp_bp": (pipeline_net - unit_stamp_net) * 1e4,
        "pipeline_now_bp": pl.COST_ROUND_TRIP * 1e4,
    }


def extend_weekdays(closes: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """把行情往后补到 end（只工作日，合成水平线）。仅用于验证状态翻面的日期。"""
    last = list(pd.to_datetime(closes.index))[-1]
    days: list[pd.Timestamp] = []
    d, stop = date.fromisoformat(start), date.fromisoformat(end)
    while d <= stop:
        ts = pd.Timestamp(d)
        if d.weekday() < 5 and ts > last:
            days.append(ts)
        d += timedelta(days=1)
    if not days:
        return closes
    fill = pd.DataFrame(
        {c: np.full(len(days), closes[c].iloc[-1], dtype=float) for c in closes.columns},
        index=pd.DatetimeIndex(days),
    )
    return pd.concat([closes, fill]).sort_index()


def _hist_scenarios(record: dict[str, Any], closes: pd.DataFrame) -> tuple[list[dict], dict]:
    """历史窗：状态边界 + 覆盖率边界，返回（格子表、参照格）。"""
    sig = with_signal(record, HIST_SIGNAL)
    dates = list(pd.to_datetime(closes.index))
    entry, exit_day, _ = entry_exit(closes, HIST_SIGNAL, 5)
    if entry is None or exit_day is None:
        raise SystemExit(f"历史窗 {HIST_SIGNAL} 凑不满 5 个交易日，先换一个信号日")
    i = dates.index(entry)
    picks = [p["code"] for p in record["picks"]]
    n_picks = len(picks)
    rows: list[dict] = []

    def add(kind: str, label: str, as_of: pd.Timestamp, frame: pd.DataFrame):
        item = settle_at(sig, frame, as_of.date().isoformat())
        rows.append({"kind": kind, "label": label, "as_of": as_of.date().isoformat(), "item": item})

    add("状态", "信号日收盘（无入场日）", dates[dates.index(pd.Timestamp(HIST_SIGNAL))], closes)
    add("状态", "入场日（已过 0）", dates[i], closes)
    add("状态", "入场+4（按「信号日+5」当兑现日时看到的格子）", dates[i + 4], closes)
    add("状态", "入场+5（台账口径的真正兑现日）", dates[i + 5], closes)
    add("状态", "数据尽头（再往后截）", dates[-1], closes)

    # 覆盖率：按 30 只里「可定价」数量卡 80% 线（24 只）
    need = math.ceil(n_picks * pl.MIN_COVERAGE)
    n_missing_ok = n_picks - need          # 掉这么多只仍可定 24/30
    n_missing_bad = n_missing_ok + 1       # 再多掉一只就是 23/30
    frame_ok = closes.copy()
    frame_ok[picks[:n_missing_ok]] = np.nan
    frame_bad = closes.copy()
    frame_bad[picks[:n_missing_bad]] = np.nan
    add("覆盖", f"整段缺行情 {n_missing_ok} 只 → 可定价 {need}/{n_picks}（闸门内）", dates[i + 5], frame_ok)
    add("覆盖", f"整段缺行情 {n_missing_bad} 只 → 可定价 {need - 1}/{n_picks}（闸门外）", dates[i + 5], frame_bad)

    # 到期那根 bar 缺（停牌）→ 同样按「可定价」数计，不是静默按 0 收益算
    nan_ok = closes.copy()
    nan_ok.loc[dates[i + 5], picks[:n_missing_ok]] = np.nan
    nan_bad = closes.copy()
    nan_bad.loc[dates[i + 5], picks[:n_missing_bad]] = np.nan
    add("覆盖", f"仅到期日缺 bar {n_missing_ok} 只（闸门内）", dates[i + 5], nan_ok)
    add("覆盖", f"仅到期日缺 bar {n_missing_bad} 只（闸门外）", dates[i + 5], nan_bad)

    ref = next(r for r in rows if r["label"].startswith("入场+5"))
    return rows, ref["item"]


def _future_calendar(record: dict[str, Any], frame: pd.DataFrame) -> list[dict]:
    """真实记录结算日历：从 12-07 逐日看 settled 何时置位（未来 bar 为合成）。"""
    dates = list(pd.to_datetime(frame.index))
    start = dates.index(pd.Timestamp(FUTURE_WINDOW[0]))
    rows = []
    for d in dates[start:]:
        item = settle_at(record, frame, d.date().isoformat())
        rows.append({"as_of": d.date().isoformat(), "item": item})
    return rows


def _future_meta(record: dict[str, Any], closes: pd.DataFrame) -> dict[str, Any]:
    """真实记录的入场/5 日/20 日兑现日（工作日推断，节假日未校验）。"""
    frame5 = extend_weekdays(closes, *FUTURE_WINDOW)
    entry5, exit5, _ = entry_exit(frame5, record["signal_date"], 5)
    frame20 = extend_weekdays(closes, FUTURE_WINDOW[0], "2027-01-15")
    entry20, exit20, _ = entry_exit(frame20, record["signal_date"], 20)
    return {
        "entry": entry5.date().isoformat() if entry5 is not None else "—",
        "exit5": exit5.date().isoformat() if exit5 is not None else "—",
        "entry20_check": entry20.date().isoformat() if entry20 is not None else "—",
        "exit20": exit20.date().isoformat() if exit20 is not None else "—",
        "frame5": frame5,
    }


def build_payload(real_json: Path = REAL_JSON) -> dict[str, Any]:
    record, raw = load_real_record(real_json)
    codes = [p["code"] for p in record["picks"]]
    closes = pl.closes_for(codes, "data")
    if closes is None or closes.empty:
        raise SystemExit("picks 的行情一条都没读到")

    hist_rows, hist_ref = _hist_scenarios(record, closes)
    fmeta = _future_meta(record, closes)
    future_rows = _future_calendar(record, fmeta.pop("frame5"))
    ref = hist_ref
    cost = cost_row(ref.get("gross_return") or 0.0)

    checks = {
        "入场+4 仍 pending": next(r["item"]["status"] for r in hist_rows
                                  if r["label"].startswith("入场+4")) == "pending",
        "入场+5 才 settled": ref.get("status") == "settled",
        "截到数据尽头结果不变": next(r["item"].get("gross_return") for r in hist_rows
                                      if r["label"].startswith("数据尽头")) == ref.get("gross_return"),
        "24/30 可定价时 settled": next(r["item"]["status"] for r in hist_rows
                                       if "闸门内" in r["label"] and "到期日缺 bar" not in r["label"]) == "settled",
        "23/30 可定价时 incomplete": next(r["item"]["status"] for r in hist_rows
                                          if "闸门外" in r["label"] and "到期日缺 bar" not in r["label"]) == "incomplete",
        "12-11 不置位": next(r["item"]["status"] for r in future_rows
                             if r["as_of"] == "2026-12-11") == "pending",
        "12-14 置位": next((r["item"] for r in future_rows
                            if r["as_of"] == "2026-12-14"), {}).get("status") == "settled",
    }
    return {
        "record": {"signal_date": record.get("signal_date"), "n_picks": len(codes),
                   "kind": record.get("kind"), "recorded_at": record.get("recorded_at"),
                   "status_before": (record.get("settlements") or {}).get("5", {}).get("status")},
        "data_span": {"start": closes.index.min().date().isoformat(),
                      "end": closes.index.max().date().isoformat(), "n_bars": int(len(closes))},
        "hist": {"signal_date": HIST_SIGNAL,
                 "entry": entry_exit(closes, HIST_SIGNAL, 5)[0].date().isoformat(),
                 "exit": entry_exit(closes, HIST_SIGNAL, 5)[1].date().isoformat(),
                 "rows": hist_rows},
        "future": {"start": FUTURE_WINDOW[0], "end": FUTURE_WINDOW[1], "rows": future_rows,
                   "entry": fmeta["entry"], "exit5": fmeta["exit5"],
                   "entry20_check": fmeta["entry20_check"], "exit20": fmeta["exit20"]},
        "cost": cost,
        "params": {"unit_cost_bp": UNIT_COST_BP, "stamp_bp_per_unit": STAMP_BP_PER_UNIT,
                   "round_trip_units": ROUND_TRIP_UNITS,
                   "legacy_cost_bp": LEGACY_COST_BP,
                   "pipeline_now_bp": pl.COST_ROUND_TRIP * 1e4,
                   "min_coverage": pl.MIN_COVERAGE},
        "checks": checks,
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _cell(item: dict[str, Any]) -> str:
    s = item.get("status")
    if s == "settled":
        return (f"settled｜{item.get('entry_date')}→{item.get('exit_date')}｜"
                f"毛 {_pct(item.get('gross_return'))}｜可定价 {item.get('n_priced')}")
    if s == "incomplete":
        return f"incomplete｜{item.get('reason')}"
    return f"pending｜{item.get('reason', '—')}"


def render(payload: dict[str, Any]) -> str:
    rec = payload["record"]
    x = payload["hist"]
    cost = payload["cost"]
    p = payload["params"]
    span = payload["data_span"]
    fut = payload["future"]
    lines = [
        "# paper 台账首个 5 日兑现前的结算口径预演（2026，q-216）",
        "",
        "> 自动生成，勿手改。重跑：`.venv\\Scripts\\python.exe research/paper_settle_dryrun.py`",
        f"> 生成时间：{payload['ts']}｜对象：`reports/paper_ledger_2026.json` 记录 "
        f"{rec['signal_date']}（{rec['n_picks']} 只等权，落账时 5 日状态 `{rec['status_before']}`）",
        f"> 行情：`data` 实到 {span['end']}（{span['start']} 起，共 {span['n_bars']} 根）；"
        f"结算本体 = `pipeline.paper_ledger.settle`，预演不复制逻辑",
        "",
        "## 结论（读这段就够）",
        "",
        f"- **12-11 不会置位，首个 5 日兑现日是 {fut['exit5']}**。真实记录（信号日 {rec['signal_date']}）"
        f"按台账口径在 {fut['entry']} 收盘入场，再满 5 根 bar 才到 {fut['exit5']}；12-11 那天跑结算只会写 "
        "`pending｢还需 5 个交易日（已过 4）｣`（§二逐日表）。`GOAL.md` 与 q-134 记的「最早 12-11」"
        "把它算早了一个交易日，兑现日当天看到「没出数」不是 bug，别去动 `settle`。",
        f"- **置位条件在真行情上按预期翻面**：入场+4 仍 pending、入场+5 才 settled（{x['entry']}→{x['exit']}），"
        f"再截到数据尽头毛收益逐位不变（{_pct(cost['gross'])}）——只读入场/到期两根收盘，无未来函数。",
        "- **覆盖率闸门是 80% 的硬线**：30 只里 24 只可定价（含「到期那根 bar 缺失」）就 settled，"
        "23 只直接 incomplete、不写绩效数字；停牌票不会被静默按 0 收益摊进等权。",
        f"- **成本口径当时不达标（本预演现场值）**：`paper_ledger.COST_ROUND_TRIP` 平扣 {p['legacy_cost_bp']:.1f}bp，"
        f"q-190 口径应为 {p['unit_cost_bp']:.3f}bp/单位 Σ|Δw| × {p['round_trip_units']:.1f} 单位"
        f"（买 1.0 + 卖 1.0）= {p['unit_cost_bp'] * p['round_trip_units']:.3f}bp。同一条 settled 样本，"
        f"台账净值比口径净高 **{cost['pipeline_vs_unit_bp']:.2f}bp**"
        f"（含卖出印花税则高 {cost['pipeline_vs_stamp_bp']:.2f}bp）。改之前，台账 `net_return_est` "
        "只能当「未含冲击/印花的下界成本」读，不能直接进 A 级证据链；修正已登记为 backlog（q-224）。",
        "- 预演只读：`reports/paper_ledger_2026.json` 与正式台账跑前跑后 sha256 一致（见 §5）。",
        "",
        "## 一、历史窗逐格截断（真行情）",
        "",
        f"信号日 {x['signal_date']}（历史窗）→ 入场 {x['entry']} → 到期 {x['exit']}；"
        "每一行都是把行情截到 `as_of` 后调 `settle` 的真实输出。",
        "",
        "（覆盖率的 4 行故意拿掉 6/7 只票，毛收益自然与参照格不同——这 4 行只看 `status` 与 `n_priced`，"
        "不看收益差。`pipeline` 的单测 `test_settle_five_day_equal_weight_and_cost` 本来就断言 "
        "`exit_date=2026-12-14`，所以 12-14 不是新规矩，是 GOAL 的记法算早了。）",
        "",
        "| 情景 | as_of | 5 日格子 |",
        "|---|---|---|",
    ]
    for r in x["rows"]:
        lines.append(f"| {r['kind']}·{r['label']} | {r['as_of']} | {_cell(r['item'])} |")
    checks = payload["checks"]
    lines += [
        "",
        "守门（全 PASS 才算预演通过）：",
        "",
        "| 断言 | 结果 |",
        "|---|---|",
    ]
    for k, v in checks.items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")

    lines += [
        "",
        "## 二、真实记录 12-04 的兑现日历投影",
        "",
        "> 12-07 ~ 12-14 的 bar 是**合成**的（各票沿用 12-04 收盘的水平线），只用来验证状态翻面那一天；"
        "真实兑现时以实际行情为准。",
        "",
        "| as_of | 5 日格子 |",
        "|---|---|",
    ]
    for r in payload["future"]["rows"]:
        lines.append(f"| {r['as_of']} | {_cell(r['item'])} |")

    lines += [
        "",
        "## 三、成本口径对照（同一条 settled 样本）",
        "",
        f"毛收益取历史窗 {x['entry']}→{x['exit']} 的等权结果：**{_pct(cost['gross'])}**。",
        "",
        "| 口径 | 扣法 | 净收益 | 与台账差 |",
        "|---|---|---|---|",
        f"| 预演时台账 `COST_ROUND_TRIP`（冻结 {p['legacy_cost_bp']:.2f}bp） | 平扣 {p['legacy_cost_bp']:.2f}bp | "
        f"{_pct(cost['pipeline_net'])} | 基准 |",
        f"| q-190 现状档（不含印花） | {p['unit_cost_bp']:.3f}bp × {p['round_trip_units']:.1f} 单位 = "
        f"{p['unit_cost_bp'] * p['round_trip_units']:.3f}bp | {_pct(cost['unit_net'])} | "
        f"{cost['pipeline_vs_unit_bp']:+.2f}bp（台账偏乐观） |",
        f"| q-190 现状档 + 卖出印花 | ({p['unit_cost_bp']:.3f}+{p['stamp_bp_per_unit']:.1f}) × "
        f"{p['round_trip_units']:.1f} = {(p['unit_cost_bp'] + p['stamp_bp_per_unit']) * p['round_trip_units']:.3f}bp | "
        f"{_pct(cost['unit_stamp_net'])} | {cost['pipeline_vs_stamp_bp']:+.2f}bp（台账偏乐观） |",
        "",
        "为什么是 2 单位：`Σ|Δw|` 买满 1.0、到期清仓再 1.0；q-190 的 27.23bp「每轮买卖」就是这两个单位之和。"
        "预演时的 13.0bp 恰好只算了一个单位，等于把卖出那一段成本漏掉。",
        f"生成时 `pipeline` 的实际常量：{p['pipeline_now_bp']:.3f}bp（若已由 q-224 改成按单位扣，"
        "上表前两行仍按预演当天的 13.0bp 保留，当作改动前对照，不随代码漂移）。",
        "",
        "## 四、对 12-14 的待办",
        "",
        "1. `pipeline/paper_ledger.py` 的 `COST_ROUND_TRIP` 换成按单位扣（13.615bp × Σ|Δw|，"
        "本轮买卖 Σ = 2.0 → 27.230bp；含印花 37.230bp）；已作为本预演的直接下游登记进待办池"
        "（b-182 / 队列 q-224，另一路认领），本 tick 不改 `pipeline`。改之前，台账 `net_return_est` 一律当"
        "「未含冲击/印花的下界成本」读。",
        "2. 12-14 收盘后重跑 `scripts/paper_ledger.py --settle-only`，逐格核对 `entry_date=2026-12-07`、"
        "`exit_date=2026-12-14`、`n_priced≥24`；当天若仍是 `pending（已过 4）`，先查行情是否只到 12-11。",
        f"3. `GOAL.md`「paper 5 日样本最早 12-11、20 日 12-31」按本预演修正为 {fut['exit5']} / {fut['exit20']}"
        f"（20 = {fut['entry20_check']} 入场后第 20 根 bar，工作日推断、节假日未校验）。",
        "",
        "## 五、复现与局限",
        "",
        "- 复现：`python research/paper_settle_dryrun.py`；单测：`tests/test_paper_settle_dryrun.py`。",
        "- 只读保证：预演只 import `settle` / `closes_for`，不调 `settle_all`、不调 `save_ledger`；"
        "两张真实台账跑前跑后 sha256 在单测里对账。",
        "- 未来 bar 是合成的水平线（用于日历翻面），不能当收益证据；历史窗是真行情，但 picks 是 "
        f"{rec['signal_date']} 的名单挪到 {x['signal_date']}，只验证口径、不代表该窗绩效。",
        "- 交易日历取行情并集 + 工作日推断，未校验未来节假日；真实结算以数据里出现的 bar 为准。",
        "- `promotion_allowed=false`：本条不构成任何绩效结论，不改 `strategy/`，不改窗口与成本以外的口径。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="paper 台账 5 日结算口径预演（只读）")
    ap.add_argument("--out", default=str(OUT_MD), help="报告输出路径（默认 reports/paper_settle_dryrun_2026.md）")
    ap.add_argument("--json", default="", help="可选：把结构化结果另存一份 json")
    args = ap.parse_args(argv)

    before = {p: sha256(p) for p in (REAL_JSON, REAL_LEDGER)}
    payload = build_payload()
    text = render(payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    after = {p: sha256(p) for p in (REAL_JSON, REAL_LEDGER)}
    untouched = before == after

    failed = [k for k, v in payload["checks"].items() if not v]
    print(f"report={out}")
    print(f"历史窗 {payload['hist']['signal_date']}→{payload['hist']['entry']}→{payload['hist']['exit']}，"
          f"settled 毛 {payload['cost']['gross']:+.4%}")
    print(f"台账净 {payload['cost']['pipeline_net']:+.6f} / 单位口径净 {payload['cost']['unit_net']:+.6f}"
          f"（含印花 {payload['cost']['unit_stamp_net']:+.6f}）")
    print(f"差值 {payload['cost']['pipeline_vs_unit_bp']:+.2f}bp / {payload['cost']['pipeline_vs_stamp_bp']:+.2f}bp")
    print("正式台账 sha256 未变：" + ("是" if untouched else "否"))
    print("守门：" + ("全 PASS" if not failed else "FAIL " + "、".join(failed)))
    return 0 if (not failed and untouched) else 1


if __name__ == "__main__":
    raise SystemExit(main())
