"""ops/settle_precheck.py — paper 台账结算前的逐票「可结算/缺件」预检（q-752）

为什么单独一个预检：12-14 收盘后 `scripts/paper_ledger.py --settle-only` 才会置位。那之前
没人逐只看「入场日/到期日这两根 bar 到底有没有」——真到兑现日才发现某只停牌缺 bar、
某只日线文件不在，`settle` 只会写一句 `incomplete`，白丢一个样本。这个预检在结算前
把每只持仓的判定、缺的是哪一天、缺件有几只，一条命令列清。

口径（不复制判定，直接对齐 `pipeline.paper_ledger`）：
- 入场 = 信号日之后第一根 bar；到期 = 入场后第 h 根 bar（h=5/20，`settle` 同口径）
- 可定价 = 该票在**入场日**和**到期日**都有 >0 收盘（停牌票不会被静默按 0 收益摊进等权）
- 闸门 = 可定价 ≥ 80%（`pl.MIN_COVERAGE`，30 只 → 24 只），低于即判「缺件」
- 交易日历 = picks 行情并集；工作日投影只用来标「日历错位」（节假日 / 行情滞后）

逐票判定只有五种，别混：
    可结算        两根 bar 都在、收盘 >0
    缺入场 bar    入场日停牌/缺数据（到期日有）
    缺到期 bar    到期日停牌/缺 bar（入场日有）——这是最常见的缺件
    缺入场+到期 bar 两端都缺，但区间中间有 bar
    整段无 bar    区间内一根都没有（长期停牌或日线文件截断）
    缺日线         `data` 里根本没有该票文件（与「有文件但缺 bar」分开报）

用法::

    python ops/settle_precheck.py                          # 按行情能给到的最新一日判定
    python ops/settle_precheck.py --asof 2026-12-14        # 结算日当天口径
    python ops/settle_precheck.py --strict                 # 有未到期/缺件则 rc=1（到点告警用）
    python ops/settle_precheck.py --rehearse --md reports/settle_precheck_dryrun.md

`--extend-to` 会把行情按工作日补成水平线（只在内存里，供日期口径预演，不当收益证据）；
`--asof` 之后行情被截断，两者都只读 `data/`，不写任何台账。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
_script_dir = Path(__file__).resolve().parent
# 以脚本方式运行时 sys.path[0] 是 ops/ 本身，`import queue` 会被 ops/queue.py 顶掉；
# 先把 ops/ 从搜索路径里摘掉，再导入项目包（同 ops/check_ledger.py）。
sys.path[:] = [p for p in sys.path
               if not (p and os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(_script_dir)))]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 注意顺序：numpy/pandas 必须在摘掉 ops/ **之后** 再导。pandas 内部会触发 `import queue`，
# 此时若 ops/ 还在 sys.path 里，`sys.modules['queue']` 就被 ops/queue.py 占了，
# 之后 pipeline.stages 的 multiprocessing 再来 `from queue import Empty` 就 ImportError。
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import paper_ledger as pl  # noqa: E402 — 闸门/入场规则唯一来源

DEFAULT_LEDGER = ROOT / "reports" / "paper_ledger_2026.json"
DEFAULT_MD = ROOT / "reports" / "settle_precheck_dryrun.md"
DEFAULT_HORIZONS = (5, 20)

OK = "可结算"
NO_SERIES = "缺日线"
NO_ENTRY_BAR = "缺入场 bar"
NO_EXIT_BAR = "缺到期 bar"
NO_BARS = "缺入场+到期 bar"
NO_SEGMENT = "整段无 bar"


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _plural(code_verdicts: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in code_verdicts:
        out[v["verdict"]] = out.get(v["verdict"], 0) + 1
    return out


def _weekday_forward(d: date, n: int) -> date:
    """d 之后第 n 个工作日（忽略法定节假日；只用于「日历错位」提示）。"""
    cur, left = d, max(0, int(n))
    while left > 0:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            left -= 1
    return cur


def load_records(path: str | Path = DEFAULT_LEDGER) -> list[dict[str, Any]]:
    """只读台账；文件缺失抛 FileNotFoundError（调用方转 rc=2），空 records 返回 []。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"台账不存在：{p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("records") or []


def build_closes(codes: list[str], data_dir: str | Path = "data",
                 asof: str | None = None, extend_to: str | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """读 picks 收盘价；可选按 asof 截断、按 extend_to 补工作日水平线（合成，仅内存）。"""
    closes = pl.closes_for(codes, data_dir)
    if closes is None:
        closes = pd.DataFrame()
    info: dict[str, Any] = {"asof": asof, "extend_to": extend_to, "added": [], "synthetic": False}
    if closes.empty:
        return closes, info
    if asof:
        closes = closes.loc[: pd.Timestamp(asof)]
    if extend_to:
        last = closes.index.max()
        days = list(pd.bdate_range(last + pd.Timedelta(days=1), pd.Timestamp(extend_to)))
        if days:
            fill = pd.DataFrame({c: np.full(len(days), float(closes[c].iloc[-1]), dtype=float)
                                 for c in closes.columns}, index=pd.DatetimeIndex(days))
            closes = pd.concat([closes, fill]).sort_index()
            info["added"] = [d.date().isoformat() for d in days]
            info["synthetic"] = True
    return closes, info


def pick_verdict(closes: pd.DataFrame, pick: dict[str, Any],
                 entry: pd.Timestamp, exit_day: pd.Timestamp) -> dict[str, Any]:
    """单只票的两根 bar 检查；`last_bar` 给出到期日之前最后一根，便于分诊停牌还是缺文件。"""
    code = str(pick.get("code"))
    row: dict[str, Any] = {"code": code, "name": pick.get("name") or "", "verdict": OK}
    if code not in closes.columns:
        return {**row, "verdict": NO_SERIES, "detail": "data 里没有该票日线"}
    col = closes[code]
    a, b = col.get(entry), col.get(exit_day)
    ok_a = a is not None and np.isfinite(a) and a > 0
    ok_b = b is not None and np.isfinite(b) and b > 0
    seg = col.loc[(col.index >= entry) & (col.index <= exit_day)]
    last = seg.index.max().date().isoformat() if len(seg) else None
    if ok_a and ok_b:
        return {**row, "verdict": OK, "entry_close": round(float(a), 4),
                "exit_close": round(float(b), 4), "ret": round(float(b) / float(a) - 1.0, 6),
                "last_bar": last}
    if not ok_a and ok_b:
        return {**row, "verdict": NO_ENTRY_BAR,
                "detail": f"入场日 {entry.date()} 无 bar（最后一根 {last or '无'}）", "last_bar": last}
    if ok_a and not ok_b:
        return {**row, "verdict": NO_EXIT_BAR,
                "detail": f"到期日 {exit_day.date()} 无 bar（最后一根 {last or '无'}）", "last_bar": last}
    if len(seg) == 0:
        return {**row, "verdict": NO_SEGMENT,
                "detail": f"{entry.date()}~{exit_day.date()} 区间一根 bar 都没有", "last_bar": None}
    return {**row, "verdict": NO_BARS,
            "detail": f"两端都缺 bar（区间内最后一根 {last}）", "last_bar": last}


def check_horizon(record: dict[str, Any], closes: pd.DataFrame, h: int,
                  expect_exit: str | None = None) -> dict[str, Any]:
    """一条记录的一个持有期：先定入场/到期，再逐票判；到期日还没出现就是 not_yet。"""
    picks = record.get("picks") or []
    n = len(picks)
    dates = list(pd.to_datetime(closes.index)) if not closes.empty else []
    data_end = dates[-1].date().isoformat() if dates else None
    base: dict[str, Any] = {"horizon": h, "n_picks": n, "data_end": data_end,
                            "min_needed": max(1, math.ceil(n * pl.MIN_COVERAGE))}
    signal = pd.Timestamp(str(record.get("signal_date")))
    after = [d for d in dates if d > signal]
    calendar: dict[str, Any] = {"projected_entry": None, "projected_exit": None,
                                "actual_exit": None, "actual_exit_gap": None, "flag": None, "note": ""}
    if not dates:
        return {**base, "status": "no_data", "reason": "行情一条都没读到", "calendar": calendar}
    if not after:
        proj = _weekday_forward(signal.date(), 1)
        calendar["projected_entry"] = proj.isoformat()
        if data_end and proj.isoformat() <= data_end:
            calendar["flag"] = "行情缺口"
            calendar["note"] = f"信号日之后按工作日应有 {proj} 的 bar，但行情到 {data_end} 就断了"
        return {**base, "status": "no_entry", "entry_date": None, "exit_date": None,
                "reason": f"尚无入场交易日（信号日 {signal.date()}，行情到 {data_end}）",
                "verdicts": [], "calendar": calendar}
    entry = after[0]
    entry_i = dates.index(entry)
    proj_exit = _weekday_forward(entry.date(), h)
    calendar["projected_exit"] = proj_exit.isoformat()
    if entry_i + h >= len(dates):
        passed = len(dates) - entry_i - 1
        needed = h - passed
        if proj_exit <= date.fromisoformat(data_end):
            calendar["flag"] = "行情缺口"
            calendar["note"] = (f"按工作日第 {h} 根 bar 应是 {proj_exit}，行情却只到 {data_end}"
                                f"（{needed} 根缺口）")
        expected_gap = None
        if expect_exit and expect_exit <= data_end:
            expected_gap = f"预期到期 {expect_exit} 已在行情范围内，但第 {h} 根 bar 还没到"
            calendar["flag"] = calendar["flag"] or "行情缺口"
        return {**base, "status": "not_yet", "entry_date": entry.date().isoformat(), "exit_date": None,
                "passed": passed, "needed": needed,
                "reason": f"还需 {needed} 个交易日（已过 {passed}）",
                "verdicts": [], "calendar": calendar, "expected_exit": expect_exit,
                "expected_gap": expected_gap}
    exit_day = dates[entry_i + h]
    verdicts = [pick_verdict(closes, p, entry, exit_day) for p in picks]
    counts = _plural(verdicts)
    settleable = counts.get(OK, 0)
    gate = settleable >= base["min_needed"]
    calendar["actual_exit"] = exit_day.date().isoformat()
    calendar["actual_exit_gap"] = (exit_day.date() - proj_exit).days
    if expect_exit and calendar["actual_exit"] != expect_exit:
        calendar["flag"] = "预期日期不符"
        calendar["note"] = f"预期到期 {expect_exit}，行情第 {h} 根 bar 是 {calendar['actual_exit']}"
    elif calendar["actual_exit_gap"]:
        calendar["note"] = f"工作日投影 {proj_exit}，行情第 {h} 根 bar 差 {calendar['actual_exit_gap']} 天（节假日或停市）"
    return {**base, "status": "ready" if gate else "short",
            "entry_date": entry.date().isoformat(), "exit_date": calendar["actual_exit"],
            "gate_pass": gate, "n_settleable": settleable,
            "coverage": round(settleable / n, 4) if n else 0.0,
            "counts": counts, "verdicts": verdicts, "calendar": calendar}


def check_ledger(records: list[dict[str, Any]], closes: pd.DataFrame,
                 horizons: tuple[int, ...] = DEFAULT_HORIZONS,
                 expect_exit: str | None = None) -> dict[str, Any]:
    out_records = []
    for rec in records:
        status_before = ((rec.get("settlements") or {}).get(str(horizons[0])) or {}).get("status")
        hz = {str(h): check_horizon(rec, closes, h, expect_exit) for h in horizons}
        out_records.append({"signal_date": rec.get("signal_date"),
                            "kind": rec.get("kind"), "n_picks": len(rec.get("picks") or []),
                            "status_before": status_before, "horizons": hz})
    summary: dict[str, Any] = {"records": len(records), "by_horizon": {}}
    for h in horizons:
        agg = {"ready": 0, "short": 0, "not_yet": 0, "no_entry": 0, "no_data": 0,
               "settleable": 0, "缺件": 0}
        for r in out_records:
            item = r["horizons"][str(h)]
            agg[item["status"]] = agg.get(item["status"], 0) + 1
            if item["status"] in ("ready", "short"):
                agg["settleable"] += item.get("n_settleable") or 0
                agg["缺件"] += max(0, item["n_picks"] - (item.get("n_settleable") or 0))
        summary["by_horizon"][str(h)] = agg
    return {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_span": ({"start": closes.index.min().date().isoformat(),
                           "end": closes.index.max().date().isoformat(),
                           "bars": int(len(closes))} if not closes.empty else None),
            "records": out_records, "summary": summary}


def precheck(ledger_path: str | Path = DEFAULT_LEDGER, data_dir: str | Path = "data",
             asof: str | None = None, extend_to: str | None = None,
             horizons: tuple[int, ...] = DEFAULT_HORIZONS,
             expect_exit: str | None = None) -> dict[str, Any]:
    records = load_records(ledger_path)
    codes = [str(p["code"]) for rec in records for p in (rec.get("picks") or [])]
    closes, info = build_closes(codes, data_dir, asof=asof, extend_to=extend_to)
    payload = check_ledger(records, closes, horizons, expect_exit=expect_exit)
    payload.update({"ledger": str(ledger_path), "data_dir": str(data_dir),
                    "input": info, "expect_exit": expect_exit})
    return payload


_HZ_LABEL = {"ready": "可结算", "short": "缺件", "not_yet": "未到期",
             "no_entry": "未到期", "no_data": "无行情"}


def render_text(payload: dict[str, Any]) -> str:
    span = payload.get("data_span")
    inp = payload.get("input") or {}
    lines = [f"paper 结算预检｜{payload['generated_at']}",
             f"台账 {payload['ledger']}｜记录 {payload['summary']['records']} 条"]
    if span:
        lines.append(f"行情 {span['start']} → {span['end']}（{span['bars']} 根）"
                     + (f"｜asof={inp['asof']}" if inp.get("asof") else "")
                     + (f"｜合成延展到 {inp['extend_to']}（{len(inp.get('added') or [])} 根）"
                        if inp.get("synthetic") else ""))
    lines.append(f"口径：5 日 = 入场后第 5 根 bar 到期｜闸门 = 可定价 ≥ {pl.MIN_COVERAGE:.0%}")
    if not payload["records"]:
        lines += ["", "空账本：没有记录可预检（rc=0，等落账后重跑）"]
        return "\n".join(lines)
    for rec in payload["records"]:
        lines += ["", f"记录 {rec['signal_date']}｜{rec['n_picks']} 只｜台账原状态 {rec['status_before']}"]
        for h, item in rec["horizons"].items():
            cal = item["calendar"]
            head = f"  {h} 日｜{_HZ_LABEL.get(item['status'], item['status'])}：{item.get('reason', '')}"
            if item["status"] in ("ready", "short"):
                head = (f"  {h} 日｜{_HZ_LABEL[item['status']]}：{item['n_settleable']}/{item['n_picks']}"
                        f" 可定价（闸门 {item['min_needed']}/{item['n_picks']}"
                        f" {'PASS' if item['gate_pass'] else 'FAIL'}）")
            lines.append(head)
            if item.get("entry_date"):
                arrow = f"    入场 {item['entry_date']} → 到期 {item['exit_date'] or '—'}"
                if cal.get("projected_exit"):
                    arrow += f"｜工作日投影 {cal['projected_exit']}"
                lines.append(arrow)
            if cal.get("flag"):
                lines.append(f"    日历：{cal['flag']}——{cal.get('note', '')}")
            elif item["status"] == "no_entry" and cal.get("projected_entry"):
                lines.append(f"    日历：工作日投影入场 {cal['projected_entry']} > 行情末日"
                             f" {item['data_end']}，未到不算错位")
            if item["status"] in ("ready", "short"):
                for v in item["verdicts"]:
                    tail = _pct(v.get("ret")) if v.get("verdict") == OK else v.get("detail", "")
                    lines.append(f"      {v['code']} {v['name']}  {v['verdict']}  {tail}")
            if item["status"] == "not_yet" and item.get("expected_gap"):
                lines.append(f"    预期：{item['expected_gap']}")
    summary = payload["summary"]["by_horizon"]
    lines += ["", "汇总："]
    for h, agg in summary.items():
        lines.append(f"  {h} 日｜可结算 {agg['settleable']}｜缺件 {agg['缺件']}"
                     f"｜就绪记录 {agg['ready']} / 缺件记录 {agg['short']}"
                     f" / 未到期记录 {agg['not_yet'] + agg['no_entry']} / 无行情 {agg['no_data']}")
    return "\n".join(lines)


def _scenario(records, codes, data_dir, *, asof=None, extend_to=None,
              drop_exit_n=0, horizons=DEFAULT_HORIZONS, expect_exit=None) -> dict[str, Any]:
    closes, info = build_closes(codes, data_dir, asof=asof, extend_to=extend_to)
    dropped: list[str] = []
    if drop_exit_n and not closes.empty:
        exit_day = closes.index[-1]
        dropped = codes[:drop_exit_n]
        closes.loc[exit_day, dropped] = np.nan
        info["dropped_exit"] = {"date": exit_day.date().isoformat(), "codes": dropped}
    payload = check_ledger(records, closes, horizons, expect_exit=expect_exit)
    payload["input"] = info
    return payload


def rehearse(ledger_path: str | Path = DEFAULT_LEDGER, data_dir: str | Path = "data") -> dict[str, Any]:
    """三组日期口径 + 两组覆盖率口径，全部用内存合成 bar，对齐 paper_settle_dryrun_2026.md。"""
    records = load_records(ledger_path)
    codes = [str(p["code"]) for rec in records for p in (rec.get("picks") or [])]
    lead = records[0]["signal_date"] if records else None
    scen = {
        "data_now": _scenario(records, codes, data_dir, horizons=(5, 20)),
        "d1211": _scenario(records, codes, data_dir, asof="2026-12-11",
                           extend_to="2026-12-11", horizons=(5,), expect_exit="2026-12-14"),
        "d1214": _scenario(records, codes, data_dir, asof="2026-12-14",
                           extend_to="2026-12-14", horizons=(5,), expect_exit="2026-12-14"),
        "d1214_drop6": _scenario(records, codes, data_dir, asof="2026-12-14",
                                 extend_to="2026-12-14", drop_exit_n=6, horizons=(5,),
                                 expect_exit="2026-12-14"),
        "d1214_drop7": _scenario(records, codes, data_dir, asof="2026-12-14",
                                 extend_to="2026-12-14", drop_exit_n=7, horizons=(5,),
                                 expect_exit="2026-12-14"),
    }
    h5 = lambda key: scen[key]["records"][0]["horizons"]["5"]  # noqa: E731
    checks = {
        "12-11 仍 pending（已过 4）": (h5("d1211")["status"] == "not_yet"
                                        and h5("d1211").get("passed") == 4),
        "12-14 置位且到期日=12-14": (h5("d1214")["status"] == "ready"
                                     and h5("d1214")["exit_date"] == "2026-12-14"),
        "24/30 可定价仍判可结算": (h5("d1214_drop6")["status"] == "ready"
                                   and h5("d1214_drop6")["n_settleable"] == 24),
        "23/30 判缺件": (h5("d1214_drop7")["status"] == "short"
                         and h5("d1214_drop7")["n_settleable"] == 23),
        "实际行情只到 12-04 时如实报未到期": (scen["data_now"]["records"][0]["horizons"]["5"]["status"]
                                              in ("not_yet", "no_entry")),
    }
    return {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "ledger": str(ledger_path), "signal_date": lead,
            "scenarios": scen, "checks": checks,
            "data_span": scen["data_now"]["data_span"]}


def render_md(payload: dict[str, Any], dryrun_note: str | None = None) -> str:
    s = payload["scenarios"]
    lead = payload["signal_date"]
    span = payload["data_span"]
    h5 = lambda key: s[key]["records"][0]["horizons"]["5"]  # noqa: E731
    now5 = s["data_now"]["records"][0]["horizons"]["5"]
    na = s["d1214"]["records"][0]["n_picks"]
    lines = [
        "# paper 首个 5 日样本结算预检（2026，q-752）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/settle_precheck.py --rehearse --md reports/settle_precheck_dryrun.md`",
        f"> 生成时间：{payload['generated_at']}｜对象：`reports/paper_ledger_2026.json` 记录 {lead}（{na} 只等权）",
        f"> 行情：`data` 实到 {span['end']}（{span['start']} 起，{span['bars']} 根）；"
        "判定规则对齐 `pipeline.paper_ledger.settle`，本工具不复制结算逻辑",
        "",
        "## 结论（读这段就够）",
        "",
        f"- **工具就位**：`python ops/settle_precheck.py --asof <结算日>` 一条命令列出每只持仓的"
        f"「可结算 / 缺 X / 日历错位」，`--strict` 时有未到期或缺件返回 rc=1，可挂到 12-14 当天的告警。",
        f"- **日期口径与 q-216 预演一致**：合成延展到 12-11 仍是 `未到期（已过 4）`，"
        f"到 12-14 才 `可结算 {h5('d1214')['n_settleable']}/{na}`，到期日就是 12-14。",
        f"- **覆盖率闸门同样是 80%**：到期那根 bar 缺 6 只（24/{na}）仍判可结算，缺 7 只（23/{na}）直接判缺件。",
        f"- **现在跑是真话不是失败**：行情只到 {span['end']}，信号日 {lead} 之后没有 bar，"
        f"工具报 `{now5.get('reason')}`，并标出「工作日投影入场 "
        f"{now5['calendar'].get('projected_entry')} > 行情末日」，不是缺件。",
        "- 预检只读：不调 `settle`/`settle_all`/`save_ledger`，不写 `data/`，`--extend-to` 的补 bar 只在内存里。",
        "",
        "## 一、逐票判定类别（工具直接输出这些词）",
        "",
        "| 判定 | 含义 | 结算后果 |",
        "|---|---|---|",
        "| 可结算 | 入场日、到期日两根 bar 都有且收盘 >0 | 计入等权、算收益 |",
        "| 缺入场 bar | 入场日停牌/缺数据，到期日有 | 该票剔除，覆盖率降 1 |",
        "| 缺到期 bar | 到期日停牌/缺 bar，入场日有（最常见） | 该票剔除，覆盖率降 1 |",
        "| 缺入场+到期 bar | 两端都缺、区间中间有 bar | 该票剔除，覆盖率降 1 |",
        "| 整段无 bar | 区间一根都没有（长期停牌/日线截断） | 该票剔除，覆盖率降 1 |",
        "| 缺日线 | `data` 里没有该票文件 | 同上，单独报，便于区分数据源问题 |",
        "",
        "覆盖率跌破 80%（30 只 → 少 7 只）时 `settle` 会写 `incomplete`、不写绩效数字；"
        "本工具提前判 `缺件` 并把缺的票列出来。",
        "",
        "## 二、日期口径预演（bar 为合成水平线，只看状态翻面）",
        "",
        "| 情景 | as_of | 5 日判定 | 闸门 |",
        "|---|---|---|---|",
        f"| 实际行情（无延展） | {s['data_now']['data_span']['end']} | "
        f"{_HZ_LABEL[now5['status']]}｜{now5.get('reason', '')} | — |",
        f"| 合成延展到 12-11 | 2026-12-11 | "
        f"{_HZ_LABEL[h5('d1211')['status']]}｜{h5('d1211').get('reason', '')} | — |",
        f"| 合成延展到 12-14 | 2026-12-14 | {_HZ_LABEL[h5('d1214')['status']]}｜"
        f"{h5('d1214')['n_settleable']}/{na} 可定价 | {'PASS' if h5('d1214')['gate_pass'] else 'FAIL'} |",
        "",
        "## 三、覆盖率口径预演（到期那根 bar 缺 N 只）",
        "",
        "| 情景 | 可定价 | 闸门 | 判定 |",
        "|---|---|---|---|",
        f"| 到期日缺 bar 6 只 | {h5('d1214_drop6')['n_settleable']}/{na} | "
        f"{'PASS' if h5('d1214_drop6')['gate_pass'] else 'FAIL'} | {_HZ_LABEL[h5('d1214_drop6')['status']]} |",
        f"| 到期日缺 bar 7 只 | {h5('d1214_drop7')['n_settleable']}/{na} | "
        f"{'PASS' if h5('d1214_drop7')['gate_pass'] else 'FAIL'} | {_HZ_LABEL[h5('d1214_drop7')['status']]} |",
        "",
        "守门（全 PASS 才算预演通过）：",
        "",
        "| 断言 | 结果 |",
        "|---|---|",
    ]
    for k, v in payload["checks"].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} |")
    lines += [
        "",
        "## 四、12-14 当天怎么跑",
        "",
        "```powershell",
        "python ops/settle_precheck.py --asof 2026-12-14 --expect-exit 2026-12-14 --strict",
    "# rc=0 且 5 日=可结算 → 再跑 python scripts/paper_ledger.py --settle-only",
        "# rc=1 → 按清单逐票查：缺到期 bar 看停牌/日线是否只到 12-11；日历错位看第 5 根 bar 是不是被节假日推迟",
        "```",
        "",
        "## 五、复现与局限",
        "",
        "- 复现：`python ops/settle_precheck.py --rehearse --md reports/settle_precheck_dryrun.md`；"
        "单测：`tests/test_settle_precheck.py`（可结算 / 缺日线 / 缺票 / 空账本四情形 + 日历错位）。",
        "- 交易日历取 picks 行情并集，工作日投影忽略法定节假日，只用来提示「错位」，不参与判定。",
        "- `--extend-to` 补的是水平线合成 bar，仅验证日期口径，不能当收益证据。",
        "- `promotion_allowed=false`：本条不改进证据链，不改 `strategy/`、不跑回测。",
        "",
    ]
    return "\n".join(lines)


def _fail_reasons(payload: dict[str, Any]) -> list[str]:
    """--strict：未到期或缺件都算没过（到点告警口径）。"""
    bad = []
    for rec in payload["records"]:
        for h, item in rec["horizons"].items():
            if item["status"] != "ready":
                bad.append(f"{rec['signal_date']}/{h}日={_HZ_LABEL.get(item['status'], item['status'])}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="paper 台账结算前逐票「可结算/缺件」预检（只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--data", default="data")
    ap.add_argument("--asof", default=None, help="把行情截到该日（YYYY-MM-DD），用于结算日口径")
    ap.add_argument("--extend-to", default=None, help="按工作日把行情补到该日（合成水平线，仅内存）")
    ap.add_argument("--horizons", default="5,20")
    ap.add_argument("--expect-exit", default=None, help="预期到期日；行情给出的第 h 根 bar 与之不符时标日历错位")
    ap.add_argument("--strict", action="store_true", help="有未到期/缺件则 rc=1（到点告警）")
    ap.add_argument("--json", default="", help="可选：结构化结果另存 json")
    ap.add_argument("--md", default="", help="可选：报告输出路径")
    ap.add_argument("--rehearse", action="store_true", help="跑日期/覆盖率口径预演，写报告")
    args = ap.parse_args(argv)
    horizons = tuple(int(x) for x in str(args.horizons).split(",") if x.strip())

    try:
        if args.rehearse:
            payload = rehearse(args.ledger, args.data)
            md = Path(args.md or DEFAULT_MD)
            md.parent.mkdir(parents=True, exist_ok=True)
            md.write_text(render_md(payload), encoding="utf-8", newline="\n")
            failed = [k for k, v in payload["checks"].items() if not v]
            for key in ("data_now", "d1211", "d1214"):
                item = payload["scenarios"][key]["records"][0]["horizons"]["5"]
                label = _HZ_LABEL.get(item["status"], item["status"])
                detail = item.get("reason") or "{}/{} 可定价".format(
                    item.get("n_settleable"), item["n_picks"])
                print(f"{key:10s} {label}｜{detail}")
            print(f"report={md}")
            print("守门：" + ("全 PASS" if not failed else "FAIL " + "、".join(failed)))
            return 0 if not failed else 1

        payload = precheck(args.ledger, args.data, asof=args.asof, extend_to=args.extend_to,
                           horizons=horizons, expect_exit=args.expect_exit)
    except FileNotFoundError as exc:
        print(f"ERROR：{exc}（rc=2，账本缺失不算空账）")
        return 2

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_text(payload) + "\n", encoding="utf-8", newline="\n")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8", newline="\n")
    print(render_text(payload))
    if args.strict:
        bad = _fail_reasons(payload)
        if bad:
            print("STRICT：未就绪 " + "、".join(bad))
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
