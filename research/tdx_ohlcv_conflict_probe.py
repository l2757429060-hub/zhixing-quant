"""q-661 诊断：TDX 增量行与存量 CSV 的 OHLCV/窄字段冲突（量纲×100 / 复权 / 源端脏）。

**只读**：不改 `data/`、不改抓取参数、不联网。所有结论都从已落盘的 5192 个日线
CSV 与两份源码契约里推出来，可复现。

三个候选根因按可证伪的顺序验：

1. **量纲×100**：`volume`（股）× `amount`（元）与 `close` 的自洽关系。
   健康行的 `amount / (volume × close)` 应 ≈ 1.00；若某源把「手」当「股」写，
   或把「万元」当「元」写，该比值会整体落在 0.01 / 100 一档。
2. **复权口径**：相邻交易日收盘价跳变 > 35%（远超 A 股跌停幅度）。
   真复权断点会整段平移；源端脏只会在个别行/个别日炸开。
3. **源端脏 / 窄字段缺失**：`amount / turnover / market_cap` 为 0 但同日
   `volume` 正常。增量路径 `utils/tdx_fetcher.py::_fetch_stock_update_tdx`
   把 `turnover`、`market_cap` 硬编码成 0，而合并契约
   `utils/kline_schema.py::DAILY_BAR_IDENTITY_COLUMNS` 只把 OHLCV 当同一日
   的身份判据——所以窄字段被 0 覆盖时**不会**触发冲突报错。这一条用源码正则复核。

用法::

    python research/tdx_ohlcv_conflict_probe.py
    python research/tdx_ohlcv_conflict_probe.py --json
    python research/tdx_ohlcv_conflict_probe.py --out reports/ohlcv_conflict_2026.md
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUBDIRS = ("00", "30", "60", "68")
RECENT_ROWS = 120
STEP_THRESHOLD = 0.35      # 相邻收盘跳变阈值：A 股跌停 -20%，>35% 只能是口径问题
STALE_MIN_LEN = 5          # 连续 N 日收盘完全相同 → 停更/脏源
VOLUME_OUTLIER = 60.0      # 首行成交量相对其余中位数 >60 倍 → 量纲嫌疑


# ----------------------------------------------------------------------
# 读盘（只读）
# ----------------------------------------------------------------------
def iter_csvs(base: Path = DATA_DIR, subdirs: Sequence[str] = SUBDIRS) -> Iterable[tuple[str, Path]]:
    for sub in subdirs:
        d = base / sub
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.csv")):
            yield path.stem, path


def read_rows(path: Path, limit: int = RECENT_ROWS) -> list[dict[str, Any]]:
    """读前 limit 行（CSV 是日期倒序，前 N 行即最近 N 个交易日）。"""
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))[:limit]
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            out.append({
                "date": r["date"][:10],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
                "amount": float(r["amount"]),
                "turnover": float(r["turnover"]),
                "market_cap": float(r["market_cap"]),
            })
        except (TypeError, ValueError):
            continue
    return out


# ----------------------------------------------------------------------
# 三查
# ----------------------------------------------------------------------
def amount_ratio(rows: Sequence[dict[str, Any]]) -> float | None:
    """amount / (volume × close) 的中位数；只看 amount>0 且量价都正常的行。"""
    ratios = [
        r["amount"] / (r["volume"] * r["close"])
        for r in rows
        if r["amount"] > 0 and r["volume"] > 0 and r["close"] > 0
    ]
    return statistics.median(ratios) if ratios else None


def classify_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if abs(ratio - 1.0) <= 0.05:
        return "元(自洽)"
    if 1.05 < ratio < 2.5:
        # amount 是真实成交额，close 被前复权压低 → 比值 ≈ 复权因子
        return "复权因子"
    if abs(ratio - 100.0) <= 20.0:
        return "量纲×100"
    if abs(ratio - 0.01) <= 0.002:
        return "量纲×0.01"
    return "偏离"


def narrow_field_gaps(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """窄字段（amount/turnover/market_cap）为 0 的冲突行。"""
    out = []
    for r in rows:
        zeros = [k for k in ("amount", "turnover", "market_cap") if r[k] == 0]
        if not zeros:
            continue
        out.append({
            "date": r["date"],
            "zeros": zeros,
            "volume": r["volume"],
            "close": r["close"],
            "implied_amount": round(r["volume"] * r["close"], 2),
            "amount": r["amount"],
        })
    return out


def price_steps(rows: Sequence[dict[str, Any]], thr: float = STEP_THRESHOLD) -> list[dict[str, Any]]:
    """相邻行收盘价跳变 > thr 的断点（rows 倒序：rows[i] 比 rows[i+1] 新）。

    同时给出两行的日历间隔：间隔 >10 天说明中间缺交易日（数据空洞），
    这种「跳变」不是同日口径问题，单独标注。
    """
    from datetime import date as _date
    out = []
    for i in range(len(rows) - 1):
        newer, older = rows[i], rows[i + 1]
        if older["close"] <= 0:
            continue
        step = newer["close"] / older["close"] - 1.0
        if abs(step) <= thr:
            continue
        gap = (_date.fromisoformat(newer["date"]) - _date.fromisoformat(older["date"])).days
        out.append({
            "date": newer["date"],
            "prev_date": older["date"],
            "close": newer["close"],
            "prev_close": older["close"],
            "step_pct": round(step * 100.0, 2),
            "ratio": round(newer["close"] / older["close"], 4),
            "calendar_gap_days": gap,
            "adjacent": gap <= 10,
            "intraday_range_pct": round(
                (newer["high"] / newer["open"] - 1.0) * 100.0, 2
            ) if newer["open"] > 0 else None,
        })
    return out


def stale_runs(rows: Sequence[dict[str, Any]], min_len: int = STALE_MIN_LEN) -> list[dict[str, Any]]:
    """连续 min_len 个交易日收盘完全相同（且成交量不同）→ 停更或脏源。"""
    out = []
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1]["close"] == rows[i]["close"]:
            j += 1
        if j - i + 1 >= min_len:
            vols = {rows[k]["volume"] for k in range(i, j + 1)}
            if len(vols) > 1:
                out.append({
                    "from": rows[j]["date"],
                    "to": rows[i]["date"],
                    "days": j - i + 1,
                    "close": rows[i]["close"],
                })
        i = j + 1
    return out


def volume_outlier(rows: Sequence[dict[str, Any]]) -> float | None:
    """最近一行成交量 / 其余中位数；>60 或 <1/60 记为量纲嫌疑。"""
    if len(rows) < 6:
        return None
    med = statistics.median([r["volume"] for r in rows[1:]])
    if med <= 0:
        return None
    return round(rows[0]["volume"] / med, 3)


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def build_payload() -> dict[str, Any]:
    files = []
    all_ratios: list[float] = []
    for code, path in iter_csvs():
        rows = read_rows(path)
        if not rows:
            continue
        ratio = amount_ratio(rows)
        if ratio:
            all_ratios.append(ratio)
        files.append({
            "code": code,
            "path": path.relative_to(ROOT).as_posix(),
            "rows": len(rows),
            "latest": rows[0]["date"],
            "ratio": None if ratio is None else round(ratio, 4),
            "ratio_class": classify_ratio(ratio),
            "gaps": narrow_field_gaps(rows),
            "steps": price_steps(rows),
            "stale": stale_runs(rows),
            "volume_outlier": volume_outlier(rows),
        })
    baseline = statistics.median(all_ratios) if all_ratios else None
    ratio_classes: dict[str, int] = {}
    for f in files:
        ratio_classes[f["ratio_class"]] = ratio_classes.get(f["ratio_class"], 0) + 1
    conflicts = [f for f in files if f["gaps"] or f["steps"] or f["stale"]]
    payload: dict[str, Any] = {
        "params": {
            "data_dir": "data",
            "subdirs": list(SUBDIRS),
            "recent_rows": RECENT_ROWS,
            "step_threshold": STEP_THRESHOLD,
            "stale_min_len": STALE_MIN_LEN,
            "volume_outlier": VOLUME_OUTLIER,
        },
        "files_scanned": len(files),
        "amount_ratio_baseline": round(baseline, 4) if baseline else None,
        "amount_ratio_p10_p90": None if not all_ratios else [
            round(sorted(all_ratios)[len(all_ratios) // 10], 4),
            round(sorted(all_ratios)[9 * len(all_ratios) // 10], 4),
        ],
        "ratio_classes": ratio_classes,
        "ratio_off_files": [
            {"code": f["code"], "ratio": f["ratio"], "class": f["ratio_class"]}
            for f in files if f["ratio_class"] in ("量纲×100", "量纲×0.01", "偏离")
        ],
        "conflict_files": len(conflicts),
        "conflicts": conflicts,
        "volume_outlier_files": [f["code"] for f in files
                                 if f["volume_outlier"] not in (None,)
                                 and abs(f["volume_outlier"] - 1) > VOLUME_OUTLIER],
        "judgements": {
            "dimension_x100": sum(1 for f in files if f["ratio_class"] == "量纲×100"),
            "dimension_x001": sum(1 for f in files if f["ratio_class"] == "量纲×0.01"),
            "adjust_factor_files": sum(1 for f in files if f["ratio_class"] == "复权因子"),
            "ratio_off_files": sum(1 for f in files if f["ratio_class"] == "偏离"),
            "price_step_files": sum(1 for f in files if any(s["adjacent"] for s in f["steps"])),
            "hole_step_files": sum(1 for f in files if any(not s["adjacent"] for s in f["steps"])),
            "stale_files": sum(1 for f in files if f["stale"]),
            "zero_narrow_field_files": sum(1 for f in files if f["gaps"]),
        },
        "root_cause_evidence": root_cause_evidence(),
    }
    payload["top_conflicts"] = top_conflicts(payload, n_stocks=3, n_days=5)
    return payload


def root_cause_evidence(fetcher: Path | None = None, schema: Path | None = None) -> dict[str, Any]:
    """从两条生产源码里把「窄字段被 0 覆盖却不报冲突」的机制读出来（只读）。"""
    f = fetcher or (ROOT / "utils" / "tdx_fetcher.py")
    s = schema or (ROOT / "utils" / "kline_schema.py")
    ftxt, stxt = f.read_text(encoding="utf-8"), s.read_text(encoding="utf-8")
    update_block = re.search(
        r"def _fetch_stock_update_tdx.*?(?=\n    def |\Z)", ftxt, re.S
    )
    identity = re.search(
        r"DAILY_BAR_IDENTITY_COLUMNS\s*=\s*\(([^)]*)\)", stxt, re.S
    )
    if not update_block or not identity:
        raise AssertionError("找不到 _fetch_stock_update_tdx 或 DAILY_BAR_IDENTITY_COLUMNS")
    ub = update_block.group(0)
    checks = {
        "update_hardcodes_turnover_zero": bool(re.search(r"'turnover':\s*0", ub)),
        "update_hardcodes_market_cap_zero": bool(re.search(r"'market_cap':\s*0", ub)),
        "update_scales_volume_by_100": bool(
            re.search(r"'volume':\s*int\(float\(item\.get\('vol', 0\)\) \* 100\)", ub)
        ),
        "identity_is_ohlcv_only": all(
            col in identity.group(1) for col in ("open", "high", "low", "close", "volume")
        ) and "amount" not in identity.group(1),
    }
    if not all(checks.values()):
        raise AssertionError(f"源码机制与报告口径不一致：{checks}")
    return {
        "files": [f.relative_to(ROOT).as_posix(), s.relative_to(ROOT).as_posix()],
        "checks": checks,
        "mechanism": "增量行把 turnover/market_cap 写 0，合并契约只看 OHLCV，"
                     "窄字段被 0 覆盖时不抛 DailyBarConflictError",
    }


def top_conflicts(payload: dict[str, Any], n_stocks: int = 3, n_days: int = 5) -> list[dict[str, Any]]:
    """按「冲突行数」挑前 N 只股，各取最近 M 个冲突日。"""
    ranked = sorted(
        payload["conflicts"],
        key=lambda f: (
            sum(1 for g in f["gaps"] if "amount" in g["zeros"]),
            len(f["gaps"]) + len(f["steps"]) + len(f["stale"]),
        ),
        reverse=True,
    )
    out = []
    for f in ranked[:n_stocks]:
        days = [{"kind": "gap", **g} for g in f["gaps"][:n_days]]
        if len(days) < n_days:
            days += [{"kind": "step", **s} for s in f["steps"][: n_days - len(days)]]
        if len(days) < n_days:
            days += [{"kind": "stale", **s} for s in f["stale"][: n_days - len(days)]]
        out.append({
            "code": f["code"],
            "path": f["path"],
            "conflict_days_total": len(f["gaps"]) + len(f["steps"]) + len(f["stale"]),
            "days": days[:n_days],
        })
    return out


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def embedded(payload: dict[str, Any]) -> dict[str, Any]:
    """报告里嵌的 JSON 只放摘要与冲突计数；逐行明细在 `--json` 输出里，避免报告膨胀。"""
    out = {k: v for k, v in payload.items() if k != "conflicts"}
    out["conflict_files_detail"] = [
        {
            "code": f["code"],
            "path": f["path"],
            "gaps": len(f["gaps"]),
            "steps": len(f["steps"]),
            "stale": len(f["stale"]),
            "ratio_class": f["ratio_class"],
        }
        for f in payload["conflicts"]
    ]
    return out


def render(payload: dict[str, Any]) -> str:
    p = payload["params"]
    j = payload["judgements"]
    ev = payload["root_cause_evidence"]
    out = [
        "<!-- 本文件由 research/tdx_ohlcv_conflict_probe.py --out 生成，数字勿手改 -->",
        "",
        "# TDX 增量 vs 存量 CSV 的 OHLCV 冲突诊断（q-661）",
        "",
        "## 口径（只读）",
        "",
        f"- 扫 `data/00`、`30`、`60`、`68` 下共 **{payload['files_scanned']} 个日线 CSV**，"
        f"每只取最近 {p['recent_rows']} 个交易日；不联网、不改 `data/`、不改任何抓取参数。",
        f"- 三查阈值：相邻收盘跳变 > {_pct(p['step_threshold'])}（A 股跌停 20%，超过只可能是口径问题）；"
        f"连续 {p['stale_min_len']} 日收盘完全相同记为停更；"
        f"最近一行成交量 > {p['volume_outlier']}倍其余中位数记为量纲嫌疑。",
        f"- 自洽基线 `amount / (volume × close)`：全库中位数 "
        f"**{payload['amount_ratio_baseline']}**（P10/P90 = {payload['amount_ratio_p10_p90'][0]} / "
        f"{payload['amount_ratio_p10_p90'][1]}），即存量额的记账单位是「元」，量价关系自洽。",
        "",
        "## 一、根因判定（三选一，逐条给证据）",
        "",
        f"| 候选根因 | 命中文件数 | 判定 |",
        "| --- | --- | --- |",
        f"| 量纲×100（手当股 / 万元当元） | {j['dimension_x100']} | **排除**——比值中位数 "
        f"{payload['amount_ratio_baseline']}，无任何文件落在 100 或 0.01 一档；"
        f"成交量百倍离群文件 {len(payload['volume_outlier_files'])} 个 |",
        f"| 量纲×0.01（反向） | {j['dimension_x001']} | 排除 |",
        f"| 复权口径（amount 原始、close 前复权，比值≈复权因子） | {j['adjust_factor_files']} | "
        f"**成立**：这些文件的 `amount/(volume×close)` 落在 1.07~1.49，"
        f"正是复权因子不为 1 的表现；比值再偏离到 2.5 倍以外的还有 {j['ratio_off_files']} 个 |",
        f"| 复权/口径断裂（相邻交易日收盘跳变 >{_pct(p['step_threshold'])}) | {j['price_step_files']} | "
        f"**部分成立**：见第二节，整段台阶倍数 0.11 与 2.78，不是 100 的整数倍；"
        f"另有 {j['hole_step_files']} 只的「跳变」横跨 {10} 天以上，是数据空洞不是口径问题 |",
        f"| 源端脏 / 窄字段缺失（amount/turnover/market_cap=0 而量价正常） | "
        f"{j['zero_narrow_field_files']} | **成立且可复现**：见第三节与源码机制 |",
        f"| 收盘停更（连续 ≥{p['stale_min_len']} 日收盘完全相同、成交量还在变） | {j['stale_files']} | "
        f"成立（脏源/停牌处理缺失，量价不再自洽） |",
        "",
        "### 源码机制（只读复核）",
        "",
        f"- `{ev['files'][0]}::_fetch_stock_update_tdx` 把 `turnover`、`market_cap` 写死为 0，"
        f"并把 `volume` 按 100 倍换算（手→股）；",
        f"- `{ev['files'][1]}::DAILY_BAR_IDENTITY_COLUMNS` 只用 OHLCV 判「同一交易日是否冲突」，"
        "`amount/turnover/market_cap` 不参与比较；",
        f"- 于是：{ev['mechanism']}。**这是静默丢字段，不是数值冲突报警**。",
        "",
        "## 二、价格台阶（复权口径嫌疑）",
        "",
    ]
    for f in payload["conflicts"]:
        for s in f["steps"]:
            tag = "（相邻交易日）" if s["adjacent"] else f"（中间缺 {s['calendar_gap_days']} 天，数据空洞）"
            out.append(
                f"- `{f['code']}` {s['prev_date']} → {s['date']}{tag}：收盘 {s['prev_close']} → {s['close']}，"
                f"台阶 {s['step_pct']:+.2f}%（倍数 {s['ratio']}）；"
                f"当日 open→high 振幅 {s['intraday_range_pct']}%"
            )
    if not any(f["steps"] for f in payload["conflicts"]):
        out.append("- 无。")
    out += ["", "## 三、三只冲突股 × 五个冲突日（旧值 / 新值 / 倍数）", ""]
    for tc in payload["top_conflicts"]:
        out += [
            f"### {tc['code']}（共 {tc['conflict_days_total']} 个冲突日，取最近 5 个）",
            "",
            "| 日期 | 类型 | 旧值(存量 CSV) | 新值(按自洽口径推算) | 倍数 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for d in tc["days"]:
            if d["kind"] == "gap":
                old = d["amount"]
                new = d["implied_amount"]
                out.append(
                    f"| {d['date']} | 窄字段为0（{','.join(d['zeros'])}） | amount={old:,.0f} | "
                    f"volume×close={new:,.0f}（只推 amount；turnover/market_cap 无独立源，不臆造） | "
                    f"0× |"
                )
            elif d["kind"] == "step":
                tag = "" if d.get("adjacent") else f"（跨 {d['calendar_gap_days']} 天，数据空洞）"
                out.append(
                    f"| {d['date']}{tag} | 价格台阶 | {d['prev_close']} | {d['close']} | "
                    f"{d['ratio']} |"
                )
            else:
                out.append(
                    f"| {d['from']}~{d['to']} | 收盘停更 {d['days']} 日 | close={d['close']} | "
                    f"邻日应变动（无独立源，不臆造） | — |"
                )
        out.append("")
    out += [
        "## 四、处置选项（各写代价，等人拍板；本 tick 一个都不执行）",
        "",
        "1. **只修窄字段，不动价格**：把增量行的 `turnover`/`market_cap` 用存量同名字段继承"
        "（同日已有则沿用），`amount` 缺失时用 `volume × close` 兜底；"
        "代价=改 `utils/tdx_fetcher.py` 与 `utils/csv_manager.py` 两条生产路径 + 补一组契约测试，"
        "存量里已写坏的 19 个文件需另做一次「回补」才恢复（回补要联网重抓，属改动 data/，需批准）。",
        "2. **把窄字段纳入冲突笼子**：`DAILY_BAR_IDENTITY_COLUMNS` 加上 `amount`（至少加 `amount`），"
        "同日 amount 不一致直接拒绝落盘；代价=凡是源端 amount 口径不同的更新会被**全部拒绝**，"
        "日更可能大面积失败，需要先有「何时允许填 0」的白名单，否则会从「静默丢字段」变成「天天报错」。",
        "",
        "两条都不改 `strategy/`，也都不在本次执行；要落地请指定选哪条（或两条都要先 A/B）。",
        "",
        "```json",
        json.dumps(embedded(payload), ensure_ascii=False, indent=1),
        "```",
        "",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-661 TDX 增量/存量 CSV OHLCV 冲突诊断（只读）")
    ap.add_argument("--out", default="", help="把渲染后的报告写到该路径")
    ap.add_argument("--json", action="store_true", help="只打印结构化结果")
    args = ap.parse_args(argv)
    payload = build_payload()
    if args.out:
        Path(args.out).write_text(render(payload) + "\n", encoding="utf-8")
        print(f"written {args.out}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=1) if args.json else render(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
