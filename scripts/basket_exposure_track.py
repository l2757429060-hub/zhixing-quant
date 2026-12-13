"""scripts/basket_exposure_track.py — 成本篮子的板块/市值/成交额暴露滚动（q-339）

只读：从 forward 台账逐行取 ``predicted_cost.basket.codes``，用当日日线
（``data/<代码前两位>/<代码>.csv`` 的 close/market_cap/amount）算：

* 板块分布（按代码前缀：沪主板 / 深主板 / 创业板 / 科创）
* 市值中位数（亿，用日线 market_cap，单位元）
* 成交额中位数（亿，用日线 amount，单位元）

台账里没有 codes 的旧行跳过并计数，不写台账、不改任何 pipeline 代码。
12-04 没有带 codes 的台账行时，用生产归档 ``selection.json`` 的
``consensus[:30]`` 合造成一条对照行做复算（验收锚：沪主板 16 / 深主板 12 /
创业板 1 / 科创 1，市值中位 1314.8 亿，与 q-297 §3.2 一致）。

用法：
  python scripts/basket_exposure_track.py
  python scripts/basket_exposure_track.py --json
  python scripts/basket_exposure_track.py --out reports/basket_exposure_2026.md
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTION = (
    ROOT / "data" / "reports" / "selections" / "2026-12-04_204049_064526" / "selection.json"
)
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_OUT = ROOT / "reports" / "basket_exposure_2026.md"

SECTORS = ("沪主板", "深主板", "创业板", "科创", "其他")
BASKET_MAX = 30

# 验收锚（q-297 §3.2 的 12-04 前 30）
EXPECTED_COUNTS = {"沪主板": 16, "深主板": 12, "创业板": 1, "科创": 1, "其他": 0}
EXPECTED_MCAP_MEDIAN_YI = 1314.8
EXPECTED_MCAP_TOLERANCE_YI = 0.05


def sector_of(code: Any) -> str:
    """按 A 股代码前缀分板块；68 开头必须先判，否则会被 6 当成沪主板。"""
    c = str(code or "").strip().zfill(6)
    if c.startswith("68"):
        return "科创"
    if c.startswith("6"):
        return "沪主板"
    if c.startswith("30"):
        return "创业板"
    if c.startswith("00"):
        return "深主板"
    return "其他"


def _stock_csv(code: str, data_dir: Path) -> Path | None:
    c = str(code or "").strip().zfill(6)
    if len(c) != 6 or not c.isdigit():
        return None
    direct = data_dir / c[:2] / f"{c}.csv"
    if direct.exists():
        return direct
    for shard in sorted(data_dir.glob(f"*/{c}.csv")):
        return shard
    return None


def load_day_row(code: str, trade_date: str, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, float] | None:
    """读某只票在 trade_date 当天的一行；缺日期/字段不补不插值，返回 None。"""
    path = _stock_csv(code, data_dir)
    if path is None:
        return None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("date") or "").strip()[:10] != trade_date:
                    continue
                try:
                    market_cap = float(row.get("market_cap"))
                    amount = float(row.get("amount"))
                except (TypeError, ValueError):
                    return None
                if market_cap <= 0 or amount < 0:
                    return None
                return {"market_cap": market_cap, "amount": amount}
    except OSError:
        return None
    return None


def exposure_for_codes(
    codes: Iterable[Any], trade_date: str, data_dir: Path = DEFAULT_DATA_DIR
) -> dict[str, Any]:
    """算一组代码的板块分布与市值/成交额中位数（亿）。缺行只计数、不顶替。"""
    norm = [str(c).strip().zfill(6) for c in codes if str(c).strip()]
    rows: list[tuple[str, str, float, float]] = []
    missing: list[str] = []
    for code in norm:
        day = load_day_row(code, trade_date, data_dir)
        if day is None:
            missing.append(code)
            continue
        rows.append((code, sector_of(code), day["market_cap"], day["amount"]))
    counts = Counter(sector for _, sector, _, _ in rows)
    return {
        "trade_date": trade_date,
        "n_codes": len(norm),
        "n_rows": len(rows),
        "sector_counts": {name: int(counts.get(name, 0)) for name in SECTORS},
        "market_cap_median_yi": round(statistics.median([r[2] for r in rows]) / 1e8, 1) if rows else None,
        "amount_median_yi": round(statistics.median([r[3] for r in rows]) / 1e8, 2) if rows else None,
        "missing_codes": missing,
        "missing_count": len(missing),
    }


def _codes_of(record: dict[str, Any]) -> list[str]:
    """台账行的成本篮子名单；兼容 codes 写成 dict（含 code 键）的旧形状。"""
    basket = ((record.get("predicted_cost") or {}).get("basket") or {})
    raw = basket.get("codes") or []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            code = item.get("code") or item.get("symbol") or ""
        else:
            code = item
        code = str(code or "").strip().zfill(6)
        if code.strip("0"):
            out.append(code)
    return out


def load_ledger_rows(path: Path = DEFAULT_LEDGER) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return list(data.get("records") or [])


def build_archive_row(selection_path: Path = DEFAULT_SELECTION, max_basket: int = BASKET_MAX) -> dict[str, Any]:
    """用 12-04 生产归档合造成一条「带 basket.codes」的对照台账行（不落盘）。"""
    data = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    consensus = data.get("consensus") or []
    codes = [str(item.get("code") if isinstance(item, dict) else item).strip().zfill(6)
             for item in consensus]
    codes = [c for c in codes if c.strip("0")][:max_basket]
    return {
        "trade_date": str(data.get("reference_date") or "2026-12-04"),
        "source": f"synthetic:{Path(selection_path).parent.name}",
        "predicted_cost": {"basket": {"codes": codes, "size": len(codes)}},
        "predictions": {"consensus": consensus},
    }


def scan(
    ledger_rows: list[dict[str, Any]],
    data_dir: Path = DEFAULT_DATA_DIR,
    archive_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """逐行出暴露表；无 codes 的行跳过并计数，archive_row 仅作对照表。"""
    tables: list[dict[str, Any]] = []
    skipped = 0
    skipped_dates: list[str] = []
    for record in ledger_rows:
        codes = _codes_of(record)
        if not codes:
            skipped += 1
            skipped_dates.append(str(record.get("trade_date") or ""))
            continue
        tables.append(exposure_for_codes(codes, str(record.get("trade_date") or ""), data_dir))
    archive = None
    if archive_row is not None:
        archive = exposure_for_codes(
            _codes_of(archive_row), str(archive_row.get("trade_date") or ""), data_dir
        )
        archive["source"] = archive_row.get("source") or "archive"
    return {
        "ledger_rows": len(ledger_rows),
        "tables": tables,
        "skipped_no_codes": skipped,
        "skipped_dates": skipped_dates,
        "archive": archive,
    }


def check_archive(archive: dict[str, Any] | None) -> dict[str, Any]:
    """验收锚：板块 16/12/1/1、市值中位 1314.8 亿（容差 0.05）。"""
    if not archive:
        return {"ok": False, "reasons": ["没有对照行"]}
    reasons: list[str] = []
    counts = archive.get("sector_counts") or {}
    for name, want in EXPECTED_COUNTS.items():
        got = int(counts.get(name, 0))
        if got != want:
            reasons.append(f"{name} 计数 {got} != {want}")
    mcap = archive.get("market_cap_median_yi")
    if mcap is None or abs(float(mcap) - EXPECTED_MCAP_MEDIAN_YI) > EXPECTED_MCAP_TOLERANCE_YI:
        reasons.append(f"市值中位 {mcap} != {EXPECTED_MCAP_MEDIAN_YI}（±{EXPECTED_MCAP_TOLERANCE_YI}）")
    return {"ok": not reasons, "reasons": reasons}


def _row_line(t: dict[str, Any], label: str) -> str:
    c = t.get("sector_counts") or {}
    return (f"| {label} | {t.get('trade_date')} | {t.get('n_codes')} | {t.get('n_rows')} | "
            f"{c.get('沪主板', 0)} / {c.get('深主板', 0)} / {c.get('创业板', 0)} / {c.get('科创', 0)} / {c.get('其他', 0)} | "
            f"{t.get('market_cap_median_yi')} | {t.get('amount_median_yi')} | {t.get('missing_count')} |")


def render_markdown(result: dict[str, Any], ledger_path: Path, selection_path: Path) -> str:
    check = result.get("check") or {}
    lines = [
        "# 成本篮子的板块/市值暴露滚动（2026-12-07，q-339）",
        "",
        f"> 只读：台账 `{ledger_path.as_posix().replace(str(ROOT).replace(chr(92), '/') + '/', '')}`"
        f" + 日线 `data/<前两位>/<代码>.csv`；不写台账、不改 pipeline/strategy。",
        f"> 12-04 对照行来自生产归档 `{selection_path.parent.name}/selection.json` 的 consensus[:30]。",
        "",
        "## 一、结论",
        "",
        f"- 台账 {result['ledger_rows']} 行：带 `basket.codes` 的可算 {len(result['tables'])} 行，"
        f"无 codes 跳过 **{result['skipped_no_codes']}** 行（{', '.join(result['skipped_dates']) or '无'}）。",
    ]
    if result.get("archive"):
        a = result["archive"]
        c = a.get("sector_counts") or {}
        lines += [
            f"- 12-04 生产归档前 30 复算：沪主板 {c.get('沪主板', 0)} / 深主板 {c.get('深主板', 0)} / "
            f"创业板 {c.get('创业板', 0)} / 科创 {c.get('科创', 0)}，"
            f"市值中位 **{a.get('market_cap_median_yi')} 亿**、成交额中位 {a.get('amount_median_yi')} 亿。",
            f"- 验收锚：{'PASS' if check.get('ok') else 'FAIL'}"
            + ("" if check.get("ok") else f"（{'; '.join(check.get('reasons') or [])}）"),
        ]
    lines += [
        "",
        "## 二、逐行暴露表",
        "",
        "| 来源 | 日期 | 名单数 | 有行情数 | 沪主板/深主板/创业板/科创/其他 | 市值中位(亿) | 成交额中位(亿) | 缺行情 |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for index, table in enumerate(result["tables"], start=1):
        lines.append(_row_line(table, f"台账#{index}"))
    if result.get("archive"):
        lines.append(_row_line(result["archive"], "12-04 归档复算"))
    lines += [
        "",
        "## 三、口径",
        "",
        "- 板块按代码前缀：`68`→科创、`6`→沪主板、`30`→创业板、`00`→深主板，其余记其他；",
        "- 市值用日线 `market_cap`（元）除以 1e8；成交额用 `amount`（元）除以 1e8；均取 trade_date 当天行；",
        "- 缺当日日线/字段的票只计数（`missing_count`），不补值、不插值，中位数只按有行情的票算；",
        "- 无 `predicted_cost.basket.codes` 的旧台账行不判错，只计入 skipped。",
        "",
        "## 四、复现",
        "",
        "```bash",
        "python scripts/basket_exposure_track.py --json",
        "pytest tests/test_basket_exposure_track.py -q",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="成本篮子的板块/市值/成交额暴露滚动（只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--selection", default=str(DEFAULT_SELECTION))
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--json", action="store_true", help="只打印 JSON")
    args = ap.parse_args(argv)

    ledger = Path(args.ledger)
    selection = Path(args.selection)
    data_dir = Path(args.data_dir)
    rows = load_ledger_rows(ledger) if ledger.exists() else []
    archive_row = build_archive_row(selection) if selection.exists() else None
    result = scan(rows, data_dir, archive_row)
    result["check"] = check_archive(result.get("archive"))

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(result, ledger, selection))
    out = Path(args.out)
    if out and not args.json:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(result, ledger, selection), encoding="utf-8")
        print(f"\nWROTE {out}")
    return 0 if result["check"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
