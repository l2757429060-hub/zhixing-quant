#!/usr/bin/env python3
"""scripts/breakeven_refs_table.py — 打平点/成本「四数四单位」引用底稿（q-605）

要解决的问题：报告里 25.8 / 20.2 / 26.1 / 27.2 这四个常在正文里裸着并列的数字，
**分母口径不是同一把尺子**。最典型的一次错读是「27.2bp 已越过 26.1bp 边界 1.1bp」——
27.2 是 **bp/轮买卖**，26.1 是 **bp/单位 Σ|Δw|**，两者差 2 倍（正确对照是 52.2bp/轮，
或 13.6bp/单位 对 26.1bp/单位，余量 12.5bp）。这个错读在 `reports/small_capital_breakeven_2026.md`
里已写明是单位错配（q-098/q-105），但底稿一直散在十几份报告里，抄的人随手就混。

本脚本产出一张 CSV：每行一个数字，带**原生单位**、窗口、调仓日历、分子口径、分母口径、
来源 JSON 路径与字段、以及**归一后的两个列**（bp/单位、bp/轮买卖）。任何比较先落到同一列再相减；
`compare_bp()` 在单位不同时直接报错，不返回一个看起来像结论的数。

单位约定（与 `research/cost_breakeven_units.py`、「13.615bp/单位 = 27.23bp/轮」一致）：
一轮买卖 = 卖旧 + 买新 = 2 × 每单位 Σ|Δw|，所以 **per_round = 2 × per_unit**。
25.8/20.2/26.1 的原生单位是 bp/单位 Σ|Δw|；27.2 的原生单位是 bp/轮买卖（它是成本，不是打平点）。

重跑：``python scripts/breakeven_refs_table.py``（`--check` 只校验不重写，rc=1 表示与落盘不一致）
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "data" / "reports" / "breakeven_refs_2026.csv"

PER_UNIT = "bp/单位Σ|Δw|"
PER_ROUND = "bp/轮买卖"
ROUNDS_PER_UNIT = 2.0  # 一轮买卖 = 卖旧 + 买新 = 2 个单位的 Σ|Δw|

FIELDS = [
    "ref_id",
    "kind",
    "value",
    "unit",
    "window",
    "rebalance_calendar",
    "numerator",
    "denominator",
    "source_json",
    "source_field",
    "value_per_unit_bp",
    "value_per_round_bp",
    "citable_form",
    "note",
]

#: 四行底稿。value 是落盘 JSON 里的原值，脚本会逐一回读核对，改源不改表会直接报错。
REFS: list[dict[str, object]] = [
    {
        "ref_id": "be_alpha_power_monthly",
        "kind": "breakeven",
        "value": 25.8,
        "unit": PER_UNIT,
        "window": "2025-07-01~2026-12-04（17 个月）",
        "rebalance_calendar": "日历月末月度（18 次调仓/17 个月）",
        "numerator": "假设成本 16bp + 年化净超额（16bp 后 +3.27%）÷ 窗口累计换手",
        "denominator": "窗口累计双边换手 Σ|Δw| = 33.4192",
        "source_json": "reports/alpha_power_2026.json",
        "source_field": "cost.breakeven_bp",
        "note": "记录式：分子年化、分母窗口累计（窗长 1.38 年），比一致式低；单点，仅这一条调仓路径",
    },
    {
        "ref_id": "be_quarterly_cost_grid_monthly",
        "kind": "breakeven",
        "value": 20.2,
        "unit": PER_UNIT,
        "window": "2025-07-01~2026-12-04（17 个月）",
        "rebalance_calendar": "日历月末月度（18 次调仓/17 个月）",
        "numerator": "年化毛超额 +6.76%（0 成本）",
        "denominator": "窗口累计双边换手 Σ|Δw| = 33.4192",
        "source_json": "reports/quarterly_cost_grid_2026.json",
        "source_field": "periods.0.breakeven_bp",
        "note": "记录式的 0bp 锚版本（毛超额÷累计换手）；换一张调仓日历（20 交易日计数器）是 -34.8bp",
    },
    {
        "ref_id": "be_cost_grid_buyhold_zero",
        "kind": "breakeven",
        "value": 26.1,
        "unit": PER_UNIT,
        "window": "2025-07-01~2026-12-04（349 个交易日）",
        "rebalance_calendar": "买入持有（调仓日调回等权）",
        "numerator": "买入持有超额归零边界（滑点×印花税×冲击 30 格，5bp 网格线性插值）",
        "denominator": "有效换手（每单位 Σ|Δw|）",
        "source_json": "reports/capacity_2026.json",
        "source_field": "meta.breakeven_bp",
        "note": "cost_grid 独立实现；alpha_power 25.8bp 互证差 0.3bp；84 格相位分布 p25~p75 -20.0~+1.7bp",
    },
    {
        "ref_id": "cost_measured_current",
        "kind": "cost",
        "value": 27.2,
        "unit": PER_ROUND,
        "window": "2026-12-04 持仓快照（30 只等权）",
        "rebalance_calendar": "现状口径：1 tick 滑点 + 每边佣金万三",
        "numerator": "1 tick 滑点 7.5bp + 佣金 3.0bp + 残差 16.7bp（几何口径，非逐项相加）",
        "denominator": "每轮买卖（卖旧+买新 = 2 × 每单位 Σ|Δw|）",
        "source_json": "reports/capacity_2026.json",
        "source_field": "meta.measured_cost_bp",
        "note": "这是成本不是打平点；与 26.1bp/单位 直接相减是单位错配（正确对照 52.2bp/轮）",
    },
]


class UnitMismatch(ValueError):
    """两个 bp 数不同尺子时禁止相减。"""


def _fmt(x: float) -> str:
    """1 位小数、去掉无意义的尾零，保证 CSV 跨平台/跨次重生成逐位相同。"""
    s = f"{float(x):.1f}"
    return s[:-2] if s.endswith(".0") else s


def to_per_round(value_bp: float, unit: str) -> float:
    if unit == PER_ROUND:
        return float(value_bp)
    if unit == PER_UNIT:
        return float(value_bp) * ROUNDS_PER_UNIT
    raise UnitMismatch(f"未知单位 {unit!r}")


def to_per_unit(value_bp: float, unit: str) -> float:
    if unit == PER_UNIT:
        return float(value_bp)
    if unit == PER_ROUND:
        return float(value_bp) / ROUNDS_PER_UNIT
    raise UnitMismatch(f"未知单位 {unit!r}")


def compare_bp(value_a: float, unit_a: str, value_b: float, unit_b: str) -> dict[str, object]:
    """同一尺子上相减；单位不同直接抛错，不返回一个像结论的数。"""
    if unit_a != unit_b:
        raise UnitMismatch(
            f"单位不同不能相减：{value_a}{unit_a} vs {value_b}{unit_b}；"
            f"先归一（{to_per_unit(value_a, unit_a)}/{to_per_round(value_a, unit_a)} "
            f"对 {to_per_unit(value_b, unit_b)}/{to_per_round(value_b, unit_b)}）"
        )
    diff = float(value_a) - float(value_b)
    return {"unit": unit_a, "diff_bp": round(diff, 1)}


def _dig(obj: object, dotted: str) -> object:
    cur = obj
    for part in dotted.split("."):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def _build_row(ref: dict[str, object]) -> dict[str, str]:
    value = float(ref["value"])
    unit = str(ref["unit"])
    per_unit = round(to_per_unit(value, unit), 1)
    per_round = round(to_per_round(value, unit), 1)
    other = (
        f"= {_fmt(per_round)} bp/轮" if unit == PER_UNIT else f"= {_fmt(per_unit)} bp/单位Σ|Δw|"
    )
    citable = (
        f"{_fmt(value)} {unit}（{other}；{ref['rebalance_calendar']}，{ref['window']}）"
    )
    row = {k: ref[k] for k in FIELDS if k in ref}
    row.update(
        value=_fmt(value),
        value_per_unit_bp=_fmt(per_unit),
        value_per_round_bp=_fmt(per_round),
        citable_form=citable,
    )
    return {k: str(row[k]) for k in FIELDS}


def build_rows() -> list[dict[str, str]]:
    return [_build_row(ref) for ref in REFS]


def render_csv(rows: list[dict[str, str]] | None = None) -> str:
    rows = build_rows() if rows is None else rows
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def verify_sources() -> list[str]:
    """逐行回读来源 JSON：文件必须在、字段必须等于表里的值（容差 0.05）。返回错误清单。"""
    errors: list[str] = []
    for ref in REFS:
        path = ROOT / str(ref["source_json"])
        if not path.is_file():
            errors.append(f"{ref['ref_id']}: 来源文件不存在 {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            got = float(_dig(data, str(ref["source_field"])))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            errors.append(f"{ref['ref_id']}: 取不到 {ref['source_field']}（{exc}）")
            continue
        if abs(got - float(ref["value"])) > 0.05:
            errors.append(f"{ref['ref_id']}: 表里 {ref['value']} ≠ 落盘 {got}")
    return errors


def write_csv(path: Path = OUT_CSV) -> Path:
    errors = verify_sources()
    if errors:
        raise SystemExit("来源核对失败：\n  " + "\n  ".join(errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_csv(), encoding="utf-8", newline="")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打平点/成本四数四单位引用底稿")
    ap.add_argument("--check", action="store_true", help="只校验落盘 CSV 与重生成是否逐位相同")
    ap.add_argument("--out", default=str(OUT_CSV), help="输出 CSV 路径")
    args = ap.parse_args(argv)

    errors = verify_sources()
    if errors:
        print("来源核对失败：\n  " + "\n  ".join(errors))
        return 2
    expected = render_csv()
    out = Path(args.out)
    if args.check:
        actual = out.read_text(encoding="utf-8") if out.is_file() else None
        if actual != expected:
            print(f"CSV 与重生成不一致：{out}")
            return 1
        print(f"CSV 与重生成逐位相同：{out}（{len(REFS)} 行）")
        return 0
    write_csv(out)
    print(f"写入 {out}（{len(REFS)} 行）")
    for ref in REFS:
        print(f"  {ref['ref_id']}: {_fmt(ref['value'])} {ref['unit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
