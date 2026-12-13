"""scripts/year_attr_guard.py — 分年归因守卫（q-734，只读巡检）。

q-728 `reports/sizing_ab_year_attr_2026.md` 的分年表是 GOAL §6 引用的一手口径：
「敞口项永远跟行情走」「选股项符号年会翻」「逐年连乘 = 全窗口」这几句话都来自它。
本脚本**不重跑回测、不读价格面板、不改 research/**，只把 q-387 已落盘的双臂
逐日净值 dump（缺省 ``data/logs/q387_b020_engine.json``）按同一套口径独立复算：

    m_expo   = Π (1 + e_n·u_c) / (1 + e_c·u_c)   # 敞口从 cash 换到 nav，选股仍按 cash
    m_sele   = Π (1 + r_n) / (1 + e_n·u_c)        # 敞口已是 nav，选股换成 nav
    相对差pp  = (m_expo·m_sele − 1)×100 = 敞口pp + 选股pp + 交互pp   （残差 0）

其中 r = 当日收益，e = 1 − cash/nav 为当日敞口，u = r/e（e < 2% 的日子记 0，
避免拿噪声敞口的单位收益放大）。切年建立在**同一条全周期日收益序列**上，
每个年段首日沿用上一交易日的净值作分母，跨年那一天只算一次。

返回码（验收口径）::

    0  每年 |残差| ≤ 0.01pp 且逐年连乘 vs 全窗口 gap ≤ 1e-3pp
    3  恒等式破了（残差超阈值 / 某日退化无法分解）或 dump 缺一臂（含两臂日期集不一致）
    1  用法/文件问题（文件缺失、JSON 坏、字段缺失、非正净值、日期乱序）

用法::

    python scripts/year_attr_guard.py                  # 人读表格
    python scripts/year_attr_guard.py --json           # 机器可喂巡检
    python scripts/year_attr_guard.py --dump X.json    # 换一份 dump 复核

刻意不做的：不复核 dump 里 ``meta.attribution`` 自报的那几个累计数——那是
**日收益算术和口径**（cash −54.57 / nav −74.23 / 差 −19.66），与本文连乘口径
（−56.39 / −76.79 / −46.78）不是同一把尺，只在 ``dump_meta`` 里如实打印、不据此判 rc。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DUMP = PROJECT_ROOT / "data" / "logs" / "q387_b020_engine.json"

RESIDUAL_TOL_PP = 0.01   # 每年 |残差| 上限（pp）
CHAIN_TOL_PP = 1e-3      # 逐年连乘 vs 全窗口倍数差上限（pp）
EXPOSURE_FLOOR = 0.02     # e 低于此值，u 记 0（与 research/sizing_fuse_ab.py 一致）
DEGENERATE_FLOOR = 1e-9   # 当日 gross ≤ 此值无法做倍数分解，判恒等式破
ARMS = ("cash", "nav")


class GuardError(Exception):
    """文件读不了 / JSON 坏 / 字段结构不对——rc=1，不猜。"""


class MissingArm(GuardError):
    """dump 只有一臂——rc=3，属于「恒等式根本无从谈起」。"""


def _iso_day(value: Any) -> str:
    """把 '2023-01-05 00:00:00' / '20230105' / datetime 一律折成 YYYY-MM-DD。"""
    s = str(value)
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) < 8:
        raise GuardError(f"日期读不出来：{value!r}")
    return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"


def arm_series(rows: Any, arm: str) -> list[tuple[str, float, float]]:
    """把某一臂的 daily_nav 折成 [(日期, 当日收益, 当日敞口)]。

    校验：净值必须为正、现金必须非负且不高于净值（敞口 ∈ [0,1]）、日期严格递增。
    任何一条不满足都判 rc=1（文件坏了），不静默跳过——跳过就会把收益吃掉。
    """
    if not isinstance(rows, list) or not rows:
        raise GuardError(f"navs.{arm} 不是非空列表")
    out: list[tuple[str, float, float]] = []
    prev_day = ""
    prev_nav: float | None = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or "nav" not in row:
            raise GuardError(f"navs.{arm}[{i}] 缺 nav 字段")
        try:
            day = _iso_day(row["date"])
            nav = float(row["nav"])
            cash = float(row.get("cash") or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise GuardError(f"navs.{arm}[{i}] 字段读不出来：{exc}") from exc
        if not math.isfinite(nav) or not math.isfinite(cash):
            raise GuardError(f"navs.{arm}[{i}] 出现 NaN/Inf")
        if nav <= 0:
            raise GuardError(f"navs.{arm}[{i}] {day} 净值非正：{nav}")
        if cash < 0 or cash > nav:
            raise GuardError(f"navs.{arm}[{i}] {day} 现金 {cash} 不在 [0, {nav}] 内")
        if prev_day and day <= prev_day:
            raise GuardError(f"navs.{arm} 日期非严格递增：{prev_day} → {day}")
        ret = (nav / prev_nav - 1.0) if prev_nav else 0.0
        exposure = 1.0 - cash / nav
        out.append((day, ret, exposure))
        prev_day, prev_nav = day, nav
    return out


def dual_arms(dump: Any) -> tuple[dict, dict]:
    """从 dump 取两臂日收益映射；缺臂抛 MissingArm（rc=3）。"""
    if not isinstance(dump, dict) or not isinstance(dump.get("navs"), dict):
        raise GuardError("dump 缺 navs 对象")
    navs = dump["navs"]
    missing = [a for a in ARMS if a not in navs]
    if missing:
        raise MissingArm(f"dump 缺臂：{','.join(missing)}")
    maps = {}
    for arm in ARMS:
        maps[arm] = {d: (r, e) for d, r, e in arm_series(navs[arm], arm)}
    return maps["cash"], maps["nav"]


def decompose_year(c_map: dict, n_map: dict, dates: Sequence[str]) -> dict[str, Any]:
    """单年倍数顺序分解；残差 = 相对差 − 敞口 − 选股 − 交互（必须为 0）。"""
    m_expo = 1.0
    m_sele = 1.0
    w_cash = 1.0
    w_nav = 1.0
    base_c = 1.0
    mid = 1.0
    expo_sum = 0.0
    sele_sum = 0.0
    c_sum = 0.0
    n_sum = 0.0
    degenerate: list[str] = []
    avg_e_c = 0.0
    avg_e_n = 0.0
    for d in dates:
        r_c, e_c = c_map[d]
        r_n, e_n = n_map[d]
        u_c = r_c / e_c if e_c >= EXPOSURE_FLOOR else 0.0
        u_n = r_n / e_n if e_n >= EXPOSURE_FLOOR else 0.0
        expo_sum += 0.5 * (e_n - e_c) * (u_n + u_c)
        sele_sum += 0.5 * (e_n + e_c) * (u_n - u_c)
        c_sum += r_c
        n_sum += r_n
        w_cash *= 1.0 + r_c
        w_nav *= 1.0 + r_n
        base_c = 1.0 + r_c
        mid = 1.0 + e_n * u_c
        if base_c <= DEGENERATE_FLOOR or mid <= DEGENERATE_FLOOR:
            degenerate.append(d)      # 不静默跳过，由调用方判 rc=3
            continue
        m_expo *= mid / base_c
        m_sele *= (1.0 + r_n) / mid
        avg_e_c += e_c
        avg_e_n += e_n
    n_days = len(dates)
    denom = n_days - len(degenerate)
    wealth_ratio = (w_nav / w_cash) if w_cash > 0 else float("nan")
    expo = (m_expo - 1.0) * 100.0
    sele = (m_sele - 1.0) * 100.0
    inter = (m_expo - 1.0) * (m_sele - 1.0) * 100.0
    rel_diff = (wealth_ratio - 1.0) * 100.0
    residual = rel_diff - expo - sele - inter
    return {
        "days": n_days,
        "cash_pct": (w_cash - 1.0) * 100.0,
        "nav_pct": (w_nav - 1.0) * 100.0,
        "rel_diff_pct": rel_diff,
        "exposure_pct": expo,
        "selection_pct": sele,
        "interaction_pct": inter,
        "residual_pct": residual,
        "exposure_mult": m_expo,
        "selection_mult": m_sele,
        "wealth_ratio": wealth_ratio,
        "avg_cash_exposure_pct": (avg_e_c / denom * 100.0) if denom else 0.0,
        "avg_nav_exposure_pct": (avg_e_n / denom * 100.0) if denom else 0.0,
        "degenerate_days": degenerate,
        # 线性日收益空间的恒等式误差（pp）：r_n − r_c = 敞口线性项 + 选股线性项
        "linear_identity_gap_pp": ((n_sum - c_sum) - (expo_sum + sele_sum)) * 100.0,
    }


def audit_dump(dump: Any, source: str = "") -> dict[str, Any]:
    """整份 dump 的分年复算。返回结果字典，``rc`` 已按验收口径判好。"""
    problems: list[str] = []
    try:
        c_map, n_map = dual_arms(dump)
    except MissingArm as exc:
        return {"rc": 3, "source": source, "problems": [str(exc)], "years": [],
                "overall": {}, "missing_years": [], "date_mismatch": {}}
    except GuardError as exc:
        return {"rc": 1, "source": source, "problems": [str(exc)], "years": [],
                "overall": {}, "missing_years": [], "date_mismatch": {}}

    cash_only = sorted(set(c_map) - set(n_map))
    nav_only = sorted(set(n_map) - set(c_map))
    if cash_only or nav_only:
        problems.append(
            f"两臂日期集不一致：仅 cash {len(cash_only)} 天、仅 nav {len(nav_only)} 天"
        )

    common = sorted(set(c_map) & set(n_map))
    if not common:
        return {"rc": 3, "source": source, "problems": problems + ["两臂无共同交易日"],
                "years": [], "overall": {}, "missing_years": [], "date_mismatch": {}}

    years = sorted({d[:4] for d in common})
    missing_years = [{"year": y, "only": "cash"} for y in sorted({d[:4] for d in c_map} - set(years))]
    missing_years += [{"year": y, "only": "nav"} for y in sorted({d[:4] for d in n_map} - set(years))]
    if missing_years:
        problems.append(f"有年份只有单臂：{missing_years}")

    rows: list[dict[str, Any]] = []
    chain_cash = 1.0
    chain_nav = 1.0
    chain_ratio = 1.0
    degenerate_all: list[str] = []
    for y in years:
        sub = [d for d in common if d[:4] == y]
        attr = decompose_year(c_map, n_map, sub)
        attr["year"] = y
        rows.append(attr)
        degenerate_all.extend(attr["degenerate_days"])
        chain_cash *= 1.0 + attr["cash_pct"] / 100.0
        chain_nav *= 1.0 + attr["nav_pct"] / 100.0
        chain_ratio *= attr["wealth_ratio"]

    overall = decompose_year(c_map, n_map, common)
    max_residual = max((abs(r["residual_pct"]) for r in rows), default=0.0)
    chain_gap_pp = max(
        abs(chain_cash - (1.0 + overall["cash_pct"] / 100.0)),
        abs(chain_nav - (1.0 + overall["nav_pct"] / 100.0)),
        abs(chain_ratio - overall["wealth_ratio"]),
    ) * 100.0

    if degenerate_all:
        problems.append(
            f"{len(degenerate_all)} 个交易日净值退化（gross ≤ {DEGENERATE_FLOOR:g}），"
            f"倍数分解不成立：{degenerate_all[:5]}"
        )
    if max_residual > RESIDUAL_TOL_PP:
        problems.append(
            f"分年残差超线：max |residual| = {max_residual:.6f}pp > {RESIDUAL_TOL_PP}pp"
        )
    if chain_gap_pp > CHAIN_TOL_PP:
        problems.append(
            f"逐年连乘 vs 全窗口 gap 超线：{chain_gap_pp:.6f}pp > {CHAIN_TOL_PP}pp"
        )

    # problems 里只剩「恒等式/结构」类：残差超线、连乘 gap、退化日、缺年、两臂日期不一致
    rc = 3 if problems else 0

    meta = dump.get("meta") if isinstance(dump, dict) else None
    meta_attr = (meta or {}).get("attribution") if isinstance(meta, dict) else None
    meta_gap: dict[str, float] = {}
    if isinstance(meta_attr, dict):
        # 仅信息输出：自报值与序列复算差多少 pp（历史上有过滞后一轮的字段，不判 rc）
        for key, got in (("cash_cum_pct", overall["cash_pct"]),
                         ("nav_cum_pct", overall["nav_pct"]),
                         ("diff_cum_pct", overall["rel_diff_pct"]),
                         ("exposure_pct", overall["exposure_pct"]),
                         ("selection_pct", overall["selection_pct"])):
            if isinstance(meta_attr.get(key), (int, float)):
                meta_gap[key] = round(float(got) - float(meta_attr[key]), 4)
    return {
        "rc": rc,
        "source": source,
        "days": len(common),
        "years": [_round_row(r) for r in rows],
        "overall": _round_row(overall),
        "missing_years": missing_years,
        "date_mismatch": {"cash_only": cash_only, "nav_only": nav_only},
        "degenerate_days": degenerate_all,
        "max_residual_pp": max_residual,
        "chain_gap_pp": chain_gap_pp,
        "thresholds": {"residual_pp": RESIDUAL_TOL_PP, "chain_gap_pp": CHAIN_TOL_PP},
        "problems": problems,
        "dump_meta": {
            "days": (meta or {}).get("days"),
            "start": (meta or {}).get("start"),
            "end": (meta or {}).get("end"),
            "attribution": meta_attr,
            "series_vs_meta_pp": meta_gap,
        },
    }


def _round_row(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k] = v
        elif isinstance(v, float):
            out[k] = round(v, 6)
        else:
            out[k] = v
    return out


def render(result: dict[str, Any]) -> str:
    """人读表：分年一行一年 + 汇总行 + 问题清单。"""
    lines = [
        f"| 年 | 交易日 | cash% | nav% | 相对差pp | 敞口pp | 选股pp | 交互pp | 残差pp | 敞口倍数 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["years"]:
        lines.append(
            f"| {r['year']} | {r['days']} | {r['cash_pct']:.2f} | {r['nav_pct']:.2f} | "
            f"{r['rel_diff_pct']:.2f} | {r['exposure_pct']:.2f} | {r['selection_pct']:.2f} | "
            f"{r['interaction_pct']:.2f} | {r['residual_pct']:.6f} | {r['exposure_mult']:.4f} |"
        )
    o = result["overall"]
    lines.append(
        f"| 全窗 | {o['days']} | {o['cash_pct']:.2f} | {o['nav_pct']:.2f} | "
        f"{o['rel_diff_pct']:.2f} | {o['exposure_pct']:.2f} | {o['selection_pct']:.2f} | "
        f"{o['interaction_pct']:.2f} | {o['residual_pct']:.6f} | {o['exposure_mult']:.4f} |"
    )
    lines.append("")
    lines.append(
        f"逐年连乘 vs 全窗口：gap {result['chain_gap_pp']:.6f}pp"
        f"（阈值 {result['thresholds']['chain_gap_pp']}pp）；"
        f"max |残差| {result['max_residual_pp']:.6f}pp"
        f"（阈值 {result['thresholds']['residual_pp']}pp）"
    )
    for p in result["problems"]:
        lines.append(f"- PROBLEM {p}")
    meta = result.get("dump_meta") or {}
    if meta.get("attribution"):
        lines.append(f"- 说明：dump.meta.attribution（不参与 rc）= {meta['attribution']}")
        if meta.get("series_vs_meta_pp"):
            lines.append(
                "- 复算（连乘）− 自报 meta（算术和口径，不参与 rc）= "
                f"{meta['series_vs_meta_pp']}"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="分年归因守卫：dump→分年表，断言残差 0 / 连乘一致")
    ap.add_argument("--dump", default=str(DEFAULT_DUMP), help="双臂逐日净值 dump（JSON）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON（含 rc）")
    args = ap.parse_args(argv)

    path = Path(args.dump)
    try:
        dump = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"INPUT_ERROR 文件不存在：{path}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError) as exc:
        print(f"INPUT_ERROR {exc}", file=sys.stderr)
        return 1

    result = audit_dump(dump, source=str(path))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"rc={result['rc']} days={result.get('days', 0)} years={len(result['years'])}")
        print(render(result))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
