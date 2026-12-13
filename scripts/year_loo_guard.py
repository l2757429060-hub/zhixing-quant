"""scripts/year_loo_guard.py — 逐年集中度护栏（q-730）。

q-411 `reports/yearly_stability_2026.json/.md` 与 q-435
`reports/leave_one_year_out_2026.json/.md` 已经进了 GOAL §6 的护栏位置：
「整窗 +7.69% 主要靠 2024」「剔掉 2024 就转负」这两句话能不能引用，都要先过它们。
本脚本**不重跑回测、不读价格面板**，只做一件事——把两份 JSON 的原始字段
（port_return / bench_return / alpha / t / n_months / turnover / delta_pp）按公开口径
复算一遍，再与两份 md 里印着的数字逐项对账。差 > 0.01pp（DRIFT_PP）算漂移，rc=1；
结构缺年、缺表、gate 不一致同样算失败。

口径写死在这里，不做事后调参（与 q-411/q-435 的生产脚本一致）：
- 逐年超额 = 算术差 ``(port_return - bench_return)*100``，不是几何比；
- 年化超额 = 月度超额均值*12（``alpha_power.alpha_stats`` 的算术年化）；
- 成本拖累 = 该年换手*16bp：``turnover*cost_bp/1e4*100``；
- 2024 占比分母 = **所有正年超额之和**（含只有 1 个月的残月年，报告 43.6% 按此口径）；
- 3 年滚动窗符号 = ``alpha_annual`` 正负，不看 t；
- 整窗月数**由 ``meta.window`` 推导**（q-740）：含起始月，结束月只有覆盖到当月最后一天才计入，
  所以 2021-12-01~2026-12-04 得 2021:1 / 2022-2025:12 / 2026:11 = 60 个月；
  LOO 剩余月数 + 被剔年月数与整窗的缺口 ∈ {0,1}（跨年被剔处丢 ≤1 个边界月），
  不再依赖任何年份→月数的写死表（换窗口/跨年起始都不会 KeyError）；
- 只有 1 个月的残月年归附录，其余归主表（年份表同样来自窗口推导）；
- 权重固定等权：``top_n`` 只数门票，单票 1/top_n。

用法::

    .venv\\Scripts\\python.exe scripts\\year_loo_guard.py
    .venv\\Scripts\\python.exe scripts\\year_loo_guard.py --dry-run   # 只打印不写 md
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YEARLY_JSON = PROJECT_ROOT / "reports" / "yearly_stability_2026.json"
DEFAULT_LOO_JSON = PROJECT_ROOT / "reports" / "leave_one_year_out_2026.json"
DEFAULT_YEARLY_MD = PROJECT_ROOT / "reports" / "yearly_stability_2026.md"
DEFAULT_LOO_MD = PROJECT_ROOT / "reports" / "leave_one_year_out_2026.md"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "year_loo_guard_2026.md"
DEFAULT_JSON_OUT = PROJECT_ROOT / "reports" / "year_loo_guard_2026.json"

DRIFT_PP = 0.01          # 验收线：与报告既有数字差 > 0.01pp 标漂移
TOL_JSON = 1e-6          # 同一批浮点的内部恒等式
TOL_T = 1e-2             # md 的 t 只印 2 位
TOL_TURN = 1e-2
TOL_COST = 1e-3
TOL_RATIO = 1e-4         # alpha_annual = mean_monthly*12（mean 印到 6 位）
DAYS_PER_YEAR = 243.0
COSTS_BP = 16.0


class GuardError(Exception):
    """输入读不了 / 表头找不到 / 窗口推不出月数——直接判失败，不猜。"""


# ---------------------------------------------------------------- 窗口推导
_YM_RE = re.compile(r"^(\d{4})-(\d{1,2})(?:-(\d{1,2}))?")


def _ymd(value: str) -> tuple[int, int, int]:
    """'2021-12-01' / '2021-12'（日缺省为 1）→ (年, 月, 日)；读不出就报错。"""
    m = _YM_RE.match(str(value).strip())
    if not m:
        raise GuardError(f"窗口日期读不出（要 YYYY-MM-DD）：{value!r}")
    y, mo = int(m.group(1)), int(m.group(2))
    day = int(m.group(3)) if m.group(3) else 1
    if not 1 <= mo <= 12:
        raise GuardError(f"窗口月份越界：{value!r}")
    if not 1 <= day <= calendar.monthrange(y, mo)[1]:
        raise GuardError(f"窗口日越界：{value!r}")
    return y, mo, day


def window_months(window: Sequence[str]) -> dict[int, int]:
    """按 ``meta.window`` 推导各年覆盖的整月数，**不看年份写死表**。

    口径：含起始月；结束月只有覆盖到当月最后一天才计入（不满整月不计，
    与 q-411 把 2026-12-04 那天算作残月、整窗仍报 60 个月一致）。
    例：2021-12-01~2026-12-04 → {2021: 1, 2022: 12, ..., 2025: 12, 2026: 11}，合计 60。
    """
    if not window or len(window) != 2:
        raise GuardError(f"meta.window 需要 [起, 止] 两个日期，实际 {list(window or [])}")
    sy, sm, _ = _ymd(window[0])
    ey, em, ed = _ymd(window[1])
    span = (ey - sy) * 12 + (em - sm)
    if span < 0:
        raise GuardError(f"meta.window 结束早于开始：{list(window)}")
    end_full_month = ed == calendar.monthrange(ey, em)[1]
    total = span + (1 if end_full_month else 0)
    if total <= 0:
        raise GuardError(f"meta.window 不足一个整月：{list(window)}")
    out: dict[int, int] = {}
    base = sy * 12 + (sm - 1)
    for i in range(total):
        y = (base + i) // 12
        out[y] = out.get(y, 0) + 1
    return dict(sorted(out.items()))


def years_split(months_by_year: Mapping[int, int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(主表年, 附录年)：只有 1 个月的残月年归附录，其余归主表——年份不写死。"""
    primary = tuple(y for y, m in sorted(months_by_year.items()) if int(m) > 1)
    appendix = tuple(y for y, m in sorted(months_by_year.items()) if int(m) == 1)
    return primary, appendix


# ---------------------------------------------------------------- 复算口径
def arithmetic_excess_pp(port_return: float, bench_return: float) -> float:
    """报告口径的「超额(算术)」：组合年收益 − 基准年收益，单位 pp。"""
    return (float(port_return) - float(bench_return)) * 100.0


def geometric_excess_pp(port_return: float, bench_return: float) -> float | None:
    """对照口径（仅用于量化两种口径的差，不入断言）：(1+p)/(1+b) − 1。"""
    if 1.0 + float(bench_return) <= 0:
        return None
    return ((1.0 + float(port_return)) / (1.0 + float(bench_return)) - 1.0) * 100.0


def equal_weight_return(member_returns: Sequence[float]) -> float:
    """等权组合收益 = 成员收益算术均值；空组合直接报错，不返回 0 冒充。"""
    if not member_returns:
        raise ValueError("空组合没有收益")
    return sum(float(r) for r in member_returns) / len(member_returns)


def annualize_monthly(mean_monthly: float | None) -> float | None:
    """算术年化：月均 * 12（不是 (1+m)^12-1，后者会把差距写进结论）。"""
    return None if mean_monthly is None else float(mean_monthly) * 12.0


def turnover_annual(turnover: float, n_days: int,
                    days_per_year: float = DAYS_PER_YEAR) -> float | None:
    if not n_days:
        return None
    return float(turnover) * days_per_year / float(n_days)


def delta_pp(alpha_after: float | None, full_alpha: float | None) -> float | None:
    """剔除法表格的「相对整窗变化」：换成基准后的年化 − 整窗年化，单位 pp。"""
    if alpha_after is None or full_alpha is None:
        return None
    return (float(alpha_after) - float(full_alpha)) * 100.0


def share_of_positive_years(years: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """最高年份占「全部正年超额之和」的比例；分母含 2021（与 q-411 一致）。"""
    rows = [y for y in years if y.get("excess_pp") is not None]
    pos = [y for y in rows if y["excess_pp"] > 0]
    total = float(sum(y["excess_pp"] for y in pos))
    top = max(rows, key=lambda y: y["excess_pp"]) if rows else None
    return {
        "year": None if top is None else int(top["year"]),
        "max_pp": None if top is None else float(top["excess_pp"]),
        "positive_sum_pp": total,
        "share": (float(top["excess_pp"]) / total) if (top and total > 0) else None,
        "n_positive": len(pos),
    }


def months_slack(n_months_remaining: int, removed_year: int,
                 months_by_year: Mapping[int, int]) -> int:
    """剩余月数 + 该年覆盖月数 与整窗月数的缺口；月表由 ``window_months`` 推导。

    剔除类方法自带 ≤1 个边界月损耗，所以合法值只有 0/1；缺口为负说明「剩余」比窗口还多，
    那是账错了，必须判失败。被剔年份不在窗口覆盖范围内直接报错，不兜 0。
    """
    if int(removed_year) not in months_by_year:
        raise GuardError(f"被剔年份 {removed_year} 不在 meta.window 覆盖的年表 {sorted(months_by_year)} 里")
    total = sum(int(m) for m in months_by_year.values())
    return total - (int(n_months_remaining) + int(months_by_year[int(removed_year)]))


def months_gap_ok(slack: int) -> bool:
    """缺口只允许 0（附录残月年）或 1（跨年剔除法丢一个边界月）。"""
    return 0 <= int(slack) <= 1


def minimal_flip(combos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """从 31 个子集里复算「最小剔除集合就让年化转负」：先比年数，再比 alpha。"""
    flips = [c for c in combos
             if c.get("alpha_annual") is not None and c["alpha_annual"] <= 0]
    if not flips:
        return {"found": False, "min_size": None, "subsets": []}
    size = min(len(c["removed"]) for c in flips)
    subs = [c for c in flips if len(c["removed"]) == size]
    subs.sort(key=lambda c: c["alpha_annual"])
    return {"found": True, "min_size": size, "subsets": subs}


# ---------------------------------------------------------------- md 解析
_NUM_RE = re.compile(r"^([+-])?(\d+(?:\.\d+)?)(%|pp)?$")


def parse_num(cell: str) -> float | None:
    """'+16.68pp' / '-14.58%' / '1.000' / '59' → float（% 与 pp 同为百分点数）。"""
    t = (cell or "").strip().replace(",", "")
    if not t:
        return None
    m = _NUM_RE.match(t)
    if not m:
        return None
    v = float(m.group(2))
    return -v if m.group(1) == "-" else v


def parse_md_tables(text: str) -> list[list[list[str]]]:
    """把 md 里连续的 '|' 行切成表（保留表头，丢掉 |---| 分隔行）。"""
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
                continue
            cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def pick_table(tables: Sequence[list[list[str]]], *prefixes: str) -> list[list[str]]:
    """按表头前缀认表（表头在 [0] 行，返回含表头的整表）。"""
    for tb in tables:
        if len(tb[0]) < len(prefixes):
            continue
        if all(tb[0][i].startswith(p) for i, p in enumerate(prefixes)):
            return tb
    raise GuardError(f"找不到表头 {prefixes}")


def md_rows(tb: Sequence[list[str]]) -> list[list[str]]:
    """去掉表头行。"""
    return [list(r) for r in tb[1:]]


# ---------------------------------------------------------------- 对账
class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.issues: list[str] = []
        self.geo: list[dict[str, Any]] = []

    def chk(self, group: str, label: str, expected: Any, got: Any,
            tol: float | None, unit: str = "pp", note: str = "") -> bool:
        ok = False
        diff = None
        if tol is None:
            ok = expected == got
        elif isinstance(expected, (int, float)) and isinstance(got, (int, float)):
            diff = abs(float(got) - float(expected))
            ok = diff <= tol
        self.checks.append({"group": group, "label": label, "expected": expected,
                            "got": got, "diff": diff, "tol": tol, "unit": unit,
                            "ok": ok, "note": note})
        return ok

    def issue(self, text: str) -> None:
        if text not in self.issues:
            self.issues.append(text)

    def failed(self) -> list[dict[str, Any]]:
        return [c for c in self.checks if not c["ok"]]

    def ok(self) -> bool:
        return not self.issues and not self.failed()


def _md_claim(pattern: str, text: str, label: str, a: Audit) -> float | None:
    m = re.search(pattern, text)
    if not m:
        a.issue(f"MISSING_CLAIM: md 里找不到「{label}」")
        return None
    try:
        return float(m.group(1))
    except (TypeError, ValueError):
        return None


def audit(yearly: dict[str, Any], loo: dict[str, Any],
          yearly_md: str, loo_md: str) -> dict[str, Any]:
    a = Audit()
    try:
        yt = parse_md_tables(yearly_md)
        lt = parse_md_tables(loo_md)
        y_main = pick_table(yt, "年份")
        y_swap = pick_table(yt, "被换掉的年份")
        y_drop = pick_table(yt, "剔掉的年份")
        y_roll = pick_table(yt, "窗口")
        l_main = pick_table(lt, "被剔除年份", "该年归属")
        l_min = pick_table(lt, "最小剔除集合")
        l_sig = pick_table(lt, "被剔除年份", "面向上")
        l_combo = pick_table(lt, "剔除集合")
    except GuardError as exc:
        a.issue(str(exc))
        return {"ok": False, "audit": a, "year_rows": []}

    # --- 口径对齐：两份 JSON 的 meta 必须是同一段回测
    for key in ("window", "n_codes", "top_n", "period", "n_days",
                "rebalances", "costs_bp", "oos_start", "promotion_allowed"):
        a.chk("meta", f"两份 JSON meta.{key} 一致",
              yearly["meta"].get(key), loo["meta"].get(key), None, "eq")
    top_n, n_codes = yearly["meta"].get("top_n"), yearly["meta"].get("n_codes")
    a.chk("weight", f"top_n 为正且不超过池子（等权只数门票，池内 {n_codes} 只）",
          True, isinstance(top_n, int) and 0 < top_n <= (n_codes or 0), None, "bool")
    a.chk("weight", "成本口径 = 16bp 双边（成本拖累按此折算）",
          COSTS_BP, float(yearly["meta"].get("costs_bp", [0, 0])[-1]), None, "bp")

    # --- 窗口推导（q-740）：整窗月数与各年月数只看 meta.window，不看年份写死表
    try:
        mb = window_months(yearly["meta"].get("window") or [])
    except GuardError as exc:
        a.issue(f"WINDOW:{exc}")
        mb = {}
    total_months = sum(mb.values())
    primary_years, appendix_years = years_split(mb)
    a.chk("window", "meta.window 推导的整窗月数 == 落盘 full.n_months",
          total_months, loo.get("full", {}).get("n_months"), None, "count",
          note=f"window={yearly['meta'].get('window')}")
    for y, m in mb.items():
        a.chk("window", f"{y} 覆盖整月数在 1..12", True, 1 <= int(m) <= 12, None, "bool",
              note=f"months={m}")
    meta_primary = loo["meta"].get("years_primary")
    if meta_primary is not None:
        a.chk("window", "meta.years_primary == 窗口推导的主表年（非单月残月年）",
              list(primary_years), [int(y) for y in meta_primary], None, "eq")

    years_y = {int(r["year"]): r for r in yearly["years"] if r.get("excess_pp") is not None}
    years_l = {int(r["year"]): r for r in loo["years"] if r.get("excess_pp") is not None}
    md_main = {int(parse_num(r[0])): r for r in md_rows(y_main) if parse_num(r[0])}
    md_loo = {int(parse_num(r[0])): r for r in md_rows(l_main) if parse_num(r[0])}

    # --- 缺年护栏：两份 JSON + 两张年表 + 两张剔除法表都要有窗口里的主表年
    swap_years = {int(s["year"]) for s in yearly["ablate_swap"]}
    drop_years = {int(s["year"]) for s in yearly["ablate_drop"]}
    loo_rows = {int(r["removed"][0]): r for r in loo["loo"] if len(r.get("removed", [])) == 1}
    for y in primary_years:
        for where, have in (("yearly.years", years_y), ("loo.years", years_l),
                            ("yearly.md", md_main), ("loo.md", md_loo),
                            ("ablate_swap", swap_years), ("ablate_drop", drop_years),
                            ("loo", loo_rows)):
            if y not in have:
                a.issue(f"MISSING_YEAR:{y}:{where}")

    # --- 逐年：算术差复算 + 四份落盘逐项对账
    year_rows: list[dict[str, Any]] = []
    for y in appendix_years + primary_years:
        ry, rl = years_y.get(y), years_l.get(y)
        if not ry or not rl:
            continue
        x = arithmetic_excess_pp(ry["port_return"], ry["bench_return"])
        g = geometric_excess_pp(ry["port_return"], ry["bench_return"])
        a.geo.append({"year": y, "arithmetic_pp": x, "geometric_pp": g,
                      "gap_pp": None if g is None else x - g})
        a.chk("year", f"{y} 算术差复算 == yearly JSON excess_pp",
              ry["excess_pp"], x, TOL_JSON)
        a.chk("year", f"{y} 算术差复算 == loo JSON excess_pp",
              rl["excess_pp"], x, TOL_JSON)
        a.chk("year", f"{y} 两份 JSON 的 excess_pp 一致",
              ry["excess_pp"], rl["excess_pp"], TOL_JSON)
        if y in md_main:
            row = md_main[y]
            a.chk("year", f"{y} md 组合收益", ry["port_return"] * 100, parse_num(row[2]), DRIFT_PP, "%")
            a.chk("year", f"{y} md 基准收益", ry["bench_return"] * 100, parse_num(row[3]), DRIFT_PP, "%")
            a.chk("year", f"{y} md 超额(算术)", ry["excess_pp"], parse_num(row[4]), DRIFT_PP)
            a.chk("year", f"{y} md 该年换手", ry["turnover"], parse_num(row[5]), TOL_TURN, "turnover")
            a.chk("year", f"{y} md 成本拖累", ry["cost_drag_pp"], parse_num(row[6]), DRIFT_PP)
            a.chk("year", f"{y} 归属一致", ry["segment"], row[1], None, "eq")
        if y in md_loo:
            a.chk("year", f"{y} loo md 该年超额", rl["excess_pp"], parse_num(md_loo[y][2]), DRIFT_PP)
            a.chk("year", f"{y} loo md 该年归属", rl["segment"], md_loo[y][1], None, "eq")
        # 恒等式：成本拖累 = 换手*16bp；年条数拼满整窗
        a.chk("year", f"{y} 成本拖累 == 换手*16bp",
              round(float(ry["turnover"]) * float(COSTS_BP) / 1e4 * 100, 4),
              ry["cost_drag_pp"], TOL_COST, "pp")
        year_rows.append({"year": y, "json_y": ry["excess_pp"], "json_l": rl["excess_pp"],
                          "md_y": parse_num(md_main[y][4]) if y in md_main else None,
                          "md_l": parse_num(md_loo[y][2]) if y in md_loo else None,
                          "geo_gap": None if g is None else x - g})
    a.chk("year", "各年 n_days 之和 == meta.n_days",
          yearly["meta"]["n_days"], sum(r["n_days"] for r in yearly["years"]), None, "days")
    a.chk("year", "两份 JSON 各年 n_days 一致",
          [r["n_days"] for r in yearly["years"]], [r["n_days"] for r in loo["years"]], None, "eq")

    # --- 集中度：2024 占比（分母=正年之和，含 2021）
    sh = share_of_positive_years(list(years_y.values()))
    a.chk("share", "最高年份 == max_year.year", yearly["max_year"]["year"], sh["year"], None, "eq")
    a.chk("share", "最高年份超额 == max_year.excess_pp",
          yearly["max_year"]["excess_pp"], sh["max_pp"], TOL_JSON)
    a.chk("share", "占比复算 == JSON share", yearly["max_year"]["share_of_positive_year_sum"],
          sh["share"], TOL_RATIO, "ratio")
    m = re.search(r"占全部正超额年份之和的 \*\*([\d.]+)%\*\*", yearly_md)
    if m:
        a.chk("share", "占比复算 == md 43.6%", float(m.group(1)), (sh["share"] or 0) * 100, DRIFT_PP, "%")
    else:
        a.issue("MISSING_CLAIM: md 里找不到 2024 占比的 43.6%")
    a.chk("share", "正年个数（含 2021 单月年）", 4, sh["n_positive"], None, "count")

    # --- 3 年滚动窗：符号 + md 数字 + 「几个 ≤0」的句子
    md_roll = {r[0]: r for r in md_rows(y_roll)}
    nonpositive = 0
    for r in yearly["rolling"]:
        label = r["label"]
        sign = 1 if (r["alpha_annual"] or 0) > 0 else (-1 if (r["alpha_annual"] or 0) < 0 else 0)
        a.chk("roll", f"{label} 符号为正", 1, sign, None, "sign")
        nonpositive += 1 if sign <= 0 else 0
        if label in md_roll:
            row = md_roll[label]
            a.chk("roll", f"{label} md 组合收益", r["port_return"] * 100, parse_num(row[1]), DRIFT_PP, "%")
            a.chk("roll", f"{label} md 基准收益", r["bench_return"] * 100, parse_num(row[2]), DRIFT_PP, "%")
            a.chk("roll", f"{label} md 年化超额", (r["alpha_annual"] or 0) * 100, parse_num(row[3]), DRIFT_PP)
            a.chk("roll", f"{label} md t", r["t_stat"], parse_num(row[4]), TOL_T, "t")
            a.chk("roll", f"{label} md 月数", r["n_months"], parse_num(row[5]), None, "count")
        else:
            a.issue(f"MISSING_ROW: md 滚动表缺 {label}")
        arith = (r["port_return"] - r["bench_return"]) > 0
        a.chk("roll", f"{label} 年化符号与算术差同向", arith, sign > 0, None, "bool")
    md_np = _md_claim(r"(\d+)\s*个年化超额\s*≤0", yearly_md, "滚动窗 ≤0 个数", a)
    if md_np is not None:
        a.chk("roll", "≤0 的滚动窗个数 == md 句子", int(md_np), nonpositive, None, "count")

    # --- 剔除法①：换基准（ablate_swap）→ 报告第二节
    md_swap = {int(parse_num(r[0])): r for r in md_rows(y_swap) if parse_num(r[0])}
    full_alpha = float(yearly["gate"]["got"]["alpha_16"])
    for s in yearly["ablate_swap"]:
        y = int(s["year"])
        a.chk("swap", f"{y} delta_pp 恒等式", delta_pp(s["alpha_after"], full_alpha),
              s["delta_pp"], TOL_COST)
        if y in md_swap:
            a.chk("swap", f"{y} md 换后年化", (s["alpha_after"] or 0) * 100,
                  parse_num(md_swap[y][1]), DRIFT_PP)
            a.chk("swap", f"{y} md 换后 t", s["t_after"], parse_num(md_swap[y][2]), TOL_T, "t")
            a.chk("swap", f"{y} md 变化 pp", s["delta_pp"], parse_num(md_swap[y][3]), DRIFT_PP)
        else:
            a.issue(f"MISSING_ROW: md 换基准表缺 {y}")

    # --- LOO 主表 + 与 yearly ablate_drop 交叉
    md_drop = {int(parse_num(r[0])): r for r in md_rows(y_drop) if parse_num(r[0])}
    drop_y = {int(s["year"]): s for s in yearly["ablate_drop"]}
    for r in loo["loo"]:
        if not r.get("primary"):
            continue
        y = int(r["removed"][0])
        year_excess = years_l[y]["excess_pp"]
        a.chk("loo", f"{y} 方向标签 == 该年超额符号",
              "正年" if year_excess > 0 else "负年", r["direction"], None, "eq")
        a.chk("loo", f"{y} delta_pp 恒等式", delta_pp(r["alpha_annual"], full_alpha),
              r["delta_pp"], TOL_COST)
        a.chk("loo", f"{y} alpha_annual == mean_monthly*12",
              annualize_monthly(r.get("mean_monthly")), r["alpha_annual"], TOL_RATIO, "ratio")
        a.chk("loo", f"{y} 年化换手 == 剩余换手*243/n_days",
              r["turnover_annual"], turnover_annual(r["turnover"], r["n_days"]), TOL_TURN)
        try:
            slack = months_slack(r["n_months"], y, mb)
            gap_ok = months_gap_ok(slack)
        except GuardError as exc:
            a.issue(f"WINDOW:{exc}")
            slack, gap_ok = None, False
        a.chk("loo", f"{y} 剩余+被剔月数 = 整窗 {total_months}（缺口 0/1 边界损耗）",
              True, gap_ok, None, "bool", note=f"slack={slack}")
        if y in drop_y:
            d = drop_y[y]
            a.chk("loo", f"{y} 与 yearly ablate_drop alpha 一致（容差 0.002）",
                  d["alpha_after"], r["alpha_annual"], 2e-3, "ratio")
            a.chk("loo", f"{y} 与 yearly ablate_drop t 一致（容差 0.005）",
                  d["t_after"], r["t_stat"], 5e-3, "t")
        if y in md_drop:
            a.chk("loo", f"{y} md 剔除后年化", (r["alpha_annual"] or 0) * 100,
                  parse_num(md_drop[y][1]), DRIFT_PP)
            a.chk("loo", f"{y} md 剔除后 t", r["t_stat"], parse_num(md_drop[y][2]), TOL_T, "t")
            a.chk("loo", f"{y} md 剩余月数", r["n_months"], parse_num(md_drop[y][3]), None, "count")
        else:
            a.issue(f"MISSING_ROW: md 留一年表缺 {y}")
        if y in md_loo:
            row = md_loo[y]
            a.chk("loo", f"{y} loo md 剩余月数", r["n_months"], parse_num(row[3]), None, "count")
            a.chk("loo", f"{y} loo md 剔除后年化", (r["alpha_annual"] or 0) * 100,
                  parse_num(row[4]), DRIFT_PP)
            a.chk("loo", f"{y} loo md t", r["t_stat"], parse_num(row[5]), TOL_T, "t")
            a.chk("loo", f"{y} loo md 剩余换手(总)", r["turnover"], parse_num(row[6]), TOL_TURN)
            a.chk("loo", f"{y} loo md 剩余换手(年化)", r["turnover_annual"], parse_num(row[7]), TOL_TURN)
            a.chk("loo", f"{y} loo md 相对整窗", r["delta_pp"], parse_num(row[8]), DRIFT_PP)

    # 附录残月年：不进主表，但表里应有，且剩余月数 = 整窗月数 − 该年覆盖月数
    for y in appendix_years:
        if y in loo_rows:
            a.chk("loo", f"{y} 附录剩余月数 = {total_months} - {mb[y]}（只剔残月年）",
                  total_months - mb[y], loo_rows[y]["n_months"], None, "count")
        else:
            a.issue(f"MISSING_YEAR:{y}:loo")

    # --- 子集：2^主表年 - 1 组、排序、最小翻负集、md 前 12 行
    combos = loo["combos"]
    expect_combos = 2 ** len(primary_years) - 1
    a.chk("combo", f"子集个数 = 2^{len(primary_years)}-1 = {expect_combos}",
          expect_combos, len(combos), None, "count")
    alphas = [c["alpha_annual"] for c in combos if c["alpha_annual"] is not None]
    a.chk("combo", "子集按年化超额升序", True, alphas == sorted(alphas), None, "bool")
    a.chk("combo", "min_flip.found 与子集复算一致", loo["min_flip"]["found"],
          minimal_flip(combos)["found"], None, "eq")
    mf = minimal_flip(combos)
    if mf["found"] and loo["min_flip"].get("subsets"):
        a.chk("combo", "最小翻负集 == JSON min_flip 首选",
              loo["min_flip"]["subsets"][0]["removed"], mf["subsets"][0]["removed"], None, "eq")
        a.chk("combo", "最小翻负集 alpha 一致",
              loo["min_flip"]["subsets"][0]["alpha_annual"], mf["subsets"][0]["alpha_annual"], TOL_JSON)
    md_min = md_rows(l_min)
    if md_min:
        a.chk("combo", "md 最小剔除集合 = 2022,2024", "2022,2024", md_min[0][0], None, "eq")
        a.chk("combo", "md 最小剔除集 alpha", (mf["subsets"][0]["alpha_annual"] or 0) * 100,
              parse_num(md_min[0][1]), DRIFT_PP)
        a.chk("combo", "md 最小剔除集 t", mf["subsets"][0]["t_stat"],
              parse_num(md_min[0][2]), TOL_T, "t")
        a.chk("combo", "md 最小剔除集剩余月数", mf["subsets"][0]["n_months"],
              parse_num(md_min[0][3]), None, "count")
        a.chk("combo", "md 最小剔除集剩余换手", mf["subsets"][0]["turnover"],
              parse_num(md_min[0][4]), TOL_TURN)
    for i, c in enumerate(combos[:12]):
        rows = md_rows(l_combo)
        if i >= len(rows):
            a.issue(f"MISSING_ROW: md 子集表只印了 {len(rows)} 行")
            break
        key = ",".join(str(x) for x in c["removed"])
        a.chk("combo", f"md 子集第 {i + 1} 行集合", key, rows[i][0], None, "eq")
        a.chk("combo", f"md 子集第 {i + 1} 行月数", c["n_months"], parse_num(rows[i][1]), None, "count")
        a.chk("combo", f"md 子集第 {i + 1} 行 alpha", (c["alpha_annual"] or 0) * 100,
              parse_num(rows[i][2]), DRIFT_PP)
        a.chk("combo", f"md 子集第 {i + 1} 行 t", c["t_stat"], parse_num(rows[i][3]), TOL_T, "t")
        a.chk("combo", f"md 子集第 {i + 1} 行换手", c["turnover"], parse_num(rows[i][4]), TOL_TURN)
    n_claim = _md_claim(r"共\s*(\d+)\s*个子集", loo_md, "子集总数", a)
    if n_claim is not None:
        a.chk("combo", "子集总数 == md 句子", int(n_claim), len(combos), None, "count")

    # --- 守门与整窗
    for name, doc in (("yearly", yearly), ("loo", loo)):
        gate = doc["gate"]
        a.chk("gate", f"{name} gate.ok", True, gate["ok"], None, "bool")
        a.chk("gate", f"{name} alpha_0 got == expected",
              gate["expected"]["alpha_0"], gate["got"]["alpha_0"], TOL_JSON, "ratio")
        a.chk("gate", f"{name} alpha_16 got == expected",
              gate["expected"]["alpha_16"], gate["got"]["alpha_16"], TOL_JSON, "ratio")
        a.chk("gate", f"{name} t_16 got == expected",
              gate["expected"]["t_16"], gate["got"]["t_16"], 5e-3, "t")
        a.chk("gate", f"{name} turnover got == expected",
              gate["expected"]["turnover"], gate["got"]["turnover"], 1e-3, "turnover")
    a.chk("gate", "整窗 alpha_16pp == alpha_16*100",
          round(full_alpha * 100, 3), yearly["full"]["alpha_16pp"], TOL_COST)
    a.chk("gate", f"整窗月数 = meta.window 推导的 {total_months}",
          total_months, loo["full"]["n_months"], None, "count")
    a.chk("gate", "整窗年化换手 == 换手/5（1215/243）",
          loo["full"]["turnover_annual"],
          turnover_annual(loo["full"]["turnover"], yearly["meta"]["n_days"]), TOL_TURN)
    a.chk("gate", "两份 JSON 整窗 alpha_16pp 一致",
          yearly["full"]["alpha_16pp"], loo["full"]["alpha_16pp"], TOL_COST)
    a.chk("gate", "两份 JSON 整窗 t_16 一致",
          yearly["full"]["t_16"], loo["full"]["t_16"], TOL_T)
    a.chk("gate", "xcheck_q411.ok", True, loo["xcheck_q411"]["ok"], None, "bool")
    for c in loo["xcheck_q411"]["checks"]:
        a.chk("gate", f"xcheck {c['year']} matched", True, c["matched"], None, "bool")

    return {"ok": a.ok(), "audit": a, "year_rows": year_rows,
            "months_by_year": mb, "total_months": total_months,
            "primary_years": primary_years, "appendix_years": appendix_years}


def render(result: dict[str, Any], inputs: dict[str, str]) -> str:
    a: Audit = result["audit"]
    failed = a.failed()
    pp_diffs = [c["diff"] for c in a.checks
                if c["diff"] is not None and c["unit"] in ("pp", "%")]
    max_pp = max(pp_diffs, default=0.0)
    max_drift = max((c["diff"] for c in failed if c["diff"] is not None), default=0.0)

    def _fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:+.4f}" if abs(v) < 100 else f"{v:.1f}"
        return str(v)

    lines = [
        "# 逐年集中度护栏：两份 JSON 复算对账（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts\\year_loo_guard.py`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}｜"
        f"漂移线 DRIFT_PP={DRIFT_PP}pp｜只读两份 JSON + 两份 md，不重跑回测、不动 `strategy/`",
        f"> 输入：{inputs['yearly_json']}、{inputs['loo_json']}、{inputs['yearly_md']}、{inputs['loo_md']}",
        f"> 机器可读：{_md_path(inputs.get('json_out') or str(DEFAULT_JSON_OUT))}"
        "（ok/rc/检查计数/失败明细/max_pp_drift，与本节同一次 audit 生成）",
        "",
        "## 一、结论",
        "",
        f"- 检查 **{len(a.checks)}** 项：PASS **{len(a.checks) - len(failed)}** / FAIL **{len(failed)}**；"
        f"结构问题 **{len(a.issues)}** 处 → **{'PASS' if result['ok'] else 'FAIL'}**。",
        f"- 百分点类检查最大偏差 **{max_pp:.4f}pp**（验收线 {DRIFT_PP}pp）；"
        f"失败项最大偏差 {max_drift:.4f}。" + ("逐年算术超额、2024 占比、3 年滚动窗符号与两份报告逐项一致。"
                                              if result["ok"] else "见第五节失败清单。"),
        "- 口径锁：超额取**算术差**（组合年收益−基准年收益），年化取**月均*12**；"
        f"占比分母为全部正年超额之和（含残月年）。",
        (f"- 窗口自适配：整窗月数由 `meta.window` 推导 = "
         + "、".join(f"{y}:{m}" for y, m in (result.get('months_by_year') or {}).items())
         + f" = **{result.get('total_months', 0)}** 个月；主表年 {list(result.get('primary_years') or [])}、"
         f"残月年 {list(result.get('appendix_years') or [])}，不看年份写死表。"
         if result.get("months_by_year") else "- 窗口自适配：`meta.window` 推不出月数，见第五节。"),
        "",
        "## 二、逐年对账（附录残月年 + 主表年，pp）",
        "",
        "| 年份 | yearly JSON | loo JSON | yearly md | loo md | 与 md 最大差 | 几何口径差(仅参照) |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in result.get("year_rows", []):
        def _f(v: float | None, fmt: str = "+.2f") -> str:
            return "—" if v is None else format(v, fmt)
        md_vals = [v for v in (row["md_y"], row["md_l"]) if v is not None]
        worst = max((abs(v - row["json_y"]) for v in md_vals), default=0.0)
        lines.append(
            f"| {row['year']} | {_f(row['json_y'])} | {_f(row['json_l'])} | "
            f"{_f(row['md_y'])} | {_f(row['md_l'])} | {worst:.4f} | "
            f"{_f(row['geo_gap'])} |")
    lines += [
        "",
        "- 几何差 = 算术差 − `(1+组合)/(1+基准)−1`；两份报告全部按算术口径印数，"
        "本护栏锁算术，几何口径只用于量化两个口径的差（单年可达几 pp，不可混用）。",
        "",
        "## 三、集中度与滚动窗",
        "",
    ]
    share_checks = [c for c in a.checks if c["group"] == "share"]
    for c in share_checks:
        lines.append(f"- {c['label']}：{_fmt(c['got'])}（期望 {_fmt(c['expected'])}，{'PASS' if c['ok'] else 'FAIL'}）")
    roll_checks = [c for c in a.checks if c["group"] == "roll" and c["label"].endswith(("符号为正", "同向", "个数 == md 句子"))]
    for c in roll_checks:
        lines.append(f"- {c['label']}：{_fmt(c['got'])}（{'PASS' if c['ok'] else 'FAIL'}）")
    lines += [
        "",
        "## 四、留一年与子集",
        "",
    ]
    loo_primary = [c for c in a.checks if c["group"] == "loo"]
    lines.append(f"- LOO 主表对账 {len(loo_primary)} 项，FAIL {sum(1 for c in loo_primary if not c['ok'])} 项。")
    combo_checks = [c for c in a.checks if c["group"] == "combo"]
    lines.append(f"- 子集对账 {len(combo_checks)} 项，FAIL {sum(1 for c in combo_checks if not c['ok'])} 项。")
    lines += ["", "## 五、失败清单", ""]
    if not failed and not a.issues:
        lines.append("- 无。")
    for c in failed:
        lines.append(f"- FAIL｜{c['label']}｜期望 {_fmt(c['expected'])} / 实得 {_fmt(c['got'])}"
                     + (f"｜差 {c['diff']:.4f}{c['unit']}" if c["diff"] is not None else ""))
    for it in a.issues:
        lines.append(f"- STRUCT｜{it}")
    lines += [
        "",
        "## 六、局限",
        "",
        "- 本护栏只证明「两份 JSON 与两份 md 自洽且按同一口径印数」，**不重算回测本身**；"
        "名单/调仓/成本若有上游改动，需重跑 q-411/q-435 后本护栏会立刻报漂移。",
        "- 逐年算术超额受一年一遇行情影响大（单年 ±20pp 都出现过），对账一致不等于 alpha 稳定；"
        "`promotion_allowed=false`，不得对外表述「可实盘/可盈利」。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- 机器可读输出（q-741）
JSON_SCHEMA = "year_loo_guard/1"
PP_UNITS = ("pp", "%")   # 只有百分点类才进 max_pp_drift；t/days/ratio 的 diff 量纲不同


def _r(v: Any) -> Any:
    """浮点统一截到 6 位，JSON 里不留 0.029999999999999805 这种噪声。"""
    return round(float(v), 6) if isinstance(v, float) else v


def _md_path(p: str | Path) -> str:
    """md 里印相对仓库根的路径（绝对路径不便于读、也不便于跨机器复核）。"""
    try:
        return Path(str(p)).resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(p)


def max_pp_drift(result: dict[str, Any]) -> float:
    """百分点类检查的最大偏差（含 PASS/FAIL），验收线是 DRIFT_PP。"""
    a: Audit = result["audit"]
    return max((c["diff"] for c in a.checks
                if c["diff"] is not None and c["unit"] in PP_UNITS), default=0.0)


def build_json_report(result: dict[str, Any], inputs: Mapping[str, str],
                      generated_at: str | None = None) -> dict[str, Any]:
    """把一次 ``audit()`` 的结果压成机器可读 dict——**同一份 Audit 对象**，不重算。"""
    a: Audit = result["audit"]
    failed = a.failed()
    by_group: dict[str, dict[str, int]] = {}
    for c in a.checks:
        b = by_group.setdefault(c["group"], {"total": 0, "pass": 0, "fail": 0})
        b["total"] += 1
        b["pass" if c["ok"] else "fail"] += 1
    return {
        "schema": JSON_SCHEMA,
        "generated_at": generated_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "python scripts/year_loo_guard.py",
        "ok": bool(result["ok"]),
        "rc": 0 if result["ok"] else 1,
        "drift_line_pp": DRIFT_PP,
        "inputs": dict(inputs),
        "checks": {"total": len(a.checks),
                   "pass": len(a.checks) - len(failed),
                   "fail": len(failed),
                   "by_group": dict(sorted(by_group.items()))},
        "failures": [{"group": c["group"], "label": c["label"], "expected": _r(c["expected"]),
                      "got": _r(c["got"]), "diff": _r(c["diff"]), "tol": _r(c["tol"]),
                      "unit": c["unit"], "note": c["note"]} for c in failed],
        "issues": list(a.issues),
        "max_pp_drift": round(max_pp_drift(result), 6),
        "max_fail_drift": round(max((c["diff"] for c in failed if c["diff"] is not None),
                                    default=0.0), 6),
        "years": [{"year": r["year"], "yearly_json_pp": _r(r["json_y"]),
                   "loo_json_pp": _r(r["json_l"]), "yearly_md_pp": _r(r["md_y"]),
                   "loo_md_pp": _r(r["md_l"]), "geo_gap_pp": _r(r["geo_gap"])}
                  for r in result.get("year_rows", [])],
        "window": {"months_by_year": {str(k): int(v) for k, v in
                                      (result.get("months_by_year") or {}).items()},
                   "total_months": int(result.get("total_months") or 0),
                   "primary_years": [int(y) for y in (result.get("primary_years") or [])],
                   "appendix_years": [int(y) for y in (result.get("appendix_years") or [])]},
    }


def write_json_report(path: str | Path, report: Mapping[str, Any]) -> Path:
    """写 UTF-8 明文 JSON（中文不转义）；父目录不存在就建。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=False) + "\n",
                 encoding="utf-8")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="逐年集中度护栏：两份 JSON 复算对账")
    ap_.add_argument("--yearly-json", default=str(DEFAULT_YEARLY_JSON))
    ap_.add_argument("--loo-json", default=str(DEFAULT_LOO_JSON))
    ap_.add_argument("--yearly-md", default=str(DEFAULT_YEARLY_MD))
    ap_.add_argument("--loo-md", default=str(DEFAULT_LOO_MD))
    ap_.add_argument("--out", default=str(DEFAULT_OUT))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON_OUT),
                     help="机器可读结果（与 md 同一次 audit；默认 reports/year_loo_guard_2026.json）")
    ap_.add_argument("--dry-run", action="store_true", help="只打印，不写 md/json")
    args = ap_.parse_args(argv)

    try:
        yearly = json.loads(Path(args.yearly_json).read_text(encoding="utf-8"))
        loo = json.loads(Path(args.loo_json).read_text(encoding="utf-8"))
        yearly_md = Path(args.yearly_md).read_text(encoding="utf-8")
        loo_md = Path(args.loo_md).read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError) as exc:
        print(f"INPUT_ERROR {exc}", file=sys.stderr)
        return 2

    result = audit(yearly, loo, yearly_md, loo_md)
    a: Audit = result["audit"]
    failed = a.failed()
    print(f"checks={len(a.checks)} pass={len(a.checks) - len(failed)} fail={len(failed)} "
          f"issues={len(a.issues)} rc={0 if result['ok'] else 1}")
    for c in failed:
        d = "" if c["diff"] is None else f" diff={c['diff']:.4f}{c['unit']}"
        print(f"FAIL {c['label']} expected={c['expected']} got={c['got']}{d}")
    for it in a.issues:
        print(f"STRUCT {it}")

    inputs = {"yearly_json": args.yearly_json, "loo_json": args.loo_json,
              "yearly_md": args.yearly_md, "loo_md": args.loo_md,
              "json_out": args.json_out}
    if not args.dry_run:
        out = Path(args.out)
        out.write_text(render(result, inputs), encoding="utf-8")
        print(f"WROTE {out}")
        # 同一个 result（同一次 audit）再压成 json：两边计数天然同源，不重算
        write_json_report(args.json_out, build_json_report(result, inputs))
        print(f"WROTE_JSON {args.json_out}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
