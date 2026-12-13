#!/usr/bin/env python3
"""scripts/sizing_exposure_cap_probe.py — cash/nav 口径逐日敞口上限实测（q-729；只读 dump）

要回答的问题：b-020 说「cash 口径单仓 10% 剩余现金，10 仓合计上限 65.13%」，
但五年 dump 里只有两个聚合数（均敞口 48.67% / 80.13%），没人逐日看过分布。
本脚本只读 `data/logs/q387_b020_engine.json` 的 `navs` 序列（每天 `nav` 与 `cash`），
按 `exposure = (nav - cash) / nav` 逐日算敞口，输出 max / p99 / p95 / 均 / 中位 / min，
并核验两件事：

1. **cash 臂的 65.13% 是不是硬上限**——注意 65.13%（`1 - 0.9^10`）是「同一天从同一笔
   现金里连开 10 仓」的**建仓成本上限**，不是收盘市值上限；收盘敞口会因当日浮盈高于它。
   脚本对每个越界日做归因：现金没动 → 纯市值漂移（`mtm_only`）；现金减少 → 给出
   成本口径上界 `(nav_prev - cash_now) / nav_prev`（`deploy`，无同日卖出时成立）。
2. **nav 臂是否真能打到 ~100%**——max 与 ≥99% 的天数。

**不重跑引擎**：只 `open(dump, "r")` 读 JSON，不 import `backtest.engine`、不写 dump、
不写台账。脚本跑完会复核 dump 的 size/mtime 没变（rc），测试里另有哈希级只读断言。

用法：

    python scripts/sizing_exposure_cap_probe.py                  # 默认读五年 dump，JSON 打到 stdout
    python scripts/sizing_exposure_cap_probe.py --dump other.json
    python scripts/sizing_exposure_cap_probe.py --out reports/sizing_exposure_cap_2026.json

退出码：

    0  全部核验通过（含 cash 越界日全部可归因）
    1  核验不通过（序列不对齐 / 越界日归因不了 / nav 没打到 99% / 均值对不上报告）
    2  dump 不存在或结构不对（不能静默当「敞口 0 正常」）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DUMP = "data/logs/q387_b020_engine.json"
ARMS: tuple[str, ...] = ("cash", "nav")

POSITIONS = 10
POSITION_FRACTION = 0.10
CAP_PCT = (1 - (1 - POSITION_FRACTION) ** POSITIONS) * 100  # 65.1322%
TOUCH_PCT = 99.0
CASH_EPS = 0.01  # 元；小于一分钱视为「现金没动」

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_BAD_DUMP = 2


def single_day_build_cap(positions: int = POSITIONS,
                         fraction: float = POSITION_FRACTION) -> float:
    """同一天从一笔现金里连开 N 仓、每仓取剩余现金的 f，累计投入占初始现金的比例。

    第 k 仓投入 f·(1-f)^(k-1)，N 仓求和 = 1 - (1-f)^N；N=10, f=0.10 → 65.1322%。
    """
    if positions < 1 or not 0 < fraction < 1:
        raise ValueError(f"positions/fraction 非法：{positions!r}/{fraction!r}")
    return (1 - (1 - fraction) ** positions) * 100


def exposure_pct(nav: float, cash: float) -> float:
    """收盘敞口（%）= 持仓市值 / 总净值。nav<=0 或 cash 超出 [0, nav] 直接报错，不夹逼。"""
    nav = float(nav)
    cash = float(cash)
    if not (nav > 0):
        raise ValueError(f"nav 非正：{nav!r}")
    if cash < -CASH_EPS or cash > nav + CASH_EPS:
        raise ValueError(f"cash 越界：cash={cash!r} nav={nav!r}")
    return (nav - min(max(cash, 0.0), nav)) / nav * 100


def quantile(values: Sequence[float], q: float) -> float:
    """线性插值分位数（与 numpy 默认 linear 一致），输入不必有序。"""
    if not values:
        raise ValueError("空序列没有分位数")
    if not 0 <= q <= 1:
        raise ValueError(f"q 越界：{q!r}")
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """一组逐日敞口的分布摘要。"""
    if not values:
        raise ValueError("空序列没有摘要")
    return {
        "days": len(values),
        "max_pct": round(max(values), 6),
        "p99_pct": round(quantile(values, 0.99), 6),
        "p95_pct": round(quantile(values, 0.95), 6),
        "mean_pct": round(statistics.fmean(values), 6),
        "median_pct": round(quantile(values, 0.50), 6),
        "min_pct": round(min(values), 6),
        "days_ge_cap": sum(1 for v in values if v >= CAP_PCT),
        "days_ge_99": sum(1 for v in values if v >= TOUCH_PCT),
        "days_ge_60": sum(1 for v in values if v >= 60.0),
    }


def yearly_view(bars: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """按自然年给 max/均，五年窗口里哪几年顶到上限一眼可见。"""
    buckets: dict[str, list[float]] = {}
    for bar in bars:
        buckets.setdefault(bar["date"][:4], []).append(bar["exposure"])
    return {
        year: {"max_pct": round(max(vals), 4), "mean_pct": round(statistics.fmean(vals), 4),
               "days": len(vals)}
        for year, vals in sorted(buckets.items())
    }


def _series(dump: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    navs = dump.get("navs")
    if not isinstance(navs, dict) or arm not in navs:
        raise ValueError(f"dump 缺 navs[{arm!r}]")
    raw = navs[arm]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"navs[{arm!r}] 不是非空列表")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or "date" not in item or "nav" not in item or "cash" not in item:
            raise ValueError(f"navs[{arm!r}] 行缺 date/nav/cash：{item!r}")
        out.append({
            "date": str(item["date"])[:10],
            "nav": float(item["nav"]),
            "cash": float(item["cash"]),
            "exposure": exposure_pct(item["nav"], item["cash"]),
        })
    for prev, cur in zip(out, out[1:]):
        if cur["date"] <= prev["date"]:
            raise ValueError(f"navs[{arm!r}] 日期不严格递增：{prev['date']} → {cur['date']}")
    return out


def attribute_exceedances(bars: Sequence[dict[str, Any]],
                          cap_pct: float = CAP_PCT) -> list[dict[str, Any]]:
    """收盘敞口 ≥ 建仓上限的每一天，判断是「现金没动、纯浮盈」还是「当天又买了」。

    对现金减少的日子给出成本口径上界：`(nav_prev - cash_now) / nav_prev`。
    若当天同时有卖出，`cash_now` 含卖出回款，这个值仍只是近似上界（脚本在报告里标注）；
    现金完全没动的日子不需要近似——同现金、净值涨，敞口只可能来自市值漂移。
    """
    out: list[dict[str, Any]] = []
    for i in range(1, len(bars)):
        cur = bars[i]
        prev = bars[i - 1]
        if cur["exposure"] < cap_pct:
            continue
        cash_delta = cur["cash"] - prev["cash"]
        row: dict[str, Any] = {
            "date": cur["date"],
            "exposure_pct": round(cur["exposure"], 4),
            "prev_exposure_pct": round(prev["exposure"], 4),
            "cash_delta": round(cash_delta, 2),
            "nav_delta_pct": round((cur["nav"] / prev["nav"] - 1) * 100, 4),
        }
        if abs(cash_delta) <= CASH_EPS:
            row["kind"] = "mtm_only"
            row["excess_pp"] = round(cur["exposure"] - cap_pct, 4)
        else:
            row["kind"] = "deploy"
            row["deploy_pct_of_prev_nav"] = round(-cash_delta / prev["nav"] * 100, 4)
            row["cost_basis_bound_pct"] = round((prev["nav"] - cur["cash"]) / prev["nav"] * 100, 4)
            row["bound_under_cap"] = row["cost_basis_bound_pct"] <= cap_pct + 0.01
        out.append(row)
    return out


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_payload(dump_path: Path, cap_pct: float = CAP_PCT) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读 dump → 分布 + 越界归因 + 核验清单。返回 (payload, checks)。"""
    stat_before = dump_path.stat()
    digest_before = _digest(dump_path)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    if not isinstance(dump, dict) or "navs" not in dump:
        raise ValueError("dump 不是含 navs 的对象")

    series = {arm: _series(dump, arm) for arm in ARMS}
    align_ok = all(len(series[arm]) == len(series["cash"]) for arm in ARMS) and \
        all(a["date"] == b["date"] for a, b in zip(series["cash"], series["nav"]))

    payload: dict[str, Any] = {
        "dump": str(dump_path),
        "dump_at": dump.get("at"),
        "meta": {k: dump.get("meta", {}).get(k) for k in
                 ("start", "end", "codes", "universe", "grid", "days", "strategies", "fuse_override")},
        "cap_pct": round(cap_pct, 4),
        "cap_formula": "1 - 0.9^10",
        "arms": {},
        "cap_exceedances": {},
        "yearly": {},
    }
    checks: list[dict[str, Any]] = []

    for arm in ARMS:
        bars = series[arm]
        payload["arms"][arm] = summarize([b["exposure"] for b in bars])
        payload["arms"][arm]["first_date"] = bars[0]["date"]
        payload["arms"][arm]["last_date"] = bars[-1]["date"]
        payload["yearly"][arm] = yearly_view(bars)

    cash_bars = series["cash"]
    nav_bars = series["nav"]
    exceed = attribute_exceedances(cash_bars, cap_pct)
    payload["cap_exceedances"] = {
        "count": len(exceed),
        "days": exceed,
        "all_attributed": all(r["kind"] == "mtm_only" or r.get("bound_under_cap") for r in exceed),
    }

    # 与 q-387 合并报告的两行聚合数对账（dump 自带 rows）
    row_means = {}
    for row in dump.get("rows", []):
        if isinstance(row, dict) and row.get("sizing") in ARMS:
            row_means[row["sizing"]] = row.get("avg_exposure_pct")

    checks.append({"name": "aligned_days", "ok": align_ok and len(cash_bars) >= 1000,
                   "detail": f"cash={len(cash_bars)} nav={len(nav_bars)} 日期逐条对齐={align_ok}"})
    in_range = all(0.0 - 1e-6 <= b["exposure"] <= 100.0 + 1e-6
                   for arm in ARMS for b in series[arm])
    checks.append({"name": "exposure_in_range", "ok": in_range, "detail": "所有逐日敞口落在 [0, 100]%"})
    cash_stats = payload["arms"]["cash"]
    checks.append({"name": "cash_p99_under_cap", "ok": cash_stats["p99_pct"] <= cap_pct,
                   "detail": f"p99={cash_stats['p99_pct']:.4f}% ≤ {cap_pct:.4f}%"})
    checks.append({"name": "cash_exceedances_attributed",
                   "ok": bool(payload["cap_exceedances"]["all_attributed"]),
                   "detail": f"{len(exceed)} 天越界；全部可归因={payload['cap_exceedances']['all_attributed']}"})
    nav_stats = payload["arms"]["nav"]
    checks.append({"name": "nav_touches_100",
                   "ok": nav_stats["max_pct"] >= TOUCH_PCT and nav_stats["days_ge_99"] >= 1,
                   "detail": f"max={nav_stats['max_pct']:.4f}%｜≥99% 共 {nav_stats['days_ge_99']} 天"})
    means_ok = all(abs(payload["arms"][arm]["mean_pct"] - float(row_means[arm])) <= 0.01
                   for arm in ARMS if row_means.get(arm) is not None)
    checks.append({"name": "mean_matches_q387_report", "ok": means_ok,
                   "detail": f"probe cash={payload['arms']['cash']['mean_pct']:.4f} nav={payload['arms']['nav']['mean_pct']:.4f}"
                             f"｜rows cash={row_means.get('cash')} nav={row_means.get('nav')}"})

    stat_after = dump_path.stat()
    untouched = (stat_before.st_size == stat_after.st_size
                 and stat_before.st_mtime_ns == stat_after.st_mtime_ns
                 and digest_before == _digest(dump_path))
    checks.append({"name": "dump_read_only", "ok": untouched,
                   "detail": f"size={stat_after.st_size} mtime_ns={stat_after.st_mtime_ns} sha256={digest_before[:12]}"})
    payload["checks"] = checks
    payload["ok"] = all(c["ok"] for c in checks)
    payload["notes"] = [
        "敞口 = (nav - cash) / nav，收盘口径；nav/cash 直接取自 dump 的 navs，不重跑引擎。",
        "65.13% 是建仓成本上限（同日连开 10 仓、每仓剩余现金 10%），不是收盘市值上限；"
        "现金没动的越界日只能来自浮盈（mtm_only）。",
        "deploy 日的 cost_basis_bound_pct 假设当天没有卖出；同现金口径下卖出会抬高 cash_now、压低该上界，"
        "所以它只是近似上界，报告里按此读。",
    ]
    return payload, checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cash/nav 口径逐日敞口上限实测（只读 dump）")
    parser.add_argument("--dump", default=DEFAULT_DUMP, help=f"五年 dump 路径（默认 {DEFAULT_DUMP}）")
    parser.add_argument("--cap", type=float, default=CAP_PCT, help=f"建仓上限（默认 {CAP_PCT:.4f}%%）")
    parser.add_argument("--out", default=None, help="把完整 payload 另存为 JSON（默认只打 stdout）")
    args = parser.parse_args(argv)

    dump_path = Path(args.dump)
    if not dump_path.exists():
        print(f"BAD_DUMP: 找不到 {dump_path}", file=sys.stderr)
        return EXIT_BAD_DUMP
    try:
        payload, checks = build_payload(dump_path, args.cap)
    except (ValueError, OSError) as exc:
        print(f"BAD_DUMP: {exc}", file=sys.stderr)
        return EXIT_BAD_DUMP

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return EXIT_OK if payload["ok"] else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
