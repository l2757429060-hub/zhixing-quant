"""q-733 forward 池新鲜度：目标交易日有当日 bar 的票 vs production 300 池。

背景（GOAL.md §4）：A 级证据的唯一入口是 forward ledger 的真实前瞻记录，而一份
前瞻快照只有在「池内票的日线已经到目标交易日」时才可能按当日价成交。12-07 22:30
首条快照就是被 `archive_not_found` 拦下的（当日日线只有 23/5192）。之后每份快照落盘
前都需要一个可机器判定的前置门：**这 300 只里有多少只真的拿到了当日 bar、能不能下单**。

本脚本把这条判据固化下来：

1. 池 = `factor_discovery.evaluator.load_universe(300)`（生产同款 00/30/60/68 四板均衡，
   与 q-387 全池回测同一加载路径）；pandas 不可用时退回同算法的 stdlib 复刻（seed=42）。
2. 快照 = `reports/daily_rows_snapshot/<as_of>.json`（每只票 rows/first/last）。
3. 交叉后按目标交易日分桶：fresh（last == 目标日）/ prev（落后 1 个交易日）/
   stale（落后 >= 2 个交易日）/ missing（快照无这只票或读取失败）。
4. 「能否按当日价下单」判据：**last bar 日期 == 目标交易日 且 该 bar 非停牌**
   （停牌的口径：成交量或成交额 <= 0，例如 000004 那种 amount 恒 0 的退市残档）。
5. 退出码：0 = 池内全部可下单；1 = 部分可下单；3 = 无判据（空快照/空池/目标日非交易日）
   或全 stale（整池不可下单，forward 应阻断）。

用法::

    python scripts/forward_universe_freshness.py --snapshot reports/daily_rows_snapshot/2026-12-08.json
    python scripts/forward_universe_freshness.py --md reports/forward_universe_freshness_2026.md \
        --json data/logs/forward_universe_freshness_2026.json

脚本是只读的：不写 data/、不改 strategy/、不重抓日线。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    latest_completed_trading_day,
    trading_days_between,
)

POOL_SIZE = 300
BUCKETS = ("fresh", "prev", "stale", "missing")


# ---------------------------------------------------------------- 池
def load_production_pool(n: int = POOL_SIZE, data_dir: str | Path = "data") -> tuple[list[str], str]:
    """生产同款 300 池；返回 (codes, 来源说明)。

    优先用 `factor_discovery.evaluator.load_universe`（唯一真值）；它所在的包
    顶部 import 了 pandas，当前 ops 用的解释器不一定装，所以退回同算法的纯 stdlib
    复刻，并在来源字段里写明用了哪一路，别让读者误以为走了另一套抽样。
    """
    try:
        from factor_discovery.evaluator import load_universe  # noqa: WPS433

        return list(load_universe(n, str(data_dir))), "factor_discovery.evaluator.load_universe"
    except ImportError:
        return _pool_replica(n, data_dir), "stdlib_replica(evaluator.load_universe, seed=42)"


def _pool_replica(n: int, data_dir: str | Path) -> list[str]:
    """与 evaluator.load_universe 等价：按板块均衡抽样，seed=42，最后排序去重截断。"""
    names_path = Path(data_dir) / "stock_names.json"
    if not names_path.exists():
        return []
    codes = sorted(json.loads(names_path.read_text(encoding="utf-8")).keys())
    groups: dict[str, list[str]] = {}
    for code in codes:
        groups.setdefault(code[:2], []).append(code)
    rng = random.Random(42)
    boards = [b for b in ("00", "30", "60", "68") if groups.get(b)]
    per_board = max(1, n // max(1, len(boards)))
    selected: list[str] = []
    leftovers: list[str] = []
    for board in boards:
        pool = groups[board][:]
        rng.shuffle(pool)
        selected.extend(pool[:per_board])
        leftovers.extend(pool[per_board:])
    if len(selected) < n:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: n - len(selected)])
    return sorted(set(selected))[:n]


# ---------------------------------------------------------------- 快照
def load_snapshot(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def snapshot_as_of(snapshot: dict[str, Any]) -> str | None:
    for key in ("generated_at_local", "as_of"):
        value = snapshot.get(key)
        if value:
            return str(value)
    return None


def resolve_target(snapshot: dict[str, Any], override: str | None) -> tuple[str | None, str]:
    """目标交易日 = 快照生成时刻之前「应当已经走完」的最后一个交易日。"""
    if override:
        if not is_trading_day(override):
            return None, f"--target-date {override} 不是交易日"
        return override, "显式指定"
    stamp = snapshot_as_of(snapshot)
    if not stamp:
        return None, "快照缺少 as_of/generated_at_local，无法确定目标交易日"
    try:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None, f"快照时间戳无法解析: {stamp}"
    return latest_completed_trading_day(when).isoformat(), f"由快照时间 {stamp} 推得"


# ---------------------------------------------------------------- 日线末行
def last_bar(csv_path: str | Path) -> dict[str, Any] | None:
    """读 CSV 第二行（文件按日期倒序，第一行=最新 bar）。任何异常都返回 None。"""
    p = Path(csv_path)
    if not p.exists():
        return None
    try:
        with p.open("r", encoding="utf-8-sig") as handle:
            handle.readline()
            line = handle.readline().strip()
    except OSError:
        return None
    if not line:
        return None
    parts = line.split(",")
    if len(parts) < 7:
        return None
    try:
        bar = {
            "date": parts[0],
            "open": float(parts[1]),
            "high": float(parts[2]),
            "low": float(parts[3]),
            "close": float(parts[4]),
            "volume": float(parts[5]),
            "amount": float(parts[6]),
        }
        if len(parts) > 7:
            bar["turnover"] = float(parts[7])
        if len(parts) > 8:
            bar["market_cap"] = float(parts[8])
        return bar
    except ValueError:
        return None


def bar_warnings(bar: dict[str, Any] | None) -> list[str]:
    """当日 bar 的字段级瑕疵（不影响能不能成交，但会让因子缺值）。"""
    if not bar:
        return []
    flags = []
    if "market_cap" in bar and bar["market_cap"] <= 0:
        flags.append("market_cap<=0")
    if bar["high"] == bar["low"]:
        flags.append("一字无振幅")
    return flags


def suspension_reason(bar: dict[str, Any] | None) -> str | None:
    """停牌/不可成交口径：无成交额、无成交量，或一字无振幅且无成交额。"""
    if not bar:
        return "末行 bar 读取失败"
    if bar["volume"] <= 0:
        return "末行成交量为 0"
    if bar["amount"] <= 0:
        return "末行成交额为 0"
    if bar["high"] == bar["low"] and bar["amount"] <= 0:
        return "一字无振幅且无成交额"
    return None


def data_path_for(code: str, data_dir: str | Path) -> Path:
    return Path(data_dir) / code[:2] / f"{code}.csv"


# ---------------------------------------------------------------- 交叉
def classify(
    pool: Sequence[str],
    snapshot: dict[str, Any],
    target: str,
    *,
    data_dir: str | Path = "data",
    check_suspension: bool = True,
    bar_fn: Callable[[str | Path], dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    codes_map = snapshot.get("codes") or {}
    rows: list[dict[str, Any]] = []
    for code in pool:
        entry = codes_map.get(code) if isinstance(codes_map, dict) else None
        last_date = None
        if isinstance(entry, dict) and entry.get("last"):
            last_date = str(entry["last"])[:10]
        row: dict[str, Any] = {"code": code, "last": last_date, "rows": entry.get("rows") if isinstance(entry, dict) else None}

        if not last_date or not _valid_day(last_date):
            row.update(bucket="missing", lag_trading_days=None, tradable=False,
                       reason="快照无这只票或 last 不可解析")
            rows.append(row)
            continue

        lag = trading_days_between(last_date, target)
        if lag < 0:
            row.update(bucket="missing", lag_trading_days=lag, tradable=False,
                       reason=f"last {last_date} 晚于目标交易日 {target}")
            rows.append(row)
            continue
        row["lag_trading_days"] = lag
        row["bucket"] = "fresh" if lag == 0 else ("prev" if lag == 1 else "stale")

        suspended = None
        warnings: list[str] = []
        if check_suspension and lag == 0:
            bar = (bar_fn or last_bar)(data_path_for(code, data_dir))
            suspended = suspension_reason(bar)
            warnings = bar_warnings(bar)
        row["suspended_reason"] = suspended
        row["bar_warnings"] = warnings
        row["file_mtime_day"] = _mtime_day(data_path_for(code, data_dir))
        row["tradable"] = lag == 0 and suspended is None
        row["reason"] = ("可下单" if row["tradable"] else
                         (f"bar 落后 {lag} 个交易日" if lag else suspended))
        rows.append(row)
    return rows


def _valid_day(value: str) -> bool:
    try:
        return is_trading_day(value)
    except (CalendarCoverageError, ValueError):
        return False


def _mtime_day(path: Path) -> str | None:
    """文件最后写入日期：用来区分「全市场批量更新」和「手工/局部补抓」。"""
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d")
    except OSError:
        return None


def summarize(rows: Iterable[dict[str, Any]], pool_size: int, target: str | None,
              snapshot: dict[str, Any], *, pool_source: str, target_reason: str,
              snapshot_path: str | None) -> dict[str, Any]:
    rows = list(rows)
    bucket_counts = Counter(row["bucket"] for row in rows)
    suspended = [row for row in rows if row.get("suspended_reason") and row.get("bucket") == "fresh"]
    tradable = [row for row in rows if row.get("tradable")]
    stale_share = 1 - (len(tradable) / pool_size) if pool_size else 0.0

    dataset_codes = snapshot.get("codes") or {}
    dataset_last = [str(v.get("last"))[:10] for v in dataset_codes.values() if isinstance(v, dict) and v.get("last")]
    dataset_dist = Counter(dataset_last)
    dataset_fresh = dataset_dist.get(target, 0) if target else 0
    target_codes = [code for code, v in dataset_codes.items()
                    if isinstance(v, dict) and str(v.get("last"))[:10] == target] if target else []

    stale_list = sorted(
        (row for row in rows if not row.get("tradable")),
        key=lambda row: (-(row.get("lag_trading_days") or 0), row["code"]),
    )
    mtime_by_bucket = {
        name: Counter(row.get("file_mtime_day") for row in rows if row["bucket"] == name).most_common(3)
        for name in BUCKETS
    }

    return {
        "schema": "forward-universe-freshness/v1",
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "snapshot_path": snapshot_path,
        "snapshot_as_of": snapshot_as_of(snapshot),
        "target_date": target,
        "target_reason": target_reason,
        "pool_size": pool_size,
        "pool_source": pool_source,
        "pool_codes_in_snapshot": sum(1 for row in rows if row["bucket"] != "missing"),
        "bucket_counts": {name: bucket_counts.get(name, 0) for name in BUCKETS},
        "file_mtime_days": mtime_by_bucket,
        "tradable_count": len(tradable),
        "tradable_ratio": round(len(tradable) / pool_size, 4) if pool_size else 0.0,
        "stale_count": len(stale_list),
        "stale_share": round(stale_share, 4),
        "fresh_codes": [
            {"code": row["code"], "last": row["last"], "rows": row.get("rows"),
             "bar_warnings": row.get("bar_warnings") or []}
            for row in rows if row["bucket"] == "fresh"
        ],
        "fresh_but_suspended": [
            {"code": row["code"], "last": row["last"], "reason": row["suspended_reason"]}
            for row in suspended
        ],
        "dataset_scan": {
            "codes": len(dataset_last),
            "last_date_distribution": dataset_dist.most_common(5),
            "codes_on_target_date": dataset_fresh,
            "share_on_target_date": round(dataset_fresh / len(dataset_last), 4) if dataset_last else 0.0,
            "target_prefix_boards": Counter(code[:2] for code in target_codes).most_common(),
        },
        "stale_list": [
            {"code": row["code"], "last": row["last"], "lag_trading_days": row.get("lag_trading_days"),
             "bucket": row["bucket"], "reason": row.get("reason")}
            for row in stale_list
        ],
        "criteria": "last bar 日期 == 目标交易日 且 末行 bar 非停牌（成交量>0 且 成交额>0）",
        "verdict": _verdict(rows, len(tradable), pool_size, target),
    }


def _verdict(rows: list[dict[str, Any]], tradable: int, pool_size: int, target: str | None) -> str:
    if not rows or not pool_size:
        return "NO_BASIS"
    if not target:
        return "NO_BASIS"
    if tradable == 0:
        return "BLOCKED_ALL_STALE"
    if tradable < pool_size:
        return "PARTIAL"
    return "FRESH"


def exit_code(summary: dict[str, Any]) -> int:
    verdict = summary.get("verdict")
    if verdict == "FRESH":
        return 0
    if verdict == "PARTIAL":
        return 1
    return 3


# ---------------------------------------------------------------- 渲染
def render_markdown(summary: dict[str, Any]) -> str:
    target = summary.get("target_date") or "未知"
    counts = summary["bucket_counts"]
    lines = [
        "# forward 池新鲜度：目标交易日当日 bar vs production 300 池",
        "",
        f"- 生成时间：{summary['generated_at_local']}",
        f"- 快照：`{summary.get('snapshot_path')}`（as_of={summary.get('snapshot_as_of')}）",
        f"- 目标交易日：**{target}**（{summary.get('target_reason')}）",
        f"- 池：{summary['pool_size']} 只（{summary['pool_source']}）",
        f"- 结论：**{summary['verdict']}** —— 可下单 {summary['tradable_count']} 只"
        f"（{summary['tradable_ratio']:.2%}），stale {summary['stale_count']} 只"
        f"（{summary['stale_share']:.2%}）",
        "",
        "## 1. 分桶",
        "",
        "| 桶 | 定义 | 只数 |",
        "|---|---|---|",
        f"| fresh | last = {target} | {counts['fresh']} |",
        "| prev | 落后 1 个交易日 | {} |".format(counts["prev"]),
        "| stale | 落后 >= 2 个交易日 | {} |".format(counts["stale"]),
        "| missing | 快照里没有 / last 不可解析 / 晚于目标日 | {} |".format(counts["missing"]),
        "",
        "## 2. 判据",
        "",
        f"{summary['criteria']}。池内票只有同时满足这两条，才认为前瞻日开盘能按当日价挂单；"
        "否则 forward 快照应记为 `archive_not_found` 而不是照常落盘。",
        "",
        "## 3. 数据源整体扫描（分母 = 快照里全部票）",
        "",
        f"- 快照收录 {summary['dataset_scan']['codes']} 只，"
        f"当日 bar 命中 {summary['dataset_scan']['codes_on_target_date']} 只"
        f"（{summary['dataset_scan']['share_on_target_date']:.2%}）",
        f"- 最新日期分布：{summary['dataset_scan']['last_date_distribution']}",
        f"- 当日票按板块前缀：{summary['dataset_scan']['target_prefix_boards']}"
        "（集中在一两个前缀说明是单源局部补抓，不是全市场收盘更新）",
        f"- 池内文件最后写入日期：fresh={summary['file_mtime_days']['fresh']}，"
        f"prev={summary['file_mtime_days']['prev']}"
        "（fresh 与 prev 的写入日不同，说明当日 bar 是另一次单独补抓写进去的）",
        "",
        "## 4. 池内不可下单名单",
        "",
    ]
    fresh = summary["fresh_codes"]
    if fresh:
        lines += ["当日 bar 已到位的票：" + "、".join(
            f"{r['code']}(rows={r['rows']}"
            + (f"；字段瑕疵:{'/'.join(r['bar_warnings'])}" if r.get("bar_warnings") else "")
            + ")" for r in fresh), ""]
    stale_list = summary["stale_list"]
    if stale_list:
        lines += ["| code | last | 落后(交易日) | 桶 | 原因 |", "|---|---|---|---|---|"]
        for row in stale_list[:40]:
            lines.append(f"| {row['code']} | {row['last']} | {row['lag_trading_days']} | "
                         f"{row['bucket']} | {row['reason']} |")
        if len(stale_list) > 40:
            lines.append(f"\n（另有 {len(stale_list) - 40} 只，全量见 JSON `stale_list`）")
    else:
        lines.append("（无：池内全部可下单）")
    if summary["fresh_but_suspended"]:
        lines += ["", "### 当日 bar 存在但停牌/无成交", "", "| code | last | 原因 |", "|---|---|---|"]
        for row in summary["fresh_but_suspended"]:
            lines.append(f"| {row['code']} | {row['last']} | {row['reason']} |")
    lines += ["", "## 5. 退出码", "",
              f"`rc={exit_code(summary)}`（0=全新鲜可下单，1=部分，3=无判据或整池不可下单）", ""]
    lines += ["## 6. 判读（由数字自动生成，不改写）", ""]
    lines += [f"- {item}" for item in _readings(summary)]
    lines.append("")
    return "\n".join(lines)


def _readings(summary: dict[str, Any]) -> list[str]:
    """把汇总数字翻成几句可被反驳的话，避免报告只堆表格不下判断。"""
    out: list[str] = []
    scan = summary["dataset_scan"]
    share = scan["share_on_target_date"]
    target = summary.get("target_date")
    if share < 0.01:
        out.append(f"数据集只有 {scan['codes_on_target_date']}/{scan['codes']}（{share:.2%}）"
                   f"拿到了 {target} 的 bar：这天的日线更新整体没到位，不是个别票的问题。")
    prefixes = scan["target_prefix_boards"]
    if len(prefixes) == 1 and share < 0.5:
        out.append(f"当日票全部落在 {prefixes[0][0]} 前缀（{prefixes[0][1]} 只），"
                   "是单源局部补抓，不能当全市场收盘价使用。")
    fresh_days = {day for day, _ in summary.get("file_mtime_days", {}).get("fresh", []) if day}
    prev_days = {day for day, _ in summary.get("file_mtime_days", {}).get("prev", []) if day}
    if fresh_days and prev_days and not (fresh_days & prev_days):
        out.append(f"当日票的 CSV 最后写入 {sorted(fresh_days)}，落后票停在 {sorted(prev_days)}："
                   "当日 bar 是单独一次补抓写进去的，全市场批量更新并没有发生。")
    if summary["verdict"] == "PARTIAL":
        out.append(f"池内 {summary['pool_size']} 只里只有 {summary['tradable_count']} 只"
                   f"（{summary['tradable_ratio']:.2%}）满足「当日 bar + 非停牌」，"
                   "按池等权下单等于用 1 只票冒充组合，前瞻记录不可用于归因。")
    elif summary["verdict"] == "BLOCKED_ALL_STALE":
        out.append("整池没有一只票有目标交易日 bar：forward 快照应记 `archive_not_found`，"
                   "不许用前一交易日的收盘价冒充当日价。")
    for row in summary["fresh_codes"]:
        if row.get("bar_warnings"):
            out.append(f"{row['code']} 的当日 bar 能成交，但字段有瑕疵（{'/'.join(row['bar_warnings'])}），"
                       "市值类因子当天会缺值。")
    return out


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="forward 池新鲜度 vs production 300 池")
    ap.add_argument("--snapshot", default=str(ROOT / "reports" / "daily_rows_snapshot" / "2026-12-08.json"))
    ap.add_argument("--target-date", default=None, help="覆盖目标交易日（默认由快照时间推得）")
    ap.add_argument("--pool-size", type=int, default=POOL_SIZE)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--codes-file", default=None, help="用文本/JSON 里的代码列表代替生产池（测试/离线复算用）")
    ap.add_argument("--no-suspension-check", action="store_true", help="跳过日线末行停牌检查")
    ap.add_argument("--json", default=None, help="把汇总写成 JSON")
    ap.add_argument("--md", default=None, help="把报告写成 Markdown")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    snapshot = load_snapshot(args.snapshot)
    if args.codes_file:
        pool, source = _load_codes_file(args.codes_file), f"codes_file:{args.codes_file}"
    else:
        pool, source = load_production_pool(args.pool_size, args.data_dir)
    target, reason = resolve_target(snapshot, args.target_date)
    rows = classify(pool, snapshot, target, data_dir=args.data_dir,
                    check_suspension=not args.no_suspension_check) if (target and pool) else []
    summary = summarize(rows, len(pool), target, snapshot, pool_source=source,
                        target_reason=reason, snapshot_path=args.snapshot)
    if not snapshot.get("codes"):
        summary["verdict"] = "NO_BASIS"
    if not pool:
        summary["verdict"] = "NO_BASIS"

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(summary), encoding="utf-8")

    code = exit_code(summary)
    if not args.quiet:
        print(f"VERDICT={summary['verdict']} target={target} pool={summary['pool_size']} "
              f"tradable={summary['tradable_count']} ({summary['tradable_ratio']:.2%}) "
              f"buckets={summary['bucket_counts']} rc={code}")
        print(f"pool_source={source} | {reason}")
    return code


def _load_codes_file(path: str | Path) -> list[str]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
        if isinstance(payload, list):
            return [str(c).zfill(6) for c in payload]
        if isinstance(payload, dict):
            values = payload.get("codes") or payload.get("pool") or payload
            if isinstance(values, list):
                return [str(c).zfill(6) for c in values]
            if isinstance(values, dict):
                return [str(c).zfill(6) for c in values]
    except ValueError:
        pass
    return [line.strip().zfill(6) for line in text.splitlines() if line.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
