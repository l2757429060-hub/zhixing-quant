#!/usr/bin/env python3
"""scripts/base_price_anomaly.py — 基准价文件**自身**的异常价巡检（q-614）

为什么要有这一件：12-07 22:30 首条前瞻快照要用 `data/forward/price_baseline_YYYYMMDD.json`
里的「当日收盘价」做 T+0 对账基准。这份文件是**人写的落盘物**，一旦里面混进
`close=0`、`close=null`、或者拿隔日价充当日价，对账那一步不会报错——它会照常算出一个
假的 -100% / +0% 收益，然后写进 A 级证据链。所以必须在上游就把「文件本身脏不脏」查出来，
而不是等收益数字不对劲再倒查。

检查项（逐票，不打总分，一条异常一条报警）：

| kind | 判据 | 级别 |
|---|---|---|
| FIELD_ABSENT | 行里没有 `close` / `prev_close` 键 | FAIL |
| NON_NUMERIC | 值是字符串/bool/NaN 之类，不是有限数值 | FAIL |
| NON_POSITIVE | 数值 ≤ 0（预置口径要求缺价记 `null`，**绝不许落 0**） | FAIL |
| MISSING_PRICE | `close=null`（如实声明的缺价；停牌/无成交） | WARN |
| JUMP_INTRADAY | \\|close/prev_close-1\\| > 20%（A 股单日涨跌幅上限 20%，超限只可能是脏价/除权未复权） | FAIL |
| STALE_QUOTE | `quote_ts` 日期 ≠ `trade_date`（拿隔日价冒充当日收盘） | FAIL |
| DUP_CODE | 同一 code 出现多次 | FAIL |
| ROW_SHAPE | rows 里有非 dict 行 | FAIL |
| HEADER_MISMATCH | 表头 `universe_codes` / `priced_codes` / `missing_codes` 与 rows 自相矛盾 | FAIL |
| DATE_MISMATCH | 文件名日期与 `trade_date` 不符 | FAIL |
| TS_ABSENT | `quote_ts` 缺失（不知道这批价是哪一刻的） | WARN |
| NAME_ABSENT | `name` 缺失（报警时只能靠 code 认票） | WARN |

跨日（同一目录里有多份基准价时，前一交易日 vs 后一交易日逐票比）：

| kind | 判据 | 级别 |
|---|---|---|
| JUMP_CROSS_DAY | \\|今收/昨收-1\\| > 20%（两份文件里至少一份的价不是真收盘） | FAIL |
| PREV_CLOSE_DRIFT | 今日 `prev_close` 与昨日 `close` 相对差 > 0.2%（同一结算价，除四舍五入外不该有差） | WARN |
| CODE_DROPPED | 昨日有、今日整行不见（该票当天无法对账） | WARN |

只读：不写 `data/forward/`、不写台账、不改任何归档。跑完只打印（`--json` 出机器可读）。

退出码：

    0  无 FAIL 级异常（可以带 WARN：缺价 / 跨日漂移 / 缺时间戳——都逐票列出来）
    1  至少一条 FAIL 级异常（脏价必须有人看）
    2  跑不起来（目录里没有基准价文件 / 文件读不懂 / 指定日期不存在）

用法::

    python scripts/base_price_anomaly.py                      # 巡检目录里最新一份
    python scripts/base_price_anomaly.py --date 2026-12-07
    python scripts/base_price_anomaly.py --all                # 全部文件 + 逐对跨日比
    python scripts/base_price_anomaly.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FAIL = "FAIL"
WARN = "WARN"

#: 单日/跨日跳变阈值：A 股涨跌幅上限 20%（科创/创业），超过即脏价
JUMP_LIMIT = 0.20
#: 今日 prev_close 与昨日 close 的相对差容忍（只留给两位小数四舍五入）
DRIFT_LIMIT = 0.002
#: 目录内文件名口径，与 forward_price_baseline_prep.output_path 同源
FILE_PREFIX = "price_baseline_"


def _is_number(value: Any) -> bool:
    """有限实数才算价格；bool 是 int 的子类，必须排掉（True 会被当 1.0）。"""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def baseline_paths(directory: Path) -> list[Path]:
    """目录里所有基准价文件，按文件名（即日期）升序。"""
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"{FILE_PREFIX}*.json"))


def file_date(path: Path) -> str | None:
    """从文件名 `price_baseline_YYYYMMDD.json` 取日期，转成 YYYY-MM-DD；不合口径返回 None。"""
    stem = path.stem
    if not stem.startswith(FILE_PREFIX):
        return None
    raw = stem[len(FILE_PREFIX):]
    if len(raw) != 8 or not raw.isdigit():
        return None
    try:
        return datetime.strptime(raw, "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        return None


def load_baseline(path: Path) -> dict[str, Any]:
    """读一份基准价；读不懂直接抛 ValueError（调用方转成 rc=2）。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} 顶层不是对象")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"{path.name} 没有 rows 数组")
    return payload


def _alert(day: str, kind: str, severity: str, detail: str, *, code: Any = None,
           name: Any = None, close: Any = None, prev_close: Any = None,
           pct: float | None = None) -> dict[str, Any]:
    return {"day": day, "kind": kind, "severity": severity, "code": code, "name": name,
            "close": close, "prev_close": prev_close, "pct": pct, "detail": detail}


def audit_file(payload: dict[str, Any], *, filename: str = "",
               name_date: str | None = None, jump_limit: float = JUMP_LIMIT) -> list[dict[str, Any]]:
    """审**一份**基准价文件（纯函数，单测直接喂 dict）。返回逐条报警，顺序=rows 顺序。"""
    day = str(payload.get("trade_date") or name_date or "")
    rows = payload.get("rows") or []
    alerts: list[dict[str, Any]] = []

    if name_date and day and name_date != day:
        alerts.append(_alert(day, "DATE_MISMATCH", FAIL,
                             f"文件名日期 {name_date} ≠ trade_date {day}（这份价到底属于哪天说不清）"))

    compact = day.replace("-", "")
    seen: set[str] = set()
    null_codes: list[str] = []
    priced = 0
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            alerts.append(_alert(day, "ROW_SHAPE", FAIL,
                                 f"rows[{index}] 不是对象：{type(row).__name__}"))
            continue
        code = row.get("code")
        code_str = str(code) if code is not None else f"<rows[{index}] 无 code>"
        name = row.get("name")
        close = row.get("close")
        prev = row.get("prev_close")

        if code_str in seen:
            alerts.append(_alert(day, "DUP_CODE", FAIL, f"同一 code 出现多次（rows[{index}]）",
                                 code=code_str, name=name, close=close, prev_close=prev))
        seen.add(code_str)

        if not name:
            alerts.append(_alert(day, "NAME_ABSENT", WARN, "name 缺失，报警只能靠 code 认票",
                                 code=code_str, close=close, prev_close=prev))

        for field, value in (("close", close), ("prev_close", prev)):
            if field not in row:
                alerts.append(_alert(day, "FIELD_ABSENT", FAIL,
                                     f"行里没有 {field} 键（null 也要显式写，不许整个键消失）",
                                     code=code_str, name=name, close=close, prev_close=prev))
            elif value is not None and not _is_number(value):
                alerts.append(_alert(day, "NON_NUMERIC", FAIL,
                                     f"{field}={value!r} 不是有限数值（{type(value).__name__}）",
                                     code=code_str, name=name, close=close, prev_close=prev))
            elif value is not None and float(value) <= 0:
                alerts.append(_alert(day, "NON_POSITIVE", FAIL,
                                     f"{field}={value!r} ≤ 0（缺价必须记 null，落 0 会算出假收益）",
                                     code=code_str, name=name, close=close, prev_close=prev))

        if close is None:
            null_codes.append(code_str)
            alerts.append(_alert(day, "MISSING_PRICE", WARN,
                                 "close=null（如实声明的缺价：停牌/无成交，该票 T+0 对账不可用）",
                                 code=code_str, name=name, close=None, prev_close=prev))
        else:
            priced += 1

        if _is_number(close) and _is_number(prev) and float(close) > 0 and float(prev) > 0:
            pct = float(close) / float(prev) - 1.0
            if abs(pct) > jump_limit:
                alerts.append(_alert(day, "JUMP_INTRADAY", FAIL,
                                     f"日内跳变 {pct:+.2%}（|跳变| > {jump_limit:.0%}，"
                                     f"超涨跌幅上限：脏价或昨收未复权，先核除权/新股再对账）",
                                     code=code_str, name=name, close=close, prev_close=prev,
                                     pct=pct))

        ts = row.get("quote_ts")
        if not ts:
            alerts.append(_alert(day, "TS_ABSENT", WARN, "quote_ts 缺失，无法证明这批价属于当日",
                                 code=code_str, name=name, close=close, prev_close=prev))
        elif compact and isinstance(ts, str) and ts[:8].isdigit() and len(ts) >= 8 \
                and ts[:8] != compact:
            alerts.append(_alert(day, "STALE_QUOTE", FAIL,
                                 f"quote_ts={ts} 属于 {ts[:8]}，不是 trade_date {compact}（隔日价冒充当日）",
                                 code=code_str, name=name, close=close, prev_close=prev))

    # 表头与 rows 自洽：三处口径任一对不上都说明文件是拼出来的
    def _header(key: str, expected: Any) -> None:
        if key not in payload:
            alerts.append(_alert(day, "HEADER_MISMATCH", FAIL, f"表头缺 {key}（无法自证完整）"))
        elif payload[key] != expected:
            alerts.append(_alert(day, "HEADER_MISMATCH", FAIL,
                                 f"{key}={payload[key]!r} ≠ rows 实际 {expected!r}"))

    _header("universe_codes", len(rows))
    _header("priced_codes", priced)
    declared = payload.get("missing_codes")
    if not isinstance(declared, list):
        alerts.append(_alert(day, "HEADER_MISMATCH", FAIL,
                             f"missing_codes 不是数组：{declared!r}"))
    elif sorted(str(c) for c in declared) != sorted(null_codes):
        alerts.append(_alert(day, "HEADER_MISMATCH", FAIL,
                             f"missing_codes 声明 {sorted(map(str, declared))[:5]}… "
                             f"≠ rows 实际缺价 {sorted(null_codes)[:5]}…"
                             f"（声明 {len(declared)} 只 / 实际 {len(null_codes)} 只）"))
    return alerts


def audit_cross_day(prev: dict[str, Any], cur: dict[str, Any], *,
                    jump_limit: float = JUMP_LIMIT,
                    drift_limit: float = DRIFT_LIMIT) -> list[dict[str, Any]]:
    """前一日 vs 后一日逐票比：跨日跳变（FAIL）、昨收漂移与掉票（WARN）。"""
    prev_day = str(prev.get("trade_date") or "")
    cur_day = str(cur.get("trade_date") or "")
    prev_rows = {str(r.get("code")): r for r in (prev.get("rows") or []) if isinstance(r, dict)}
    cur_rows = {str(r.get("code")): r for r in (cur.get("rows") or []) if isinstance(r, dict)}
    alerts: list[dict[str, Any]] = []

    for code, row in cur_rows.items():
        close = row.get("close")
        prev_row = prev_rows.get(code)
        if prev_row is None or not _is_number(close):
            continue
        prev_close = prev_row.get("close")
        if not _is_number(prev_close) or float(prev_close) <= 0 or float(close) <= 0:
            continue
        pct = float(close) / float(prev_close) - 1.0
        if abs(pct) > jump_limit:
            alerts.append(_alert(cur_day, "JUMP_CROSS_DAY", FAIL,
                                 f"{prev_day} 收 {prev_close} → {cur_day} 收 {close}"
                                 f"（{pct:+.2%}，超 {jump_limit:.0%}）：两份文件里至少一份的价不是真收盘",
                                 code=code, name=row.get("name"), close=close,
                                 prev_close=prev_close, pct=pct))
            continue
        today_prev = row.get("prev_close")
        if _is_number(today_prev):
            drift = abs(float(today_prev) / float(prev_close) - 1.0)
            if drift > drift_limit:
                alerts.append(_alert(cur_day, "PREV_CLOSE_DRIFT", WARN,
                                     f"今日 prev_close={today_prev} 与昨日 close={prev_close} "
                                     f"相对差 {drift:.4%}（> {drift_limit:.1%}：同一结算价不该有差，"
                                     f"两份里有一份不是收盘价）",
                                     code=code, name=row.get("name"), close=close,
                                     prev_close=today_prev, pct=drift))

    for code, row in prev_rows.items():
        if code not in cur_rows:
            alerts.append(_alert(cur_day, "CODE_DROPPED", WARN,
                                 f"昨日有、今日整行不见（该票今天无法对账，池子变了？）",
                                 code=code, name=row.get("name"), close=None,
                                 prev_close=row.get("close")))
    return alerts


def _fmt_px(value: Any) -> str:
    return "null" if value is None else f"{value:g}" if _is_number(value) else repr(value)


def render(targets: list[tuple[Path, dict[str, Any]]], alerts: list[dict[str, Any]],
           *, cross_day_note: str | None = None) -> str:
    """人读输出：先每份文件的体检结果，再逐条报警（FAIL 在前），最后一行结论。"""
    lines: list[str] = []
    for path, payload in targets:
        rows = payload.get("rows") or []
        priced = sum(1 for r in rows if isinstance(r, dict) and r.get("close") is not None)
        lines.append(f"{payload.get('trade_date')}  {path.name}  {priced}/{len(rows)} 有价  "
                     f"采集 {payload.get('collected_at')}  来源 {str(payload.get('source'))[:40]}")
    if cross_day_note:
        lines.append(cross_day_note)

    ordered = sorted(alerts, key=lambda a: (a["severity"] != FAIL, str(a.get("code") or "")))
    if ordered:
        lines.append("报警：")
    for a in ordered:
        pct = f"  {a['pct']:+.2%}" if a.get("pct") is not None else ""
        lines.append(f"  [{a['severity']}] {a['kind']:<14} {a.get('code') or '-'} "
                     f"{a.get('name') or '-'}  close={_fmt_px(a.get('close'))} "
                     f"prev={_fmt_px(a.get('prev_close'))}{pct}｜{a['detail']}")

    n_fail = sum(1 for a in alerts if a["severity"] == FAIL)
    n_warn = len(alerts) - n_fail
    verdict = "PASS" if n_fail == 0 else "FAIL"
    lines.append(f"\n{verdict} 文件={len(targets)} 报警={len(alerts)}（FAIL {n_fail} / WARN {n_warn}）")
    return "\n".join(lines)


def select_baselines(paths: list[Path], *, date: str | None, all_files: bool) -> list[Path]:
    """选要巡检的文件：指定日 → 那一天；`--all` → 全部；缺省 → 最新一份。"""
    if date:
        return [p for p in paths if file_date(p) == date]
    if all_files:
        return paths
    return paths[-1:]


def previous_baseline(paths: list[Path], current: Path) -> Path | None:
    """同一目录里、日期严格早于 current 的最近一份（跨日比只用这一份）。"""
    cur_date = file_date(current)
    if not cur_date:
        return None
    earlier = [p for p in paths if (file_date(p) or "9999") < cur_date]
    return earlier[-1] if earlier else None


def cross_day_note_for(loaded: list[tuple[Path, dict[str, Any]]], n_pairs: int) -> str:
    if len(loaded) < 2:
        return f"跨日检查 未执行（目录里只有 {len(loaded)} 份基准价，没有「相邻两日」可比）"
    return f"跨日检查 已执行 {n_pairs} 对（{' → '.join(str(p[1].get('trade_date')) for p in loaded)}）"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="基准价文件自身异常价巡检（只读）")
    parser.add_argument("--dir", default=str(ROOT / "data" / "forward"),
                        help="基准价目录（默认 data/forward）")
    parser.add_argument("--date", default=None, help="只巡检某一天 YYYY-MM-DD（默认最新一份）")
    parser.add_argument("--all", action="store_true", help="巡检目录里全部文件并逐对比跨日")
    parser.add_argument("--jump", type=float, default=JUMP_LIMIT,
                        help="跳变阈值（默认 0.20，即 20%%）")
    parser.add_argument("--drift", type=float, default=DRIFT_LIMIT,
                        help="昨收漂移容忍（默认 0.002，即 0.2%%）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    directory = Path(args.dir)
    paths = baseline_paths(directory)
    if not paths:
        print(f"CANNOT_RUN 目录里没有 {FILE_PREFIX}*.json：{directory}")
        return 2
    selected = select_baselines(paths, date=args.date, all_files=args.all)
    if not selected:
        print(f"CANNOT_RUN 没有 {args.date} 的基准价文件")
        return 2
    try:
        loaded = [(p, load_baseline(p)) for p in selected]
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"CANNOT_RUN 基准价读不懂：{type(exc).__name__}: {exc}")
        return 2

    alerts: list[dict[str, Any]] = []
    for path, payload in loaded:
        alerts.extend(audit_file(payload, filename=path.name, name_date=file_date(path),
                                 jump_limit=args.jump))

    # 跨日：`--all` 时逐对比；否则只把「上一份」拉进来比一次，不做静默替代
    n_pairs = 0
    compare: list[tuple[Path, dict[str, Any]]] = list(loaded)
    if not args.all:
        prev_path = previous_baseline(paths, selected[0])
        if prev_path is not None:
            try:
                compare.insert(0, (prev_path, load_baseline(prev_path)))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"WARN 上一份基准价读不懂，跨日检查跳过：{prev_path.name} "
                      f"{type(exc).__name__}: {exc}")
        if len(compare) == 2:
            loaded_with_prev = [compare[0], compare[1]]
            alerts.extend(audit_cross_day(loaded_with_prev[0][1], loaded_with_prev[1][1],
                                          jump_limit=args.jump, drift_limit=args.drift))
            n_pairs = 1
    else:
        for (_, prev), (_, cur) in zip(loaded, loaded[1:]):
            alerts.extend(audit_cross_day(prev, cur, jump_limit=args.jump, drift_limit=args.drift))
            n_pairs += 1

    loaded_with_prev = compare if not args.all else loaded
    note = cross_day_note_for(loaded_with_prev, n_pairs)

    n_fail = sum(1 for a in alerts if a["severity"] == FAIL)
    passed = n_fail == 0
    if args.json:
        print(json.dumps({"passed": passed, "files": [str(p) for p, _ in loaded],
                          "cross_day_pairs": n_pairs, "cross_day_note": note,
                          "fail": n_fail, "warn": len(alerts) - n_fail, "alerts": alerts},
                         ensure_ascii=False, indent=2))
        return 0 if passed else 1
    print(render(loaded, alerts, cross_day_note=note))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
