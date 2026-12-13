"""ops/holdout_guard.py — holdout 月度揭封前的完整性闸门

为什么单独一个闸门：AUTONOMY §7 把 holdout 揭封写成「每月 1 号揭封一次，只报通过/不通过 + 死因」，
但揭封入口 research/holdout.reveal() 只校验 manifest 哈希，另外两件事没人管：

1) 面板（panel/）有没有跑到密封区间之外、或者和训练段撞上（撞上就等于 holdout 变样本内）；
2) 揭封日之前有没有人把 sealed 结果读出来（提前读同样是拿样本内当答案）。

本脚本把三件事做成一个**只读闸门**：只校验、只拒绝，不写任何 holdout 文件。

三条判定（对应 q-095 的 accept）：
    哈希一致    manifest 登记的 sha256 / 字节数与 sealed 产物实读逐条比对；归档副本与孤儿文件一并报出。
    区间隔离    面板真实日期范围必须落在声明的密封区间内；密封区间与训练窗口不得有交集。
    拒绝提前读  read 子命令在揭封日（每月 REVEAL_DAY 号）之前、或产物未登记 revealed 时，
                不解析结果内容，直接退出码 2。

第四条（q-238 补）：**面板覆盖度**。区间、哈希都对，但截面塌缩同样让揭封变成噪声——
    「任一月份首个交易日截面 < MIN_MONTH_SECTION(20) 只」或「全区间每日截面中位数 < 300 只」
    判 BLOCKED，problems 里写清日期与只数。依据 `reports/holdout_precheck_2026.md` §2：
    现有 2020 面板 2020-01-02 只有 6 只、02-03 只有 6 只、03-02 只有 15 只，前四个月根本不成截面。

退出码：
    0 OK        校验通过（check）/ 允许读取（read）
    1 BLOCKED   完整性不通过（篡改、缺失、孤儿、区间越界、面板漂移），先修再谈揭封
    2 REFUSED   未到揭封日 / 未登记揭封，结果文件拒绝读取

用法：
    python ops/holdout_guard.py check [--root R] [--month 2026-12] [--today 2026-12-07] [--json]
    python ops/holdout_guard.py read --month 2026-12 [--today 2026-12-07] [--json]

边界说明：check 阶段**不解析** sealed 结果文件内容（只按字节算哈希）；面板 CSV 自身的 sha256
只登记在 sealed payload 的 meta.panel_fingerprint 里，属揭封区，所以放在 read 阶段核对——
这是「拒读」规则的直接后果，不是漏检。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_DIR = Path("data") / "holdout" / "panel"
SEALED_DIR = Path("data") / "holdout" / "sealed"
MANIFEST_NAME = "manifest.json"
PANEL_META_NAME = "interval.json"
DEFAULT_PANEL_CSV = "panel_2020.csv"

REVEAL_DAY = 1  # AUTONOMY §7：每月 1 号揭封一次

# 覆盖度判据（q-238）：区间对、哈希对，但截面塌缩时揭封同样是噪声。
MIN_MONTH_SECTION = 20     # 每个自然月首个交易日的最小截面（与 oos_validate.MIN_CROSS_SECTION 同值）
MEDIAN_SECTION_FLOOR = 300  # 全区间每日截面中位数下限（与晋升回测 stocks=300 对齐）

EXIT_OK = 0
EXIT_BLOCKED = 1
EXIT_REFUSED = 2

# 训练/调参窗口登记：区间隔离的唯一口径。每条都写明来源文件，方便复核不是编的。
# 新增挖掘/调参线时必须同时补一条，否则「没撞上」只是登记表没写全的假象。
TRAINING_WINDOWS: tuple[dict[str, str], ...] = (
    {"name": "factor_discovery/train", "start": "2021-01-01", "end": "2023-12-31",
     "source": "factor_discovery/evaluator.py DEFAULT_TRAIN"},
    {"name": "factor_discovery/valid", "start": "2024-01-01", "end": "2024-12-31",
     "source": "factor_discovery/evaluator.py DEFAULT_VAL"},
    {"name": "factor_discovery/test", "start": "2025-01-01", "end": "2025-12-31",
     "source": "factor_discovery/evaluator.py DEFAULT_TEST"},
    {"name": "swarm/tune", "start": "2024-01-01", "end": "2025-05-14",
     "source": "swarm/supervisor.sh DATE_RANGE 默认值"},
    {"name": "sidechain/quick", "start": "2024-07-01", "end": "2025-06-30",
     "source": "sidechain/backtest.py QUICK_PERIOD"},
    {"name": "overnight/train_2021_2023", "start": "2021-01-01", "end": "2023-12-31",
     "source": "overnight/validate_best.py train_2021_2023"},
)

# 以脚本方式运行时 sys.path[0] 是 ops/ 本身，`import queue` 会被 ops/queue.py 顶掉，
# 连锁把 pandas（concurrent.futures）的导入弄崩；先摘掉 ops/，再导入依赖。
_script_dir = Path(__file__).resolve().parent
sys.path[:] = [
    p for p in sys.path
    if not (p and os.path.normcase(os.path.abspath(p)) == os.path.normcase(str(_script_dir)))
]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402


# ── 基础工具 ──────────────────────────────────────────────────────────────


def sha256_bytes(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def parse_month(month: str) -> date | None:
    """'YYYY-MM' → 该月揭封日；格式非法返回 None。"""
    try:
        parts = str(month).split("-")
        if len(parts) != 2:
            return None
        year, mon = int(parts[0]), int(parts[1])
        return date(year, mon, REVEAL_DAY)
    except (TypeError, ValueError):
        return None


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ── 哈希：manifest 登记 vs 实读字节 ──────────────────────────────────────


def verify_sealed(sealed_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """逐条比对 manifest 的 sha256/字节数，并检出归档副本缺失、孤儿文件。

    只算哈希，不解析产物内容；返回 (entries, problems)。
    """
    manifest = read_json(sealed_dir / MANIFEST_NAME)
    if not isinstance(manifest, dict):
        return [], [f"manifest 缺失或不可解析：{MANIFEST_NAME}（无从核对封存哈希）"]

    entries = [e for e in (manifest.get("entries") or []) if isinstance(e, dict)]
    problems: list[str] = []
    if not entries:
        problems.append("manifest 无封存条目：揭封没有对象")

    for entry in entries:
        artifact = str(entry.get("artifact") or "")
        if not artifact:
            problems.append("manifest 条目缺 artifact 字段")
            continue
        path = sealed_dir / artifact
        if not path.exists():
            problems.append(f"缺失产物 {artifact}")
            continue
        body = path.read_bytes()
        actual = sha256_bytes(body)
        if actual != str(entry.get("sha256") or ""):
            problems.append(f"哈希不一致 {artifact}（登记 {str(entry.get('sha256'))[:12]}… 实读 {actual[:12]}…）")
        size = entry.get("size_bytes")
        if isinstance(size, int) and size != len(body):
            problems.append(f"字节数不一致 {artifact}（登记 {size} 实读 {len(body)}）")

    for archived in manifest.get("archived_entries") or []:
        if not isinstance(archived, dict):
            continue
        rel = str(archived.get("archived_path") or "")
        if not rel:
            continue
        path = sealed_dir / rel
        if not path.exists():
            problems.append(f"归档副本缺失 {rel}")
        elif sha256_bytes(path.read_bytes()) != str(archived.get("sha256") or ""):
            problems.append(f"归档副本哈希不一致 {rel}")

    registered = {str(e.get("artifact") or "") for e in entries}
    if sealed_dir.exists():
        for path in sealed_dir.iterdir():
            if path.is_dir() or path.name == MANIFEST_NAME:
                continue
            if path.name not in registered:
                problems.append(f"未登记文件 {path.name}（sealed 里出现了 manifest 没记的东西）")

    return entries, problems


# ── 区间：面板实际数据 vs 声明区间 vs 训练窗口 ───────────────────────────


def interval_overlaps(start: date, end: date) -> list[dict[str, Any]]:
    """密封区间与训练窗口的交集；空列表 = 隔离成立。"""
    hits: list[dict[str, Any]] = []
    for win in TRAINING_WINDOWS:
        ws = date.fromisoformat(win["start"])
        we = date.fromisoformat(win["end"])
        if start <= we and ws <= end:
            lo, hi = max(start, ws), min(end, we)
            hits.append({**win, "overlap_start": lo.isoformat(), "overlap_end": hi.isoformat(),
                         "overlap_days": (hi - lo).days + 1})
    return hits


def coverage_state(frame: pd.DataFrame, dates: pd.Series) -> tuple[dict[str, Any], list[str]]:
    """每日截面覆盖度：按 date 去重数统计，返回 (指标, 问题清单)。

    两条判据（q-238）：
    * 任一自然月**首个交易日**的截面 < ``MIN_MONTH_SECTION``；
    * 全区间每日截面**中位数** < ``MEDIAN_SECTION_FLOOR``。
    只读 panel，不碰 sealed，不猜缺失原因。
    """
    norm = dates.dt.normalize()
    counts = (frame.assign(_date=norm, _code=frame["code"].astype(str))
              .groupby("_date")["_code"].nunique())
    if counts.empty:
        return {"days": 0, "median": None, "min": None, "max": None,
                "month_first": [], "thin_months": []}, []
    idx = pd.to_datetime(counts.index)
    table = pd.DataFrame({"date": idx, "n": counts.to_numpy(dtype=int)}).sort_values("date")
    first = table.groupby([table["date"].dt.year, table["date"].dt.month], sort=True).first()
    month_first = [{"date": d.date().isoformat(), "n": int(n)}
                   for d, n in zip(first["date"], first["n"])]
    thin = [row for row in month_first if row["n"] < MIN_MONTH_SECTION]
    median = float(counts.median())
    problems = [f"面板截面塌缩：{row['date']} 仅 {row['n']} 只"
                f"（月份首个交易日下限 {MIN_MONTH_SECTION}）" for row in thin]
    if median < MEDIAN_SECTION_FLOOR:
        problems.append(f"面板每日截面中位数 {median:.0f} 只 < 下限 {MEDIAN_SECTION_FLOOR}"
                        f"（全区间 {len(counts)} 个交易日）")
    return {"days": int(len(counts)), "median": median, "min": int(counts.min()),
            "max": int(counts.max()), "month_first": month_first, "thin_months": thin}, problems


def panel_state(panel_dir: Path) -> dict[str, Any]:
    """读 panel/interval.json + 面板 CSV 的真实日期/计数，不写任何文件。"""
    out: dict[str, Any] = {
        "meta": None, "start": None, "end": None, "panel_file": None,
        "rows": None, "stocks": None, "date_min": None, "date_max": None,
        "coverage": None, "problems": [],
    }
    meta = read_json(panel_dir / PANEL_META_NAME)
    if not isinstance(meta, dict):
        out["problems"].append(f"panel/{PANEL_META_NAME} 缺失或不可解析")
        return out
    out["meta"] = meta
    out["panel_file"] = str(meta.get("panel_file") or DEFAULT_PANEL_CSV)

    try:
        start = date.fromisoformat(str(meta.get("start")))
        end = date.fromisoformat(str(meta.get("end")))
    except ValueError:
        out["problems"].append(f"密封区间非法：{meta.get('start')}~{meta.get('end')}")
        return out
    if start > end:
        out["problems"].append(f"密封区间倒置：{start} > {end}")
        return out
    out["start"], out["end"] = start.isoformat(), end.isoformat()

    csv_path = panel_dir / out["panel_file"]
    if not csv_path.exists():
        out["problems"].append(f"面板 CSV 缺失：{out['panel_file']}")
        return out

    try:
        frame = pd.read_csv(csv_path, usecols=["date", "code"], encoding="utf-8")
    except (ValueError, OSError) as exc:
        out["problems"].append(f"面板 CSV 不可用（{out['panel_file']}）：{exc}")
        return out
    if frame.empty:
        out["problems"].append("面板 CSV 无数据行")
        return out

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        out["problems"].append(f"面板 CSV 有 {int(dates.isna().sum())} 行日期不可解析")
        dates = dates.dropna()
    if dates.empty:
        out["problems"].append("面板 CSV 日期列全不可解析")
        return out

    out["rows"] = int(len(frame))
    out["stocks"] = int(frame["code"].astype(str).nunique())
    out["date_min"] = str(dates.min().date())
    out["date_max"] = str(dates.max().date())

    out["coverage"], coverage_problems = coverage_state(frame, dates)
    out["problems"].extend(coverage_problems)

    if dates.min().date() < start or dates.max().date() > end:
        out["problems"].append(
            f"面板数据越界：实读 {out['date_min']}~{out['date_max']} 超出声明 {start}~{end}"
        )
    for key, actual in (("rows", out["rows"]), ("stocks", out["stocks"])):
        declared = meta.get(key)
        if isinstance(declared, int) and declared != actual:
            out["problems"].append(f"面板 {key} 与登记不一致（登记 {declared} 实读 {actual}）")
    return out


# ── 完整性总检（check）────────────────────────────────────────────────────


def check(root: str | Path = ROOT, month: str | None = None, today: date | None = None) -> dict[str, Any]:
    """哈希 + 区间隔离总检；不解析 sealed 结果内容，不写文件。"""
    base = Path(root)
    panel_dir, sealed_dir = base / PANEL_DIR, base / SEALED_DIR
    today = today or date.today()

    entries, sealed_problems = verify_sealed(sealed_dir)
    manifest = read_json(sealed_dir / MANIFEST_NAME)
    declared = (manifest or {}).get("interval") if isinstance(manifest, dict) else None

    panel = panel_state(panel_dir)
    problems: list[str] = list(panel["problems"])
    overlaps: list[dict[str, Any]] = []
    if panel["start"] and panel["end"]:
        intervals_start = date.fromisoformat(panel["start"])
        intervals_end = date.fromisoformat(panel["end"])
        overlaps = interval_overlaps(intervals_start, intervals_end)
        for hit in overlaps:
            problems.append(
                f"区间与训练窗口重叠：{hit['name']} {hit['start']}~{hit['end']}"
                f"（交集 {hit['overlap_start']}~{hit['overlap_end']}，{hit['overlap_days']} 天）"
            )
        if isinstance(declared, dict):
            if (str(declared.get("start")) != panel["start"]
                    or str(declared.get("end")) != panel["end"]):
                problems.append(
                    f"manifest 声明区间 {declared.get('start')}~{declared.get('end')} "
                    f"与面板区间 {panel['start']}~{panel['end']} 不一致"
                )
        elif manifest is not None:
            problems.append("manifest 缺 interval 声明，无法核对密封区间")

    problems = sealed_problems + problems

    reveal: dict[str, Any] | None = None
    if month:
        reveal_date = parse_month(month)
        if reveal_date is None:
            problems.append(f"月份格式非法：{month}（应为 YYYY-MM）")
        else:
            entry = next((e for e in entries if e.get("artifact") == f"result_{month}.json"), None)
            reveal = {
                "month": month,
                "reveal_date": reveal_date.isoformat(),
                "days_until": (reveal_date - today).days,
                "entry_exists": entry is not None,
                "revealed": bool(entry and entry.get("revealed")),
            }

    return {
        "mode": "check",
        "status": "BLOCKED" if problems else "OK",
        "checked_at": _now(),
        "today": today.isoformat(),
        "root": str(base),
        "interval": {"start": panel["start"], "end": panel["end"],
                     "panel_file": panel["panel_file"]},
        "training_windows": len(TRAINING_WINDOWS),
        "overlaps": overlaps,
        "sealed": {"entries": len(entries), "problems": sealed_problems},
        "panel": {k: panel[k] for k in ("rows", "stocks", "date_min", "date_max",
                                        "coverage", "problems")},
        "reveal": reveal,
        "problems": problems,
    }


# ── 揭封读取闸门（read）──────────────────────────────────────────────────

_READ_KEYS = ("verdict", "death_cause", "sealed_at", "revealed_at")


def read_result(root: str | Path = ROOT, month: str = "", today: date | None = None) -> dict[str, Any]:
    """揭封日之前/未登记揭封 → 拒绝（2）；完整性不通过 → 阻断（1）；否则只出结论与死因。"""
    base = Path(root)
    panel_dir, sealed_dir = base / PANEL_DIR, base / SEALED_DIR
    today = today or date.today()

    reveal_date = parse_month(month)
    if reveal_date is None:
        return {"mode": "read", "status": "BLOCKED", "month": month, "today": today.isoformat(),
                "reason": f"月份格式非法：{month}（应为 YYYY-MM）", "problems": ["月份格式非法"]}

    if today < reveal_date:
        return {
            "mode": "read", "status": "REFUSED", "month": month, "today": today.isoformat(),
            "reveal_date": reveal_date.isoformat(), "problems": [],
            "reason": (f"未到揭封日：{month} 揭封日为 {reveal_date}，今天 {today}，"
                       f"还剩 {(reveal_date - today).days} 天；结果文件拒绝读取"),
        }

    state = check(base, month=month, today=today)
    if state["problems"]:
        return {**state, "mode": "read", "month": month,
                "reason": "完整性不通过，拒绝揭封读取：" + "；".join(state["problems"][:5])}

    entries = [e for e in (read_json(sealed_dir / MANIFEST_NAME) or {}).get("entries", [])
               if isinstance(e, dict)]
    entry = next((e for e in entries if e.get("artifact") == f"result_{month}.json"), None)
    if entry is None:
        return {"mode": "read", "status": "BLOCKED", "month": month, "today": today.isoformat(),
                "reveal_date": reveal_date.isoformat(),
                "reason": f"密封结果缺失：sealed/result_{month}.json 未登记", "problems": ["密封结果缺失"]}

    if not entry.get("revealed"):
        return {
            "mode": "read", "status": "REFUSED", "month": month, "today": today.isoformat(),
            "reveal_date": reveal_date.isoformat(), "problems": [],
            "reason": (f"未登记揭封：{month} 揭封日 {reveal_date} 已过，但 manifest 里 "
                       f"revealed=false；流程没走完，结果不得当作已揭封使用"),
        }

    payload = read_json(sealed_dir / str(entry["artifact"]))
    if not isinstance(payload, dict):
        return {"mode": "read", "status": "BLOCKED", "month": month, "today": today.isoformat(),
                "reason": "密封产物不可解析", "problems": ["密封产物不可解析"]}

    meta = payload.get("meta") or {}
    fingerprint = meta.get("panel_fingerprint") or {}
    panel_csv = panel_dir / str((read_json(panel_dir / PANEL_META_NAME) or {}).get("panel_file")
                                or DEFAULT_PANEL_CSV)
    recorded = fingerprint.get("panel_sha256")
    if recorded and panel_csv.exists():
        current = sha256_bytes(panel_csv.read_bytes())
        if current != recorded:
            return {"mode": "read", "status": "BLOCKED", "month": month, "today": today.isoformat(),
                    "reason": f"面板漂移：封存登记 {str(recorded)[:12]}… 当前 {current[:12]}…",
                    "problems": ["面板漂移"]}

    return {
        "mode": "read", "status": "OK", "month": month, "today": today.isoformat(),
        "reveal_date": reveal_date.isoformat(), "problems": [],
        "verdict": payload.get("verdict"),
        "death_cause": payload.get("death_cause") or "",
        "sealed_at": entry.get("sealed_at"),
        "revealed_at": entry.get("revealed_at"),
    }


# ── 报告头绑定巡检（report）────────────────────────────────────────────────
#
# 为什么需要这条：report 是「揭封结论」的唯一人读载体，但它自己不带指纹——
# 产物被替换后（2026-12 就是占位 547B 件被真实 27600B 件替换），旧报告照样躺在
# reports/ 里，谁引用谁就引用了已被换掉的结论。所以报告头必须写明它绑的是哪一份产物。

REPORT_KEYS: tuple[str, ...] = ("artifact_sha256", "size_bytes", "evaluated_at")
# 报告头的写法在历史文档里不统一，这里只认这些标签（中文标签也收），不做模糊猜测
REPORT_KEY_LABELS: dict[str, tuple[str, ...]] = {
    "artifact_sha256": ("artifact_sha256", "产物 sha256", "产物sha256"),
    "size_bytes": ("size_bytes", "字节数", "产物字节数"),
    "evaluated_at": ("evaluated_at", "评估时间"),
}

_REPORT_LINE = re.compile(r"^\s*(?:[-*|]\s*)?(?P<label>[^:|]+?)\s*[:：|]\s*(?P<value>[^|]*?)\s*(?:\||)$")


def parse_report_header(text: str) -> dict[str, str]:
    """从报告正文抽出绑定字段；缺的字段不补默认值（缺 = 没绑定，等于失配）。"""
    found: dict[str, str] = {}
    for line in text.splitlines():
        m = _REPORT_LINE.match(line)
        if not m:
            continue
        label = m.group("label").strip()
        value = m.group("value").strip()
        for key, labels in REPORT_KEY_LABELS.items():
            if key in found:
                continue
            if label in labels:
                found[key] = value
    return found


def _manifest_entries(sealed_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = read_json(sealed_dir / MANIFEST_NAME) or {}
    entries = [e for e in (manifest.get("entries") or []) if isinstance(e, dict)]
    archived = [e for e in (manifest.get("archived_entries") or []) if isinstance(e, dict)]
    return entries, archived


def report_state(root: str | Path = ROOT, month: str = "") -> dict[str, Any]:
    """比对 reports/holdout_<month>.md 的报告头与 manifest 当前条目；只读。"""
    base = Path(root)
    sealed_dir = base / SEALED_DIR
    report_path = base / "reports" / f"holdout_{month}.md"
    state: dict[str, Any] = {
        "mode": "report", "month": month, "report": str(report_path),
        "problems": [], "diffs": {},
    }
    if parse_month(month) is None:
        return {**state, "status": "BLOCKED",
                "problems": [f"月份格式非法：{month}（应为 YYYY-MM）"]}

    if not report_path.exists():
        return {**state, "status": "BLOCKED",
                "problems": [f"报告不存在：reports/holdout_{month}.md（没有可核对的结论载体）"]}

    entries, archived = _manifest_entries(sealed_dir)
    artifact = f"result_{month}.json"
    entry = next((e for e in entries if e.get("artifact") == artifact), None)
    if entry is None:
        return {**state, "status": "BLOCKED",
                "problems": [f"产物未登记：sealed/{artifact} 不在 manifest 当前条目里"
                             "（报告无从对账，先补封存再谈揭封）"]}

    declared = parse_report_header(report_path.read_text(encoding="utf-8-sig", errors="replace"))
    state["declared"] = declared
    state["manifest"] = {"sha256": entry.get("sha256"), "size_bytes": entry.get("size_bytes"),
                         "sealed_at": entry.get("sealed_at")}

    missing = [k for k in REPORT_KEYS if not declared.get(k)]
    if missing:
        state["problems"].append(
            "报告头缺绑定字段：" + "、".join(missing) + "（旧格式报告，无法证明它引用的是哪份产物）")

    # sha256：先换算成比对口径（允许 64 位 hex；不一致时再看是不是绑了已归档件）
    declared_sha = str(declared.get("artifact_sha256") or "").strip().lower()
    manifest_sha = str(entry.get("sha256") or "").strip().lower()
    if declared_sha and declared_sha != manifest_sha:
        hit_archived = next((a for a in archived
                             if str(a.get("sha256") or "").strip().lower() == declared_sha), None)
        if hit_archived is not None:
            state["problems"].append(
                f"报告绑的是已归档产物（{hit_archived.get('archived_at', '?')} 归档，"
                f"{hit_archived.get('size_bytes', '?')} 字节）：结论对应的是被替换掉的那一版")
        else:
            state["problems"].append(
                f"产物哈希失配：报告 {declared_sha[:12]}… vs manifest {manifest_sha[:12]}…")
        state["diffs"]["sha256"] = {"report": declared_sha, "manifest": manifest_sha}

    declared_size = str(declared.get("size_bytes") or "").strip()
    manifest_size = entry.get("size_bytes")
    if declared_size:
        try:
            size_val = int(declared_size)
        except ValueError:
            size_val = None
            state["problems"].append(f"报告头 size_bytes 不是整数：{declared_size}")
        if size_val is not None and isinstance(manifest_size, int) and size_val != manifest_size:
            state["problems"].append(
                f"字节数失配：报告 {size_val} vs manifest {manifest_size}")
            state["diffs"]["size_bytes"] = {"report": size_val, "manifest": manifest_size}

    declared_eval = str(declared.get("evaluated_at") or "").strip()
    if declared_eval:
        sealed_at = str(entry.get("sealed_at") or "").strip()
        if sealed_at and declared_eval != sealed_at:
            state["problems"].append(
                f"评估时间与封存时间不一致：报告 {declared_eval} vs manifest {sealed_at}")
            state["diffs"]["evaluated_at"] = {"report": declared_eval, "manifest": sealed_at}

    state["status"] = "OK" if not state["problems"] else "MISMATCH"
    return state


# ── 输出 ─────────────────────────────────────────────────────────────────


def render(state: dict[str, Any]) -> str:
    status = state.get("status")
    if state.get("mode") == "report":
        head = f"holdout 报告巡检 {state.get('month')}｜{status}"
        if status == "OK":
            return (head + f"｜报告头与 manifest 绑定一致"
                           f"（{str(state['manifest']['sha256'])[:12]}… / {state['manifest']['size_bytes']} 字节）")
        lines = [head]
        lines += [f"  · {p}" for p in state.get("problems", [])]
        return "\n".join(lines)
    if status == "REFUSED":
        return f"holdout 闸门 REFUSED｜{state.get('reason')}"
    if status == "BLOCKED":
        lines = [f"holdout 闸门 BLOCKED｜{state.get('reason') or '完整性不通过'}"]
        lines += [f"  · {p}" for p in state.get("problems", [])]
        return "\n".join(lines)

    if state.get("mode") == "read":
        return (f"holdout 揭封 {state['month']}｜结论：{state.get('verdict')}"
                f"｜死因：{state.get('death_cause') or '无'}"
                f"｜封存 {state.get('sealed_at')}｜登记揭封 {state.get('revealed_at')}")

    iv = state.get("interval") or {}
    panel = state.get("panel") or {}
    lines = [
        f"holdout 闸门 OK｜{state['checked_at']}",
        f"密封区间 {iv.get('start')}~{iv.get('end')}｜封存产物 {state['sealed']['entries']}"
        f"｜训练窗口 {state['training_windows']}",
        f"面板 {panel.get('rows')} 行 / {panel.get('stocks')} 票"
        f"｜实读 {panel.get('date_min')}~{panel.get('date_max')}｜与训练窗口无交集",
    ]
    reveal = state.get("reveal")
    if reveal:
        if reveal["days_until"] > 0:
            lines.append(f"揭封 {reveal['month']}：揭封日 {reveal['reveal_date']} 未到"
                         f"（还剩 {reveal['days_until']} 天），结果只校验不读取")
        else:
            lines.append(f"揭封 {reveal['month']}：揭封日 {reveal['reveal_date']} 已过"
                         f"｜产物{'已' if reveal['entry_exists'] else '未'}登记"
                         f"｜revealed={reveal['revealed']}")
    return "\n".join(lines)


_REHEARSAL_MONTH = "2026-12"
_PANEL_HEADER = "date,code,open,high,low,close,volume,amount,turnover,market_cap"
_HEALTHY_CODES = tuple(f"{i:06d}" for i in range(1, 301))


def _rehearsal_row(day: str, code: str) -> str:
    return f"{day},{code},10.0,10.2,9.8,10.0,1000000,10000000.0,1.2,5000000000.0"


def build_rehearsal_fixture(base: str | Path, month: str = _REHEARSAL_MONTH) -> Path:
    """在 base 下造一套合成夹具（panel + sealed + 报告头），不含任何真实 holdout 内容。

    形状照抄 tests/test_holdout_guard.py 的干净基线：300 只 × 3 个交易日、
    区间 2020 全年、结果已登记揭封。演出用的只是结构与哈希关系，verdict 写死为
    "fail/演练夹具"，不会被当成真实结论。
    """
    root = Path(base)
    panel_dir = root / PANEL_DIR
    sealed_dir = root / SEALED_DIR
    panel_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    dates = ("2020-01-02", "2020-06-01", "2020-12-31")
    body = [_PANEL_HEADER] + [_rehearsal_row(d, c) for d in dates for c in _HEALTHY_CODES]
    panel_csv = panel_dir / "panel_2020.csv"
    panel_csv.write_text("\n".join(body) + "\n", encoding="utf-8")
    panel_sha = sha256_bytes(panel_csv.read_bytes())

    (panel_dir / PANEL_META_NAME).write_text(json.dumps({
        "start": "2020-01-01", "end": "2020-12-31", "panel_file": "panel_2020.csv",
        "stocks": len(_HEALTHY_CODES), "rows": len(dates) * len(_HEALTHY_CODES),
        "built_at": "2026-12-07T08:00:00+08:00",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "month": month, "verdict": "fail", "death_cause": "演练夹具：不是真实结论",
        "metrics": {"aggregate": {"annual_net": 0.0, "sharpe_net": 0.0}},
        "meta": {"panel_fingerprint": {"panel_sha256": panel_sha}},
    }
    result_body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    artifact = f"result_{month}.json"
    (sealed_dir / artifact).write_bytes(result_body)
    sealed_at = "2026-12-05T23:53:30+08:00"
    manifest = {
        "version": 1,
        "interval": {"start": "2020-01-01", "end": "2020-12-31"},
        "created_at": sealed_at,
        "updated_at": sealed_at,
        "entries": [{
            "artifact": artifact, "kind": "result",
            "sha256": sha256_bytes(result_body), "size_bytes": len(result_body),
            "sealed_at": sealed_at, "note": "演练夹具", "source": "rehearse",
            "revealed": True, "revealed_at": "2026-12-05T23:55:00+08:00",
        }],
        "archived_entries": [],
    }
    (sealed_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"holdout_{month}.md").write_text(
        f"# holdout {month} 揭封演练（夹具）\n\n"
        f"- artifact_sha256: {sha256_bytes(result_body)}\n"
        f"- size_bytes: {len(result_body)}\n"
        f"- evaluated_at: {sealed_at}\n\n"
        "本文件由 `ops/holdout_guard.py --rehearse` 生成在临时目录，仅供流程演练。\n",
        encoding="utf-8")
    return root


def rehearse(fixture: str | Path | None = None, month: str = _REHEARSAL_MONTH,
             today: date | None = None, keep: bool = False) -> dict[str, Any]:
    """用夹具把 1 号揭封的四步跑一遍；不读 ROOT 的真实 sealed 结果。

    `fixture` 给了就用它（单测用它注入缺文件/哈希不符的坏夹具）；没给就在临时目录
    现造一套合成夹具，跑完即删（`keep=True` 留着排查）。
    """
    today = today or date.today()
    created = fixture is None
    base = Path(fixture) if fixture is not None else Path(tempfile.mkdtemp(prefix="holdout_rehearsal_"))
    target_month = month
    steps: list[dict[str, Any]] = []
    try:
        if created:
            build_rehearsal_fixture(base, target_month)

        st = check(base, month=target_month, today=today)
        sealed_problems = list(st["sealed"]["problems"])
        if st["sealed"]["entries"] < 1:
            sealed_problems.append("夹具里没有任何登记产物")
        steps.append({
            "step": "1/4 哈希与字节登记", "name": "hash",
            "status": "FAIL" if sealed_problems else "PASS",
            "detail": (f"{st['sealed']['entries']} 件产物 sha256/字节一致" if not sealed_problems
                       else "；".join(sealed_problems)),
            "problems": sealed_problems,
        })

        interval_problems = [p for p in st["problems"] if p not in st["sealed"]["problems"]]
        iv = st["interval"]
        steps.append({
            "step": "2/4 区间隔离", "name": "interval",
            "status": "FAIL" if interval_problems else "PASS",
            "detail": (f"面板 {iv.get('start')}~{iv.get('end')}，与训练窗口无重叠、manifest 声明一致"
                       if not interval_problems else "；".join(interval_problems)),
            "problems": interval_problems,
        })

        rd = read_result(base, month=target_month, today=today)
        read_ok = rd.get("status") == "OK"
        read_problems = list(rd.get("problems") or [])
        if not read_ok and not read_problems:
            read_problems.append(str(rd.get("reason") or f"status={rd.get('status')}"))
        steps.append({
            "step": "3/4 揭封读取", "name": "read",
            "status": "PASS" if read_ok else "FAIL",
            "detail": (f"verdict={rd.get('verdict')}｜sealed_at={rd.get('sealed_at')}｜"
                       f"revealed_at={rd.get('revealed_at')}" if read_ok else "；".join(read_problems)),
            "problems": read_problems,
        })

        rs = report_state(base, month=target_month)
        report_ok = rs.get("status") != "BLOCKED"
        report_problems = list(rs.get("problems") or [])
        if not report_ok and not report_problems:
            report_problems.append(f"status={rs.get('status')}")
        steps.append({
            "step": "4/4 报告绑定", "name": "report",
            "status": "PASS" if report_ok else "FAIL",
            "detail": ("报告头 sha256 / 字节 / 评估时间与 manifest 当前条目一致" if report_ok
                       else "；".join(report_problems)),
            "problems": report_problems,
        })

        problems = [f"{s['step']}：{s['detail']}" for s in steps if s["status"] != "PASS"]
        return {
            "mode": "rehearse", "fixture": str(base), "month": target_month,
            "created_fixture": created, "today": today.isoformat(),
            "steps": steps, "problems": problems,
            "ok": not problems, "status": "OK" if not problems else "BLOCKED",
        }
    finally:
        if created and not keep:
            shutil.rmtree(base, ignore_errors=True)


def render_rehearsal(state: dict[str, Any]) -> str:
    lines = [f"揭封演练（夹具，不读真实 sealed 结果）｜month={state['month']}｜"
             f"fixture={state['fixture']}" + ("（临时，跑完已清理）" if state["created_fixture"] else "")]
    for s in state["steps"]:
        lines.append(f"{s['step']} {s['status']} {s['detail']}")
    tail = "RESULT PASS：1 号揭封流程四步全通" if state["ok"] else \
        "RESULT FAIL：揭封流程会在第 " + "、".join(
            s["step"].split()[0] for s in state["steps"] if s["status"] != "PASS") + " 步断掉"
    lines.append(tail)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    cmd = "check"
    if raw and raw[0] in ("check", "read", "report", "rehearse"):
        cmd = raw.pop(0)

    ap = argparse.ArgumentParser(description="holdout 揭封前完整性闸门（只读）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--month", default=None, help="YYYY-MM；read 必填")
    ap.add_argument("--today", default=None, help="基准日 YYYY-MM-DD，默认今天（测试用）")
    ap.add_argument("--rehearse", action="store_true",
                    help="揭封演练：用夹具跑 1 号揭封四步（不读真实 sealed 结果）")
    ap.add_argument("--fixture", default=None,
                    help="演练夹具根目录；缺省在临时目录现造一套合成夹具，跑完即删")
    ap.add_argument("--keep", action="store_true", help="演练造出的临时夹具保留（排查用）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(raw)

    today = date.fromisoformat(args.today) if args.today else date.today()
    if args.rehearse or cmd == "rehearse":
        state = rehearse(args.fixture, month=args.month or _REHEARSAL_MONTH,
                         today=today, keep=args.keep)
        if args.json:
            print(json.dumps(state, ensure_ascii=False, indent=2))
        else:
            print(render_rehearsal(state))
        return EXIT_OK if state["ok"] else EXIT_BLOCKED
    if cmd == "read":
        if not args.month:
            print("read 需要 --month YYYY-MM")
            return EXIT_BLOCKED
        state = read_result(args.root, month=args.month, today=today)
    elif cmd == "report":
        if not args.month:
            print("report 需要 --month YYYY-MM")
            return EXIT_BLOCKED
        state = report_state(args.root, month=args.month)
    else:
        state = check(args.root, month=args.month, today=today)

    print(json.dumps(state, ensure_ascii=False, indent=2) if args.json else render(state))
    return {"OK": EXIT_OK, "BLOCKED": EXIT_BLOCKED, "MISMATCH": EXIT_BLOCKED,
            "REFUSED": EXIT_REFUSED}[state["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
