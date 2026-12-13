#!/usr/bin/env python3
"""scripts/daily_rows_snapshot.py — 每日日线行数快照（q-726；只读 data/）

要回答的问题：**昨天的行数，今天还在吗？** q-718 的截断回归只能用「跨度 + 全池日历」反推
应有行数（09-05 基线没有当日行数快照，见 `reports/daily_history_regression_2026.md`
§边界），反推出来的洞既可能是停牌、也可能是真截断。行数快照把这件事变成硬对账：
今天扫一遍，逐只记 `rows / first / last`；明天再扫一遍，`--diff` 直接给出有没有掉行。

用法：

    python scripts/daily_rows_snapshot.py                     # 今天第一份快照 + 与上一份 diff
    python scripts/daily_rows_snapshot.py --diff              # 只比，不落新快照（读最后一份）
    python scripts/daily_rows_snapshot.py --as-of 2026-12-07  # 补某一天（文件名用该日期）
    python scripts/daily_rows_snapshot.py --prev reports/daily_rows_snapshot/2026-12-07.json

产出：`reports/daily_rows_snapshot/<as_of>.json`，一天一份，**绝不覆盖已有快照**
（同名已存在且内容不同 → rc=3；内容完全一致 → rc=0，不动文件）。同日稍晚补扫用
`--force`，会另写成 `<as_of>.<HHMMSS>.json` 而不是盖掉上一份。

与回归对接：JSON 的 `codes[code]` 带 `rows/first/last`，正是
`scripts/daily_history_regression.py --previous` 读的字段，所以任何一份快照都能当
回归的「上一棒」，让 `ROWS_DROPPED` 这条 flag 从「跨度反推」升级成「逐日实测」。

只读：只 `open(csv, "r")` 读 `data/`，不写 `data/`、不写台账、不联网、不改默认策略。

退出码：

    0  正常（扫到文件；有 diff 也算正常——那是要报的结论）
    2  data 目录不存在 / 一个 CSV 都没扫到（不能静默当「行数 0 正常」）
    3  同名快照已存在且内容不同（拒绝覆盖；--force 另存）
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

DAILY_SUBDIRS: tuple[str, ...] = ("00", "30", "60", "68")
DEFAULT_DATA_DIR = "data"
DEFAULT_OUT_DIR = "reports/daily_rows_snapshot"

EXIT_OK = 0
EXIT_NO_DATA = 2
EXIT_SNAPSHOT_EXISTS = 3


def _rows_source():
    """复用 q-718 回归脚本的行数口径（表头外非空行），别另立一套数法。

    两套数法一旦漂移，快照与回归就会互相打架。找不到脚本时退回本文件内的等价实现。
    """
    path = Path(__file__).resolve().parent / "daily_history_regression.py"
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("daily_history_regression_for_snapshot", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    except (OSError, AttributeError, ImportError):  # pragma: no cover —— 脚本被单独拷走时才走这里
        return None


_mod = _rows_source()


def read_rows(path: Path) -> tuple[int, str, str]:
    """返回 (行数, 最老 bar 日期, 最新 bar 日期)。口径与 daily_history_regression 一致。"""
    if _mod is not None:
        st = _mod.read_stats(path)
        return st.rows, st.oldest, st.newest
    import csv

    rows, first, last = 0, "", ""
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            date = row[0].strip()
            if len(date) < 10 or date[4] != "-" or date[7] != "-":
                continue
            rows += 1
            if not first or date < first:
                first = date
            if not last or date > last:
                last = date
    return rows, first, last


def iter_csvs(data_dir: Path) -> Iterable[Path]:
    for sub in DAILY_SUBDIRS:
        d = data_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.csv")):
            yield p


@dataclass
class Entry:
    rows: int
    first: str = ""
    last: str = ""

    def as_dict(self) -> dict:
        return {"rows": self.rows, "first": self.first, "last": self.last}


@dataclass
class Snapshot:
    as_of: str
    data_dir: str
    codes: dict[str, Entry] = field(default_factory=dict)
    scanned_files: int = 0

    def totals(self) -> dict[str, int]:
        return {"codes": len(self.codes),
                "rows": sum(e.rows for e in self.codes.values()),
                "files": self.scanned_files}

    def payload(self, generated_at: str = "") -> dict:
        return {
            "schema": "daily-rows-snapshot/v1",
            "as_of": self.as_of,
            "generated_at_local": generated_at,
            "data_dir": self.data_dir,
            "scanned_files": self.scanned_files,
            "totals": self.totals(),
            "codes": {c: e.as_dict() for c, e in sorted(self.codes.items())},
        }


def scan(data_dir: Path, as_of: str) -> Snapshot:
    snap = Snapshot(as_of=as_of, data_dir=str(data_dir))
    for path in iter_csvs(data_dir):
        rows, first, last = read_rows(path)
        snap.codes[path.stem] = Entry(rows=rows, first=first, last=last)
        snap.scanned_files += 1
    return snap


def load_snapshot(path: Path) -> dict[str, Entry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    codes = raw.get("codes") or {}
    out: dict[str, Entry] = {}
    for code, entry in codes.items():
        if not isinstance(entry, dict):
            continue
        out[str(code)] = Entry(rows=int(entry.get("rows") or 0),
                               first=str(entry.get("first") or ""),
                               last=str(entry.get("last") or ""))
    return out


def previous_snapshot(out_dir: Path, as_of: str, exclude: Path | None = None) -> Path | None:
    """按文件名取「早于本次」的最后一份（文件名以日期开头，字典序即时间序）。"""
    if not out_dir.is_dir():
        return None
    picked: Path | None = None
    for p in sorted(out_dir.glob("*.json")):
        if exclude is not None and p.resolve() == exclude.resolve():
            continue
        if p.name[:10] >= as_of:
            continue
        picked = p
    return picked


def latest_snapshot(out_dir: Path) -> Path | None:
    if not out_dir.is_dir():
        return None
    files = sorted(out_dir.glob("*.json"))
    return files[-1] if files else None


@dataclass
class Diff:
    prev_label: str = ""
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    rows_up: list[tuple[str, int, int]] = field(default_factory=list)
    rows_down: list[tuple[str, int, int]] = field(default_factory=list)
    first_moved: list[tuple[str, str, str]] = field(default_factory=list)
    last_moved: list[tuple[str, str, str]] = field(default_factory=list)
    same: int = 0

    def has_prev(self) -> bool:
        return bool(self.prev_label)

    def as_dict(self) -> dict:
        return {
            "prev": self.prev_label,
            "added": self.added,
            "removed": self.removed,
            "rows_up": [{"code": c, "prev": p, "now": n} for c, p, n in self.rows_up],
            "rows_down": [{"code": c, "prev": p, "now": n} for c, p, n in self.rows_down],
            "first_moved": [{"code": c, "prev": p, "now": n} for c, p, n in self.first_moved],
            "last_moved": [{"code": c, "prev": p, "now": n} for c, p, n in self.last_moved],
            "unchanged": self.same,
        }


def diff_snapshots(prev: dict[str, Entry], cur: dict[str, Entry], prev_label: str) -> Diff:
    d = Diff(prev_label=prev_label)
    for code, e in cur.items():
        old = prev.get(code)
        if old is None:
            d.added.append(code)
            continue
        if e.rows > old.rows:
            d.rows_up.append((code, old.rows, e.rows))
        elif e.rows < old.rows:
            d.rows_down.append((code, old.rows, e.rows))
        else:
            d.same += 1
        if old.first and e.first and old.first != e.first:
            d.first_moved.append((code, old.first, e.first))
        if old.last and e.last and old.last != e.last:
            d.last_moved.append((code, old.last, e.last))
    for code in prev:
        if code not in cur:
            d.removed.append(code)
    return d


def render_diff(d: Diff, cur: Snapshot) -> str:
    t = cur.totals()
    lines: list[str] = []
    add = lines.append
    add(f"## 与上一份快照的差（{d.prev_label or '无前序'}）")
    add("")
    if not d.has_prev():
        add(f"首份快照，没有前序可比：{t['codes']} 只、{t['rows']} 行、{t['files']} 个文件。")
        add("")
        return "\n".join(lines)
    add(f"- 行数减少：**{len(d.rows_down)} 只**（截断的第一手证据，按 delta 从大到小列前 20）")
    add(f"- 行数增加：{len(d.rows_up)} 只｜新增代码：{len(d.added)} 只｜"
        f"消失代码：{len(d.removed)} 只｜首末 bar 变动：{len(d.first_moved)} / {len(d.last_moved)}｜未变：{d.same} 只")
    add("")
    if d.rows_down:
        add("| 代码 | 昨日行数 | 今日行数 | 减少 |")
        add("|---|---|---|---|")
        for code, old, now in sorted(d.rows_down, key=lambda x: (x[1] - x[2]), reverse=True)[:20]:
            add(f"| {code} | {old} | {now} | -{old - now} |")
        if len(d.rows_down) > 20:
            add(f"| … | 其余 {len(d.rows_down) - 20} 只见 JSON | | |")
        add("")
    if d.first_moved:
        add("首根 bar 变晚（基线前的历史被切掉）：" + "、".join(
            f"{c} {o}→{n}" for c, o, n in sorted(d.first_moved)[:10])
            + ("…" if len(d.first_moved) > 10 else ""))
        add("")
    if d.removed:
        add("整文件消失：" + "、".join(sorted(d.removed)[:15])
            + ("…" if len(d.removed) > 15 else ""))
        add("")
    return "\n".join(lines)


def render_report(snap: Snapshot, d: Diff, snap_path: Path | None) -> str:
    t = snap.totals()
    lines: list[str] = []
    add = lines.append
    add(f"# 日线行数快照（as_of {snap.as_of}）")
    add("")
    add("## 一句话")
    add("")
    if d.has_prev and d.rows_down:
        add(f"**{len(d.rows_down)} 只行数掉了**（最狠 {max(o - n for _, o, n in d.rows_down)} 行）；"
            f"{len(d.removed)} 只整文件消失。这是截断的硬证据，不用再靠跨度反推。")
    elif d.has_prev:
        add(f"相对上一份没有掉行（未变 {d.same} 只、新增 {len(d.added)} 只、行数增加 {len(d.rows_up)} 只）——"
            f"日线在长，没有截断。")
    else:
        add(f"首份快照：{t['codes']} 只、{t['rows']} 行、{t['files']} 个文件。从下一份起可逐日对账。")
    add("")
    add("## 口径")
    add("")
    add(f"- 数据：`data/{{00,30,60,68}}/*.csv`，扫到 {t['files']} 个文件")
    add("- 行数 = 表头外的**非空行**（首列为合法日期），口径直接复用 "
        "`scripts/daily_history_regression.py:read_stats`，两处不另立数法")
    add(f"- 快照：`{snap_path}`，一天一份、不覆盖；`codes[code]` 带 rows/first/last，"
        "正是回归 `--previous` 读的字段")
    add("- 只读：不写 `data/`、不写台账、不联网")
    add("")
    add(render_diff(d, snap))
    return "\n".join(lines).rstrip() + "\n"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _same_content(old_text: str, new_payload: dict) -> bool:
    """忽略 generated_at_local 的「同日是否同数据」判定，避免重跑把 mtime 也改了。"""
    try:
        old = json.loads(old_text)
    except ValueError:
        return False
    if not isinstance(old, dict):
        return False
    a = {k: v for k, v in old.items() if k != "generated_at_local"}
    b = {k: v for k, v in new_payload.items() if k != "generated_at_local"}
    return a == b


def write_snapshot(out_dir: Path, snap: Snapshot, force: bool) -> tuple[int, Path | None, str]:
    """写快照。返回 (rc, 落盘路径, 说明)。已存在且内容不同 → rc=3，绝不覆盖。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{snap.as_of}.json"
    payload = snap.payload(_now())
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    if target.exists():
        old = target.read_text(encoding="utf-8")
        if _same_content(old, payload):
            return EXIT_OK, target, "同名快照已存在且内容一致：不重写（mtime 不动）"
        if not force:
            return (EXIT_SNAPSHOT_EXISTS, None,
                    f"同名快照已存在且内容不同：{target}｜拒绝覆盖（同一天数据变了就说明"
                    f"白天有落盘；要留更晚一份用 --force 另存时间戳后缀）")
        alt = out_dir / f"{snap.as_of}.{datetime.now().strftime('%H%M%S')}.json"
        alt.write_text(text, encoding="utf-8", newline="\n")
        return EXIT_OK, alt, f"同日快照内容已变：另存新文件 {alt.name}（不覆盖 {target.name}）"
    target.write_text(text, encoding="utf-8", newline="\n")
    return EXIT_OK, target, f"写入 {target}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="每日日线行数快照（只读 data/）")
    ap.add_argument("--as-of", default=datetime.now().astimezone().strftime("%Y-%m-%d"))
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--prev", default=None, help="指定上一份快照；缺省取 --out-dir 里早于本次的最后一份")
    ap.add_argument("--diff", action="store_true", help="只打印与上一份的差，不落新快照")
    ap.add_argument("--diff-json", default=None, help="把 diff 写成机器可读 JSON")
    ap.add_argument("--force", action="store_true", help="同日再扫：另存时间戳后缀，不覆盖")
    ap.add_argument("--out-md", default=None, help="额外把本节报告写成 md")
    ap.add_argument("--no-write", action="store_true", help="只打印，不落快照")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    snap = scan(data_dir, args.as_of) if data_dir.is_dir() else Snapshot(
        as_of=args.as_of, data_dir=str(data_dir))

    if not data_dir.is_dir() or snap.scanned_files == 0:
        print(f"ERROR｜没扫到任何日线文件：data_dir={data_dir}（扫到 {snap.scanned_files} 个）")
        print("这不是「0 行正常」，是数据目录不在或空盘：先查 data 再谈对账。")
        return EXIT_NO_DATA

    if args.prev:
        prev_path = Path(args.prev)
        if not prev_path.exists():
            print(f"ERROR｜指定的上一份快照不存在：{prev_path}")
            return EXIT_NO_DATA
    else:
        prev_path = latest_snapshot(out_dir) if args.diff else previous_snapshot(out_dir, snap.as_of)
    prev_codes = load_snapshot(prev_path) if prev_path else {}
    d = diff_snapshots(prev_codes, snap.codes, str(prev_path) if prev_path else "")

    rc, written, note = EXIT_OK, None, "未落快照（--diff/--no-write）"
    if not args.no_write and not args.diff:
        rc, written, note = write_snapshot(out_dir, snap, args.force)
        if rc != EXIT_OK:
            print(f"REFUSE｜{note}")
            print(f"（旧快照没动：{out_dir / (snap.as_of + '.json')}）")
            return rc

    report = render_report(snap, d, written)
    print(report)
    print(f"快照: {note}")
    if args.diff_json:
        Path(args.diff_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.diff_json).write_text(
            json.dumps({"as_of": snap.as_of, "totals": snap.totals(), "diff": d.as_dict()},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"DIFF JSON: {args.diff_json}")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(report, encoding="utf-8")
        print(f"报告: {args.out_md}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
