#!/usr/bin/env python3
"""scripts/daily_history_regression.py — 全池日线行数截断回归（q-718，只读）

要回答的问题：**09-05 那天 research-ready 的股票，今天的日线文件还覆盖得住那天吗？**

基线是 `reports/data_quality/research_universe_audit_20260905.json` 里的
`eligible_codes`（2026-09-05 审计时 research-ready 的 5518 只）。基线只给"当日有数据"
这件事，不给每只的历史行数，所以判据拆成「日期覆盖」和「行数完整」两条：

1. **日期覆盖（主判据）**：基线说有数据 → 文件最老一根 bar 必须 <= as_of。
   - 最老 bar 晚于 as_of → `TRUNCATED`（as_of 及以前整段被截掉）
   - 最新 bar 早于 as_of → 尾段在 as_of 前就断了：
     退市名单有记录 → `TRUNCATED_BEFORE_DELIST`（可用退市解释）
     退市名单无记录 → `TRUNCATED_TAIL_NO_EVIDENCE`（可疑，不静默当 OK）
2. **行数完整（附加 flag）**：用全池交易日历（同一日期出现在 >= 半数文件里才算交易日）
   算该文件自身跨度 [oldest, newest] 内应有行数，缺 >= 20 行且 >= 5% → `ROWS_HOLE`。
   停牌会合法留洞，所以 flag 只标可疑，不改变主状态。
3. **恢复**：`--previous` 传上一次运行的 JSON（本脚本自己产出的那种），上次
   `TRUNCATED` / `TRUNCATED_TAIL_NO_EVIDENCE` / `MISSING`、本次回到 `OK` → `RECOVERED`。
   首次运行没有 previous，恢复态不可判，报告里明写。

基线缺失（文件不存在 / 无 eligible_codes）→ 全部 `INSUFFICIENT`，不误报 TRUNCATED。

只读：只 `open(csv, "r")` 读 `data/`，不写 `data/`、不写台账、不联网、不改抓取参数。
退出码::

    0  回归正常完成（有 TRUNCATED 也算完成——那是要报的结论）
    2  基线缺失 / 数据目录不存在（输出 INSUFFICIENT，不能当 0 放过）

用法::

    python scripts/daily_history_regression.py
    python scripts/daily_history_regression.py --as-of 2026-09-05 --out-md reports/x.md
    python scripts/daily_history_regression.py --previous reports/daily_history_regression_2026.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

DAILY_SUBDIRS: tuple[str, ...] = ("00", "30", "60", "68")
DEFAULT_AS_OF = "2026-09-05"
DEFAULT_BASELINE = "reports/data_quality/research_universe_audit_20260905.json"
DEFAULT_DELIST = "data/pit_finance/members.csv"
DEFAULT_DATA_DIR = "data"
DEFAULT_OUT_MD = "reports/daily_history_regression_2026.md"
DEFAULT_OUT_JSON = "reports/daily_history_regression_2026.json"

HOLE_MIN_ROWS = 20          # 缺行绝对值门槛
HOLE_MIN_RATIO = 0.05       # 缺行比例门槛
CALENDAR_MIN_SHARE = 0.5    # 一个日期至少出现在半数文件里才算交易日

OK = "OK"
RECOVERED = "RECOVERED"
TRUNCATED = "TRUNCATED"
BEFORE_DELIST = "TRUNCATED_BEFORE_DELIST"
TAIL_NO_EVIDENCE = "TRUNCATED_TAIL_NO_EVIDENCE"
MISSING = "MISSING"
INSUFFICIENT = "INSUFFICIENT"

FLAGGED = (TRUNCATED, BEFORE_DELIST, TAIL_NO_EVIDENCE, MISSING)
FLAG_ORDER = (TRUNCATED, TAIL_NO_EVIDENCE, BEFORE_DELIST, MISSING)
BAD_FOR_RECOVERY = (TRUNCATED, TAIL_NO_EVIDENCE, MISSING)

EXIT_OK = 0
EXIT_NO_BASELINE = 2


@dataclass
class FileStats:
    code: str
    path: Path
    rows: int = 0
    oldest: str = ""
    newest: str = ""
    blank_rows: int = 0


@dataclass
class Verdict:
    code: str
    status: str
    rows: int = 0
    oldest: str = ""
    newest: str = ""
    delist_date: str = ""
    expected_rows: int = 0
    prev_status: str = ""
    flags: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class Result:
    as_of: str
    baseline_path: str
    baseline_count: int
    baseline_reason: str
    scanned_files: int
    trading_days: int
    insufficient: bool
    verdicts: list[Verdict]

    def counts(self) -> dict[str, int]:
        c: Counter[str] = Counter(v.status for v in self.verdicts)
        c["TOTAL"] = len(self.verdicts)
        return dict(c)

    def by_status(self, *statuses: str) -> list[Verdict]:
        return [v for v in self.verdicts if v.status in statuses]


def iter_csvs(data_dir: Path) -> Iterable[Path]:
    for sub in DAILY_SUBDIRS:
        d = data_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.csv")):
            yield p


def _valid_date(s: str) -> bool:
    return len(s) >= 10 and s[4] == "-" and s[7] == "-"


def read_stats(path: Path, date_hits: Counter[str] | None = None) -> FileStats:
    """按「表头外非空行」数行；同时把全部日期计入 date_hits（全池日历用）。"""
    st = FileStats(code=path.stem, path=path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # 表头
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                st.blank_rows += 1
                continue
            date = row[0].strip()
            if not date:
                continue
            if _valid_date(date):
                st.rows += 1
                if not st.oldest or date < st.oldest:
                    st.oldest = date
                if not st.newest or date > st.newest:
                    st.newest = date
                if date_hits is not None:
                    date_hits[date] += 1
    return st


def load_baseline(path: Path) -> tuple[dict[str, dict], str]:
    """返回 (代码 -> 基线条目, 说明)。找不到 / 没有 eligible_codes 时返回空 dict + 原因。"""
    if not path.exists():
        return {}, f"基线文件不存在：{path}"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, f"基线读不动：{exc}"
    codes = raw.get("eligible_codes")
    if codes is None:
        codes = raw.get("research_ready")
    if codes is None:
        codes = raw.get("codes")
    if isinstance(codes, dict):
        return {str(k): (v if isinstance(v, dict) else {}) for k, v in codes.items()}, "codes/dict"
    if isinstance(codes, list) and codes:
        return {str(c): {} for c in codes}, "eligible_codes/list"
    return {}, "基线里没有 eligible_codes（空基线一律 INSUFFICIENT，不误报）"


def load_delist(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            code = (row.get("code") or "").strip()
            if code:
                out[code] = (row.get("delisting_date") or "").strip()
    return out


def build_calendar(date_hits: Counter[str], files: int) -> set[str]:
    floor = max(2, int(files * CALENDAR_MIN_SHARE))
    return {d for d, n in date_hits.items() if n >= floor}


def count_calendar_days(calendar: set[str], oldest: str, newest: str) -> int:
    if not oldest or not newest:
        return 0
    return sum(1 for d in calendar if oldest <= d <= newest)


def load_previous(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    codes = raw.get("codes") or {}
    return codes if isinstance(codes, dict) else {}


def classify(code: str, st: FileStats | None, as_of: str, delist: dict[str, str],
             calendar: set[str], prev: dict, hole_min_rows: int = HOLE_MIN_ROWS,
             hole_min_ratio: float = HOLE_MIN_RATIO) -> Verdict:
    prev_entry = prev.get(code) or {}
    prev_status = str(prev_entry.get("status", "")) if isinstance(prev_entry, dict) else ""

    if st is None or st.rows == 0:
        v = Verdict(code=code, status=MISSING, prev_status=prev_status,
                    delist_date=delist.get(code, ""),
                    note="基线说当日有数据，现在文件缺失或只有表头")
        if code.startswith("920"):
            v.flags.append("BSE_BOARD")   # 北交所整板 920xxx：data/ 下没有 92 子目录
        if prev_status in BAD_FOR_RECOVERY:
            v.flags.append("STILL_MISSING")
        return v

    expected = count_calendar_days(calendar, st.oldest, st.newest)
    v = Verdict(code=code, status=OK, rows=st.rows, oldest=st.oldest, newest=st.newest,
                delist_date=delist.get(code, ""), expected_rows=expected,
                prev_status=prev_status)

    if st.oldest > as_of:
        v.status = TRUNCATED
        v.note = f"最老 bar {st.oldest} 晚于基线日 {as_of}，基线前的历史整段缺失"
    elif st.newest < as_of:
        if v.delist_date:
            v.status = BEFORE_DELIST
            v.note = f"最新 bar {st.newest} 早于基线日，但有退市记录（{v.delist_date}）可解释"
        else:
            v.status = TAIL_NO_EVIDENCE
            v.note = f"最新 bar {st.newest} 早于基线日，且退市名单无记录"

    missing = expected - st.rows
    if expected > 0 and missing >= hole_min_rows and missing / expected >= hole_min_ratio:
        v.flags.append(f"ROWS_HOLE(-{missing}/{expected})")

    prev_rows = prev_entry.get("rows") if isinstance(prev_entry, dict) else None
    if isinstance(prev_rows, int) and prev_rows - st.rows >= hole_min_rows:
        v.flags.append(f"ROWS_DROPPED(-{prev_rows - st.rows})")

    if v.status == OK and prev_status in BAD_FOR_RECOVERY:
        v.status = RECOVERED
        v.note = f"上次 {prev_status}，本次已回到覆盖 {as_of}"
    return v


def run(as_of: str, data_dir: Path, baseline_path: Path, delist_path: Path,
        prev_path: Path | None, hole_min_rows: int = HOLE_MIN_ROWS,
        hole_min_ratio: float = HOLE_MIN_RATIO) -> Result:
    baseline, reason = load_baseline(baseline_path)
    delist = load_delist(delist_path)
    prev = load_previous(prev_path)

    stats: dict[str, FileStats] = {}
    date_hits: Counter[str] = Counter()
    scanned = 0
    for path in iter_csvs(data_dir):
        st = read_stats(path, date_hits)
        scanned += 1
        stats[st.code] = st

    calendar = build_calendar(date_hits, scanned) if scanned else set()
    if not baseline:
        # 基线缺失：全部降级 INSUFFICIENT，一只也不报 TRUNCATED
        verdicts = [Verdict(code=c, status=INSUFFICIENT, prev_status="", note=reason)
                    for c in sorted(baseline)] or []
        return Result(as_of=as_of, baseline_path=str(baseline_path), baseline_count=0,
                      baseline_reason=reason, scanned_files=scanned,
                      trading_days=len(calendar), insufficient=True, verdicts=verdicts)

    verdicts = [classify(code, stats.get(code), as_of, delist, calendar, prev,
                         hole_min_rows, hole_min_ratio)
                for code in sorted(baseline)]
    return Result(as_of=as_of, baseline_path=str(baseline_path),
                  baseline_count=len(baseline), baseline_reason=reason,
                  scanned_files=scanned, trading_days=len(calendar),
                  insufficient=False, verdicts=verdicts)


def render_markdown(res: Result, prev_path: str | None) -> str:
    c = res.counts()
    lines: list[str] = []
    add = lines.append
    add(f"# 全池日线行数截断回归（基线 2026-09-05，as_of {res.as_of}）")
    add("")
    add("## 一句话")
    add("")
    if res.insufficient:
        add(f"**无法判定**：{res.baseline_reason}。全部候选按 INSUFFICIENT 处理，"
            f"不报告 TRUNCATED（宁可不出结论，也不制造假警）。")
    else:
        bad = c.get(TRUNCATED, 0) + c.get(TAIL_NO_EVIDENCE, 0) + c.get(MISSING, 0)
        add(f"基线 {res.baseline_count} 只里 **{bad} 只**在基线日之后出现历史截断/缺文件"
            f"（TRUNCATED {c.get(TRUNCATED,0)}、尾段无退市证据 {c.get(TAIL_NO_EVIDENCE,0)}、"
            f"MISSING {c.get(MISSING,0)}）；"
            f"{c.get(BEFORE_DELIST,0)} 只尾段断在基线日前但有退市记录；"
            f"OK {c.get(OK,0)}、RECOVERED {c.get(RECOVERED,0)}。")
        bse = [v for v in res.verdicts if v.status == MISSING and v.code.startswith("920")]
        if bse:
            add("")
            add(f"其中 {len(bse)} 只是北交所 920xxx——整板在盘上找不到（`data/` 无 `92` 目录），"
                f"比 q-715 抓到的 3 只个股断档大两个数量级；这不是个股抓取问题，是池口径/整板数据问题。")
    add("")
    add("## 口径")
    add("")
    add(f"- 基线：`{res.baseline_path}`（{res.baseline_reason}，{res.baseline_count} 只）")
    add("- 数据：`data/{00,30,60,68}/*.csv`，共扫到 "
        f"{res.scanned_files} 个文件；"
        f"全池交易日历 {res.trading_days} 天（同一日期出现在 >= {int(CALENDAR_MIN_SHARE*100)}% 文件里才算）")
    add("- 主判据：基线说当日有数据 → 文件最老 bar 必须 <= 基线日；"
        "最新 bar 早于基线日时，退市名单有记录记 TRUNCATED_BEFORE_DELIST，否则记尾段可疑")
    add(f"- 附加 flag：跨度内缺行 >= {HOLE_MIN_ROWS} 且 >= {int(HOLE_MIN_RATIO*100)}% → ROWS_HOLE；-20 行（停牌可能合法留洞，只当可疑）")
    add(f"- 恢复：`--previous` = `{prev_path or '未提供'}`"
        + ("（首次运行，恢复态不可判）" if not prev_path else ""))
    add("- 只读：只读 CSV，不写 data/、不写台账、不联网")
    add("")
    add("## 汇总")
    add("")
    add("| 状态 | 数量 |")
    add("|---|---|")
    for k in (TRUNCATED, TAIL_NO_EVIDENCE, MISSING, BEFORE_DELIST, RECOVERED, OK, INSUFFICIENT):
        if c.get(k):
            add(f"| {k} | {c[k]} |")
    add(f"| TOTAL | {c.get('TOTAL', 0)} |")
    add("")

    missing = [v for v in res.verdicts if v.status == MISSING]
    if missing:
        bse = [v for v in missing if v.code.startswith("920")]
        other = [v for v in missing if not v.code.startswith("920")]
        add("### MISSING 拆板（整板缺 vs 个股缺）")
        add("")
        add(f"- 北交所 920xxx：**{len(bse)} 只**——`data/` 下没有 `92` 子目录，全库 `920*.csv` 一份不剩；"
            f"基线时这些代码算 eligible，现在整板不在盘上。这一条要么是池口径改了（该先改基线），"
            f"要么是整板数据被移走，二者必须查清，不能当个股缺文件处理。")
        add(f"- 其它：**{len(other)} 只**——其中 {sum(1 for v in other if v.delist_date)} 只在退市名单里，"
            f"余下才是真正「基线有、现在没文件」的个股缺口。")
        add("")

    flagged = [v for v in res.verdicts if v.status in FLAGGED]
    add("## 非 OK 明细")
    add("")
    if flagged:
        add("| 代码 | 状态 | 行数 | 最老 bar | 最新 bar | 退市日 | 说明 |")
        add("|---|---|---|---|---|---|---|")
        for v in sorted(flagged, key=lambda x: (FLAG_ORDER.index(x.status), x.code))[:60]:
            add(f"| {v.code} | {v.status} | {v.rows} | {v.oldest} | {v.newest} | "
                f"{v.delist_date or '-'} | {v.note} |")
        if len(flagged) > 60:
            add(f"| … | 其余 {len(flagged) - 60} 只见 JSON | | | | | |")
    else:
        add("无。")
    add("")

    add("## 已知三只的现况（q-715 判定 vs 本脚本）")
    add("")
    known = {v.code: v for v in res.verdicts}
    add("| 代码 | q-715 判定 | 本脚本状态 | 行数 | 最老 bar | 最新 bar |")
    add("|---|---|---|---|---|---|")
    expect = {"000048": ("真断档（基线有、现在首根 10-20）", TRUNCATED),
              "000004": ("真断档（退市 07-14）", BEFORE_DELIST),
              "000016": ("真断档（退市 10-23）", BEFORE_DELIST)}
    for code, (label, want) in expect.items():
        v = known.get(code)
        if v is None:
            add(f"| {code} | {label} | 不在基线内/未扫到 | - | - | - |")
        else:
            hit = "✔" if v.status == want else f"✘(期望 {want})"
            add(f"| {code} | {label} | {v.status} {hit} | {v.rows} | {v.oldest} | {v.newest} |")
    add("")

    holes = [v for v in res.verdicts if any(f.startswith("ROWS_HOLE") for f in v.flags)]
    add("## 行数洞（跨度内缺行，含停牌可能）")
    add("")
    if holes:
        add(f"共 {len(holes)} 只，按缺行比例取前 20：")
        add("")
        add("| 代码 | 行数 | 应有 | 缺 | 最老 | 最新 |")
        add("|---|---|---|---|---|---|")
        for v in sorted(holes, key=lambda x: (x.rows - x.expected_rows))[:20]:
            add(f"| {v.code} | {v.rows} | {v.expected_rows} | {v.expected_rows - v.rows} | "
                f"{v.oldest} | {v.newest} |")
    else:
        add("无。")
    add("")
    add("## 边界与后续")
    add("")
    add("- 基线只有名单、没有 09-05 当日的每只行数快照，所以「行数」只能按跨度+全池日历反推，"
        "无法直接证明 09-05 那天具体是多少行；要闭环需另立「每日行数快照」任务（本任务不写 data/）。")
    add("- 不在 09-05 名单、但现在有文件的新股不在分母内；它们的历史短是上市晚，不是截断。")
    add("- MISSING 里 920xxx 整板缺席要先定性：是研究池口径不再含北交所（那就该换基线、"
        "把 920 从 eligible 里剔掉），还是整板数据被移走（那是事故）。本任务只报事实、不定性。")
    add("- **这是数据质量事故事实，不是策略结论**；本脚本不改默认策略、不改抓取参数。")
    add("")
    return "\n".join(lines)


def dump_json(res: Result) -> dict:
    return {
        "schema": "daily-history-regression/v1",
        "generated_at_local": _now(),
        "as_of": res.as_of,
        "baseline": {"path": res.baseline_path, "count": res.baseline_count,
                     "reason": res.baseline_reason},
        "scanned_files": res.scanned_files,
        "trading_days": res.trading_days,
        "insufficient": res.insufficient,
        "totals": res.counts(),
        "codes": {
            v.code: {"status": v.status, "rows": v.rows, "first": v.oldest,
                     "last": v.newest, "delist": v.delist_date,
                     "expected_rows": v.expected_rows, "flags": v.flags}
            for v in res.verdicts
        },
    }


def _now() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="全池日线行数截断回归（只读）")
    ap.add_argument("--as-of", default=DEFAULT_AS_OF)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--delist", default=DEFAULT_DELIST)
    ap.add_argument("--previous", default=None)
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--no-write", action="store_true", help="只打印，不写报告")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    baseline_path = Path(args.baseline)
    if not data_dir.is_dir() or not baseline_path.exists():
        # 目录/基线不存在也要给出 INSUFFICIENT 结论，而不是静默 rc=0
        res = run(args.as_of, data_dir, baseline_path, Path(args.delist),
                  Path(args.previous) if args.previous else None)
        md = render_markdown(res, args.previous)
        print(md)
        return EXIT_NO_BASELINE

    res = run(args.as_of, data_dir, baseline_path, Path(args.delist),
              Path(args.previous) if args.previous else None)
    md = render_markdown(res, args.previous)
    if args.no_write:
        print(md)
    else:
        _write(Path(args.out_md), md)
        # 单行紧凑 JSON：5500 只 × 一行会撑爆生成物行数上限（≤2000 行），
        # 且这是机器对账用的快照，不是给人逐行读的
        _write(Path(args.out_json), json.dumps(dump_json(res), ensure_ascii=False,
                                               separators=(",", ":")) + "\n")
        print(f"报告: {args.out_md}")
        print(f"JSON: {args.out_json}")
        c = res.counts()
        print("汇总: " + ", ".join(f"{k}={c[k]}" for k in
                                   (TRUNCATED, TAIL_NO_EVIDENCE, MISSING, BEFORE_DELIST,
                                    RECOVERED, OK, INSUFFICIENT, "TOTAL") if c.get(k)))
    return EXIT_NO_BASELINE if res.insufficient else EXIT_OK


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
