"""蒸馏夜间窗口「产物到账」核对（只读，一条命令在 04:20 跑）。

答四件事：manifest 目标 vs 已入账差多少、样本目录实际几行合格几行、本轮窗口新增
多少条与起止时刻、坏样本三类（空/截断/重复）各几条。

口径（与 ``qwen_tuning/distill_batch.py`` / ``ops/check_night.py --distill`` 对齐）：
  - **已入账以 ``hashes.jsonl`` 的唯一 hash 为准**，manifest 只作兜底：整窗 manifest
    只在收尾时写一次，窗口在跑的几小时里它是旧数（2026-12-07 06:35 窗口样本已到
    1157、manifest 还写 1026），拿它判到账会误报。
  - 会话切分沿用 ``check_night``：ledger 相邻两条间隔 >30 分钟即另一轮窗口。
  - 指纹沿用 ``distill_batch.sample_hash``：``sha1(json({"task","user","assistant"}))``，
    行里自带 ``hash`` 时优先用它。

退出码：0 = 到账齐且无坏样本、账目一致；1 = 读得到数据但没到齐 / 有坏样本 /
账目不一致（窗口在跑时 manifest 滞后不算不一致）；2 = 数据不足或缺失（目录/文件缺、
manifest 非法或缺 target、样本 0 行、ledger 缺、指定窗口无产出），stderr 指名缺哪个。

不改蒸馏配置、不启动训练、不写任何文件（``--report`` 显式要才写一份 markdown）。

用法：
    .venv\\Scripts\\python.exe scripts\\distill_arrival_check.py            # 只认 04:10-04:20
    .venv\\Scripts\\python.exe scripts\\distill_arrival_check.py --session last --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import datetime, time as Time, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch"
DEFAULT_LEDGER = REPO_ROOT / "data" / "logs" / "distill_window_runs.jsonl"
SESSION_GAP_MINUTES = 30.0
# 台账 ts 是 run 退出的瞬间，样本可能稍后才落盘；本轮新增末端放宽 2 分钟。
SESSION_TAIL_GRACE_MINUTES = 2.0
DEFAULT_EXPECT_START = Time(4, 10)
DEFAULT_EXPECT_END = Time(4, 20)
BAD_KEYS = ("empty", "truncated", "duplicate")


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sample_fingerprint(task: str, user: str, assistant: str) -> str:
    """与 distill_batch.sample_hash 同口径；行里没 hash 字段时用它兜底。"""
    basis = json.dumps({"task": task, "user": user, "assistant": assistant},
                       ensure_ascii=False, sort_keys=True)
    return _sha1(basis)


def _parse_dt(value: object) -> datetime | None:
    """统一成「本机本地时间、无 tzinfo」：ledger 的 ts 不带时区，hashes 的 at 带 +08:00，
    直接比较会抛 offset-naive/aware；先 astimezone 到本机再抹掉 tzinfo。"""
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone().replace(tzinfo=None)
    return stamp


@dataclass
class SampleScan:
    rows: int = 0                 # 非空行数
    blank_lines: int = 0
    bad_lines: int = 0            # 整行不是 JSON
    bad: dict[str, int] = field(default_factory=lambda: {k: 0 for k in BAD_KEYS})
    good: int = 0
    by_task: dict[str, int] = field(default_factory=dict)
    samples: list[dict] = field(default_factory=list)   # 最多留 3 条坏样本证据

    @property
    def bad_total(self) -> int:
        return sum(self.bad.values())


def _bad_evidence(kind: str, lineno: int, detail: str, samples: list[dict]) -> None:
    if len(samples) < 3:
        samples.append({"kind": kind, "line": lineno, "detail": detail})


def _assistant_of(record: dict) -> tuple[str, str]:
    """返回 (user 文本, assistant 文本)；结构不对时给空串。"""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return "", ""
    user = assistant = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role, content = msg.get("role"), msg.get("content")
        if not isinstance(content, str):
            continue
        if role == "user" and not user:
            user = content
        elif role == "assistant":
            assistant = content
    return user, assistant


def _looks_truncated(text: str) -> str | None:
    """截断的三种可判形态：悬空转义、替换字符、JSON 形态但解不开。"""
    if text.rstrip().endswith("\\"):
        return "结尾悬空转义"
    if "\ufffd" in text:
        return "含替换字符 U+FFFD（编码截断）"
    head = text.lstrip()[:1]
    if head in ("{", "["):
        try:
            json.loads(text)
        except ValueError as exc:
            return f"JSON 解不开：{exc}"
    return None


def scan_samples(path: Path) -> SampleScan:
    """只读扫 samples.jsonl；坏样本三类各记一次（空 > 截断 > 重复，互不重复计）。"""
    stats = SampleScan()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            raw = line.strip()
            if not raw:
                stats.blank_lines += 1
                continue
            stats.rows += 1
            try:
                record = json.loads(raw)
            except ValueError as exc:
                stats.bad_lines += 1
                stats.bad["truncated"] += 1
                _bad_evidence("truncated", lineno, f"整行不是 JSON：{exc}", stats.samples)
                continue
            if not isinstance(record, dict):
                stats.bad["truncated"] += 1
                _bad_evidence("truncated", lineno, "整行不是对象", stats.samples)
                continue

            user, assistant = _assistant_of(record)
            if not user.strip() or not assistant.strip():
                stats.bad["empty"] += 1
                _bad_evidence("empty", lineno, "user 或 assistant 为空", stats.samples)
                continue
            reason = _looks_truncated(assistant)
            if reason:
                stats.bad["truncated"] += 1
                _bad_evidence("truncated", lineno, reason, stats.samples)
                continue

            task = str(record.get("task") or "")
            fp = str(record.get("hash") or "") or sample_fingerprint(
                task, user, assistant)
            if fp in seen:
                stats.bad["duplicate"] += 1
                _bad_evidence("duplicate", lineno, f"hash {fp[:12]} 重复", stats.samples)
                continue
            seen.add(fp)
            stats.good += 1
            stats.by_task[task] = stats.by_task.get(task, 0) + 1
    return stats


@dataclass
class HashScan:
    unique: int = 0
    rows: int = 0
    stamps: list[datetime] = field(default_factory=list)


def scan_hashes(path: Path) -> HashScan:
    stats = HashScan()
    uniq: set[str] = set()
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            stats.rows += 1
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            digest = str(record.get("hash") or "")
            if not digest:
                continue
            uniq.add(digest)
            stamp = _parse_dt(record.get("at"))
            if stamp is not None:
                stats.stamps.append(stamp)
    stats.unique = len(uniq)
    return stats


@dataclass
class Session:
    start: datetime
    end: datetime
    runs: int = 0
    done_before: int | None = None
    done_after: int | None = None
    added: int = 0

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0


def build_sessions(ledger_rows: list[dict], gap_minutes: float = SESSION_GAP_MINUTES) -> list[Session]:
    """把 ledger 按「相邻两条间隔 > gap」切成会话，语义与 check_night 一致。"""
    sessions: list[Session] = []
    current: Session | None = None
    last_ts: datetime | None = None
    for row in ledger_rows:
        ts = _parse_dt(row.get("ts"))
        if ts is None:
            continue
        if current is None or last_ts is None or \
                (ts - last_ts).total_seconds() > gap_minutes * 60:
            current = Session(start=ts, end=ts, done_before=_as_int(row.get("done_before")))
            sessions.append(current)
        else:
            current.end = ts
        last_ts = ts
        current.runs += 1
        current.end = ts
        after = _as_int(row.get("done_after"))
        if after is not None:
            current.done_after = after
            if current.done_before is None:
                current.done_before = _as_int(row.get("done_before"))
        added = _as_int(row.get("added"))
        if added is not None:
            current.added += added
    return sessions


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def pick_session(sessions: list[Session], mode: str, on_date: Date,
                 expect_start: Time, expect_end: Time) -> tuple[Session | None, str]:
    """window 模式只认与 [expect_start, expect_end] 有交集的会话；last 模式取最新。"""
    if not sessions:
        return None, "ledger 里没有任何可用行"
    if mode == "last":
        return sessions[-1], ""
    lo = datetime.combine(on_date, expect_start)
    hi = datetime.combine(on_date, expect_end)
    hits = [s for s in sessions if s.start <= hi and s.end >= lo]
    if not hits:
        last = sessions[-1]
        return None, (f"{on_date:%Y-%m-%d} {expect_start:%H:%M}-{expect_end:%H:%M} 窗口无产出；"
                      f"ledger 最后一条会话是 {last.start:%Y-%m-%d %H:%M}→{last.end:%H:%M}"
                      f"（台账自报新增 {last.added}）")
    return hits[-1], ""


@dataclass
class Report:
    verdict: str = "PASS"
    rc: int = 0
    failures: list[str] = field(default_factory=list)    # rc=2 的缺失项
    warnings: list[str] = field(default_factory=list)    # 不致命但要知道
    target: int | None = None
    manifest_done: int | None = None
    arrived: int | None = None
    arrived_source: str = ""
    samples_rows: int = 0
    samples_good: int = 0
    bad: dict[str, int] = field(default_factory=lambda: {k: 0 for k in BAD_KEYS})
    bad_evidence: list[dict] = field(default_factory=list)
    session: Session | None = None
    session_added: int = 0
    session_cum: tuple[int, int] | None = None
    checks: list[str] = field(default_factory=list)
    as_of: str = ""

    def add_failure(self, text: str) -> None:
        self.failures.append(text)
        self.verdict = "CANNOT_JUDGE"
        self.rc = 2

    def bad_total(self) -> int:
        return sum(self.bad.values())


def _load_manifest(path: Path, report: Report) -> dict | None:
    if not path.is_file():
        report.add_failure(f"缺 {path.name}（{path}）")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        report.add_failure(f"{path.name} 不是合法 JSON：{exc}")
        return None
    if not isinstance(data, dict):
        report.add_failure(f"{path.name} 顶层不是对象")
        return None
    target = data.get("target")
    if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
        report.add_failure(f"{path.name} 缺合法 target（现为 {target!r}）")
        return None
    done = data.get("done")
    if isinstance(done, bool) or not isinstance(done, int):
        report.warnings.append(f"{path.name} 缺 done，已入账只认 hashes/样本行")
        data["done"] = None
    return data


def evaluate(directory: Path, ledger_path: Path, *, mode: str = "window",
             on_date: Date | None = None, expect_start: Time = DEFAULT_EXPECT_START,
             expect_end: Time = DEFAULT_EXPECT_END) -> Report:
    report = Report(as_of=datetime.now().isoformat(timespec="seconds"))

    if not directory.is_dir():
        report.add_failure(f"缺蒸馏产物目录 {directory}")
        return report
    manifest_path = directory / "manifest.json"
    samples_path = directory / "samples.jsonl"
    hashes_path = directory / "hashes.jsonl"

    manifest = _load_manifest(manifest_path, report)
    if manifest is not None:
        report.target = int(manifest["target"])
        done = manifest.get("done")
        report.manifest_done = int(done) if isinstance(done, int) else None

    if not samples_path.is_file():
        report.add_failure(f"缺 samples.jsonl（{samples_path}）")
        return report
    scan = scan_samples(samples_path)
    report.samples_rows = scan.rows
    report.samples_good = scan.good
    report.bad = dict(scan.bad)
    report.bad_evidence = scan.samples
    if scan.rows == 0:
        report.add_failure(f"samples.jsonl 0 行（{samples_path}）：数据不足，无从判到账")
        return report

    hashes: HashScan | None = None
    if hashes_path.is_file():
        hashes = scan_hashes(hashes_path)
        report.arrived = hashes.unique
        report.arrived_source = "hashes.jsonl 唯一 hash"
        if hashes.unique == 0:
            report.add_failure(f"hashes.jsonl 有 {hashes.rows} 行但 0 个可用 hash"
                               "（数据不足，改判样本行）")
    else:
        report.arrived = scan.good
        report.arrived_source = "samples.jsonl 合格行（hashes.jsonl 缺失，已降级）"
        report.warnings.append(f"缺 hashes.jsonl（{hashes_path}），已入账数退回样本合格行，"
                               "manifest 真伪无法交叉验")

    if not ledger_path.is_file():
        report.add_failure(f"缺窗口台账 {ledger_path.name}（{ledger_path}），无法给出本轮起止")
    else:
        rows = []
        for line in ledger_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        sessions = build_sessions(rows)
        if not sessions:
            report.add_failure(f"{ledger_path.name} 没有可解析的会话行")
        else:
            chosen, why = pick_session(sessions, mode, on_date or Date.today(),
                                       expect_start, expect_end)
            if chosen is None:
                report.add_failure(why)
            else:
                report.session = chosen
                report.session_added = chosen.added
                if hashes is not None:
                    # 台账的 done_before 可能滞后（实测 12-07 11:53 那条写 1848，真实累计
                    # 1956），所以「本轮新增」以 hashes 的落盘时刻为准，台账 added 只作对照。
                    before = sum(1 for t in hashes.stamps if t <= chosen.start)
                    cutoff = chosen.end + timedelta(minutes=SESSION_TAIL_GRACE_MINUTES)
                    after = sum(1 for t in hashes.stamps if t <= cutoff)
                    report.session_added = after - before
                    report.session_cum = (before, after)
                    gap = chosen.added - report.session_added
                    if abs(gap) > max(5, round(report.session_added * 0.1)):
                        report.warnings.append(
                            f"台账自报新增 {chosen.added} ≠ hashes 时段新增 "
                            f"{report.session_added}（差 {gap:+d}；done_before 滞后是已知成因，"
                            "以 hashes 为准）")

    arrived = report.arrived
    if report.manifest_done is not None and arrived is not None:
        stale = False
        try:
            stale = samples_path.stat().st_mtime > manifest_path.stat().st_mtime + 1
        except OSError:
            pass
        if report.manifest_done != arrived:
            if stale:
                report.warnings.append(
                    f"manifest.done={report.manifest_done} 落后于样本文件（档案比样本旧），"
                    f"窗口可能仍在跑；以 hashes 的 {arrived} 为准")
            else:
                report.verdict = "FAIL" if report.rc == 0 else report.verdict
                report.rc = max(report.rc, 1)
                report.warnings.append(
                    f"账目不一致：manifest.done={report.manifest_done} ≠ 已入账 {arrived}"
                    f"（差 {report.manifest_done - arrived:+d}）")
        else:
            report.checks.append(f"manifest.done={report.manifest_done} == 已入账 {arrived} ✓")

    if hashes is not None and scan.good != hashes.unique:
        report.verdict = "FAIL" if report.rc == 0 else report.verdict
        report.rc = max(report.rc, 1)
        report.warnings.append(
            f"样本合格行 {scan.good} ≠ hashes 唯一 {hashes.unique}"
            f"（差 {scan.good - hashes.unique:+d}）")

    if report.bad_total():
        report.verdict = "FAIL" if report.rc == 0 else report.verdict
        report.rc = max(report.rc, 1)

    if arrived is not None and report.target is not None and arrived < report.target:
        report.verdict = "FAIL" if report.rc == 0 else report.verdict
        report.rc = max(report.rc, 1)

    if report.rc == 0:
        report.verdict = "PASS"
        report.checks.append(f"到账齐：{arrived}/{report.target}，坏样本 0，账目一致")
    elif report.rc == 1:
        report.verdict = "INCOMPLETE"
    else:
        report.verdict = "CANNOT_JUDGE"
    return report


def render_text(report: Report) -> str:
    lines = [f"蒸馏到账核对 {report.as_of}", ""]
    if report.target is not None:
        done = report.manifest_done if report.manifest_done is not None else "?"
        lines.append(f"manifest：target={report.target} done={done}")
    arrived = report.arrived if report.arrived is not None else 0
    if report.target:
        lines.append(f"已入账：{arrived}/{report.target}"
                     f"（缺口 {max(report.target - arrived, 0)}）｜口径={report.arrived_source}")
    else:
        lines.append(f"已入账：{arrived}（口径={report.arrived_source}）")
    lines.append(f"样本目录：{report.samples_rows} 行，合格 {report.samples_good} 行")
    bad = report.bad
    lines.append("坏样本：合计 {t}（空 {e} / 截断 {tr} / 重复 {d}）".format(
        t=report.bad_total(), e=bad["empty"], tr=bad["truncated"], d=bad["duplicate"]))
    for item in report.bad_evidence:
        lines.append(f"  - L{item['line']} {item['kind']}：{item['detail']}")
    if report.session is not None:
        s = report.session
        lines.append(f"本轮窗口：{s.start:%Y-%m-%d %H:%M:%S} → {s.end:%H:%M:%S}"
                     f"（{s.minutes:.1f} 分钟，{s.runs} 次 run）")
        lines.append(f"本轮新增：{report.session_added} 条"
                     + (f"（hashes 累计 {report.session_cum[0]}→{report.session_cum[1]}）"
                        if report.session_cum else "")
                     + f"；台账自报 {s.added}")
    for note in report.checks:
        lines.append(f"✓ {note}")
    for note in report.warnings:
        lines.append(f"! {note}")
    for note in report.failures:
        lines.append(f"✗ {note}")
    lines.append("")
    lines.append(f"结论：{report.verdict}（rc={report.rc}）")
    return "\n".join(lines)


def render_markdown(report: Report) -> str:
    arrived = report.arrived if report.arrived is not None else 0
    bad = report.bad
    out = ["# 蒸馏夜间窗口到账核对", "",
           f"- 生成时刻：{report.as_of}",
           f"- 结论：**{report.verdict}**（rc={report.rc}）", ""]
    out += ["| 项 | 值 |", "|---|---|",
            f"| manifest target | {report.target if report.target is not None else '缺'} |",
            f"| manifest done | {report.manifest_done if report.manifest_done is not None else '缺'} |",
            f"| 已入账（{report.arrived_source}） | {arrived} |",
            f"| 缺口 | {max((report.target or arrived) - arrived, 0)} |",
            f"| samples.jsonl 行 | {report.samples_rows} |",
            f"| 合格行 | {report.samples_good} |",
            f"| 坏样本 空/截断/重复 | {bad['empty']}/{bad['truncated']}/{bad['duplicate']} |",
            ""]
    if report.session is not None:
        s = report.session
        out += ["## 本轮窗口", "",
                f"- 起止：{s.start:%Y-%m-%d %H:%M:%S} → {s.end:%H:%M:%S}"
                f"（{s.minutes:.1f} 分钟，{s.runs} 次 run）",
                f"- 新增：{report.session_added} 条"
                + (f"（hashes 累计 {report.session_cum[0]}→{report.session_cum[1]}）"
                   if report.session_cum else "")
                + f"；台账自报 {s.added} 条", ""]
    if report.bad_evidence:
        out += ["## 坏样本样例", ""]
        out += [f"- L{item['line']} {item['kind']}：{item['detail']}" for item in report.bad_evidence]
        out.append("")
    if report.warnings or report.failures:
        out += ["## 告警", ""]
        out += [f"- ✗ {x}" for x in report.failures] + [f"- ! {x}" for x in report.warnings]
        out.append("")
    out += ["## 复跑", "",
            "```", "python scripts/distill_arrival_check.py --session window  # 04:20 默认",
            "```", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="蒸馏产物目录")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="窗口台账 jsonl")
    parser.add_argument("--session", choices=("window", "last"), default="window",
                        help="window=只认指定时段的会话（默认）；last=取最新会话")
    parser.add_argument("--date", default=None, help="期望窗口所在日期 YYYY-MM-DD，默认今天")
    parser.add_argument("--expect-start", default="04:10", help="期望窗口开始 HH:MM")
    parser.add_argument("--expect-end", default="04:20", help="期望窗口结束 HH:MM")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--report", type=Path, default=None, help="另存一份 markdown")
    args = parser.parse_args(argv)

    on_date = Date.fromisoformat(args.date) if args.date else Date.today()
    expect_start = datetime.strptime(args.expect_start, "%H:%M").time()
    expect_end = datetime.strptime(args.expect_end, "%H:%M").time()

    report = evaluate(args.dir, args.ledger, mode=args.session, on_date=on_date,
                      expect_start=expect_start, expect_end=expect_end)

    if args.json:
        session = report.session
        payload = {
            "as_of": report.as_of, "verdict": report.verdict, "rc": report.rc,
            "target": report.target, "manifest_done": report.manifest_done,
            "arrived": report.arrived, "arrived_source": report.arrived_source,
            "samples_rows": report.samples_rows, "samples_good": report.samples_good,
            "bad": report.bad, "bad_total": report.bad_total(),
            "bad_evidence": report.bad_evidence,
            "window": None if session is None else {
                "start": session.start.isoformat(), "end": session.end.isoformat(),
                "minutes": round(session.minutes, 1), "runs": session.runs,
                "done_before": session.done_before, "done_after": session.done_after,
                "added_ledger": session.added,
                "added_hashes": report.session_added,
                "cum_hashes": list(report.session_cum) if report.session_cum else None,
            },
            "checks": report.checks, "warnings": report.warnings, "failures": report.failures,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_text(report))

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_markdown(report) + "\n", encoding="utf-8")

    for note in report.failures:
        print(f"[rc=2] {note}", file=sys.stderr)
    return report.rc


if __name__ == "__main__":
    sys.exit(main())

