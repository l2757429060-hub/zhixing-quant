#!/usr/bin/env python3
"""scripts/report_a_count_scan.py — 报告里的「A 级 N 条」自述 vs 台账实际（q-832，只读）

回答一个问题：``reports/*.md`` 里那些「A 级 N 条」「forward 记录 N 条」的自述，
和 ``pipeline.forward_ledger`` 口径下的真实前瞻条数（``forward_eligible``）对得上吗？

**只读**：不写台账、不改 pipeline、不改任何 reports 正文；只打印对账结果。

识别口径（宁可漏报，不可乱点名）：

1. 只认**带数字 + 「条」**的自述：``A 级 … N 条`` / ``forward 记录|真实前瞻|台账|快照 … N 条``
   （中间最多 14 个非数字字符，不能跨句号/分号/顿号）；
2. 三类**非事实自述**显式跳过并单独打印，不计入偏差：
   - ``negated``：主语前紧跟「非 / 不是 / 不算 / 未达」，说的是「非 A 级 2 条」；
   - ``parenthetical``：数字落在括号里，是给某条记录做旁注（如「forward 记录（1 条 …）」）；
   - ``hypothetical``：同一行出现 测试/预演/假设/如果/若/预期/示例/模拟 等，或所在小节
     标题带这些词（「## 五、测试覆盖」下的「三日有效 → A 级 3 条」是造样本，不是事实自述）。
3. 其余按事实自述处理，与台账实际数对账。

退出码::

    0  所有事实自述与台账一致（没有自述也算一致）
    1  有偏差（逐条打印 file:line + 自述 + 实际 + 差额）
    2  报告目录读不出 / 台账读不出（JSON 坏、records 不是列表、文件缺失）

用法::

    .venv\\Scripts\\python.exe scripts/report_a_count_scan.py
    .venv\\Scripts\\python.exe scripts/report_a_count_scan.py --ledger <path> --reports-dir <dir>
    .venv\\Scripts\\python.exe scripts/report_a_count_scan.py --use-pipeline --json

``--ledger`` 是硬注入点：扫描器默认**不 import 真实台账**，用与
``pipeline.forward_ledger.forward_eligible`` 同源的本地判据（三条：backfill=0、
predicted_at 不晚于 trade_date、归档生成日不晚于 trade_date）。真仓库实扫时加
``--use-pipeline`` 会把仓库根加进 sys.path、直接调用生产函数并打印两口径是否一致。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXIT_OK = 0
EXIT_DEVIATION = 1
EXIT_UNREADABLE = 2

_SUBJECT = r"(?:A\s*级|forward\s*(?:真实前瞻|记录|台账|快照))"
# 中间段不许含数字/句读，避免跨句抓错主语；括号留给 parenthetical 单独判。
_CLAIM_RE = re.compile(
    rf"(?P<subject>{_SUBJECT})(?P<mid>[^0-9。；;，、（）()]{{0,14}}?)(?P<num>\d+)\s*条"
)

_NEG_PREFIX = ("非", "不是", "不算", "未达")
_HYPO_TOKENS = (
    "测试", "预演", "假设", "如果", "假如", "若", "预期", "示例", "举例",
    "模拟", "设想", "演练", "反事实", "虚拟",
)


@dataclass
class Claim:
    """一条自述或一次跳过的记录（file 用仓库相对路径，便于直接搜）。"""

    file: str
    line: int
    subject: str
    claimed: int
    kind: str = "claim"        # claim / skipped
    reason: str = ""           # 跳过原因（kind=skipped 时有值）
    text: str = ""


@dataclass
class ScanResult:
    actual: int
    pipeline: str              # used / absent / disabled
    claims: list[Claim]
    skipped: list[Claim]
    files: int

    @property
    def deviations(self) -> list[Claim]:
        return [c for c in self.claims if c.claimed != self.actual]


# ── 台账：只读，两条来源（生产函数 / 同源本地判据）─────────────────────────
def load_records(ledger: Path) -> list[dict]:
    """读台账 records；读不出一律抛异常，由 main 映射成 rc=2。"""
    data = json.loads(Path(ledger).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        records = data.get("records")
    else:
        records = data
    if records is None:
        return []
    if not isinstance(records, list):
        raise ValueError("records 不是列表")
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"records[{i}] 不是对象")
    return records


def locally_forward_eligible(record: dict) -> bool:
    """与 ``pipeline.forward_ledger.forward_eligible`` 同源的三条判据（本地镜像）。"""
    if record.get("backfill", 0) != 0:
        return False
    trade_date = str(record.get("trade_date") or "")
    predicted_at = str(record.get("predicted_at") or "")
    try:
        if date.fromisoformat(predicted_at[:10]) > date.fromisoformat(trade_date):
            return False
    except ValueError:
        return False
    generated = str((record.get("data_cutoff") or {}).get("archive_generated_at") or "")
    if generated:
        try:
            if date.fromisoformat(generated[:10]) > date.fromisoformat(trade_date):
                return False
        except ValueError:
            return False
    return True


def count_forward(records: list[dict], use_pipeline: bool) -> tuple[int, str]:
    """数真实前瞻条数，返回 ``(count, 口径标记)``；生产函数不可用就退回本地判据。"""
    if use_pipeline:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        try:
            from pipeline.forward_ledger import forward_eligible  # noqa: WPS433（按需 import）
        except Exception as exc:  # 裸解释器缺 pandas 等重依赖时不许整脚本崩
            print(f"WARN 生产口径不可用（{type(exc).__name__}: {exc}），退回本地同源判据",
                  file=sys.stderr)
            return sum(1 for r in records if locally_forward_eligible(r)), "absent"
        return sum(1 for r in records if forward_eligible(r)), "used"
    try:
        from pipeline.forward_ledger import forward_eligible  # noqa: WPS433
    except Exception:
        return sum(1 for r in records if locally_forward_eligible(r)), "absent"
    return sum(1 for r in records if forward_eligible(r)), "used"


# ── 文本扫描 ────────────────────────────────────────────────────────────────
def _heading_of(line: str) -> str | None:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return stripped
    return None


def _has_hypo(text: str) -> str:
    for token in _HYPO_TOKENS:
        if token in text:
            return token
    return ""


def _inside_parens(line: str, start: int) -> bool:
    before = line[:start]
    return before.count("(") + before.count("（") > before.count(")") + before.count("）")


def scan_text(text: str, rel: str) -> tuple[list[Claim], list[Claim]]:
    claims: list[Claim] = []
    skipped: list[Claim] = []
    section = ""
    for lineno, line in enumerate(text.splitlines(), 1):
        heading = _heading_of(line)
        if heading is not None:
            section = heading
        for m in _CLAIM_RE.finditer(line):
            subject = re.sub(r"\s+", " ", m.group("subject")).strip()
            num = int(m.group("num"))
            start = m.start()
            base = dict(file=rel, line=lineno, subject=subject, claimed=num,
                        text=line.strip()[:160])
            prefix = line[max(0, start - 6):start]
            if _inside_parens(line, start):
                skipped.append(Claim(kind="skipped", reason="parenthetical", **base))
                continue
            if any(prefix.endswith(tok) or tok in prefix for tok in _NEG_PREFIX):
                skipped.append(Claim(kind="skipped", reason="negated", **base))
                continue
            inline = _has_hypo(line)
            if inline:
                skipped.append(Claim(kind="skipped", reason=f"hypothetical:{inline}", **base))
                continue
            section_hit = _has_hypo(section)
            if section_hit:
                skipped.append(
                    Claim(kind="skipped", reason=f"section:{section_hit}", **base))
                continue
            claims.append(Claim(kind="claim", reason="", **base))
    return claims, skipped


def scan_reports(reports_dir: Path) -> tuple[list[Claim], list[Claim], int]:
    root = ROOT.resolve()
    base = Path(reports_dir).resolve()
    files = sorted(base.glob("*.md"))
    claims: list[Claim] = []
    skipped: list[Claim] = []
    for path in files:
        text = path.read_text(encoding="utf-8")  # 解码失败抛给 main → rc=2
        try:
            rel = str(path.relative_to(root))
        except ValueError:
            rel = str(path.relative_to(base))
        c, s = scan_text(text, rel)
        claims.extend(c)
        skipped.extend(s)
    return claims, skipped, len(files)


# ── 渲染 / 入口 ─────────────────────────────────────────────────────────────
def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def render(result: ScanResult, ledger: Path) -> str:
    lines = [
        f"SCAN reports={result.files} ledger={_rel(ledger)} "
        f"actual_forward={result.actual} pipeline={result.pipeline}",
        f"CLAIMS {len(result.claims)}｜SKIPPED {len(result.skipped)}｜"
        f"DEVIATION {len(result.deviations)}",
    ]
    for c in result.claims:
        diff = c.claimed - result.actual
        tag = "OK" if diff == 0 else "DEVIATION"
        lines.append(
            f"{tag} {c.file}:{c.line} subject={c.subject} claimed={c.claimed} "
            f"actual={result.actual} diff={diff:+d} | {c.text}"
        )
    for s in result.skipped:
        lines.append(
            f"SKIP {s.file}:{s.line} subject={s.subject} claimed={s.claimed} "
            f"reason={s.reason} | {s.text}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="reports/*.md 的 A 级计数自述与 forward 台账实际对账（只读）")
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--ledger",
                        default=str(ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"))
    parser.add_argument("--use-pipeline", action="store_true",
                        help="直接调用 pipeline.forward_ledger.forward_eligible（真仓库实扫用）")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger)
    reports_dir = Path(args.reports_dir)
    if not reports_dir.is_dir():
        print(f"UNREADABLE：报告目录不存在: {reports_dir}")
        return EXIT_UNREADABLE
    try:
        records = load_records(ledger)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"UNREADABLE：台账读不出: {ledger} ({type(exc).__name__}: {exc})")
        return EXIT_UNREADABLE
    actual, mode = count_forward(records, args.use_pipeline)

    try:
        claims, skipped, nfiles = scan_reports(reports_dir)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"UNREADABLE：报告读不出: {type(exc).__name__}: {exc}")
        return EXIT_UNREADABLE

    if mode == "used" and args.use_pipeline:
        local = sum(1 for r in records if locally_forward_eligible(r))
        if local != actual:
            print(f"WARN 两口径不一致：pipeline={actual} local={local}", file=sys.stderr)

    result = ScanResult(actual=actual, pipeline=mode, claims=claims,
                        skipped=skipped, files=nfiles)
    if args.json:
        print(json.dumps({
            "actual_forward": result.actual,
            "pipeline": result.pipeline,
            "files": result.files,
            "claims": [asdict(c) for c in result.claims],
            "skipped": [asdict(c) for c in result.skipped],
            "deviations": [asdict(c) for c in result.deviations],
        }, ensure_ascii=False, indent=2))
    else:
        print(render(result, ledger))
    return EXIT_DEVIATION if result.deviations else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
