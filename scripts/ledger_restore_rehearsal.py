#!/usr/bin/env python3
"""scripts/ledger_restore_rehearsal.py — 台账备份恢复演练（q-592，只读准备件）。

只回答一个问题：**把 ``.bak`` 还原成 ``daily_snapshots.json`` 之后，哈希链能自证到第几条？**

做法（全部只读，写盘只落在 tmp）：

1. 扫 ``data/reports/forward_ledger`` 下所有 ``daily_snapshots.json*`` 备份/历史副本，
   按 mtime 从新到旧挑**第一份可读**的（截断/空文件跳过并在报告里留名）；
2. 把选中的字节原样复制到 tmp 的 ``daily_snapshots.json``，复制前后 sha256 必须相同；
3. 逐条重算 ``content_hash = sha256(canonical(_hash_body(record)))``（口径直接取
   ``pipeline.forward_ledger``，不在本脚本另写一份），得到**逐条自证前缀**：
   第一条不一致处就是断点，后续不再算「链」；
4. 与 ``data/logs/forward_audit_head.json`` 的链头对账：
   - 条数相同且链头相同 → 全链被审计链头覆盖；
   - 链头条数更短且前缀链头相同 → 备份更旧，链头只覆盖前 k 条，其后各条只能单条自证；
   - 链头条数更长 → 备份早于最近一次审计，没有历史前缀链头，无法对账。
5. 若 ``reports/ledger_backup_baseline_2026.json`` 里有同名条目，再比一次**字节级 sha256**：
   一致只能证明「采样那一刻这些字节就是这样」，不等于写时认证（见该清单的 disclaimer）。

硬约束：生产台账与所有备份字节不变（运行前后对 ledger 目录全量 sha256/大小/mtime 记账），
不覆盖、不移动、不删除任何真实文件。

用法::

    .venv\\Scripts\\python.exe scripts/ledger_restore_rehearsal.py
    .venv\\Scripts\\python.exe scripts/ledger_restore_rehearsal.py --json
    .venv\\Scripts\\python.exe scripts/ledger_restore_rehearsal.py --backup <文件名>
    .venv\\Scripts\\python.exe scripts/ledger_restore_rehearsal.py --report reports/x.md --write

退出码：0 恢复后可自证（含部分）；1 断链/备份不可读；2 参数非法。
"""
from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SHANGHAI = timezone(timedelta(hours=8))
LEDGER_DIR = ROOT / "data" / "reports" / "forward_ledger"
LIVE_NAME = "daily_snapshots.json"
HEAD_FILE = ROOT / "data" / "logs" / "forward_audit_head.json"
BASELINE_FILE = ROOT / "reports" / "ledger_backup_baseline_2026.json"

#: 恢复后的整体结论。
SELF_VERIFIED_FULL = "SELF_VERIFIED_FULL"        # 每条都自证，且被链头全量覆盖
SELF_VERIFIED_PARTIAL = "SELF_VERIFIED_PARTIAL"  # 每条都自证，链头只覆盖前缀
SELF_VERIFIED_RECORDS_ONLY = "SELF_VERIFIED_RECORDS_ONLY"  # 每条都自证，但链头无法对账
BROKEN = "BROKEN"                                # 备份不可读或链在中间断掉

#: 单条记录的状态。
OK = "ok"
MISSING_HASH = "missing_hash"
HASH_MISMATCH = "hash_mismatch"
INVALID_RECORD = "invalid_record"

_REQUIRED_FIELDS = ("trade_date", "predicted_at", "factor_snapshot_version",
                    "model_fingerprint", "run_id", "backfill")


# ── 哈希口径：唯一来源 pipeline.forward_ledger；无 pandas 时按同一字段镜像 ──────

def _local_hash_body(record: dict) -> dict:
    """镜像 ``pipeline.forward_ledger._hash_body``（仅在没有 pandas 的裸环境兜底）。"""
    body = {
        "trade_date": record.get("trade_date"),
        "source_archive": record.get("source_archive"),
        "input_summary": record.get("input_summary"),
        "predictions": record.get("predictions"),
        "amv_timing": record.get("amv_timing"),
        "factor_snapshot_version": record.get("factor_snapshot_version"),
        "data_cutoff": record.get("data_cutoff"),
        "model_fingerprint": record.get("model_fingerprint"),
    }
    if "predicted_cost" in record:
        body["predicted_cost"] = record.get("predicted_cost")
    if "neutral_observational" in record:
        block = record.get("neutral_observational") or {}
        body["neutral_observational"] = {
            "top_n": block.get("top_n"),
            "production_picks": block.get("production_picks"),
            "neutral_codes": [row.get("code") for row in (block.get("neutral_picks") or [])],
            "overlap": (block.get("overlap_vs_production") or {}).get("count"),
            "industry_source": (block.get("industry_map") or {}).get("source"),
            "degraded": block.get("degraded"),
        }
    return body


def _local_content_hash(body: dict) -> str:
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hash_tools() -> tuple[Any, Any, str]:
    """返回 (content_hash, hash_body, 来源标签)。"""
    try:
        from pipeline.forward_ledger import _content_hash, _hash_body  # noqa: PLC0415
    except Exception:  # pragma: no cover - 裸环境（无 pandas）兜底
        return _local_content_hash, _local_hash_body, "local_fallback"
    return _content_hash, _hash_body, "pipeline"


# ── 结构校验（镜像 pipeline.forward_ledger._record_problems 的必备项） ─────────

def record_problems(record: Any) -> list[str]:
    problems: list[str] = []
    if not isinstance(record, dict):
        return ["record 不是 JSON 对象"]
    for key in _REQUIRED_FIELDS:
        if key not in record:
            problems.append(f"缺少必备字段: {key}")
    trade_date = record.get("trade_date")
    if not str(trade_date or ""):
        problems.append("trade_date 为空")
    else:
        try:
            datetime.strptime(str(trade_date), "%Y-%m-%d")
        except ValueError:
            problems.append(f"trade_date 格式非法: {trade_date!r}")
    predicted_at = record.get("predicted_at")
    try:
        parsed = datetime.fromisoformat(str(predicted_at))
    except TypeError:
        problems.append(f"predicted_at 不能解析: {predicted_at!r}")
    except ValueError:
        problems.append(f"predicted_at 不是合法 ISO 时间: {predicted_at!r}")
    else:
        if parsed.tzinfo is None:
            problems.append("predicted_at 缺少时区信息")
    if not record.get("run_id"):
        problems.append("run_id 为空")
    fingerprint = record.get("model_fingerprint")
    if isinstance(fingerprint, dict) and not fingerprint.get("fingerprint"):
        problems.append("model_fingerprint 缺少 fingerprint 短指纹")
    if record.get("backfill") not in (0, 1, False, True):
        problems.append(f"backfill 取值非法: {record.get('backfill')!r}")
    return problems


# ── 行号定位（不改 JSON 也能指出断点在第几行） ─────────────────────────────────

def record_start_lines(text: str) -> list[int]:
    """返回 ``"records": [`` 里每个顶层对象的起始行号（1 起）。解析失败返回 []。"""
    match = re.search(r'"records"\s*:\s*\[', text)
    if not match:
        return []
    pos = match.end()
    line = text.count("\n", 0, pos) + 1
    starts: list[int] = []
    depth = 1
    in_string = False
    escaped = False
    for ch in text[pos:]:
        if ch == "\n":
            line += 1
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if ch == "{" and depth == 2:
                starts.append(line)
        elif ch in "]}":
            depth -= 1
            if depth == 0:
                break
    return starts


def chain_head(hashes: Sequence[str]) -> str:
    """与 ``scripts/forward_audit_chain.chain_digest`` 同一口径。"""
    head = ""
    for item in hashes:
        head = hashlib.sha256((head + str(item)).encode("utf-8")).hexdigest()
    return head


# ── 结果结构 ──────────────────────────────────────────────────────────────────

@dataclass
class RecordCheck:
    index: int                      # 0 起
    line: int | None
    state: str
    stored_hash: str | None
    recomputed_hash: str | None
    problems: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "line": self.line,
            "state": self.state,
            "stored_hash": (self.stored_hash or "")[:16] or None,
            "recomputed_hash": (self.recomputed_hash or "")[:16] or None,
            "problems": self.problems,
        }


@dataclass
class Rehearsal:
    candidate: str
    source_sha256: str = ""
    restored_sha256: str = ""
    size: int = 0
    bom: bool = False
    readable: bool = False
    parse_error: str | None = None
    parse_error_line: int | None = None
    records_total: int = 0
    checks: list[RecordCheck] = field(default_factory=list)
    prefix_ok: int = 0
    chain_status: str = "NO_HEAD"
    chain_attested: int = 0
    head_count: int | None = None
    head_digest: str | None = None
    full_digest: str | None = None
    baseline_state: str = "absent"   # match / mismatch / absent
    baseline_sha256: str | None = None
    verdict: str = BROKEN
    gaps: list[dict[str, Any]] = field(default_factory=list)
    prod_untouched: bool = True
    hash_source: str = "pipeline"
    skipped: list[dict[str, str]] = field(default_factory=list)

    @property
    def verifiable_upto(self) -> int:
        """对外能声称自证到的条数：逐条前缀与链头覆盖取小。"""
        if self.chain_attested <= 0:
            return self.prefix_ok
        return min(self.prefix_ok, self.chain_attested)

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "readable": self.readable,
            "parse_error": self.parse_error,
            "parse_error_line": self.parse_error_line,
            "records_total": self.records_total,
            "bom": self.bom,
            "source_sha256": self.source_sha256,
            "restored_sha256": self.restored_sha256,
            "restored_identical": self.source_sha256 == self.restored_sha256,
            "baseline_state": self.baseline_state,
            "baseline_sha256": self.baseline_sha256,
            "prefix_ok": self.prefix_ok,
            "chain_status": self.chain_status,
            "chain_attested": self.chain_attested,
            "head_count": self.head_count,
            "head_digest": (self.head_digest or "")[:16] or None,
            "full_digest": (self.full_digest or "")[:16] or None,
            "verifiable_upto": self.verifiable_upto,
            "verdict": self.verdict,
            "gaps": self.gaps,
            "prod_untouched": self.prod_untouched,
            "hash_source": self.hash_source,
            "checks": [c.as_dict() for c in self.checks],
            "skipped": self.skipped,
        }


# ── 扫描 / 还原 ───────────────────────────────────────────────────────────────

def scan_candidates(ledger_dir: Path) -> list[Path]:
    """列出 ledger 目录下所有备份/历史副本（排除生产文件），mtime 从新到旧。"""
    found: list[Path] = []
    if not ledger_dir.exists():
        return found
    for path in ledger_dir.rglob(LIVE_NAME + "*"):
        if not path.is_file():
            continue
        if path.parent == ledger_dir and path.name == LIVE_NAME:
            continue
        if path.name.endswith((".tmp", ".sha256")):
            continue
        found.append(path)
    found.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    return found


def _read_head(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        data["count"] = int(data.get("count") or 0)
    except (TypeError, ValueError):
        return None
    return data


def _baseline_entry(path: Path, name: str) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for entry in data.get("entries") or []:
        if entry.get("name") == name:
            return entry
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ledger_snapshot(ledger_dir: Path) -> dict[str, tuple[int, int, str]]:
    snap: dict[str, tuple[int, int, str]] = {}
    for path in ledger_dir.rglob("*"):
        if path.is_file():
            stat = path.stat()
            snap[str(path)] = (stat.st_size, stat.st_mtime_ns, _sha256_file(path))
    return snap


# ── 核心分析 ──────────────────────────────────────────────────────────────────

def analyze_backup(raw: bytes, *, name: str, head: dict | None,
                   baseline_entry: dict | None, hash_source: str = "pipeline") -> Rehearsal:
    """对一份备份字节做还原后的全套对账（纯函数，不碰磁盘）。"""
    result = Rehearsal(candidate=name, size=len(raw), hash_source=hash_source)
    result.source_sha256 = hashlib.sha256(raw).hexdigest()

    if not raw.strip():
        result.parse_error = "空文件（0 字节或仅空白）"
        result.parse_error_line = 1
        return result

    result.bom = raw.startswith(codecs.BOM_UTF8)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        result.parse_error = f"不是合法 UTF-8: {exc}"
        result.parse_error_line = raw[:exc.start].count(b"\n") + 1
        return result
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        result.parse_error = f"JSON 解析失败: {exc.msg}"
        result.parse_error_line = exc.lineno
        return result
    if not isinstance(data, dict):
        result.parse_error = "根节点不是 JSON 对象"
        result.parse_error_line = 1
        return result
    records = data.get("records")
    if not isinstance(records, list):
        result.parse_error = "缺少 records 数组"
        result.parse_error_line = 1
        return result
    result.readable = True
    result.records_total = len(records)

    starts = record_start_lines(text)
    content_hash, hash_body, _ = hash_tools()
    if hash_source == "local_fallback":
        content_hash, hash_body = _local_content_hash, _local_hash_body

    for index, record in enumerate(records):
        line = starts[index] if index < len(starts) else None
        problems = record_problems(record)
        if problems:
            result.checks.append(RecordCheck(index, line, INVALID_RECORD,
                                             record.get("content_hash") if isinstance(record, dict) else None,
                                             None, problems))
            continue
        stored = record.get("content_hash")
        if not stored:
            result.checks.append(RecordCheck(index, line, MISSING_HASH, None, None,
                                             ["content_hash 缺失"]))
            continue
        recomputed = content_hash(hash_body(record))
        state = OK if str(stored) == recomputed else HASH_MISMATCH
        result.checks.append(RecordCheck(index, line, state, str(stored), recomputed,
                                         [] if state == OK else [
                                             f"写入 {str(stored)[:12]}… ≠ 重算 {recomputed[:12]}…"]))

    # 逐条自证前缀：第一条不 OK 就是断点
    for check in result.checks:
        if check.state != OK:
            break
        result.prefix_ok += 1

    all_hashes = [str(c.stored_hash) for c in result.checks if c.stored_hash]
    result.full_digest = chain_head(all_hashes) if all_hashes else None

    # 链头对账
    head_count = int(head.get("count") or 0) if head else None
    head_digest = str(head.get("head") or "") if head else None
    result.head_count, result.head_digest = head_count, head_digest
    n = result.records_total
    if not head or head_count is None or not head_digest:
        result.chain_status = "NO_HEAD"
    elif head_count == n and result.full_digest == head_digest:
        result.chain_status = "MATCH_FULL"
        result.chain_attested = n
    elif head_count < n and chain_head(all_hashes[:head_count]) == head_digest:
        result.chain_status = "MATCH_PREFIX"
        result.chain_attested = head_count
    elif head_count > n:
        result.chain_status = "HEAD_AHEAD"
    else:
        result.chain_status = "MISMATCH"

    # 字节级基线
    if baseline_entry:
        result.baseline_sha256 = str(baseline_entry.get("sha256") or "") or None
        result.baseline_state = ("match" if result.baseline_sha256 == result.source_sha256
                                 else "mismatch")
    # 缺口清单 + 结论
    if result.prefix_ok < n:
        result.verdict = BROKEN
        bad = result.checks[result.prefix_ok]
        result.gaps.append({
            "index": bad.index,
            "line": bad.line,
            "reason": ("记录结构不合法" if bad.state == INVALID_RECORD else
                       "content_hash 缺失" if bad.state == MISSING_HASH else "content_hash 重算不一致"),
            "detail": "; ".join(bad.problems) or "",
        })
    else:
        if result.chain_status == "MATCH_FULL":
            result.verdict = SELF_VERIFIED_FULL
        elif result.chain_status == "MATCH_PREFIX":
            result.verdict = SELF_VERIFIED_PARTIAL
            for check in result.checks[result.chain_attested:]:
                result.gaps.append({
                    "index": check.index, "line": check.line,
                    "reason": "超出链头覆盖",
                    "detail": f"链头只记到 {result.chain_attested} 条，本条仅有自身 content_hash 可证",
                })
        else:
            result.verdict = SELF_VERIFIED_RECORDS_ONLY
            why = {"NO_HEAD": "没有链头文件", "HEAD_AHEAD": "备份早于最近一次审计",
                   "MISMATCH": "链头摘要与备份不一致"}.get(result.chain_status, result.chain_status)
            result.gaps.append({"index": 0, "line": None, "reason": "无链头覆盖", "detail": why})

    # 字节级基线不符 = 采样之后备份被改过；此时逐条哈希再一致也不能算可信
    if result.baseline_state == "mismatch":
        result.verdict = BROKEN
        result.gaps.append({
            "index": 0, "line": None, "reason": "字节级基线漂移",
            "detail": (f"备份 sha256 {result.source_sha256[:12]}… ≠ 基线 "
                       f"{(result.baseline_sha256 or '')[:12]}…；采样后被改过"),
        })
    return result


def run_rehearsal(ledger_dir: Path = LEDGER_DIR, *, backup: str | None = None,
                  head_path: Path = HEAD_FILE, baseline_path: Path = BASELINE_FILE,
                  tmp_dir: Path | None = None) -> Rehearsal:
    """选备份 → tmp 还原 → 分析 → 校验真实文件未被改动。"""
    before = _ledger_snapshot(ledger_dir)
    candidates = scan_candidates(ledger_dir)
    if backup:
        wanted = [p for p in candidates if p.name == backup]
        if not wanted:
            raise FileNotFoundError(f"ledger 目录里没有备份 {backup!r}")
        candidates = wanted

    head = _read_head(head_path)
    _content_hash, _hash_body, source = hash_tools()

    picked: Path | None = None
    skipped: list[dict[str, str]] = []
    own_tmp = tmp_dir is None
    if own_tmp:
        tmp_dir = Path(tempfile.mkdtemp(prefix="ledger_restore_"))
    else:
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

    for candidate in candidates:
        raw = candidate.read_bytes()
        probe = analyze_backup(raw, name=candidate.name, head=None,
                               baseline_entry=None, hash_source=source)
        if probe.readable:
            picked = candidate
            break
        skipped.append({"name": candidate.name, "reason": probe.parse_error or "不可读"})

    if picked is None:
        result = Rehearsal(candidate="<none>", hash_source=source, skipped=skipped)
        result.parse_error = "没有可读的备份/历史副本"
        result.parse_error_line = None
        result.prod_untouched = _ledger_snapshot(ledger_dir) == before
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return result

    raw = picked.read_bytes()
    restored = tmp_dir / LIVE_NAME
    shutil.copyfile(picked, restored)
    restored_sha = _sha256_file(restored)

    result = analyze_backup(raw, name=picked.name, head=head,
                            baseline_entry=_baseline_entry(baseline_path, picked.name),
                            hash_source=source)
    result.restored_sha256 = restored_sha
    result.skipped = skipped
    result.prod_untouched = _ledger_snapshot(ledger_dir) == before
    if own_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return result


# ── 输出 ──────────────────────────────────────────────────────────────────────

_CHAIN_LABEL = {
    "MATCH_FULL": "链头全量一致",
    "MATCH_PREFIX": "链头覆盖前缀",
    "HEAD_AHEAD": "备份早于链头",
    "MISMATCH": "链头不一致",
    "NO_HEAD": "无链头",
}


def render_text(r: Rehearsal) -> str:
    lines = [f"选中备份: {r.candidate}",
             f"备份 sha256: {r.source_sha256[:16]}…  还原副本 sha256: "
             f"{(r.restored_sha256 or '-')[:16]}…  一致={r.source_sha256 == r.restored_sha256}",
             f"字节级基线: {r.baseline_state}"
             + (f"（清单 {r.baseline_sha256[:16]}…）" if r.baseline_sha256 else ""),
             f"可读={r.readable}  条数={r.records_total}  BOM={r.bom}  哈希口径={r.hash_source}"]
    if not r.readable:
        lines.append(f"不可读: {r.parse_error}（第 {r.parse_error_line} 行）")
        lines.append(f"结论: {r.verdict}｜生产文件未被改动: {r.prod_untouched}")
        return "\n".join(lines)
    lines.append(f"逐条自证前缀: {r.prefix_ok}/{r.records_total}")
    lines.append(f"链头对账: {_CHAIN_LABEL.get(r.chain_status, r.chain_status)}"
                 f"（链头 {r.head_count} 条，覆盖 {r.chain_attested} 条）")
    lines.append(f"能自证到第 {r.verifiable_upto} 条"
                 + ("" if r.verdict == SELF_VERIFIED_FULL else "（其后仅有单条哈希或断点）"))
    for gap in r.gaps:
        lines.append(f"  缺口 records[{gap['index']}] 行 {gap['line']}: {gap['reason']}"
                     + (f" — {gap['detail']}" if gap.get("detail") else ""))
    lines.append(f"结论: {r.verdict}｜生产文件未被改动: {r.prod_untouched}")
    return "\n".join(lines)


def render_markdown(r: Rehearsal) -> str:
    now = datetime.now(SHANGHAI).strftime("%Y-%m-%dT%H:%M:%S")
    out = [f"# 台账备份恢复演练（{now}）", "",
           "> 只读演练：备份只复制到 tmp，生产台账与备份一律不覆盖、不移动。",
           "> 自证 ≠ 写时认证：逐条哈希只能证明「记录正文与其写入哈希一致」，",
           "> 字节级基线只证明「采样那一刻字节如此」。二者都挡不住「写的时候就被伪造」。", "",
           "## 一、选中的备份", "",
           f"- 文件：`{r.candidate}`（{r.size} 字节）",
           f"- sha256：`{r.source_sha256}`",
           f"- 还原副本 sha256：`{r.restored_sha256 or '-'}`（一致：{r.source_sha256 == r.restored_sha256}）",
           f"- 字节级基线：**{r.baseline_state}**"
           + (f"（清单 sha256 `{r.baseline_sha256[:16]}…`）" if r.baseline_sha256 else ""),
           f"- 可读：{r.readable}；条数：{r.records_total}；BOM：{r.bom}；哈希口径：`{r.hash_source}`"]
    if r.skipped:
        out += ["", "跳过的副本："] + [f"- `{s['name']}`：{s['reason']}" for s in r.skipped]
    out += ["", "## 二、逐条哈希自证", "",
            "| # | 起始行 | 状态 | 写入哈希 | 重算哈希 | 说明 |",
            "|---|---|---|---|---|---|"]
    for check in r.checks:
        out.append(f"| {check.index + 1} | {check.line or '-'} | `{check.state}` | "
                   f"`{((check.stored_hash or '')[:12]) or '-'}` | "
                   f"`{((check.recomputed_hash or '')[:12]) or '-'}` | "
                   f"{'; '.join(check.problems) or ''} |")
    out += ["", "## 三、链头对账", "",
            f"- 链头：{_CHAIN_LABEL.get(r.chain_status, r.chain_status)}"
            f"（`forward_audit_head.json` 记 {r.head_count} 条 / `{(r.head_digest or '')[:16]}…`）",
            f"- 恢复集合全链摘要：`{(r.full_digest or '')[:16]}…`",
            f"- 逐条自证前缀：**{r.prefix_ok}/{r.records_total}**；链头覆盖：**{r.chain_attested}**",
            f"- 对外可声称自证到第 **{r.verifiable_upto}** 条"]
    if r.gaps:
        out += ["", "缺口："] + [
            f"- `records[{g['index']}]`（行 {g['line'] or '-'}）：{g['reason']}"
            + (f" — {g['detail']}" if g.get("detail") else "") for g in r.gaps]
    out += ["", "## 四、结论", "",
            f"**{r.verdict}** — 生产台账与备份未被改动：{r.prod_untouched}。", "",
            "复现：", "", "```", ".venv\\Scripts\\python.exe scripts/ledger_restore_rehearsal.py", "```"]
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="台账备份恢复演练（只读）")
    parser.add_argument("--ledger-dir", default=str(LEDGER_DIR))
    parser.add_argument("--backup", default=None, help="指定备份文件名，默认挑最新可读")
    parser.add_argument("--head", default=str(HEAD_FILE))
    parser.add_argument("--baseline", default=str(BASELINE_FILE))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--list", action="store_true", help="只列候选备份")
    parser.add_argument("--report", default=None, help="把 Markdown 报告写到该路径")
    parser.add_argument("--write", action="store_true", help="配合 --report：允许写报告文件")
    args = parser.parse_args(argv)

    ledger_dir = Path(args.ledger_dir)
    if args.list:
        for path in scan_candidates(ledger_dir):
            print(f"{path.name}\t{path.stat().st_size}\t"
                  f"{datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec='seconds')}")
        return 0
    try:
        result = run_rehearsal(ledger_dir, backup=args.backup,
                               head_path=Path(args.head), baseline_path=Path(args.baseline))
    except FileNotFoundError as exc:
        print(f"参数错误: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_text(result))

    if args.report:
        if not args.write:
            print("拒绝写报告：需要同时给 --write", file=sys.stderr)
            return 2
        Path(args.report).write_text(render_markdown(result), encoding="utf-8")
        print(f"报告已写入 {args.report}")

    return 0 if result.readable and result.verdict != BROKEN else 1


if __name__ == "__main__":
    raise SystemExit(main())
