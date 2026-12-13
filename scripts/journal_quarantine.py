#!/usr/bin/env python
"""scripts/journal_quarantine.py —— journal strict 坏行按 sha 归档 + 登记 known_bad（q-837）

跟 scripts/journal_integrity.py（q-827）的分工：
  它只读巡检，只把 quarantine 清单打到 reports/ 或 stdout，一行不动；
  但「知道有几条坏行」和「把坏行收进可复原的旁挂档案」是两件事。
  这里做后半件：**不摘除、不截断、不重写 journal.jsonl**，只做两件旁挂写入：

  1) data/logs/journal.corrupt.jsonl —— 把 strict 坏行的**完整原行**追加进去，
     供事后按 sha 复原/复核；不做任何截断（journal_integrity 的 prefix 字段只是预览）。
  2) data/logs/journal.known_bad.json —— 按整行 sha256 登记指纹（行号会漂移，只能信 sha）。

对齐口径（避免第二套规则）：
  行分类直接调 journal_integrity.classify()，只收它的 BAD_KINDS
  （truncated / unparsable / invalid_utf8）；EVT= 明文行、空行、ok_json 一律不收，
  不把合法的协议 v2 行误当坏行。
  行指纹算法与 journal_integrity 一致：sha256(raw.rstrip(b"\\r"))，
  这样巡检清单里印的 sha 与登记表里的 sha 必然同一个值。
  写盘时把行尾 CR 归一成 LF（原行内容其余字节不动），避免 CRLF 混进 JSONL 档案。

幂等（两个独立去重口）：
  - corrupt.jsonl 里已有同 sha → 不再追加（regenerate 一次不动字节）；
  - known_bad.json 里已有同 sha → 不重复登记；
  - 行号漂移不影响匹配：只按 sha，不看 lineno；first_seen_lineno 只作线索记录。

登记表损坏（JSON 读不出 / 结构不对）：
  按空表处理、不退出；写回前把坏文件改名备份成
  journal.known_bad.broken_<stamp>.json（**不删**，留给人复核），再写新表。

journal 本体完整性：
  只 open("rb") 读一次做快照；写完之后再读一次，校验
  「新文件以旧快照为前缀」——append-only 文件只允许变长，前缀任一字节变了就是被改写，
  立刻 rc=5 报出来（本脚本绝不自己去改它）。

rc：0 = 跑完（有没有坏行都不影响 rc）；2 = journal 读不到；3 = 参数非法；
    4 = 旁挂写盘失败；5 = journal 不是 append-only（前缀被改/文件变短）。

用法：
  python scripts/journal_quarantine.py                  # 真跑：归档 + 登记
  python scripts/journal_quarantine.py --dry-run        # 只算不写
  python scripts/journal_quarantine.py --json           # 机器可读结果
  python scripts/journal_quarantine.py --note "人工复核：q-356 已修写入路径"
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_CORRUPT = ROOT / "data" / "logs" / "journal.corrupt.jsonl"
DEFAULT_REGISTRY = ROOT / "data" / "logs" / "journal.known_bad.json"

REGISTRY_VERSION = 1


def _load_integrity():
    """优先按同目录 import；测试用 spec 加载本模块时退回按路径加载。"""
    try:
        import journal_integrity as ji  # noqa: WPS433 (脚本同目录)
        return ji
    except ImportError:
        spec = importlib.util.spec_from_file_location(
            "journal_integrity_dep", Path(__file__).with_name("journal_integrity.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


ji = _load_integrity()


def line_bytes(raw: bytes) -> bytes:
    """原行归一：去掉行尾 CR（与 journal_integrity 的 sha 口径一致）。"""
    return raw.rstrip(b"\r")


def line_sha(raw: bytes) -> str:
    return hashlib.sha256(line_bytes(raw)).hexdigest()


def split_lines(data: bytes) -> list[bytes]:
    chunks = data.split(b"\n")
    if data.endswith(b"\n"):
        chunks = chunks[:-1]
    return chunks


# ---------------------------------------------------------------- 旁挂档案索引

def scan_corrupt(path: Path) -> tuple[dict[str, int], int]:
    """扫已有 corrupt.jsonl：返回 {sha: 出现次数} 与无法解码行数。"""
    index: dict[str, int] = {}
    undecodable = 0
    if not path.exists():
        return index, undecodable
    for raw in split_lines(path.read_bytes()):
        norm = line_bytes(raw)
        if not norm.strip():
            continue
        try:
            norm.decode("utf-8")
        except UnicodeDecodeError:
            undecodable += 1
        sha = hashlib.sha256(norm).hexdigest()
        index[sha] = index.get(sha, 0) + 1
    return index, undecodable


# ---------------------------------------------------------------- 登记表读写

def load_registry(path: Path) -> tuple[dict[str, dict], dict, str]:
    """读登记表。返回 (entries_by_sha, raw_doc, state)。

    state: missing = 文件不存在；ok = 可读；corrupt = 读不出/结构不对（按空表处理）。
    raw_doc 保留原 document（含未知顶层键），写回时尽量不丢守卫字段。
    """
    if not path.exists():
        return {}, {}, "missing"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}, "corrupt"
    if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
        return {}, {}, "corrupt"
    entries: dict[str, dict] = {}
    for item in doc["entries"]:
        if not isinstance(item, dict):
            continue
        sha = item.get("sha256")
        if isinstance(sha, str) and len(sha) == 64 and sha not in entries:
            entries[sha] = item
    return entries, doc, "ok"


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _backup_corrupt_registry(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.stem}.broken_{stamp}{path.suffix}")
    os.replace(path, target)      # 改名留档，不是删除
    return target


# ---------------------------------------------------------------- 主流程

def run(journal: Path | str = DEFAULT_JOURNAL,
        corrupt: Path | str = DEFAULT_CORRUPT,
        registry: Path | str = DEFAULT_REGISTRY,
        *, dry_run: bool = False, note: str = "",
        stamp: str | None = None) -> dict:
    """归档 + 登记一次。只读 journal，写 corrupt/registry 两个旁挂文件。"""
    jp, cp, rp = Path(journal), Path(corrupt), Path(registry)
    data = jp.read_bytes()                     # journal 唯一一次快照读
    size_before = len(data)
    sha_before = hashlib.sha256(data).hexdigest()

    bad: list[dict] = []
    for lineno, raw in enumerate(split_lines(data), 1):
        kind, why = ji.classify(raw)
        if kind not in ji.BAD_KINDS:
            continue
        norm = line_bytes(raw)
        bad.append({
            "lineno": lineno,
            "kind": kind,
            "why": why,
            "bytes": len(raw),
            "content_bytes": len(norm),
            "sha256": hashlib.sha256(norm).hexdigest(),
            "preview": ji.safe_prefix(norm, 120),
            "raw": norm,
        })

    corrupt_index, corrupt_undecodable = scan_corrupt(cp)
    corrupt_count_before = sum(corrupt_index.values())
    entries, reg_doc, reg_state = load_registry(rp)

    def _dedupe(items: list[dict]) -> list[dict]:
        seen: dict[str, dict] = {}
        for it in items:
            seen.setdefault(it["sha256"], it)
        return list(seen.values())

    to_append = _dedupe([it for it in bad if it["sha256"] not in corrupt_index])
    already_archived = len({it["sha256"] for it in bad} & set(corrupt_index))
    pending_register = _dedupe([it for it in bad if it["sha256"] not in entries])

    stamp = stamp or datetime.now().isoformat(sep=" ", timespec="seconds")
    backups: list[str] = []
    write_errors: list[str] = []
    written: list[dict] = []
    registered: list[dict] = []

    if not dry_run:
        if to_append:
            try:
                with open(cp, "ab") as fh:
                    for it in to_append:
                        fh.write(it["raw"] + b"\n")
                        fh.flush()
                        written.append(it)
                        corrupt_index[it["sha256"]] = corrupt_index.get(it["sha256"], 0) + 1
            except OSError as exc:
                write_errors.append(f"corrupt 写失败：{exc}")

        if pending_register:
            try:
                if reg_state == "corrupt":
                    backups.append(str(_backup_corrupt_registry(rp)))
                    reg_doc = {}
                doc = dict(reg_doc) if isinstance(reg_doc, dict) else {}
                doc["version"] = doc.get("version") or REGISTRY_VERSION
                doc["updated_at"] = stamp
                doc["journal"] = str(jp)
                rows = list(doc.get("entries") or [])
                existing = {e.get("sha256") for e in rows if isinstance(e, dict)}
                for it in pending_register:
                    if it["sha256"] in existing:
                        continue
                    rows.append({
                        "sha256": it["sha256"],
                        "preview": it["preview"],
                        "kind": it["kind"],
                        "why": it["why"],
                        "bytes": it["bytes"],
                        "first_seen_lineno": it["lineno"],
                        "registered_at": stamp,
                        "archived": it["sha256"] in corrupt_index,
                        "note": note,
                    })
                    registered.append(it)
                doc["entries"] = rows
                _atomic_write(rp, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            except OSError as exc:
                write_errors.append(f"registry 写失败：{exc}")

    # ---- journal 本体完整性复核：新文件必须以旧快照为前缀
    size_after = jp.stat().st_size if jp.exists() else -1
    prefix_unchanged = None
    grown = 0
    if size_after >= 0:
        if size_after < size_before:
            prefix_unchanged = False
        else:
            now = jp.read_bytes()
            prefix_unchanged = now[:size_before] == data
            grown = size_after - size_before

    entries_after, _, _ = load_registry(rp)
    corrupt_after, _ = scan_corrupt(cp)
    if dry_run:      # 计划值，不是现场值（现场还没动）
        corrupt_records_after = corrupt_count_before + len(to_append)
        registry_entries_after = len(entries) + len(pending_register)
    else:
        corrupt_records_after = sum(corrupt_after.values())
        registry_entries_after = len(entries_after)

    rep = {
        "journal": str(jp),
        "corrupt": str(cp),
        "registry": str(rp),
        "dry_run": dry_run,
        "strict_bad": len(bad),
        "bad": [{
            "lineno": it["lineno"], "kind": it["kind"], "why": it["why"],
            "bytes": it["bytes"], "sha256": it["sha256"], "preview": it["preview"],
        } for it in bad],
        "archived": [it["sha256"] for it in written],
        "append_pending": [it["sha256"] for it in to_append] if dry_run else [],
        "already_archived": already_archived,
        "registered_new": [it["sha256"] for it in registered],
        "register_pending": [it["sha256"] for it in pending_register] if dry_run else [],
        "already_registered": len({it["sha256"] for it in bad} & set(entries)),
        "corrupt_records_before": corrupt_count_before,
        "corrupt_records_after": corrupt_records_after,
        "corrupt_undecodable": corrupt_undecodable,
        "registry_state": reg_state,
        "registry_backups": backups,
        "registry_entries_before": len(entries),
        "registry_entries_after": registry_entries_after,
        "journal_bytes_before": size_before,
        "journal_bytes_after": size_after,
        "journal_bytes_grown": grown,
        "journal_prefix_unchanged": prefix_unchanged,
        "journal_sha256_before": sha_before,
        "journal_sha256_after": hashlib.sha256(jp.read_bytes()).hexdigest() if jp.exists() else "",
        "write_errors": write_errors,
        "read_only_journal": True,
        "stamp": stamp,
    }
    return rep


def render_text(rep: dict) -> str:
    will_archive = len(rep["archived"]) if not rep["dry_run"] else len(rep["append_pending"])
    will_register = len(rep["registered_new"]) if not rep["dry_run"] else len(rep["register_pending"])
    lines = [
        f"journal strict 坏行归档（journal 本体只读）: {rep['journal']}",
        f"档案 {rep['corrupt']}",
        f"登记表 {rep['registry']}（state={rep['registry_state']}）",
        "" if not rep["dry_run"] else "** DRY-RUN：以下数字是计划，一个字节都没写 **",
        f"strict 坏行 {rep['strict_bad']} 条｜已归档跳过 {rep['already_archived']}｜"
        f"{'计划' if rep['dry_run'] else '本次'}新增归档 {will_archive}｜"
        f"已登记 {rep['already_registered']}｜{'计划' if rep['dry_run'] else '本次'}新登记 {will_register}",
        f"corrupt 记录 {rep['corrupt_records_before']} → {rep['corrupt_records_after']}｜"
        f"registry 条目 {rep['registry_entries_before']} → {rep['registry_entries_after']}",
        f"journal 字节 {rep['journal_bytes_before']} → {rep['journal_bytes_after']}"
        f"（增量 {rep['journal_bytes_grown']}，前缀{'未变' if rep['journal_prefix_unchanged'] else '被改写'}）",
    ]
    if rep["registry_backups"]:
        lines.append(f"坏登记表已改名留档：{', '.join(rep['registry_backups'])}")
    if rep["write_errors"]:
        lines.append("写盘错误：" + "；".join(rep["write_errors"]))
    lines.append("")
    for it in rep["bad"]:
        lines.append(f"  #{it['lineno']} [{it['kind']}] {it['bytes']}B "
                     f"sha={it['sha256'][:16]} {it['preview']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal strict 坏行按 sha 归档 + known_bad 登记")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--corrupt", default=str(DEFAULT_CORRUPT))
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--dry-run", action="store_true", help="只算不写")
    ap.add_argument("--note", default="", help="写进新登记条目的备注")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if not Path(args.path).exists():
        print(f"journal 读不到：{args.path}", file=sys.stderr)
        return 2
    try:
        rep = run(args.path, args.corrupt, args.registry,
                  dry_run=args.dry_run, note=args.note)
    except OSError as exc:
        print(f"journal 读取失败：{exc}", file=sys.stderr)
        return 2

    print(json.dumps(rep, ensure_ascii=False, indent=2) if args.json else render_text(rep))
    if rep["journal_prefix_unchanged"] is False:
        print("journal 前缀被改写/文件变短：本脚本没有写过它，但现场已不是 append-only，"
              "别信后续行号。", file=sys.stderr)
        return 5
    if rep["write_errors"]:
        return 4
    print(f"rc=0（journal 本体未改动：{rep['journal_bytes_before']} 字节快照前缀完整）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
