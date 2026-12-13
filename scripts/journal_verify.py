#!/usr/bin/env python
"""scripts/journal_verify.py — journal.jsonl 逐行 JSON 体检（默认只读）

为什么有这份脚本（q-486）：`data/logs/journal.jsonl` 是 append-only 的机器日志，
所有审计/巡检都按「一行一个 JSON」读它。2026-12-07 12:39 巡检时 14072 行里有 1 行
`json.loads` 直接抛（position 1 column 1），任何 `for line in f: json.loads(line)`
的脚本一碰到就整批崩，等于一条坏行把整份留痕变成不可读。

这里把「读」和「修」分开：
  默认（只读）——扫全文件，报坏行行号/偏移/指纹，不改一个字节；
  --quarantine —— 显式要求才动文件：坏行搬到 `<journal>.corrupt.jsonl`（留原文），
                   好行重写回 journal，改前先留一份完整备份 `<journal>.bak.<ts>`。
                  动文件前必须拿到 journal 的跨进程写锁，拿不到就 rc=3 退出，
                  绝不在别的 tick 正在追加时重写。

退出码：
  0  没有坏行（或 --quarantine 后已清干净）
  2  发现坏行（默认只报不改）；quarantine 未能隔离的部分也 rc=2
  3  quarantine 拿不到写锁 / 备份或重写失败，文件未改动（或已回滚）

用法：
  python scripts/journal_verify.py                        # 只报
  python scripts/journal_verify.py --json                 # 机器可读
  python scripts/journal_verify.py --quarantine           # 隔离坏行（会改 journal）
  python scripts/journal_verify.py --path tmp.jsonl       # 指定文件（测试用）
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

RC_OK = 0
RC_BAD = 2
RC_BUSY = 3


def _load_journal():
    """按路径加载 ops/journal.py，复用它的锁与 corrupt 路径口径。"""
    spec = importlib.util.spec_from_file_location("journal_verify_ops", ROOT / "ops" / "journal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load_journal()


def scan(path: Path) -> dict:
    """逐行扫描，返回 {path,total,bad,lines,entries}。

    流式按 b"\\n" 切分，不整文件读入内存；空行跳过（历史补换行留下的空行不是坏数据）。
    entries 里每条坏行保留原文（截到 2000 字）供 quarantine 直接搬走。
    """
    total = 0
    bad = 0
    entries: list[dict] = []
    offset = 0
    try:
        fh = path.open("rb")
    except OSError as exc:
        return {"path": str(path), "total": 0, "bad": 0, "entries": [],
                "error": f"{type(exc).__name__}: {exc}"}
    with fh:
        for raw in fh:
            lineno = total + 1
            total += 1
            body = raw[:-1] if raw.endswith(b"\n") else raw
            if body.endswith(b"\r"):
                body = body[:-1]  # Windows 文本写入留下的 CRLF，不算行内容
            start = offset
            offset += len(raw)
            if not body.strip():
                continue
            err = ""
            try:
                item = json.loads(body)
            except ValueError as exc:
                err = f"json: {exc}"
                item = None
            if err or not isinstance(item, dict):
                bad += 1
                entries.append({
                    "lineno": lineno,
                    "offset": start,
                    "bytes": len(body),
                    "sha256": jn.line_sha256(body.decode("utf-8", errors="replace")),
                    "preview": body.decode("utf-8", errors="replace")[:120],
                    "error": err or "not an object",
                    "raw": body.decode("utf-8", errors="replace")[:jn.TAIL_FRAGMENT_MAX_CHARS],
                })
    return {"path": str(path), "total": total, "bad": bad, "entries": entries}


def quarantine(path: Path, report: dict, wait: float = 30.0) -> dict:
    """锁内隔离坏行：备份 → 坏行进 corrupt → 好行重写回 journal。

    返回 {ok, rc, backup, corrupt, moved, kept, error}。
    """
    lock = jn.acquire_lock(jn.lock_path_for(path), wait=wait)
    if lock is None:
        return {"ok": False, "rc": RC_BUSY, "error": f"等锁超时 {wait:.0f}s，文件未改动"}
    try:
        # 拿到锁后重扫：扫描到拿锁之间可能有新行追加，按旧快照重写会吞掉它们
        report = scan(path)
        if report["bad"] == 0:
            return {"ok": True, "rc": RC_OK, "moved": 0, "kept": report["total"],
                    "error": "", "already_clean": True}
        stamp = time.strftime("%Y%m%dT%H%M%S")
        backup = path.parent / f"{path.name}.bak.{stamp}"
        try:
            backup.write_bytes(path.read_bytes())
        except OSError as exc:
            return {"ok": False, "rc": RC_BUSY, "error": f"备份失败，文件未改动：{exc}"}
        corrupt = jn.corrupt_path_for(path)
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        recs = []
        for e in report["entries"]:
            recs.append({
                "ts": jn.now_iso(),
                "source": str(path),
                "kind": "whole-line",
                "lineno": e["lineno"],
                "offset": e["offset"],
                "sha256": e["sha256"],
                "error": e["error"],
                "preview": e["preview"],
                "text": e["raw"],
            })
        tmp = path.with_suffix(path.suffix + ".verify.tmp")
        try:
            jn._append_bytes(corrupt, "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in recs).encode("utf-8"))
            bad_offsets = {e["offset"] for e in report["entries"]}
            kept: list[bytes] = []
            offset = 0
            with path.open("rb") as fh:
                for raw in fh:
                    if offset not in bad_offsets:
                        kept.append(raw)
                    offset += len(raw)
            tmp.write_bytes(b"".join(kept))
            os.replace(tmp, path)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return {"ok": False, "rc": RC_BUSY, "error": f"重写失败：{exc}", "backup": str(backup)}
    finally:
        jn._unlock(lock)
        try:
            lock.close()
        except OSError:
            pass
    after = scan(path)
    return {"ok": after["bad"] == 0, "rc": RC_OK if after["bad"] == 0 else RC_BAD,
            "backup": str(backup), "corrupt": str(corrupt),
            "moved": len(recs), "kept": after["total"], "remaining": after["bad"], "error": ""}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal.jsonl 逐行 JSON 体检（默认只读）")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--quarantine", action="store_true", help="把坏行搬到 corrupt 文件（会改 journal）")
    ap.add_argument("--wait", type=float, default=30.0, help="quarantine 等写锁上限（秒）")
    ap.add_argument("--json", action="store_true", help="输出机器可读摘要")
    ap.add_argument("--limit", type=int, default=50, help="最多展示多少条坏行")
    args = ap.parse_args(argv)

    path = Path(args.path)
    if not path.exists():
        result = {"path": str(path), "total": 0, "bad": 0,
                  "rc": RC_OK, "missing": True, "entries": []}
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=1))
        else:
            print(f"journal_verify: {path} 不存在（按 0 行处理）")
        return RC_OK

    report = scan(path)
    rc = RC_OK if report["bad"] == 0 else RC_BAD
    out = {"path": report["path"], "total": report["total"], "bad": report["bad"],
           "rc": rc, "entries": report["entries"], "quarantine": None}

    if args.quarantine:
        q = quarantine(path, report, wait=args.wait)
        out["quarantine"] = q
        out["rc"] = q["rc"]
        rc = q["rc"]

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"journal_verify: {report['path']}｜{report['total']} 行｜坏行 {report['bad']}")
        for e in report["entries"][:max(0, args.limit)]:
            print(f"  L{e['lineno']} @{e['offset']}：{e['preview']}  [{e['error']}]")
        if report["bad"] > args.limit > 0:
            print(f"  … 其余 {report['bad'] - args.limit} 条见 --json")
        q = out["quarantine"]
        if q:
            if q.get("error"):
                print(f"  quarantine: 失败（{q['error']}）")
            else:
                print(f"  quarantine: 搬走 {q.get('moved', 0)} 条 → {q.get('corrupt', '')}"
                      f"｜备份 {q.get('backup', '')}｜剩余坏行 {q.get('remaining', 0)}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
