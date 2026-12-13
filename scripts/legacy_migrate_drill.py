#!/usr/bin/env python3
"""scripts/legacy_migrate_drill.py — migrate_legacy 副本演练（q-786）。

migrate_ledger 会**改写历史台账**（重算 content_hash、原子写回），属 AUTONOMY §1.3
请示区，不能由自动 tick 直接执行。但它到底能不能正确搬 12-04 那两条 survey_only
记录，又不能靠"读代码觉得没问题"。本脚本的做法：**只在 tmp 副本上真跑**
``pipeline.forward_ledger.migrate_ledger``，把五件事逐条断言成可复核的 PASS/FAIL：

1. 两条记录 ``backfill`` 保持 1/0（旧行 1 不许翻成 0，有效行 0 不许被改成 1）；
2. 旧行映射：``predicted_at <- captured_at``、``run_id <- source_archive``、
   ``model_fingerprint`` 打 legacy 标记不伪造权重指纹；
3. 迁移后 ``_record_problems`` 全部 None；
4. 迁移前后 ``predictions.consensus`` 逐位相同；
5. 原台账（以及作为旧行来源的迁移前备份）bytes/mtime 全程不变。

三个相位（每个相位各用一份独立副本，互不影响）：

* **P0 现网台账幂等**：把现网 ``daily_snapshots.json`` 复制到 tmp 再迁——期望
  ``migrated=0``、不生成备份、文件字节不变（证明重复跑是 no-op）。
* **P1 真实迁移前备份**：把同目录真实存在的 ``daily_snapshots.json.bak-*``
  （迁移前原样旧行）复制到 tmp 再迁——期望 ``migrated=1``，逐条复核映射与名单。
* **P2 混合台账**：旧行（取自 P1 的真实备份）+ 现网有效行（原样）拼成一份 tmp
  台账再迁——期望 ``migrated=1 / already_ok=1``，两条 backfill 同时在位、有效行
  逐字段不被触碰。这条专门覆盖"两条记录同台账"的验收口径。

找不到真实旧格式备份时返回 rc=3（CANNOT_RUN），**不从现网事后重构成旧行**——
那等于自己造输入再自己验证，证据是空的。

用法::

    .venv\\Scripts\\python.exe scripts/legacy_migrate_drill.py
    .venv\\Scripts\\python.exe scripts/legacy_migrate_drill.py --json
    .venv\\Scripts\\python.exe scripts/legacy_migrate_drill.py --legacy-source <bak 文件>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEDGER_DIR = Path("reports") / "forward_ledger"
LEDGER_NAME = "daily_snapshots.json"
DEFAULT_LEDGER = ROOT / "data" / LEDGER_DIR / LEDGER_NAME

RC_PASS = 0
RC_FAIL = 1
RC_BAD_ARG = 2
RC_CANNOT_RUN = 3
VERDICT = {
    RC_PASS: "0 PASS",
    RC_FAIL: "1 FAIL",
    RC_BAD_ARG: "2 BAD_ARG",
    RC_CANNOT_RUN: "3 CANNOT_RUN",
}

BACKUP_RE = re.compile(r"\.bak-\d{8}_\d{6}$")


def _ledger_module():
    from pipeline import forward_ledger

    return forward_ledger


# ---------------------------------------------------------------- 只读取证


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stat_sig(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _snapshot(path: Path) -> dict[str, Any]:
    """bytes + mtime 指纹；文件不存在时返回 exists=False。"""
    if not path.exists():
        return {"exists": False}
    return {"exists": True, "sha256": _sha256(path), **_stat_sig(path)}


def find_legacy_sources(ledger: Path) -> list[Path]:
    """同目录下含**旧格式行**的 ``.bak-*`` 备份，按文件名升序（最早的迁移前快照优先）。"""
    fl = _ledger_module()
    candidates = [
        p for p in ledger.parent.iterdir()
        if p.is_file() and BACKUP_RE.search(p.name)
    ]
    out: list[Path] = []
    for path in sorted(candidates, key=lambda p: p.name):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — 读不了就不是可用来源
            continue
        rows = payload.get("records") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            continue
        if any(fl._is_legacy_record(row) for row in rows):
            out.append(path)
    return out


def _ledger_rows(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f'台账根节点不是 {{"records": [...]}}: {path}')
    return payload["records"]


def _consensus_of(record: dict) -> Any:
    return (record.get("predictions") or {}).get("consensus")


def _pair(name: str, ok: bool, detail: str) -> dict:
    return {"check": name, "ok": bool(ok), "detail": detail}


# ---------------------------------------------------------------- 相位执行


def _copy_as_ledger(src: Path, workdir: Path, tag: str) -> Path:
    target = workdir / tag / LEDGER_DIR / LEDGER_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, target)
    return target


def _phase_idempotent(fl, live: Path, workdir: Path) -> tuple[list[dict], dict]:
    """P0：现网台账副本上跑 migrate_ledger，期望完全 no-op。"""
    before_rows = _ledger_rows(live)
    copy = _copy_as_ledger(live, workdir, "p0")
    before = _snapshot(copy)
    listing_before = sorted(p.name for p in copy.parent.iterdir())

    summary = fl.migrate_ledger(copy.parent.parent.parent)
    after = _snapshot(copy)
    listing_after = sorted(p.name for p in copy.parent.iterdir())
    rows = _ledger_rows(copy)

    checks = [
        _pair("P0.1 幂等摘要", summary["migrated"] == 0 and summary["skipped"] == 0,
              f"migrated={summary['migrated']} already_ok={summary['already_ok']} "
              f"skipped={summary['skipped']}（期望 migrated=0/skipped=0）"),
        _pair("P0.2 不生成备份", summary["backup"] is None,
              f"backup={summary['backup']!r}（无迁移就不该写备份）"),
        _pair("P0.3 文件字节不变", before.get("sha256") == after.get("sha256"),
              f"sha256 {before.get('sha256', '')[:12]} → {after.get('sha256', '')[:12]}"),
        _pair("P0.4 目录无新增", listing_before == listing_after,
              f"{len(listing_before)} 个文件，前后一致={listing_before == listing_after}"),
        _pair("P0.5 行数不变", len(before_rows) == len(rows),
              f"{len(before_rows)} → {len(rows)}"),
        _pair("P0.6 记录逐字段不变", before_rows == rows,
              "两条记录迁移前后 dict 全等（no-op 不该触任何字段）"),
        _pair("P0.7 校验全过", all(fl._record_problems(r) is None for r in rows),
              "；".join(
                  f"#{i}:{fl._record_problems(r)}" for i, r in enumerate(rows)
                  if fl._record_problems(r) is not None
              ) or "全部 None"),
        _pair("P0.8 内容哈希自校验",
              all(r.get("content_hash") == fl._content_hash(fl._hash_body(r)) for r in rows),
              "逐条重算 _content_hash(_hash_body) 与写入值相等"),
    ]
    return checks, {"summary": summary, "rows": len(rows)}


def _phase_legacy(fl, legacy: Path, live: Path, workdir: Path) -> tuple[list[dict], dict]:
    """P1：真实迁移前备份副本上跑 migrate_ledger，逐条复核旧行映射。"""
    legacy_rows = _ledger_rows(legacy)
    legacy_bytes = legacy.read_bytes()
    copy = _copy_as_ledger(legacy, workdir, "p1")
    before = _snapshot(copy)

    summary = fl.migrate_ledger(copy.parent.parent.parent)
    rows = _ledger_rows(copy)

    expected_migrated = sum(1 for r in legacy_rows if fl._is_legacy_record(r))
    expected_ok = sum(
        1 for r in legacy_rows
        if not fl._is_legacy_record(r) and fl._record_problems(r) is None
    )
    checks = [
        _pair("P1.1 迁移计数",
              summary["migrated"] == expected_migrated
              and summary["already_ok"] == expected_ok,
              f"migrated={summary['migrated']}/{expected_migrated} "
              f"already_ok={summary['already_ok']}/{expected_ok} "
              f"skipped={summary['skipped']}"),
        _pair("P1.2 备份文件落盘", bool(summary["backup"]) and Path(summary["backup"]).exists(),
              f"backup={summary['backup']!r}"),
        _pair("P1.3 备份文件名合规",
              bool(summary["backup"]) and BACKUP_RE.search(Path(summary["backup"]).name) is not None
              and Path(summary["backup"]).parent == copy.parent,
              "命名须为 <台账名>.bak-YYYYMMDD_HHMMSS 且同目录（回滚就靠它）"),
        _pair("P1.4 备份字节=迁移前",
              bool(summary["backup"]) and _sha256(Path(summary["backup"])) == _sha256_bytes(legacy_bytes),
              "备份 sha256 与迁移前输入一致（copy2 原件保真）"),
    ]

    for idx, (src, dst) in enumerate(zip(legacy_rows, rows)):
        if not fl._is_legacy_record(src):
            continue
        src_captured = src.get("captured_at")
        archive = src.get("source_archive")
        fp = dst.get("model_fingerprint") or {}
        checks.extend([
            _pair(f"P1.{idx}.1 backfill 真值保持",
                  dst.get("backfill") == (1 if src.get("backfill") else 0),
                  f"源 backfill={src.get('backfill')!r} → 迁后 {dst.get('backfill')!r}"
                  "（truthy→1、falsy→0，不许翻成另一个）"),
            _pair(f"P1.{idx}.2 predicted_at←captured_at",
                  dst.get("predicted_at") == src_captured and dst.get("predicted_at"),
                  f"captured_at={src_captured!r} → predicted_at={dst.get('predicted_at')!r}"),
            _pair(f"P1.{idx}.3 run_id←source_archive",
                  bool(archive) and dst.get("run_id") == archive,
                  f"source_archive={archive!r} → run_id={dst.get('run_id')!r}"),
            _pair(f"P1.{idx}.4 model_fingerprint 标 legacy 不伪造",
                  fp.get("legacy") is True
                  and fp.get("fingerprint") == f"legacy-{archive}"
                  and "artifacts" not in fp,
                  f"fingerprint={fp.get('fingerprint')!r} legacy={fp.get('legacy')!r} "
                  f"artifacts={'artifacts' in fp}（不许编权重指纹/制品）"),
            _pair(f"P1.{idx}.5 factor 版本可追溯",
                  dst.get("factor_snapshot_version")
                  == ((src.get("input_summary") or {}).get("ranking_version")
                      or f"legacy:{archive}"),
                  f"factor_snapshot_version={dst.get('factor_snapshot_version')!r}"),
            _pair(f"P1.{idx}.6 校验通过", fl._record_problems(dst) is None,
                  "迁后 _record_problems=None"),
            _pair(f"P1.{idx}.7 consensus 逐位相同",
                  _consensus_of(dst) == _consensus_of(src)
                  and len(_consensus_of(dst) or []) == len(_consensus_of(src) or []),
                  f"consensus {len(_consensus_of(src) or [])} 条逐字段相同"),
            _pair(f"P1.{idx}.8 内容哈希自校验",
                  dst.get("content_hash") == fl._content_hash(fl._hash_body(dst)),
                  f"content_hash={str(dst.get('content_hash'))[:12]}…"),
        ])

    # 与现网同 trade_date+source_archive 的已迁移行对照：迁移必须可复现
    live_rows = _ledger_rows(live) if Path(live).exists() else []
    reproduced = None
    for src, dst in zip(legacy_rows, rows):
        if not fl._is_legacy_record(src):
            continue
        twin = next(
            (r for r in live_rows
             if r.get("trade_date") == src.get("trade_date")
             and r.get("source_archive") == src.get("source_archive")
             and fl._record_problems(r) is None
             # 只认同一迁移口径的已迁行：run_id 也等于 source_archive，避免拿同日的
             # 正常新格式行（run_id 是 uuid）来对照，那样必然不等
             and r.get("run_id") == src.get("source_archive")),
            None,
        )
        if twin is not None:
            reproduced = dst == twin
            checks.append(_pair(
                f"P1.9 与现网已迁行逐字段一致",
                reproduced,
                f"{src.get('trade_date')} / {src.get('source_archive')}："
                f"dict 相等={reproduced}，"
                f"hash 相等={dst.get('content_hash') == twin.get('content_hash')}",
            ))
    after = _snapshot(copy)
    checks.append(_pair("P1.10 迁移写回生效",
                        before.get("sha256") != after.get("sha256"),
                        "副本确实被写回（否则迁移等于没发生）"))
    return checks, {"summary": summary, "rows": rows, "reproduced_vs_live": reproduced}


def _phase_mixed(fl, legacy: Path, live: Path, workdir: Path) -> tuple[list[dict], dict]:
    """P2：真实旧行 + 现网有效行拼成一份 tmp 台账再迁（覆盖"两条同台账"）。"""
    legacy_rows = _ledger_rows(legacy)
    live_rows = _ledger_rows(live)
    mixed_rows = [dict(r) for r in legacy_rows]      # 旧行（深一层拷贝）
    valid = [
        dict(r) for r in live_rows
        if fl._record_problems(r) is None
        and not fl._is_legacy_record(r)
        # 已迁移过的旧行（legacy 指纹）不再混进来，否则台账里同一旧行会出现两份
        and not (r.get("model_fingerprint") or {}).get("legacy")
    ]
    mixed_rows.extend(valid)

    target = workdir / "p2" / LEDGER_DIR / LEDGER_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"version": 1, "records": mixed_rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    before_valid = list(valid)
    summary = fl.migrate_ledger(target.parent.parent.parent)
    rows = _ledger_rows(target)
    after_valid = [r for r in rows if not (r.get("model_fingerprint") or {}).get("legacy")]

    checks = [
        _pair("P2.1 混合台账计数",
              summary["migrated"] == len(legacy_rows)
              and summary["already_ok"] == len(valid),
              f"migrated={summary['migrated']}/{len(legacy_rows)} "
              f"already_ok={summary['already_ok']}/{len(valid)}"),
        _pair("P2.2 两条 backfill 同时在位",
              len(rows) == len(legacy_rows) + len(valid)
              and {r.get("backfill") for r in rows} == {0, 1},
              f"{len(rows)} 条（旧行 {len(legacy_rows)} + 有效行 {len(valid)}）："
              + "；".join(f"#{i} backfill={r.get('backfill')!r}" for i, r in enumerate(rows))),
        _pair("P2.3 backfill 序列与迁移前一致",
              [r.get("backfill") for r in rows] == [r.get("backfill") for r in mixed_rows],
              f"{[r.get('backfill') for r in mixed_rows]} → "
              f"{[r.get('backfill') for r in rows]}"),
        _pair("P2.4 有效行逐字段不被触碰", after_valid == before_valid,
              "有效行原样保留（迁移只碰旧格式行）"),
        _pair("P2.5 两条名单逐位不变",
              [_consensus_of(r) for r in rows]
              == [_consensus_of(r) for r in mixed_rows],
              "consensus 逐条逐位对照"),
        _pair("P2.6 校验全过", all(fl._record_problems(r) is None for r in rows),
              "；".join(
                  f"#{i}:{fl._record_problems(r)}" for i, r in enumerate(rows)
                  if fl._record_problems(r) is not None
              ) or "全部 None"),
        _pair("P2.7 内容哈希全自校验",
              all(r.get("content_hash") == fl._content_hash(fl._hash_body(r)) for r in rows),
              "逐条重算一致"),
    ]
    return checks, {"summary": summary, "rows": rows}


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- 编排


def drill(ledger: Path = DEFAULT_LEDGER, legacy_source: Path | None = None,
          workdir: Path | None = None, keep: bool = False) -> dict[str, Any]:
    """跑完三个相位；返回 {"rc", "checks", "phases", "originals"}。"""
    fl = _ledger_module()
    ledger = Path(ledger)
    if not ledger.exists():
        return {"rc": RC_CANNOT_RUN, "error": f"台账不存在: {ledger}", "checks": [], "phases": {}}

    if legacy_source is None:
        sources = find_legacy_sources(ledger)
        if not sources:
            return {
                "rc": RC_CANNOT_RUN,
                "error": (
                    f"{ledger.parent} 下没有含旧格式行的 .bak-* 备份："
                    "缺迁移前原样输入，演练做不了（不从现网事后重构旧行）"
                ),
                "checks": [],
                "phases": {},
            }
        legacy_source = sources[0]
    legacy_source = Path(legacy_source)
    if not legacy_source.exists():
        return {"rc": RC_CANNOT_RUN, "error": f"legacy 来源不存在: {legacy_source}",
                "checks": [], "phases": {}}
    try:
        legacy_rows = _ledger_rows(legacy_source)
        live_rows = _ledger_rows(ledger)
    except Exception as exc:  # noqa: BLE001 — 读不了台账就判不了，不硬跑
        return {"rc": RC_CANNOT_RUN, "error": f"{type(exc).__name__}: {exc}",
                "checks": [], "phases": {}}
    if not any(fl._is_legacy_record(r) for r in legacy_rows):
        return {"rc": RC_CANNOT_RUN, "error": f"来源里没有旧格式行: {legacy_source}",
                "checks": [], "phases": {}}

    # 原台账 + 旧行来源：全程必须只读
    guard_paths = [ledger, legacy_source]
    originals_before = {str(p): _snapshot(p) for p in guard_paths}
    originals_hash_before = {str(p): _sha256(p) for p in guard_paths}

    own_tmp = workdir is None
    workdir = Path(workdir) if workdir is not None else Path(
        tempfile.mkdtemp(prefix="legacy_migrate_drill_", dir=str(ROOT / "tmp"))
    )
    workdir.mkdir(parents=True, exist_ok=True)

    checks: list[dict] = []
    phases: dict[str, Any] = {}
    try:
        c0, p0 = _phase_idempotent(fl, ledger, workdir)
        checks.extend(c0)
        phases["P0"] = p0
        c1, p1 = _phase_legacy(fl, legacy_source, ledger, workdir)
        checks.extend(c1)
        phases["P1"] = p1
        c2, p2 = _phase_mixed(fl, legacy_source, ledger, workdir)
        checks.extend(c2)
        phases["P2"] = p2
    except Exception as exc:  # noqa: BLE001 — 演练异常按失败落证据，不吞
        checks.append(_pair("DRILL.0 执行无异常", False, f"{type(exc).__name__}: {exc}"))

    originals_after = {str(p): _snapshot(p) for p in guard_paths}
    originals_hash_after = {str(p): _sha256(p) for p in guard_paths}
    unchanged = all(originals_before[k] == originals_after[k] for k in originals_before)
    checks.append(_pair(
        "G.1 原台账 bytes/mtime 未变",
        originals_hash_before[str(ledger)] == originals_hash_after[str(ledger)],
        f"sha256 {originals_hash_before[str(ledger)][:12]}… "
        f"mtime_ns 相同={originals_before[str(ledger)].get('mtime_ns') == originals_after[str(ledger)].get('mtime_ns')}",
    ))
    checks.append(_pair(
        "G.2 旧行来源 bytes/mtime 未变",
        originals_hash_before[str(legacy_source)] == originals_hash_after[str(legacy_source)],
        f"sha256 {originals_hash_before[str(legacy_source)][:12]}… "
        f"mtime_ns 相同={originals_before[str(legacy_source)].get('mtime_ns') == originals_after[str(legacy_source)].get('mtime_ns')}",
    ))
    checks.append(_pair("G.3 全部只读守恒", unchanged,
                        "受保护路径前后快照逐字段一致"))

    if own_tmp and not keep:
        shutil.rmtree(workdir, ignore_errors=True)

    rc = RC_PASS if all(c["ok"] for c in checks) else RC_FAIL
    return {
        "rc": rc,
        "checks": checks,
        "phases": phases,
        "originals": {
            str(ledger): originals_before[str(ledger)],
            str(legacy_source): originals_before[str(legacy_source)],
        },
        "ledger": str(ledger),
        "legacy_source": str(legacy_source),
        "live_records": len(live_rows),
        "legacy_records": len(legacy_rows),
        "workdir": str(workdir),
    }


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="migrate_legacy 副本演练（只碰 tmp 副本）")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="现网台账路径（只读）")
    parser.add_argument("--legacy-source", default=None, help="迁移前备份（含旧格式行），默认自动探测")
    parser.add_argument("--workdir", default=None, help="演练用 tmp 目录（默认临时目录，跑完删除）")
    parser.add_argument("--keep", action="store_true", help="保留演练 tmp 目录供人工核查")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    ledger = Path(args.ledger)
    if not ledger.is_absolute():
        ledger = ROOT / ledger
    if not ledger.exists():
        print(f"BAD_ARG: --ledger 不存在: {args.ledger}", file=sys.stderr)
        return RC_BAD_ARG
    if args.legacy_source and not Path(args.legacy_source).exists():
        print(f"BAD_ARG: --legacy-source 不存在: {args.legacy_source}", file=sys.stderr)
        return RC_BAD_ARG

    report = drill(
        ledger=ledger.resolve(),
        legacy_source=Path(args.legacy_source).resolve() if args.legacy_source else None,
        workdir=Path(args.workdir).resolve() if args.workdir else None,
        keep=bool(args.keep),
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"# migrate_legacy 副本演练 · {VERDICT.get(report['rc'], report['rc'])}")
        if report.get("error"):
            print(f"CANNOT_RUN: {report['error']}")
        else:
            print(f"现网台账 {report['ledger']}（{report['live_records']} 条）")
            print(f"旧行来源 {report['legacy_source']}（{report['legacy_records']} 条）")
            print(f"演练目录 {report['workdir']}")
            print("")
            for c in report["checks"]:
                mark = "PASS" if c["ok"] else "FAIL"
                print(f"[{mark}] {c['check']} — {c['detail']}")
            bad = [c["check"] for c in report["checks"] if not c["ok"]]
            print("")
            print(f"CHECK {len(report['checks']) - len(bad)}/{len(report['checks'])} 通过"
                  + (f"；未过: {', '.join(bad)}" if bad else ""))
    return report["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
