#!/usr/bin/env python
"""scripts/forward_outage_replay.py — 12-07 数据源断档的**落盘器只读回放**（q-803）

与 q-799 的 ``forward_archive_guard.py`` 分工不同：那个闸是「落盘前预判」，
只在 harness 里推算 ``predictions_status``；本器**真的把落盘器 CLI 跑起来**，
用假数据目录构造三档归档，断言它自己的退出码与自报原因，
回答「12-07 那种 23/5192 的断档，落盘器到底会不会拒写、拒写时点的是哪个死因」。

三档（口径取自 2026-12-07 实况：5192 只 CSV 只有 23 只有当日 bar）：

* ``partial`` 部分缺：23/5192 有当日 bar、无当日生产归档 → 期望 rc=3 且点名 archive_not_found
* ``none``    全缺：0/5192 有当日 bar、无当日归档 → 期望 rc=3 且点名 archive_not_found
* ``full``    齐全：5192/5192 有当日 bar、有生产归档 → 期望 rc=0（放行）

三条硬规矩：

1. **不写真台账**：三档只在临时目录里造 ``data/``，回放结束即删（``--keep`` 可留）；
   ``--real`` 先在内存里用 ``build_daily_snapshot`` 预判，只有「确定会被拒写」时才真跑 CLI，
   跑完再核对真台账行数没变，变了直接判 FAIL。
2. **不重跑管线**：只调 ``forward_ledger_daily.py record`` 这一个入口，不生成归档、不更新日线。
3. **不改落盘器行为**：本器纯只读，落盘器的断言失败就如实报 FAIL，不去改它的输出文案。

``--ledger-out DIR``（q-811）开第二条真机路径：**读真 data/ 的 CSV 与归档，台账写到 DIR/mirror**。
做法是把真 ``data/`` 每个顶层条目挂进镜像（目录 symlink→junction、普通文件硬链→拷贝），
只给 ``reports/forward_ledger`` 和 ``logs`` 落一个全新空目录，所以落盘器以为自己写的是真台账，
而生产台账（data/reports/forward_ledger/daily_snapshots.json）一个字节都不动——跑完拿 sha256 比对。
这样「full/放行」这条路径（rc=0 且真的 append 一行）第一次能在真数据上演练：
断言临时台账恰好 1 行、predictions_status=ok、``verify_daily_snapshot`` 重算哈希通过。
当日没有生产归档时回落到真机**最新**有生产归档的那一天，并在输出里标 ``date_source``。

``--mirror-subset``（q-824）默认关闭。打开后镜像只挂回放**真正会读到**的条目：
四个日线分片目录 ``00/30/60/68``、``models``、``reports/selections``、以及 ``data/`` 顶层 ``*.json``；
``probe``/``worklog``/``archive``/``reports/其余子目录`` 一概不挂。落盘器找缺失票时会
``data_dir.glob("*/<code>.csv")`` 扫一遍顶层所有目录，全挂时这一遍要走进 ~1.8 万文件，
子集模式下只剩 5192 只 CSV——而落盘器的输出（rc/predictions_status/台账行/哈希）不变。
镜像条目数与链接类型（symlink/junction/hardlink/copy）两种模式都会打印，便于核对「子集确实挂得少」。

``--concurrency N``（q-854）在同一个镜像上**同时**起 N 个 ``record`` 子进程，演练「两路同时落盘」：
必须恰好 1 个 ``written``、其余 ``already_present``，临时台账仍恰好 1 行、无重复
``(trade_date, fingerprint)``、无损坏行。与 ``--repeat N``（串行幂等）互斥，二者测的是两件事。

用法：

    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py                # 三档 + 12-07 真机回放
    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py --tiers partial,none
    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py --total 52 --universe 5192 --keep
    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py --ledger-out %TEMP%\\replay_ledger --real no
    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py --ledger-out %TEMP%\\conc --concurrency 2
    .venv\\Scripts\\python.exe scripts\\forward_outage_replay.py --json

退出码：0 三档与真机都符合预期｜1 有档位不符预期｜2 输入/环境错误（找不到落盘器、日期非法等）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
WRITER = ROOT / "scripts" / "forward_ledger_daily.py"
HEADER = "date,open,high,low,close,volume\n"
ROW = "{day},10.00,10.20,9.90,10.10,1000\n"

#: 12-07 实况：5192 只 CSV，23 只有当日 bar。
DEFAULT_TOTAL = 5192
DEFAULT_WITH_BAR = 23
DEFAULT_AS_OF = "2026-12-07"

#: q-824：--mirror-subset 只挂回放会读到的条目——四个日线分片目录 + models + reports/selections + 顶层 *.json。
MIRROR_SUBSET_DIRS = ("00", "30", "60", "68", "models")
MIRROR_SUBSET_REPORTS = ("selections",)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str):
    """与 forward_archive_guard 同法：不复制覆盖率判定，只借同一个入口。"""
    try:
        return __import__(f"scripts.{name}", fromlist=["*"])
    except ImportError:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        return __import__(name, fromlist=["*"])


# --------------------------------------------------------------------------- 夹具

def build_fixture(root: Path, *, total: int, with_bar: int, trade_date: str,
                  archive: str | None = None) -> Path:
    """造一个假 ``data/``：total 只 CSV，前 with_bar 只有 trade_date 的 bar。

    ``archive`` 给 ``"production"`` 时再落一个可用的当日归档（full 档用）。
    返回 data 根目录。
    """
    data = Path(root) / "data"
    folder = data / "00"
    folder.mkdir(parents=True, exist_ok=True)
    stale = "2026-12-04"
    for i in range(int(total)):
        day = trade_date if i < int(with_bar) else stale
        (folder / f"{i:06d}.csv").write_text(HEADER + ROW.format(day=day), encoding="utf-8")
    if archive:
        _write_archive(data / "reports" / "selections", trade_date)
    return data


def _write_archive(selections: Path, trade_date: str) -> Path:
    name = f"{trade_date}_204049_064526"
    path = selections / name
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": name,
        "evaluation_metadata": {"signal_date": trade_date, "point_in_time_complete": True,
                                "generated_at": f"{trade_date}T22:00:00+08:00"},
        "stats": {"valid": 4984, "guards_skipped": False},
        "consensus": [{"code": "000000", "name": "夹具甲"}, {"code": "000001", "name": "夹具乙"}],
    }
    (path / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- 跑落盘器

def run_writer(data_dir: Path | str, trade_date: str, *, backfill: str = "0",
               no_neutral: bool = True, timeout: int = 900, python: str | None = None) -> dict[str, Any]:
    """真跑 ``forward_ledger_daily.py record``，返回 rc/stdout/stderr 与关键判定。"""
    cmd = [
        python or sys.executable, str(WRITER), "record",
        "--date", trade_date, "--backfill", backfill, "--data-dir", str(data_dir),
    ]
    if no_neutral:
        cmd.append("--no-neutral")
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        rc, out, err = proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        rc = -1
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = f"TimeoutExpired after {timeout}s"
    return {
        "rc": rc,
        "stdout": out,
        "stderr": err,
        "names_archive_not_found": "predictions_status: archive_not_found" in out,
        "predictions_status": _field(out, "predictions_status"),
        "status_line": _field(out, "status"),
    }


def run_writers_concurrent(data_dir: Path | str, trade_date: str, *, workers: int = 2,
                           python: str | None = None,
                           timeout: int = 900) -> list[dict[str, Any]]:
    """q-854：在**同一个镜像**上同时起 ``workers`` 个 ``record`` 子进程。

    与 :func:`run_writer` 的区别只在「同时」：一次 Popen 全部拉起，再逐个收结果，
    两个进程的 build 阶段天然重叠，落盘窗口（读台账→判重→整文件重写）几乎同一时刻。
    """
    cmd = [
        python or sys.executable, str(WRITER), "record",
        "--date", trade_date, "--backfill", "0", "--data-dir", str(data_dir),
        "--no-neutral",
    ]
    procs: list[subprocess.Popen] = []
    for _ in range(max(2, int(workers))):
        procs.append(subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        ))
    results: list[dict[str, Any]] = []
    for proc in procs:
        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            rc = -1
            err = (err or "") + f"\nTimeoutExpired after {timeout}s"
        out, err = out or "", err or ""
        results.append({
            "pid": proc.pid,
            "rc": rc,
            "stdout": out,
            "stderr": err,
            "names_archive_not_found": "predictions_status: archive_not_found" in out,
            "predictions_status": _field(out, "predictions_status"),
            "status_line": _field(out, "status"),
        })
    return results


def _field(text: str, name: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{name}:"):
            return stripped[len(name) + 1:].strip()
    return None


# --------------------------------------------------------------------------- 覆盖率（缺票数）

def coverage_count(data_dir: Path | str, trade_date: str, *,
                   universe: int | None = None, scan_lines: int = 60,
                   stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """复用覆盖率门禁同一口径，给出 with_bar / total / missing。

    q-822：枚举 5192 个 CSV 是这条路上最贵的一步（真机一次扫描约数秒）。返回值带上
    ``trade_date``/``data_dir``/``seconds``，让调用方能把**同一次扫描**的结果转交下一次调用
    （见 :func:`_reusable_coverage`），不必重复枚举同一棵树。``stats`` 用于自报调用次数与耗时。
    """
    gate = _load("daily_coverage_gate")
    data_path = Path(data_dir).resolve()
    started = time.perf_counter()
    report = gate.coverage_report(data_path, date.fromisoformat(trade_date),
                                  scan_lines=max(1, scan_lines))
    elapsed = time.perf_counter() - started
    if stats is not None:
        stats["calls"] = int(stats.get("calls", 0)) + 1
        stats["seconds"] = round(float(stats.get("seconds", 0.0)) + elapsed, 3)
    with_bar = int(report.get("with_bar") or 0)
    enumerated = int(report.get("total") or 0)
    total = int(universe) if universe is not None else enumerated
    if total < with_bar:
        raise ValueError(f"universe_lt_with_bar:{total}<{with_bar}")
    return {
        "with_bar": with_bar,
        "total": total,
        "enumerated": enumerated,
        "missing": total - with_bar,
        "error": str(report.get("error") or ""),
        "source": "universe" if universe is not None else "enumerated",
        "trade_date": trade_date,
        "data_dir": str(data_path),
        "scan_lines": int(max(1, scan_lines)),
        "seconds": round(elapsed, 3),
        "reused": False,
    }


def _reusable_coverage(prev: dict[str, Any] | None, data_dir: Path | str, trade_date: str,
                       universe: int | None, *, enabled: bool = True) -> tuple[dict[str, Any] | None, str]:
    """判断上一次 coverage 能否原样转交给本次调用；能复用返回 (副本, "")，否则 (None, 原因)。

    复用只在**同一棵树、同一交易日、同一分母、同一次扫描窗口**且上次没报错时成立。
    这条路上最常见的不可复用情形是 ``--ledger-out`` 回落到「最新生产归档日」——
    那和 ``--real`` 的 as_of 不是同一天，覆盖率必须按新日期重算（否则数字是假的）。
    """
    if not enabled:
        return None, "disabled"
    if not prev:
        return None, "no_prev"
    if str(prev.get("error") or ""):
        return None, "prev_errored"
    if prev.get("trade_date") != trade_date:
        return None, "date_mismatch"
    if prev.get("data_dir") != str(Path(data_dir).resolve()):
        return None, "data_dir_mismatch"
    expected = int(universe) if universe is not None else int(prev.get("enumerated") or 0)
    if int(prev.get("total") or 0) != expected:
        return None, "universe_mismatch"
    if prev.get("source") != ("universe" if universe is not None else "enumerated"):
        return None, "source_mismatch"
    reused = dict(prev)
    reused["reused"] = True
    return reused, ""


# --------------------------------------------------------------------------- 分档回放

TIER_SPECS: dict[str, dict[str, Any]] = {
    "partial": {"with_bar": "partial", "archive": None, "expect_rc": 3, "expect_block": True},
    "none": {"with_bar": 0, "archive": None, "expect_rc": 3, "expect_block": True},
    "full": {"with_bar": "all", "archive": "production", "expect_rc": 0, "expect_block": False},
}


def replay_tier(tier: str, root: Path, *, total: int, with_bar: int, trade_date: str,
                universe: int | None = None, python: str | None = None) -> dict[str, Any]:
    spec = TIER_SPECS[tier]
    bars = total if spec["with_bar"] == "all" else (
        with_bar if spec["with_bar"] == "partial" else int(spec["with_bar"]))
    data = build_fixture(root, total=total, with_bar=bars, trade_date=trade_date,
                         archive=spec["archive"])
    cov = coverage_count(data, trade_date, universe=universe)
    run = run_writer(data, trade_date, python=python)
    blocked = bool(not run["predictions_status"]) or str(run["predictions_status"]).startswith(
        ("archive_not_found", "no_production_archive", "non_production_archive", "archive_unreadable"))
    result = {
        "tier": tier,
        "trade_date": trade_date,
        "bars": bars,
        "total": total,
        "coverage": cov,
        "rc": run["rc"],
        "predictions_status": run["predictions_status"],
        "status_line": run["status_line"],
        "names_archive_not_found": run["names_archive_not_found"],
        "expect_rc": spec["expect_rc"],
        "expect_block": spec["expect_block"],
        "stderr_tail": run["stderr"].strip().splitlines()[-1:] ,
    }
    ok = result["rc"] == spec["expect_rc"]
    if spec["expect_block"]:
        ok = ok and result["names_archive_not_found"] and cov["missing"] > 0
    else:
        ok = ok and result["predictions_status"] == "ok"
    result["ok"] = bool(ok)
    result["one_liner"] = _tier_line(result)
    return result


def _tier_line(result: dict[str, Any]) -> str:
    cov = result["coverage"]
    verdict = "符合预期" if result["ok"] else "不符预期"
    cov_txt = f"coverage {cov['with_bar']}/{cov['total']}（缺 {cov['missing']}）"
    cause = result["predictions_status"] or "?"
    block = "拒写" if result["expect_block"] else "放行"
    return (f"{verdict} {result['tier']}｜期望 rc={result['expect_rc']}/{block}"
            f"｜实跑 rc={result['rc']}｜predictions_status={cause}｜{cov_txt}")


# --------------------------------------------------------------------------- 真机（只读）

def real_precheck(data_dir: Path | str, trade_date: str) -> dict[str, Any]:
    """内存里拼一遍快照（不写台账），判断真跑 CLI 会不会写盘。"""
    from pipeline.forward_ledger import build_daily_snapshot

    record = build_daily_snapshot(trade_date, data_dir=Path(data_dir), with_neutral=False)
    preds = record.get("predictions") or {}
    empty = (record.get("predictions_status") != "ok"
             or not (preds.get("consensus_count") or 0))
    return {
        "predictions_status": record.get("predictions_status"),
        "consensus_count": int(preds.get("consensus_count") or 0),
        "backfill_auto": record.get("backfill"),
        "would_block_with_bf0": bool(empty),
    }


def replay_real(data_dir: Path | str, trade_date: str, *, universe: int | None = DEFAULT_TOTAL,
                python: str | None = None, stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """真机回放：只在「确定会被拒写」时才真跑 CLI，跑前跑后核对台账行数不变。"""
    from pipeline.forward_ledger import ledger_path, list_snapshots

    data_path = Path(data_dir)
    before = len(list_snapshots(data_dir=data_path))
    pre = real_precheck(data_path, trade_date)
    cov = coverage_count(data_path, trade_date, universe=universe, stats=stats)
    result: dict[str, Any] = {
        "trade_date": trade_date,
        "data_dir": str(data_path),
        "coverage": cov,
        "precheck": pre,
        "ran": False,
        "rc": None,
        "predictions_status": None,
        "names_archive_not_found": False,
        "ledger_rows_before": before,
        "ledger_rows_after": before,
        "ledger_unchanged": True,
        "ok": False,
        "note": "",
    }
    if not pre["would_block_with_bf0"]:
        result["note"] = ("预判当日归档可用（predictions_status=ok 且 consensus>0）："
                          "真跑 CLI 会写台账，本器拒绝执行，只报只读预判")
        result["one_liner"] = (
            f"只读预判 real｜{trade_date}｜不会拒写（predictions_status="
            f"{pre['predictions_status']}，consensus={pre['consensus_count']}）"
            f"｜coverage {cov['with_bar']}/{cov['total']}（缺 {cov['missing']}）"
            f"｜台账 {before} 行未动")
        return result

    run = run_writer(data_path, trade_date, python=python)
    after = len(list_snapshots(data_dir=data_path))
    result.update(rc=run["rc"], predictions_status=run["predictions_status"],
                  names_archive_not_found=run["names_archive_not_found"], ran=True,
                  ledger_rows_after=after, ledger_unchanged=(before == after))
    result["ok"] = bool(run["rc"] == 3 and run["names_archive_not_found"] and after == before)
    result["one_liner"] = (
        f"{'符合预期' if result['ok'] else '不符预期'} real｜{trade_date}"
        f"｜rc={run['rc']}｜predictions_status={run['predictions_status']}"
        f"｜coverage {cov['with_bar']}/{cov['total']}（缺 {cov['missing']}）"
        f"｜台账 {before}→{after} 行")
    result["ledger_path"] = str(ledger_path(data_path))
    return result


# ------------------------------------------------------------------- 临时台账镜像（q-811）

def _is_link(path: Path) -> bool:
    """symlink / Windows junction 都按「链接」处理：只摘链接本身，绝不递归进真目录。"""
    if path.is_symlink():
        return True
    try:
        return bool(getattr(os.lstat(str(path)), "st_reparse_tag", 0))
    except OSError:
        return False


def _link_entry(src: Path, dst: Path) -> str:
    """把真条目挂进镜像：目录 symlink→junction，普通文件硬链→拷贝（都不需要管理员）。"""
    if src.is_dir():
        try:
            os.symlink(str(src), str(dst), target_is_directory=True)
            return "symlink"
        except (OSError, NotImplementedError):
            pass
        if os.name == "nt":
            proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)],
                                  capture_output=True, text=True)
            if proc.returncode == 0 and os.path.isdir(str(dst)):
                return "junction"
        raise RuntimeError(f"镜像失败：目录 {src} 既建不了 symlink 也建不了 junction"
                           "（需要 NTFS 且非受限目录）")
    try:
        os.link(str(src), str(dst))
        return "hardlink"
    except OSError:
        shutil.copy2(str(src), str(dst))
        return "copy"


def _drop_entry(path: Path) -> int:
    """删一个镜像条目：链接只摘链接（junction 用 rmdir，目标真目录不动）。"""
    try:
        if _is_link(path):
            if os.path.isdir(path):
                os.rmdir(str(path))
            else:
                os.unlink(str(path))
        elif path.is_file():
            os.unlink(str(path))
        elif path.is_dir():
            os.rmdir(str(path))
        else:
            return 0
        return 1
    except OSError:
        return 0


def remove_mirror(mirror: Path | str) -> int:
    """只按已知两层结构摘链接；非链接目录只 rmdir（非空就放弃），不会删真数据。"""
    mirror = Path(mirror)
    if not mirror.is_dir():
        return 0
    dropped = 0
    for name in ("reports", "logs"):
        sub = mirror / name
        if sub.is_dir() and not _is_link(sub):
            for entry in list(sub.iterdir()):
                dropped += _drop_entry(entry)
    for entry in list(mirror.iterdir()):
        dropped += _drop_entry(entry)
    try:
        os.rmdir(str(mirror))
        dropped += 1
    except OSError:
        pass
    return dropped


def build_ledger_mirror(real_data_dir: Path | str, out_dir: Path | str, *,
                        subset: bool = False) -> dict[str, Any]:
    """在 ``out_dir/mirror`` 造一份「真数据、空台账」的镜像，返回链接类型统计。

    ``subset=True``（q-824）只挂 :data:`MIRROR_SUBSET_DIRS`、``reports/selections`` 与顶层 ``*.json``；
    默认 ``False`` 仍是全挂（与 q-811 行为逐字节一致）。
    """
    real = Path(real_data_dir).resolve()
    if not real.is_dir():
        raise ValueError(f"数据目录不存在：{real}")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mirror = out / "mirror"
    remove_mirror(mirror)
    mirror.mkdir()
    kinds: dict[str, int] = {}
    entries = 0
    skipped: list[str] = []

    def link(src: Path, dst: Path) -> None:
        nonlocal entries
        kinds_kind = _link_entry(src, dst)
        kinds[kinds_kind] = kinds.get(kinds_kind, 0) + 1
        entries += 1

    if subset:
        for name in MIRROR_SUBSET_DIRS:
            src = real / name
            if src.is_dir():
                link(src, mirror / name)
            else:
                skipped.append(name)
        for entry in real.iterdir():
            if entry.is_dir():
                if entry.name not in MIRROR_SUBSET_DIRS:
                    skipped.append(entry.name)
                continue
            if entry.suffix.lower() == ".json":
                link(entry, mirror / entry.name)
            else:
                skipped.append(entry.name)
        (mirror / "logs").mkdir()  # 落盘器的 journal 跟着 data_dir 走，这里必须是新空目录
        reports = mirror / "reports"
        reports.mkdir()
        real_reports = real / "reports"
        for name in MIRROR_SUBSET_REPORTS:
            src = real_reports / name
            if src.is_dir():
                link(src, reports / name)
        if real_reports.is_dir():
            skipped.extend(f"reports/{entry.name}" for entry in real_reports.iterdir()
                           if entry.name not in MIRROR_SUBSET_REPORTS
                           and entry.name != "forward_ledger")
        (reports / "forward_ledger").mkdir()  # 只有台账目录是全新的，生产台账不进来
    else:
        for entry in real.iterdir():
            if entry.name in ("reports", "logs"):
                continue
            link(entry, mirror / entry.name)
        (mirror / "logs").mkdir()  # 落盘器的 journal 跟着 data_dir 走，这里必须是新空目录
        reports = mirror / "reports"
        reports.mkdir()
        real_reports = real / "reports"
        if real_reports.is_dir():
            for entry in real_reports.iterdir():
                if entry.name == "forward_ledger":
                    continue
                link(entry, reports / entry.name)
        (reports / "forward_ledger").mkdir()  # 只有台账目录是全新的，生产台账不进来
    return {"mirror": str(mirror), "out_dir": str(out), "kinds": kinds,
            "entries": entries, "subset": bool(subset), "skipped": sorted(skipped),
            "excluded": ["logs", "reports/forward_ledger"]}


def _ledger_fingerprint(data_dir: Path | str) -> dict[str, Any]:
    """台账行数 + sha256：生产台账「没动过一个字节」要能自证，不能只看行数。"""
    from pipeline.forward_ledger import ledger_path, list_snapshots

    path = ledger_path(Path(data_dir))
    state: dict[str, Any] = {"path": str(path), "exists": path.exists(), "rows": 0,
                             "sha256": None, "error": ""}
    if not path.exists():
        return state
    try:
        state["rows"] = len(list_snapshots(data_dir=Path(data_dir)))
        state["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception as exc:  # noqa: BLE001 — 台账读不出就如实报，别吞成 0
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["rows"] = None
    return state


def _duplicate_ledger_keys(data_dir: Path | str) -> list[str]:
    """临时台账里重复的幂等键 ``trade_date|fingerprint``（q-854：并发写不许造出第二行）。"""
    from pipeline.forward_ledger import list_snapshots

    counts: dict[str, int] = {}
    for record in list_snapshots(data_dir=Path(data_dir)):
        fingerprint = record.get("model_fingerprint") or {}
        key = f"{record.get('trade_date')}|{fingerprint.get('fingerprint')}"
        counts[key] = counts.get(key, 0) + 1
    return sorted(key for key, count in counts.items() if count > 1)


def latest_production_date(data_dir: Path | str) -> str | None:
    """真机归档里**最新**一个有生产归档的交易日（--ledger-out 找不到当日归档时回落用）。"""
    from pipeline.forward_ledger import scan_source_archives

    selections = Path(data_dir) / "reports" / "selections"
    if not selections.is_dir():
        return None
    dates = sorted({p.name.split("_")[0] for p in selections.iterdir()
                    if p.is_dir() and "_" in p.name})
    for trade_date in reversed(dates):
        production, _non = scan_source_archives(selections, trade_date)
        if production:
            return trade_date
    return None


def status_token(status_line: str | None) -> str:
    """把落盘器自报的 ``status: written`` / ``already_present (idempotent, 无重复行)`` 归一成首词。"""
    if not status_line:
        return ""
    return str(status_line).strip().split(" ", 1)[0].strip()


def replay_real_ledger_out(data_dir: Path | str, out_dir: Path | str, trade_date: str, *,
                           universe: int | None = None, subset: bool = False,
                           python: str | None = None,
                           coverage: dict[str, Any] | None = None,
                           reuse_coverage: bool = True,
                           repeat: int = 1,
                           concurrency: int = 1,
                           stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """真机放行路径：读真 data/ 的 CSV 与归档，只把台账写进 out_dir/mirror。

    ``coverage``（q-822）：``--real`` 已经算过的 coverage 结果。交易日与分母都对得上时直接复用
    （一次 run 不再把 5192 个 CSV 枚举两遍）；对不上（典型是回落到最新生产归档日）就如实重算，
    并把 ``coverage_reuse`` 记成 ``date_mismatch`` 之类的拒绝原因，不假装复用。

    ``repeat``（q-843）：对**同一个镜像目录**连跑 N 次 ``record``，中间不清镜像、不换目录。
    幂等口径是第 1 次 ``written``、第 2..N 次 ``already_present``，且每次跑完临时台账仍恰好 1 行、
    hash verify 仍通过、生产台账字节不变——演练的是「同一份归档被重复落盘也不会写出第二行」。

    ``concurrency``（q-854）：对**同一个镜像目录**同时起 N 个 ``record`` 子进程（互相竞争落盘）。
    验收比串行更严：恰好 1 个进程 ``written``、其余 ``already_present``，台账 1 行、无重复
    ``(trade_date, fingerprint)``、无损坏行，verify 通过，生产台账字节不变。
    """
    from pipeline.forward_ledger import (ledger_path, list_corrupt_records, scan_source_archives,
                                         verify_daily_snapshot)

    real = Path(data_dir)
    before = _ledger_fingerprint(real)
    selections = real / "reports" / "selections"
    production: list[Path] = []
    if selections.is_dir():
        production, _non = scan_source_archives(selections, trade_date)
    resolved, date_source = trade_date, "as_of"
    if not production:
        latest = latest_production_date(real)
        if latest is None:
            note = f"真机归档里没有任何生产归档（{selections}），--ledger-out 无放行路径可演练"
            return {
                "mode": "ledger_out", "as_of": trade_date, "trade_date": None,
                "date_source": "none", "ran": False, "rc": None, "ok": False,
                "note": note, "production_ledger": {"before": before, "after": before},
                "production_ledger_unchanged": True, "temp_ledger_rows": 0,
                "temp_ledger_statuses": [], "hash_verified": False,
                "mirror_subset": bool(subset), "mirror_entries": 0, "mirror_links": {},
                "coverage": None, "coverage_reuse": "no_production_archive",
                "repeat": int(repeat), "concurrency": int(concurrency),
                "runs": [], "run_statuses": [], "written_count": 0,
                "already_present_count": 0,
                "one_liner": f"不符预期 real-ledger-out｜{trade_date}｜无生产归档，未演练",
            }
        resolved, date_source = latest, "fallback_latest_production_archive"

    repeat = int(repeat)
    concurrency = int(concurrency)
    if repeat < 1:
        raise ValueError(f"repeat_must_be_ge_1:{repeat}")
    if concurrency < 1:
        raise ValueError(f"concurrency_must_be_ge_1:{concurrency}")
    if repeat > 1 and concurrency > 1:
        raise ValueError("repeat_and_concurrency_are_exclusive")
    mirror_info = build_ledger_mirror(real, out_dir, subset=subset)
    mirror = Path(mirror_info["mirror"])
    cov, reuse_note = _reusable_coverage(coverage, real, resolved, universe,
                                         enabled=reuse_coverage)
    if cov is None:
        cov = coverage_count(real, resolved, universe=universe, stats=stats)
    else:
        if stats is not None:
            stats["reused"] = int(stats.get("reused", 0)) + 1
            stats["saved_seconds"] = round(
                float(stats.get("saved_seconds", 0.0)) + float(cov.get("seconds") or 0.0), 3)

    # q-843：镜像只挂一次，然后对同一个 DIR/mirror 连跑 repeat 次 record。
    # 中间不 remove_mirror、不清 reports/forward_ledger，幂等性才有得测。
    # q-854：concurrency>1 时改成 N 个进程同时抢同一份台账，验收取「恰好 1 次写入」。
    runs: list[dict[str, Any]] = []
    run: dict[str, Any] = {}
    if concurrency > 1:
        batch = run_writers_concurrent(mirror, resolved, workers=concurrency, python=python)
        for index, item in enumerate(batch, 1):
            run = item
            runs.append(_run_entry(index, item, _ledger_fingerprint(mirror)))
    else:
        for index in range(1, repeat + 1):
            run = run_writer(mirror, resolved, python=python)
            runs.append(_run_entry(index, run, _ledger_fingerprint(mirror)))
    after = _ledger_fingerprint(real)
    temp = _ledger_fingerprint(mirror)

    hash_ok, hash_error, records = False, "", []
    try:
        records = verify_daily_snapshot(resolved, data_dir=mirror)
        hash_ok = True
    except Exception as exc:  # noqa: BLE001 — 哈希/缺行都要如实报，不做假绿灯
        hash_error = f"{type(exc).__name__}: {exc}"
    statuses = [str(record.get("predictions_status")) for record in records]
    unchanged = (before.get("sha256") == after.get("sha256")
                 and before.get("rows") == after.get("rows"))

    bad_rc = [item["index"] for item in runs if item["rc"] != 0]
    bad_rows = [item["index"] for item in runs if item["temp_ledger_rows"] != 1]
    written_count = sum(1 for item in runs if item["status"] == "written")
    already_present_count = sum(1 for item in runs if item["status"] == "already_present")
    if concurrency > 1:
        status_ok = (written_count == 1 and already_present_count == concurrency - 1
                     and all(item["rc"] == 0 for item in runs))
        status_expect = (f"并发 {concurrency} 进程期望 written×1 + already_present×"
                         f"{concurrency - 1}")
    else:
        status_ok = (bool(runs) and runs[0]["status"] == "written"
                     and all(item["status"] == "already_present" for item in runs[1:]))
        status_expect = f"连跑 status 期望 written→already_present×{repeat - 1}"

    dup_keys: list[str] = []
    corrupt_rows = 0
    ledger_read_error = ""
    try:
        dup_keys = _duplicate_ledger_keys(mirror)
        corrupt_rows = len(list_corrupt_records(data_dir=mirror))
    except Exception as exc:  # noqa: BLE001 — 读不出来就如实报，不当成 0 行干净
        ledger_read_error = f"{type(exc).__name__}: {exc}"

    note = ""
    if bad_rc:
        note = f"第 {bad_rc} 次落盘器未放行（rc={runs[bad_rc[0] - 1]['rc']}）：{_field(run['stdout'], '原因') or ''}"
    elif bad_rows:
        note = (f"第 {bad_rows} 次跑完临时台账应有 1 行，实为 "
                f"{[item['temp_ledger_rows'] for item in runs]} 行")
    elif not status_ok:
        note = f"{status_expect}，实为 {[item['status'] for item in runs]}"
    elif dup_keys:
        note = f"临时台账出现重复幂等键 {dup_keys}（(trade_date, fingerprint) 应唯一）"
    elif ledger_read_error:
        note = f"临时台账读不出来（并发写把文件写坏）：{ledger_read_error}"
    elif corrupt_rows:
        note = f"临时台账有 {corrupt_rows} 条损坏行（并发写产生半截记录）"
    elif temp["rows"] != 1:
        note = f"临时台账应有 1 行，实有 {temp['rows']} 行（records_for_date 判定）"
    elif statuses != ["ok"]:
        note = f"临时台账 status 期望 ok，实为 {statuses}"
    elif not hash_ok:
        note = f"content_hash 重算失败：{hash_error}"
    elif not unchanged:
        note = "生产台账被改动了（sha256 或行数变了）——镜像隔离失效"

    ok = bool(runs and not bad_rc and not bad_rows and status_ok
              and not dup_keys and corrupt_rows == 0 and not ledger_read_error
              and temp["rows"] == 1 and statuses == ["ok"] and hash_ok and unchanged)
    before_rows, after_rows = before.get("rows"), after.get("rows")
    result: dict[str, Any] = {
        "mode": "ledger_out", "as_of": trade_date, "trade_date": resolved,
        "date_source": date_source, "out_dir": str(out_dir),
        "mirror": str(mirror), "mirror_subset": bool(subset),
        "mirror_entries": int(mirror_info["entries"]),
        "mirror_links": mirror_info["kinds"], "mirror_skipped": mirror_info["skipped"],
        "coverage": cov, "ran": True, "rc": runs[0]["rc"],
        "repeat": repeat, "concurrency": concurrency, "runs": runs,
        "run_statuses": [item["status"] for item in runs],
        "written_count": written_count, "already_present_count": already_present_count,
        "coverage_reuse": "reused" if cov.get("reused") else (reuse_note or "computed"),
        "status_line": run["status_line"],
        "predictions_status": run["predictions_status"],
        "ledger_path": str(ledger_path(mirror)),
        "temp_ledger_rows": temp["rows"], "temp_ledger_statuses": statuses,
        "temp_ledger_duplicate_keys": dup_keys, "temp_ledger_corrupt_rows": corrupt_rows,
        "hash_verified": hash_ok, "hash_error": hash_error,
        "production_ledger": {"before": before, "after": after},
        "production_ledger_unchanged": bool(unchanged),
        "note": note, "ok": ok,
        "one_liner": (
            f"{'符合预期' if ok else '不符预期'} real-ledger-out｜{resolved}（{date_source}）"
            f"｜rc={runs[0]['rc']}｜临时台账 {temp['rows']} 行 status={statuses or '[]'}"
            f"｜hash {'verify 通过' if hash_ok else 'FAIL'}"
            f"｜生产台账 {before_rows}→{after_rows} 行 未变={unchanged}"
            f"｜coverage {cov['with_bar']}/{cov['total']}（缺 {cov['missing']}）"
            + (f"（复用 --real 的扫描，省 {cov.get('seconds', 0):.2f}s）" if cov.get("reused") else "")
            + (f"｜并发 {concurrency} 进程 status={'/'.join(item['status'] or '?' for item in runs)}"
               f" written={written_count} dup={len(dup_keys)} corrupt={corrupt_rows}"
               if concurrency > 1 else "")
            + (f"｜连跑 {repeat} 次 status={'→'.join(item['status'] or '?' for item in runs)}"
               if repeat > 1 and concurrency == 1 else "")
            + f"｜镜像 {mirror_info['entries']} 条{'（子集）' if subset else '（全挂）'}"),
        "stdout_tail": run["stdout"].strip().splitlines()[-6:],
    }
    return result


def _run_entry(index: int, run: dict[str, Any], seen: dict[str, Any]) -> dict[str, Any]:
    """一次 record 的账：rc / 自报 status / 跑完时临时台账行数（q-843 串行与 q-854 并发共用）。"""
    return {
        "index": index,
        "pid": run.get("pid"),
        "rc": run["rc"],
        "status": status_token(run["status_line"]),
        "status_line": run["status_line"],
        "predictions_status": run["predictions_status"],
        "temp_ledger_rows": seen["rows"],
    }


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="12-07 断档的落盘器只读回放（三档 + 真机）")
    ap.add_argument("--as-of", default=DEFAULT_AS_OF, help="回放的交易日期，默认 2026-12-07")
    ap.add_argument("--tiers", default="partial,none,full",
                    help="要跑的档位，逗号分隔：partial,none,full")
    ap.add_argument("--total", type=int, default=DEFAULT_TOTAL, help="假数据目录的 CSV 数，默认 5192")
    ap.add_argument("--with-bar", type=int, default=DEFAULT_WITH_BAR, dest="with_bar",
                    help="partial 档有当日 bar 的只数，默认 23")
    ap.add_argument("--universe", type=int, default=None,
                    help="分母钉死（默认=假目录枚举数）；真机默认 5192")
    ap.add_argument("--real", dest="real", default="auto",
                    choices=["auto", "yes", "no"], help="真机回放：auto=数据目录存在就跑")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="真机回放的数据目录")
    ap.add_argument("--ledger-out", default=None, metavar="DIR",
                    help="q-811：真数据镜像 + 台账写 DIR/mirror，演练 full/放行路径（不碰生产台账）")
    ap.add_argument("--repeat", type=int, default=1, metavar="N",
                    help="q-843：对同一个 DIR/mirror 连跑 N 次 record（默认 1）。N>=2 时第 2..N 次"
                         "必须 already_present 且临时台账仍 1 行；必须和 --ledger-out 一起用")
    ap.add_argument("--concurrency", type=int, default=1, metavar="N",
                    help="q-854：对同一个 DIR/mirror 同时起 N 个 record 进程（默认 1）。N>=2 时"
                         "必须恰好 1 个 written、其余 already_present、台账仍 1 行；必须和"
                         " --ledger-out 一起用，且不能和 --repeat>1 同用")
    ap.add_argument("--mirror-subset", action="store_true", dest="mirror_subset",
                    help="q-824：镜像只挂 00/30/60/68、reports/selections、models 与顶层 *.json"
                         "（默认全挂）。必须和 --ledger-out 一起用")
    ap.add_argument("--keep", action="store_true", help="保留三档夹具目录（默认跑完即删）")
    ap.add_argument("--no-coverage-reuse", action="store_true", dest="no_coverage_reuse",
                    help="q-822：关掉 --ledger-out 对 --real coverage 的复用（A/B 对照用，"
                         "会让 5192 个 CSV 被枚举第二遍）")
    ap.add_argument("--no-parallel-tier-universe", action="store_true",
                    help="三档不钉分母（只在枚举分母下跑，快但 0 覆盖会报 no_csv 之外的误判）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    try:
        trade_date = date.fromisoformat(str(args.as_of)).isoformat()
    except ValueError:
        print(f"输入错误：--as-of 不是 YYYY-MM-DD：{args.as_of!r}")
        return 2
    if args.total <= 0:
        print(f"输入错误：--total 必须 > 0（{args.total}）")
        return 2
    if args.with_bar < 0 or args.with_bar > args.total:
        print(f"输入错误：--with-bar 应在 [0, {args.total}]（{args.with_bar}）")
        return 2
    if not WRITER.exists():
        print(f"环境错误：找不到落盘器 {WRITER}")
        return 2
    if args.mirror_subset and not args.ledger_out:
        print("输入错误：--mirror-subset 只在 --ledger-out 下有效（它只改镜像怎么挂）")
        return 2
    if args.repeat < 1:
        print(f"输入错误：--repeat 必须 >= 1（{args.repeat}）")
        return 2
    if args.repeat > 1 and not args.ledger_out:
        print("输入错误：--repeat 只在 --ledger-out 下有效（它演练的是同一镜像连跑 record）")
        return 2
    if args.concurrency < 1:
        print(f"输入错误：--concurrency 必须 >= 1（{args.concurrency}）")
        return 2
    if args.concurrency > 1 and not args.ledger_out:
        print("输入错误：--concurrency 只在 --ledger-out 下有效（它演练的是两进程抢同一镜像台账）")
        return 2
    if args.concurrency > 1 and args.repeat > 1:
        print("输入错误：--concurrency 与 --repeat>1 不能同用（一个测并发互斥，一个测串行幂等）")
        return 2

    tiers = [t.strip() for t in str(args.tiers).split(",") if t.strip()]
    unknown = [t for t in tiers if t not in TIER_SPECS]
    if unknown:
        print(f"输入错误：未知档位 {unknown}（可选 {sorted(TIER_SPECS)}）")
        return 2

    # 三档：0 覆盖时枚举分母会是 0 只 CSV，仍要让它按 --total 报缺票数
    tier_universe = None if args.no_parallel_tier_universe else (args.universe or args.total)

    scan_stats: dict[str, Any] = {"calls": 0, "seconds": 0.0, "reused": 0, "saved_seconds": 0.0}
    wall: dict[str, float] = {}
    out: dict[str, Any] = {"as_of": trade_date, "total": args.total, "with_bar": args.with_bar,
                           "tiers": [], "real": None, "real_ledger_out": None, "fixtures": None,
                           "coverage_scans": scan_stats, "wall_clock": wall}
    root = Path(tempfile.mkdtemp(prefix="forward_outage_replay_"))
    rows: list[str] = []
    started_all = time.perf_counter()
    try:
        t_tiers = time.perf_counter()
        for index, tier in enumerate(tiers):
            tier_root = root / f"{index}_{tier}"
            tier_root.mkdir(parents=True, exist_ok=True)
            result = replay_tier(tier, tier_root, total=args.total, with_bar=args.with_bar,
                                 trade_date=trade_date, universe=tier_universe)
            out["tiers"].append(result)
            rows.append(result["one_liner"])
        out["fixtures"] = str(root)
        wall["tiers"] = round(time.perf_counter() - t_tiers, 3)

        real_mode = args.real == "yes" or (args.real == "auto" and Path(args.data_dir).is_dir())
        if real_mode:
            t_real = time.perf_counter()
            real = replay_real(args.data_dir, trade_date,
                               universe=args.universe or DEFAULT_TOTAL, stats=scan_stats)
            wall["real"] = round(time.perf_counter() - t_real, 3)
            out["real"] = real
            rows.append(real["one_liner"])

        # q-811：--ledger-out 单独一条真机路径。给不给 --real 都跑——
        # 这条路径本来就不写生产台账，用真 CSV/归档演练 full/放行是它的全部目的。
        # q-822：--real 刚算过的 coverage 在这里复用；交易日/分母对不上时如实重算。
        if args.ledger_out:
            if not Path(args.data_dir).is_dir():
                print(f"环境错误：--ledger-out 需要真实数据目录，找不到 {args.data_dir}")
                return 2
            t_ledger = time.perf_counter()
            ledger_out = replay_real_ledger_out(
                args.data_dir, args.ledger_out, trade_date,
                universe=args.universe or DEFAULT_TOTAL, subset=args.mirror_subset,
                python=None, coverage=(out["real"] or {}).get("coverage"),
                reuse_coverage=not args.no_coverage_reuse, repeat=args.repeat,
                concurrency=args.concurrency, stats=scan_stats)
            wall["ledger_out"] = round(time.perf_counter() - t_ledger, 3)
            out["real_ledger_out"] = ledger_out
            rows.append(ledger_out["one_liner"])
            if (ledger_out.get("note") or "").startswith("生产台账被改动"):
                # 镜像隔离失效是「工具自己出错」，不能混进档位不符预期，直接当环境错误
                print(f"环境错误：{ledger_out['note']}")
                return 2
    finally:
        wall["total"] = round(time.perf_counter() - started_all, 3)
        if args.keep:
            print(f"夹具保留：{root}")
        else:
            shutil.rmtree(root, ignore_errors=True)
            out["fixtures"] = None

    tier_ok = all(item["ok"] for item in out["tiers"])
    real_ok = True if out["real"] is None else bool(out["real"]["ok"])
    ledger_ok = True if out["real_ledger_out"] is None else bool(out["real_ledger_out"]["ok"])
    overall = 0 if (tier_ok and real_ok and ledger_ok) else 1

    if args.json:
        out["rc"] = overall
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        print(f"# 落盘器断档回放 {trade_date}｜三档 {len(out['tiers'])}｜分母 {args.total}")
        for line in rows:
            print(line)
        if out["real"] is not None and out["real"]["note"]:
            print(f"注意：{out['real']['note']}")
        if out["real_ledger_out"] is not None:
            lo = out["real_ledger_out"]
            if lo.get("note"):
                print(f"注意：{lo['note']}")
            if lo.get("mirror"):
                kinds = lo.get("mirror_links") or {}
                kinds_txt = "、".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "无"
                print(f"镜像条目 {lo.get('mirror_entries', 0)} 条"
                      f"（{'子集' if lo.get('mirror_subset') else '全挂'}：{kinds_txt}）")
                print(f"镜像台账（可核）：{lo['mirror']}（--keep 之外的调用方目录，本器不删）")
            if int(lo.get("repeat") or 1) > 1:
                detail = "｜".join(
                    f"#{item['index']} {item['status'] or '?'} rows={item['temp_ledger_rows']}"
                    f" rc={item['rc']}" for item in lo.get("runs") or [])
                print(f"连跑明细：{detail}")
            if int(lo.get("concurrency") or 1) > 1:
                detail = "｜".join(
                    f"#{item['index']} pid={item['pid']} {item['status'] or '?'}"
                    f" rows={item['temp_ledger_rows']} rc={item['rc']}"
                    for item in lo.get("runs") or [])
                print(f"并发明细：{detail}（written={lo.get('written_count')}"
                      f" already_present={lo.get('already_present_count')}）")
        if scan_stats["calls"]:
            reuse = out["real_ledger_out"] or {}
            print(f"coverage_report 调用 {scan_stats['calls']} 次"
                  f"（真机大树）｜累计 {scan_stats['seconds']:.2f}s"
                  f"｜复用 {scan_stats['reused']} 次，省下 {scan_stats['saved_seconds']:.2f}s"
                  f"｜ledger-out coverage_reuse={reuse.get('coverage_reuse', '-')}")
        wall_txt = "｜".join(f"{name} {sec:.2f}s" for name, sec in wall.items())
        print(f"墙钟：{wall_txt}")
        print(f"结论：{'三档/真机全部符合预期' if overall == 0 else '有档位不符预期（见上）'}")
    return overall


if __name__ == "__main__":
    raise SystemExit(main())
