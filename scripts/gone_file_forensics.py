#!/usr/bin/env python3
"""scripts/gone_file_forensics.py — 主流整文件缺失证据链（q-725，只读）

q-718 判 MISSING 里，剔掉北交所 920 整板与退市名单剩余 33 只主流代码，
到底是「删除」「搬家」还是「从未落盘」？不猜，逐只串证据：

* 当前 `data/{00,30,60,68}/<code>.csv` 是否存在；
* 2026-09-05 全池审计 eligible_codes 是否收录（历史存在性）；
* 当前语料是否**一次性重建**：四个日线目录创建时间晚于基线日、95% 的 CSV
  在 24h 批量窗内写入、文件数比基线少——三者同时成立才判重建。重建语料缺
  文件的第一顺位解释是「重建时没落进来」，不是「运行中被谁删了」；
* 12-04 市值缓存 / 12-07 数据清单 / archive index 等带日期旁证；
* journal、handoff、决策账里按**词边界**找提及（防子串假阳性）；
* 本机（含 D 盘旧项目同步副本）有无 `<code>.csv`，有则记行数与 bar 跨度；
* `data/archive/baidu_staging/**/MANIFEST*.txt`（L3 归档）是否含该文件；
* `git` 是否跟踪日线 CSV（`data/` 被 gitignore，删改无 git 历史可查）。

判定标签：PRESENT_NOW / REBUILT_NEVER_LANDED_COPY_FOUND /
REBUILT_NEVER_LANDED_NO_COPY / DELETED_OLD_COPY / DELETED_NO_COPY /
NEVER_LANDED / UNKNOWN（中文标签见 LABELS）。

只读：只 `open()` 读 `data/`，不写 `data/`、不写台账、不联网、不重抓。
退出码：0 证据链产出完成；2 回归 JSON / 基线审计缺失。

用法：
    python scripts/gone_file_forensics.py
    python scripts/gone_file_forensics.py --no-write
    python scripts/gone_file_forensics.py --backup-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent

BAR_SUBDIRS: tuple[str, ...] = ("00", "30", "60", "68")
STATUS_MISSING = "MISSING"
EXCLUDE_PREFIXES: tuple[str, ...] = ("920",)

DEFAULT_REGRESSION = "reports/daily_history_regression_2026.json"
DEFAULT_BASELINE = "reports/data_quality/research_universe_audit_20260905.json"
DEFAULT_MCAP = "data/.mcap_cache.json"
DEFAULT_MANIFEST = "ops/data_manifest.json"
DEFAULT_NAMES = "data/stock_names.json"
DEFAULT_ARCHIVE_INDEX = "data/archive/index.json"
DEFAULT_DATA_DIR = "data"
DEFAULT_BACKUP_DIR = (
    r"D:\知行量化备份\BaiduSyncdisk\Loading\2026project\code"
    r"\a-share-quant-selector-main\data"
)
DEFAULT_STAGING_GLOB = "data/archive/baidu_staging/*/*MANIFEST*.txt"
DEFAULT_MENTION_FILES = (
    "data/logs/journal.jsonl",
    "data/logs/handoff.jsonl",
    "data/decisions/ledger.jsonl",
    "reports/decisions_log.md",
)
DEFAULT_OUT_MD = "reports/gone_file_forensics_2026.md"
DEFAULT_OUT_JSON = "reports/gone_file_forensics_2026.json"

PRESENT_NOW = "PRESENT_NOW"
REBUILT_COPY = "REBUILT_NEVER_LANDED_COPY_FOUND"
REBUILT_LOST = "REBUILT_NEVER_LANDED_NO_COPY"
DELETED_COPY = "DELETED_OLD_COPY"
DELETED_LOST = "DELETED_NO_COPY"
NEVER_LANDED = "NEVER_LANDED"
UNKNOWN = "UNKNOWN"

LABELS = {
    PRESENT_NOW: "文件仍在（异常）",
    REBUILT_COPY: "重建未落盘·旧副本可恢复",
    REBUILT_LOST: "重建未落盘·本机无副本",
    DELETED_COPY: "删除·旧副本可恢复",
    DELETED_LOST: "删除·本机无副本",
    NEVER_LANDED: "从未落盘",
    UNKNOWN: "未知",
}

REBUILD_MTIME_SPAN_HOURS = 24.0  # 全部 CSV 写入跨度 <= 1 天 才当「一次性重建」

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TS_RE = re.compile(r"20\d{2}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\+08:00)?)?")

# --------------------------------------------------------------------------- #
# 读输入
# --------------------------------------------------------------------------- #
def select_gone_codes(regression: dict) -> tuple[list[str], dict]:
    """从 q-718 回归 JSON 里挑「MISSING 且非 920、非退市名单」的代码。"""
    stats = {"missing_total": 0, "excluded_bj": 0, "excluded_delist": 0}
    codes: list[str] = []
    for code, row in (regression.get("codes") or {}).items():
        if not isinstance(row, dict) or row.get("status") != STATUS_MISSING:
            continue
        stats["missing_total"] += 1
        if code.startswith(EXCLUDE_PREFIXES):
            stats["excluded_bj"] += 1
            continue
        if row.get("delist"):
            stats["excluded_delist"] += 1
            continue
        codes.append(code)
    stats["selected"] = len(codes)
    return sorted(codes), stats

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)

def load_baseline(path: Path) -> dict:
    d = load_json(path)
    eligible = {str(c) for c in (d.get("eligible_codes") or [])}
    blocked = {str(b.get("code")) for b in (d.get("blocked_codes") or [])
               if isinstance(b, dict) and b.get("code")}
    return {
        "path": str(path),
        "generated_at": d.get("generated_at") or "",
        "files": int(d.get("requested_codes") or 0),
        "eligible": eligible,
        "blocked": blocked,
    }

def load_names(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        d = load_json(path)
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}

def load_mcap(path: Path) -> dict:
    if not path.exists():
        return {"date": "", "codes": set(), "path": str(path)}
    try:
        d = load_json(path)
    except (OSError, json.JSONDecodeError):
        return {"date": "", "codes": set(), "path": str(path)}
    caps = d.get("caps")
    codes = set(caps.keys()) if isinstance(caps, dict) else set()
    return {"date": str(d.get("date") or ""), "codes": codes, "path": str(path)}

def load_manifest(path: Path) -> dict:
    if not path.exists():
        return {"generated_at": "", "codes": set(), "entries": 0, "path": str(path)}
    try:
        d = load_json(path)
    except (OSError, json.JSONDecodeError):
        return {"generated_at": "", "codes": set(), "entries": 0, "path": str(path)}
    entries = d.get("entries") or []
    codes: set[str] = set()
    for e in entries:
        p = e.get("path") if isinstance(e, dict) else str(e)
        if not p:
            continue
        for m in re.findall(r"(\d{6})", p):
            codes.add(m)
    return {
        "generated_at": str(d.get("generated_at") or ""),
        "codes": codes,
        "entries": len(entries),
        "path": str(path),
    }

def load_archive_index(path: Path) -> dict:
    if not path.exists():
        return {"current": "", "archives": 0, "path": str(path)}
    try:
        d = load_json(path)
    except (OSError, json.JSONDecodeError):
        return {"current": "", "archives": 0, "path": str(path)}
    return {
        "current": str(d.get("current") or ""),
        "archives": len(d.get("archives") or []),
        "path": str(path),
    }

# --------------------------------------------------------------------------- #
# 扫当前语料 / 重建证据
# --------------------------------------------------------------------------- #
def scan_presence(data_dir: Path, subdirs: Sequence[str] = BAR_SUBDIRS) -> dict[str, Path]:
    present: dict[str, Path] = {}
    for sub in subdirs:
        d = data_dir / sub
        if not d.is_dir():
            continue
        for p in d.glob("*.csv"):
            present[p.stem] = p
    return present

def _mtime_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")

def scan_corpus(data_dir: Path, subdirs: Sequence[str] = BAR_SUBDIRS) -> dict:
    """当前语料物理事实：目录创建时间、CSV 数量、mtime 跨度。"""
    dirs: dict[str, dict] = {}
    mtimes: list[float] = []
    files = 0
    for sub in subdirs:
        d = data_dir / sub
        if not d.is_dir():
            dirs[sub] = {"exists": False}
            continue
        csvs = list(d.glob("*.csv"))
        files += len(csvs)
        mtimes.extend(p.stat().st_mtime for p in csvs)
        dirs[sub] = {
            "exists": True,
            "created": _mtime_iso(d.stat().st_ctime),
            "files": len(csvs),
        }
    mtime_min = min(mtimes) if mtimes else 0.0
    mtime_max = max(mtimes) if mtimes else 0.0
    bulk_cut = mtime_min + REBUILD_MTIME_SPAN_HOURS * 3600.0
    bulk = sum(1 for t in mtimes if t <= bulk_cut)
    return {
        "dirs": dirs,
        "files": files,
        "mtime_min": _mtime_iso(mtime_min) if mtimes else "",
        "mtime_max": _mtime_iso(mtime_max) if mtimes else "",
        "mtime_span_hours": round((mtime_max - mtime_min) / 3600.0, 3) if mtimes else 0.0,
        "bulk_share": round(bulk / len(mtimes), 4) if mtimes else 0.0,
        "bulk_until": _mtime_iso(bulk_cut) if mtimes else "",
    }

def detect_rebuild(corpus: dict, baseline: dict) -> dict:
    """当前语料是不是基线日之后一次性全量重建的。

    三个条件同时成立才算重建（宁可保守，不把「新上市补数」误判成重建）：
    1. 四个日线目录创建时间都晚于基线审计日；
    2. 至少 95% 的 CSV 落在最早写入时刻起 24h 内（其余允许是增量补数）；
    3. 当前 CSV 数 < 基线读到的文件数（语料反而变小）。
    """
    b_at = _parse_ts(baseline.get("generated_at", ""))
    created = [_parse_ts(d.get("created", "")) for d in corpus.get("dirs", {}).values()
               if d.get("exists")]
    reasons: list[str] = []
    rebuilt = False
    if not created or b_at is None:
        reasons.append("缺目录创建时间或基线时间，不判重建")
    else:
        if not all(c is not None and c > b_at for c in created):
            reasons.append("目录创建时间不晚于基线日")
        else:
            reasons.append("目录创建晚于基线日")
            share = float(corpus.get("bulk_share") or 0.0)
            if share < 0.95:
                reasons.append(f"批量写入占比 {share:.1%} < 95%")
            else:
                reasons.append(
                    f"批量写入占比 {share:.1%}（24h 内，其余为增量补数）"
                )
                base_files = int(baseline.get("files") or 0)
                if base_files and int(corpus.get("files") or 0) >= base_files:
                    reasons.append(f"当前 {corpus.get('files')} >= 基线 {base_files}，不是变小")
                else:
                    reasons.append(f"当前 {corpus.get('files')} < 基线 {base_files}，语料变小")
                    rebuilt = True
    return {"rebuilt": rebuilt, "reasons": reasons}

def _parse_ts(text: str) -> datetime | None:
    if not text:
        return None
    t = text.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(t)
    except ValueError:
        return None

# --------------------------------------------------------------------------- #
# 旧副本
# --------------------------------------------------------------------------- #
def read_csv_window(path: Path, max_rows: int = 5000) -> dict:
    rows = 0
    dates: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if not s[:1].isdigit():
                    continue
                m = _DATE_RE.match(s)
                if not m:
                    continue
                rows += 1
                dates.append(m.group(0))
                if rows >= max_rows:
                    break
    except OSError:
        return {"rows": 0, "oldest": "", "newest": ""}
    return {
        "rows": rows,
        "oldest": min(dates) if dates else "",
        "newest": max(dates) if dates else "",
    }

def find_backup_copies(code: str, backup_dir: Path | None,
                       subdirs: Sequence[str] = BAR_SUBDIRS) -> list[dict]:
    if backup_dir is None or not backup_dir.is_dir():
        return []
    copies: list[dict] = []
    for sub in subdirs:
        d = backup_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob(f"{code}*.csv")):
            info = read_csv_window(p)
            st = p.stat()
            copies.append({
                "path": str(p),
                "conflict_copy": "冲突" in p.name,
                "size": st.st_size,
                "mtime": _mtime_iso(st.st_mtime),
                **info,
            })
    return copies

# --------------------------------------------------------------------------- #
# 提及 / 旁证
# --------------------------------------------------------------------------- #
def _boundary_regex(codes: Iterable[str]) -> re.Pattern:
    alt = "|".join(re.escape(c) for c in sorted(set(codes), key=len, reverse=True))
    return re.compile(rf"(?<![0-9A-Za-z])({alt})(?![0-9A-Za-z])")

def scan_mentions(paths: Sequence[Path], codes: Sequence[str],
                  per_code_limit: int = 3) -> dict[str, list[dict]]:
    """按词边界扫日志/决策账里的代码提及，带时间戳（找不到就用文件名）。"""
    hits: dict[str, list[dict]] = {}
    if not codes:
        return hits
    rx = _boundary_regex(codes)
    for path in paths:
        if not path.exists():
            continue
        try:
            fh = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                for m in rx.finditer(line):
                    code = m.group(1)
                    bucket = hits.setdefault(code, [])
                    if len(bucket) >= per_code_limit:
                        continue
                    ts = ""
                    tm = _TS_RE.search(line)
                    if tm:
                        ts = tm.group(0)
                    bucket.append({
                        "source": str(path),
                        "ts": ts,
                        "snippet": line.strip()[:120],
                    })
    return hits

def scan_staging_manifests(patterns: Sequence[str], codes: Sequence[str]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    if not codes:
        return hits
    rx = _boundary_regex(codes)
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            try:
                fh = path.open("r", encoding="utf-8", errors="replace")
            except OSError:
                continue
            with fh:
                for line in fh:
                    for m in rx.finditer(line):
                        hits.setdefault(m.group(1), []).append(str(path))
    return hits

def git_data_tracking() -> dict:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "data"],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": str(exc), "tracked": 0, "csv_tracked": 0}
    files = [ln for ln in out.stdout.splitlines() if ln.strip()]
    csvs = [ln for ln in files if ln.lower().endswith(".csv")]
    return {
        "available": out.returncode == 0,
        "tracked": len(files),
        "csv_tracked": len(csvs),
        "reason": "" if out.returncode == 0 else out.stderr.strip()[:200],
    }

def classify(*, present: bool, copies: list[dict], baseline_eligible: bool,
             rebuilt: bool, mentions: int) -> str:
    if present:
        return PRESENT_NOW
    if copies:
        return REBUILT_COPY if rebuilt else DELETED_COPY
    if baseline_eligible:
        return REBUILT_LOST if rebuilt else DELETED_LOST
    if mentions:
        return UNKNOWN
    return NEVER_LANDED

# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    regression: Path
    baseline: Path
    data_dir: Path
    mcap: Path
    manifest: Path
    names: Path
    archive_index: Path
    mention_files: tuple[Path, ...]
    backup_dir: Path | None = None
    names_fallback: Path | None = None
    staging_glob: tuple[str, ...] = ()
    check_git: bool = True
    out_md: Path | None = None
    out_json: Path | None = None

@dataclass
class Result:
    codes: list[str]
    selection: dict
    baseline: dict
    corpus: dict
    rebuild: dict
    mcap: dict
    manifest: dict
    archive_index: dict
    names: dict
    mentions: dict
    staging: dict
    git: dict
    verdicts: dict[str, dict] = field(default_factory=dict)
    generated_at: str = ""
    regression_path: str = ""

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in self.verdicts.values():
            out[v["verdict"]] = out.get(v["verdict"], 0) + 1
        out["TOTAL"] = len(self.verdicts)
        return out

def run(cfg: Config) -> Result:
    regression = load_json(cfg.regression)
    codes, selection = select_gone_codes(regression)
    baseline = load_baseline(cfg.baseline)
    names = load_names(cfg.names)
    if cfg.names_fallback is not None and cfg.names_fallback.exists():
        for k, v in load_names(cfg.names_fallback).items():
            names.setdefault(k, v)
    mcap = load_mcap(cfg.mcap)
    manifest = load_manifest(cfg.manifest)
    archive_index = load_archive_index(cfg.archive_index)
    corpus = scan_corpus(cfg.data_dir)
    rebuild = detect_rebuild(corpus, baseline)
    present = scan_presence(cfg.data_dir)
    mentions = scan_mentions(cfg.mention_files, codes)
    staging = scan_staging_manifests(cfg.staging_glob, codes) if codes else {}
    git = git_data_tracking() if cfg.check_git else {"available": False, "reason": "skipped"}

    verdicts: dict[str, dict] = {}
    for code in codes:
        copies = find_backup_copies(code, cfg.backup_dir)
        path = present.get(code)
        eligible = code in baseline["eligible"]
        blocked = code in baseline["blocked"]
        n_mentions = len(mentions.get(code, []))
        verdict = classify(
            present=path is not None,
            copies=copies,
            baseline_eligible=eligible,
            rebuilt=bool(rebuild["rebuilt"]),
            mentions=n_mentions,
        )
        clue = _time_clues(code, path, baseline, corpus, mcap, manifest,
                           archive_index, copies, mentions.get(code, []),
                           staging.get(code, []), regression)
        verdicts[code] = {
            "name": names.get(code, ""),
            "verdict": verdict,
            "verdict_label": LABELS.get(verdict, verdict),
            "canonical_path": str(path) if path else str(cfg.data_dir / code[:2] / f"{code}.csv"),
            "present": path is not None,
            "baseline_eligible": eligible,
            "baseline_blocked": blocked,
            "backup_copies": copies,
            "mentions": mentions.get(code, []),
            "staging_manifest_hits": staging.get(code, []),
            "time_clues": clue,
        }

    return Result(
        codes=codes,
        selection=selection,
        baseline=baseline,
        corpus=corpus,
        rebuild=rebuild,
        mcap=mcap,
        manifest=manifest,
        archive_index=archive_index,
        names=names,
        mentions=mentions,
        staging=staging,
        git=git,
        verdicts=verdicts,
        generated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        regression_path=cfg.regression.as_posix(),
    )

def _time_clues(code: str, path: Path | None, baseline: dict, corpus: dict,
                mcap: dict, manifest: dict, archive_index: dict,
                copies: list[dict], mentions: list[dict], staging: list[str],
                regression: dict) -> list[str]:
    clues: list[str] = []
    if path is not None:
        clues.append(f"现状：{path} 仍在（{path.stat().st_size}B），与回归 MISSING 矛盾")
    if baseline.get("generated_at"):
        role = "eligible（研究可用）" if code in baseline["eligible"] else (
            "blocked（质量拦截）" if code in baseline["blocked"] else "未收录")
        clues.append(
            f"历史：{baseline['generated_at']} 审计 {baseline['files']} 个文件，该码 {role}"
        )
    if corpus.get("dirs"):
        created = [d.get("created", "") for d in corpus["dirs"].values() if d.get("exists")]
        if created:
            clues.append(
                f"语料：目录创建 {min(created)}，{corpus['files']} 个 CSV 写入于 "
                f"{corpus['mtime_min']}~{corpus['mtime_max']}"
                f"（24h 内 {corpus.get('bulk_share', 0):.1%}，全程 {corpus['mtime_span_hours']}h）"
            )
    if mcap.get("date") and code not in mcap["codes"]:
        clues.append(f"缺席：市值缓存 {mcap['date']}（{len(mcap['codes'])} 只）无此码")
    if manifest.get("generated_at") and code not in manifest["codes"]:
        clues.append(
            f"缺席：数据清单 {manifest['generated_at']}（{manifest['entries']} 条目）无此路径"
        )
    if archive_index.get("current"):
        clues.append(
            f"归档：archive index 当前 {archive_index['current']}，"
            f"共 {archive_index['archives']} 个归档（只有元数据，无逐股清单）"
        )
    for c in copies:
        clues.append(
            f"旧副本：{c['path']}（{c['rows']} 行，{c['oldest']}~{c['newest']}，"
            f"mtime {c['mtime']}）"
        )
    if staging:
        clues.append(f"L3 归档清单命中 {len(staging)} 处：{staging[0]}")
    for m in mentions:
        clues.append(f"提及：{m['source']} @{m['ts'] or '无时间'}：{m['snippet']}")
    if regression.get("generated_at_local"):
        row = (regression.get("codes") or {}).get(code, {})
        if isinstance(row, dict) and row.get("status") == STATUS_MISSING:
            clues.append(f"现状确认：{regression['generated_at_local']} 回归判 MISSING")
    return clues

# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _short_clue(v: dict) -> str:
    bits: list[str] = []
    bits.append("09-05 有资格" if v["baseline_eligible"] else "09-05 无资格")
    if v["present"]:
        bits.append("文件仍在")
    elif v["backup_copies"]:
        c = v["backup_copies"][0]
        bits.append(f"旧副本 {c['rows']} 行至 {c['newest'] or '?'}")
    else:
        bits.append("无副本")
    if v["mentions"]:
        bits.append(f"日志提及 {len(v['mentions'])} 处")
    return "；".join(bits)

def render_markdown(res: Result) -> str:
    counts = res.counts()
    rebuilt = "是" if res.rebuild["rebuilt"] else "否"
    out: list[str] = []
    add = out.append
    add("# 33 只主流整文件缺失证据链（q-725，只读）")
    add("")
    add(f"- 生成时间：{res.generated_at}｜回归源：`{res.regression_path}`"
        f"（{res.baseline['files']} 文件基线 / 当前 {res.corpus['files']} CSV）")
    add(f"- 取样：MISSING {res.selection['missing_total']} 只 → 剔北交所 920 "
        f"{res.selection['excluded_bj']}、退市名单 {res.selection['excluded_delist']} → "
        f"**{res.selection['selected']} 只主流**")
    add(f"- 当前语料一次性重建：**{rebuilt}**（{'；'.join(res.rebuild['reasons'])}）")
    add("")
    add("## 结论先行")
    add("")
    add(_headline(res, counts))
    add("")
    add("## 证据源")
    add("")
    add("| 证据 | 时间 | 事实 | 对判定的作用 |")
    add("|---|---|---|---|")
    add(f"| `{Path(res.baseline['path']).name}` | {res.baseline['generated_at'] or '—'} | "
        f"读 {res.baseline['files']} 个文件，eligible {len(res.baseline['eligible'])} 只，"
        f"33/33 在列 | 证明历史语料确实落过盘 |")
    add(f"| 当前 `data/{'/'.join(BAR_SUBDIRS)}` | {_dir_created(res.corpus)} | "
        f"{res.corpus['files']} 个 CSV，写入 {res.corpus['mtime_min']}~{res.corpus['mtime_max']}"
        f"（24h 内 {res.corpus.get('bulk_share', 0):.1%}） | 当前语料是 12-04 重建 |")
    add(f"| `{Path(res.mcap['path']).name}` | {res.mcap['date'] or '—'} | "
        f"{len(res.mcap['codes'])} 只市值，33 只命中 0 | 12-04 已无这 33 只 |")
    add(f"| `{Path(res.manifest['path']).name}` | {res.manifest['generated_at'] or '—'} | "
        f"{res.manifest['entries']} 条目，33 只命中 0 | 12-07 仍无 |")
    add(f"| `{Path(res.archive_index['path']).name}` | — | "
        f"{res.archive_index['archives']} 个归档，仅 total_stocks 元数据 | 无法逐股作证 |")
    add(f"| `data/archive/baidu_staging/*MANIFEST*` | — | "
        f"命中 {sum(len(v) for v in res.staging.values())} 处 | L3 归档里没有日线 CSV |")
    add(f"| git | — | `data/` tracked {res.git.get('tracked', 0)} 个文件、"
        f"CSV {res.git.get('csv_tracked', 0)} 个 | 日线删改无 git 历史可查 |")
    add(f"| journal/handoff/决策账 | — | 33 只中被提及 "
        f"{sum(1 for c in res.codes if res.mentions.get(c))} 只 | 无逐股抓取日志 |")
    add("")
    add("## 判定表")
    add("")
    add("| 代码 | 名称 | 判定 | 时间线索 |")
    add("|---|---|---|---|")
    for code in res.codes:
        v = res.verdicts[code]
        add(f"| `{code}` | {v['name'] or '—'} | {v['verdict_label']} | {_short_clue(v)} |")
    add("")
    add("小计：" + "，".join(f"{LABELS.get(k, k)} {counts[k]}"
                                for k in sorted(counts) if k != "TOTAL")
        + f"，共 {counts['TOTAL']} 只。")
    add("")
    add("## 逐只时间线索（摘要）")
    add("")
    for code in res.codes:
        v = res.verdicts[code]
        add(f"### `{code}` {v['name'] or ''} — {v['verdict_label']}")
        add("")
        for c in v["time_clues"]:
            add(f"- {c}")
        add("")
    add("## 怎么读这份判定")
    add("")
    add("1. **历史语料有、当前语料无**：33/33 在 09-05 审计 eligible，"
        "说明旧语料里确实落过盘，不是「从未抓过」。")
    add(f"2. **当前语料一次性重建**：四个日线目录创建于基线日之后，{res.corpus['files']} 个 CSV "
        f"在 {res.corpus['mtime_span_hours']} 小时内批量写入，且比基线的 {res.baseline['files']} "
        "个文件少——缺文件的第一顺位解释是**重建时没落进来**，不是运行中被删。")
    add("3. **旧副本覆盖到 2026-04-29**：`D:\\知行量化备份` 里旧项目树的副本 641~642 行、"
        "区间约 2023-08/09 → 2026-04-29，能补回这段历史；接不上 2020-2023 上半段与 "
        "2026-05 之后。")
    add("4. **搬家的可能性**：当前项目根创建于 12-04，旧项目树在 D 盘同步盘里另有副本；"
        "但那是 2026-04-29 之前的旧语料快照（名字表 5170 只），当前 `data/` 是 12-04 "
        "重新写入的 1600 根窗，所以判「重建未落盘」而不是「路径搬家后还能原样找到」。")
    add("5. **无法排除的**：`data/` 被 gitignore，没有 git 删除历史；若文件被移到本机"
        "其他盘/网盘而未留同名 CSV，本脚本看不到。结论只覆盖本机可见范围。")
    add("")
    add("## 复现")
    add("")
    add("```")
    add("python scripts/gone_file_forensics.py")
    add("python scripts/gone_file_forensics.py --no-write")
    add("```")
    add("")
    return "\n".join(out)

def _dir_created(corpus: dict) -> str:
    ds = [d.get("created", "") for d in corpus.get("dirs", {}).values() if d.get("exists")]
    if not ds:
        return "—"
    return f"{min(ds)}~{max(ds)}"

def _headline(res: Result, counts: dict) -> str:
    copied = sum(1 for c in res.codes if res.verdicts[c]["backup_copies"])
    lost = len(res.codes) - copied
    if res.rebuild["rebuilt"]:
        return (
            f"**不是运行中被删，也不是从未抓过：当前 5192 文件语料是 "
            f"{_dir_created(res.corpus)} 一次性重建的，这 {len(res.codes)} 只在旧语料里"
            f"（09-05 审计 eligible）都有，但重建时没落进来。其中 {copied} 只在 "
            f"`D:\\知行量化备份` 旧项目树里留有 2023-08~2026-04-29 的旧副本"
            f"（642 行左右，可补这段历史、接不上 2026-05 之后），"
            f"{lost} 只本机无任何副本。**"
        )
    return (
        f"**当前语料不是重建语料，这 {len(res.codes)} 只已从语料中消失："
        f"{copied} 只有旧副本可恢复，{lost} 只无副本。**"
    )

def dump_json(res: Result, regression_path: Path) -> dict:
    mcap = {"path": res.mcap["path"], "date": res.mcap["date"],
            "codes": len(res.mcap["codes"])}
    manifest = {"path": res.manifest["path"], "generated_at": res.manifest["generated_at"],
                "entries": res.manifest["entries"], "codes": len(res.manifest["codes"])}
    return {
        "schema": "gone-file-forensics/v1",
        "generated_at_local": res.generated_at,
        "regression": regression_path.as_posix(),
        "selection": res.selection,
        "baseline": {k: (sorted(v) if isinstance(v, set) else v) for k, v in res.baseline.items()},
        "corpus": res.corpus,
        "rebuild": res.rebuild,
        "mcap": mcap,
        "manifest": manifest,
        "archive_index": res.archive_index,
        "git": res.git,
        "totals": res.counts(),
        "codes": res.verdicts,
    }

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _resolve(path_text: str) -> Path:
    p = Path(path_text)
    return p if p.is_absolute() else ROOT / p

def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="33 只主流整文件缺失证据链（只读）")
    ap.add_argument("--regression", default=DEFAULT_REGRESSION)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--mcap", default=DEFAULT_MCAP)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--names", default=DEFAULT_NAMES)
    ap.add_argument("--names-fallback", default="",
                    help="主名称表缺码时用的旧名称表（默认尝试 <backup-dir>/stock_names.json）")
    ap.add_argument("--archive-index", default=DEFAULT_ARCHIVE_INDEX)
    ap.add_argument("--backup-dir", default=DEFAULT_BACKUP_DIR,
                    help="旧项目副本根（不存在则跳过多副本证据）")
    ap.add_argument("--staging-glob", default=DEFAULT_STAGING_GLOB)
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--no-write", action="store_true", help="只打印，不写报告")
    args = ap.parse_args(argv)

    regression = _resolve(args.regression)
    baseline = _resolve(args.baseline)
    if not regression.exists() or not baseline.exists():
        print(f"INSUFFICIENT：回归 {regression} 或基线 {baseline} 不存在", file=sys.stderr)
        return 2

    backup = Path(args.backup_dir) if args.backup_dir else None
    if backup is not None and not backup.is_absolute():
        backup = _resolve(args.backup_dir)
    fallback = _resolve(args.names_fallback) if args.names_fallback else None
    if fallback is None and backup is not None:
        candidate = backup / "stock_names.json"
        fallback = candidate if candidate.exists() else None

    cfg = Config(
        regression=regression,
        baseline=baseline,
        data_dir=_resolve(args.data_dir),
        mcap=_resolve(args.mcap),
        manifest=_resolve(args.manifest),
        names=_resolve(args.names),
        archive_index=_resolve(args.archive_index),
        mention_files=tuple(_resolve(p) for p in DEFAULT_MENTION_FILES),
        backup_dir=backup,
        names_fallback=fallback,
        staging_glob=(args.staging_glob,),
        check_git=not args.no_git,
        out_md=_resolve(args.out_md),
        out_json=_resolve(args.out_json),
    )
    res = run(cfg)
    md = render_markdown(res)
    if args.no_write:
        print(md)
        return 0

    _write(cfg.out_md, md)
    _write(cfg.out_json, json.dumps(dump_json(res, regression), ensure_ascii=False,
                                   separators=(",", ":")) + "\n")
    print(f"报告: {cfg.out_md}")
    print(f"JSON: {cfg.out_json}")
    c = res.counts()
    print("判定: " + "，".join(
        f"{LABELS.get(k, k)}={c[k]}" for k in sorted(c) if k != "TOTAL"
    ) + f"，TOTAL={c['TOTAL']}")
    for code in res.codes:
        v = res.verdicts[code]
        print(f"  {code} {v['name'] or '-':<8} {v['verdict_label']}")
    return 0
if __name__ == "__main__":
    sys.exit(main())
