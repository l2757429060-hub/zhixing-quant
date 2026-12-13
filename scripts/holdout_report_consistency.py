#!/usr/bin/env python3
"""scripts/holdout_report_consistency.py — holdout 报告结论 vs 封存件结论 三向一致性核对（q-522）

回答一个问题：**仓库里公开的 `reports/holdout_<月>.md` 说「通过/不通过」，和
`data/holdout/sealed/` 里登记的产物说的是不是同一句？**

和已有两件工具的分工（不重复）：

* ``ops/holdout_guard.py``  — 回答「能不能揭封」（完整性 / 面板覆盖度 / revealed）；
* ``scripts/holdout_seal_check.py`` — 回答「清单还成不成立」（sha256 / 字节数 / 孤儿 / 只读复跑），
  它明确**不解析 verdict**；
* 本脚本 — 只做**结论词层面的对账**：报告写的结论 ↔ 封存件 verdict ↔ 归档链，外加哈希绑定。

三向核对（决定退出码）：

================  ==========================================================
``hash``          逐版本：实读 sha256 / 字节数 == manifest 登记（现行 + 归档）
``verdict``       每个报告解析出的结论词 vs 它所绑版本的 verdict（一致/相反/无法判定）
``current``       报告结论 vs **现行**封存件 verdict（公开判决是否对得上当下产物）
``archive``       归档链：archived_path 存在、哈希/字节数一致、archived_at + reason 齐全
``binding``       报告绑定状态：BOUND（带哈希）/ TIME_BOUND（按揭封时间推断）/
                  STALE（绑到已归档版）/ MISMATCH / UNBOUND
================  ==========================================================

只读承诺：不写 ``data/holdout/`` 任何字节，不改任何历史报告，不改判决口径。
发现矛盾只输出**差异清单 + 两种处置选项（A 重出报告 / B 报告标作废）**，不代跑处置。

退出码::

    0  CONSISTENT  报告与封存件结论对得上，哈希/归档链无缺口（NO_DATA 也返回 0：该月无产物可核对）
    1  DIVERGENT   至少一处对不上（逐条打证据 + 处置选项）
    2  CANNOT_RUN  manifest 缺失/不可解析，无从核对

用法::

    python scripts/holdout_report_consistency.py
    python scripts/holdout_report_consistency.py --json
    python scripts/holdout_report_consistency.py --month 2026-12
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SEALED_REL = Path("data") / "holdout" / "sealed"
MANIFEST_NAME = "manifest.json"
REPORTS_REL = Path("reports")

EXIT_OK, EXIT_DIVERGENT, EXIT_CANNOT_RUN = 0, 1, 2

VERDICT_ZH = {"通过": "pass", "不通过": "fail"}
VERDICT_LABEL = {"pass": "通过", "fail": "不通过"}


# ── 基础 ──────────────────────────────────────────────────────────────────


def sha256_bytes(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def normalize_rel(rel: str) -> str | None:
    posix = str(rel).replace("\\", "/").strip()
    if not posix or posix.startswith("/") or posix.startswith(".."):
        return None
    parts = [p for p in posix.split("/") if p]
    if any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def verdict_norm(raw: Any) -> str | None:
    text = str(raw or "").strip().lower()
    if text in ("pass", "通过", "passed"):
        return "pass"
    if text in ("fail", "不通过", "failed"):
        return "fail"
    return None


# ── 封存件：逐版本读 verdict + 哈希 ───────────────────────────────────────


def _load_version(sealed_dir: Path, entry: dict[str, Any], label: str,
                  kind: str) -> dict[str, Any]:
    """把一个 manifest 条目解析成版本记录（verdict / 因子数 / 哈希 / 归档链）。"""
    problems: list[str] = []
    artifact = str(entry.get("artifact") or "").strip()
    row: dict[str, Any] = {
        "label": label, "kind": kind, "artifact": artifact, "rel_path": None,
        "registered_sha256": entry.get("sha256"),
        "registered_size": entry.get("size_bytes"),
        "actual_sha256": None, "actual_size": None,
        "sealed_at": entry.get("sealed_at"), "revealed": entry.get("revealed"),
        "archived_at": entry.get("archived_at"), "reason": entry.get("reason"),
        "archived_path": entry.get("archived_path"),
        "hash_ok": False, "exists": False,
        "verdict": None, "verdict_raw": None, "death_cause": "",
        "factor_count": None, "factor_count_source": None,
        "month": None, "problems": problems,
    }

    raw_rel = entry.get("archived_path") if kind == "archived" else artifact
    rel = normalize_rel(str(raw_rel or ""))
    if not artifact:
        problems.append(f"{label} 缺 artifact 字段")
        return row
    if rel is None:
        problems.append(f"{label} 路径非法：{raw_rel!r}")
        return row
    path = sealed_dir / rel
    row["rel_path"] = rel
    if not path.exists():
        problems.append(f"{label} 产物缺失：sealed/{rel}")
        row["archive_ok"] = False if kind == "archived" else None
        return row
    row["exists"] = True

    body = path.read_bytes()
    actual_sha, actual_size = sha256_bytes(body), len(body)
    row["actual_sha256"], row["actual_size"] = actual_sha, actual_size

    if str(entry.get("sha256") or "").lower() != actual_sha:
        problems.append(f"{label} 哈希不一致（登记 {str(entry.get('sha256'))[:12]}… "
                        f"实读 {actual_sha[:12]}…）")
    registered_size = entry.get("size_bytes")
    if not isinstance(registered_size, int):
        problems.append(f"{label} size_bytes 非整数：{registered_size!r}")
    elif registered_size != actual_size:
        problems.append(f"{label} 字节数不一致（登记 {registered_size} 实读 {actual_size}）")
    row["hash_ok"] = not problems

    # 读结论字段：top-level verdict / death_cause；因子数按版本结构取
    data = read_json(path)
    if not isinstance(data, dict):
        problems.append(f"{label} 产物不可解析为 JSON：sealed/{rel}")
    else:
        row["verdict_raw"] = data.get("verdict")
        row["verdict"] = verdict_norm(data.get("verdict"))
        row["death_cause"] = str(data.get("death_cause") or "")
        month_hit = re.search(r"result_(\d{4}-\d{2})\.json", artifact)
        row["month"] = month_hit.group(1) if month_hit else str(data.get("month") or "") or None
        metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
        if isinstance(metrics.get("factors"), list):
            row["factor_count"] = len(metrics["factors"])
            row["factor_count_source"] = "len(metrics.factors)"
        elif isinstance(metrics.get("n_total"), int):
            row["factor_count"] = metrics["n_total"]
            row["factor_count_source"] = "metrics.n_total"

    if kind == "archived":
        row["archive_ok"] = row["exists"] and row["hash_ok"]
        if not str(entry.get("archived_at") or "").strip():
            problems.append(f"{label} 缺 archived_at（归档时间无法自证）")
        if not str(entry.get("reason") or "").strip():
            problems.append(f"{label} 缺 reason（不知道为何归档）")
    elif kind == "current":
        if not isinstance(entry.get("revealed"), bool):
            problems.append(f"{label} revealed 非布尔：{entry.get('revealed')!r}")
        if not parse_ts(entry.get("sealed_at")):
            problems.append(f"{label} sealed_at 不可解析：{entry.get('sealed_at')!r}")
    return row


def collect_versions(root: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sealed_dir = root / SEALED_REL
    manifest = read_json(sealed_dir / MANIFEST_NAME)
    state: dict[str, Any] = {"versions": [], "problems": []}
    if not isinstance(manifest, dict):
        return state, None
    entries = [e for e in (manifest.get("entries") or []) if isinstance(e, dict)]
    archived = [a for a in (manifest.get("archived_entries") or []) if isinstance(a, dict)]
    for i, entry in enumerate(entries):
        state["versions"].append(_load_version(sealed_dir, entry, f"entries[{i}]", "current"))
    for i, entry in enumerate(archived):
        state["versions"].append(_load_version(sealed_dir, entry, f"archived_entries[{i}]", "archived"))
    for v in state["versions"]:
        state["problems"].extend(v["problems"])
    return state, manifest


# ── 报告解析 ──────────────────────────────────────────────────────────────


def parse_report(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    head = text[:4000]
    row: dict[str, Any] = {
        "path": str(path), "name": path.name, "month": None,
        "role": "analysis_doc", "verdict": None, "verdict_raw": None,
        "death_cause": "", "declared_sealed_at": None, "declared_time_raw": None,
        "declared_factor_count": None, "bound_sha256": None, "bound_size": None,
        "voided": False,
    }
    name_hit = re.search(r"holdout_(\d{4}-\d{2})\.md$", path.name)
    if name_hit:
        row["month"] = name_hit.group(1)

    # 结论：只认「结论：通过 / 不通过」这种判决行，避免把「清单 PASS」类审计词误判
    for line in text.splitlines():
        hit = re.search(r"^[>\s*\-]*\**结论\**\s*[：:]\s*(.+)$", line.strip())
        if not hit:
            continue
        body = hit.group(1)
        if "不通过" in body:
            row["verdict"], row["verdict_raw"] = "fail", "不通过"
            break
        if "通过" in body:
            row["verdict"], row["verdict_raw"] = "pass", "通过"
            break
    death = re.search(r"^[>\s*\-]*死因\s*[：:]\s*(.+)$", text, re.MULTILINE)
    if death:
        row["death_cause"] = death.group(1).strip()

    time_hit = re.search(r"揭封时间\s*[：:]\s*`?([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.+\-]+)`?", text)
    if time_hit:
        row["declared_time_raw"] = time_hit.group(1)
        row["declared_sealed_at"] = time_hit.group(1)

    count_hit = re.search(r"(\d+)\s*个\s*(?:promoted\s*)?因子", text)
    if count_hit:
        row["declared_factor_count"] = int(count_hit.group(1))

    sha_hit = re.search(r"artifact_sha256[\s:：]*`?([0-9a-fA-F]{64})`?", text)
    if sha_hit:
        row["bound_sha256"] = sha_hit.group(1).lower()
    size_hit = re.search(r"size_bytes[\s:：]*`?(\d+)`?", text)
    if size_hit:
        row["bound_size"] = int(size_hit.group(1))

    if row["verdict"] is not None and row["month"]:
        row["role"] = "verdict_report"
    row["voided"] = "作废" in head
    return row


def match_version(report: dict[str, Any], versions: list[dict[str, Any]]) -> dict[str, Any]:
    """报告 → 它所描述的封存版本：哈希优先，其次揭封时间，再次因子数。"""
    out: dict[str, Any] = {"by": None, "version": None, "status": "UNBOUND", "detail": ""}
    if not report.get("verdict"):
        return {**out, "status": "NOT_A_VERDICT_REPORT", "detail": "非判决报告，不比对结论"}
    if report.get("bound_sha256"):
        hit = next((v for v in versions
                    if str(v.get("registered_sha256") or "").lower() == report["bound_sha256"]
                    or str(v.get("actual_sha256") or "").lower() == report["bound_sha256"]), None)
        if hit:
            stale = hit["kind"] == "archived"
            return {"by": "sha256", "version": hit,
                    "status": "STALE" if stale else "BOUND",
                    "detail": f"报告头哈希指向 {hit['label']}（{hit['kind']}）"}
        return {**out, "status": "MISMATCH", "detail": "报告头哈希对不上任何登记版本"}
    declared = parse_ts(report.get("declared_sealed_at"))
    if declared is not None:
        hits = [v for v in versions
                if parse_ts(v.get("sealed_at")) is not None
                and parse_ts(v.get("sealed_at")) == declared]
        if len(hits) == 1:
            hit = hits[0]
            stale = hit["kind"] == "archived"
            return {"by": "declared_sealed_at", "version": hit,
                    "status": "STALE" if stale else "TIME_BOUND",
                    "detail": (f"按报告揭封时间 {report.get('declared_time_raw')} 对上 "
                               f"{hit['label']}（{hit['kind']}）")}
        if hits:
            return {**out, "status": "AMBIGUOUS",
                    "detail": f"揭封时间对上 {len(hits)} 个版本，无法唯一确定"}
    if report.get("declared_factor_count") is not None:
        hits = [v for v in versions if v.get("factor_count") == report["declared_factor_count"]]
        if len(hits) == 1:
            hit = hits[0]
            stale = hit["kind"] == "archived"
            return {"by": "factor_count", "version": hit,
                    "status": "STALE" if stale else "TIME_BOUND",
                    "detail": f"按因子数 {report['declared_factor_count']} 唯一对上 {hit['label']}"}
    return {**out, "status": "UNBOUND", "detail": "报告没写哈希、揭封时间也对不上任何版本"}


# ── 三向核对 ──────────────────────────────────────────────────────────────


def _option_pair(month: str, what: str) -> list[dict[str, str]]:
    """两种处置选项：只描述动作，不代跑。"""
    return [
        {"label": "A",
         "action": "重出报告",
         "detail": (f"对现行封存件走正规 reveal 重出 reports/holdout_{month}.md，"
                    f"报告头必须带 artifact_sha256 / size_bytes / evaluated_at；"
                    f"旧报告移入归档或维持作废声明。前置：guard 完整性先过"
                    f"（当前 2020 面板截面塌缩仍 BLOCKED）。")},
        {"label": "B",
         "action": "报告标作废",
         "detail": (f"承认「{month} 无有效公开判决」：保留现有报告顶部作废声明，"
                    f"不重出、不揭封，等正规揭封时点再出报告；不改封存件、不改判决口径。")},
    ]


def check(root: str | Path = ROOT, month: str | None = None) -> dict[str, Any]:
    base = Path(root)
    state: dict[str, Any] = {
        "mode": "report_consistency", "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(base), "month_filter": month, "status": "CANNOT_RUN",
        "manifest": None, "versions": [], "reports": [], "differences": [],
        "problems": [], "read_only": True,
    }
    vstate, manifest = collect_versions(base)
    if manifest is None:
        state["problems"].append(f"manifest 缺失或不可解析：{base / SEALED_REL / MANIFEST_NAME}")
        return state
    state["versions"] = vstate["versions"]
    state["problems"] = list(vstate["problems"])
    state["manifest"] = {
        "path": str(base / SEALED_REL / MANIFEST_NAME),
        "updated_at": manifest.get("updated_at"),
        "entries": sum(1 for v in vstate["versions"] if v["kind"] == "current"),
        "archived": sum(1 for v in vstate["versions"] if v["kind"] == "archived"),
    }
    current = [v for v in vstate["versions"] if v["kind"] == "current"]
    archived = [v for v in vstate["versions"] if v["kind"] == "archived"]

    # 同一月的多条差异共用一组处置选项，只挂在第一条上，避免刷屏
    option_months: set[str] = set()

    def _opts(month: str | None, what: str) -> list[dict[str, str]]:
        key = month or "-"
        if key in option_months:
            return []
        option_months.add(key)
        return _option_pair(key, what)

    # 版本层差异：哈希 / 归档链
    for v in vstate["versions"]:
        if not v["exists"]:
            code = "ARCHIVE_MISSING" if v["kind"] == "archived" else "ARTIFACT_MISSING"
        elif not v["hash_ok"]:
            code = "ARCHIVE_HASH_MISMATCH" if v["kind"] == "archived" else "HASH_MISMATCH"
        else:
            code = None
        if code:
            state["differences"].append({
                "code": code, "month": v.get("month"), "version": v["label"],
                "summary": f"{v['label']} 封存件核对失败：{'；'.join(v['problems'])}",
                "options": [],
            })
        if v["kind"] == "archived" and v["exists"] and not v["hash_ok"]:
            pass  # 已在上面进差异清单

    # 报告层
    report_paths = sorted(glob.glob(str(base / REPORTS_REL / "holdout_*.md")))
    for raw in report_paths:
        path = Path(raw)
        rep = parse_report(path)
        if month and rep["month"] and rep["month"] != month:
            continue
        match = match_version(rep, vstate["versions"])
        rep["match_status"] = match["status"]
        rep["match_detail"] = match["detail"]
        rep["bound_version"] = match["version"]["label"] if match.get("version") else None
        rep["bound_version_kind"] = match["version"]["kind"] if match.get("version") else None
        state["reports"].append(rep)

        if rep["role"] != "verdict_report":
            continue

        bound = match.get("version")
        # 1) 报告 vs 它绑的那版
        if bound and bound.get("verdict"):
            if rep["verdict"] != bound["verdict"]:
                state["differences"].append({
                    "code": "REPORT_VS_BOUND", "month": rep["month"], "report": rep["name"],
                    "summary": (f"{rep['name']} 结论「{VERDICT_LABEL[rep['verdict']]}」"
                                f"≠ 它绑的 {bound['label']} verdict「{VERDICT_LABEL[bound['verdict']]}」"),
                    "options": [],
                })
            if rep.get("declared_factor_count") and bound.get("factor_count") \
                    and rep["declared_factor_count"] != bound["factor_count"]:
                state["differences"].append({
                    "code": "REPORT_FACTOR_COUNT", "month": rep["month"], "report": rep["name"],
                    "summary": (f"{rep['name']} 写 {rep['declared_factor_count']} 个因子，"
                                f"绑定版本 {bound['label']} 实为 {bound['factor_count']}"),
                    "options": _opts(rep["month"], "报告因子数与产物不符"),
                })
            if rep.get("bound_size") is not None and bound.get("actual_size") is not None \
                    and rep["bound_size"] != bound["actual_size"]:
                state["differences"].append({
                    "code": "REPORT_SIZE_MISMATCH", "month": rep["month"], "report": rep["name"],
                    "summary": (f"{rep['name']} 写 size_bytes={rep['bound_size']}，"
                                f"绑定版本 {bound['label']} 实为 {bound['actual_size']} B"),
                    "options": _opts(rep["month"], "报告字节数与产物不符"),
                })

        # 2) 报告 vs 现行封存件（公开判决对不对得上当下产物）
        cur = next((v for v in current if v.get("month") == rep["month"]), None)
        if cur and cur.get("verdict"):
            if rep["verdict"] != cur["verdict"]:
                state["differences"].append({
                    "code": "REPORT_VS_CURRENT", "month": rep["month"], "report": rep["name"],
                    "summary": (f"{rep['name']} 结论「{VERDICT_LABEL[rep['verdict']]}」"
                                f"vs 现行封存件「{VERDICT_LABEL[cur['verdict']]}」"
                                f"（{cur['label']} {cur['factor_count']} 因子，revealed={cur.get('revealed')}）"),
                    "evidence": {
                        "report_verdict": rep["verdict"], "report_voided": rep["voided"],
                        "current_verdict": cur["verdict"], "current_label": cur["label"],
                        "current_revealed": cur.get("revealed"),
                        "current_sha256": str(cur.get("actual_sha256"))[:12],
                    },
                    "options": _opts(rep["month"], "报告与现行封存件结论相反"),
                })

        # 3) 绑定状态：无哈希/绑到归档版
        if rep["match_status"] in ("STALE", "UNBOUND", "MISMATCH", "AMBIGUOUS"):
            state["differences"].append({
                "code": f"REPORT_BINDING_{rep['match_status']}", "month": rep["month"],
                "report": rep["name"],
                "summary": f"{rep['name']} 绑定状态 {rep['match_status']}：{rep['match_detail']}",
                "options": _opts(rep["month"], "报告无法自证绑的是现行产物"),
            })

    # 现行件未揭封但已有公开判决 → 单独一条口径差异
    for cur in current:
        if cur.get("revealed") is False and cur.get("month"):
            published = [r for r in state["reports"]
                         if r["role"] == "verdict_report" and r["month"] == cur["month"]]
            if published:
                state["differences"].append({
                    "code": "PUBLISHED_WHILE_UNREVEALED", "month": cur["month"],
                    "summary": (f"{cur['month']} 现行封存件 revealed=false，但仓库里已有公开判决报告："
                                + "、".join(r["name"] for r in published)),
                    "options": [],
                })

    state["status"] = "DIVERGENT" if (state["problems"] or state["differences"]) else "CONSISTENT"
    if month and not state["differences"] \
            and not any(v.get("month") == month for v in vstate["versions"]) \
            and not any(r.get("month") == month for r in state["reports"]):
        state["status"] = "NO_DATA"
    return state


# ── 输出 ─────────────────────────────────────────────────────────────────


def render(state: dict[str, Any]) -> str:
    lines = [f"holdout 报告-封存件一致性核对｜{state['status']}｜{state['checked_at']}"]
    manifest = state.get("manifest")
    if not manifest:
        return lines[0] + "\n" + "\n".join(f"  · {p}" for p in state["problems"])
    lines.append(f"manifest：{manifest['entries']} 现行 + {manifest['archived']} 归档"
                 f"（updated_at {manifest['updated_at']}）")
    if state["status"] == "NO_DATA":
        lines.append(f"该月（{state.get('month_filter')}）在 manifest 与 reports 里都没有产物/判决报告，无核对对象")
    for v in state["versions"]:
        ok = v["exists"] and v["hash_ok"]
        lines.append(
            f"  {'✓' if ok else '✗'} {v['label']} {v['kind']}｜{v['rel_path']}｜"
            f"{v['actual_size']} B｜{str(v['actual_sha256'] or '')[:12]}…｜"
            f"verdict={v['verdict'] or '?'}｜因子 {v['factor_count']}｜"
            f"sealed_at {v['sealed_at']}｜revealed={v.get('revealed')}")
        if v["kind"] == "archived":
            lines.append(f"      归档：archived_at {v.get('archived_at')}｜reason 「{v.get('reason')}」")
    lines.append("报告：")
    if not state["reports"]:
        lines.append("  · 没找到 reports/holdout_*.md")
    for r in state["reports"]:
        if r["role"] != "verdict_report":
            lines.append(f"  – {r['name']}｜非判决文档（无「结论：通过/不通过」行），跳过")
            continue
        lines.append(f"  · {r['name']}｜结论 {VERDICT_LABEL.get(r['verdict'], '?')}"
                     f"｜作废={r['voided']}｜因子 {r.get('declared_factor_count')}"
                     f"｜揭封时间 {r.get('declared_time_raw')}"
                     f"｜绑定 {r['match_status']}（{r['match_detail']}）")
    if state["problems"]:
        lines.append("清单问题：")
        lines += [f"  · {p}" for p in state["problems"]]
    if not state["differences"]:
        lines.append("差异：无（报告结论与封存件结论一致，哈希/归档链无缺口）")
        return "\n".join(lines)
    lines.append(f"差异清单（{len(state['differences'])} 条）：")
    for i, d in enumerate(state["differences"], 1):
        lines.append(f"  {i}. [{d['code']}] {d['summary']}")
        for opt in d.get("options") or []:
            lines.append(f"     {opt['label']}. {opt['action']}：{opt['detail']}")
    lines.append("处置只列选项，本脚本不写报告、不改封存件、不揭封。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="holdout 报告-封存件结论一致性核对（只读）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--month", default=None, help="只核对 YYYY-MM 这一月")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    state = check(args.root, args.month)
    print(json.dumps(state, ensure_ascii=False, indent=2) if args.json else render(state))
    if state["status"] == "CANNOT_RUN":
        return EXIT_CANNOT_RUN
    return EXIT_OK if state["status"] == "CONSISTENT" else EXIT_DIVERGENT


if __name__ == "__main__":
    raise SystemExit(main())
