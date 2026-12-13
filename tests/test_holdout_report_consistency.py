"""tests/test_holdout_report_consistency.py — q-522 报告-封存件一致性核对单测

覆盖核心三向：一致 / 相反 / 归档缺失，外加哈希篡改、无法判定绑定、
非判决文档不误判、manifest 缺失。全部在 tmp_path 造夹具，不碰真 sealed 目录。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "holdout_report_consistency.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("holdout_report_consistency", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


hrc = _load_module()


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _write_json(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    path.write_bytes(body)
    return {"sha256": _sha(body), "size_bytes": len(body)}


def _result(month: str, verdict: str, n_factors: int, sealed_at: str,
            death_cause: str = "") -> dict:
    if verdict == "pass":
        metrics = {"panel": {}, "aggregate": {},
                   "factors": [{"id": f"f{i}", "verdict": "pass"} for i in range(n_factors)]}
        meta = {"evaluated_at": sealed_at, "interval": {"start": "2020-01-01", "end": "2020-12-31"}}
    else:
        metrics = {"n_total": n_factors, "n_pass": n_factors // 3,
                   "n_fail": n_factors - n_factors // 3, "causes": {}}
        meta = {}
    return {"month": month, "verdict": verdict, "death_cause": death_cause,
            "metrics": metrics, "meta": meta}


def _report(month: str, verdict_zh: str, *, sealed_at: str | None = None,
            factors: int | None = None, sha256: str | None = None,
            size_bytes: int | None = None, voided: bool = False,
            death_cause: str = "") -> str:
    lines = [f"# Holdout 揭封报告 {month}", ""]
    if voided:
        lines += ["> **作废**：本报告对应已被替换的占位产物。", ""]
    if sealed_at:
        lines.append(f"- 揭封时间：{sealed_at}")
    lines.append(f"- 结论：{verdict_zh}")
    if death_cause:
        lines.append(f"- 死因：{death_cause}")
    if factors is not None:
        lines.append(f"- 因子数：{factors} 个 promoted 因子")
    if sha256 is not None:
        lines.append(f"- artifact_sha256: `{sha256}`")
    if size_bytes is not None:
        lines.append(f"- size_bytes: `{size_bytes}`")
    return "\n".join(lines) + "\n"


def _build_repo(tmp_path: Path, *, current_verdict="pass", current_factors=26,
                current_sealed_at="2026-12-05T23:53:30+08:00",
                archived: dict | None = None, current_revealed=False,
                report_text: str | None = None, month="2026-12") -> Path:
    """造一个最小 sealed 仓库：现行 1 件 +（可选）归档 1 件 + 1 份报告。"""
    sealed = tmp_path / "data" / "holdout" / "sealed"
    sealed.mkdir(parents=True, exist_ok=True)

    current_meta = _write_json(
        sealed / f"result_{month}.json",
        _result(month, current_verdict, current_factors, current_sealed_at,
                death_cause="" if current_verdict == "pass" else "OOS 复核不通过"),
    )
    entries = [{
        "artifact": f"result_{month}.json", "kind": "result",
        "sha256": current_meta["sha256"], "size_bytes": current_meta["size_bytes"],
        "sealed_at": current_sealed_at, "revealed": current_revealed,
        "note": "夹具现行件",
    }]
    archived_entries = []
    if archived:
        rel = archived.get("rel", f"archive/{month}-00/result_{month}.json")
        path = sealed / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if archived.get("write", True):
            meta = _write_json(path, _result(month, archived.get("verdict", "fail"),
                                             archived.get("factors", 8),
                                             archived.get("sealed_at", "2026-12-05T20:28:11+08:00"),
                                             death_cause="占位版不通过"))
        else:
            meta = {"sha256": archived.get("sha256", "0" * 64),
                    "size_bytes": archived.get("size_bytes", 547)}
        archived_entries.append({
            "artifact": f"result_{month}.json", "sha256": meta["sha256"],
            "size_bytes": meta["size_bytes"],
            "sealed_at": archived.get("sealed_at", "2026-12-05T20:28:11+08:00"),
            "archived_at": archived.get("archived_at", "2026-12-05T23:53:30+08:00"),
            "reason": archived.get("reason", "以真实 OOS 结果替换占位基线"),
            "archived_path": rel,
        })

    manifest = {"version": 1,
                "interval": {"start": "2020-01-01", "end": "2020-12-31"},
                "created_at": "2026-12-05T19:45:37+08:00",
                "updated_at": current_sealed_at,
                "entries": entries, "archived_entries": archived_entries}
    _write_json(sealed / "manifest.json", manifest)

    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    if report_text is not None:
        (reports / f"holdout_{month}.md").write_text(report_text, encoding="utf-8")
    return tmp_path


def _codes(state) -> list[str]:
    return [d["code"] for d in state["differences"]]


# ── 1. 一致 ───────────────────────────────────────────────────────────────


def test_consistent_report_is_clean(tmp_path):
    repo = _build_repo(tmp_path, current_revealed=True)
    sha = json.loads((tmp_path / "data/holdout/sealed/manifest.json").read_text("utf-8"))[
        "entries"][0]["sha256"]
    text = _report("2026-12", "通过", sealed_at="2026-12-05T23:53:30+08:00",
                   factors=26, sha256=sha)
    (repo / "reports" / "holdout_2026-12.md").write_text(text, encoding="utf-8")
    state = hrc.check(repo)
    assert state["status"] == "CONSISTENT"
    assert state["differences"] == []
    assert hrc.main(["--root", str(repo)]) == hrc.EXIT_OK


# ── 2. 相反（真实仓库形态：报告 fail vs 现行 pass，旧件已归档） ─────────────


def test_opposite_report_is_flagged_with_options(tmp_path):
    repo = _build_repo(tmp_path, archived={"verdict": "fail", "factors": 24})
    text = _report("2026-12", "不通过", sealed_at="2026-12-05T20:28:11+08:00",
                   factors=24, voided=True, death_cause="24 个 promoted 因子仅 8 个通过")
    (repo / "reports" / "holdout_2026-12.md").write_text(text, encoding="utf-8")
    state = hrc.check(repo)
    assert state["status"] == "DIVERGENT"
    codes = _codes(state)
    assert "REPORT_VS_CURRENT" in codes
    diff = next(d for d in state["differences"] if d["code"] == "REPORT_VS_CURRENT")
    assert diff["evidence"]["report_verdict"] == "fail"
    assert diff["evidence"]["current_verdict"] == "pass"
    assert [o["label"] for o in diff["options"]] == ["A", "B"]
    # 报告绑的是归档版（按揭封时间），不是现行产物
    rep = next(r for r in state["reports"] if r["name"] == "holdout_2026-12.md")
    assert rep["match_status"] == "STALE"
    assert rep["bound_version_kind"] == "archived"
    # 报告结论与它绑的那版一致，所以不该报 REPORT_VS_BOUND
    assert "REPORT_VS_BOUND" not in codes
    assert hrc.main(["--root", str(repo)]) == hrc.EXIT_DIVERGENT
    assert "PUBLISHED_WHILE_UNREVEALED" in codes


# ── 3. 归档缺失 ───────────────────────────────────────────────────────────


def test_archive_missing_is_flagged(tmp_path):
    repo = _build_repo(tmp_path, archived={"write": False})
    state = hrc.check(repo)
    assert state["status"] == "DIVERGENT"
    assert "ARCHIVE_MISSING" in _codes(state)
    assert any("归档副本缺失" in d["summary"] or "产物缺失" in d["summary"]
               for d in state["differences"])


# ── 4. manifest 缺失 → CANNOT_RUN ─────────────────────────────────────────


def test_missing_manifest_cannot_run(tmp_path):
    state = hrc.check(tmp_path)
    assert state["status"] == "CANNOT_RUN"
    assert hrc.main(["--root", str(tmp_path)]) == hrc.EXIT_CANNOT_RUN


# ── 5. 哈希篡改 ───────────────────────────────────────────────────────────


def test_tampered_artifact_is_flagged(tmp_path):
    repo = _build_repo(tmp_path)
    target = tmp_path / "data/holdout/sealed/result_2026-12.json"
    payload = json.loads(target.read_text("utf-8"))
    payload["extra_note"] = "被改过"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    state = hrc.check(repo)
    assert "HASH_MISMATCH" in _codes(state)
    assert state["status"] == "DIVERGENT"


# ── 6. 无法判定绑定 ───────────────────────────────────────────────────────


def test_unbound_report_is_flagged(tmp_path):
    repo = _build_repo(tmp_path)
    # 无哈希、揭封时间对不上、因子数也与现有版本都不同
    text = _report("2026-12", "不通过", sealed_at="2026-01-01T00:00:00+08:00", factors=99)
    (repo / "reports" / "holdout_2026-12.md").write_text(text, encoding="utf-8")
    state = hrc.check(repo)
    codes = _codes(state)
    assert "REPORT_VS_CURRENT" in codes
    assert "REPORT_BINDING_UNBOUND" in codes
    rep = next(r for r in state["reports"] if r["name"] == "holdout_2026-12.md")
    assert rep["bound_version"] is None


# ── 7. 非判决文档不被误判 ─────────────────────────────────────────────────


def test_analysis_doc_with_pass_word_is_ignored(tmp_path):
    repo = _build_repo(tmp_path)
    (repo / "reports" / "holdout_seal_check.md").write_text(
        "# 密封清单核对\n\n**结论：清单 PASS，临时副本复跑只读 PASS。**\n", encoding="utf-8")
    state = hrc.check(repo)
    doc = next(r for r in state["reports"] if r["name"] == "holdout_seal_check.md")
    assert doc["role"] == "analysis_doc"
    assert doc["verdict"] is None
    assert state["differences"] == []


# ── 8. 报告字节数不符 ─────────────────────────────────────────────────────


def test_report_size_mismatch_is_flagged(tmp_path):
    repo = _build_repo(tmp_path)
    sha = json.loads((tmp_path / "data/holdout/sealed/manifest.json").read_text("utf-8"))[
        "entries"][0]["sha256"]
    text = _report("2026-12", "通过", sealed_at="2026-12-05T23:53:30+08:00",
                   factors=26, sha256=sha, size_bytes=999)
    (repo / "reports" / "holdout_2026-12.md").write_text(text, encoding="utf-8")
    state = hrc.check(repo)
    assert "REPORT_SIZE_MISMATCH" in _codes(state)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
