"""tests/test_holdout_seal_check.py — q-499 / b-390：holdout 密封清单核对

守四件事：

1. 一致样本 PASS：现行条目 + 归档副本的 sha256 与字节数都与 manifest 对得上；
2. 篡改一个字节 → FAIL，且问题只指向被篡改的那一件（不连坐另一件）；
3. **归档条目的 size_bytes** 单独错也判 FAIL——这是 ``ops/holdout_guard.verify_sealed``
   只核归档哈希、不核字节数留下的盲区；
4. CLI 的退出码语义（PASS=0 / FAIL=1 / CANNOT_RUN=2），以及 ``--no-replay`` 不跑子进程。

真实 sealed 目录的只读复跑只用一条测试守（``test_replay_real_sealed_is_read_only``）：
跑的是 ``ops/holdout_guard.py`` 的临时副本分支，并比对原目录跑前跑后的内容指纹。
解释器没有 pandas 时 skip——那是 guard 的依赖，不是本脚本的。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "holdout_seal_check_under_test", ROOT / "scripts" / "holdout_seal_check.py")
hsc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hsc)

MONTH = "2026-12"
SEALED_AT = "2026-12-05T23:53:30+08:00"
CURRENT_BODY = b'{"month": "2026-12", "verdict": "fail"}\n'
ARCHIVED_BODY = b'{"month": "2026-12", "n_total": 24}\n'
ARCHIVED_REL = f"archive/2026-12-05T202811-0800/result_{MONTH}.json"


def _build(base: Path, archived_size: int | None = None) -> Path:
    """造一套结构完整的最小 sealed 目录（不含任何真实分数/结论）。"""
    sealed = base / "data" / "holdout" / "sealed"
    panel = base / "data" / "holdout" / "panel"
    sealed.mkdir(parents=True)
    panel.mkdir(parents=True)
    (panel / "interval.json").write_text(json.dumps({
        "start": "2020-01-01", "end": "2020-12-31", "panel_file": "panel_2020.csv",
        "stocks": 300, "rows": 3,
    }), encoding="utf-8")
    (panel / "panel_2020.csv").write_text("date,code\n2020-01-02,000001\n", encoding="utf-8")

    (sealed / f"result_{MONTH}.json").write_bytes(CURRENT_BODY)
    arch = sealed / ARCHIVED_REL
    arch.parent.mkdir(parents=True)
    arch.write_bytes(ARCHIVED_BODY)

    manifest = {
        "version": 1,
        "interval": {"start": "2020-01-01", "end": "2020-12-31"},
        "created_at": SEALED_AT,
        "updated_at": SEALED_AT,
        "entries": [{
            "artifact": f"result_{MONTH}.json", "kind": "result",
            "sha256": hsc.sha256_bytes(CURRENT_BODY), "size_bytes": len(CURRENT_BODY),
            "sealed_at": SEALED_AT, "note": "夹具", "source": "fixture", "revealed": False,
        }],
        "archived_entries": [{
            "artifact": f"result_{MONTH}.json",
            "sha256": hsc.sha256_bytes(ARCHIVED_BODY),
            "size_bytes": len(ARCHIVED_BODY) if archived_size is None else archived_size,
            "sealed_at": "2026-12-05T20:28:11+08:00",
            "archived_at": SEALED_AT, "reason": "夹具归档", "archived_path": ARCHIVED_REL,
        }],
    }
    (sealed / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return sealed


def test_clean_manifest_passes(tmp_path: Path):
    _build(tmp_path)
    state = hsc.check_seal(tmp_path)
    assert state["status"] == "PASS", state["problems"]
    assert state["manifest"]["entries"] == 1 and state["manifest"]["archived"] == 1
    assert state["orphans"] == []
    assert state["month"] == MONTH


def test_tampered_artifact_fails_only_on_that_entry(tmp_path: Path):
    sealed = _build(tmp_path)
    target = sealed / f"result_{MONTH}.json"
    target.write_bytes(CURRENT_BODY.replace(b"fail", b"pass"))

    state = hsc.check_seal(tmp_path)
    assert state["status"] == "FAIL"
    assert any("哈希不一致" in p and f"result_{MONTH}.json" in p for p in state["problems"])
    # 归档副本没被动过，不应连坐
    assert not any("归档哈希不一致" in p for p in state["problems"])
    entries = [r for r in state["entries"]]
    assert entries[0]["status"] == "FAIL"
    assert state["archived"][0]["status"] == "PASS"


def test_archived_size_mismatch_is_caught(tmp_path: Path):
    # 哈希对、只有 archived 的 size_bytes 登记错 → guard.verify_sealed 放行，本脚本必须拦
    _build(tmp_path, archived_size=len(ARCHIVED_BODY) + 1)
    state = hsc.check_seal(tmp_path)
    assert state["status"] == "FAIL"
    assert any("归档字节数不一致" in p for p in state["problems"])


def test_orphan_file_fails(tmp_path: Path):
    sealed = _build(tmp_path)
    (sealed / "stray_2026-12.json").write_bytes(b"{}")
    state = hsc.check_seal(tmp_path)
    assert state["status"] == "FAIL"
    assert "stray_2026-12.json" in state["orphans"]


def test_interval_mismatch_fails(tmp_path: Path):
    _build(tmp_path)
    panel_meta = tmp_path / "data" / "holdout" / "panel" / "interval.json"
    meta = json.loads(panel_meta.read_text(encoding="utf-8"))
    meta["start"] = "2021-01-01"
    panel_meta.write_text(json.dumps(meta), encoding="utf-8")
    state = hsc.check_seal(tmp_path)
    assert state["status"] == "FAIL"
    assert any("区间 start 不一致" in p for p in state["problems"])


def test_cli_exit_codes(tmp_path: Path, capsys):
    _build(tmp_path)
    assert hsc.main(["--root", str(tmp_path), "--no-replay", "--json"]) == hsc.EXIT_PASS
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASS"

    sealed = tmp_path / "data" / "holdout" / "sealed"
    (sealed / f"result_{MONTH}.json").write_bytes(b'{"tampered": true}\n')
    assert hsc.main(["--root", str(tmp_path), "--no-replay", "--json"]) == hsc.EXIT_FAIL

    empty = tmp_path / "empty"
    empty.mkdir()
    assert hsc.main(["--root", str(empty), "--no-replay"]) == hsc.EXIT_CANNOT_RUN


@pytest.mark.skipif(not (ROOT / "data" / "holdout" / "sealed" / "manifest.json").exists(),
                    reason="仓库里没有真实 sealed 清单")
def test_replay_real_sealed_is_read_only():
    """真 sealed 目录：临时副本复跑 guard + 原目录内容指纹不变。"""
    exe = hsc.pick_python(ROOT)
    probe = hsc._run([exe, "-c", "import pandas"], ROOT, timeout=90)
    if probe[0] != 0:
        pytest.skip("当前解释器没有 pandas，guard 不可复跑")
    sealed = ROOT / "data" / "holdout" / "sealed"
    before = hsc.dir_fingerprint(sealed)
    state = hsc.check_seal(ROOT)
    replay = hsc.replay_guard(ROOT, state.get("month"), state["status"] == "PASS",
                              len(state["entries"]), python_exe=exe)
    assert replay["status"] == "PASS", replay["steps"]
    invariant = [s for s in replay["steps"] if s["name"] == "原文件不变"]
    assert invariant and invariant[0]["status"] == "PASS"
    assert hsc.dir_fingerprint(sealed) == before


# ── q-637 / b-521：体检器（结果清单/读取隔离/目录分离） ─────────────────────


def _check(audit: dict, name: str) -> dict:
    return next(c for c in audit["checks"] if c["name"] == name)


def test_audit_clean_passes(tmp_path: Path):
    _build(tmp_path)
    audit = hsc.audit_health(tmp_path)
    assert audit["status"] == "PASS", audit["problems"]
    assert [r["artifact"] for r in audit["registry"]] == [f"result_{MONTH}.json"]
    assert audit["registry"][0]["status"] == "PASS"
    assert {c["status"] for c in audit["checks"]} == {"PASS"}
    assert audit["problems"] == []


def test_audit_hash_drift_is_red(tmp_path: Path):
    """坏样本 1：结果文件被改一个字节（哈希漂移）→ 体检器判红，且只指这一条。"""
    sealed = _build(tmp_path)
    (sealed / f"result_{MONTH}.json").write_bytes(CURRENT_BODY + b" ")
    audit = hsc.audit_health(tmp_path)
    assert audit["status"] == "FAIL"
    entry = _check(audit, "结果清单与哈希绑定")
    assert entry["status"] == "FAIL"
    assert f"result_{MONTH}.json" in entry["detail"]
    # 归档件没动，不应被哈希漂移连坐
    assert _check(audit, "训练侧读取隔离")["status"] == "PASS"
    assert _check(audit, "数据与结果目录分离")["status"] == "PASS"


def test_audit_production_reader_is_red(tmp_path: Path):
    """坏样本 2：生产代码直接读结果文件（目录与文件名拆开写，绕开 data/holdout 关键字）→ 判红。"""
    _build(tmp_path)
    probe = tmp_path / "strategy" / "leak_probe.py"
    probe.parent.mkdir(parents=True)
    probe.write_text(
        "from pathlib import Path\n"
        f"RESULT = Path('data/holdout/sealed/result_{MONTH}.json')\n"
        "def load():\n"
        "    return RESULT.read_bytes()\n",
        encoding="utf-8")
    audit = hsc.audit_health(tmp_path)
    assert audit["status"] == "FAIL"
    reader = _check(audit, "训练侧读取隔离")
    assert reader["status"] == "FAIL"
    assert reader["items"][0]["file"] == "strategy/leak_probe.py"
    # 哈希没被动过：红的只能是读取路径这一条
    assert _check(audit, "结果清单与哈希绑定")["status"] == "PASS"


def test_audit_dir_separation_is_red(tmp_path: Path):
    """面板 CSV 混进结果目录 → 目录分离断言判红（哈希仍一致，红的是分离这一条）。"""
    sealed = _build(tmp_path)
    (sealed / "panel_2020.csv").write_text("date,code\n", encoding="utf-8")
    audit = hsc.audit_health(tmp_path)
    assert audit["status"] == "FAIL"
    sep = _check(audit, "数据与结果目录分离")
    assert sep["status"] == "FAIL"
    assert "面板 CSV" in sep["detail"]
    assert _check(audit, "结果清单与哈希绑定")["status"] == "PASS"


def test_audit_cli_exit_codes(tmp_path: Path, capsys):
    _build(tmp_path)
    assert hsc.main(["--root", str(tmp_path), "--audit", "--json"]) == hsc.EXIT_PASS
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "audit" and payload["status"] == "PASS"

    sealed = tmp_path / "data" / "holdout" / "sealed"
    (sealed / f"result_{MONTH}.json").write_bytes(b'{"tampered": true}\n')
    assert hsc.main(["--root", str(tmp_path), "--audit", "--json"]) == hsc.EXIT_FAIL

    empty = tmp_path / "empty_audit"
    empty.mkdir()
    assert hsc.main(["--root", str(empty), "--audit"]) == hsc.EXIT_CANNOT_RUN
