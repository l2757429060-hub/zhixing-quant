"""q-395 当日归档兜底段单测：核对/生成/复核五态 + bat 段序守门。

全部合成夹具，不读生产台账、不跑 daily_pipeline；唯一读的真文件是
``scripts/forward_ledger_daily_run.bat``（段序守门对象）。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_archive_ensure as ensure_mod  # noqa: E402

DAY = "2026-12-07"
EXPECTED = date(2026, 12, 7)


def _payload(signal_date: str = DAY, pit: bool = True, consensus: int = 3) -> dict:
    return {
        "timestamp": f"{signal_date}_220000_000001",
        "evaluation_metadata": {"signal_date": signal_date, "point_in_time_complete": pit},
        "stats": {"guards_skipped": False},
        "consensus": [{"code": f"00000{i}"} for i in range(consensus)],
    }


def _archive(root: Path, name: str, payload: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "selection.json").write_text(
        json.dumps(_payload() if payload is None else payload, ensure_ascii=False), encoding="utf-8"
    )
    return d


def _explode(*_args, **_kwargs):
    raise AssertionError("不该调用生成命令")


def _runner_writing(root: Path, *, rc: int = 0, timeout: bool = False, write: bool = True):
    def _run(cmd, cwd, timeout_s):
        if write:
            _archive(root, f"{DAY}_223000_000002")
        return {"cmd": cmd, "rc": rc, "timeout": timeout, "error": "", "seconds": 1.0, "output_tail": ""}

    return _run


# ---------------------------------------------------------------- 五态
def test_present_skips_generation(tmp_path):
    _archive(tmp_path, f"{DAY}_204049_064526")
    result = ensure_mod.ensure(tmp_path, EXPECTED, generate=True, runner=_explode)
    assert result["state"] == "PRESENT"
    assert result["rc"] == 0
    assert result["generated"] is False
    assert "GENERATED" not in ensure_mod.render(result)


def test_missing_without_generate_keeps_missing(tmp_path):
    result = ensure_mod.ensure(tmp_path, EXPECTED, generate=False, runner=_explode)
    assert result["state"] == "MISSING"
    assert result["rc"] == 2
    assert result["generate_cmd"] == ensure_mod.DEFAULT_GENERATE_CMD
    assert ensure_mod.DEFAULT_GENERATE_CMD in result["remediation"]


def test_generate_then_pass(tmp_path):
    result = ensure_mod.ensure(
        tmp_path, EXPECTED, generate=True, runner=_runner_writing(tmp_path)
    )
    assert result["state"] == "GENERATED"
    assert result["rc"] == 0
    assert result["gen"]["rc"] == 0
    assert (result["after"] or {}).get("status") == "PASS"


def test_generate_noop_is_still_missing(tmp_path):
    # rc=0 但什么都没写：daily_pipeline 在非交易日/未到点会这样静默跳过，必须判红
    result = ensure_mod.ensure(
        tmp_path, EXPECTED, generate=True, runner=_runner_writing(tmp_path, write=False)
    )
    assert result["state"] == "STILL_MISSING"
    assert result["rc"] == 2
    assert "archive_not_found" in ensure_mod.render(result)


def test_generate_nonzero_rc_is_generate_failed(tmp_path):
    result = ensure_mod.ensure(
        tmp_path, EXPECTED, generate=True, runner=_runner_writing(tmp_path, rc=1, write=False)
    )
    assert result["state"] == "GENERATE_FAILED"
    assert result["rc"] == 3


def test_generate_timeout_is_generate_failed(tmp_path):
    result = ensure_mod.ensure(
        tmp_path, EXPECTED, generate=True,
        runner=_runner_writing(tmp_path, rc=None, timeout=True, write=False),
    )
    assert result["state"] == "GENERATE_FAILED"
    assert result["rc"] == 3
    assert any("超时" in n for n in result["notes"])


def test_bad_fields_without_generate_is_bad(tmp_path):
    _archive(tmp_path, f"{DAY}_204049_064526", _payload(signal_date="2026-12-04"))
    result = ensure_mod.ensure(tmp_path, EXPECTED, generate=False, runner=_explode)
    assert result["state"] == "BAD"
    assert result["rc"] == 1


def test_render_verbose_shows_remediation(tmp_path):
    result = ensure_mod.ensure(tmp_path, EXPECTED, generate=False, runner=_explode)
    text = ensure_mod.render(result, verbose=True)
    assert "补救" in text and "daily_pipeline" in text


# ---------------------------------------------------------------- bat 段序
def _bat_lines() -> list[str]:
    return (ROOT / "scripts" / "forward_ledger_daily_run.bat").read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()


def test_bat_ensure_step_comes_before_record():
    lines = _bat_lines()
    ensure_idx = next(i for i, line in enumerate(lines) if "forward_archive_ensure.py" in line)
    record_idx = next(
        i for i, line in enumerate(lines)
        if "forward_ledger_daily.py" in line and " record " in f" {line} "
    )
    assert ensure_idx < record_idx, "生成归档段必须在 record 之前"
    ensure_line = lines[ensure_idx]
    assert "--generate" in ensure_line
    assert "daily_pipeline" in ensure_line, "要让 q-567 的链路面把这段认成生成归档段"
    assert not ensure_line.lstrip().lower().startswith(("rem ", "::", "echo ", "set ")), \
        "必须是真命令行，不是注释/echo"


def test_bat_record_segment_still_single_and_after_preflight():
    lines = _bat_lines()
    record_lines = [
        line for line in lines
        if "forward_ledger_daily.py" in line and " record " in f" {line} "
    ]
    assert len(record_lines) == 1, "record 段只能有一条（重复会双写）"
    preflight_idx = next(i for i, line in enumerate(lines) if "forward_preflight.py" in line)
    ensure_idx = next(i for i, line in enumerate(lines) if "forward_archive_ensure.py" in line)
    assert preflight_idx < ensure_idx, "前置体检先跑；体检不过时归档兜底段仍可留证据"


def test_prep_chain_face_accepts_the_new_segment():
    """q-567 的链路面判定必须认这段（否则到点前体检永远 WARN）。"""
    import forward_archive_prep as prep

    chain = prep.check_chain_face(ROOT / "scripts" / "forward_ledger_daily_run.bat")
    assert chain["status"] == "ok", chain["detail"]
    assert chain["archive_segments"], chain


def test_cli_returns_missing_rc_with_fixture_dir(tmp_path, capsys):
    rc = ensure_mod.main(["--selections-dir", str(tmp_path), "--as-of", DAY])
    out = capsys.readouterr().out
    assert rc == 2
    assert "MISSING" in out


def test_default_generate_cmd_is_daily_pipeline():
    assert ensure_mod.DEFAULT_GENERATE_CMD == "cmd /c daily_pipeline.bat"
    assert ensure_mod.DEFAULT_TIMEOUT <= 720, "留出 scheduled task 20 分钟硬顶内的落盘时间"
