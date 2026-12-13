"""q-818 测试时钟脆性巡检器的单测。

守住三件事：
1. 三类样本（已冻结/未冻结/无关）里**只有未冻结的**被点名；
2. 公共夹具（conftest 里 autouse 冻时钟）也算冻住，覆盖整目录；
3. 扫描器自己不读真实时钟——模块里没有 date/datetime/time 绑定，源码里也没有
   `today()` / `now()` 这类取当前时刻的调用，所以任意日期跑结果一致。

另外钉一条真实基线：仓库当前 0 offender（q-809 修好之后）。
"""
from __future__ import annotations

import io
import tokenize
from pathlib import Path

import pytest

import scripts.clock_drift_scan as cds

ARGS_HELPER = '''
import argparse
from pathlib import Path


def _args(tmp_path: Path, date: str = "2026-12-07", backfill: str = "0"):
    return argparse.Namespace(date=date, backfill=backfill, data_dir=str(tmp_path),
                              horizons=None, include_backfill=False)
'''

FROZEN_FILE = ARGS_HELPER + '''
from scripts.forward_ledger_daily import cmd_record


def _freeze(monkeypatch):
    import utils.trading_calendar as tc
    monkeypatch.setattr(tc, "shanghai_now", lambda: None)


def test_auto_backfill_today_empty_is_blocked(tmp_path, monkeypatch):
    _freeze(monkeypatch)
    assert cmd_record(_args(tmp_path, backfill="auto")) == 3
'''

UNFROZEN_FILE = ARGS_HELPER + '''
from scripts.forward_ledger_daily import cmd_record


def test_auto_backfill_without_frozen_clock(tmp_path):
    assert cmd_record(_args(tmp_path, backfill="auto")) == 3
'''

UNRELATED_FILE = '''
def test_plain_arithmetic():
    assert 1 + 1 == 2
'''

CONF_FREEZE = '''
import pytest


@pytest.fixture(autouse=True)
def _frozen_gate_clock(monkeypatch):
    import utils.trading_calendar as tc
    monkeypatch.setattr(tc, "shanghai_now", lambda: None)
'''


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _offender_files(result: dict) -> list[str]:
    return [x["file"] for x in result["offenders"]]


def test_only_unfrozen_file_is_flagged(tmp_path: Path):
    _write(tmp_path, "tests/test_frozen_auto.py", FROZEN_FILE)
    _write(tmp_path, "tests/test_unfrozen_auto.py", UNFROZEN_FILE)
    _write(tmp_path, "tests/test_unrelated.py", UNRELATED_FILE)

    result = cds.scan(tmp_path, ("tests",))

    assert _offender_files(result) == ["tests/test_unfrozen_auto.py"]
    assert result["counts"][cds.RULE_RECORD_AUTO] == 1
    assert result["files"] == 3
    assert result["errors"] == []
    # 已冻结文件被记账，才好证明「不是没扫到」
    assert [x["file"] for x in result["frozen_files"]] == ["tests/test_frozen_auto.py"]


def test_attribute_call_and_helper_kw_are_flagged(tmp_path: Path):
    """`daily.cmd_record(...)` 与经本地 `_args(backfill="auto")` 传入都要抓。"""
    _write(tmp_path, "tests/test_attr_auto.py", '''
import scripts.forward_ledger_daily as daily
''' + ARGS_HELPER + '''
def test_attr(tmp_path):
    assert daily.cmd_record(_args(tmp_path, "2026-12-07", "auto")) == 3
''')
    _write(tmp_path, "tests/test_positional_auto.py", ARGS_HELPER + '''
from scripts.forward_ledger_daily import cmd_record


def test_positional(tmp_path):
    import argparse
    args = argparse.Namespace(date="2026-12-07", backfill="auto", data_dir=str(tmp_path),
                              horizons=None, include_backfill=False)
    assert cmd_record(args) == 3
''')

    result = cds.scan(tmp_path, ("tests",))

    # 只有显式 backfill 关键字/助手实参里的 "auto" 命中；裸 Namespace 变量不算（静态不可知）
    assert _offender_files(result) == ["tests/test_attr_auto.py"]
    assert result["counts"][cds.RULE_RECORD_AUTO] == 1


def test_today_iso_and_resolve_backfill_are_flagged(tmp_path: Path):
    _write(tmp_path, "tests/test_clock_readers.py", '''
from scripts.forward_ledger_daily import _today_iso
from pipeline.forward_ledger import _resolve_backfill


def test_reads_today():
    assert _today_iso() == "2026-12-07"


def test_resolves():
    assert _resolve_backfill("2026-12-07", None) == 0
''')

    result = cds.scan(tmp_path, ("tests",))

    assert _offender_files(result) == ["tests/test_clock_readers.py", "tests/test_clock_readers.py"]
    assert result["counts"][cds.RULE_TODAY_ISO] == 1
    assert result["counts"][cds.RULE_RESOLVE_BACKFILL] == 1


def test_autouse_conftest_freeze_covers_subdir(tmp_path: Path):
    _write(tmp_path, "tests/conftest.py", CONF_FREEZE)
    _write(tmp_path, "tests/sub/test_unfrozen_but_covered.py", UNFROZEN_FILE)

    result = cds.scan(tmp_path, ("tests",))

    assert result["offenders"] == []
    assert result["frozen_files"], "公共夹具冻住必须写进 frozen_files，而不是静默放过"
    assert any("conftest.py" in by for by in result["frozen_files"][0]["by"])


def test_shanghai_now_with_literal_expectation_is_flagged(tmp_path: Path):
    """拿真实时钟跟写死的日期比：正是会跨零点翻红的那种。"""
    _write(tmp_path, "tests/test_live_clock_literal.py", '''
from utils.trading_calendar import shanghai_now


def test_today_is_the_seventh():
    assert shanghai_now().date().isoformat() == "2026-12-07"
''')

    result = cds.scan(tmp_path, ("tests",))

    assert len(result["offenders"]) == 1
    assert result["offenders"][0]["rule"] == cds.RULE_SHANGHAI_LITERAL


def test_self_compare_clock_probe_is_exempt_not_offender(tmp_path: Path):
    """`parse_as_of(None) == gate.shanghai_now().date()` 是接线探针，只进 exempt。"""
    _write(tmp_path, "tests/test_clock_probe.py", '''
import scripts.forward_archive_presence_gate as gate


def test_default_as_of_uses_shanghai_clock():
    assert gate.shanghai_now is not None
    assert gate.parse_as_of(None) == gate.shanghai_now().date()
''')

    result = cds.scan(tmp_path, ("tests",))

    assert result["offenders"] == []
    assert len(result["exempts"]) == 1, "SHANGHAI_NOW 的探针必须留痕，不能悄悄丢"
    assert "exempt" in result["exempts"][0]["detail"]


def _code_name_tokens(path: Path) -> set[str]:
    """去掉字符串/注释后的 NAME token：证明源码里没有取当前时刻的调用名。"""
    names: set[str] = set()
    with path.open("rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.NAME:
                names.add(tok.string)
    return names


def test_scanner_does_not_read_wall_clock(tmp_path: Path):
    """扫描器自身不读真实时钟：无时钟模块绑定、源码无 today()/now() 调用名。

    这是「任意日期结果一致」的结构性保证——不是把时钟 mock 掉再看，而是根本没有读钟的路径。
    """
    assert not any(hasattr(cds, name) for name in ("date", "datetime", "time", "shanghai_now"))
    toks = _code_name_tokens(Path(cds.__file__))
    assert "today" not in toks, "扫描器里出现了 today()：结果会随运行日变"
    assert "now" not in toks, "扫描器里出现了 now()：结果会随运行日变"

    _write(tmp_path, "tests/test_unfrozen_auto.py", UNFROZEN_FILE)
    first = cds.scan(tmp_path, ("tests",))
    second = cds.scan(tmp_path, ("tests",))
    assert first["offenders"] == second["offenders"]
    assert _offender_files(first) == ["tests/test_unfrozen_auto.py"]


def test_cli_rc_offender_clean_and_unreadable(tmp_path: Path, capsys):
    _write(tmp_path, "tests/test_unfrozen_auto.py", UNFROZEN_FILE)
    assert cds.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "OFFENDERS 1" in out
    assert "tests/test_unfrozen_auto.py" in out

    clean = tmp_path / "clean"
    _write(clean, "tests/test_unrelated.py", UNRELATED_FILE)
    assert cds.main(["--root", str(clean)]) == 0
    assert "CLEAN" in capsys.readouterr().out

    assert cds.main(["--root", str(tmp_path / "no_such_dir")]) == 2
    assert "INPUT_ERROR" in capsys.readouterr().err


def test_json_mode_is_parseable(tmp_path: Path, capsys):
    import json

    _write(tmp_path, "tests/test_unfrozen_auto.py", UNFROZEN_FILE)
    assert cds.main(["--root", str(tmp_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"][cds.RULE_RECORD_AUTO] == 1
    assert payload["files"] == 1


def test_repo_baseline_has_no_offender():
    """真实仓库基线（q-809 修好后）：0 offender，可复现。"""
    result = cds.scan(cds.DEFAULT_ROOT, ("tests",))
    assert result["errors"] == []
    assert result["files"] > 100, "扫到的用例文件太少，像是路径错了"
    assert result["offenders"] == []
