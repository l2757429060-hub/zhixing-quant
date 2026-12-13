"""队列/状态文件解析体检器的单测（q-640，F-12 演练洞）。

口径：解析失败必须显式告警并定位到行列，绝不静默当空；缺失文件是「不存在」不是损坏。
全程只读：喂进来的都是 tmp 副本，真 ops/queue.json 跑前后哈希不变。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "queue_state_guard.py"


def _load():
    spec = importlib.util.spec_from_file_location("queue_state_guard_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _valid(tmp_path: Path) -> Path:
    p = tmp_path / "queue_ok.json"
    p.write_text(json.dumps({"version": 1, "seq": 2, "items": [{"id": "q-1"},
                                                             {"id": "q-2"}]},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def test_valid_copy_is_rc_zero(tmp_path):
    """完好副本 rc=0，且不打 ALERT。"""
    g = _load()
    p = _valid(tmp_path)
    rc, rows = g.run([(p, "队列")])
    assert rc == 0
    assert rows[0]["status"] == g.STATUS_OK and rows[0]["bytes"] > 0


def test_truncated_copy_alerts_with_line_and_column(tmp_path):
    """验收①：截断 JSON 副本 → rc=2，且告警能定位到行、列（不是只说「坏了」）。"""
    g = _load()
    p = _valid(tmp_path)
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) // 2])
    rc, rows = g.run([(p, "队列")])
    assert rc == 2
    row = rows[0]
    assert row["status"] == g.STATUS_CORRUPT
    assert row["line"] >= 1 and row["column"] >= 1
    assert "JSONDecodeError" in row["error"]
    assert f"第 {row['line']} 行第 {row['column']} 列" in g.format_row(row, "队列")


def test_cli_truncated_copy_exits_nonzero(tmp_path):
    """走真 CLI：rc≠0 才算「显式告警」，管道里才拦得住。"""
    p = _valid(tmp_path)
    raw = p.read_bytes()
    p.write_bytes(raw[:10])
    out = subprocess.run([sys.executable, str(SCRIPT), "--path", str(p)],
                         capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 2
    assert "CORRUPT" in out.stdout and "ALERT" in out.stdout


def test_empty_and_non_utf8_are_corrupt(tmp_path):
    """0 字节 / 非 UTF-8：都按损坏处理，不许当空字典放过。"""
    g = _load()
    empty = tmp_path / "empty.json"
    empty.write_bytes(b"")
    bad = tmp_path / "bad.json"
    bad.write_bytes(b'{"items": ["\xff\xfe"]}')
    rc, rows = g.run([(empty, "队列"), (bad, "槽位表")])
    assert rc == 2
    assert [r["status"] for r in rows] == [g.STATUS_CORRUPT, g.STATUS_CORRUPT]
    assert "UnicodeDecodeError" in rows[1]["error"]
    assert (rows[1]["line"], rows[1]["column"]) >= (1, 1)


def test_missing_file_is_not_corrupt(tmp_path):
    """缺失 ≠ 损坏：queue.load 对缺失本来就返回空队列，这是合法路径，别报 ALERT。"""
    g = _load()
    rc, rows = g.run([(tmp_path / "nope.json", "队列")])
    assert rc == 0
    assert rows[0]["status"] == g.STATUS_MISSING


def test_locate_counts_lines_and_columns():
    g = _load()
    doc = b'{"a": 1,\n  "b": 2}'
    assert g.locate(doc, 0) == (1, 1)
    assert g.locate(doc, 8) == (1, 9)          # 第 1 行第 9 列（冒号后）
    assert g.locate(doc, 9) == (2, 1)          # 换行符之后 = 第 2 行第 1 列
    assert g.locate(doc, 10) == (2, 2)
    assert g.locate(doc, 999) == g.locate(doc, len(doc))   # 越界夹到文件末尾
    assert g.locate(doc, 999)[0] == 2


def test_real_state_files_parse_and_stay_untouched(tmp_path):
    """真机三文件（queue/slots/state）当前都可解析；跑前跑后哈希一致（只读）。"""
    g = _load()
    paths = [ROOT / "ops" / "queue.json",
             ROOT / "ops" / ".dispatcher_slots.json",
             ROOT / "ops" / ".dispatcher_state.json"]
    before = [_sha(p) if p.exists() else "" for p in paths]
    rc, rows = g.run([(p, "") for p in paths])
    after = [_sha(p) if p.exists() else "" for p in paths]
    assert rc == 0
    assert all(r["status"] == g.STATUS_OK for r in rows)
    assert before == after
