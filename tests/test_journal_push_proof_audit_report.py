"""tests/test_journal_push_proof_audit_report.py — 生件自证 --verify（q-776 + q-781）

q-751 的教训：自动生成的报告与读数脱钩，报告里写着数、脚本自己没核过，
读者只能靠肉眼对表。这里钉死 `--verify` 的几档口径：

1. 一致：生成后读回 md，三张表（总数/账本行分类/三态）数字全部等于
   `scan_journal` 读数 → rc=0；
2. 篡改：把 md 里一个数字改掉 → rc=1，并点名是哪一行（报告 N ≠ 读数 M）；
3. 少表：删掉一个表格小标题 → rc=2（生件结构不对，读回无意义）；
4. 报告不存在 → rc=2，提示先生成。

q-781 加的四条（读数快照）：

5. 报告头必须写 `读数快照：journal 总行 X/有效行 Y/字节 Z`，三数与真实文件同帧；
6. 生成后 journal 又追加 → rc=1，直接点名 `报告落后 N 行（snapshot X → now X+N）`；
7. 快照行被删 → rc=2（没有快照就判不了落后，不能默认一致）；
8. 行数没变但字节变了（末行写一半）→ rc=1，且不误报「落后 0 行」。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PUSH_OK = {
    "ts": "2026-12-08T02:00:05", "actor": "push_guard", "task": "",
    "action": "push", "target": "github:main",
    "detail": "直连推送成功 local abc12345 → remote def67890（tree 一致）",
}
EVT_OK = "EVT=claim by=tick:q-301 id=q-301 rc=0 at=2026-12-08T02:00:00"
TORN = '{"ts": "2026-12-08T02:00:09", "action": "note"'


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load("journal_push_proof_audit_report_under_test",
            "scripts/journal_push_proof_audit.py")


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    j = tmp_path / "j.jsonl"
    j.write_text("\n".join([json.dumps(PUSH_OK, ensure_ascii=False), EVT_OK, TORN]) + "\n",
                 encoding="utf-8")
    return j, tmp_path / "report.md"


def test_verify_passes_on_freshly_rendered_report(tmp_path: Path, capsys):
    j, md = _fixture(tmp_path)
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--verify"]) == 0
    out = capsys.readouterr().out
    assert "VERIFY OK" in out and str(md) in out
    text = md.read_text(encoding="utf-8")
    # 三张表在生件里都在，且数字就是读数
    assert mod._cell_int(text, "push 记录") == 1
    assert mod._cell_int(text, "JSON 记录") == 1
    assert mod._cell_int(text, "`EVT=` 明文") == 1
    assert mod._cell_int(text, "撕裂残片（坏行）") == 1
    assert mod._cell_int(text, "成功") == 1


def test_verify_detects_tampered_number(tmp_path: Path, capsys):
    j, md = _fixture(tmp_path)
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    text = md.read_text(encoding="utf-8")
    assert "| 成功 | 1 |" in text
    md.write_text(text.replace("| 成功 | 1 |", "| 成功 | 2 |", 1), encoding="utf-8")

    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 1
    err = capsys.readouterr().err
    assert "VERIFY MISMATCH" in err and "成功" in err
    assert "报告 2 ≠ 读数 1" in err


def test_verify_reports_missing_table_as_rc2(tmp_path: Path, capsys):
    j, md = _fixture(tmp_path)
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    text = md.read_text(encoding="utf-8")
    assert "## 总数" in text
    md.write_text(text.replace("## 总数", "## （表被删了）", 1), encoding="utf-8")

    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 2
    err = capsys.readouterr().err
    assert "缺表" in err and "总数" in err


def test_verify_missing_report_is_rc2(tmp_path: Path, capsys):
    j, md = _fixture(tmp_path)
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 2
    err = capsys.readouterr().err
    assert "报告不存在" in err


# ---------- q-781：读数快照 + 落后 N 行 ----------

def test_snapshot_line_carries_same_read_line_and_byte_counts(tmp_path: Path, capsys):
    """报告头三数（总行/有效行/字节）必须与真实文件同帧，不是各算各的。"""
    j, md = _fixture(tmp_path)
    raw = j.read_bytes()
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    capsys.readouterr()
    text = md.read_text(encoding="utf-8")
    snap = mod.parse_snapshot(text)
    assert snap is not None
    assert snap["lines"] == len(raw.decode("utf-8").splitlines()) == 3
    assert snap["valid"] == 2                        # 1 条 JSON + 1 条 EVT，撕裂不算有效
    assert snap["bytes"] == len(raw)
    assert "读数快照：journal 总行 3/有效行 2/字节" in text


def test_verify_reports_lag_lines_after_journal_grows(tmp_path: Path, capsys):
    """生成之后 journal 又追加：rc=1，且直接点名落后几行、快照到当下的行号。"""
    j, md = _fixture(tmp_path)
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    with j.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": "2026-12-08T03:00:00", "action": "note",
                             "detail": "生成后追加"}, ensure_ascii=False) + "\n")

    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 1
    err = capsys.readouterr().err
    assert "报告落后 1 行（snapshot 3 → now 4）" in err
    assert "读数快照｜journal 总行" in err


def test_verify_missing_snapshot_line_is_rc2(tmp_path: Path, capsys):
    """没有快照行就判不了落后：按结构缺失 rc=2，不许默认放过。"""
    j, md = _fixture(tmp_path)
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    text = md.read_text(encoding="utf-8")
    removed = [ln for ln in text.splitlines() if "读数快照：" not in ln]
    md.write_text("\n".join(removed) + "\n", encoding="utf-8")

    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 2
    err = capsys.readouterr().err
    assert "缺快照行" in err and "读数快照" in err


def test_verify_same_lines_but_bytes_changed_is_rc1(tmp_path: Path, capsys):
    """行数没变、字节变了（账本被重写 / 末行改写）：rc=1，且不能报成落后 0 行。"""
    j, md = _fixture(tmp_path)
    assert mod.main(["--journal", str(j), "--md-out", str(md)]) == 0
    line = json.dumps(PUSH_OK, ensure_ascii=False)
    j.write_text(j.read_text(encoding="utf-8").replace(line, line + " ", 1), encoding="utf-8")

    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--md-out", str(md), "--no-write", "--verify"]) == 1
    err = capsys.readouterr().err
    assert "读数快照｜字节" in err and "落后 0 行" not in err
