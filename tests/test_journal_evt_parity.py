"""tests/test_journal_evt_parity.py — EVT/JSON 双格式读数对齐（q-770）

q-766 报告 §6 的实测：`scripts/journal_push_proof_audit.py::load_journal`
把非 JSON 一律算坏行，同一份账本报 `bad=505`，其中 504 条是协议 v2 的合法
`EVT=` 明文行，真撕裂只有 1 条——**假警报放大 505 倍**。

这里钉死五件事：

1. 纯 EVT 文件：一行都不算坏行（`bad=0`），EVT 单列 `legacy_evt`；
2. JSON + EVT 混排：push 审计的可读行不变，EVT 不改 `total`；
3. `scan_journal` 的坏行数与 `ops/journal.py::scan_bad_entries` **逐数相等**
   （两份读法同一口径，谁也不许自己发明一套）；
4. 真实账本快照：坏行 == 撕裂数（不是 EVT 总数），并给出改前/改后的对照；
5. `journal.py stats`：EVT 行数按天单列，明说「未参与按人统计」，而且
   claim / claim_fail 的 JSON 计数不被 EVT 行影响（双写孪生还在）。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load("journal_proof_audit_evt_under_test", "scripts/journal_push_proof_audit.py")
jn = _load("ops_journal_evt_under_test", "ops/journal.py")

EVT_CLAIM = "EVT=claim by=tick:q-101 id=q-101 rc=0 at=2026-12-08T02:00:00"
EVT_FAIL = "EVT=claim_fail by=q-102 id=q-103 rc=7 at=2026-12-08T02:00:01 reason=并发已满 8/7"
PUSH_ROW = {"ts": "2026-12-08T02:00:05", "actor": "push_guard", "task": "",
            "action": "push", "target": "github:main",
            "detail": "直连推送成功 local abc12345 → remote def67890（tree 一致）"}
TORN = '{"ts": "2026-12-07T07:30:00", "action": "hold", "det'


def _json_line(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False)


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_pure_evt_file_has_no_bad_lines(tmp_path: Path):
    """纯 EVT 文件：旧口径 2 条坏行，新口径 0 条坏行 + 2 条 legacy_evt。"""
    p = _write(tmp_path / "j.jsonl", [EVT_CLAIM, EVT_FAIL])
    rows, counts = audit_mod.scan_journal(p)
    assert rows == []
    assert counts["legacy_evt"] == 2 and counts["torn"] == 0 and counts["json"] == 0
    # 兼容入口 load_journal 的 bad 只算撕裂
    rows2, bad2 = audit_mod.load_journal(p)
    assert rows2 == [] and bad2 == 0
    # 与 ops/journal.py 的完整性自检同口径
    assert jn.scan_bad_entries(p) == []


def test_mixed_json_and_evt_keeps_push_rows_intact(tmp_path: Path):
    """混排：EVT 不该混进 rows，也不该改变 push 审计的 total / missing。"""
    p = _write(tmp_path / "j.jsonl", [
        _json_line(PUSH_ROW),
        EVT_CLAIM,
        _json_line({**PUSH_ROW, "ts": "2026-12-08T02:00:06",
                    "detail": "直连推送未验证 local abc12345 → remote 9b2071a2（tree 不一致）"}),
        EVT_FAIL,
    ])
    rows, counts = audit_mod.scan_journal(p)
    assert len(rows) == 2 and counts["json"] == 2 and counts["legacy_evt"] == 2
    assert counts["torn"] == 0
    r = audit_mod.audit(rows, journal_counts=counts)
    assert r["total"] == 2 and r["complete"] == 2 and r["missing"] == 0
    assert r["states"] == {"ok": 1, "unverified": 1}
    assert r["journal_counts"]["legacy_evt"] == 2


def test_bad_count_matches_scan_bad_entries_on_mixed_torn(tmp_path: Path):
    """撕裂 + EVT 混排：两套读法的坏行数必须相等（EVT 都不算坏）。"""
    p = _write(tmp_path / "j.jsonl", [
        _json_line(PUSH_ROW),
        TORN,
        EVT_CLAIM,
        EVT_FAIL,
        '{"ts": "2026-12-08T02:00:09", "action": "note"',   # 第二条撕裂
    ])
    rows, counts = audit_mod.scan_journal(p)
    assert counts["torn"] == 2 and counts["legacy_evt"] == 2
    assert counts["json"] == 1 and len(rows) == 1
    entries = jn.scan_bad_entries(p)
    assert len(entries) == counts["torn"] == 2
    assert audit_mod.load_journal(p)[1] == len(entries)


def test_real_ledger_bad_equals_torn_not_evt_count(tmp_path: Path):
    """真实账本快照：bad == 撕裂数；改前口径（EVT 全算坏）会报 EVT+撕裂。

    journal 是活文件（8 路 tick 还在追加），先拷贝一份快照再数，两个读者读同一份字节。
    快照缺失时跳过（CI 上可能没有 data/）。
    """
    if not REAL_JOURNAL.exists():
        import pytest
        pytest.skip("没有生产 journal，跳过真实账本对照")
    snap = tmp_path / "journal_snapshot.jsonl"
    shutil.copyfile(REAL_JOURNAL, snap)

    rows, counts = audit_mod.scan_journal(snap)
    entries = jn.scan_bad_entries(snap)
    assert counts["torn"] == len(entries), (counts, len(entries))
    assert counts["torn"] <= 1, f"生产账本目前应只剩 1 条撕裂，实测 {counts['torn']}"
    assert counts["legacy_evt"] > 100, "协议 v2 从 12-07 14:33 起持续写 EVT，条数应远大于 100"
    # 旧口径（非 JSON 即坏行）= EVT + 撕裂 —— 正是 q-766 看到的 505 量级
    old_bad = counts["legacy_evt"] + counts["torn"]
    assert old_bad >= 500, "旧口径假警报应仍在 500 条量级"
    assert len(rows) == counts["json"]


def test_stats_reports_evt_lines_and_keeps_json_claim_counts(tmp_path: Path, capsys):
    """stats 要明说 EVT 行数「未参与按人统计」，而 claim/claim_fail 的 JSON 计数不变。"""
    day = "2026-12-08"
    p = _write(tmp_path / "j.jsonl", [
        _json_line({"ts": f"{day}T02:00:00", "actor": "tick:q-101", "task": "q-101",
                    "action": "claim", "target": "q-101", "detail": "认领"}),
        _json_line({"ts": f"{day}T02:00:02", "actor": "q-102", "task": "q-103",
                    "action": "claim_refused", "target": "q-103", "detail": "并发已满"}),
        EVT_CLAIM,
        EVT_FAIL,
        "EVT=claim by=tick:q-104 id=q-104 rc=0 at=2026-12-07T22:00:00",  # 前一天，不该计入
    ])
    before = jn.read_all(p)
    assert [r["action"] for r in before] == ["claim", "claim_refused"]

    assert jn.count_evt_lines(p, day) == 2
    assert jn.count_evt_lines(p, "2026-12-07") == 1

    capsys.readouterr()
    assert jn.main(["--path", str(p), "stats", "--date", day]) == 0
    out = capsys.readouterr().out
    assert "另有 EVT 明文行 2 条" in out
    assert "未参与按人统计" in out
    assert "claim×1" in out and "claim_refused×1" in out

    # 去掉 EVT 行后 JSON 侧读数逐条不变（双写孪生仍在，EVT 不是唯一证据）
    only_json = _write(tmp_path / "json_only.jsonl", [
        _json_line({"ts": f"{day}T02:00:00", "actor": "tick:q-101", "task": "q-101",
                    "action": "claim", "target": "q-101", "detail": "认领"}),
        _json_line({"ts": f"{day}T02:00:02", "actor": "q-102", "task": "q-103",
                    "action": "claim_refused", "target": "q-103", "detail": "并发已满"}),
    ])
    assert jn.read_all(only_json) == before


def test_report_calls_evt_lines_legitimate_not_bad(tmp_path: Path):
    """报告头与「账本行分类」表要把 EVT 说成合法格式，坏行只说撕裂数。"""
    p = _write(tmp_path / "j.jsonl", [_json_line(PUSH_ROW), EVT_CLAIM, TORN])
    rows, counts = audit_mod.scan_journal(p)
    r = audit_mod.audit(rows, journal_counts=counts)
    text = audit_mod.render(r, counts["torn"], p, "2026-12-08T03:00:00+08:00", "默认切点")
    assert "## 账本行分类" in text
    assert "EVT" in text and "不计坏行" in text
    assert "坏行 1（只算撕裂；EVT 明文 1 条另计，不算坏行）" in text
    assert any("假警报" in c and "撕裂" in c for c in audit_mod.conclusions(r))
