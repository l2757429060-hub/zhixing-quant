"""tests/test_journal_push_proof_audit.py — push 留痕完整性审计的口径钉子（q-369）

这份审计最容易出的错不是算错数，而是**把「格式旧」当成「缺 sha」**：
2026-12-07 00:45 之前 `_push_proof` 写的是 `…推送成功 a→b`，没有 local/remote 标签。
如果只按 `local ` 前缀找 sha，76 条正常记录会被算成缺口，整份报告就变成假警报。
所以这里用合成 jsonl 钉死四件事：

1. v1 / v0 / 手工补录三种写法都算「有 8 位 local sha」；
2. 只有 `local ?` 和「没进自检就失败」才算缺；
3. 缺 sha 的根因按 detail 文本归三类（repo_slug 缺失 / API 失败 / 其他）；
4. 撕裂行只计数跳过，BOM 不吃掉首行——journal 是并发追加写的，这两件事都会发生。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit_mod = _load(ROOT / "scripts" / "journal_push_proof_audit.py", "journal_proof_audit_under_test")

V1 = "直连推送成功 local abc12345 → remote def67890（tree 一致）"
V1_BAD_TREE = "直连推送成功 local abc12345 → remote def67890（tree 不一致）"
UNKNOWN = "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"
API_ERR = "直连推送成功 local ? / remote ?（URLError: <urlopen error timed out>）"
V0 = "直连推送成功 abc12345→def67890"
MANUAL = "abc12345 -> def67890（API 重放，4 文件）"
PROXY_FAIL = "7890 60s 未就绪，推送失败"
PARTIAL = "直连推送成功 local abc12345 / remote ?（）"


def _line(ts: str, detail: str, action: str = "push", actor: str = "manual") -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "target": "github:main", "detail": detail, "pid": 1,
                       "host": "TEST"}, ensure_ascii=False)


def _write(path: Path, lines: list[str], *, bom: bool = False) -> Path:
    text = "\n".join(lines) + "\n"
    path.write_text(("\ufeff" if bom else "") + text, encoding="utf-8")
    return path


def test_parse_v1_keeps_local_sha_and_verdict():
    p = audit_mod.parse_detail(V1)
    assert p["local"] == "abc12345"
    assert p["remote"] == "def67890"
    assert p["verdict"] == "一致" and p["fmt"] == "v1" and p["ok"] is True


def test_parse_v0_old_format_is_not_a_gap():
    """00:45 前的老写法没有 local 标签，但它确实记了 sha。"""
    p = audit_mod.parse_detail(V0)
    assert p["fmt"] == "v0" and p["local"] == "abc12345" and p["remote"] == "def67890"
    assert audit_mod.classify(p) == "complete"


def test_parse_manual_entry_uses_first_sha_as_local():
    p = audit_mod.parse_detail(MANUAL)
    assert p["fmt"] == "manual" and p["local"] == "abc12345" and p["remote"] == "def67890"


def test_unknown_branch_is_repo_slug_missing():
    p = audit_mod.parse_detail(UNKNOWN)
    assert p["local"] == "" and p["remote"] == "?" and p["fmt"] == "v1-unknown"
    assert audit_mod.classify(p) == "repo_slug_missing"


def test_api_failure_is_classified_separately():
    p = audit_mod.parse_detail(API_ERR)
    assert p["local"] == "" and "URLError" in p["err"]
    assert audit_mod.classify(p) == "api_error"


def test_proxy_not_ready_is_other_not_silent_skip():
    p = audit_mod.parse_detail(PROXY_FAIL)
    assert p["local"] == "" and p["ok"] is False
    assert audit_mod.classify(p) == "proxy_not_ready"


def test_partial_proof_counts_as_having_local_sha():
    """local 有 sha、remote 是 `?`：能指回提交，算「有」，只在附录里当半缺。"""
    p = audit_mod.parse_detail(PARTIAL)
    assert p["local"] == "abc12345" and p["remote"] == "?"
    assert audit_mod.classify(p) == "complete"


def test_bad_line_is_counted_not_fatal(tmp_path):
    path = _write(tmp_path / "j.jsonl", [
        _line("2026-12-07T00:01:00", V1),
        '{"ts": "2026-12-07T00:02:00", "action": "push", "det',   # 撕裂行
        _line("2026-12-07T00:03:00", UNKNOWN),
    ])
    rows, bad = audit_mod.load_journal(path)
    assert bad == 1 and len(rows) == 2


def test_bom_does_not_eat_the_first_record(tmp_path):
    path = _write(tmp_path / "j.jsonl", [_line("2026-12-07T00:01:00", V1)], bom=True)
    rows, bad = audit_mod.load_journal(path)
    assert bad == 0 and len(rows) == 1


def test_non_push_actions_are_ignored(tmp_path):
    path = _write(tmp_path / "j.jsonl", [
        _line("2026-12-07T00:01:00", "x", action="gitlock"),
        _line("2026-12-07T00:02:00", V1),
    ])
    rows, _ = audit_mod.load_journal(path)
    proofs = audit_mod.push_proofs(rows)
    assert len(proofs) == 1 and proofs[0]["local"] == "abc12345"


def test_audit_splits_before_and_after_cutoff(tmp_path):
    path = _write(tmp_path / "j.jsonl", [
        _line("2026-12-07T00:10:00", UNKNOWN),
        _line("2026-12-07T00:20:00", PROXY_FAIL),
        _line("2026-12-07T00:30:00", V1),
        _line("2026-12-07T09:00:00", V1),          # 修复后
    ])
    rows, _ = audit_mod.load_journal(path)
    r = audit_mod.audit(rows, cutoff="2026-12-07T08:37:31")
    assert r["total"] == 4 and r["missing"] == 2
    assert r["before"] == {"n": 3, "missing": 2}
    assert r["after"] == {"n": 1, "missing": 0, "items": []}
    assert r["causes"] == {"repo_slug_missing": 1, "proxy_not_ready": 1}
    assert r["miss_by_date"] == {"2026-12-07": 2}


def test_report_has_every_required_section(tmp_path):
    path = _write(tmp_path / "j.jsonl", [
        _line("2026-12-07T00:10:00", UNKNOWN),
        _line("2026-12-07T00:20:00", V0),
        _line("2026-12-07T00:30:00", PARTIAL),
    ])
    rows, bad = audit_mod.load_journal(path)
    r = audit_mod.audit(rows, cutoff="2026-12-07T08:37:31")
    text = audit_mod.render(r, bad, path, "2026-12-07T09:10:00+08:00", "默认切点")
    for needle in ("## 一句话", "## 总数", "## 按日期 × 根因", "2026-12-07 逐小时分段",
                   "q-365 修复前后对照", "无 8 位 local sha 清单", "## 局限"):
        assert needle in text, needle
    assert "repo_slug 缺失" in text


def test_cli_writes_report_and_returns_zero(tmp_path):
    journal = _write(tmp_path / "j.jsonl", [_line("2026-12-07T00:10:00", V1)])
    md = tmp_path / "r.md"
    rc = audit_mod.main(["--journal", str(journal), "--md-out", str(md),
                         "--cutoff", "2026-12-07T08:37:31"])
    assert rc == 0 and md.exists()
    assert "push 留痕完整性审计" in md.read_text(encoding="utf-8")


def test_json_mode_is_parseable(tmp_path, capsys):
    journal = _write(tmp_path / "j.jsonl", [
        _line("2026-12-07T00:10:00", UNKNOWN),
        _line("2026-12-07T00:30:00", V1),
    ])
    rc = audit_mod.main(["--journal", str(journal), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2 and payload["missing"] == 1
    assert payload["missing_items"][0]["cause"] == "repo_slug_missing"


# ---------------------------------------------------------------- q-460：三态口径
#
# 两份只读审计原来的判据是「detail 含『推送成功』才算成功，其余全算失败」：
# 于是 q-450 引入的三态（推送成功 / 推送未验证 / 推送失败）里，「推送未验证」被算成失败；
# 更早的中间态「直连成功 local … → remote …」也被算成失败——真推上去的记录被报成失败事件。
# 下面用四段真实 detail 文本（取自 2026-12-07 journal）钉死：两份脚本必须给出同一个状态，
# 且未验证 / 措辞漂移各自单列，不进 failed。

drift_mod = _load(ROOT / "scripts" / "push_journal_audit.py", "push_journal_audit_under_test")

OK_TXT = "直连推送成功 local abc12345 → remote def67890（tree 一致）"
UNV_TXT = "直连推送未验证 local ceebee63 → remote 9b2071a2（tree 不一致）"
UNV_UNKNOWN_TXT = "直连推送未验证 local ? / remote ?（URLError: <urlopen error timed out>）"
FAIL_TXT = "无代理直连推送失败 local 69153961 → remote ?（tree 不一致）"
FAIL_OLD_TXT = "无代理直连仍失败 local 69153961 → remote ?（tree 不一致）"
DRIFT_TXT = "直连成功 local 555904f9 → remote 4fd10d6a（tree 一致）"

STATES = [("ok", OK_TXT), ("unverified", UNV_TXT), ("unverified", UNV_UNKNOWN_TXT),
          ("failed", FAIL_TXT), ("failed", FAIL_OLD_TXT), ("drift", DRIFT_TXT)]


def test_proof_audit_states_match_push_guard_three_states():
    for state, detail in STATES:
        assert audit_mod.push_state(detail) == state, detail
        assert audit_mod.parse_detail(detail)["state"] == state
    # 成功仍然是成功（旧标签必须保住，不然 push_guard 的措辞会和审计脱钩）
    assert audit_mod.parse_detail(OK_TXT)["ok"] is True
    # 未验证既不是成功也不是失败
    assert audit_mod.parse_detail(UNV_TXT)["ok"] is False
    assert audit_mod.parse_detail(UNV_TXT)["fail"] is False


def test_journal_audit_states_agree_with_proof_audit():
    for state, detail in STATES:
        assert drift_mod.push_state(detail) == state, detail
        assert audit_mod.push_state(detail) == state, detail
        parsed = drift_mod.parse_push({"ts": "t", "action": "push", "detail": detail})
        assert parsed["state"] == state
    assert drift_mod.parse_push({"ts": "t", "action": "push", "detail": OK_TXT})["ok"] is True
    # 未验证记录自带 local sha，但它的 state 不能是 ok
    assert drift_mod.parse_push({"ts": "t", "action": "push",
                                 "detail": UNV_TXT})["local"] == "ceebee63"
    assert drift_mod.parse_push({"ts": "t", "action": "push",
                                 "detail": UNV_TXT})["ok"] is False


def test_unverified_and_drift_are_not_in_failed_bucket():
    rows = [{"ts": "2026-12-07T11:53:15", "action": "push", "target": "github:main",
             "detail": d} for d in (OK_TXT, UNV_TXT, FAIL_TXT, DRIFT_TXT)]
    r = audit_mod.audit(rows, cutoff="2026-12-07T08:37:31")
    assert r["states"] == {"ok": 1, "unverified": 1, "failed": 1, "drift": 1}
    assert [p["detail"] for p in r["failed"]] == [FAIL_TXT]
    assert [p["detail"] for p in r["unverified"]] == [UNV_TXT]
    assert [p["detail"] for p in r["drift"]] == [DRIFT_TXT]


def test_journal_audit_keeps_unverified_and_drift_out_of_failure():
    rows = [{"ts": "2026-12-07T11:53:15", "action": "push", "target": "github:main",
             "detail": d} for d in (OK_TXT, UNV_TXT, FAIL_TXT, DRIFT_TXT)]
    result = drift_mod.audit(rows, commits=[])
    assert result["states"] == {"ok": 1, "unverified": 1, "failed": 1, "drift": 1}
    assert [e["detail"] for e in result["failed"]] == [FAIL_TXT]
    assert [e["detail"] for e in result["unverified"]] == [UNV_TXT]
    assert [e["detail"] for e in result["wording_drift"]] == [DRIFT_TXT]
    # 未验证/措辞漂移不参与对账（不进 pairs，也就不会被报成「有 push 无 commit」）
    assert [e["detail"] for e in result["pairs"]] == [OK_TXT]


def test_both_reports_document_three_state_counting(tmp_path):
    rows = [{"ts": "2026-12-07T11:53:15", "action": "push", "target": "github:main",
             "detail": d} for d in (OK_TXT, UNV_TXT, FAIL_TXT, DRIFT_TXT)]
    r = audit_mod.audit(rows)
    text = audit_mod.render(r, 0, "j.jsonl", "2026-12-07T12:30:00+08:00", "默认切点")
    assert "## 三态计数" in text and "措辞漂移" in text and "不进 failed 列表" in text
    assert UNV_TXT in text and DRIFT_TXT in text

    result = drift_mod.audit(rows, commits=[])
    text2 = drift_mod.render(result, 0, "j.jsonl", now="2026-12-07T12:30:00+08:00")
    assert "## 三态计数" in text2 and "措辞漂移" in text2 and "不进 failed 列表" in text2
