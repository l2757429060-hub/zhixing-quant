"""tests/test_journal_torn_audit.py — journal 撕裂行审计（q-551）的单测。

守四件事：
  1 正常文件 → 全 ok、rc=0；
  2 一半 + 半行（head 紧跟 tail）→ 判「可拼接」，rc=0（半行可忽略，不是丢失）；
  3 孤立尾巴 / 坏 UTF-8 → 判「不可解释」，rc=2；
  4 已登记进 known_bad 指纹表的残片 → 只算「已知历史残片」，rc=0（不能天天红）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


jta = _load("journal_torn_audit_under_test", "scripts/journal_torn_audit.py")


def _rec(ts, actor, action, extra=""):
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "target": "ops/.git_write.lock", "detail": extra,
                       "pid": 992, "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)


def _write(tmp_path, lines, name="journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_bytes(b"\n".join(lines) + b"\n")
    return p


def test_clean_journal(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-07T07:29:53", "tick:q-275", "gitlock").encode(),
        _rec("2026-12-07T07:29:54", "tick:q-275", "gitunlock").encode(),
    ])
    r = jta.audit(p)
    assert r["exit_code"] == 0 and r["torn_total"] == 0
    assert r["ok"] == 2


def test_head_plus_tail_is_jointable(tmp_path):
    """一次 write 被切成两段：前半截（缺收尾）+ 后半截相邻 → 拼接即完整，不算丢失。"""
    full = json.dumps({"ts": "2026-12-07T07:29:54", "actor": "tick:q-275", "action": "gitunlock",
                       "target": "ops/.git_write.lock", "detail": "释放", "pid": 992,
                       "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)
    cut = full.index('"host"')
    head, tail = full[:cut].encode(), full[cut:].encode()
    p = _write(tmp_path, [head, tail])
    r = jta.audit(p)
    assert r["torn_total"] == 2
    assert r["exit_code"] == 0, r["verdict"]
    assert all(t["jointed_with_next"] or t["kind"] == "merge_tail" for t in r["torn"])
    assert "可拼接" in r["verdict"] or "撕裂成对" in r["verdict"]


def test_orphan_tail_is_a_lost_event(tmp_path):
    """只有尾巴、前一截是完整旧记录 → 那条事件的头不可恢复，必须报 2。"""
    p = _write(tmp_path, [
        _rec("2026-12-07T07:29:53", "tick:q-275", "gitlock").encode(),
        b't": "DESKTOP-XXXXXXX"}',
        _rec("2026-12-07T07:30:04", "dispatcher:1", "hold").encode(),
    ])
    r = jta.audit(p)
    assert r["exit_code"] == 2
    assert r["lost_candidates"] == 1
    t = r["torn"][0]
    assert t["kind"] == "merge_tail" and t["jointed_with_next"] is False
    assert t["window"] == ["2026-12-07T07:29:53", "2026-12-07T07:30:04"]


def test_bad_utf8_is_flagged(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-07T07:30:00", "tick:x", "push").encode(),
        b"\xff\xfe broken-bytes",
        _rec("2026-12-07T07:30:02", "tick:x", "done").encode(),
    ])
    r = jta.audit(p)
    assert r["exit_code"] == 2
    assert any(t["kind"] == "bad_utf8" for t in r["torn"])


def test_evt_plaintext_contract_lines_are_legal(tmp_path):
    """冻结契约的 `EVT=...` plaintext 行与 JSON 行并存——不能把它当撕裂（否则每次 claim 都伪报）。"""
    p = _write(tmp_path, [
        _rec("2026-12-07T14:34:07", "tick:q-557", "claim_refused").encode(),
        b"EVT=claim_fail by=q-557 id=q-557 rc=7 at=2026-12-07T14:34:07 reason=busy",
        _rec("2026-12-07T14:34:25", "tick:q-550", "done").encode(),
        b"EVT=claim by=tick:q-557 id=q-557 rc=0 at=2026-12-07T14:34:36",
    ])
    r = jta.audit(p)
    assert r["exit_code"] == 0, r["verdict"]
    assert r["counts"].get("evt_line") == 2 and r["torn_total"] == 0


def test_eof_half_line_is_labelled_in_flight(tmp_path):
    """最后一行残缺多半是边写边读的半截：单次读到不该直接判「丢事件」，标签要能区分。"""
    p = _write(tmp_path, [
        _rec("2026-12-07T14:34:07", "tick:q-557", "claim").encode(),
        b'{"ts": "2026-12-07T14:34:08", "actor": "tick:q-557", "action": "done"',
    ])
    r = jta.audit(p)
    assert r["exit_code"] == 0
    assert r["torn"][0]["at_eof"] is True
    assert "末尾" in r["verdict"]


def test_known_bad_registered_fragment_is_explained(tmp_path):
    """与 ops/journal.py 同一指纹口径：登记后只报「已知」，rc=0。"""
    frag = b't": "DESKTOP-XXXXXXX"}'
    p = _write(tmp_path, [
        _rec("2026-12-07T07:29:54", "tick:q-275", "gitunlock").encode(),
        frag,
        _rec("2026-12-07T07:30:04", "dispatcher:1", "hold").encode(),
    ])
    assert jta.audit(p)["exit_code"] == 2, "未登记时必须红"

    jmod = jta._load_journal_mod()
    digest = jmod.line_sha256(frag.decode())
    reg = tmp_path / "journal.known_bad.json"
    reg.write_text(json.dumps({"version": 1, "entries": [{"sha256": digest, "preview": frag.decode()}]}),
                   encoding="utf-8")
    r = jta.audit(p)
    assert r["exit_code"] == 0, r["verdict"]
    assert r["known_bad"] == 1 and r["registry_entries"] == 1
    assert "历史残片" in r["verdict"]


def test_merged_double_record_is_flagged(tmp_path):
    merged = (json.dumps({"ts": "2026-12-07T07:30:00", "actor": "a", "action": "push"}) + ", "
              + json.dumps({"ts": "2026-12-07T07:30:01", "actor": "b", "action": "push"})).encode()
    p = _write(tmp_path, [_rec("2026-12-07T07:29:59", "x", "lock").encode(), merged])
    r = jta.audit(p)
    assert r["exit_code"] == 2
    assert any(t["kind"] == "dup_prefix" for t in r["torn"])


def test_cli_json_and_exit_code(tmp_path):
    import subprocess
    p = _write(tmp_path, [_rec("2026-12-07T07:29:53", "tick:q-275", "gitlock").encode()])
    cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "journal_torn_audit.py"),
                         "--path", str(p), "--json"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert cp.returncode == 0
    payload = json.loads(cp.stdout)
    assert payload["torn_total"] == 0 and payload["path"].endswith("journal.jsonl")


# ---- q-551 补：前后 actor / 按小时分布 / queue 旁证（整行静默丢失） ----


def _evt(ts, actor, action, target):
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "target": target, "detail": "", "pid": 1,
                       "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)


def _queue(tmp_path, items) -> Path:
    p = tmp_path / "queue.json"
    p.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    return p


def test_torn_entry_carries_both_neighbor_actors_and_hour(tmp_path):
    p = _write(tmp_path, [
        _rec("2026-12-07T07:29:54", "tick:q-275", "gitunlock").encode(),
        b't": "DESKTOP-XXXXXXX"}',
        _rec("2026-12-07T07:30:04", "dispatcher:14600", "hold").encode(),
    ])
    r = jta.audit(p)
    t = r["torn"][0]
    assert t["neighbor_actor"] == "tick:q-275" and t["next_actor"] == "dispatcher:14600"
    assert t["hour"] == "2026-12-07T07" and r["hourly"] == {"2026-12-07T07": 1}


def test_crosscheck_flags_task_close_without_record(tmp_path):
    """q-376 型失效：文件里没有坏行，但整条 done 记录被吞掉 → 旁证必须红。"""
    p = _write(tmp_path, [
        _evt("2026-12-07T07:29:53", "tick:q-275", "gitlock", "ops/.git_write.lock").encode(),
        _evt("2026-12-07T07:30:04", "tick:q-276", "claim", "q-276").encode(),
        _evt("2026-12-07T07:31:30", "tick:q-277", "hold", "q-277").encode(),
    ])
    q = _queue(tmp_path, [
        {"id": "q-276", "status": "done", "claimed_at": "2026-12-07T07:30:00",
         "closed_at": "2026-12-07T07:31:00"},
    ])
    r = jta.audit(p, queue=q)
    assert r["torn_total"] == 0, "没有坏行也要能看出丢事件"
    assert r["exit_code"] == 2, r["verdict"]
    assert r["crosscheck"]["missing_closes"] == [{"id": "q-276", "closed_at": "2026-12-07T07:31:00",
                                                  "status": "done"}]
    assert r["crosscheck"]["checked_claims"] == 1 and r["crosscheck"]["missing_claims"] == []


def test_crosscheck_accepts_failed_and_dropped_closes(tmp_path):
    """failed/dropped 的收口动作名不是 done；按终态映射，三种都能对上才算 0 缺失。"""
    p = _write(tmp_path, [
        _evt("2026-12-07T07:29:53", "tick:q-1", "claim", "q-1").encode(),
        _evt("2026-12-07T07:29:55", "tick:q-1", "done", "q-1").encode(),
        _evt("2026-12-07T07:30:00", "tick:q-2", "claim", "q-2").encode(),
        _evt("2026-12-07T07:30:05", "tick:q-2", "failed", "q-2").encode(),
        _evt("2026-12-07T07:30:10", "tick:q-3", "drop", "q-3").encode(),
    ])
    q = _queue(tmp_path, [
        {"id": "q-1", "status": "done", "claimed_at": "2026-12-07T07:29:53",
         "closed_at": "2026-12-07T07:29:55"},
        {"id": "q-2", "status": "failed", "claimed_at": "2026-12-07T07:30:00",
         "closed_at": "2026-12-07T07:30:05"},
        {"id": "q-3", "status": "dropped", "claimed_at": "", "closed_at": "2026-12-07T07:30:10"},
    ])
    r = jta.audit(p, queue=q)
    cc = r["crosscheck"]
    assert cc["checked_closes"] == 3 and cc["missing_closes"] == []
    assert cc["checked_claims"] == 2 and cc["missing_claims"] == []
    assert r["exit_code"] == 0, r["verdict"]


def test_crosscheck_ignores_tasks_outside_journal_span(tmp_path):
    """journal 还没开始的旧任务不该被算成「漏记」——跨度外一律跳过。"""
    p = _write(tmp_path, [_evt("2026-12-07T07:29:53", "tick:q-9", "claim", "q-9").encode()])
    q = _queue(tmp_path, [
        {"id": "q-0", "status": "done", "claimed_at": "2026-11-01T10:00:00",
         "closed_at": "2026-11-01T11:00:00"},
    ])
    r = jta.audit(p, queue=q)
    assert r["crosscheck"]["checked_closes"] == 0
    assert r["exit_code"] == 0

def test_cli_queue_flag_runs_crosscheck(tmp_path):
    import subprocess
    p = _write(tmp_path, [
        _evt("2026-12-07T07:29:53", "tick:q-9", "claim", "q-9").encode(),
        _evt("2026-12-07T07:32:00", "tick:q-x", "hold", "q-x").encode(),
    ])
    q = _queue(tmp_path, [{"id": "q-9", "status": "done",
                           "claimed_at": "2026-12-07T07:29:53", "closed_at": "2026-12-07T07:31:00"}])
    cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "journal_torn_audit.py"),
                         "--path", str(p), "--queue", str(q), "--json"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert cp.returncode == 2, cp.stdout + cp.stderr
    assert json.loads(cp.stdout)["crosscheck"]["missing_closes"]
