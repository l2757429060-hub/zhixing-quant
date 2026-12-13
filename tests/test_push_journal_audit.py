"""q-352 的口径守门：推送 journal ↔ git log 的三类配对（成功/缺 commit/缺 push）。

全部用合成 journal 与合成提交图验证机制；末尾一条读真实 journal，
只核「新链 0 真缺口 + 旧链全在 cutoff 之前」这条合同，不锁死具体条数。

q-777 追加：cutoff 之后查不到 sha 的推送按来源分诊——外机/外仓进 foreign、
本仓库对象库有但链上无的进「重写遗留」、整行无来源字段单列，三者都不算缺口；
只有本机本仓且对象库根本没有的 sha 仍是真缺口，必须 rc=1。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import push_journal_audit as pj  # noqa: E402


def _push(ts: str, detail: str, host: str | None = None, repo: str | None = None) -> dict:
    row = {"ts": ts, "action": "push", "target": "github:main", "detail": detail,
           "host": pj.LOCAL_HOST if host is None else host}
    if repo is not None:
        row["repo"] = repo
    return row


def _commit(short: str, parents: list[str] | None = None, ct: int = 0,
            subject: str = "s") -> dict:
    full = short + "0" * (40 - len(short))
    return {"full": full, "short": short, "parents": parents or [], "ct": ct,
            "subject": subject}


def test_parse_push_three_success_formats_and_failure():
    old = pj.parse_push(_push("t1", "直连推送成功 63a015bd→4b805c6d"))
    assert old["ok"] is True and old["local"] == "63a015bd" and old["remote"] == "4b805c6d"
    new = pj.parse_push(_push("t2", "直连推送成功 local e7154c10 → remote 3a17a713（tree 一致）"))
    assert new["local"] == "e7154c10" and new["remote"] == "3a17a713"
    assert new["tree_ok"] is True and new["tree_bad"] is False
    bad = pj.parse_push(_push("t3", "直连推送成功 local 1111222 → remote 3333444（tree 不一致）"))
    assert bad["tree_bad"] is True and bad["tree_ok"] is False
    nosha = pj.parse_push(_push("t4", "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"))
    assert nosha["ok"] is True and nosha["local"] is None
    fail = pj.parse_push(_push("t5", "7890 60s 未就绪，推送失败"))
    assert fail["ok"] is False
    assert pj.parse_push({"action": "claim"}) is None


def test_resolve_sha_prefix_unique_and_ambiguous():
    commits = [_commit("abcdef1"), _commit("abcdef2"), _commit("1234567")]
    assert pj.resolve_sha("abcdef1", commits) == "abcdef1" + "0" * 33
    assert pj.resolve_sha("abcdef1" + "0" * 33, commits) == "abcdef1" + "0" * 33
    assert pj.resolve_sha("abcdef", commits) is None        # 两个候选 → 不唯一
    assert pj.resolve_sha("deadbee", commits) is None
    assert pj.resolve_sha(None, commits) is None


def test_ancestry_covered_is_batch_not_each_commit():
    a, b, c = _commit("aaaaaaa"), _commit("bbbbbbb", ["aaaaaaa" + "0" * 33]), \
        _commit("ccccccc", ["bbbbbbb" + "0" * 33])
    commits = [c, b, a]
    covered = pj.ancestry_covered([c["full"]], commits)
    assert covered == {a["full"], b["full"], c["full"]}
    # 只推 A 时不能把 A 的后代算成已推送
    assert pj.ancestry_covered([a["full"]], commits) == {a["full"]}


def test_audit_flags_push_without_commit_and_commit_without_push():
    a, b = _commit("aaaaaaa"), _commit("bbbbbbb", ["aaaaaaa" + "0" * 33])
    rows = [
        _push("2026-12-07T08:00:00", "直连推送成功 aaaaaaa→remote111"),
        _push("2026-12-07T08:01:00", "直连推送成功 deadbee→remote222"),  # 查不到
        _push("2026-12-07T08:02:00", "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"),
    ]
    result = pj.audit(rows, [b, a])
    assert [e["local"] for e in result["push_without_commit"]] == ["deadbee"]
    assert [c["short"] for c in result["commit_without_push"]] == ["bbbbbbb"]
    assert len(result["no_sha"]) == 1
    assert result["ok"] is False


def test_audit_splits_legacy_before_cutoff():
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T01:00:00", "直连推送成功 beef123→r1"),   # 旧链，查不到
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r2"),   # 能查到 → cutoff
        _push("2026-12-07T03:00:00", "直连推送成功 cafe123→r3"),   # 新链缺口
    ]
    result = pj.audit(rows, [a])
    assert result["cutoff"] == "2026-12-07T02:00:00"
    assert [e["local"] for e in result["legacy_push"]] == ["beef123"]
    assert [e["local"] for e in result["post_cutoff_push"]] == ["cafe123"]
    assert result["ok"] is False
    assert result["strict_ok"] is False


def test_audit_legacy_and_nosha_do_not_block_default_rc():
    """q-367：旧链与无 sha 只报告；默认 ok=True，strict_ok=False。"""
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T01:00:00", "直连推送成功 beef123→r1"),
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r2"),
        _push("2026-12-07T03:00:00", "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"),
    ]
    result = pj.audit(rows, [a])
    assert result["post_cutoff_push"] == []
    assert result["commit_without_push"] == []
    assert result["ok"] is True           # 默认口径：旧链/无 sha 不拦
    assert result["strict_ok"] is False   # --strict 口径仍不通过


def test_main_legacy_only_rc0_strict_rc1(tmp_path, monkeypatch):
    """端到端退出码：旧链-only 得 0，加 --strict 得 1（monkeypatch 掉 git_log，不碰真仓库）。"""
    import json

    a = _commit("aaaaaaa")
    journal = tmp_path / "journal.jsonl"
    rows = [
        _push("2026-12-07T01:00:00", "直连推送成功 beef123→r1"),
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r2"),
        _push("2026-12-07T03:00:00", "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"),
    ]
    journal.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                       encoding="utf-8")
    monkeypatch.setattr(pj, "git_log", lambda *args, **kwargs: [a])
    md = tmp_path / "audit.md"
    argv = ["--journal", str(journal), "--repo", str(tmp_path), "--md-out", str(md)]

    assert pj.main(argv) == 0
    text = md.read_text(encoding="utf-8")
    assert "默认口径 PASS" in text and "--strict 口径 FAIL" in text
    assert "退出码口径" in text

    assert pj.main(argv + ["--strict"]) == 1


def test_audit_clean_case_is_ok():
    a, b = _commit("aaaaaaa"), _commit("bbbbbbb", ["aaaaaaa" + "0" * 33])
    rows = [_push("2026-12-07T02:00:00", "直连推送成功 bbbbbbb→r1")]
    result = pj.audit(rows, [b, a])
    assert result["push_without_commit"] == []
    assert result["commit_without_push"] == []
    assert result["no_sha"] == []
    assert result["ok"] is True


def test_render_has_three_lists_and_counts():
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T01:00:00", "直连推送成功 beef123→r1"),
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r2"),
        _push("2026-12-07T03:00:00", "直连推送成功 local ? / remote ?（拿不到 origin 仓库名）"),
        _push("2026-12-07T04:00:00", "直连推送成功 aaaaaaa→r3（tree 不一致）"),
    ]
    result = pj.audit(rows, [a])
    text = pj.render(result, bad_lines=1, journal_path="data/logs/journal.jsonl",
                     now="2026-12-07T08:40:00+08:00")
    assert "有 push 无 commit" in text and "有 commit 无 push" in text
    assert "成功但没记 sha" in text and "tree 不一致" in text
    assert "旧链（重写前）" in text
    assert "坏行 1" in text


def test_source_triage_foreign_host_is_not_a_gap():
    """外机推送：host 不是本机 → foreign 附表，不进 post_cutoff_push，默认 ok。"""
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        _push("2026-12-07T03:00:00", "直连推送成功 local cafe1234 → remote cafe1234（tree 一致）",
              host="OTHER-PC-02"),
    ]
    result = pj.audit(rows, [a])
    assert [e["local"] for e in result["foreign_push"]] == ["cafe1234"]
    assert result["post_cutoff_push"] == []
    assert result["ok"] is True
    assert result["strict_ok"] is False      # --strict 不看分诊，仍是缺口


def test_source_triage_foreign_repo_field_is_not_a_gap():
    """同机但 repo 字段指另一个副本 → foreign；repo 指本仓 → 仍按对象库判。"""
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        _push("2026-12-07T03:00:00", "直连推送成功 local cafe1234 → remote cafe1234（tree 一致）",
              repo="D:/Projects/some_other_clone"),
    ]
    result = pj.audit(rows, [a], repo=ROOT)
    assert [e["local"] for e in result["foreign_push"]] == ["cafe1234"]
    assert result["post_cutoff_push"] == [] and result["ok"] is True


def test_source_triage_detached_object_is_not_a_gap(monkeypatch):
    """本机本仓、对象库里有该 commit 但链上不可达（worktree/副本推送被重写）→ 重写遗留。"""
    a = _commit("aaaaaaa")
    monkeypatch.setattr(pj, "object_presence", lambda repo, shas: {s: True for s in shas})
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        _push("2026-12-07T03:00:00", "直连推送成功 local 944a490e → remote 78ed5182（tree 一致）"),
    ]
    result = pj.audit(rows, [a], repo=ROOT)
    assert [e["local"] for e in result["detached_push"]] == ["944a490e"]
    assert result["post_cutoff_push"] == []
    assert result["ok"] is True


def test_source_triage_true_gap_object_missing_keeps_rc1(monkeypatch, tmp_path):
    """本机本仓、对象库里根本没有这个 sha → 真缺口，audit ok=False 且 main rc=1。"""
    import json

    a = _commit("aaaaaaa")
    monkeypatch.setattr(pj, "object_presence", lambda repo, shas: {s: False for s in shas})
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        _push("2026-12-07T03:00:00", "直连推送成功 local cafe1234 → remote cafe1234（tree 一致）"),
    ]
    result = pj.audit(rows, [a], repo=ROOT)
    assert [e["local"] for e in result["post_cutoff_push"]] == ["cafe1234"]
    assert result["foreign_push"] == [] and result["detached_push"] == []
    assert result["ok"] is False

    journal = tmp_path / "journal.jsonl"
    journal.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                       encoding="utf-8")
    monkeypatch.setattr(pj, "git_log", lambda *args, **kwargs: [a])
    md = tmp_path / "audit.md"
    rc = pj.main(["--journal", str(journal), "--repo", str(ROOT), "--md-out", str(md)])
    assert rc == 1
    assert "真缺口 1" in md.read_text(encoding="utf-8")


def test_source_triage_unattributed_rows_are_listed_not_gaps():
    """整行没有 host/target：无从归属 → 单列，不判缺口。"""
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        {"ts": "2026-12-07T03:00:00", "action": "push",
         "detail": "直连推送成功 local cafe1234 → remote cafe1234（tree 一致）"},
    ]
    result = pj.audit(rows, [a])
    assert [e["local"] for e in result["unattributed_push"]] == ["cafe1234"]
    assert result["post_cutoff_push"] == [] and result["ok"] is True


def test_render_has_foreign_and_detached_tables():
    a = _commit("aaaaaaa")
    rows = [
        _push("2026-12-07T02:00:00", "直连推送成功 aaaaaaa→r1"),
        _push("2026-12-07T03:00:00", "直连推送成功 local cafe1234 → remote cafe1234（tree 一致）",
              host="OTHER-PC-02"),
    ]
    result = pj.audit(rows, [a])
    text = pj.render(result, bad_lines=0, journal_path="data/logs/journal.jsonl",
                     now="2026-12-08T04:20:00+08:00")
    assert "仓外来源附表" in text and "重写遗留" in text and "无来源字段" in text
    assert "外机/外仓（不计缺口）" in text


@pytest.mark.skipif(not pj.DEFAULT_JOURNAL.exists(), reason="journal 未落盘")
@pytest.mark.live
def test_real_journal_audit_new_chain_has_no_gap():
    rows, bad = pj.load_journal()
    commits = pj.git_log(ROOT)
    result = pj.audit(rows, commits, repo=ROOT)
    assert result["success"] and result["pairs"]
    assert result["cutoff"] is not None
    # 新链（cutoff 之后）不允许出现「本机本仓且对象库无此 sha」的真缺口
    assert result["post_cutoff_push"] == []
    # 旧链每条都必须早于 cutoff
    assert all(str(e["ts"]) < result["cutoff"] for e in result["legacy_push"])
    # 「重写遗留」必须是本仓库对象库里真有的 commit（否则就是被分错了缺口）
    if result["detached_push"]:
        presence = pj.object_presence(ROOT, [e["local"] for e in result["detached_push"]])
        assert all(pj.presence_of(presence, e["local"]) is True for e in result["detached_push"])
