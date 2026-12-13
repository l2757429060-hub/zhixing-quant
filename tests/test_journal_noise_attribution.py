"""tests/test_journal_noise_attribution.py — q-881 噪声归因的守门测试。

锁三档验收口径（外加只读与收口行解析）：
1) 同文重复：同一条 detail 反复落盘 → 重复同文，不当成多个问题；
2) 不同根因：同一冷却键下多种根因 → 必须报「不同根因」，合并窗判 likely/confirmed；
3) 坏行：坏 JSON / 非 dict 只计数不中断；`EVT=` 协议行不是坏行；
4) 只读：审计前后 journal 字节不变，不生成 dedup.json；
5) 收口行解析：统计句里的 ｜ 不能把 inner detail 切坏（含旧措辞）。

全部样本写在 tmp_path，不读生产 journal、不写 dedup.json、不碰 ops/journal.py 行为。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.journal_dedup_audit import load_journal_module
from scripts.journal_noise_attribution import (
    analyze,
    load_journal,
    main,
    parse_summary,
    render,
    root_cause,
    root_fingerprint,
)

MOD = load_journal_module()


def _warn(ts: str, detail: str, *, actor: str = "dispatcher:100",
          target: str = "") -> dict:
    return {"ts": ts, "actor": actor, "task": "", "action": "warn",
            "target": target, "detail": detail, "pid": 100, "host": "tmp"}


def _summary(ts: str, count: int, first_ts: str, inner: str, *,
             actor: str = "dispatcher:100") -> dict:
    return _warn(ts, f"同一问题窗内共 {count} 条（期间又 {count - 1} 次｜x{count}）"
                     f"已合并｜首条 {first_ts}｜{inner}", actor=actor)


def _write(path: Path, rows: list[dict], extra_lines: list[str] | None = None) -> Path:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run(path: Path, **kwargs):
    return analyze(path, day="2026-12-08", window=1800, mod=MOD, **kwargs)


# ---------------------------------------------------------------- 1. 同文重复


def test_same_text_repeats_are_identical_not_many_roots(tmp_path: Path) -> None:
    detail = "reconcile｜队列在跑 q-1 但槽位缺记，已补登（pid=null, source=queue）"
    rows = [_warn("2026-12-08T00:00:00", detail),
            _warn("2026-12-08T00:00:05", detail),
            _warn("2026-12-08T00:00:10", detail)]
    stat = _run(_write(tmp_path / "journal.jsonl", rows))

    assert stat["noise"]["total"] == 3
    assert stat["noise"]["kinds"]["repeated_identical_rows"] == 3
    assert stat["noise"]["kinds"]["multi_root_keys"] == 0
    assert stat["merge"]["windows"] == 0

    group = stat["top_root"][0]
    assert group["rows"] == 3 and group["events"] == 3
    assert group["exact_variants"] == 1
    assert group["kind"] == "重复同文"


# ---------------------------------------------------------------- 2. 不同根因


def test_different_roots_under_one_key_are_reported(tmp_path: Path) -> None:
    done = "reconcile｜q-1 已 done，移除陈旧槽位（pid 30464 为启动外壳，外壳存活不算在跑）"
    pending = ("reconcile｜q-2 队列仍 pending（派出 2s，未到 claim 宽限 240s），"
               "槽位暂留 pending_claim，不重派")
    rows = [
        _warn("2026-12-08T00:00:00", done),
        _summary("2026-12-08T00:30:00", 3, "2026-12-08T00:00:00", done),
        # 同一冷却键的另一种根因，落在下一个窗口：窗口内没有直接证据，但键已知有两种根因。
        _warn("2026-12-08T01:00:00", pending),
    ]
    stat = _run(_write(tmp_path / "journal.jsonl", rows))

    merge = stat["merge"]
    assert merge["windows"] == 1
    window = merge["rows"][0]
    assert window["verdict"] == "likely"
    assert window["key_roots"] == 2
    assert "pending" in window["contrast_sample"]
    assert merge["suppressed_events"] == 2

    key = stat["top_keys"][0]
    assert key["roots"] == 2
    assert key["kind"] == "不同根因"
    assert stat["noise"]["suppressed"] == 2
    # 普通行 2 条 + 收口行折算 2 条 = 4 条有效事件
    assert stat["noise"]["effective_events"] == 4


def test_direct_evidence_requires_same_actor_inside_window(tmp_path: Path) -> None:
    done = "reconcile｜q-1 已 done，移除陈旧槽位（pid 30464 为启动外壳，外壳存活不算在跑）"
    pending = ("reconcile｜q-2 队列仍 pending（派出 2s，未到 claim 宽限 240s），"
               "槽位暂留 pending_claim，不重派")
    rows = [
        _warn("2026-12-08T00:00:00", done, actor="dispatcher:100"),
        _summary("2026-12-08T00:30:00", 3, "2026-12-08T00:00:00", done,
                 actor="dispatcher:100"),
        _warn("2026-12-08T00:10:00", pending, actor="dispatcher:100"),
    ]
    stat = _run(_write(tmp_path / "journal.jsonl", rows))
    window = stat["merge"]["rows"][0]
    assert window["verdict"] == "confirmed"
    assert window["direct_samples"][0]["detail"].startswith("reconcile｜q-2")

    # 换一个 actor 实例：冷却键按家族仍是同一个，但窗口内不再是同一 actor 的直接证据。
    rows[2]["actor"] = "dispatcher:200"
    stat2 = _run(_write(tmp_path / "journal2.jsonl", rows))
    window2 = stat2["merge"]["rows"][0]
    assert window2["verdict"] == "likely"
    assert window2["direct_samples"] == []


# ---------------------------------------------------------------- 3. 坏行 + 只读


def test_bad_lines_and_evt_do_not_break_audit(tmp_path: Path) -> None:
    path = tmp_path / "journal.jsonl"
    path.write_text(
        "\n".join([
            json.dumps(_warn("2026-12-08T00:00:00", "429 换手"), ensure_ascii=False),
            '{"ts": "2026-12-08T00:00:01", "torn": ',
            "EVT=claim id=q-1 at=2026-12-08T00:00:02",
            "[1, 2, 3]",
            "",
        ]) + "\n",
        encoding="utf-8",
    )
    loaded = load_journal(path)
    assert loaded["rows"] and len(loaded["rows"]) == 1
    assert loaded["bad_lines"] == 2          # 坏 JSON + 非 dict
    assert loaded["evt_lines"] == 1          # EVT 协议行不是坏行
    assert len(loaded["bad_samples"]) == 2

    stat = _run(path)
    assert stat["file"]["bad_lines"] == 2
    assert stat["file"]["evt_lines"] == 1
    assert stat["noise"]["total"] == 1
    text = render(stat)
    assert "坏行 2" in text and "EVT 明文 1" in text


def test_audit_is_read_only(tmp_path: Path, capsys) -> None:
    path = _write(tmp_path / "journal.jsonl", [
        _warn("2026-12-08T00:00:00", "429 换手"),
    ])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rc = main(["--journal", str(path), "--date", "2026-12-08", "--json"])
    out = capsys.readouterr().out
    after = hashlib.sha256(path.read_bytes()).hexdigest()

    assert rc == 0
    assert before == after
    assert json.loads(out)["readonly"]["unchanged"] is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["journal.jsonl"]


# ---------------------------------------------------------------- 4. 收口行解析


def test_parse_summary_handles_pipe_inside_stats() -> None:
    detail = ("同一问题窗内共 40 条（期间又 39 次｜x40）已合并"
              "｜首条 2026-12-07T13:12:20｜reconcile｜q-496 已 done，移除陈旧槽位")
    parsed = parse_summary(detail)
    assert parsed == {"count": 40, "first_ts": "2026-12-07T13:12:20",
                      "inner": "reconcile｜q-496 已 done，移除陈旧槽位"}

    old = "窗口内共 975 条（x975）已合并｜首条 2026-12-07T12:14:45｜reconcile｜q-444 已 pending"
    parsed_old = parse_summary(old)
    assert parsed_old and parsed_old["count"] == 975
    assert parsed_old["inner"] == "reconcile｜q-444 已 pending"

    assert parse_summary("reconcile｜q-496 已 done") is None


def test_root_cause_normalizes_parameters_but_not_subtype() -> None:
    a = "reconcile｜q-496 已 done，移除陈旧槽位（pid 27316 为启动外壳，外壳存活不算在跑）"
    b = "reconcile｜q-513 已 done，移除陈旧槽位（pid null 为启动外壳，外壳存活不算在跑）"
    c = "reconcile｜q-513 队列仍 pending（派出 2s），槽位暂留 pending_claim"
    assert root_cause(a) == root_cause(b)
    assert root_cause(a) != root_cause(c)

    rec_a = _warn("2026-12-08T00:00:00", a)
    rec_b = _warn("2026-12-08T00:00:01", b)
    assert root_fingerprint(rec_a) == root_fingerprint(rec_b)

    # 列出 1 个还是 3 个任务号只是规模参数
    one = "口径差｜槽位另有 1 路已派未 claim（q-798）；按较紧的 4/4 判"
    many = "口径差｜槽位另有 3 路已派未 claim（q-880,q-881,q-099）；按较紧的 3/8 判"
    assert root_cause(one) == root_cause(many)

    # 「现由谁拿着」是现场参数，不是新的根因
    bare = "slot_task_mismatch｜派出 q-1，实际认领 无"
    held = "slot_task_mismatch｜派出 q-2，实际认领 无（q-2 现由 tick:q-3 拿着）"
    assert root_cause(bare) == root_cause(held)
