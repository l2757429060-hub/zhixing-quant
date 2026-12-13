"""tests/test_journal_dedup_grain_audit.py — q-585 粗键吞行体检的守门测试。

锁定四件结论本身，而不是脚本能跑：
1) 收口行里的统计句自己带 ｜（`期间又 39 次｜x40`），拆分必须靠 `｜首条 ` 锚点；
2) 细键认「问题实例」：同分类词、任务号不同 = 不同问题；只差秒数/pid = 同一条；
3) 重放能把「纯重复」（组内一种细键）与「吞行」（组内多种细键）分开，
   且 `lost_distinct` 就是被并掉的独立问题数；
4) 生产有收口行 + 同键多细键 + 被吞数 ≥ alarm 三条齐了才 rc=1。

全部样本合成在 tmp，不读生产 journal、不写 dedup.json、不碰 ops/journal.py 的行为。
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.journal_dedup_grain_audit import (
    audit,
    fine_key,
    load_journal_module,
    main,
    parse_summary,
    render,
)

MOD = load_journal_module()


def _rec(detail: str, actor: str = "dispatcher:5964", action: str = "warn",
         target: str = "") -> dict:
    return {"actor": actor, "action": action, "target": target, "detail": detail}


def _journal(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def _warn(ts: str, detail: str, actor: str = "dispatcher:5964") -> dict:
    return {"ts": ts, "actor": actor, "task": "", "action": "warn", "target": "",
            "detail": detail, "pid": 0, "host": "tmp"}


def _summary(ts: str, count: int, first_ts: str, first_detail: str,
             actor: str = "dispatcher:5964") -> dict:
    return _warn(ts, f"同一问题窗内共 {count} 条（期间又 {count - 1} 次｜x{count}）已合并"
                     f"｜首条 {first_ts}｜{first_detail}", actor=actor)


def test_parse_summary_handles_pipe_inside_stats() -> None:
    detail = ("同一问题窗内共 40 条（期间又 39 次｜x40）已合并"
              "｜首条 2026-12-07T13:12:20｜reconcile｜q-496 已 done，移除陈旧槽位")
    assert parse_summary(detail) == (40, "2026-12-07T13:12:20", "reconcile｜q-496 已 done，移除陈旧槽位")
    assert parse_summary("reconcile｜q-496 已 done") is None


def test_fine_key_separates_tasks_but_not_pids() -> None:
    a = fine_key(_rec("reconcile｜q-496 已 done（pid 27316 为启动外壳）"), MOD)
    b = fine_key(_rec("reconcile｜q-513 已 done（pid 25484 为启动外壳）"), MOD)
    assert a != b, "两个不同任务的 reconcile 是不同问题实例"

    c = fine_key(_rec("stop 文件陈旧 1200s（超 900s），已清除"), MOD)
    d = fine_key(_rec("stop 文件陈旧 1201s（超 900s），已清除"), MOD)
    assert c == d, "只差秒数的同一条消息不该被记成两个问题"

    # 派工器每个进程 pid 不同，但家族归一后同一个键；tick 各任务不合并
    e = fine_key(_rec("reconcile｜q-496 已 done", actor="dispatcher:111"), MOD)
    f = fine_key(_rec("reconcile｜q-496 已 done", actor="dispatcher:222"), MOD)
    assert e == f
    g = fine_key(_rec("reconcile｜q-496 已 done", actor="tick:q-1"), MOD)
    h = fine_key(_rec("reconcile｜q-496 已 done", actor="tick:q-2"), MOD)
    assert g != h


def test_replay_splits_dup_from_mixed(tmp_path: Path) -> None:
    rows = [
        # 同一条 stop 消息刷 5 次：纯重复，压掉也不丢信息
        _warn("2026-12-07T10:00:00", "stop 空壳文件视为无效，已清除"),
        _warn("2026-12-07T10:01:00", "stop 空壳文件视为无效，已清除"),
        _warn("2026-12-07T10:02:00", "stop 空壳文件视为无效，已清除"),
        # reconcile 三个不同任务挤在 30 分钟内：粗键会并成一行，只留 q-1
        _warn("2026-12-07T10:10:00", "reconcile｜q-1 已 done，移除陈旧槽位"),
        _warn("2026-12-07T10:20:00", "reconcile｜q-2 已 done，移除陈旧槽位"),
        _warn("2026-12-07T10:30:00", "reconcile｜q-3 已 done，移除陈旧槽位"),
    ]
    path = _journal(tmp_path / "journal.jsonl", rows)
    stat = audit(path, MOD, window=1800)
    rp = stat["replay"]
    assert rp["events"] == 6
    assert rp["lines"] == 4                      # 每个合并组 = 首条 1 行 + 到期收口 1 行
    assert rp["suppressed"] == 4                 # 6 条事件里只有 2 条当上了窗口首条
    assert rp["dup_only_groups"] == 1
    assert rp["dup_only_events"] == 3
    assert rp["mixed_groups"] == 1
    assert rp["mixed_events"] == 3
    assert rp["lost_distinct"] == 2               # q-2 / q-3 从 journal 里消失
    assert rp["lost_never_first"] == 2


def test_windows_apart_do_not_merge(tmp_path: Path) -> None:
    rows = [
        _warn("2026-12-07T10:00:00", "reconcile｜q-1 已 done，移除陈旧槽位"),
        _warn("2026-12-07T11:00:00", "reconcile｜q-2 已 done，移除陈旧槽位"),
    ]
    path = _journal(tmp_path / "journal.jsonl", rows)
    rp = audit(path, MOD, window=1800)["replay"]
    assert rp["mixed_groups"] == 0 and rp["lost_distinct"] == 0


def test_production_swallow_and_alarm(tmp_path: Path) -> None:
    rows = [
        _warn("2026-12-07T10:10:00", "reconcile｜q-1 已 done，移除陈旧槽位"),
        _warn("2026-12-07T11:00:00", "reconcile｜q-2 已 done，移除陈旧槽位"),
        _summary("2026-12-07T11:10:00", 40, "2026-12-07T10:10:00", "reconcile｜q-1 已 done，移除陈旧槽位"),
    ]
    path = _journal(tmp_path / "journal.jsonl", rows)
    stat = audit(path, MOD, window=1800)
    prod = stat["production"]
    assert prod["summaries"] == 1
    assert prod["swallowed"] == 39
    assert prod["rows"][0]["coarse"] == "dispatcher|warn|detail:reconcile"
    assert prod["mixed_proof"] == 1, "同一键当天还有 q-2 这种不同 detail，能证明确实并了不同问题"
    assert "已吞行" in render(stat, alarm=10)

    assert main(["--journal", str(path), "--window", "1800", "--alarm", "10", "--json"]) == 1
    # 低于报警线只报告不报警：同样的证据，alarm 抬到 40 就 rc=0
    assert main(["--journal", str(path), "--window", "1800", "--alarm", "40", "--json"]) == 0


def test_empty_journal_is_quiet(tmp_path: Path) -> None:
    path = _journal(tmp_path / "journal.jsonl", [])
    stat = audit(path, MOD, window=1800)
    assert stat["production"]["summaries"] == 0
    assert stat["replay"]["lost_distinct"] == 0
    assert main(["--journal", str(path), "--window", "1800", "--json"]) == 0
