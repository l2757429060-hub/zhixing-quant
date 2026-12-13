"""tests/test_dispatcher_warn_audit.py — dispatcher warn 空 target 三档口径（q-570）

只跑合成样本（tmp 下写 jsonl），不读生产 journal、不写 journal、不碰队列与 git。
覆盖：
    - 归一化：遮时间戳/裸数字，保留任务号（不同任务不算同一指纹）
    - 家族切分、对象引用（q-xxx / *.lock / b-xxx）
    - 冷却窗口边界：间隔 == cooldown 仍同一段，cooldown+1 才切段
    - 三档判定：带 target / 同指纹重复→心跳 / 一次性且对象在别处当过 target→真丢 / 其余→其他
    - 同 actor 家族对照（family_with_target）先于对象比对生效
    - target_scope=actor 与 global 的差异
    - 端到端：合成 journal → 计数、放大倍数、无 ts 行单列
    - 退出码：无 target_lost → 0，有 → 2；--json schema=1
    - 红线：脚本源码不含写盘/删除/子进程
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import dispatcher_warn_audit as D  # noqa: E402

BASE = datetime(2026, 12, 7, 11, 0, 0)


def rec(*, ts=None, actor="dispatcher:2300", detail="", target="", action="warn", pid=2300):
    return {
        "ts": (ts or BASE).isoformat(timespec="seconds"),
        "actor": actor,
        "task": "",
        "action": action,
        "target": target,
        "detail": detail,
        "pid": pid,
        "host": "DESKTOP-XXXXXXX",
    }


def journal(path: Path, rows, *, append_bad: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if append_bad:
        text += "not-json-at-all\n"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- 归一化 / 切分


def test_normalize_masks_numbers_keeps_task_ids():
    a = D.normalize_detail("reconcile｜队列在跑 q-444 但槽位缺记（pid=1234, source=queue）")
    b = D.normalize_detail("reconcile｜队列在跑 q-444 但槽位缺记（pid=5678, source=queue）")
    c = D.normalize_detail("reconcile｜队列在跑 q-449 但槽位缺记（pid=null, source=queue）")
    assert a == b                      # pid 不同、指纹相同
    assert a != c                      # 任务号不同必须是不同指纹
    # 时间戳也遮掉，合并收口行不会因时间不同而炸成多个指纹
    t1 = D.normalize_detail("已合并｜首条 2026-12-07T13:12:20｜reconcile｜q-496 已 done")
    t2 = D.normalize_detail("已合并｜首条 2026-12-07T14:12:20｜reconcile｜q-496 已 done")
    assert t1 == t2


def test_normalize_collects_task_ids_in_order():
    ids: list[str] = []
    D.normalize_detail("派出 q-427，实际认领 q-428", ids)
    assert ids == ["q-427", "q-428"]


def test_family_and_object_refs():
    assert D.family_of("reconcile｜队列在跑 q-444") == "reconcile"
    assert D.family_of("slot_task_mismatch｜派出 q-1，实际认领 无") == "slot_task_mismatch"
    refs = D.object_refs("锁属 q-554，请求者 m-main-L（pid 15276），文件 ops/.git_write.lock")
    assert "q-554" in refs
    assert "ops/.git_write.lock" in refs
    assert "b-351" in D.object_refs("供给断档：b-351 现状 status=done")


def test_burst_stats_boundary_exactly_cooldown_is_same_burst():
    t0 = BASE
    at_boundary = [t0, t0 + timedelta(seconds=1800)]
    over = [t0, t0 + timedelta(seconds=1801)]
    s = D.burst_stats(at_boundary, 1800)
    assert s["bursts"] == 1 and s["max_run"] == 2      # 间隔 == cooldown 不分段
    s = D.burst_stats(over, 1800)
    assert s["bursts"] == 2 and s["max_run"] == 1      # 超过 1 秒才切段
    s = D.burst_stats([], 1800)
    assert s["bursts"] == 0 and s["max_run"] == 0


def test_burst_stats_splits_three_bursts():
    t0 = BASE
    stamps = [t0, t0 + timedelta(seconds=5), t0 + timedelta(seconds=10),
              t0 + timedelta(seconds=5000), t0 + timedelta(seconds=5005)]
    s = D.burst_stats(stamps, 1800)
    assert s["bursts"] == 2
    assert s["max_run"] == 3


# ---------------------------------------------------------------- 三档判定


def _safe_ts(raw):
    try:
        return D.datetime.fromisoformat(str(raw))
    except ValueError:
        return None


def _audit(rows, *, cooldown=1800, scope="actor"):
    return D.audit(rows, cooldown_sec=cooldown, parse_ts=_safe_ts, target_scope=scope)


def test_with_target_goes_to_its_own_bucket():
    out = _audit([rec(detail="gitlock_release_refused", target="ops/.git_write.lock")])
    assert out["buckets"]["with_target"]["lines"] == 1
    assert out["buckets"]["heartbeat"]["lines"] == 0
    assert out["buckets"]["target_lost"]["lines"] == 0


def test_repeated_same_fingerprint_is_heartbeat():
    rows = [rec(ts=BASE + timedelta(seconds=5 * i),
                detail="reconcile｜队列在跑 q-444 但槽位缺记，已补登（pid=null, source=queue）")
            for i in range(10)]
    out = _audit(rows)
    assert out["buckets"]["heartbeat"]["lines"] == 10
    assert out["buckets"]["heartbeat"]["groups"] == 1
    assert out["buckets"]["target_lost"]["lines"] == 0


def test_repeat_outside_cooldown_is_not_heartbeat():
    """两条相同告警相隔 > cooldown：不是重复刷屏，各算一次性事实（对象可识别 → 真丢）。"""
    rows = [rec(action="launch", detail="派出 q-444", target="q-444"),
            rec(ts=BASE, detail="slot_task_mismatch｜派出 q-444，实际认领 无"),
            rec(ts=BASE + timedelta(seconds=1801), detail="slot_task_mismatch｜派出 q-444，实际认领 无")]
    out = _audit(rows)
    assert out["buckets"]["heartbeat"]["lines"] == 0
    assert out["buckets"]["target_lost"]["lines"] == 2     # 两条各算一次，都不是重复


def test_family_sibling_with_target_marks_target_lost():
    """同 actor 同家族有人带 target → 说明该路径支持 target，这一条是写丢了。"""
    rows = [
        rec(detail="额度熔断：连续 2 次额度类失败（最后 q-301 rc=1）", target="q-301", pid=30204),
        rec(detail="额度熔断：连续 2 次额度类失败（最后 q-555 rc=1）", target="", pid=30204),
    ]
    out = _audit(rows)
    assert out["buckets"]["target_lost"]["lines"] == 1
    assert out["buckets"]["with_target"]["lines"] == 1


def test_object_ref_in_actor_targets_marks_target_lost():
    rows = [
        rec(action="launch", detail="派出 q-470", target="q-470"),
        rec(detail="slot_task_mismatch｜派出 q-470，实际认领 无（q-470 现由 tick:q-469 拿着）"),
    ]
    out = _audit(rows)
    assert out["buckets"]["target_lost"]["lines"] == 1


def test_unique_warn_without_known_object_is_other():
    rows = [rec(detail="派工器多开/归属冲突：多开 2 个实例（root=1）")]
    out = _audit(rows)
    assert out["buckets"]["other"]["lines"] == 1
    assert out["buckets"]["target_lost"]["lines"] == 0


def test_target_scope_actor_vs_global():
    """对象只在**别的** actor 里当过 target：默认口径算「其他」，global 口径算真丢。"""
    rows = [
        rec(actor="dispatcher:2300", action="launch", detail="派出 q-444", target="q-444"),
        rec(actor="dispatcher:5964", detail="slot_task_mismatch｜派出 q-444，实际认领 无"),
    ]
    narrow = _audit(rows, scope="actor")
    wide = _audit(rows, scope="global")
    assert narrow["buckets"]["target_lost"]["lines"] == 0
    assert narrow["buckets"]["other"]["lines"] == 1
    assert wide["buckets"]["target_lost"]["lines"] == 1


def test_amplification_and_untimed_rows():
    rows = [rec(ts=BASE + timedelta(seconds=5 * i), detail="reconcile｜槽位缺记 q-444") for i in range(8)]
    rows.append({**rec(detail="reconcile｜槽位缺记 q-444"), "ts": "broken-ts"})
    out = _audit(rows)
    assert out["untimed_lines"] == 1                     # 无 ts 不参与分段，单列
    assert out["total_lines"] == 8
    assert out["unique_fingerprints"] == 1
    assert out["amplification"] == 8.0


# ---------------------------------------------------------------- 端到端 / 退出码


def test_main_exit_zero_when_only_heartbeat(tmp_path):
    path = journal(tmp_path / "j.jsonl",
                   [rec(ts=BASE + timedelta(seconds=5 * i), detail="reconcile｜槽位缺记 q-444")
                    for i in range(20)])
    assert D.main(["--journal", str(path)]) == 0


def test_main_exit_two_when_target_lost(tmp_path):
    rows = [rec(action="launch", detail="派出 q-470", target="q-470"),
            rec(detail="slot_task_mismatch｜派出 q-470，实际认领 无")]
    path = journal(tmp_path / "j.jsonl", rows, append_bad=True)
    assert D.main(["--journal", str(path)]) == 2


def test_main_json_schema_and_bad_lines(tmp_path, capsys):
    rows = [rec(detail="reconcile｜槽位缺记 q-444")]
    path = journal(tmp_path / "j.jsonl", rows, append_bad=True)
    rc = D.main(["--journal", str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload["schema"] == 1
    assert payload["bad_lines"] == 1
    assert payload["buckets"]["heartbeat"]["lines"] == 0
    assert isinstance(payload["groups"][0]["refs"], list)
    assert "stamps" not in payload["groups"][0]


def test_main_rejects_nonpositive_cooldown(tmp_path):
    path = journal(tmp_path / "j.jsonl", [rec(detail="x")])
    assert D.main(["--journal", str(path), "--cooldown", "0"]) == 1


def test_since_until_window(tmp_path):
    rows = [rec(ts=BASE, detail="reconcile｜槽位缺记 q-444"),
            rec(ts=BASE + timedelta(hours=3), detail="reconcile｜槽位缺记 q-444")]
    path = journal(tmp_path / "j.jsonl", rows)
    rc = D.main(["--journal", str(path), "--since", (BASE + timedelta(hours=1)).isoformat(),
                 "--until", (BASE + timedelta(hours=4)).isoformat()])
    assert rc == 0                                       # 窗口内只剩一条，不构成心跳


def test_cli_runs_and_is_read_only_on_tmp_journal(tmp_path):
    path = journal(tmp_path / "j.jsonl", [rec(detail="reconcile｜槽位缺记 q-444")])
    before = path.read_bytes()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dispatcher_warn_audit.py"),
                    "--journal", str(path)], capture_output=True, text=True, check=False)
    assert path.read_bytes() == before


def test_source_has_no_writes_or_subprocess():
    src = (ROOT / "scripts" / "dispatcher_warn_audit.py").read_text(encoding="utf-8")
    body = src.split('"""', 2)[-1]        # 去掉模块 docstring（里面会引用 journal.py 的用法）
    banned = re.compile(r"\.write_text\(|\.write_bytes\(|os\.remove\(|\.unlink\(|shutil\.rmtree|"
                        r"subprocess|Popen\(|ops/journal")
    assert not banned.search(body), "审计脚本必须只读：不许写盘/删除/起子进程/调 journal.py"
    assert "journal.jsonl" in src
