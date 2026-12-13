"""tests/test_lock_stale_reclaim_audit.py — q-651 僵死写锁回收审计单测。

覆盖：① 同路 pid 分散度（每次一个新 pid = 探测不可信）；② 一路一个 pid = 可信；
③ 等锁占预算只按「等待段 max」计一次，不重复累加；④ 副本演练三例都不误抢、
且只有证据路径能收僵死锁；⑤ 演练不碰真实 `ops/.git_write.lock`；⑥ 阈值建议在
pid 假阳性时不给 pid_missing 开快收；⑦ 端到端渲染不崩、结论行齐全。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from scripts.lock_stale_reclaim_audit import (
    ROOT,
    budget_share,
    collect,
    drill,
    holder_pid_spread,
    recommend,
    render_markdown,
)


def acq(ts: str, pid: int, actor: str = "tick:q-1") -> dict:
    return {"ts": ts, "actor": actor, "action": "gitlock", "target": "ops/.git_write.lock",
            "detail": f"拿到写锁（holder pid {pid}）", "pid": pid}


def bul(ts: str, pid: int, actor: str = "tick:q-1") -> dict:
    return {"ts": ts, "actor": actor, "action": "gitunlock", "target": "ops/.git_write.lock",
            "detail": f"释放写锁（代放者 pid {pid} → {pid + 1}，owner q-1）", "pid": pid + 1}


def test_pid_spread_per_command_shell_is_unreliable():
    """每次 acquire 换一个 holder pid → ratio 1.0，pid 探测判为不可信。"""
    rows = [acq(f"2026-12-07T10:0{i}:00", 100 + i) for i in range(5)]
    s = holder_pid_spread(rows)
    assert s["tick_acquires"] == 5
    assert s["tick_distinct_pid"] == 5
    assert s["ratio"] == 1.0
    assert s["pid_probe_reliable"] is False


def test_pid_spread_single_pid_is_reliable():
    """一路五次 acquire 都是同一个 holder pid → 父外壳常驻，探测可信。"""
    rows = [acq(f"2026-12-07T10:0{i}:00", 777) for i in range(5)]
    s = holder_pid_spread(rows)
    assert s["tick_distinct_pid"] == 1
    assert s["tick_ratio"] == 0.2
    assert s["pid_probe_reliable"] is True


def test_budget_share_counts_episode_once():
    """同一次等待既有 YIELD 又有 TIMEOUT：按段内 max 记，不把两行相加。"""
    waits = {
        "episodes": [{"by": "q-1", "events": [{"wait": 120, "kind": "yield"},
                                              {"wait": 180, "kind": "timeout"}]},
                     {"by": "q-2", "events": [{"wait": 60, "kind": "yield"}]}],
        "events": [{"wait": 120, "kind": "yield"}, {"wait": 180, "kind": "timeout"},
                   {"wait": 60, "kind": "yield"}],
        "by_kind": {"yield": 2, "timeout": 1},
        "waiters": 2,
        "median_wait": 120,
    }
    b = budget_share(waits, budget_s=2400)
    assert b["lane_seconds"] == 240          # 180 + 60，不是 360
    assert b["worst"][0] == ("q-1", round(180 / 2400, 4))
    assert b["timeouts"] == 1
    assert b["overall_share"] == round(240 / 4800, 4)


def test_drill_three_cases_named_and_no_live_steal():
    d = drill()
    names = {c["case"]: c for c in d["cases"]}
    assert {"alive", "dead", "nopid"} <= set(names)
    assert names["alive"]["state"] == "healthy" and names["alive"]["reclaimable"] is False
    assert names["dead"]["state"] == "pid_missing"
    assert names["nopid"]["pid"] == -1 and names["nopid"]["state"] == "pid_missing"
    # 三例都不许被 acquire 顺手抢掉（pid_missing 只告警是设计）
    assert d["misfire"] == [] and d["ok"] is True
    assert names["alive"]["acquire_stole_it"] is False
    assert names["dead"]["acquire_stole_it"] is False
    # 僵死锁只走证据路径
    assert names["dead"]["evidence_action"] == "reclaimed"
    # 活持有者：证据路径也不动
    assert names["alive"]["evidence_action"] == "alive"


def test_drill_leaves_real_lock_untouched():
    """演练全在临时副本里跑：真实写锁的内容与 mtime 前后一模一样。"""
    real = ROOT / "ops" / ".git_write.lock"
    before = (real.read_text(encoding="utf-8", errors="replace") if real.exists() else None,
              real.stat().st_mtime if real.exists() else None)
    drill()
    time.sleep(0.05)
    after = (real.read_text(encoding="utf-8", errors="replace") if real.exists() else None,
             real.stat().st_mtime if real.exists() else None)
    assert before == after, "演练动了真实 ops/.git_write.lock"


def test_recommend_refuses_pid_missing_fast_path():
    holds = {"p50": 2.0, "p90": 75.0, "p99": 255.0, "max": 600.0,
             "legit_p99": 255.0, "legit_max": 242.0}
    spread = {"tick_acquires": 472, "tick_distinct_pid": 468, "tick_ratio": 0.992,
              "pid_probe_reliable": False}
    budget = {"max_wait": 601, "timeouts": 62}
    rec = recommend(holds, spread, budget, {"WARN_AT": 300, "STALE": 600})
    assert rec["proposed"]["pid_missing_fast_reclaim"] is False
    assert rec["proposed"]["stale"] == 600          # 242s 正常持有 → 600s 余量够，不动
    assert rec["proposed"]["warn_at"] >= 110        # p90*1.5，比现行 300 只会更高
    assert "只告警" in rec["verdict"]


def test_end_to_end_render(tmp_path: Path):
    """一条最小 journal：2 次 acquire/1 release、1 次等锁、1 次 reclaim，渲染不崩且结论齐。"""
    path = tmp_path / "journal.jsonl"
    rows = [
        acq("2026-12-07T18:00:00", 101),
        bul("2026-12-07T18:00:02", 101),
        acq("2026-12-07T18:01:00", 102),
        {"ts": "2026-12-07T18:02:30", "actor": "tick:q-1", "action": "gitlock_wait",
         "target": "ops/.git_write.lock",
         "detail": "等锁 90s 建议让位（持有者 pid 102 已持有 90s，撞锁 30 次）"},
        {"ts": "2026-12-07T18:03:00", "actor": "tick:q-2", "action": "gitlock_reclaim",
         "target": "ops/.git_write.lock",
         "detail": "强制回收写锁（pid 102，pid 102 不在进程表（持有者已退出），触发场景 acquire）"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n坏行\n",
                    encoding="utf-8")
    s = collect(path, [])
    assert s["rows"] == 5 and s["bad_lines"] == 1
    assert s["holds"]["count"] >= 1
    assert s["reclaim"]["profile"]["pid_missing"] == 1
    assert s["budget"]["max_wait"] == 90
    md = render_markdown(s, drill())
    for key in ("## 结论", "## 一、持锁分布", "## 二、等锁占 tick 预算",
                "## 三、回收原因构成", "## 四、阈值建议", "## 五、副本演练", "点名清单"):
        assert key in md
    assert str(datetime.now().year) in md
