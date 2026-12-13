"""tests/test_journal.py — 统一工作日志（谁、什么时候、干了什么）

用户 2026-12-06 的硬要求：工作必须留痕。这里是那道闸门的回归：
append-only、按 actor 归属、必经路径自动写、写失败不许把主流程带崩。
"""

from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_under_test", "ops/journal.py")
q = _load("ops_queue_journal_under_test", "ops/queue.py")


def test_write_and_read_roundtrip(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    rec = jn.write({"action": "commit", "detail": "ced2bdb 真并行",
                    "actor": "tick:q-065", "task": "q-065"}, p)
    assert rec["action"] == "commit"
    rows = jn.read_all(p)
    assert len(rows) == 1 and rows[0]["actor"] == "tick:q-065"
    assert rows[0]["ts"] and rows[0]["pid"] > 0


def test_actor_prefers_cli_then_env(monkeypatch):
    monkeypatch.setenv(jn.ACTOR_ENV, "tick:q-070")
    assert jn.actor(None) == "tick:q-070"
    assert jn.actor("mainagent") == "mainagent"
    monkeypatch.delenv(jn.ACTOR_ENV, raising=False)
    assert jn.actor(None) == "manual"


def test_each_line_is_independent_json(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    for i in range(3):
        jn.write({"action": "note", "detail": f"第 {i} 条", "actor": "a"}, p)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    for ln in lines:
        assert json.loads(ln)["actor"] == "a"


def test_broken_line_does_not_break_reader(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    jn.write({"action": "note", "detail": "好的"}, p)
    with p.open("a", encoding="utf-8") as fh:
        fh.write("这不是 JSON\n")
    rows = jn.read_all(p)
    assert len(rows) == 1 and rows[0]["detail"] == "好的"


def test_detail_is_truncated(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    jn.write({"action": "note", "detail": "x" * (jn.MAX_DETAIL + 200)}, p)
    assert len(jn.read_all(p)[0]["detail"]) == jn.MAX_DETAIL


def test_write_failure_never_raises(tmp_path: Path, monkeypatch):
    """日志写不进去（磁盘满/杀软占用）不该把正在干活的 tick 带崩。"""
    boom = tmp_path / "nodir" / "j.jsonl"

    def explode(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "mkdir", explode)
    rec = jn.write({"action": "note", "detail": "x"}, boom)
    assert rec["action"] == "note"  # 返回记录，不抛


def test_queue_流转_自动写journal(tmp_path: Path, monkeypatch):
    """queue 的 claim/done/fail/add/progress 是必经路径——任一被调用都要落一条。"""
    p = tmp_path / "j.jsonl"
    monkeypatch.setattr(jn, "ARCHIVE", p)
    monkeypatch.setattr(q, "_JOURNAL", jn)  # 注入已指向 tmp 的模块，别污染真实 journal
    monkeypatch.delenv(jn.ACTOR_ENV, raising=False)
    q.jlog("done", "q-070 做完", "q-070")
    rows = jn.read_all(p)
    assert len(rows) == 1
    assert rows[0]["action"] == "done" and rows[0]["target"] == "q-070"
    assert rows[0]["actor"] == "manual"


def test_queue_带actor环境时自动署名(monkeypatch, tmp_path: Path):
    p = tmp_path / "j.jsonl"
    monkeypatch.setattr(jn, "ARCHIVE", p)
    monkeypatch.setattr(q, "_JOURNAL", jn)
    monkeypatch.setenv(jn.ACTOR_ENV, "tick:q-072")
    monkeypatch.setenv(jn.TASK_ENV, "q-072")
    q.jlog("claim", "领走", "q-072")
    row = jn.read_all(p)[0]
    assert row["actor"] == "tick:q-072" and row["task"] == "q-072"


def test_自报tick前缀_被规范化(monkeypatch, tmp_path: Path):
    """tick 自报成 `--by tick-q082` 时，别在日志里出现 tick-q082 这种脏身份。"""
    p = tmp_path / "j.jsonl"
    monkeypatch.setattr(jn, "ARCHIVE", p)
    monkeypatch.setattr(q, "_JOURNAL", jn)
    q.jlog("claim", "领走", "q-094", by="tick-q082")
    row = jn.read_all(p)[0]
    assert row["actor"] == "tick:q082" and row["task"] == "q082"

    q.jlog("done", "收工", "q-094", by="tick:q-094")
    row2 = jn.read_all(p)[1]
    assert row2["actor"] == "tick:q-094" and row2["task"] == "q-094"


def test_cli_log_and_tail(tmp_path: Path, capsys):
    p = str(tmp_path / "j.jsonl")
    assert jn.main(["--path", p, "log", "--action", "push", "--detail", "OK", "--actor", "mainagent"]) == 0
    assert "JOURNAL" in capsys.readouterr().out
    assert jn.main(["--path", p, "tail", "--n", "1"]) == 0
    out = capsys.readouterr().out
    assert "push" in out and "mainagent" in out


def test_cli_stats_groups_by_actor(tmp_path: Path, capsys):
    p = str(tmp_path / "j.jsonl")
    jn.main(["--path", p, "log", "--action", "commit", "--detail", "a", "--actor", "tick:q-070"])
    jn.main(["--path", p, "log", "--action", "commit", "--detail", "b", "--actor", "tick:q-070"])
    jn.main(["--path", p, "log", "--action", "push", "--detail", "c", "--actor", "mainagent"])
    capsys.readouterr()
    assert jn.main(["--path", p, "stats"]) == 0
    out = capsys.readouterr().out
    assert "tick:q-070" in out and "mainagent" in out and "3 条事件" in out


# --- q-356：并发追加被劈成两半（第 2147 行）的回归 ----------------------------

CHILD = '''
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("journal_child", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out, tag = Path(sys.argv[2]), sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 100
for i in range(n):
    mod.write({"action": "note", "detail": f"{tag}-{i}:" + "x" * 160,
               "actor": tag, "task": ""}, out)
'''


def test_两进程各写100行_全部可解析(tmp_path: Path):
    """复现现场：8 路 tick 同时追加，一行被劈成两截（前半 + 尾截）。

    修法（ops/journal.py）：跨进程锁 + 整行 bytes 单次 os.write。
    验收：200 行一行不少、一行不劈，坏行 0。
    """
    import subprocess
    import sys

    out = tmp_path / "journal.jsonl"
    script = tmp_path / "writer.py"
    script.write_text(CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), tag])
             for tag in ("alpha", "beta")]
    for proc in procs:
        assert proc.wait(timeout=120) == 0

    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 200, f"期望 200 行，实际 {len(lines)}"
    rows = [json.loads(ln) for ln in lines]  # 有一行被劈就直接抛
    assert sum(r["actor"] == "alpha" for r in rows) == 100
    assert sum(r["actor"] == "beta" for r in rows) == 100
    assert jn.scan_bad_lines(out) == []


def test_尾行没有换行时先隔离再写_新记录不粘碎片(tmp_path: Path):
    """历史撕裂留下的半截行没有换行；新记录不能被粘上去，坏行也不能留在日志里。

    q-486 起从「补一个换行」升级为「搬到 corrupt 文件 + 截掉」：补换行只是让碎片
    独立成行，任何按行 json.loads 的审计照样每次都红；搬走之后日志本身保持纯合法
    JSONL，碎片原文进 `<journal>.corrupt.jsonl`，不丢数据。
    """
    p = tmp_path / "j.jsonl"
    p.write_text('{"ts": "2026-12-07T07:29:54", "actor": "x", "detail": "半截', encoding="utf-8")
    jn.write({"action": "note", "detail": "新的"}, p)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1 and json.loads(lines[0])["detail"] == "新的"
    assert jn.scan_bad_entries(p) == []
    frags = [json.loads(ln) for ln in
             jn.corrupt_path_for(p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(frags) == 1 and frags[0]["kind"] == "tail-fragment"
    assert frags[0]["text"] == '{"ts": "2026-12-07T07:29:54", "actor": "x", "detail": "半截'


def test_锁文件跟着日志文件走(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    jn.write({"action": "note", "detail": "x"}, p)
    assert jn.lock_path_for(p).exists()
    assert jn.lock_path_for(p).name == "j.jsonl.lock"


def test_别人持锁时抢不到且不砸主流程(tmp_path: Path, capsys):
    p = tmp_path / "j.jsonl"
    holder = jn.acquire_lock(jn.lock_path_for(p))
    assert holder is not None
    assert jn.acquire_lock(jn.lock_path_for(p), wait=0.1) is None
    rec = jn.write({"action": "note", "detail": "还是得写进去"}, p)  # 退化路径，不抛
    assert rec["detail"] == "还是得写进去"
    jn._unlock(holder)
    holder.close()
    assert len(jn.read_all(p)) == 1


RAW_CHILD = '''
import importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("journal_raw", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out, tag, n = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
line = (json.dumps({"actor": tag, "detail": "y" * 260, "seq": 0}, ensure_ascii=False) + "\\n").encode()
for _ in range(n):
    mod._append_bytes(out, line)   # 故意不拿锁：只压追加原语本身
'''


def test_八进程各写60行_全部可解析(tmp_path: Path):
    """现场是 8 路 tick 同时追加（2026-12-07T07:29:54 那条就是这么劈的）。

    两进程只是最低门槛；q-376 把压力抬到实际并发度：8 进程 × 60 行 = 480 行，
    一行不丢、一行不劈，且锁文件只有一份（锁跟日志走，不是每进程一把）。
    """
    import subprocess
    import sys

    out = tmp_path / "journal.jsonl"
    script = tmp_path / "writer.py"
    script.write_text(CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    tags = [f"w{i}" for i in range(8)]
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), tag, "60"])
             for tag in tags]
    for proc in procs:
        assert proc.wait(timeout=180) == 0

    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 480, f"期望 480 行，实际 {len(lines)}"
    rows = [json.loads(ln) for ln in lines]
    for tag in tags:
        assert sum(r["actor"] == tag for r in rows) == 60, f"{tag} 行数不对"
    assert jn.scan_bad_lines(out) == []


def test_无锁追加原语_八进程不互相覆盖(tmp_path: Path):
    """真正的病根：Windows 的 CRT `_O_APPEND` 是「先 seek 到末尾再写」。

    两个进程同时 seek 到同一 EOF 就互相覆盖，长度相近时表现为**整行消失**
    （无坏行、无碎片、字节数正好差整行）。所以追加原语必须是内核级
    `CreateFileW(FILE_APPEND_DATA)+WriteFile`，哪怕锁没拿到也不许覆盖。
    这里故意绕开锁，8 进程 × 60 行，一行都不能少。
    """
    import subprocess
    import sys

    out = tmp_path / "raw.jsonl"
    script = tmp_path / "raw_writer.py"
    script.write_text(RAW_CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    tags = [f"r{i}" for i in range(8)]
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), tag, "60"])
             for tag in tags]
    for proc in procs:
        assert proc.wait(timeout=180) == 0

    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 480, f"无锁追加丢了行：期望 480，实际 {len(lines)}"
    rows = [json.loads(ln) for ln in lines]
    for tag in tags:
        assert sum(r["actor"] == tag for r in rows) == 60, f"{tag} 行数不对"


def test_cli_check_坏行返回1(tmp_path: Path, capsys):
    p = tmp_path / "j.jsonl"
    jn.write({"action": "note", "detail": "好的"}, p)
    assert jn.main(["--path", str(p), "check"]) == 0
    with p.open("a", encoding="utf-8") as fh:
        fh.write('t": "DESKTOP-XXXXXXX"}\n')
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 1
    out = capsys.readouterr().out
    assert "坏行 1" in out and "L2" in out
    assert len(jn.scan_bad_lines(p)) == 1


# ------------------------------------------------- 坏行指纹登记（q-377）

BAD_FRAGMENT = 't": "DESKTOP-XXXXXXX"}'  # 2026-12-07T07:29:54 撕裂行的尾截碎片


def _journal_with_bad(tmp_path: Path) -> Path:
    p = tmp_path / "j.jsonl"
    jn.write({"action": "note", "detail": "好的"}, p)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(BAD_FRAGMENT + "\n")
    return p


def test_已登记坏行_check返回0并打印已知数(tmp_path: Path, capsys):
    """登记之后 check 要能当闸门：历史残片只报「已知」，不再每次自检都红。"""
    p = _journal_with_bad(tmp_path)
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 1, "没登记前仍是坏行"

    assert jn.main(["--path", str(p), "mark-bad", "--note", "历史残片"]) == 0
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 0
    out = capsys.readouterr().out
    assert "已知 1/新 0" in out
    assert "[已知]" in out


def test_未登记的新坏行仍然rc1(tmp_path: Path, capsys):
    """登记表不是免死金牌：新增坏行必须立刻拦住。"""
    p = _journal_with_bad(tmp_path)
    jn.main(["--path", str(p), "mark-bad", "--note", "历史残片"])
    with p.open("a", encoding="utf-8") as fh:
        fh.write('{"torn": \n')
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 1
    out = capsys.readouterr().out
    assert "已知 1/新 1" in out and "[新]" in out


def test_mark_bad不改写journal只写登记表(tmp_path: Path):
    p = _journal_with_bad(tmp_path)
    before = p.read_bytes()
    assert jn.main(["--path", str(p), "mark-bad"]) == 0
    assert p.read_bytes() == before, "journal.jsonl 一个字节都不能动"
    registry = tmp_path / "j.known_bad.json"
    assert registry.exists()
    data = json.loads(registry.read_text(encoding="utf-8"))
    assert data["version"] == 1
    entry = data["entries"][0]
    assert entry["sha256"] == hashlib.sha256(BAD_FRAGMENT.encode("utf-8")).hexdigest()
    assert entry["preview"].startswith(BAD_FRAGMENT[:20])


def test_mark_bad按指纹幂等(tmp_path: Path):
    p = _journal_with_bad(tmp_path)
    assert jn.main(["--path", str(p), "mark-bad"]) == 0
    assert jn.main(["--path", str(p), "mark-bad"]) == 0
    data = json.loads((tmp_path / "j.known_bad.json").read_text(encoding="utf-8"))
    assert len(data["entries"]) == 1, "同一条残片登记两次不该变成两条"


def test_匹配只看指纹不看行号(tmp_path: Path, capsys):
    """行号会随新增记录漂移，登记表里的 first_seen_lineno 写错也得照样放行。"""
    p = _journal_with_bad(tmp_path)
    jn.main(["--path", str(p), "mark-bad"])
    registry = tmp_path / "j.known_bad.json"
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["entries"][0]["first_seen_lineno"] = 9999
    registry.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 0


def test_登记表损坏时当空表不放行(tmp_path: Path, capsys):
    p = _journal_with_bad(tmp_path)
    (tmp_path / "j.known_bad.json").write_text("{不是 json", encoding="utf-8")
    capsys.readouterr()
    assert jn.main(["--path", str(p), "check"]) == 1, "坏登记表宁可多报，不可漏报"


def test_登记表路径跟着日志文件走():
    assert jn.known_bad_path(Path("x/journal.jsonl")).name == "journal.known_bad.json"
    assert jn.known_bad_path(Path("x/j.jsonl")).name == "j.known_bad.json"


# ---------------------------------------- 噪声冷却（q-466）：warn/error 洪泛别埋真问题

WARN_CHILD = '''
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("journal_warn_child", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out, tag, n = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for i in range(n):
    mod.write({"action": "warn", "detail": f"flood｜第 {i} 次", "actor": tag, "task": ""}, out)
'''


def test_warn_同一key只落一条_过窗补xN收口行(tmp_path: Path, monkeypatch):
    """q-466 现场：8 路满槽时 30 分钟 2139 条 reconcile/slot warn，真问题全埋在里面。

    验收：同一 (actor, action, target) 窗口内只落第一条；重复只计数，
    过窗后第一条再来之前先补一行 xN 收口，再开新窗口。
    """
    import time

    p = tmp_path / "j.jsonl"
    monkeypatch.setenv(jn.DEDUP_WINDOW_ENV, "1")
    monkeypatch.delenv(jn.DEDUP_ENV, raising=False)
    for i in range(30):
        rec = jn.write({"action": "warn", "detail": f"slot_task_mismatch｜第 {i} 次",
                        "actor": "dispatcher:2300"}, p)
    rows = jn.read_all(p)
    assert len(rows) == 1, f"窗口内应只落一条，实际 {len(rows)}"
    assert rows[0]["detail"].startswith("slot_task_mismatch｜第 0 次")
    assert rec.get("dedup") == "suppressed", "被合并的记录要在返回值上标出来"

    time.sleep(1.2)
    jn.write({"action": "warn", "detail": "slot_task_mismatch｜新窗口第一条",
              "actor": "dispatcher:2300"}, p)
    rows = jn.read_all(p)
    assert len(rows) == 3, f"应为首条 + x30 收口 + 新窗口首条，实际 {len(rows)}"
    assert "x30" in rows[1]["detail"] and rows[1]["action"] == "warn"
    assert rows[2]["detail"] == "slot_task_mismatch｜新窗口第一条"


def test_warn_不同target不合并(tmp_path: Path):
    """target 是分组键的一部分：github:main 与 q-070 各留一条，不许并成一条。"""
    p = tmp_path / "j.jsonl"
    for tgt in ("github:main", "q-070"):
        for _ in range(3):
            jn.write({"action": "warn", "detail": "推送受阻", "target": tgt,
                      "actor": "tick:q-100"}, p)
    rows = jn.read_all(p)
    assert len(rows) == 2
    assert {r["target"] for r in rows} == {"github:main", "q-070"}


def test_warn_target为空时按detail分类词不合并(tmp_path: Path):
    """派工器现场 target=''：只按 (actor,action,target) 冷却会把两类问题埋成一条。"""
    p = tmp_path / "j.jsonl"
    for kind in ("reconcile", "slot_task_mismatch"):
        for i in range(4):
            jn.write({"action": "warn", "detail": f"{kind}｜第 {i} 条",
                      "actor": "dispatcher:2300"}, p)
    rows = jn.read_all(p)
    assert len(rows) == 2
    assert {r["detail"].split("｜", 1)[0] for r in rows} == {"reconcile", "slot_task_mismatch"}


def test_note与commit不受冷却影响(tmp_path: Path):
    """冷却只管 warn/error：留痕主体（claim/done/commit）一条都不能少。"""
    p = tmp_path / "j.jsonl"
    for i in range(5):
        jn.write({"action": "note", "detail": f"第 {i} 条", "actor": "a"}, p)
        jn.write({"action": "commit", "detail": f"第 {i} 次提交", "actor": "a"}, p)
    assert len(jn.read_all(p)) == 10


def test_冷却可以一键关掉(tmp_path: Path, monkeypatch):
    """排障要看原始洪流时 ASTOCK_JOURNAL_DEDUP=off，行为退回改造前（全量落盘）。"""
    p = tmp_path / "j.jsonl"
    monkeypatch.setenv(jn.DEDUP_ENV, "off")
    for i in range(4):
        jn.write({"action": "warn", "detail": f"第 {i} 条", "actor": "dispatcher:2300"}, p)
    assert len(jn.read_all(p)) == 4


def test_冷却状态文件跟着日志文件走(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    jn.write({"action": "warn", "detail": "x", "actor": "a"}, p)
    state = tmp_path / "j.dedup.json"
    assert state.exists(), "冷却状态要和日志同目录，测试路径不许写到生产 journal 旁边"
    assert jn.dedup_path_for(p).name == "j.dedup.json"
    assert jn.dedup_path_for(Path("x/journal.jsonl")).name == "journal.dedup.json"
    data = json.loads(state.read_text(encoding="utf-8"))
    assert data["window"] == jn.DEDUP_WINDOW and isinstance(data["entries"], dict)


def test_stats打印噪声TOP5(tmp_path: Path, capsys):
    """stats 要能直接回答「今天噪声来自谁」：warn/error 按 (actor,action,target) 排 TOP5。"""
    p = tmp_path / "j.jsonl"
    rows = []
    for i in range(3):
        rows.append({"ts": jn.now_iso(), "actor": "dispatcher:2300", "action": "warn",
                     "target": "", "detail": f"reconcile｜{i}"})
    rows.append({"ts": jn.now_iso(), "actor": "push_guard", "action": "error",
                 "target": "github:main", "detail": "推送失败"})
    rows.append({"ts": jn.now_iso(), "actor": "tick:q-070", "action": "commit",
                 "target": "q-070", "detail": "正常活"})
    # 直接落盘原始行：测聚合口径，不经过 write() 的冷却
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    capsys.readouterr()
    assert jn.main(["--path", str(p), "stats"]) == 0
    out = capsys.readouterr().out
    assert "噪声 TOP5" in out and "dispatcher:2300 warn" in out
    assert "75.0%" in out, out


def test_八进程同一warn_只留第一条(tmp_path: Path):
    """并发下冷却也得成立：8 路同时灌同一条 warn，落盘条数不许回到 160 行。"""
    import subprocess
    import sys

    out = tmp_path / "journal.jsonl"
    script = tmp_path / "warn_writer.py"
    script.write_text(WARN_CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    env = {k: v for k, v in os.environ.items()
           if k not in (jn.DEDUP_ENV, jn.DEDUP_WINDOW_ENV)}
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), "tick:q-466", "20"],
                              env=env) for _ in range(8)]
    for proc in procs:
        assert proc.wait(timeout=180) == 0

    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) <= 8, f"160 条同 key warn 应压到个位数，实际 {len(lines)}"
    assert jn.scan_bad_lines(out) == []
    assert all(json.loads(ln)["action"] == "warn" for ln in lines)

