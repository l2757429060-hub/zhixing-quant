"""tests/test_gitlock.py — 长持有告警 / 强制回收（q-330）

起因：2026-12-07 08:0x，pid 4580 持 `ops/.git_write.lock` 21 分钟没人知道，
两路 `acquire --wait 600` 全程干等（旧口径 STALE=900s，等满 600 也只打印一行 WAITING）。
验收口径（抄队列，不放宽）：
    构造持锁 400 秒样本 → 能报（WARN，不抢锁）；
    持锁 >600 秒 → 强制回收，acquire 立即成功。

全程 monkeypatch 到临时锁（`gling.LOCK`），绝不碰真实 `ops/.git_write.lock`：
真实锁被测试抢一下，正在提交的 tick 立刻撞 `.git/index.lock`——测试会变成事故。
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_gitlock():
    spec = importlib.util.spec_from_file_location("ops_gitlock_under_test", ROOT / "ops" / "gitlock.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gling = _load_gitlock()


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """临时锁 + 快轮询 + 不写 journal（测试事件不是真实工作，不能污染审计日志）。"""
    monkeypatch.setattr(gling, "LOCK", tmp_path / ".git_write.lock")
    monkeypatch.setattr(gling, "POLL", 0.05)
    monkeypatch.setattr(gling, "_jlog", lambda *a, **k: None)
    gling.SAME_OWNER_WARNED.clear()   # 同号告警的去重集合是模块级，按用例清零才互不串味


def _hold(path: Path, age_seconds: float, pid: int = 424242) -> Path:
    """构造一个「某进程 age_seconds 秒前拿下的锁」（旧格式，无 epoch；用于时间阈值用例）。"""
    at = (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")
    path.write_text(f"{pid} {at}", encoding="utf-8")
    return path


def _hold_normal(path: Path, age_seconds: float, by: str = "") -> Path:
    """构造「当前进程正常持有」的锁：pid 存活且 epoch 对得上，不会被 pid/复用信号误回收。"""
    at = (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")
    epoch = gling._self_epoch()
    rec = f"{os.getpid()} {epoch:.3f} {at}" + (f" {by}" if by else "")
    path.write_text(rec, encoding="utf-8")
    return path


# --- 阈值与语义 -------------------------------------------------------------

def test_thresholds_warn_300_reclaim_600():
    """两档阈值必须是 300 / 600，且告警线在回收线之前。"""
    assert gling.WARN_AT == 300
    assert gling.STALE == 600
    assert gling.WARN_AT < gling.STALE
    # 默认 STALE 不再是 900（q-330 下调的依据写在模块 docstring）
    assert gling.STALE != 900


# --- 验收 1：400 秒持锁能报 -------------------------------------------------

def test_400s_hold_alarms_without_stealing(capsys):
    """持锁 400s：必须报出「pid + 已持有秒数」，但还没到回收线，不许抢。"""
    lock = gling.LOCK
    _hold_normal(lock, 400)
    assert gling.acquire(wait=0) is False, "400s 未到 600s 回收线，不该拿走别人的锁"
    out = capsys.readouterr().out
    assert "WARN" in out
    assert str(os.getpid()) in out and any(f"{s}s" in out for s in ("400", "401")), "告警要把持有者 pid 与已持有秒数打出来"
    assert "600" in out, "告警文案要带上强制回收线，否则看日志的人不知道多久会解锁"
    assert lock.exists()


def test_warn_is_printed_once_per_holder(capsys):
    """等锁期间不能每秒刷屏：同一个持有者只报一次 WARN。"""
    _hold_normal(gling.LOCK, 400)
    assert gling.acquire(wait=1.0, hint_after=0) is False
    out = capsys.readouterr().out
    assert out.count("WARN") == 1, f"WARN 重复刷屏（{out.count('WARN')} 次）"


def test_299s_hold_does_not_alarm(capsys):
    """反向证据：299s 还在正常区间，不该打告警，免得把正常 push 报成事故。"""
    _hold_normal(gling.LOCK, 299)
    assert gling.acquire(wait=0) is False
    out = capsys.readouterr().out
    assert "WARN" not in out


# --- 验收 2：>600 秒强制回收，acquire 立即成功 -------------------------------------

def test_700s_hold_is_reclaimed_and_acquire_succeeds_immediately(capsys):
    """持锁 700s：强制回收，同一调用必须立刻拿到锁（不 sleep、不重试整轮）。"""
    lock = gling.LOCK
    _hold(lock, 700)
    t0 = time.perf_counter()
    assert gling.acquire(wait=0) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"强制回收后拿锁耗时 {elapsed:.2f}s，不是立即成功"
    out = capsys.readouterr().out
    assert "RECLAIM" in out and any(f"{s}s" in out for s in ("700", "701")) and "600" in out
    assert str(os.getppid()) in lock.read_text(encoding="utf-8"), "回收后锁记录的持有者应是当前常驻进程（ppid）"
    gling.release()


def test_waiter_reclaims_when_lock_crosses_reclaim_line(capsys):
    """第二路 acquire 在锁越过 600s 时必须自动回收，而不是等满自己的 --wait。"""
    _hold(gling.LOCK, 601)
    t0 = time.perf_counter()
    assert gling.acquire(wait=30) is True
    assert time.perf_counter() - t0 < 2.0, "越过回收线后还在干等，等于旧行为没改"
    assert "RECLAIM" in capsys.readouterr().out
    gling.release()


# --- 正常锁不许被误抢 -------------------------------------------------------

def test_fresh_lock_is_not_reclaimed():
    """刚拿下的锁不能被当僵尸抢走，否则两路同时 commit 直接踩 index。"""
    _hold_normal(gling.LOCK, 0)
    assert gling._stale("test") is False
    assert gling.acquire(wait=0) is False


# --- 手动入口 / status ------------------------------------------------------

def test_manual_reclaim_ignores_age(capsys):
    """人手确认持锁异常时，reclaim 不看年龄直接回收。"""
    _hold(gling.LOCK, 30)
    assert gling.reclaim(by="q-330") is True
    assert not gling.LOCK.exists()
    assert "RECLAIM" in capsys.readouterr().out


def test_reclaim_on_free_lock_is_noop(capsys):
    assert gling.reclaim(by="q-330") is True
    assert "FREE" in capsys.readouterr().out


def test_status_reports_thresholds(capsys):
    """status 要能一眼看出「正常 / 已告警 / 该回收」，而不是只给一个秒数。"""
    _hold(gling.LOCK, 400)
    assert gling.status() == 0
    out = capsys.readouterr().out
    assert "已持有" in out and "300" in out and "600" in out
    assert "告警" in out

    _hold(gling.LOCK, 700)
    gling.status()
    assert "回收" in capsys.readouterr().out


# --- 归属校验：谁能放锁（q-425） --------------------------------------------
# 起因：2026-12-07 10:54，tick:q-417 在 gitlock 等锁超时后拿 release 把别人（pid 7416）
# 持有的锁放了；另一路 tick 的 commit 于是裸奔进共享索引（`.git/index.lock` 撞车）。
# 锁是跨命令持有的（拿锁进程早已退出），判归属只能靠 acquire 时写下的 `--by`。

def _hold_owned(path: Path, by: str, age_seconds: float = 1.0, pid: int = 424242) -> Path:
    """构造「pid 在 age_seconds 前以 --by 拿下」的锁记录（三字段）。"""
    at = (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")
    path.write_text(f"{pid} {at} {by}", encoding="utf-8")
    return path


def test_acquire_records_owner_in_lock_file():
    """acquire 必须把 --by 写进锁记录，否则 release 无从判断归属。"""
    assert gling.acquire(wait=0, by="q-001") is True
    parts = gling.LOCK.read_text(encoding="utf-8").split()
    # 新格式：<pid> <epoch> <iso> <owner>
    assert len(parts) == 4 and parts[3] == "q-001"
    assert gling._holder_owner() == "q-001"
    gling.release(by="q-001")


def test_release_by_same_owner_is_allowed(capsys):
    """同一路 tick 的下一句命令代放（pid 不同）必须放得掉，否则收尾永远卡锁。"""
    _hold_owned(gling.LOCK, "q-001")
    assert gling.release(by="q-001") is True
    assert not gling.LOCK.exists()
    assert gling.RELEASE_REFUSED is False
    assert "RELEASED" in capsys.readouterr().out


def test_release_by_other_owner_is_refused(tmp_path, monkeypatch, capsys):
    """非持锁者代放 → 拒绝、锁还在、journal 留一条 warn、CLI rc=2。"""
    events: list[tuple[str, str, str]] = []
    monkeypatch.setattr(gling, "_jlog",
                        lambda action, detail, by="": events.append((action, detail, by)))
    _hold_owned(gling.LOCK, "q-001")

    assert gling.release(by="q-999") is False
    assert gling.RELEASE_REFUSED is True
    assert gling.LOCK.exists(), "被拒时绝不能把别人的锁放掉"
    assert events and events[0][0] == "warn" and "q-001" in events[0][1]
    assert "REFUSED" in capsys.readouterr().out

    assert gling.main(["release", "--by", "q-999"]) == 2
    assert gling.LOCK.exists()


def test_legacy_lock_without_owner_is_releasable(capsys):
    """旧锁（只有 pid + 时间，没记 owner）不能一刀切拒绝：放行并打印说明。"""
    _hold(gling.LOCK, 1)
    assert gling._holder_owner() == ""
    assert gling.release(by="q-999") is True
    assert "旧锁" in capsys.readouterr().out


def test_manual_release_without_by_is_allowed(capsys):
    """人手动 release（不署名）不拦，但要打印「锁属谁」；tick_commit 兜底同理。"""
    _hold_owned(gling.LOCK, "q-001")
    assert gling.release() is True
    assert "未署名" in capsys.readouterr().out


def test_stale_reclaim_ignores_ownership():
    """归属校验不改变僵尸判定：持锁 700s 的锁照样按时间回收，acquire 立即成功。"""
    _hold_owned(gling.LOCK, "q-001", age_seconds=700)
    assert gling.acquire(wait=0, by="q-002") is True
    assert gling._holder_owner() == "q-002"
    gling.release(by="q-002")


# --- 死锁三态判定（2026-12-07 升级） ----------------------------------------
# 诊断三态：pid 不存在（告警态，不单独自动回收）/ epoch 不符 pid 复用（可自动回收）/
# 持锁超 STALE（可自动回收）；正常持有不可回收。

def test_deadlock_pid_missing_is_advisory_not_auto_reclaimed():
    """场景 1：pid 不在进程表 → 判为 pid_missing 告警态，但不单独自动抢锁。

    跨命令持锁 + Windows 探测误判都会把正常锁误杀；pid 缺失只诊断，等 STALE 超时或
    人确认后 `reclaim --by`。
    """
    at = gling.now_iso()
    gling.LOCK.write_text(f"999999 {gling._self_epoch():.3f} {at} q-dead", encoding="utf-8")
    diag = gling._diagnose()
    assert diag["state"] == "pid_missing"
    assert diag["reason"] is not None and "不在进程表" in diag["reason"]
    assert diag["reclaimable"] is False
    assert gling._deadlock_reason() is None, "pid 缺失不进入自动回收口径"
    assert gling.acquire(wait=0) is False, "不能仅凭 pid 缺失抢走别人的锁"
    assert gling.LOCK.exists()


def _hold_epoch_mismatch(path: Path, age_seconds: float, by: str = "") -> Path:
    """构造「pid 存活但 epoch 对不上」的锁：pid 用当前进程，epoch 记成 10000 秒前的真实值。

    q-503 起 epoch 0/缺失按「未知」处理，所以这里必须给一个真实量级的错误 epoch，
    模拟「pid 被另一个进程复用」而不是「采集失败」。
    """
    at = (datetime.now() - timedelta(seconds=age_seconds)).isoformat(timespec="seconds")
    fake_epoch = max(1.0, gling._self_epoch() - 10000.0)
    path.write_text(f"{os.getpid()} {fake_epoch:.3f} {at}" + (f" {by}" if by else ""), encoding="utf-8")
    return path


def test_deadlock_epoch_mismatch_pid_reused_is_reclaimable():
    """场景 2：pid 存活但 epoch 对不上，且已持过 WARN_AT 宽限 → 可回收（q-503 收紧口径）。"""
    _hold_epoch_mismatch(gling.LOCK, 400)
    diag = gling._diagnose()
    assert diag["state"] == "pid_reused" and diag["reclaimable"] is True
    why = gling._deadlock_reason()
    assert why is not None and "复用" in why and "epoch" in why
    assert gling.acquire(wait=0) is True
    gling.release()


def test_deadlock_epoch_mismatch_within_grace_is_advisory_only():
    """q-503 验收①：pid 复用但在 300s 宽限内 → 只告警不抢，否则一次 epoch 误读就能抢走活锁。"""
    _hold_epoch_mismatch(gling.LOCK, 30, by="q-alive")
    diag = gling._diagnose()
    assert diag["state"] == "pid_reused_young"
    assert diag["reclaimable"] is False
    assert gling._deadlock_reason() is None
    assert gling.acquire(wait=0) is False, "宽限期内不能接管"
    assert gling.LOCK.exists()
    assert gling._holder_owner() == "q-alive", "抢不走就不能改归属"


def test_dead_pid_fresh_lock_is_waited_not_taken(monkeypatch, capsys):
    """q-503 验收②：持锁的父进程已退出（pid 不在进程表）但 age<600s → 必须等待/超时，不许接管。

    这是本锁最容易被误杀的场景：acquire 子进程写完即退出，真正持锁的是同一路 tick 的
    后续命令，pid 探测不到是常态，不是「持有者死了」的证据。
    """
    events: list[tuple[str, str, str]] = []
    monkeypatch.setattr(gling, "_jlog", lambda action, detail, by="": events.append((action, detail, by)))
    at = (datetime.now() - timedelta(seconds=120)).isoformat(timespec="seconds")
    gling.LOCK.write_text(f"999999 {at} q-dead", encoding="utf-8")
    assert gling._diagnose()["state"] == "pid_missing"
    assert gling._stale("test") is False
    assert gling.acquire(wait=0) is False
    assert gling.LOCK.exists(), "age<600s 的 pid 缺失锁不许被抢"
    assert [e for e in events if e[0] == "gitlock_reclaim"] == [], "journal 不得记 gitlock_reclaim"
    assert "RECLAIM" not in capsys.readouterr().out


def test_dead_pid_aged_lock_is_reclaimed_by_time_not_by_pid(monkeypatch, capsys):
    """q-503 验收②/③：age>600s 才按**时间**回收，理由必须是 STALE 而不是「持有者已退出」。"""
    events: list[tuple[str, str, str]] = []
    monkeypatch.setattr(gling, "_jlog", lambda action, detail, by="": events.append((action, detail, by)))
    at = (datetime.now() - timedelta(seconds=700)).isoformat(timespec="seconds")
    gling.LOCK.write_text(f"999999 {at} q-dead", encoding="utf-8")
    assert gling.acquire(wait=0, by="q-503") is True
    out = capsys.readouterr().out
    assert "RECLAIM" in out and "600" in out
    assert "不在进程表" not in out and "已退出" not in out, "回收理由只能是超时，不能是 pid 缺失"
    reclaims = [e for e in events if e[0] == "gitlock_reclaim"]
    assert len(reclaims) == 1 and "600" in reclaims[0][1]
    gling.release(by="q-503")


def test_lock_without_epoch_is_unknown_not_reused(monkeypatch):
    """q-503 根因回归：acquire 探测不到 epoch 时不写 0.000；读侧把缺失当未知，不判 pid 复用。"""
    monkeypatch.setattr(gling, "_self_epoch", lambda pid=None: 0.0)
    assert gling.acquire(wait=0, by="q-503") is True
    parts = gling.LOCK.read_text(encoding="utf-8").split()
    assert len(parts) == 3 and parts[2] == "q-503", f"epoch 未知时不该写 0.000：{parts}"
    # 恢复真实探测后，同一把锁的 epoch 是未知而不是「1970 年」→ 不能判复用
    monkeypatch.setattr(gling, "_self_epoch", lambda pid=None: 4330000000.0)
    diag = gling._diagnose()
    assert diag["state"] == "healthy" and diag["reclaimable"] is False
    assert gling.acquire(wait=0, by="q-999") is False, "自己持有、epoch 未知的锁不许被当复用抢走"
    gling.release(by="q-503")


def test_normal_hold_is_not_reclaimable():
    """场景 3：pid 存活且 epoch 一致、持锁时长正常 → 不可回收。"""
    _hold_normal(gling.LOCK, 5)
    diag = gling._diagnose()
    assert diag["state"] == "healthy" and diag["reclaimable"] is False
    assert gling._deadlock_reason() is None
    assert gling.acquire(wait=0) is False


def test_status_shows_holder_pid_age_owner_and_self_marker(capsys):
    """status 要打出 pid、已持有时长、归属与本线标记、判定结论。"""
    _hold_normal(gling.LOCK, 3, by="q-074")
    assert gling.status(by="q-074") == 0
    out = capsys.readouterr().out
    assert str(os.getpid()) in out
    assert "已持有" in out
    assert "本线" in out and "q-074" in out
    assert "正常持有" in out


def test_status_free_lock_reports_history(capsys):
    """无锁时 status 仍可读等待历史；有历史时打印近 10 次等待与撞锁数。"""
    gling._history_push(True, 0.4, "q-1", 2)
    gling._history_push(False, 1.2, "q-2", 5)
    assert gling.status() == 0
    out = capsys.readouterr().out
    assert "FREE" in out and "等待" in out and "撞锁" in out

# --- 等待期：分段进度 / 让位建议 / 真实等待计时（q-468） --------------------
# 起因：2026-12-07 12:0x，8 路并行下多路 `acquire --wait 600` 全程干等，等待期只打一行
# WAITING；而 sidecar 的「等待时长」是 perf_counter 减 time.time 的负数（-1796566671 秒），
# 「被锁吃掉多少有效工时」根本无从统计。验收：等待/超时/回收三路径都要有断言。

def test_history_wait_is_real_non_negative_seconds():
    """等待时长必须记真实秒数（回归 perf_counter 与 time.time 混用记成负数）。"""
    _hold_normal(gling.LOCK, 0)      # 有人正常持有 → 本路只能等
    t0 = time.perf_counter()
    assert gling.acquire(wait=0.5, progress_every=0) is False
    elapsed = time.perf_counter() - t0
    hist = gling._history_load()
    assert hist[-1]["ok"] is False
    assert hist[-1]["wait"] >= 0, f"等待时长记成负数：{hist[-1]['wait']}"
    assert hist[-1]["wait"] <= elapsed + 0.5, f"等待时长 {hist[-1]['wait']}s 与实测 {elapsed:.2f}s 不符"


def test_wait_prints_segmented_progress(capsys):
    """等待期每 20s（测试里 0.5s）一行：已等/上限/剩余/持有者/撞锁，不再只剩一行 WAITING。"""
    _hold_normal(gling.LOCK, 0)
    assert gling.acquire(wait=1.5, hint_after=0, progress_every=0.5) is False
    out = capsys.readouterr().out
    assert out.count("WAITING 已等") >= 2, f"等待期没有分段进度：{out}"
    assert "上限" in out and "剩 " in out
    assert str(os.getpid()) in out, "进度行要带持有者 pid"


def test_yield_hint_prints_and_journals_at_top_line(capsys, monkeypatch):
    """等到让位线（测试里 0.5s）要打 YIELD 一次、写 journal `gitlock_wait`，且带 --by 归属。"""
    events: list[tuple[str, str, str]] = []
    monkeypatch.setattr(gling, "_jlog",
                        lambda action, detail, by="": events.append((action, detail, by)))
    _hold_normal(gling.LOCK, 0, by="q-001")
    assert gling.acquire(wait=1.2, hint_after=0, progress_every=0, yield_at=0.5, by="q-468") is False
    out = capsys.readouterr().out
    assert out.count("YIELD") == 1, f"让位建议应只打一次：{out}"
    assert "--wait" in out
    waits = [e for e in events if e[0] == "gitlock_wait"]
    assert waits, "到了让位线必须写 journal（否则事后查不出干等过多久）"
    assert waits[0][2] == "q-468", "journal 要能归属到具体一路"


def test_timeout_by_wait_zero_has_no_yield_noise(capsys):
    """--wait 0（只试一次）不许打让位噪音：还没等就没让位可言。"""
    _hold_normal(gling.LOCK, 0)
    assert gling.acquire(wait=0, progress_every=0, yield_at=0) is False
    out = capsys.readouterr().out
    assert "TIMEOUT" in out and "YIELD" not in out


# --- 机器可读口径（q-515）：status/list --json --------------------------------
# 起因：同一份锁文本被三处各解析一遍——patrol 当 JSON 读（json.loads 必然失败，pid 恒 None）、
# board 按字节偏移取列（q-503 epoch 列可选后就错位）、tick 只打中文。
# 验收：--json 的 stdout 必须能直接 json.loads；字段与 _diagnose() 同源；
# 坏行/缺文件不抛异常；秒级互斥锁不混进来被误当死锁。

def _json_out(capsys) -> dict:
    """收 stdout 并断言「只有一行 JSON」——混进任何人类可读文本，调用方就解析不了。"""
    out = capsys.readouterr().out
    assert out.count("\n") == 1, f"--json 只许输出一行 JSON，实际：{out!r}"
    return json.loads(out)


def test_status_json_free_is_clean_and_parseable(capsys):
    """无锁时 JSON 里不许出现 -1 这种假 pid/假 age，调用方据 held 就能判空。"""
    assert gling.status(as_json=True) == 0
    data = _json_out(capsys)
    assert data["schema"] == gling.LOCK_JSON_SCHEMA
    assert data["held"] is False and data["state"] == "free"
    assert data["pid"] is None and data["owner"] is None and data["age"] is None
    assert data["reclaimable"] is False and data["reason"] is None
    assert data["thresholds"] == {"warn_at": 300, "stale": 600}
    assert data["history"]["count"] == 0 and data["history"]["last"] is None


def test_status_json_healthy_reports_owner_age_and_no_reclaim(capsys):
    """正常持有：owner 与本线标记一次给全，reclaimable=False 就是「别抢」的答案。"""
    _hold_normal(gling.LOCK, 100, by="q-515")
    assert gling.status(by="q-515", as_json=True) == 0
    data = _json_out(capsys)
    assert data["state"] == "healthy" and data["reclaimable"] is False
    assert data["owner"] == "q-515" and data["owner_is_self"] is True
    assert 98 <= data["age"] <= 105, f"age 口径不对：{data['age']}"
    assert data["alive"] is True and data["pid_is_self"] is True
    assert data["reason"] is None


def test_status_json_stale_is_reclaimable_with_reason(capsys):
    """超 STALE：state=stale、reclaimable=True，reason 里要能直接读到年龄与阈值。"""
    _hold(gling.LOCK, 700)
    gling.status(as_json=True)
    data = _json_out(capsys)
    assert data["state"] == "stale" and data["reclaimable"] is True
    assert data["reason"] and "600" in data["reason"]
    # 年龄是浮点秒，reason 里按 int 截断（700.x → 700），用 JSON 的 age 反查而不是硬编码 700
    assert f"{data['age']:.0f}" in data["reason"] and data["age"] >= 700


def test_status_json_reports_history_summary(capsys):
    """等待历史给 count/max_wait/yield_ge/collisions/last，让看板不用自己读 sidecar。"""
    gling._history_push(True, 130.0, "q-1", 3)
    gling._history_push(False, 12.5, "q-2", 1)
    gling.status(as_json=True)
    hist = _json_out(capsys)["history"]
    assert hist["count"] == 2 and hist["max_wait"] == 130.0 and hist["yield_ge"] == 1
    assert hist["collisions"] == 4
    assert hist["last"]["by"] == "q-2" and hist["last"]["ok"] is False


def test_status_json_state_matches_diagnose(capsys):
    """JSON 的 state/reclaimable 必须与 _diagnose() 同源，不许另立一套判定。"""
    for age, expect in ((0, "healthy"), (700, "stale")):
        gling.LOCK.unlink(missing_ok=True)
        _hold_normal(gling.LOCK, age)
        gling.status(as_json=True)
        data = _json_out(capsys)
        assert data["state"] == expect, f"age={age} 期望 {expect}，JSON 给 {data['state']}"
        assert data["reclaimable"] == (expect == "stale")
        assert data["state"] == gling._diagnose()["state"]


def test_list_json_enumerates_and_survives_bad_records(capsys, tmp_path):
    """list 要列全已知锁、跳过秒级互斥锁；坏行/只有 pid 的派工器锁都不许抛异常。"""
    _hold(gling.LOCK, 700)                                   # 本路的写锁（tmp 内）
    (tmp_path / ".dispatcher.lock").write_text("5964", encoding="utf-8")   # 只有 pid
    (tmp_path / "weird.lock").write_text("这不是锁记录\n", encoding="utf-8")
    (tmp_path / ".board.lock").write_text("deadbeef", encoding="utf-8")    # 毫秒级互斥
    assert gling.main(["list", "--json"]) == 0
    data = _json_out(capsys)
    names = [lk["name"] for lk in data["locks"]]
    assert data["count"] == len(data["locks"]) == 3
    assert ".git_write.lock" in names and ".dispatcher.lock" in names and "weird.lock" in names
    assert ".board.lock" not in names, "秒级互斥锁列进来会被误当死锁"
    assert data["excluded"] == [".board.lock"]
    git = next(lk for lk in data["locks"] if lk["name"] == ".git_write.lock")
    assert git["kind"] == "git_write" and git["diagnosed"] is True
    assert git["reclaimable"] is True and git["state"] == "stale" and git["age"] >= 700
    weird = next(lk for lk in data["locks"] if lk["name"] == "weird.lock")
    assert weird["held"] is False and weird["state"] == "unparseable" and weird["pid"] is None
    disp = next(lk for lk in data["locks"] if lk["name"] == ".dispatcher.lock")
    assert disp["pid"] == 5964 and disp["diagnosed"] is False and disp["reclaimable"] is False


def test_list_json_on_empty_dir_is_empty_not_error(capsys):
    """一个锁都没有时给空数组，不抛异常（巡检冷启动会碰到）。"""
    assert gling.main(["list", "--json"]) == 0
    data = _json_out(capsys)
    assert data["locks"] == [] and data["count"] == 0


def test_list_text_mode_says_why_it_skips_transient_lock(capsys, tmp_path):
    """人类可读模式也要说清「跳过了谁、为什么」，否则看板上少一个锁没人知道。"""
    (tmp_path / ".board.lock").write_text("deadbeef", encoding="utf-8")
    assert gling.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "NO_LOCKS" in out and ".board.lock" in out


# --- reap 触发的立即收锁（q-580） -------------------------------------------
#
# pid_missing「只报不抢」管的是「没有死亡证据时别猜」；reap 判死带着进程树 +
# 二次确认的硬证据，所以可以立即收。下面钉死「谁算这一路」「什么时候才动手」。

def test_reclaim_dead_holder_by_owner_clears_lock():
    """owner 同任务号 + 持有者探死 → 当场收（跨命令持有下 holder pid ≠ 槽位 pid 也认）。"""
    _hold_owned(gling.LOCK, "q-515", age_seconds=0.0, pid=28144)
    res = gling.reclaim_dead_holder(4242, task="q-515", probe=lambda pid: False)
    assert res["action"] == "reclaimed" and res["matched_by"] == "owner"
    assert not gling.LOCK.exists()


def test_reclaim_dead_holder_refuses_live_holder():
    """持有者仍然存活（正常跨命令持有）→ 一律不动，哪怕 owner 对得上。"""
    _hold_owned(gling.LOCK, "q-515", age_seconds=0.0, pid=28144)
    res = gling.reclaim_dead_holder(4242, task="q-515", probe=lambda pid: True)
    assert res["action"] == "alive"
    assert gling.LOCK.exists()


def test_reclaim_dead_holder_unknown_probe_falls_back_to_stale():
    """探测不可用 = 没有死亡证据 → 退回旧口径（等 STALE / 人确认后 reclaim），不许抢。"""
    _hold_owned(gling.LOCK, "q-515", age_seconds=0.0, pid=28144)
    res = gling.reclaim_dead_holder(4242, task="q-515", probe=lambda pid: None)
    assert res["action"] == "unknown"
    assert gling.LOCK.exists()


def test_reclaim_dead_holder_leaves_other_task_lock():
    """别的任务握着、且 pid 也对不上 → not_ours，别人的锁一个字节都不许动。"""
    _hold_owned(gling.LOCK, "q-600", age_seconds=0.0, pid=55555)
    res = gling.reclaim_dead_holder(28144, task="q-515", probe=lambda pid: False)
    assert res["action"] == "not_ours"
    assert gling.LOCK.exists()


def test_reclaim_dead_holder_noop_when_free():
    res = gling.reclaim_dead_holder(28144, task="q-515", probe=lambda pid: False)
    assert res["action"] == "free" and res["ok"] is True


def test_reclaim_dead_holder_journal_carries_task_pid_trigger(monkeypatch):
    """journal 必须带 task / pid / trigger=reap——事后查「谁在什么时候收了谁的锁」全靠它。"""
    rows: list[tuple] = []
    monkeypatch.setattr(gling, "_jlog",
                        lambda action, detail, by="": rows.append((action, detail, by)))
    _hold_owned(gling.LOCK, "q-515", age_seconds=0.0, pid=28144)
    gling.reclaim_dead_holder(4242, task="q-515", trigger="reap", by="dispatcher",
                              probe=lambda pid: False)
    assert len(rows) == 1
    action, detail, by = rows[0]
    assert action == "gitlock_reclaim" and by == "dispatcher"
    assert "pid 28144" in detail and "task=q-515" in detail and "trigger=reap" in detail


def test_reclaim_dead_cli_returns_zero_and_clears(capsys):
    """CLI 入口给 dispatcher / 人工用：rc=0，且 stdout 只有一行 JSON（不许混人类可读文本）。"""
    _hold_owned(gling.LOCK, "q-515", age_seconds=0.0, pid=28144)
    real_probe = gling._pid_probe
    gling._pid_probe = lambda pid: (False, None)
    try:
        assert gling.main(["reclaim-dead", "--pid", "28144", "--task", "q-515",
                           "--trigger", "reap", "--by", "q-580"]) == 0
    finally:
        gling._pid_probe = real_probe
    data = _json_out(capsys)
    assert data["action"] == "reclaimed" and data["trigger"] == "reap"
    assert not gling.LOCK.exists()


# --- 同号双跑告警（q-599） ---------------------------------------------------
#
# 8 路并行时最常见的一种「假等待」：acquire --by q-0xx 撞上 owner 也是 q-0xx 的锁
# （本路忘了 release / 同号两个进程并跑）。锁不会被别人放，排队只能等 STALE。
# 要求：一撞上就 WARN + journal gitlock_same_owner（owner/pid/已持有秒数），且不抢锁。

def test_same_owner_lock_warns_and_journals(capsys, monkeypatch):
    """同 owner 第二次 acquire：必须 WARN（不许静默排队）+ journal 带 owner/pid/已持有秒数。

    q-825 起，同号锁只在「持有者仍活 / 探活未知」时走这条只报不抢的路径；
    424242 是假 pid，必须显式把探活钉成「活」，否则会被新口径按死 pid 直接回收。
    """
    rows: list[tuple] = []
    monkeypatch.setattr(gling, "_jlog",
                        lambda action, detail, by="": rows.append((action, detail, by)))
    monkeypatch.setattr(gling, "_pid_probe", lambda pid: (True, None))   # 持有者仍活（epoch 未知）
    _hold_owned(gling.LOCK, "q-599", age_seconds=12.0, pid=424242)
    assert gling.acquire(wait=0, by="q-599") is False, "同号活锁也不许抢，只报不抢"
    out = capsys.readouterr().out
    assert "同号双跑" in out and "q-599" in out
    assert "424242" in out and any(f"{s}s" in out for s in ("12", "13")), "告警要带 pid 与已持有秒数"
    assert "release" in out, "告警要给处置建议，否则看日志的人还是照旧干等"
    assert gling.LOCK.exists(), "只报不抢：锁还在"
    acts = [r for r in rows if r[0] == "gitlock_same_owner"]
    assert len(acts) == 1, f"journal gitlock_same_owner 条数 {len(acts)}，应恰好 1"
    detail, by = acts[0][1], acts[0][2]
    assert "owner=q-599" in detail and "424242" in detail
    assert any(f"{s}s" in detail for s in ("12", "13")), "detail 要带已持有秒数"
    assert by == "q-599"


def test_other_owner_lock_does_not_trigger_same_owner_warn(capsys, monkeypatch):
    """反向证据：别人（q-600）握着锁时不许报同号告警——那会掩盖真实的争用。"""
    rows: list[tuple] = []
    monkeypatch.setattr(gling, "_jlog",
                        lambda action, detail, by="": rows.append((action, detail, by)))
    _hold_owned(gling.LOCK, "q-600", age_seconds=12.0, pid=424242)
    assert gling.acquire(wait=0, by="q-599") is False
    out = capsys.readouterr().out
    assert "同号" not in out
    assert not [r for r in rows if r[0] == "gitlock_same_owner"]


def test_same_owner_warn_is_once_per_lock_during_wait(capsys, monkeypatch):
    """等锁期间同一把同号锁只报一次，不随轮询每秒刷屏（q-825 后限定为活锁场景）。"""
    monkeypatch.setattr(gling, "_pid_probe", lambda pid: (True, None))
    _hold_owned(gling.LOCK, "q-599", age_seconds=5.0, pid=424242)
    assert gling.acquire(wait=1.0, by="q-599", hint_after=0, progress_every=0) is False
    out = capsys.readouterr().out
    assert out.count("同号双跑") == 1, f"同号告警刷屏（{out.count('同号双跑')} 次）"


def test_same_owner_lock_still_reclaimed_by_stale(capsys, monkeypatch):
    """阈值口径不动：同号**活**锁持满 STALE 600s 仍按原逻辑回收，acquire 立即成功。

    死 pid 那条已被 q-825 提前到首次碰撞（不等 STALE）；这里专门钉住「活锁仍按 600s」。
    """
    monkeypatch.setattr(gling, "_pid_probe", lambda pid: (True, None))
    _hold_owned(gling.LOCK, "q-599", age_seconds=700.0, pid=424242)
    assert gling.acquire(wait=0, by="q-599") is True
    out = capsys.readouterr().out
    assert "RECLAIM" in out and "600" in out
    gling.release(by="q-599")


def test_status_json_exposes_same_owner(capsys):
    """status --json 增 same_owner：本次 --by 与锁 owner 相同才 True，看板据此区分自锁/他锁。"""
    epoch = gling._self_epoch()
    at = datetime.now().isoformat(timespec="seconds")
    gling.LOCK.write_text(f"{os.getpid()} {epoch:.3f} {at} q-599", encoding="utf-8")
    assert gling.main(["status", "--json", "--by", "q-599"]) == 0
    mine = _json_out(capsys)
    assert mine["same_owner"] is True and mine["owner"] == "q-599"
    assert gling.main(["status", "--json", "--by", "q-600"]) == 0
    other = _json_out(capsys)
    assert other["same_owner"] is False and other["owner"] == "q-599"


