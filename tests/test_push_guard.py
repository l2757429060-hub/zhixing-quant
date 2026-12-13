"""tests/test_push_guard.py — 推送守卫的关闭边界

2026-12-06 真实事故：`--close-only` 用 `taskkill /IM` 把用户手动开的 FlClash 杀了，
整个机器断网 80 分钟。所以这里钉死的不是"能不能关"，而是"**该关谁**"：
默认只关自己拉起的（按 PID），预设实例一律不碰；`--close` 才允许全关。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pg = _load(ROOT / "ops" / "push_guard.py", "push_guard_under_test")


class _FakeProc:
    def __init__(self, pid: int = 4321, alive: bool = True):
        self.pid = pid
        self._alive = alive
        self.terminated = False

    def poll(self):
        return None if self._alive else 0

    def wait(self, timeout: int | None = None):
        self._alive = False
        return 0


class _FakePushProc:
    """模拟推送子进程（Popen 接缝）：stdout 按行产出，hang=True 时一直挂起。"""

    def __init__(self, out: str = "update ref: 200\n", returncode: int = 0, hang: bool = False):
        self._lines = [out] if out else []
        self._rc = returncode
        self._hang = hang
        self.pid = 4321
        self.stdout = iter(self._lines)
        self.returncode = None if hang else returncode
        self.killed = False

    def poll(self):
        return None if self._hang else self._rc

    def wait(self, timeout=None):
        self.killed = True
        return self._rc


def _patch_popen(monkeypatch, proc: _FakePushProc):
    monkeypatch.setattr(pg.subprocess, "Popen", lambda *a, **k: proc)


def test_stop_own_does_nothing_when_no_proc(monkeypatch):
    """没拉起过就什么都不做——绝不允许回退到按映像名强杀。"""
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    pg.stop_own(None)
    assert calls == []


def test_stop_own_kills_by_pid_tree_not_image_name(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    proc = _FakeProc(pid=4321)
    pg.stop_own(proc)
    assert calls and calls[0][:4] == ["taskkill", "/PID", "4321", "/T"]
    assert not any("/IM" in cmd for cmd in calls), "默认路径不许出现按映像名强杀"


def test_stop_all_uses_image_name_only_when_explicit(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    pg.stop_all()
    assert any("/IM" in cmd for cmd in calls)


def test_close_only_is_the_only_gateway_to_stop_all(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    pg.main(["--close-only"])
    assert any("/IM" in cmd for cmd in calls)


def test_default_run_never_calls_stop_all(monkeypatch):
    """默认推一次：不许出现 /IM。这条是事故的直接回归测试。

    q-121 起推送留痕会跑几条只读的 `git rev-parse`（取本地 HEAD/tree），
    所以断言改成「不出现 taskkill /IM」，而不是「一条子进程都不许跑」。
    """
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (True, "already in sync"))
    # q-450 起推送结果要看远端 tree；这条用例只管「默认路径不按映像名强杀」，
    # 所以把分叉自检与 journal 写入口都封掉，避免单测碰真网络/真日志。
    monkeypatch.setattr(pg, "divergence", lambda: {"state": "same", "local_head": LOCAL,
                                                   "remote_head": REMOTE, "error": ""})
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    rc = pg.main([])
    assert rc == 0
    assert not any("/IM" in cmd for cmd in calls), "默认路径不许按映像名强杀 FlClash"


# --- 推送超时 vs 写锁僵尸阈值（b-042）----------------------------------------
# push 是持着 ops/.git_write.lock 做的；超时若与 gitlock.STALE 同量级，
# push 挂满时锁被判僵尸，另一路 tick 抢锁 commit，两次提交交错。


def test_push_timeout_leaves_room_below_gitlock_stale():
    gl = _load(ROOT / "ops" / "gitlock.py", "gitlock_under_push_test")
    assert pg.PUSH_TIMEOUT < gl.STALE - 60, (
        f"push 超时 {pg.PUSH_TIMEOUT}s 与 gitlock STALE {gl.STALE}s 太近"
    )
    assert pg.lock_stale() == gl.STALE


def test_run_push_uses_configured_timeout(monkeypatch):
    proc = _FakePushProc("update ref: 200\n")
    _patch_popen(monkeypatch, proc)
    ok, out = pg.run_push(use_proxy=False)
    assert ok is True and "update ref" in out


def test_run_push_monitored_honors_total_timeout(monkeypatch):
    """挂起子进程必须被总时长超时收口：判 hung、杀进程树，不许当成功。"""
    proc = _FakePushProc(hang=True)
    _patch_popen(monkeypatch, proc)
    calls: list[list[str]] = []
    monkeypatch.setattr(pg.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    ok, out, res = pg.run_push_monitored("direct", timeout=2, hung_timeout=1)
    assert ok is False
    assert res["cls"] == pg.Cls.HUNG
    assert calls and calls[0][:4] == ["taskkill", "/PID", "4321", "/T"]
    assert "无新输出" in out


def test_run_push_timeout_is_failure_not_success(monkeypatch):
    proc = _FakePushProc(hang=True)
    _patch_popen(monkeypatch, proc)
    monkeypatch.setattr(pg.subprocess, "run", lambda *a, **k: None)
    ok, out, res = pg.run_push_monitored("direct", timeout=2, hung_timeout=1)
    assert ok is False
    assert res["cls"] == pg.Cls.HUNG, "超时/挂起必须明确报失败，不能把超时当成功"


def test_main_refuses_push_timeout_without_margin(monkeypatch):
    called = {"n": 0}

    def never(**kwargs):
        called["n"] += 1
        return True, ""

    monkeypatch.setattr(pg, "run_push", never)
    assert pg.main(["--push-timeout", str(pg.lock_stale() - 60)]) == 2, "余量不足必须拒绝"
    assert called["n"] == 0, "拒绝时不许真的去推"


# ---------------------------------------------------------------- 分叉自检（q-121）

LOCAL = "1" * 40
REMOTE = "2" * 40


def _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-local", fail: bool = False,
          ahead: int = 0, behind: int = 0):
    monkeypatch.setattr(pg, "local_head", lambda: LOCAL)
    monkeypatch.setattr(pg, "local_tree", lambda: local_tree_sha)
    monkeypatch.setattr(pg, "repo_slug", lambda: "owner/repo")
    monkeypatch.setattr(pg, "token", lambda: "ghp_fake")
    monkeypatch.setattr(pg, "ahead_behind", lambda: (ahead, behind))
    # q-428 起 --status 会回写本地跟踪引用：单测绝不许碰真仓库的 refs，
    # 默认把写口封掉（要验对齐的用例用 _align_stub 显式打开）。
    monkeypatch.setattr(pg, "_git_ok", lambda *a: (False, "单测封口，不写真引用"))

    def api(url, timeout=20):
        if fail:
            raise OSError("network down")
        if url.endswith("/git/ref/heads/main"):
            return {"object": {"sha": REMOTE}}
        return {"tree": {"sha": remote_tree_sha}}

    monkeypatch.setattr(pg, "api_get", api)


def test_status_ok_when_tree_matches_even_if_sha_differs(monkeypatch, capsys):
    """commit sha 不同但 tree 相同 = 内容一致：API 推送会重建提交，不能判分叉。"""
    _stub(monkeypatch)
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "OK" in out and "tree" in out


def test_status_warns_when_tree_diverges(monkeypatch, capsys):
    _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-remote")
    _ref_stub(monkeypatch, ahead=2, behind=0)   # 本地领先、引用没过期：有未推提交
    assert pg.cmd_status() == 1
    out = capsys.readouterr().out
    assert "WARN" in out
    assert REMOTE[:8] in out, "告警必须把看得到的远端 sha 打出来，不然没法复核"


def test_status_unknown_when_api_fails(monkeypatch, capsys):
    """取不到远端就不下结论：rc=2，不是 0 也不是 1。"""
    _stub(monkeypatch, fail=True)
    assert pg.cmd_status() == 2
    out = capsys.readouterr().out
    assert "取不到" in out


def test_push_proof_records_both_shas(monkeypatch):
    """推送留痕要能看出「谁推到了哪」：local HEAD 与 remote main 两个 sha 都要在。"""
    _stub(monkeypatch)
    detail = pg._push_proof(True, "直连")
    assert LOCAL[:8] in detail and REMOTE[:8] in detail
    assert "tree 一致" in detail


# ------------------------------------------------ 推送结果三态（q-450 / b-341）
# q-431 一天里 7 次「推送成功」都是 API 403 读不到 remote sha 时硬记的。
# 判据：读不到远端 → 未验证（rc=4），不许出现「成功」字样。


def test_push_verdict_splits_success_unverified_failure():
    assert pg.push_verdict(False, None) == ("failed", "失败", pg.RC_PUSH_FAIL)
    assert pg.push_verdict(True, None) == ("unverified", "未验证", pg.RC_PUSH_UNVERIFIED)
    assert pg.push_verdict(True, {"state": "unknown"})[2] == pg.RC_PUSH_UNVERIFIED
    assert pg.push_verdict(True, {"state": "diverge"})[2] == pg.RC_PUSH_UNVERIFIED
    assert pg.push_verdict(True, {"state": "same"}) == ("ok", "成功", pg.RC_PUSH_OK)


def test_push_outcome_says_unverified_when_api_403(monkeypatch):
    """403/超时读不到 remote sha：留痕里不许出现「成功」。"""
    _stub(monkeypatch, fail=True)
    text, rc = pg._push_outcome(True, "直连")
    assert "未验证" in text and "成功" not in text, text
    assert "remote ?" in text
    assert rc == pg.RC_PUSH_UNVERIFIED


def test_main_returns_4_and_journals_unverified_on_403(monkeypatch, capsys):
    _stub(monkeypatch, fail=True)
    seen: list[str] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": seen.append(detail))
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (True, "update ref: 200"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    rc = pg.main([])
    assert rc == pg.RC_PUSH_UNVERIFIED, "推上去了但读不到远端，必须 rc=4，不能当成功"
    assert seen and "未验证" in seen[0] and "成功" not in seen[0]
    assert "UNVERIFIED" in capsys.readouterr().out


def test_main_returns_0_and_journals_success_when_tree_matches(monkeypatch):
    _stub(monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": seen.append(detail))
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (True, "update ref: 200"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    assert pg.main([]) == pg.RC_PUSH_OK
    assert "成功" in seen[0] and "未验证" not in seen[0]


def test_main_journals_failure_when_push_command_fails(monkeypatch):
    _stub(monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": seen.append(detail))
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (False, "ConnectionReset"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: True)   # 借用现有代理，不拉 FlClash
    assert pg.main([]) == pg.RC_PUSH_FAIL
    assert "失败" in seen[0] and "成功" not in seen[0]


def test_push_outcome_keeps_legacy_success_tag(monkeypatch):
    """q-450 跟进：措辞必须保住「推送成功」四个字。

    `scripts/journal_push_proof_audit.py` / `scripts/push_journal_audit.py` 都以
    `SUCCESS_TAG = "推送成功"` 认「这次推送成功了」；detail 只写「直连成功」时，
    真推上去的记录会被两份只读审计算进失败事件（2026-12-07 实测两条 ca5cb23 之后
    的推送记录就是这样被判成失败的）。
    """
    _stub(monkeypatch)
    text, rc = pg._push_outcome(True, "直连")
    assert text.startswith("直连推送成功"), text
    assert rc == pg.RC_PUSH_OK


def test_push_outcome_unverified_has_no_success_tag(monkeypatch):
    """未验证的措辞是「推送未验证」：既说清了三态，又不让 `推送成功` 标签命中。"""
    _stub(monkeypatch, fail=True)
    text, rc = pg._push_outcome(True, "直连")
    assert "推送未验证" in text and "推送成功" not in text, text
    assert rc == pg.RC_PUSH_UNVERIFIED


def test_push_outcome_failure_has_no_success_tag(monkeypatch):
    _stub(monkeypatch)
    text, rc = pg._push_outcome(False, "直连")
    assert "推送失败" in text and "推送成功" not in text, text
    assert rc == pg.RC_PUSH_FAIL


# ------------------------------------------------- 双向分叉自检（q-136）
# 2026-12-07 真实事故：本地 126 个提交、远端 127 个，内容一模一样（tree 相等），
# 只看 tree 判「一致」，可 plain push 永远被拒。ahead/behind 同时非零才是那个形状。


def test_status_flags_two_way_fork_even_when_tree_matches(monkeypatch, capsys):
    """tree 一致但 ahead/behind 同时非零 → 必须 ALERT 且 rc=1，不能报 OK。"""
    _stub(monkeypatch, ahead=126, behind=127)
    assert pg.cmd_status() == 1
    out = capsys.readouterr().out
    assert "fork ahead=126 behind=127" in out, "两个数要原样打出来，否则没法复核"
    assert "ALERT" in out and "双向分叉" in out
    assert "OK" not in out, "同 tree 也不能抵消双向分叉"


def test_status_ahead_only_is_not_an_alert(monkeypatch, capsys):
    """只有领先（behind=0）是正常待推状态：tree 不一致也只是 WARN，不算双向分叉。"""
    _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-remote", ahead=3, behind=0)
    _ref_stub(monkeypatch, ahead=3, behind=0)
    assert pg.cmd_status() == 1
    out = capsys.readouterr().out
    assert "fork ahead=3 behind=0" in out
    assert "ALERT" not in out


def test_divergence_exposes_counts_and_forked_flag(monkeypatch):
    _stub(monkeypatch, ahead=5, behind=2)
    info = pg.divergence()
    assert (info["ahead"], info["behind"], info["forked"]) == (5, 2, True)
    _stub(monkeypatch, ahead=5, behind=0)
    assert pg.divergence()["forked"] is False


def test_ahead_behind_none_when_git_unavailable(monkeypatch, capsys):
    """数不出来（没有 origin/main、git 挂了）不许当成 0/0，也不许炸：fork 行打 ? 号。"""
    monkeypatch.setattr(pg, "_git", lambda *a: "")
    assert pg.ahead_behind() is None

    _stub(monkeypatch)
    monkeypatch.setattr(pg, "ahead_behind", lambda: None)
    assert pg.cmd_status() == 0, "数不出来 + tree 一致：不误报分叉"
    out = capsys.readouterr().out
    assert "fork ahead=? behind=?" in out
    assert pg.divergence()["forked"] is False
# ------------------------------------------------- 代理起不来时的无代理兜底（q-151）
# 2026-12-07 01:2x 真实场景：直连被 ConnectionReset、FlClash 60s 没就绪，旧代码直接 return 3；
# 那时无代理直连其实是通的。所以兜底不许放弃，也不许再拉第二个 FlClash。


def _proxy_env(monkeypatch):
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    monkeypatch.setattr(pg, "stop_own", lambda proc, wait_port=10: None)
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (False, "ConnectionReset"))


def test_proxy_timeout_falls_back_to_noproxy(monkeypatch, capsys):
    """代理没就绪 → 走无代理直连；成功则 rc=0，且 journal 标 via=无代理直连。"""
    _proxy_env(monkeypatch)
    _stub(monkeypatch)
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (False, "reset"))
    started = {"n": 0}
    monkeypatch.setattr(pg, "start_flclash", lambda: started.__setitem__("n", started["n"] + 1) or _FakeProc())
    monkeypatch.setattr(pg, "wait_proxy", lambda s: False)
    monkeypatch.setattr(pg, "run_push_noproxy", lambda timeout=pg.PUSH_TIMEOUT: (True, "update ref: 200"))
    logs: list[tuple[str, str]] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": logs.append((action, detail)))

    assert pg.main([]) == 0
    out = capsys.readouterr().out
    assert "无代理直连" in out and "PUSH OK" in out
    assert started["n"] == 1, "兜底路径不许再拉第二个 FlClash"
    assert any("无代理直连" in d for _, d in logs)


def test_proxy_timeout_and_noproxy_fail_returns_3(monkeypatch, capsys):
    _proxy_env(monkeypatch)
    started = {"n": 0}
    monkeypatch.setattr(pg, "start_flclash", lambda: started.__setitem__("n", started["n"] + 1) or _FakeProc())
    monkeypatch.setattr(pg, "wait_proxy", lambda s: False)
    monkeypatch.setattr(pg, "run_push_noproxy", lambda timeout=pg.PUSH_TIMEOUT: (False, "TimeoutExpired"))
    logs: list[tuple[str, str]] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": logs.append((action, detail)))

    assert pg.main([]) == 3
    assert "PUSH FAIL" in capsys.readouterr().out
    assert started["n"] == 1
    assert any("无代理直连" in d for _, d in logs), "失败也必须留痕"


def test_missing_flclash_still_tries_noproxy(monkeypatch, capsys):
    """FlClash 不存在不等于没救：仍走一次无代理直连，而不是 rc=2 直接放弃。"""
    _stub(monkeypatch)
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    monkeypatch.setattr(pg, "start_flclash", lambda: None)
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (False, "reset"))
    monkeypatch.setattr(pg, "run_push_noproxy", lambda timeout=pg.PUSH_TIMEOUT: (True, "already in sync"))
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)

    assert pg.main([]) == 0
    assert "无代理直连" in capsys.readouterr().out


def test_run_push_noproxy_strips_proxy_env(monkeypatch):
    """无代理兜底必须真清环境变量并钉 URL 级 proxy 为空，否则「直连」还是走 7890。"""
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:7891")
    seen: dict = {}

    def factory(*a, **kw):
        seen.update(kw.get("env") or {})
        return _FakePushProc("update ref: 200\n")

    monkeypatch.setattr(pg.subprocess, "Popen", factory)
    ok, _ = pg.run_push_noproxy()
    assert ok is True
    assert "HTTPS_PROXY" not in seen and "ALL_PROXY" not in seen
    assert seen["NO_PROXY"] == "*"
    assert seen["GIT_CONFIG_KEY_0"] == "http.https://github.com.proxy"
    assert seen["GIT_CONFIG_VALUE_0"] == ""

# ------------------------------------------- q-152：基线改用 pushed_state
# 2026-12-07 真实形状：API 重建提交后 origin/main 永远不可能落在本地，
# `HEAD..origin/main` 恒非零，同一份内容被长期误报成双向分叉（实测 ahead=25/behind=19，tree 一致）。


def test_baseline_ref_reads_pushed_state(monkeypatch, tmp_path):
    import json

    state = tmp_path / "pushed_state.json"
    state.write_text(json.dumps({"local_head": "a" * 40, "remote_head": "b" * 40}), encoding="utf-8")
    monkeypatch.setattr(pg, "PUSH_STATE_PATH", state)
    assert pg.baseline_ref() == ("a" * 40, "b" * 40, "pushed_state")


def test_baseline_ref_marks_stale_ref_when_state_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(pg, "PUSH_STATE_PATH", tmp_path / "missing.json")
    assert pg.baseline_ref() == ("", "", "stale-ref")
    state = tmp_path / "broken.json"
    state.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(pg, "PUSH_STATE_PATH", state)
    assert pg.baseline_ref() == ("", "", "stale-ref")


def test_ahead_behind_uses_pushed_state_and_never_counts_origin_main(monkeypatch):
    """基线可用时：ahead 只数「上次推送之后」的提交，behind 只数本地真有的重建 sha。"""
    monkeypatch.setattr(pg, "baseline_ref", lambda: ("a" * 40, "b" * 40, "pushed_state"))
    calls: list[str] = []

    def fake_git(*args):
        calls.append(" ".join(args))
        if args[0] == "rev-list":
            return "0"
        if args[0] == "rev-parse":
            return ""            # API 重建的 remote sha 本地没有
        return ""

    monkeypatch.setattr(pg, "_git", fake_git)
    assert pg.ahead_behind() == (0, 0)
    assert not any("origin/main" in c for c in calls), "基线可用时不许回退去数 origin/main"


def test_ahead_behind_falls_back_to_origin_main_with_stale_ref(monkeypatch):
    monkeypatch.setattr(pg, "baseline_ref", lambda: ("", "", "stale-ref"))
    calls: list[str] = []

    def fake_git(*args):
        calls.append(" ".join(args))
        if args[0] == "rev-list":
            return "5" if args[2].endswith("..HEAD") else "7"
        return ""

    monkeypatch.setattr(pg, "_git", fake_git)
    assert pg.ahead_behind() == (5, 7)
    assert any("origin/main" in c for c in calls)


def test_status_after_api_push_is_not_alert_but_marks_baseline(monkeypatch, capsys):
    """state 落后一个提交、tree 一致：只许 WARN/OK 级输出，不许 ALERT。"""
    _stub(monkeypatch, ahead=1, behind=0)
    monkeypatch.setattr(pg, "baseline_ref", lambda: ("a" * 40, "b" * 40, "pushed_state"))
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "ALERT" not in out
    assert "基线：pushed_state" in out


def test_status_prints_stale_ref_when_baseline_missing(monkeypatch, capsys):
    _stub(monkeypatch, ahead=3, behind=0)
    monkeypatch.setattr(pg, "baseline_ref", lambda: ("", "", "stale-ref"))
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "stale-ref" in out and "origin/main" in out


# -------------------------------------- q-329：引用过期 vs 真分叉
# 2026-12-07 实测 `git status -sb` 报 `[ahead 262, behind 220]`，而 push_guard 的 tree 判定
# 是「一致」——同一份内容被陈旧引用包装成双向分叉。数字救不了，只能看 tree：
# tree 一致 + 引用落后 = ref 过期（rc 0，只提示 fetch --prune）；tree 不一致且两侧都缺 = 真分叉（rc 1）。


def _ref_stub(monkeypatch, ahead: int = 254, behind: int = 0, ref_sha: str = "f" * 40,
              update_ok: bool = True):
    """夹具：本地 origin/main 引用停在 ref_sha，与 HEAD 差 ahead/behind 条提交。

    q-428 起 `_git_ok` 是回写口：这里记账并在成功后把引用指到新 sha，
    `origin/main..HEAD` 随之变 0——对齐有没有真生效看这个数，不看打印。
    """
    state = {"ref": ref_sha, "writes": []}

    def fake_git(*args):
        if args[:2] == ("rev-parse", "--verify"):
            return state["ref"]
        if args[0] == "rev-list":
            if state["ref"] == LOCAL:          # 引用已指到 HEAD
                return "0"
            rng = args[-1]
            if rng == "origin/main..HEAD":
                return str(ahead)
            if rng == "HEAD..origin/main":
                return str(behind)
        return ""

    def fake_ok(*args):
        state["writes"].append(args)
        if update_ok and args[:2] == ("update-ref", pg.TRACKING_REF):
            state["ref"] = args[2]
            return True, ""
        return update_ok, "" if update_ok else "fatal: 拒绝"

    monkeypatch.setattr(pg, "_git", fake_git)
    monkeypatch.setattr(pg, "_git_ok", fake_ok)
    return state


def test_status_stale_ref_prints_hint_and_stays_green(monkeypatch, capsys):
    """--no-align 留的只读口径：远端已含本地全部提交、本地引用落后 → 只打印提示，rc 仍 0。"""
    _stub(monkeypatch)            # tree 一致
    state = _ref_stub(monkeypatch, ahead=254, behind=0)
    assert pg.cmd_status(align=False) == 0
    out = capsys.readouterr().out
    assert "ref 过期 254 条" in out
    assert "git fetch --prune" in out and "不要 pull --rebase" in out
    assert "ALERT" not in out, "引用过期不是分叉，不许报 ALERT"
    assert state["writes"] == [], "--no-align 只读，一个引用都不许写"


def test_status_stale_ref_with_twins_on_old_chain_stays_green(monkeypatch, capsys):
    """真实形状：ahead 与 behind 都非零，但 tree 一致——仍是引用过期，不是真分叉。"""
    _stub(monkeypatch)
    _ref_stub(monkeypatch, ahead=262, behind=220)
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "ref 过期 262 条" in out
    assert "ALERT" not in out and "OK" in out


def test_status_true_fork_alerts_even_when_ref_counts_look_similar(monkeypatch, capsys):
    """tree 不一致 + 引用两侧都缺提交 = 真分叉：必须 ALERT 且 rc=1。"""
    _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-remote")
    _ref_stub(monkeypatch, ahead=3, behind=2)
    assert pg.cmd_status() == 1
    out = capsys.readouterr().out
    assert "ALERT" in out and "真分叉" in out
    assert "OK" not in out


def test_status_without_origin_main_ref_does_not_invent_freshness(monkeypatch, capsys):
    """引用都没有时不许编「过期 0 条」：只按 tree 判，另打一行「新鲜度未知」。"""
    _stub(monkeypatch)
    monkeypatch.setattr(pg, "_git", lambda *a: "")
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "引用不可用" in out
    assert "ref 过期" not in out


def test_ref_drift_returns_none_when_unavailable(monkeypatch):
    monkeypatch.setattr(pg, "_git", lambda *a: "")
    assert pg.ref_drift() is None


# -------------------------------------- q-428：tree 一致时自动对齐跟踪引用
# 2026-12-07 真实形状：`git status -sb` 天天报 `[ahead 47, behind 43]`，而 push_guard 的 tree
# 判定是「一致」——同一份内容被 API 重建 + 陈旧引用包装成假 ahead，交接与复核都得自己再核一遍。
# 现在 tree 一致就把本地 `refs/remotes/origin/main` 指到 HEAD：rev-list 归零，假 ahead 消失。
# 只动本地引用，不 fetch/pull/push；落后、双向分叉、取不到远端一律不写，只打印原因。


def test_status_aligns_tracking_ref_when_tree_matches(monkeypatch, capsys):
    """一致态：回写 origin/main 到本地 HEAD，随后 `rev-list --count origin/main..HEAD` = 0。"""
    _stub(monkeypatch)                                   # tree 一致
    state = _ref_stub(monkeypatch, ahead=254, behind=43)
    assert pg.cmd_status() == 0
    out = capsys.readouterr().out
    assert "ref 过期 254 条" in out
    assert "已把 refs/remotes/origin/main 指到本地 HEAD" in out
    assert "git rev-list --count origin/main..HEAD = 0" in out
    assert state["writes"] == [("update-ref", pg.TRACKING_REF, LOCAL)], "必须只写这一个引用、只写一次"
    assert pg._rev_count("origin/main", "HEAD") == 0, "对齐后必须真的数出 0，不能只靠打印"


def test_align_skips_when_head_is_behind_remote(monkeypatch, capsys):
    """落后态：tree 不一致（远端有本地没有的内容）→ 一个引用都不许写。"""
    _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-remote")
    state = _ref_stub(monkeypatch, ahead=0, behind=7)
    verdict = pg.align_ref()
    assert verdict["changed"] is False
    assert "落后" in verdict["reason"]
    assert state["writes"] == []
    assert pg.cmd_status() == 1, "落后仍是 WARN/ALERT，不许因为「能对齐」就报绿"


def test_align_skips_when_remote_unreachable(monkeypatch, capsys):
    """离线态：取不到远端 → rc=2，只打印原因，引用分毫不动。"""
    _stub(monkeypatch, fail=True)
    state = _ref_stub(monkeypatch, ahead=9, behind=0)
    verdict = pg.align_ref()
    assert verdict["changed"] is False and "取不到远端" in verdict["reason"]
    assert state["writes"] == []
    assert pg.cmd_status() == 2
    assert "取不到" in capsys.readouterr().out


def test_align_skips_two_way_fork_even_when_tree_matches(monkeypatch):
    """双向分叉：两侧各有对方没有的提交，对齐会掩盖「推不上去」这件事 → 不动。"""
    _stub(monkeypatch, ahead=126, behind=127)
    state = _ref_stub(monkeypatch, ahead=126, behind=127)
    verdict = pg.align_ref()
    assert verdict["changed"] is False and "双向分叉" in verdict["reason"]
    assert state["writes"] == []


# ------------------------------------------------- patch-id 真独有自检（q-155）
# 2026-12-07 实测：本地对 origin/main 是 0 独有 / 38 重复——ahead 数看着像「38 条没推」，
# 其实全是 API 重建 sha 造出来的同一份补丁。收编分叉时能丢哪些提交，只能由 patch-id 回答。


def _cherry_stub(monkeypatch, cherry_out: str, has_upstream: bool = True):
    def fake_git(*args):
        if args[:2] == ("rev-parse", "--verify"):
            return "up" * 20 if has_upstream else ""
        if args[0] == "rev-parse":
            return "abc12345"
        if args[0] == "cherry":
            return cherry_out
        if args[:2] == ("show", "-s"):
            return "feat(research): 某个补丁"
        return ""

    monkeypatch.setattr(pg, "_git", fake_git)


def test_fork_report_zero_unique_is_not_a_content_fork(monkeypatch, capsys):
    """全是重复补丁 → rc=0：ahead 再大也一个字节没漏推，收编时这些提交可以丢。"""
    _cherry_stub(monkeypatch, "- a\n- b\n- c")
    assert pg.cmd_fork_report() == 0
    out = capsys.readouterr().out
    assert "真独有 0 / 同补丁重复 3" in out
    assert "OK 没有真独有补丁" in out


def test_fork_report_lists_unique_commits_and_returns_1(monkeypatch, capsys):
    """有真独有补丁 → rc=1，且必须把 sha 与标题打出来：收编时这些一条都不能丢。"""
    _cherry_stub(monkeypatch, "+ 1111222233334444 unique one\n- deadbeef dup")
    assert pg.cmd_fork_report() == 1
    out = capsys.readouterr().out
    assert "真独有 1 / 同补丁重复 1" in out
    assert "11112222" in out and "某个补丁" in out


def test_fork_report_returns_2_without_upstream_ref(monkeypatch, capsys):
    """没有 origin/main 引用就不许下结论（不许当成 0 独有）。"""
    _cherry_stub(monkeypatch, "", has_upstream=False)
    assert pg.cmd_fork_report() == 2
    assert "判不了" in capsys.readouterr().out


# ---- q-365：git 子进程哑火时，留痕改读 .git/config 与 .git/refs，不许写 local ? ----

def _broken_git_repo(tmp_path, monkeypatch, sha: str = "c" * 40,
                     url: str = "git@github.com:owner/repo.git"):
    gitdir = tmp_path / ".git"
    (gitdir / "refs" / "heads").mkdir(parents=True)
    (gitdir / "config").write_text(
        "[core]\n\trepositoryformatversion = 0\n"
        f'[remote "origin"]\n\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n',
        encoding="utf-8")
    (gitdir / "refs" / "heads" / "main").write_text(sha + "\n", encoding="utf-8")
    monkeypatch.setattr(pg, "ROOT", tmp_path)
    monkeypatch.setattr(pg, "_git", lambda *args: "")   # git 子进程统一返空
    return sha


def test_repo_slug_falls_back_to_git_config_when_git_returns_empty(tmp_path, monkeypatch):
    _broken_git_repo(tmp_path, monkeypatch)
    assert pg.repo_slug() == "owner/repo"


def test_local_head_falls_back_to_refs_heads_main(tmp_path, monkeypatch):
    sha = _broken_git_repo(tmp_path, monkeypatch)
    assert pg.local_head() == sha


def test_local_head_reads_packed_refs_as_last_resort(tmp_path, monkeypatch):
    sha = _broken_git_repo(tmp_path, monkeypatch)
    (tmp_path / ".git" / "refs" / "heads" / "main").unlink()
    (tmp_path / ".git" / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled\n"
        f"{sha} refs/heads/main\n", encoding="utf-8")
    assert pg.local_head() == sha


def test_push_proof_uses_local_sha_when_git_and_api_fail(tmp_path, monkeypatch):
    """真实故障形状：git 返空 + API 判不了，也要落 8 位本地 sha，不许 local ?。"""
    sha = _broken_git_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(pg, "remote_main", lambda: ("", "", "api down"))
    monkeypatch.setattr(pg, "ahead_behind", lambda: None)
    detail = pg._push_proof(True, "直连")
    assert f"local {sha[:8]}" in detail
    assert "local ?" not in detail


# --- q-372：`git worktree` 里 `.git` 是文件 ----------------------------------

WT_SHA = "0123456789abcdef0123456789abcdef01234567"


def _worktree_repo(tmp_path: Path, monkeypatch, *, commondir: bool = True,
                   relative: bool = False):
    """造一个 linked worktree 的形状：root/.git 是文件，内容是 `gitdir: <path>`。

    commondir=True 时再在 gitdir 里放 `commondir`（真实 worktree 都有），
    config / refs / packed-refs 落在主仓的 .git 上。
    """
    main_git = tmp_path / "main" / ".git"
    (main_git / "refs" / "heads").mkdir(parents=True)
    (main_git / "config").write_text(
        "[core]\n\trepositoryformatversion = 0\n"
        '[remote "origin"]\n\turl = git@github.com:owner/repo.git\n'
        "\tfetch = +refs/heads/*:refs/remotes/origin/*\n", encoding="utf-8")
    (main_git / "refs" / "heads" / "main").write_text(WT_SHA + "\n", encoding="utf-8")

    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = main_git / "worktrees" / "wt"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    if commondir:
        body = "../.." if relative else str(main_git)
        (gitdir / "commondir").write_text(body + "\n", encoding="utf-8")
    target = "../main/.git/worktrees/wt" if relative else str(gitdir)
    (wt / ".git").write_text(f"gitdir: {target}\n", encoding="utf-8")

    monkeypatch.setattr(pg, "ROOT", wt)
    monkeypatch.setattr(pg, "_git", lambda *args: "")   # git 子进程统一返空
    return wt, main_git, gitdir


def test_worktree_git_file_resolves_commondir_config(tmp_path, monkeypatch):
    """`.git` 是文件时，slug 要跟到 commondir 读 config，而不是读 worktree 的目录。"""
    _worktree_repo(tmp_path, monkeypatch)
    assert pg.repo_slug() == "owner/repo"


def test_worktree_git_file_resolves_commondir_refs(tmp_path, monkeypatch):
    wt, main_git, gitdir = _worktree_repo(tmp_path, monkeypatch)
    assert pg.local_head() == WT_SHA
    assert (gitdir / "refs" / "heads" / "main").exists() is False


def test_worktree_relative_gitdir_and_commondir(tmp_path, monkeypatch):
    """相对路径也要解析（`git worktree add` 在部分场景写的就是相对 gitdir）。"""
    _worktree_repo(tmp_path, monkeypatch, relative=True)
    assert pg.repo_slug() == "owner/repo"
    assert pg.local_head() == WT_SHA


def test_worktree_without_commondir_falls_back_to_gitdir(tmp_path, monkeypatch):
    """没有 commondir（老布局/手工克隆）：config 与 refs 就在 gitdir 上，别返空。"""
    wt, main_git, gitdir = _worktree_repo(tmp_path, monkeypatch, commondir=False)
    (gitdir / "config").write_text('[remote "origin"]\n\turl = git@github.com:owner/repo.git\n',
                                   encoding="utf-8")
    (gitdir / "refs" / "heads").mkdir(parents=True, exist_ok=True)
    (gitdir / "refs" / "heads" / "main").write_text(WT_SHA + "\n", encoding="utf-8")
    assert pg.repo_slug() == "owner/repo"
    assert pg.local_head() == WT_SHA


def test_worktree_detached_head_read_from_gitdir(tmp_path, monkeypatch):
    """worktree 的 HEAD 是各自一份：commondir 没有分支 ref 时，从 gitdir 的 HEAD 读。"""
    wt, main_git, gitdir = _worktree_repo(tmp_path, monkeypatch)
    (main_git / "refs" / "heads" / "main").unlink()
    (gitdir / "HEAD").write_text(WT_SHA + "\n", encoding="utf-8")
    assert pg.local_head() == WT_SHA


# ============ q-460 失败分类 / 退避 / 结构化失败行 ============

def test_classify_rate_limit_parses_retry_after():
    out = ("API ERR status=429 method=GET path=/git/ref/heads/main\n"
           "RETRY-AFTER: 30\nBODY: secondary rate limit exceeded")
    res = pg.classify_push(out, rc=1)
    assert res["cls"] == pg.Cls.RATE_LIMIT
    assert res["retry_after"] == 30
    assert res["retry"] is True and res["manual"] is False
    assert "自动重试" in res["next"]


def test_classify_rate_limit_secondary_limit_without_status():
    res = pg.classify_push("secondary rate limit. Please wait a few minutes.", rc=1)
    assert res["cls"] == pg.Cls.RATE_LIMIT
    assert res["retry_after"] is None, "解析不到 reset 时刻不许盲等默认值"


def test_classify_auth_401_and_bad_credentials():
    assert pg.classify_push("API ERR status=401 BODY: Bad credentials", rc=1)["cls"] == pg.Cls.AUTH
    res = pg.classify_push("Bad credentials", rc=1)
    assert res["cls"] == pg.Cls.AUTH and res["retry"] is False and res["manual"] is True
    assert res["next"] == "人工处理"


def test_classify_403_without_limit_keyword_is_auth():
    res = pg.classify_push("API ERR status=403 BODY: Permission denied", rc=1)
    assert res["cls"] == pg.Cls.AUTH, "403 没带限额关键词就归权限，不归 rate_limit"


def test_classify_dns_11001():
    res = pg.classify_push("urllib.error.URLError: [Errno 11001] getaddrinfo failed", rc=1)
    assert res["cls"] == pg.Cls.DNS


def test_classify_proxy_dead_connection_refused():
    res = pg.classify_push("ConnectionRefusedError(10061): 127.0.0.1:7890", rc=1)
    assert res["cls"] == pg.Cls.PROXY_DEAD


def test_classify_tls_reset_10054():
    res = pg.classify_push("ConnectionResetError: [WinError 10054] 远程主机强迫关闭", rc=1)
    assert res["cls"] == pg.Cls.TLS_RESET


def test_classify_connectionreset_without_space():
    """归一化匹配：`ConnectionReset` 无空格/无错误码也必须归 tls_reset，不能落 unknown。"""
    res = pg.classify_push("ConnectionReset: remote peer dropped", rc=1)
    assert res["cls"] == pg.Cls.TLS_RESET


def test_classify_timeout_expired_is_hung():
    res = pg.classify_push("TimeoutExpired: push 子进程超过 480s 未返回", rc=1)
    assert res["cls"] == pg.Cls.HUNG and res["retry"] is False


def test_classify_too_large_413():
    res = pg.classify_push("API ERR status=413 BODY: request payload too large", rc=1)
    assert res["cls"] == pg.Cls.TOO_LARGE and res["retry"] is False


def test_classify_diverged_422_not_fast_forward():
    out = ('API ERR status=422 method=PATCH path=/git/refs/heads/main BODY: '
           '{"message":"Update is not a fast forward","status":"422"}')
    res = pg.classify_push(out, rc=1)
    assert res["cls"] == pg.Cls.DIVERGED
    assert res["retry"] is False and res["manual"] is True
    assert res["next"] == "人工处理"


def test_classify_diverged_reference_cannot_be_updated():
    res = pg.classify_push("API ERR status=422 BODY: Reference cannot be updated", rc=1)
    assert res["cls"] == pg.Cls.DIVERGED and res["retry"] is False


def test_classify_hung_flag():
    res = pg.classify_push("[push_guard] 120s 无新输出", hung=True)
    assert res["cls"] == pg.Cls.HUNG and res["retry"] is False and res["manual"] is True


def test_classify_no_remote_change_is_not_failure():
    res = pg.classify_push("already in sync", rc=0)
    assert res["cls"] == pg.Cls.NO_REMOTE_CHANGE and res["retry"] is False


def test_classify_unknown_falls_back():
    res = pg.classify_push("something totally weird", rc=1)
    assert res["cls"] == pg.Cls.UNKNOWN and res["retry"] is True


def test_parse_reset_seconds_variants():
    assert pg.parse_reset_seconds("RETRY-AFTER: 30") == 30
    epoch = time.time() + 100
    assert abs(pg.parse_reset_seconds(f"RATELIMIT-RESET: {int(epoch)}") - 100) < 2
    assert pg.parse_reset_seconds("retry after 15s") == 15
    assert pg.parse_reset_seconds("no reset info here") is None


def test_format_fail_line_shape():
    res = pg.classify_push("API ERR status=429 RETRY-AFTER: 30", rc=1)
    line = pg.format_fail_line(res)
    assert line.startswith("PUSH FAIL｜cls=rate_limit｜detail=")
    assert "｜next=" in line


def test_auth_failure_skips_channel_retry(monkeypatch, capsys):
    """auth / too_large / hung 这类不可重试分类：不许再拉代理换通道盲试。"""
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (False, "status=401 Bad credentials"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    started = {"n": 0}
    monkeypatch.setattr(pg, "start_flclash",
                        lambda: started.__setitem__("n", 1) or _FakeProc())
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "unknown", "local_head": LOCAL,
                                 "remote_head": REMOTE, "error": ""})
    rc = pg.main([])
    assert rc == 1
    assert started["n"] == 0, "auth 不许拉起代理再试"
    assert "cls=auth" in capsys.readouterr().out


def test_simulate_fail_cli_records_and_prints_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "f.jsonl")
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    rc = pg.main(["--simulate-fail", "rate_limit"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "PUSH FAIL｜cls=rate_limit" in out
    rec = json.loads((tmp_path / "f.jsonl").read_text(encoding="utf-8").strip())
    assert rec["cls"] == "rate_limit" and rec["via"] == "simulate"


def test_record_push_failure_appends_jsonl(monkeypatch, tmp_path):
    monkeypatch.setattr(pg, "FAILURE_LOG", tmp_path / "f.jsonl")
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    res = pg.classify_push("429 rate limit", rc=1)
    pg.record_push_failure(res, "直连", {"ahead": 2, "behind": 0, "total": 2})
    rec = json.loads((tmp_path / "f.jsonl").read_text(encoding="utf-8").strip())
    assert rec["cls"] == "rate_limit" and rec["pending"] == 2 and rec["via"] == "直连"


# ============ q-461 积压量化 / 分组 / 报告 ============

def _backlog_git_stub(monkeypatch):
    sep = "\x1f"
    # rev-list --reverse 输出最老在前
    lines = [
        f"ceebee6{sep}2026-12-07T11:50:00+08:00{sep}q-443 成本口径",
        f"bb6ab28{sep}2026-12-07T11:58:00+08:00{sep}fix(dispatcher): 冲突理由",
        f"00a52d1{sep}2026-12-07T12:10:21+08:00{sep}q-455 跟进：只读复核",
    ]

    def fake_git(*args):
        if args[0] == "rev-list":
            return "\n".join(lines)
        return ""

    monkeypatch.setattr(pg, "_git", fake_git)
    monkeypatch.setattr(pg, "baseline_ref", lambda: ("a" * 40, "b" * 40, "pushed_state"))
    monkeypatch.setattr(pg, "ahead_behind", lambda: (3, 0))


def test_line_of_extracts_qid_and_prefix():
    assert pg.line_of("q-440 中性化口径") == "q-440"
    assert pg.line_of("fix(dispatcher): 冲突理由") == "fix(dispatcher)"
    assert pg.line_of("裸标题没有前缀") == "other"


def test_backlog_summary_groups_by_line_and_picks_oldest(monkeypatch):
    _backlog_git_stub(monkeypatch)
    summary = pg.backlog_summary()
    assert summary["ahead"] == 3 and summary["behind"] == 0 and summary["total"] == 3
    assert summary["by_line"] == {"q-455": 1, "fix(dispatcher)": 1, "q-443": 1}
    assert summary["oldest"]["sha"] == "ceebee6", "最老未推提交必须是时间最早那条"
    assert summary["age_seconds"] is not None and summary["age_seconds"] >= 0


def test_render_backlog_md_states_tree_blob_rule(monkeypatch):
    _backlog_git_stub(monkeypatch)
    md = pg.render_backlog_md(pg.backlog_summary())
    assert "ahead 3 / behind 0" in md
    assert "q-443" in md and "fix(dispatcher)" in md
    assert "commit sha" in md and "tree / blob" in md, "报告必须写明为什么不比 sha"


def test_cmd_status_writes_report_when_enabled(monkeypatch, tmp_path, capsys):
    _backlog_git_stub(monkeypatch)
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"local_head": LOCAL, "local_tree": "t", "remote_head": REMOTE,
                                 "remote_tree": "t", "state": "same", "error": "",
                                 "ahead": 3, "behind": 0, "forked": False,
                                 "baseline": "pushed_state", "baseline_local": "a",
                                 "baseline_remote": "b"})
    monkeypatch.setattr(pg, "ref_drift", lambda: None)
    report = tmp_path / "push_backlog.md"
    monkeypatch.setattr(pg, "BACKLOG_REPORT", report)
    assert pg.cmd_status(write_report=True) == 0
    assert report.exists() and "待推提交：3" in report.read_text(encoding="utf-8")
    assert "backlog 待推 3 条" in capsys.readouterr().out


# ============ q-462 tree / blob 比对判成功 ============

def test_local_tree_entries_parses_ls_tree(monkeypatch):
    monkeypatch.setattr(pg, "_git",
                        lambda *a: "100644 blob " + "a" * 40 + "\ta.txt\n"
                                    "100755 blob " + "b" * 40 + "\tb.sh\n")
    entries = pg.local_tree_entries("t1")
    assert entries == {"a.txt": "a" * 40, "b.sh": "b" * 40}


def test_gh_unescape_path_decodes_octal_quoting():
    esc = "".join(f"\\{oct(b)[2:]:0>3}" for b in "安克开发".encode("utf-8"))
    assert pg._gh_unescape_path(f'"{esc}"') == "安克开发"
    assert pg._gh_unescape_path("ascii/path.md") == "ascii/path.md"


def test_blob_mismatches_lists_diff_paths(monkeypatch):
    monkeypatch.setattr(pg, "local_tree_entries", lambda t: {"a.txt": "l1", "b.txt": "lb"})
    monkeypatch.setattr(pg, "remote_tree_entries",
                        lambda t: ({"a.txt": "r1", "c.txt": "rc"}, []))
    sides = {d["path"]: d["side"] for d in pg.blob_mismatches("lt", "rt")}
    assert sides == {"a.txt": "blob", "b.txt": "missing-remote", "c.txt": "missing-local"}


def test_verify_blobs_match_when_entries_equal(monkeypatch):
    monkeypatch.setattr(pg, "local_head", lambda: LOCAL)
    monkeypatch.setattr(pg, "local_tree", lambda: "t-local")
    monkeypatch.setattr(pg, "remote_main", lambda: (REMOTE, "t-local", ""))
    monkeypatch.setattr(pg, "local_tree_entries", lambda t: {"a": "x"})
    monkeypatch.setattr(pg, "remote_tree_entries", lambda t: ({"a": "x"}, []))
    res = pg.verify_blobs()
    assert res["state"] == "match" and res["checked"] == 1
    assert res["unreviewed"] == []


def test_verify_blobs_mismatch_reports_paths(monkeypatch):
    monkeypatch.setattr(pg, "local_head", lambda: LOCAL)
    monkeypatch.setattr(pg, "local_tree", lambda: "t-local")
    monkeypatch.setattr(pg, "remote_main", lambda: (REMOTE, "t-remote", ""))
    monkeypatch.setattr(pg, "local_tree_entries", lambda t: {"a": "x"})
    monkeypatch.setattr(pg, "remote_tree_entries", lambda t: ({"a": "y"}, []))
    res = pg.verify_blobs()
    assert res["state"] == "mismatch" and res["mismatches"][0]["path"] == "a"


def test_verify_blobs_subtree_batch_failure_is_partial_not_crash(monkeypatch):
    """单个子树批次失败：隔离到该前缀，整体进 partial（rc=2），不抛穿、不整批判不了。"""
    monkeypatch.setattr(pg, "local_head", lambda: LOCAL)
    monkeypatch.setattr(pg, "local_tree", lambda: "t-local")
    monkeypatch.setattr(pg, "remote_main", lambda: (REMOTE, "t-local", ""))
    monkeypatch.setattr(pg, "local_tree_entries",
                        lambda t: {"a.txt": "x", "ops/bad/one.py": "z"})
    monkeypatch.setattr(pg, "remote_tree_entries",
                        lambda t: ({"a.txt": "x"},
                                   [{"prefix": "ops/bad", "reason": "OSError: boom"}]))
    res = pg.verify_blobs()
    assert res["state"] == "partial"
    assert res["checked"] == 1
    assert "ops/bad/one.py" in res["unreviewed"]
    assert res["mismatches"] == []


def test_read_body_reassembles_chunked_arrival():
    """响应体分块到达：循环读到 EOF，必须拼回完整字节，不许只拿第一块。"""
    class _Resp:
        def __init__(self, chunks):
            self._chunks = list(chunks)

        def read(self, n=-1):
            if not self._chunks:
                return b""
            return self._chunks.pop(0)

    body = b'{"tree": [' + b"x" * 200000 + b']}'
    chunks = [body[i:i + 65536] for i in range(0, len(body), 65536)]
    assert pg._read_body(_Resp(chunks)) == body


def _fake_tree_api(trees: dict[str, dict]):
    """按 URL 里的 tree sha 返回预置 tree 响应；未命中抛 OSError。"""
    def api(url, timeout=20):
        for sha, payload in trees.items():
            if f"/git/trees/{sha}" in url:
                return payload
        raise OSError("network down")
    return api


def test_remote_tree_degrades_on_truncated_flag(monkeypatch):
    """子树 truncated=true：整批转未复核，半截清单不参与比对。"""
    monkeypatch.setattr(pg, "repo_slug", lambda: "owner/repo")
    root_sha, big_sha = "troot", "tbig"
    monkeypatch.setattr(pg, "api_get", _fake_tree_api({
        root_sha: {"tree": [{"type": "tree", "path": "big", "sha": big_sha}]},
        big_sha: {"truncated": True, "tree": [{"type": "blob", "path": "x", "sha": "1"}]},
    }))
    entries, unreviewed = pg.remote_tree_entries(root_sha)
    assert entries == {}
    assert unreviewed and unreviewed[0]["prefix"] == "big"
    assert "truncated" in unreviewed[0]["reason"]


def test_single_subtree_failure_does_not_touch_others(monkeypatch):
    """A 子树取到、B 子树失败：A 路径进已复核，B 前缀记未复核，互不牵连。"""
    monkeypatch.setattr(pg, "repo_slug", lambda: "owner/repo")
    root_sha, ok_sha, bad_sha = "troot", "tok", "tbad"
    monkeypatch.setattr(pg, "api_get", _fake_tree_api({
        root_sha: {"tree": [
            {"type": "tree", "path": "ok", "sha": ok_sha},
            {"type": "tree", "path": "bad", "sha": bad_sha},
        ]},
        ok_sha: {"tree": [{"type": "blob", "path": "a.py", "sha": "aa"}]},
        # bad_sha 不在表里 → api_get 抛 OSError
    }))
    entries, unreviewed = pg.remote_tree_entries(root_sha)
    assert entries == {"ok/a.py": "aa"}
    assert [u["prefix"] for u in unreviewed] == ["bad"]


def test_cmd_verify_only_match_rc0(monkeypatch, capsys):
    _stub(monkeypatch)
    monkeypatch.setattr(pg, "verify_blobs",
                        lambda: {"state": "match", "mismatches": [], "checked": 3})
    assert pg.cmd_verify_only() == 0
    assert "blob 一致" in capsys.readouterr().out


def test_cmd_verify_only_mismatch_rc1(monkeypatch, capsys):
    _stub(monkeypatch, local_tree_sha="t-local", remote_tree_sha="t-remote")
    monkeypatch.setattr(pg, "verify_blobs",
                        lambda: {"state": "mismatch",
                                 "mismatches": [{"path": "a", "side": "blob",
                                                 "local": "l", "remote": "r"}],
                                 "checked": 2})
    assert pg.cmd_verify_only() == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_cmd_verify_only_unreachable_rc2(monkeypatch):
    _stub(monkeypatch, fail=True)
    assert pg.cmd_verify_only() == 2


def test_push_script_prefers_repo_copy():
    assert pg.push_script() == pg.PUSH_REPO, "仓库内副本存在时不许再回退旧 workspace 脚本"


# ------------------------------------------------- 读不回 ≠ 推送失败（q-572）
# 2026-12-07 实测：本地 tree 566dd0bc 与远端一致、直连推成功（update ref: 200），
# 随后的 API 读回复核 403/超时 → 旧口径 rc=4「未验证」。一天几十条，下一路看到
# 「未验证」又重推一遍。这里钉死新口径：回执里有 push tree 且等于本地 HEAD tree
# 就是成功（rc=0 + 告警），回执也没有才允许落回 rc=4，真失败仍是非 0。

TREE_A = "a" * 40
TREE_B = "b" * 40


def test_push_receipt_proof_match_mismatch_unknown(monkeypatch):
    monkeypatch.setattr(pg, "local_tree", lambda: TREE_A)
    ok_out = f"update ref: 200 {{\"ref\":\"refs/heads/main\"}}\npush tree {TREE_A}"
    assert pg.push_receipt_proof(ok_out)["state"] == "match"
    assert pg.push_receipt_proof(f"update ref: 200\npush tree {TREE_B}")["state"] == "mismatch"
    # 只有 ref 回执、没有 tree：判不了，绝不猜一致
    assert pg.push_receipt_proof("update ref: 200")["state"] == "unknown"
    # 推送脚本自己确认远端与本地一致：内容本来就在远端
    assert pg.push_receipt_proof("already in sync\npush tree " + TREE_A)["state"] == "match"
    # update ref 非 200 一律不认
    assert pg.push_receipt_proof(f"update ref: 422\npush tree {TREE_A}")["state"] == "unknown"


def test_settle_push_unknown_but_receipt_tree_matches_is_ok(monkeypatch):
    """API 读不回，但回执自证 tree 一致：成功 rc=0，文案必须带告警。"""
    monkeypatch.setattr(pg, "local_tree", lambda: TREE_A)
    info = {"state": "unknown", "local_head": LOCAL, "error": "403 rate limit"}
    v = pg.settle_push(True, info, f"update ref: 200\npush tree {TREE_A}")
    assert v["rc"] == pg.RC_PUSH_OK and v["word"] == "成功"
    assert "自证" in v["note"] and "未复核" in v["note"]


def test_settle_push_unknown_without_tree_stays_unverified(monkeypatch):
    """回执只有 ref 更新、没有 tree：不许当成功，仍是 rc=4。"""
    monkeypatch.setattr(pg, "local_tree", lambda: TREE_A)
    info = {"state": "unknown", "local_head": LOCAL, "error": "403"}
    v = pg.settle_push(True, info, "update ref: 200")
    assert v["rc"] == pg.RC_PUSH_UNVERIFIED and v["word"] == "未验证"
    assert "自证不了" in v["note"]


def test_settle_push_true_failure_is_nonzero(monkeypatch):
    monkeypatch.setattr(pg, "local_tree", lambda: TREE_A)
    v = pg.settle_push(False, {"state": "unknown"}, f"push tree {TREE_A}")
    assert v["rc"] == pg.RC_PUSH_FAIL and v["word"] == "失败"


def test_settle_push_diverge_but_local_content_all_on_remote_is_ok(monkeypatch):
    """远端领先（并发推送）导致 tree 不同：本地内容全在远端 → 成功 rc=0+告警。"""
    monkeypatch.setattr(pg, "local_content_on_remote",
                        lambda info: {"state": "ahead", "extra": 3, "checked": 12})
    info = {"state": "diverge", "local_head": LOCAL, "remote_head": REMOTE}
    v = pg.settle_push(True, info, "update ref: 200")
    assert v["rc"] == pg.RC_PUSH_OK and "远端领先" in v["note"] and "12" in v["note"]


def test_settle_push_diverge_with_local_paths_missing_is_unverified(monkeypatch):
    monkeypatch.setattr(pg, "local_content_on_remote",
                        lambda info: {"state": "missing", "bad": 2, "checked": 12,
                                      "sample": ["ops/a.py"]})
    info = {"state": "diverge", "local_head": LOCAL, "remote_head": REMOTE}
    v = pg.settle_push(True, info, "")
    assert v["rc"] == pg.RC_PUSH_UNVERIFIED
    assert "2 个路径" in v["note"] and "ops/a.py" in v["note"]


def test_local_content_on_remote_classifies(monkeypatch):
    """远端有本地没有的路径 = 别人推的（ahead）；本地路径缺失/内容不同才算 missing。"""
    monkeypatch.setattr(pg, "local_tree_entries",
                        lambda sha: {"keep.py": "same", "gone.py": "l1"})
    monkeypatch.setattr(pg, "remote_tree_entries",
                        lambda sha: ({"keep.py": "same", "other.py": "r1"}, []))
    assert pg.local_content_on_remote({"local_tree": TREE_A, "remote_tree": TREE_B}) == {
        "state": "missing", "bad": 1, "checked": 3, "sample": ["gone.py"]}
    monkeypatch.setattr(pg, "local_tree_entries", lambda sha: {"keep.py": "same"})
    assert pg.local_content_on_remote({"local_tree": TREE_A, "remote_tree": TREE_B})[
        "state"] == "ahead"
    # tree 条目读不到就判不了，不许猜 ahead
    monkeypatch.setattr(pg, "local_tree_entries", lambda sha: {})
    assert pg.local_content_on_remote({"local_tree": TREE_A, "remote_tree": TREE_B})[
        "state"] == "unknown"


def test_main_returns_0_with_warn_when_api_unreadable_but_receipt_matches(monkeypatch, capsys):
    """主流程：403 读不回 + 回执 push tree==本地 tree → rc=0，留痕带「推送成功」与告警。"""
    _stub(monkeypatch, fail=True)
    monkeypatch.setattr(pg, "local_tree", lambda: TREE_A)
    seen: list[str] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": seen.append(detail))
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT:
                        (True, f"update ref: 200\npush tree {TREE_A}"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    assert pg.main([]) == pg.RC_PUSH_OK
    assert "推送成功" in seen[0] and "自证" in seen[0]
    out = capsys.readouterr().out
    assert "PUSH OK" in out and "WARN" in out


def test_main_returns_4_when_receipt_has_no_tree(monkeypatch, capsys):
    """回执只有 update ref: 200（旧推送脚本）→ 证明不了内容，仍 rc=4。"""
    _stub(monkeypatch, fail=True)
    seen: list[str] = []
    monkeypatch.setattr(pg, "jlog", lambda action, detail, target="": seen.append(detail))
    monkeypatch.setattr(pg, "run_push",
                        lambda use_proxy, timeout=pg.PUSH_TIMEOUT: (True, "update ref: 200"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    assert pg.main([]) == pg.RC_PUSH_UNVERIFIED
    assert "未验证" in seen[0] and "推送成功" not in seen[0]
    assert "UNVERIFIED" in capsys.readouterr().out

