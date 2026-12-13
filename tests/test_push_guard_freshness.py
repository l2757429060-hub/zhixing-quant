"""tests/test_push_guard_freshness.py — q-764 `--fresh-check` 的判定与收口 + q-771 API 对照回落

要钉死的是四件事：
1. 判定只有 fresh / stale / unreachable 三种，退出码 0 / 1 / 2，不许把「没 fetch 到」冒充 fresh；
2. 旧引用缺失不许当成「tip 未变」；
3. 代理只关自己拉起的那棵进程树：借来的不动，拉起的必关，`--keep` 时不关；
4. 代理/fetch 断了时改走 GitHub API 对照：输出 `source=api`，stale 的 behind/ahead 必须是
   `-`（数不出条数，不许编），API 也取不到才是 `reason=unreachable-both`；能 fetch 时仍 `source=fetch`。
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pg = _load(ROOT / "ops" / "push_guard.py", "push_guard_freshness_under_test")

OLD = "30c83e18aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
NEW = "b1c2d3e4bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def _args(**kw) -> argparse.Namespace:
    ns = argparse.Namespace(timeout=1, keep=False, close=False, fetch_timeout=30)
    for key, value in kw.items():
        setattr(ns, key, value)
    return ns


def _wire(monkeypatch, *, old: str, new: str, fetch=(True, ""),
          proxy_up: bool = False, start_ok: bool = True, port_ok: bool = True,
          behind: int | None = 7, ahead: int | None = 0,
          api: tuple[str, str] | None = None):
    """把 cmd_fresh_check 的外部接缝全换掉，返回调用账本。

    `api`：API 对照路径的远端 sha（q-771）；默认「API 也取不到」，
    免得 fetch 失败类用例被一张能通的网悄悄改成 fresh/stale。
    """
    calls = {"fetch": 0, "stop": 0, "start": 0, "wait": 0, "api": 0}
    refs = [old]

    monkeypatch.setattr(pg, "proxy_alive", lambda *a, **k: proxy_up)
    monkeypatch.setattr(pg, "wait_proxy", lambda s: calls.__setitem__("wait", calls["wait"] + 1) or port_ok)

    class _FakeStarted:
        pid = 4321

    def _start():
        calls["start"] += 1
        return _FakeStarted() if start_ok else None

    monkeypatch.setattr(pg, "start_flclash", _start)
    monkeypatch.setattr(pg, "stop_own",
                        lambda proc, **k: calls.__setitem__("stop", calls["stop"] + 1))

    def _fake_fetch(timeout=pg.FETCH_TIMEOUT):
        calls["fetch"] += 1
        refs.append(new)
        return fetch

    monkeypatch.setattr(pg, "fetch_main", _fake_fetch)

    def _fake_api(timeout=20, retries=1):
        calls["api"] += 1
        return api if api is not None else ("", "URLError: stub-api-down")

    monkeypatch.setattr(pg, "api_remote_head", _fake_api)
    monkeypatch.setattr(pg, "_git",
                        lambda *a: refs.pop(0) if refs else "")
    monkeypatch.setattr(pg, "_rev_count",
                        lambda a, b: behind if a == old else ahead)
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    return calls


def _line(capsys) -> str:
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("FRESH_CHECK ")]
    assert len(lines) == 1, f"应恰好一行 FRESH_CHECK，实际 {lines}"
    return lines[0]


def _kv(line: str) -> dict:
    parts = line.split()
    assert parts[0] == "FRESH_CHECK" and parts[1] in {"fresh", "stale", "unreachable"}
    out = {"verdict": parts[1]}
    for token in parts[2:]:
        key, _, value = token.partition("=")
        out[key] = value
    return out


def test_fresh_when_tip_unchanged(monkeypatch, capsys):
    """旧新一致 → fresh rc=0；借来的代理不许关。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=True)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 0
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "fresh" and kv["old"] == kv["new"] == OLD[:8]
    assert kv["proxy"] == "borrowed" and calls["stop"] == 0 and calls["fetch"] == 1


def test_stale_when_tip_moved(monkeypatch, capsys):
    """tip 变了 → stale rc=1，并给出旧新 sha 与 rev-list 差异条数。"""
    _wire(monkeypatch, old=OLD, new=NEW, proxy_up=True, behind=7, ahead=0)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 1
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "stale" and kv["old"] == OLD[:8] and kv["new"] == NEW[:8]
    assert kv["behind"] == "7" and kv["ahead"] == "0" and kv["reason"] == "tip-moved"


def test_stale_when_old_ref_missing(monkeypatch, capsys):
    """本地从没 fetch 过（引用缺失）≠ tip 未变 → stale，且不许编 behind 数字。"""
    _wire(monkeypatch, old="", new=NEW, proxy_up=True)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 1
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "stale" and kv["old"] == "-" and kv["reason"] == "old-ref-missing"
    assert "behind" not in kv


def test_unreachable_when_flclash_missing(monkeypatch, capsys):
    """7890 不通且 FlClash 不存在、API 也取不到 → unreachable-both rc=2，一次 fetch 都不许发。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=False, start_ok=False)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 2
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "unreachable" and kv["reason"] == "unreachable-both"
    assert kv["via"] == "no-flclash" and kv["source"] == "api"
    assert calls["fetch"] == 0 and calls["stop"] == 0 and calls["api"] == 1


def test_unreachable_when_proxy_port_timeout(monkeypatch, capsys):
    """拉起了 FlClash 但端口没就绪、API 也取不到 → unreachable-both rc=2，并关掉自己拉起的进程树。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=False, start_ok=True, port_ok=False)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 2
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "unreachable" and kv["reason"] == "unreachable-both"
    assert kv["via"] == "proxy-timeout"
    assert calls["fetch"] == 0 and calls["stop"] == 1


def test_unreachable_when_fetch_fails(monkeypatch, capsys):
    """代理通但 fetch 失败、API 也取不到 → unreachable-both rc=2（不许当成 fresh），拉起的那棵树仍要关。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=False, start_ok=True, port_ok=True,
                  fetch=(False, "fatal: unable to access 'https://github.com/...': "
                                 "Failed to connect to github.com port 443"))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 2
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "unreachable" and kv["reason"] == "unreachable-both"
    assert kv["via"] == "fetch-failed" and calls["stop"] == 1


def test_unreachable_when_ref_absent_after_fetch(monkeypatch, capsys):
    """fetch 成功但引用仍读不到 → unreachable rc=2，不许把空 sha 当 fresh。"""
    _wire(monkeypatch, old=OLD, new="", proxy_up=True, fetch=(True, ""))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 2
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "unreachable" and kv["reason"] == "ref-absent-after-fetch"


def test_api_fresh_when_fetch_unreachable(monkeypatch, capsys):
    """代理起不来但 API 通、且远端 sha 与本地引用相同 → fresh source=api rc=0。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=False, start_ok=False, api=(OLD, ""))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 0
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "fresh" and kv["source"] == "api"
    assert kv["old"] == kv["new"] == OLD[:8] and kv["via"] == "no-flclash"
    assert "behind" not in kv and calls["fetch"] == 0


def test_api_stale_marks_counts_unavailable(monkeypatch, capsys):
    """API 通但远端 sha 变了 → stale source=api rc=1，behind/ahead 一律 `-`，不编条数。"""
    _wire(monkeypatch, old=OLD, new=NEW, proxy_up=False, start_ok=True, port_ok=True,
          fetch=(False, "fatal: unable to access"), api=(NEW, ""))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 1
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "stale" and kv["source"] == "api"
    assert kv["old"] == OLD[:8] and kv["new"] == NEW[:8]
    assert kv["behind"] == "-" and kv["ahead"] == "-"
    assert kv["reason"] == "tip-moved" and kv["via"] == "fetch-failed"


def test_api_stale_when_old_ref_missing(monkeypatch, capsys):
    """本地从没 fetch 过（引用缺失）+ fetch 失败 + API 通 → stale，old=- 且不编条数。"""
    _wire(monkeypatch, old="", new=NEW, proxy_up=False, start_ok=False, api=(NEW, ""))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 1
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "stale" and kv["source"] == "api"
    assert kv["old"] == "-" and kv["reason"] == "old-ref-missing"
    assert kv["behind"] == "-" and kv["ahead"] == "-"


def test_unreachable_both_when_api_also_fails(monkeypatch, capsys):
    """fetch 与 API 两个通道都取不到 → unreachable-both rc=2，不冒充 fresh/stale。"""
    _wire(monkeypatch, old=OLD, new="", proxy_up=True,
          fetch=(False, "fatal: unable to access"), api=("", "TimeoutError: timed out"))
    rc = pg.cmd_fresh_check(_args())
    assert rc == 2
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "unreachable" and kv["reason"] == "unreachable-both"
    assert kv["source"] == "api" and kv["via"] == "fetch-failed"
    assert kv["new"] == "-" and "behind" not in kv


def test_fetch_path_marks_source_fetch(monkeypatch, capsys):
    """代理可用时行为不变：判定与 rc 同 q-764，只是行里明确 source=fetch。"""
    _wire(monkeypatch, old=OLD, new=OLD, proxy_up=True)
    rc = pg.cmd_fresh_check(_args())
    assert rc == 0
    kv = _kv(_line(capsys))
    assert kv["verdict"] == "fresh" and kv["source"] == "fetch" and kv["proxy"] == "borrowed"


def test_started_proxy_is_closed_after_success(monkeypatch, capsys):
    """自己拉起的 FlClash：fetch 成功也要关（只关这棵进程树）。"""
    calls = _wire(monkeypatch, old=OLD, new=NEW, proxy_up=False, start_ok=True, port_ok=True)
    pg.cmd_fresh_check(_args())
    assert calls["start"] == 1 and calls["stop"] == 1


def test_keep_leaves_started_proxy_alone(monkeypatch, capsys):
    """--keep：调试用，连自己拉起的也不关。"""
    calls = _wire(monkeypatch, old=OLD, new=OLD, proxy_up=False, start_ok=True, port_ok=True)
    pg.cmd_fresh_check(_args(keep=True))
    assert calls["start"] == 1 and calls["stop"] == 0


def test_output_line_is_single_and_parseable(monkeypatch, capsys):
    """输出格式：单行、键值成对、时间可读——别的脚本要能直接 grep 这一行。"""
    _wire(monkeypatch, old=OLD, new=NEW, proxy_up=True)
    pg.cmd_fresh_check(_args())
    line = _line(capsys)
    kv = _kv(line)
    assert set(kv) >= {"verdict", "old", "new", "behind", "ahead", "proxy"}
    assert kv["elapsed"].endswith("s")


def test_fetch_env_only_injects_proxy_for_child():
    """fetch 子进程环境里才注入 7890；父进程环境不许被改（不碰系统代理）。"""
    env = pg._push_env("proxy")
    assert env["HTTPS_PROXY"] == pg.PROXY and env["NO_PROXY"] == "127.0.0.1,localhost"
