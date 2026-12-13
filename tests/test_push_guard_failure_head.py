"""tests/test_push_guard_failure_head.py — 失败事件要指回本地提交（q-800）

失败行原来只有 `cls/detail/next`：积压里同时躺着几条 429，事后只能靠时间戳猜
「这条是哪个提交推不上去的」。这里钉四件事：

1. 7 类失败分支（rate_limit/proxy_dead/dns/tls_reset/auth/diverged/unknown）的
   detail 都带 `head=<8 位本地 sha 或 ?>`，cls/next 原样保留，失败行仍是 3 个 `｜` 分隔；
2. 取 head 只读 rev-parse；读不到/不是 sha 一律降级 `?`，不抛异常；
3. 落盘的 JSONL 里 detail 与 head 字段都在；
4. 成功路径（PUSH OK / UNVERIFIED）一个字都不加 head。
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pg = _load(ROOT / "ops" / "push_guard.py", "push_guard_head_under_test")

HEAD = "0123456789abcdef0123456789abcdef01234567"
SHA8 = re.compile(r"[0-9a-f]{8}")


def _fail_res(cls: str) -> dict:
    """用演练错误串造一条该分类的失败结果；unknown 单独喂无法识别的串。"""
    if cls == "unknown":
        return pg.classify_push("weird transport error, exit rc=1", rc=1)
    return pg.classify_push(pg._SIMULATED_ERRORS[cls], rc=1, hung=cls == "hung")


def test_all_failure_classes_carry_head():
    """7 类失败的 detail 都以 head=<sha8> 开头，且不吞掉原始错误首行。"""
    for cls in ("rate_limit", "proxy_dead", "dns", "tls_reset", "auth", "diverged", "unknown"):
        res = _fail_res(cls)
        assert res["cls"] == cls, f"演练串分类漂了：{cls} → {res['cls']}"
        annotated = pg.annotate_fail(res, head=HEAD)
        assert annotated["detail"].startswith("head=01234567｜"), cls
        assert annotated["detail"].split("｜", 1)[1] == res["detail"], cls
        # 判定字段一个字都不许动：cls/next/retry/rc 语义与改前一致
        assert annotated["cls"] == res["cls"] and annotated["next"] == res["next"]
        assert annotated["retry"] == res["retry"] and annotated["head"] == HEAD[:8]


def test_head_unreadable_degrades_to_question_mark(monkeypatch, capsys):
    """HEAD 读不到 / 不是 sha / 抛异常 → 一律 head=?，不抛、不中断。"""
    res = _fail_res("rate_limit")

    monkeypatch.setattr(pg, "local_head", lambda: "")
    assert pg.annotate_fail(res)["head"] == "?"
    assert pg.annotate_fail(res)["detail"].startswith("head=?｜")

    monkeypatch.setattr(pg, "local_head", lambda: "not-a-sha")
    assert pg.annotate_fail(res)["head"] == "?"

    monkeypatch.setattr(pg, "local_head", lambda: (_ for _ in ()).throw(RuntimeError("git gone")))
    bad = pg.annotate_fail(res)  # 不许把异常带出来
    assert bad["head"] == "?" and bad["detail"].startswith("head=?｜")
    err = capsys.readouterr().err
    assert "WARN" in err and "RuntimeError" in err, "降级也要留一行证据，不许静默吞掉"


def test_head_tag_matches_real_repo_head_read_only():
    """真仓里取到的就是 HEAD 前 8 位（只读 rev-parse，与 git 自己的输出逐位相等）。"""
    real = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                          capture_output=True, text=True, check=True)
    assert pg.head_tag() == real.stdout.strip()[:8]


def test_fail_line_keeps_cls_and_next_fields():
    """失败行仍以 cls= 打头、next= 收尾；head 只在 detail 段里，原错误首行一字不改。"""
    res = pg.annotate_fail(_fail_res("rate_limit"), head=HEAD)
    line = pg.format_fail_line(res)
    parts = line.split("｜")
    assert parts[0] == "PUSH FAIL"
    assert parts[1] == "cls=rate_limit"
    assert parts[2] == "detail=head=01234567"
    assert parts[-1] == f"next={res['next']}"
    assert "｜".join(parts[3:-1]) == res["detail"].split("｜", 1)[1]


def test_annotate_fail_is_idempotent():
    """record 与 print 各调一次也不许叠出两个 head=。"""
    once = pg.annotate_fail(_fail_res("dns"), head=HEAD)
    twice = pg.annotate_fail(pg.annotate_fail(_fail_res("dns"), head=HEAD), head="deadbeef")
    assert once["detail"].count("head=") == 1
    assert twice["detail"].count("head=") == 1
    assert twice["detail"].startswith(f"head={HEAD[:8]}｜")


def test_simulate_cli_rc1_prints_head_and_records_it(monkeypatch, tmp_path, capsys):
    """真机失败注入：rc=1、stdout 带 head=、JSONL 里 head 与 detail 同源。"""
    log = tmp_path / "f.jsonl"
    monkeypatch.setattr(pg, "FAILURE_LOG", log)
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)

    rc = pg.main(["--simulate-fail", "dns"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "PUSH FAIL｜cls=dns｜detail=head=" in out
    rec = json.loads(log.read_text(encoding="utf-8").strip())
    assert rec["cls"] == "dns" and rec["via"] == "simulate"
    assert re.fullmatch(r"[0-9a-f]{8}|\?", rec["head"])
    assert rec["detail"].startswith(f"head={rec['head']}｜")


def test_retryable_failure_path_report_carries_head(monkeypatch, tmp_path, capsys):
    """不可重试的 auth 分支走 _fail_report：rc=1、落盘与 stdout 都带 head=。"""
    log = tmp_path / "f.jsonl"
    monkeypatch.setattr(pg, "FAILURE_LOG", log)
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT:
                        (False, "API ERR status=401 BODY: Bad credentials"))
    monkeypatch.setattr(pg, "proxy_alive", lambda t=0.5: False)
    monkeypatch.setattr(pg, "start_flclash", lambda: None)
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "unknown", "local_head": "", "remote_head": "", "error": ""})

    rc = pg.main([])
    out = capsys.readouterr().out

    assert rc == 1
    assert "PUSH FAIL｜cls=auth｜detail=head=" in out
    rec = json.loads(log.read_text(encoding="utf-8").strip())
    assert rec["cls"] == "auth" and rec["head"] in out


def test_success_path_has_no_head(monkeypatch, capsys):
    """成功路径（PUSH OK / UNVERIFIED）不留 head——它只属于失败事件。"""
    monkeypatch.setattr(pg, "run_push", lambda use_proxy, timeout=pg.PUSH_TIMEOUT:
                        (True, "update ref: 200\n"))
    monkeypatch.setattr(pg, "divergence",
                        lambda: {"state": "same", "local_head": HEAD, "remote_head": HEAD, "error": ""})
    monkeypatch.setattr(pg, "jlog", lambda *a, **k: None)

    rc = pg.main([])
    out = capsys.readouterr().out

    assert rc == 0
    assert "PUSH OK" in out
    assert "head=" not in out and "PUSH FAIL" not in out
