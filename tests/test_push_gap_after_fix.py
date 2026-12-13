"""tests/test_push_gap_after_fix.py — 缺 local sha 的逐条归因（q-785）

钉死 `scripts/push_gap_after_fix.py` 的口径与退出码（acceptance 四档）：

1. 切点后没有缺 sha 记录 → rc=0，不把「没洞」报成失败；
2. 有不可归因项 → rc=1，并**逐条点名**（时间 / actor / 原因），不只给个数；
3. journal 不可读（整份是撕裂残片、没有一条 push）→ rc=2；
4. 全部可归因 → rc=0，三类各认一次：同秒 ≥2 路并发、detail 自带可解析 sha、
   `[simulate]` 失败注入已知分支。

另加两条口径护栏：

5. 同秒但**不同 host** 不算并发（host 维度真的参与判类，不是摆设）；
6. 切点**之前**的缺 sha 记录不进本任务名单（q-365 修的是切点之后）。

以及生件：报告里两张名单、逐条表、host 分桶与同秒分桶都在，数字与 `--json` 一致。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUT = "2026-12-07T08:37:31"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load("push_gap_after_fix_under_test", "scripts/push_gap_after_fix.py")


def _push(ts: str, detail: str, actor: str = "manual", host: str = "DESKTOP-XXXXXXX",
          pid: int = 1000, target: str = "github:main") -> dict:
    return {"ts": ts, "actor": actor, "task": "", "action": "push", "target": target,
            "detail": detail, "pid": pid, "host": host}


OK_LINE = "直连推送成功 local abc12345 → remote def67890（tree 一致）"
SIM_429 = ("推送失败[simulate] cls=rate_limit｜API ERR status=429 method=GET "
           "path=/git/ref/heads/main｜next=2026-12-07 12:30:25 自动重试")
TB_UNKNOWN = ("推送失败[无代理直连] cls=unknown｜Traceback (most recent call last):"
              "｜next=换通道自动重试 1 次")
NAMED_COMMIT = "q-663 提交 7def984（4 文件 627 行）"
REMOTE_NOT_LOCAL = ("推送失败[无代理直连] cls=tls_reset｜remote head "
                    "798bc28b7938ee57de1b201cb9c0f740635b58a1｜next=换通道自动重试 1 次")


def _journal(tmp_path: Path, recs: list[dict]) -> Path:
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                 encoding="utf-8")
    return p


def test_no_gap_after_cutoff_returns_rc0(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-07T09:00:00", OK_LINE),
                            _push("2026-12-08T01:00:00", OK_LINE)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "没有缺 local sha" in out


def test_unattributable_is_named_on_stderr_rc1(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T02:00:10", TB_UNKNOWN, actor="tick:q-9", pid=9),
                            _push("2026-12-08T02:00:11", OK_LINE)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 1
    captured = capsys.readouterr()
    assert "不可归因" in captured.out
    # 逐条点名：时间 + actor + 原因，而不是只报一个总数
    assert "2026-12-08T02:00:10" in captured.err
    assert "tick:q-9" in captured.err
    assert "不可归因·无任何提交/机制证据" in captured.err


def test_corrupt_journal_returns_rc2(tmp_path: Path, capsys):
    p = tmp_path / "j.jsonl"
    p.write_bytes(b"\x00\x01\xffnot-json{{{ \x00" * 5)
    capsys.readouterr()
    assert mod.main(["--journal", str(p), "--no-write"]) == 2
    assert "判不了" in capsys.readouterr().err


def test_same_second_concurrency_is_attributable(tmp_path: Path, capsys):
    # 同一秒、同一 host、两个不同 pid：并发窗口 → 可归因
    j = _journal(tmp_path, [
        _push("2026-12-07T12:30:02", SIM_429, pid=9392),
        _push("2026-12-07T12:30:02", TB_UNKNOWN, pid=10536),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "可归因 2" in out and "不可归因 0" in out
    payload = _payload(tmp_path, j)
    assert {i["reason"] for i in payload["items"]} == {"same_second_concurrency"}
    assert all(i["second_push"] == 2 for i in payload["items"])


def test_same_second_other_host_is_not_concurrency(tmp_path: Path, capsys):
    # 同一秒但不是同一台机器 → 不能算「多路并发」，两条都应是不可归因
    j = _journal(tmp_path, [
        _push("2026-12-07T12:30:02", TB_UNKNOWN, host="DESKTOP-XXXXXXX"),
        _push("2026-12-07T12:30:02", TB_UNKNOWN, host="OTHER-BOX"),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 1
    payload = _payload(tmp_path, j)
    assert payload["hosts"].keys() == {"DESKTOP-XXXXXXX", "OTHER-BOX"}
    assert all(i["reason"] == "no_commit_evidence" for i in payload["items"])


def test_text_sha_resolved_locally_is_attributable(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-07T23:14:22", NAMED_COMMIT, actor="tick:q-663")])
    capsys.readouterr()
    fake = lambda sha: "commit" if sha == "7def984" else ""
    assert mod.main(["--journal", str(j), "--no-write"], resolver=fake) == 0
    payload = _payload(tmp_path, j, resolver=fake)
    assert payload["items"][0]["reason"] == "sha_in_text"
    assert "7def984 本地对象库=commit" in payload["items"][0]["evidence"]


def test_text_sha_not_in_local_repo_is_unattributable(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T04:02:09", REMOTE_NOT_LOCAL)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"], resolver=lambda sha: "") == 1
    payload = _payload(tmp_path, j, resolver=lambda sha: "")
    assert payload["items"][0]["reason"] == "sha_not_local"
    assert "不存在" in payload["items"][0]["evidence"]


def test_simulate_branch_is_known_and_attributable(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-07T12:50:47", SIM_429)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 0
    payload = _payload(tmp_path, j)
    assert payload["items"][0]["reason"] == "simulated_branch"


def test_records_before_cutoff_are_not_in_scope(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-07T08:00:00", TB_UNKNOWN),
                            _push("2026-12-07T09:00:00", OK_LINE)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "切点后 push 1" in out


def test_report_has_both_lists_and_numbers_match_json(tmp_path: Path, capsys):
    md = tmp_path / "r.md"
    j = _journal(tmp_path, [
        _push("2026-12-07T12:30:03", SIM_429, pid=33668),
        _push("2026-12-07T12:30:03", TB_UNKNOWN, pid=8036),
        _push("2026-12-07T23:14:22", NAMED_COMMIT, actor="tick:q-663"),
        _push("2026-12-08T02:00:10", TB_UNKNOWN),
    ])
    capsys.readouterr()
    fake = lambda sha: "commit" if sha == "7def984" else ""
    assert mod.main(["--journal", str(j), "--md-out", str(md)], resolver=fake) == 1
    text = md.read_text(encoding="utf-8")
    payload = _payload(tmp_path, j, resolver=fake)
    assert "## 可归因名单（3 条）" in text
    assert "## 不可归因名单（1 条）" in text
    assert "## 按 host 分桶" in text and "## 按同秒并发 push 数分桶（缺 sha 记录）" in text
    assert "| 同秒 push 数 | 缺 sha 条数 | 可归因 | 不可归因 |" in text
    assert "| # | 时间 | actor | task | host | err | 同秒 push | 判定 | 原文 |" in text
    assert f"| 切点后 push 记录 | {payload['after_n']} |" in text
    assert f"| **仍缺 local sha** | {payload['missing_n']} |" in text
    assert "2026-12-08T02:00:10" in text


def _payload(tmp_path: Path, j: Path, resolver=None) -> dict:
    """跑 --json 拿机器读口径；resolver 走 main 的注入参数，测试不依赖真 git。"""
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.main(["--journal", str(j), "--json"], resolver=resolver)
    return json.loads(buf.getvalue())
