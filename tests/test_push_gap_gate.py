"""tests/test_push_gap_gate.py — push 缺痕回归闸门（q-806）

钉死 acceptance 的四档：

1. 无新增 → rc=0；
2. 出现基线之外的不可归因项 → rc=1，并**逐条点名**（时间 / actor / 原因）；
3. 基线缺失 / 不可解析 / 结构不对 → rc=2（闸门自己坏了，不许当 PASS）；
4. 基线项在本次名单里消失 → 不算失败，只报「已不在名单」。

外加三条口径护栏：

5. 匹配按 `(ts, actor, detail 前缀)` 键、**不比条数**：同一秒同一 actor 的同一句话
   被记成两行（两台 host 各一行），行数 2 > 基线 1，但不报新增；
6. `reason` 不进键：同一条记录的判定从 `no_commit_evidence` 漂成 `sha_not_local`
   不是新洞，只提示「判定变化」；
7. `detail_prefix` 是**字面前缀**，detail 后面追加了内容仍能对上（不因 append 误报新增）。

以及生件：`--dump-baseline` 写出的基线能被 `load_baseline` 原样读回，再跑闸门 rc=0。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUT = "2026-12-07T08:37:31"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load("push_gap_gate_under_test", "scripts/push_gap_gate.py")

TB_UNKNOWN = ("推送失败[无代理直连] cls=unknown｜Traceback (most recent call last):"
              "｜next=换通道自动重试 1 次")
TB_OTHER = ("推送失败[无代理直连] cls=dns_fail｜name resolution failed"
            "｜next=换通道自动重试 1 次")
REMOTE_NOT_LOCAL = ("推送失败[无代理直连] cls=tls_reset｜remote head "
                    "798bc28b7938ee57de1b201cb9c0f740635b58a1｜next=换通道自动重试 1 次")
OK_LINE = "直连推送成功 local abc12345 → remote def67890（tree 一致）"


def _push(ts: str, detail: str, actor: str = "manual", host: str = "DESKTOP-XXXXXXX",
          pid: int = 1000) -> dict:
    return {"ts": ts, "actor": actor, "task": "", "action": "push",
            "target": "github:main", "detail": detail, "pid": pid, "host": host}


def _journal(tmp_path: Path, recs: list[dict]) -> Path:
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                 encoding="utf-8")
    return p


def _entry(ts: str, actor: str, detail: str, reason: str = "no_commit_evidence",
           prefix_len: int = mod.DEFAULT_PREFIX_LEN) -> dict:
    return mod.entry_from_record({"ts": ts, "actor": actor, "detail": detail,
                                  "reason": reason}, prefix_len)


def _baseline(path: Path, entries: list[dict], **doc) -> Path:
    payload = {"version": 1, "task": "test", "created_at": "2026-12-08T05:00:00+08:00",
               "source": "test fixture", "prefix_len": mod.DEFAULT_PREFIX_LEN,
               "items": entries}
    payload.update(doc)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_no_new_returns_rc0(tmp_path: Path, capsys):
    j = _journal(tmp_path, [
        _push("2026-12-08T02:00:10", TB_UNKNOWN),
        _push("2026-12-08T02:05:10", TB_OTHER),
        _push("2026-12-08T03:00:00", OK_LINE),
    ])
    b = _baseline(tmp_path / "b.json", [
        _entry("2026-12-08T02:00:10", "manual", TB_UNKNOWN),
        _entry("2026-12-08T02:05:10", "manual", TB_OTHER),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 0
    out = capsys.readouterr().out
    assert "PASS rc=0" in out
    assert "基线 2 条" in out


def test_new_item_is_named_on_stderr_rc1(tmp_path: Path, capsys):
    j = _journal(tmp_path, [
        _push("2026-12-08T02:00:10", TB_UNKNOWN, actor="tick:q-785"),
        _push("2026-12-08T05:30:00", TB_OTHER, actor="tick:q-9"),
    ])
    b = _baseline(tmp_path / "b.json", [
        _entry("2026-12-08T02:00:10", "tick:q-785", TB_UNKNOWN),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 1
    captured = capsys.readouterr()
    assert "FAIL rc=1" in captured.out
    # 逐条点名：时间 + actor + 原因，而不是只报一个总数
    assert "2026-12-08T05:30:00" in captured.err
    assert "tick:q-9" in captured.err
    assert "不可归因·无任何提交/机制证据" in captured.err


def test_baseline_missing_returns_rc2(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T05:30:00", TB_UNKNOWN)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(tmp_path / "nope.json")]) == 2
    err = capsys.readouterr().err
    assert "GATE_ABORT rc=2" in err and "基线文件不存在" in err


def test_baseline_unparseable_returns_rc2(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T05:30:00", TB_UNKNOWN)])
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\x00\xffnot-json{{{")
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(bad)]) == 2
    assert "基线读不动" in capsys.readouterr().err


def test_baseline_without_items_returns_rc2(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T05:30:00", TB_UNKNOWN)])
    bad = tmp_path / "shape.json"
    bad.write_text(json.dumps({"version": 1}), encoding="utf-8")
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(bad)]) == 2
    assert "基线缺 items 列表" in capsys.readouterr().err


def test_same_key_duplicate_rows_are_not_new(tmp_path: Path, capsys):
    # 同一秒、同一 actor、同一句话，在两台 host 各记一行：两行都是不可归因
    # （同秒并发按 host 分桶，各只有 1 条）。行数 2 > 基线 1，键相同 → 不报新增。
    j = _journal(tmp_path, [
        _push("2026-12-08T02:00:10", TB_UNKNOWN, host="DESKTOP-XXXXXXX", pid=1),
        _push("2026-12-08T02:00:10", TB_UNKNOWN, host="OTHER-BOX", pid=2),
    ])
    b = _baseline(tmp_path / "b.json", [_entry("2026-12-08T02:00:10", "manual", TB_UNKNOWN)])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 0
    out = capsys.readouterr().out
    assert "不可归因 2（去重后 2）" in out
    assert "基线对上 2 条" in out


def test_reason_drift_on_same_key_is_not_new(tmp_path: Path, capsys):
    # 基线记的是 no_commit_evidence，本次同一句里有 remote head 且本地库没有 → sha_not_local。
    # 键（ts/actor/前缀）相同 ⇒ 不算新增，只提示判定变化。
    j = _journal(tmp_path, [_push("2026-12-08T04:02:09", REMOTE_NOT_LOCAL)])
    b = _baseline(tmp_path / "b.json", [
        _entry("2026-12-08T04:02:09", "manual", REMOTE_NOT_LOCAL, reason="no_commit_evidence"),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)],
                    resolver=lambda sha: "") == 0
    out = capsys.readouterr().out
    assert "判定变化 1 条" in out
    assert "同键但判定变了" in out


def test_detail_prefix_matches_extended_detail(tmp_path: Path, capsys):
    # 基线只存前 32 字符；本次 detail 后面追加了 next 尾巴，仍应命中同一条。
    j = _journal(tmp_path, [_push("2026-12-08T02:00:10", TB_UNKNOWN + "｜重试 2/2")])
    b = _baseline(tmp_path / "b.json", [
        _entry("2026-12-08T02:00:10", "manual", TB_UNKNOWN, prefix_len=32),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 0


def test_resolved_baseline_item_is_not_failure(tmp_path: Path, capsys):
    j = _journal(tmp_path, [_push("2026-12-08T02:00:10", TB_UNKNOWN)])
    b = _baseline(tmp_path / "b.json", [
        _entry("2026-12-08T02:00:10", "manual", TB_UNKNOWN),
        _entry("2026-12-08T02:02:17", "manual", TB_OTHER),
    ])
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 0
    out = capsys.readouterr().out
    assert "基线项已不在不可归因名单" in out
    assert "2026-12-08T02:02:17" in out


def test_dump_baseline_roundtrip(tmp_path: Path, capsys):
    j = _journal(tmp_path, [
        _push("2026-12-08T02:00:10", TB_UNKNOWN),
        _push("2026-12-08T02:05:10", TB_OTHER),
    ])
    b = tmp_path / "b.json"
    capsys.readouterr()
    assert mod.main(["--journal", str(j), "--dump-baseline", str(b)]) == 0
    assert "BASELINE_WRITTEN" in capsys.readouterr().out

    meta, items, why = mod.load_baseline(b)
    assert why == "" and len(items) == 2
    assert meta["task"] == "q-806" and meta["prefix_len"] == mod.DEFAULT_PREFIX_LEN
    assert items[0]["detail_prefix"] and TB_UNKNOWN.startswith(items[0]["detail_prefix"])

    assert mod.main(["--journal", str(j), "--baseline", str(b)]) == 0
    assert "PASS rc=0" in capsys.readouterr().out


def test_dump_baseline_writes_baseline_since_iso_offset(tmp_path: Path):
    """q-845：dump 出的 doc 必须带 baseline_since（ISO 带偏移），供 --age-from since 起算。"""
    j = _journal(tmp_path, [_push("2026-12-08T02:00:10", TB_UNKNOWN)])
    b = tmp_path / "b.json"
    assert mod.main(["--journal", str(j), "--dump-baseline", str(b)]) == 0

    doc = json.loads(b.read_text(encoding="utf-8"))
    assert "baseline_since" in doc and doc["baseline_since"]
    since = datetime.fromisoformat(doc["baseline_since"])
    assert since.tzinfo is not None                      # 带偏移，不是裸本地时间
    assert doc["baseline_since"] == doc["created_at"]    # 同一次 dump 取同一时刻
    assert abs((since - datetime.now().astimezone()).total_seconds()) < 600

    meta, _items, why = mod.load_baseline(b)
    assert why == ""
    assert meta["baseline_since"] == doc["baseline_since"]
