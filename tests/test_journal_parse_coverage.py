"""tests/test_journal_parse_coverage.py — journal 解析覆盖率哨兵（q-766）的单测。

守六件事：
  1 空文件不除零、rc=0（0 行没有占比可言）；
  2 全坏行 → 四类里只有 torn_fragment，覆盖率 0%，rc 仍是 0（量尺不是闸门）；
  3 单条撕裂：前半截 + 后半截相邻 → 配对成功、字节证据齐全，且**原文件一个字节都没动**；
  4 真实账本端到端：四类加起来 = 物理行数、占比和为 1、json 占绝对多数、EVT 有 JSON 孪生；
  5 缺文件 rc=2；
  6 EVT 行字段解析（by/id/rc/at/reason）与 CRLF/BOM 不误判成坏行。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


jpc = _load("journal_parse_coverage_under_test", "scripts/journal_parse_coverage.py")


def _rec(ts: str, actor: str, action: str) -> bytes:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "target": "ops/.git_write.lock", "detail": "测试行",
                       "pid": 992, "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False).encode()


def _write(tmp_path, payload: bytes, name="journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_bytes(payload)
    return p


def test_empty_file_no_zero_division(tmp_path):
    p = _write(tmp_path, b"")
    r = jpc.analyze(p.read_bytes(), label=str(p))
    assert r["lines"] == 0
    assert set(r["counts"]) == set(jpc.KINDS)
    assert set(r["counts"].values()) == {0}
    assert set(r["ratios"].values()) == {0.0}
    assert jpc.main(["--path", str(p)]) == 0


def test_all_bad_lines_are_torn(tmp_path):
    # 全是半截：两条孤立尾巴 + 一条孤立开头，没有一条能解析成 JSON
    payload = b't": "DESKTOP-XXXXXXX"}\n{"ts": "2026-12-07T07:2\n}"\n'
    p = _write(tmp_path, payload)
    r = jpc.analyze(p.read_bytes(), label=str(p))
    assert r["counts"]["torn_fragment"] == 3
    assert r["counts"]["json"] == 0 and r["counts"]["legacy_evt"] == 0
    assert r["ratios"]["torn_fragment"] == 1.0
    assert sum(r["ratios"].values()) == 1.0
    assert jpc.main(["--path", str(p)]) == 0


def test_single_tear_pairs_and_never_writes_back(tmp_path):
    """一次 write 被切成两段：头缺收尾 + 尾缺头，相邻且拼回可解析。

    同时钉死「只读」：analyze + --json CLI 跑完，文件字节与 sha256 必须一模一样。
    """
    full = json.dumps({"ts": "2026-12-07T07:29:54", "actor": "tick:q-275", "task": "",
                       "action": "gitunlock", "target": "ops/.git_write.lock",
                       "detail": "释放写锁", "pid": 992,
                       "host": "DESKTOP-XXXXXXX"}, ensure_ascii=False)
    cut = full.index('"host"')
    payload = (_rec("2026-12-07T07:29:53", "tick:q-275", "gitlock") + b"\n"
               + full[:cut].encode() + b"\n" + full[cut:].encode() + b"\n")
    p = _write(tmp_path, payload)
    before = hashlib.sha256(p.read_bytes()).hexdigest()

    r = jpc.analyze(p.read_bytes(), label=str(p))
    assert r["torn_total"] == 2
    assert len(r["tear_pairs"]) == 1
    pair = r["tear_pairs"][0]
    assert pair["head_lineno"] == 2 and pair["tail_lineno"] == 3
    assert pair["joined_ok"] is True
    assert pair["head_bytes"] + pair["tail_bytes"] == pair["joined_bytes"]
    assert r["torn_unpaired"] == []

    assert jpc.main(["--path", str(p), "--json"]) == 0
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before, "哨兵不许写回 journal"


def test_real_journal_end_to_end():
    if not REAL_JOURNAL.is_file():
        return  # 换机/裁剪仓库时跳过，不假红
    raw = REAL_JOURNAL.read_bytes()
    r = jpc.analyze(raw, label=str(REAL_JOURNAL))
    assert r["lines"] == len(jpc.split_lines(raw))
    assert sum(r["counts"].values()) == r["lines"]
    assert abs(sum(r["ratios"].values()) - 1.0) < 1e-6
    assert r["counts"]["json"] > 0 and r["counts"]["empty"] == 0
    # EVT 明文行必须被认出来（协议 v2），且 claim / claim_fail 全部有 JSON 孪生——
    # 这是「只读 JSON 的审计在认领域不丢数」的证据，数字变化了就说明双写断了
    twins = r["twins"]
    assert twins["evt_total"] > 0
    for fam in ("claim", "claim_fail"):
        cell = twins["by_family"].get(fam, {})
        if cell.get("evt"):
            assert cell["twin"] == cell["evt"], f"{fam} 的 EVT 行出现无孪生：{cell}"


def test_missing_file_returns_2(tmp_path):
    assert jpc.main(["--path", str(tmp_path / "nope.jsonl")]) == 2


def test_legacy_evt_fields_and_line_endings(tmp_path):
    evt = "EVT=claim_fail by=q-542 id=q-557 rc=7 at=2026-12-07T14:33:09 reason=并发已满 8/8".encode()
    loose = "EVT=stop_consumed｜熄火收口，停止信号已消费".encode()
    bom_line = b"\xef\xbb\xbf" + _rec("2026-12-07T07:29:53", "tick:q-275", "gitlock")
    crlf_line = _rec("2026-12-07T07:29:54", "tick:q-275", "gitunlock") + b"\r"
    payload = b"\n".join([evt, loose, bom_line, crlf_line, b""])  # 末尾换行：不该多算一行空行
    p = _write(tmp_path, payload)
    r = jpc.analyze(p.read_bytes(), label=str(p))
    assert r["lines"] == 4, r["by_date"]
    assert r["counts"]["json"] == 2, "BOM 首行与 CRLF 尾行都该算 json"
    assert r["counts"]["legacy_evt"] == 2 and r["counts"]["empty"] == 0

    recs = {rec["lineno"]: rec for rec in
            ({"lineno": i + 1, **jpc.classify(line)} for i, line in enumerate(jpc.split_lines(p.read_bytes())))}
    assert recs[1]["evt_family"] == "claim_fail" and recs[1]["evt_by"] == "q-542"
    assert recs[1]["evt_id"] == "q-557" and recs[1]["evt_rc"] == "7"
    assert recs[1]["ts"] == "2026-12-07T14:33:09"
    assert recs[2]["subtype"] == "loose" and recs[2]["ts"] is None
