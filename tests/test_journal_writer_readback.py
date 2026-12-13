"""tests/test_journal_writer_readback.py — journal 写后读回校验（q-836）

为什么要有这一层：q-356 把并发撕裂（别的进程插队）解决了，q-486 把历史半行搬走了，
但**短写**（WriteFile 只落一部分、杀软/磁盘中途掐断）在同一把锁里照样能发生，而且事后
只表现为「某一行 json.loads 报错」——等审计发现时已经写坏很久。所以 `write()` /
`append_plaintext()` 追加完就在锁内把这一段读回来核四件事：字节数、内容、尾部换行、
逐行可解析（EVT 行按事件名/at= 前缀）。不通过就把这段搬进 `journal.corrupt.jsonl`
再截回写前偏移，日志保持纯合法 JSONL，碎片原文不丢。

本文件钉住：正常路径不误报、短写与丢换行必被抓、EVT at= 口径、读回失败不冒泡、
隔离按指纹幂等、冷却逻辑不受影响、8 进程 ×100 行 0 坏行 0 隔离。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_readback_under_test", "ops/journal.py")


def _corrupt_lines(p: Path) -> list[dict]:
    cp = jn.corrupt_path_for(p)
    if not cp.exists():
        return []
    out = []
    for line in cp.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# ------------------------------------------------------------------ 1. 正常路径


def test_正常写入_读回通过且不产生隔离文件(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    rec = jn.write({"action": "note", "detail": "正常一行"}, p)
    assert "readback" not in rec
    assert len(jn.read_all(p)) == 1
    assert jn.scan_bad_entries(p) == []
    assert _corrupt_lines(p) == []
    # 首次写入（文件都不存在）也要走校验，不能因为 stat 失败就跳过
    p2 = tmp_path / "fresh.jsonl"
    jn.write({"action": "note", "detail": "首写"}, p2)
    assert len(jn.read_all(p2)) == 1


# ------------------------------------------------------------------ 2. 短写


def test_短写_字节数不符_隔离并截回写前(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    jn.write({"action": "note", "detail": "前置一行"}, p)
    before = p.stat().st_size
    orig = jn._append_journal_bytes

    def short_write(path: Path, payload: bytes) -> None:
        orig(path, payload[: len(payload) // 2])   # 只有半个 payload 落盘

    jn._append_journal_bytes = short_write
    try:
        rec = jn.write({"action": "note", "detail": "短写这一行"}, p)
    finally:
        jn._append_journal_bytes = orig

    assert rec.get("readback") == "isolated"
    assert p.stat().st_size == before          # 坏段被截回写前偏移
    assert len(jn.read_all(p)) == 1            # 只剩前置那行，仍是纯合法 JSONL
    recs = _corrupt_lines(p)
    assert len(recs) == 1
    assert recs[0]["kind"] == jn.READBACK_KIND
    assert recs[0]["bytes_actual"] < recs[0]["bytes_expected"]
    assert any("字节数不符" in s for s in recs[0]["issues"])


# ------------------------------------------------------------------ 3. 丢换行


def test_丢换行_被识别并隔离(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    orig = jn._append_journal_bytes

    def drop_newline(path: Path, payload: bytes) -> None:
        orig(path, payload[:-1] if payload.endswith(b"\n") else payload)

    jn._append_journal_bytes = drop_newline
    try:
        rec = jn.write({"action": "note", "detail": "丢了尾换行"}, p)
    finally:
        jn._append_journal_bytes = orig

    assert rec.get("readback") == "isolated"
    assert p.stat().st_size == 0               # 写前为空 → 截回 0
    recs = _corrupt_lines(p)
    assert len(recs) == 1
    assert any("缺换行" in s for s in recs[0]["issues"])
    # 下一次正常写入不会和碎片粘连
    jn.write({"action": "note", "detail": "恢复后的第一行"}, p)
    assert len(jn.read_all(p)) == 1
    assert jn.scan_bad_entries(p) == []


# ------------------------------------------------------------------ 4. EVT 行


def test_EVT行_协议事件缺at即隔离_运维行放行(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    jn.append_plaintext("EVT=claim by=tick:q-836 id=q-836 rc=0 at=2026-12-08T06:10:00", p)
    assert len(p.read_text(encoding="utf-8").splitlines()) == 1
    assert _corrupt_lines(p) == []

    # 协议事件缺 at= → 说明这行没写完整，必须隔离
    jn.append_plaintext("EVT=claim by=tick:q-836 id=q-836 rc=0", p)
    assert len(p.read_text(encoding="utf-8").splitlines()) == 1
    recs = _corrupt_lines(p)
    assert len(recs) == 1
    assert any("缺 at=" in s for s in recs[0]["issues"])

    # 非协议运维行（本来就无时间戳）不许误伤
    jn.append_plaintext("EVT=stop_consumed｜次轮边界熄火", p)
    assert p.read_text(encoding="utf-8").splitlines()[-1].startswith("EVT=stop_consumed")
    assert len(_corrupt_lines(p)) == 1


# ------------------------------------------------------------------ 5. 读回失败不冒泡


def test_读回失败_不抛不隔离(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    orig = jn._read_region

    def boom(path: Path, start: int) -> bytes:
        raise OSError("模拟读回句柄失败")

    jn._read_region = boom
    try:
        rec = jn.write({"action": "note", "detail": "读回炸了也不许崩"}, p)
        jn.append_plaintext("EVT=claim by=x id=q-1 rc=0 at=2026-12-08T06:10:00", p)
    finally:
        jn._read_region = orig

    assert rec["detail"] == "读回炸了也不许崩"
    assert "readback" not in rec              # 无法校验 ≠ 写坏了
    assert len(jn.read_all(p)) == 1
    assert _corrupt_lines(p) == []            # 不隔离，不误伤
    assert p.read_text(encoding="utf-8").splitlines()[-1].startswith("EVT=claim")


# ------------------------------------------------------------------ 6. 隔离幂等


def test_隔离按指纹幂等_同一段只记一条(tmp_path: Path):
    p = tmp_path / "journal.jsonl"
    p.write_bytes('{"detail":"半截\n'.encode("utf-8"))
    payload = '{"detail":"完整"}\n'.encode("utf-8")
    first = jn.verify_appended(p, 0, payload, isolate=True, repair=True)
    second = jn.verify_appended(p, 0, payload, isolate=True, repair=True)  # 再校验同一段
    assert first and second
    assert len(_corrupt_lines(p)) == 1        # 按 (offset, 期望 sha256) 去重
    assert p.stat().st_size == 0              # 第一次已截回写前


# ------------------------------------------------------------------ 7. 冷却逻辑不变


def test_冷却逻辑不变_warn仍只落一行且读回通过(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(jn.DEDUP_WINDOW_ENV, raising=False)
    monkeypatch.delenv(jn.DEDUP_ENV, raising=False)
    p = tmp_path / "journal.jsonl"
    a = jn.write({"action": "warn", "detail": "同一问题", "target": "t1"}, p)
    b = jn.write({"action": "warn", "detail": "同一问题", "target": "t1"}, p)
    assert "readback" not in a and "readback" not in b
    assert b.get("dedup") == "suppressed"      # q-466 的冷却没被读回校验改掉
    assert len(jn.read_all(p)) == 1
    assert _corrupt_lines(p) == []


# ------------------------------------------------------------------ 8. 并发压测


CHILD = '''
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("journal_readback_child", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
out, tag, n = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for i in range(n):
    mod.write({"action": "note", "detail": f"{tag}-{i}:" + "x" * 200, "actor": tag}, out)
'''


def test_八进程各100行_零坏行零隔离(tmp_path: Path):
    out = tmp_path / "journal.jsonl"
    script = tmp_path / "writer.py"
    script.write_text(CHILD, encoding="utf-8")
    src = str(ROOT / "ops" / "journal.py")
    env = dict(os.environ)
    env.pop(jn.JOURNAL_PATH_ENV, None)
    procs = [subprocess.Popen([sys.executable, str(script), src, str(out), f"w{i}", "100"],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
             for i in range(8)]
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=180)
        assert proc.returncode == 0, stderr.decode("utf-8", errors="replace")[-2000:]

    rows = jn.read_all(out)
    assert len(rows) == 800
    assert jn.scan_bad_entries(out) == []
    assert _corrupt_lines(out) == []
    assert len({r["detail"].split("-")[0] for r in rows}) == 8
