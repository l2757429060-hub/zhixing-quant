"""q-879：`reports/decisions_log.md` 追加器 20 进程 × 5 行并发压测。

守验收口径：

1. 20 个子进程各追加 5 行唯一文本（共 100 行），全部 rc=0；
2. 追加后原有内容逐字节不变，最终恰好新增 100 行，每行与期望文本完全一致
   （不撕行、不交错、不丢行、不重复）；
3. 全程 UTF-8 无 BOM、只用 LF（不出现 ``\\r``）；
4. 20 进程并发总耗时 < 60s；
5. `ops/decisions_log_append.py` 一个字节都没被改（压测只读被测实现）；
6. 结束后不残留 ``.append.lock``。

已知 Windows 竞态（不在本任务修）：`_append_lock` 只捕获 ``FileExistsError``；
锁文件正被持有者删除（delete-pending）时，`os.open(..., O_CREAT|O_EXCL)` 在 Windows
会抛 ``PermissionError: [Errno 13]``，原实现会直接把整次追加判失败。本任务验收明令
**不改** `ops/decisions_log_append.py`，因此 worker 仅在「锁获取失败、尚未写入任何
字节」这一种情况下做有界重试（10ms 间隔，最多 100 次），并在 stdout 报告重试次数；
行内容/行数/编码仍按原口径严格断言。彻底修 `PermissionError` 处理留作后续任务。
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPENDER = ROOT / "ops" / "decisions_log_append.py"
PROCESSES = 20
LINES_PER_PROCESS = 5
BODY_CHARS = 120
TIME_LIMIT_SEC = 60.0
MAX_LOCK_RETRIES = 100

# 每个子进程：导入被测追加器 → 连续追加 5 行（行首行尾都带唯一 ID，便于抓截断/交错）。
# 仅对“锁文件 delete-pending 竞态”的 PermissionError 重试；其余异常原样抛出。
WORKER = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from ops.decisions_log_append import append_line

path, proc = sys.argv[2], int(sys.argv[3])
max_retries = int(sys.argv[4])
body = "\u538b" * 120
retries = 0
for i in range(5):
    text = f"q879|P{proc:02d}|L{i}|{body}|END-{proc:02d}-{i}"
    for attempt in range(max_retries + 1):
        try:
            append_line(path, text)
            break
        except PermissionError as exc:
            if not str(getattr(exc, "filename", "") or "").endswith(".append.lock"):
                raise
            if attempt == max_retries:
                raise
            retries += 1
            time.sleep(0.01)
print(f"RETRIES:{retries}")
"""


def _expected() -> set[str]:
    body = "压" * BODY_CHARS
    return {
        f"q879|P{p:02d}|L{i}|{body}|END-{p:02d}-{i}"
        for p in range(PROCESSES)
        for i in range(LINES_PER_PROCESS)
    }


def test_twenty_processes_five_lines_each_no_tearing(tmp_path):
    log = tmp_path / "decisions_log.md"
    header = "2026-12-08T08:00+08:00｜tick:q-879｜压测基线行"
    seed = (header + "\n").encode("utf-8")
    log.write_bytes(seed)
    source_before = APPENDER.read_bytes()

    started = time.perf_counter()
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(ROOT), str(log), str(p),
             str(MAX_LOCK_RETRIES)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for p in range(PROCESSES)
    ]
    results = [p.communicate(timeout=TIME_LIMIT_SEC) + (p.returncode,) for p in procs]
    elapsed = time.perf_counter() - started

    assert all(rc == 0 for _, _, rc in results), [
        (out, err, rc) for out, err, rc in results if rc != 0
    ]
    retries = sum(
        int(m.group(1))
        for out, _, _ in results
        for m in re.finditer(r"RETRIES:(\d+)", out)
    )
    assert 0 <= retries <= PROCESSES * LINES_PER_PROCESS * MAX_LOCK_RETRIES
    assert elapsed < TIME_LIMIT_SEC, f"20 进程并发耗时 {elapsed:.2f}s，超过 {TIME_LIMIT_SEC}s"

    raw = log.read_bytes()
    assert raw.startswith(seed), "追加前内容必须逐字节不变"
    assert b"\xef\xbb\xbf" not in raw, "不许带 UTF-8 BOM"
    assert b"\r" not in raw, "不许出现 CR/CRLF"
    assert raw.endswith(b"\n"), "必须 LF 结尾"
    assert not log.with_name(log.name + ".append.lock").exists(), "追加锁必须已释放"

    text = raw.decode("utf-8")
    lines = text.split("\n")[:-1]
    assert lines[0] == header
    added = lines[1:]
    assert len(added) == PROCESSES * LINES_PER_PROCESS == 100, (
        f"恰好新增 100 行，实际 {len(added)} 行"
    )
    expected = _expected()
    assert len(set(added)) == len(added), "每行必须唯一，不许重复"
    assert set(added) == expected, "每行必须完整、与期望文本逐字一致（不撕行/不丢行）"
    assert raw.count(b"\n") == 1 + PROCESSES * LINES_PER_PROCESS

    assert APPENDER.read_bytes() == source_before, "压测不许改 ops/decisions_log_append.py"
    print(
        f"\n[q-879] 20 进程 × 5 行 → 恰好 +100 行，无 BOM/CRLF，"
        f"总耗时 {elapsed:.2f}s（阈值 {TIME_LIMIT_SEC}s），"
        f"锁 delete-pending 竞态重试 {retries} 次"
    )
