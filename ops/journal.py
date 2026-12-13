"""ops/journal.py — 统一工作日志：谁、什么时候、干了什么

用户 2026-12-06 的要求：「工作必须留痕，谁干的啥时候干的干了啥都要写在日志系统里」。

在此之前事实散在四处：`data/logs/handoff.jsonl`（起停）、`ops/queue.json`（认领/收口）、
`reports/decisions_log.md`（人读取舍）、`reports/reviews/`（复核）。各自都对，但没有一个
地方能回答「今晚 22:40 那会儿到底是谁在改 ops/queue.py」。并发 tick 一多，decisions_log
还会时间戳乱序——人写的日志天然不靠谱。

所以这里只做一件事：**append-only 的机器日志**，由必经路径自动写，不指望 agent 自觉。

    data/logs/journal.jsonl    一行一个事件
    {ts, actor, task, action, target, detail, pid, host}

actor 优先级：`--actor` > 环境变量 `ASTOCK_ACTOR` > `manual`。
派工器唤起 tick 时注入 `ASTOCK_ACTOR=tick:<队列任务号>`，所以每条 commit/推送/收口
都自动带上「哪个 tick 干的」。

自动挂点（不需要人记）：
    queue.py       claim / done / fail / progress / add
    push_guard.py  每次推送的结果（含 local/remote sha）
    review.py      mark / enroll
    dispatcher.py  每次唤起 tick

并发安全（q-356，2026-07 实测）：
    8 路 tick 同时写，2026-12-07T07:29:54 出现一条被劈成两半的行（第 2146/2147 行）——
    数据其实没丢，前半截 `…"host": "DESKTOP-4JH…` 在后，尾截 `t": "DESKTOP-XXXXXXX"}` 在前。
    成因不是 `open("a")` 不原子，而是**文本层 buffered write 可能落成多次 WriteFile**，
    别的进程的追加正好插在中间。所以写入改成两步：
      1) `<journal>.lock` 上跨进程锁（Windows msvcrt.locking / POSIX fcntl.flock，非阻塞 + 轮询）；
      2) 锁内把整行编码成 bytes，`os.open(O_APPEND|O_BINARY)` + **单次 os.write**，
         一次系统调用写完，哪怕锁失效也不会被插队。
    另外补一条：若文件尾不是换行（历史撕裂留下的半截行），先补一个 `\n` 再追加，
    否则新记录会和碎片粘成一行，坏行越滚越大。锁拿不到不阻塞主流程，退化为无锁追加。

无锁追加也不许丢（q-376，2026-12-07 实测）：
    只靠锁+`os.write`还不够。8 进程压测里，凡是「等锁超时 → 退化写入」的进程，
    会整条整条地**丢记录**：480 行只剩 477，缺的是中间序号，字节数正好差整行，
    没有坏行、没有碎片。成因在 CRT：Python 的 `os.open(O_APPEND)` 在 Windows 走
    msvcrt 的 `_O_APPEND`，它是**用户态先 seek 到末尾再写**，两个进程同时 seek 到同一
    EOF 就互相覆盖（长度相近 → 整行覆盖，看起来像"没写"）。
    所以 Windows 下改用内核级追加：`CreateFileW(FILE_APPEND_DATA)` + `WriteFile`，
    每次写由内核原子地落到当时的 EOF，**哪怕锁失效也不会覆盖别人**。POSIX 的
    `O_APPEND` 本来就是原子追加，维持 `os.write`。ctypes 路径失败时退回 `os.write` 并报错。

已知坏行登记（q-377）：
    第 2147 行的尾截碎片是历史遗留，不能为了让 check 变绿去删/改 journal.jsonl；
    但每次自检都报红，check 就失去「闸门」意义。所以把残片按**整行 sha256 指纹**登记到
    `<journal>.known_bad.json`（生产即 data/logs/journal.known_bad.json，与 journal 一样
    是运行时状态、不进版本库）：check 对已登记指纹打印「已知 N」，只对未登记的「新」坏行返回 1。
    匹配只认指纹不认行号——append-only 文件的历史行号会随新增记录漂移。

尾行半行写前修复（q-486，2026-12-07）：
    旧行为是「尾行没有换行就补一个 \n」——碎片不再和新记录粘连，但坏行仍然留在日志里：
    14637 行里那 1 行非 JSON 会让任何 `for line: json.loads(line)` 的临时审计整批崩
    （实测 L2147 `t": "DESKTOP-XXXXXXX"}` 报 `line 1 column 1`）。
    现在 write() 在**锁内**先调 `quarantine_tail()`：把尾行半截原样搬到
    `journal.corrupt.jsonl`（带偏移/指纹/原文），再从 journal 里截掉，日志恢复纯合法 JSONL。
    搬写失败时退回旧的补换行，宁可留一条坏行也不丢原文。中间的历史坏行（L2147）
    不在此路径上，用 `scripts/journal_verify.py --quarantine` 显式清理（默认只报不改）。

噪声冷却（q-466，2026-12-07）：    派工器每轮体检都会 `reconcile` / `slot_task_mismatch` 各写一条 warn，8 路满槽时
    30 分钟就灌 2139 条（当天 warn 5097 条，占 journal 45%），真问题被埋在同一条 detail 里。
    所以 `write()` 对 `action ∈ {warn, error}` 加一层冷却：
      同一 `(actor, action, target)` 在一个窗口（默认 1800s）内只落**第一条**，
      重复只累加计数、不写盘；窗口到期后的第一条再来时，先补一条
      `「窗口内重复 N 次（xN）已合并｜首条 <ts>｜<detail>」` 的收口行，再开新窗口。
      target 为空时（派工器现场就是 target=''）用 detail 的首个分类词做兜底键，
      `reconcile` 与 `slot_task_mismatch` 不会被并成一条——降噪不等于掩埋。
    状态放在 `<journal>.dedup.json`（跟着日志走，测试给 tmp 路径不会碰生产），
    不进版本库。排障想看原始洪流时 `ASTOCK_JOURNAL_DEDUP=off` 直接关掉；
    窗口可用 `ASTOCK_JOURNAL_DEDUP_WINDOW` 覆盖（秒）。
    `stats --date` 同时打印 warn/error 的「噪声 TOP5」。

    q-498（2026-12-07）：q-466 的冷却键按**完整** actor 算，而派工器是每轮重启的短进程
    （当天 warn 来自 40 个 `dispatcher:<pid>`），每个新 pid 都是新 key，各写一遍，
    于是当天 5284 条 dispatch warn 里 90% 仍是同几类消息。两处收紧：
      ① `actor_family()`：冷却键把 `<pid>` 抹掉，40 个派工器进程共享一个窗口
         （记录里仍保留 pid，排障不受影响；tick:q-xxx 各任务不合并）；
      ② `detail_prefix()`：分类词里的数字归一成 `#`，
         `stop 文件陈旧 1200s（超 900s）` 不会因为秒数变了就换一个 key。
    另加 `ASTOCK_JOURNAL_PATH`：单测/演练可把默认写入口指到临时文件，不再灌生产 journal。

    写后读回校验（q-836，2026-12-08）：
        `write()` / `append_plaintext()` 追加完**立刻在同一把锁内**把本次写入的那一段
        读回来核一遍：字节数是否等于写入 payload、是否以 `\n` 结束、逐行是否可解析
        （JSON 行 `json.loads` 必须得 dict；`EVT=` 行按事件名/`at=` 前缀校验）。
        为什么不能只信任 `_append_bytes`：q-356 解决的是「被别的进程插队」，
        而**短写**（WriteFile 只落了一部分、杀软截断、磁盘将满）在同一把锁里也会发生，
        且事后只表现为某一行 JSON 解析不了——那是别人读日志时才发现，已经晚了。
        校验不过立刻把这段搬到 `journal.corrupt.jsonl`（带偏移/期望与实得 sha256/原文/
        问题清单）再截回写前偏移，让 journal 保持纯合法 JSONL；隔离记录按
        (offset, 期望 sha256) 指纹去重，重复校验同一段坏数据只留一条。
        读回本身失败（权限/句柄）只打印、不隔离、不抛——「无法校验」不等于「写坏了」。
        `EVT=` 行不强制 `at=`：只对队列协议事件（claim/claim_fail/fallback/release/
        relinquish/finish/reclaim/forward_record）要求，其余运维行（`EVT=stop_consumed`
        等）本来就不带时间戳，宁放行不误伤。`ASTOCK_JOURNAL_READBACK=off` 可整段关掉。

    冷却状态消毒（q-558，2026-12-07）：`journal.dedup.json` 是运行时状态，会被时钟回拨、
    跨机拷贝、手改 edit 弄脏。旧口径对它「文件里写什么就信什么」，于是两种脏法会让某个
    key **永不释放**、重复永久被吞（`scripts/journal_dedup_audit.py` drill 5/6 已取证）：
    `first_epoch` 在未来 → `now-first` 恒为负；`window` 被写大（一年）→ 窗口永远不到。
    这与 q-466「宁可多落一行，不可漏掉一条」正好相反。现在 `dedup_decide` 先消毒再判定：
      ① `first_epoch` 缺失/非数/非有限 → 该条目立刻释放（补 xN 收口行，count==1 静默丢）；
      ② `first_epoch` 领先 now 超过 60s（时钟回拨）→ 夹到 now，且**这条事件必须落盘**、
         以它为界重开窗口（否则夹完又是「窗口永远到不了」）；
      ③ `window` 不在 [60s, 4h]（含 NaN/inf，`count` 非法同理）→ 回落默认/环境变量口径；
      ④ 消毒后的窗口随下一次写盘落回状态文件，脏状态一次性自愈，不需手工删文件。

用法：
    python ops/journal.py log --action note --detail "..." [--task q-070]
    python ops/journal.py tail --n 20
    python ops/journal.py since --at 2026-12-06T22:00 --n 200
    python ops/journal.py stats --date 2026-12-06
    python ops/journal.py check                 # 完整性自检：新坏行 → rc=1，已登记残片只报
    python ops/journal.py mark-bad --note "..." # 把确认过的历史残片登记进指纹表
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "logs" / "journal.jsonl"
_PRISTINE_ARCHIVE = ARCHIVE   # 记住出厂值：被改写时说明调用方显式换了路径（见 default_archive）
ACTOR_ENV = "ASTOCK_ACTOR"
TASK_ENV = "ASTOCK_TASK"
MAX_DETAIL = 400
LOCK_WAIT = 3.0        # 等锁上限（秒）：8 路 tick 同时写也就毫秒级，3 秒足够，超时就退化
LOCK_POLL = 0.005      # 轮询间隔
KNOWN_BAD_SUFFIX = ".known_bad.json"  # 坏行指纹登记：journal.jsonl → journal.known_bad.json

# 噪声冷却（q-466）：只对 warn/error 生效，note/commit/push/done 等一律原样落盘。
DEDUP_ACTIONS = frozenset({"warn", "error"})
DEDUP_WINDOW = 1800.0          # 冷却窗口（秒）；同一 key 窗口内只留一行
DEDUP_SUFFIX = ".dedup.json"   # 冷却状态：journal.jsonl → journal.dedup.json
DEDUP_ENV = "ASTOCK_JOURNAL_DEDUP"          # off/0/false 关掉冷却（排障看原始洪流）
DEDUP_WINDOW_ENV = "ASTOCK_JOURNAL_DEDUP_WINDOW"
DEDUP_PREFIX_MAX = 24          # target 为空时，detail 分类词最长取多少字符做兜底键
DEDUP_WINDOW_MIN = 60.0        # 状态文件里的窗口下限（q-558）：低于 1 分钟等于没冷却
DEDUP_WINDOW_MAX = 14400.0     # 上限 4 小时（q-558）：再大就是「永不释放」的伪装
DEDUP_FUTURE_SLACK = 60.0      # first_epoch 允许领先 now 的秒数（q-558），超出按时钟回拨处理
PID_SUFFIX_FAMILIES = ("dispatcher", "orchestrator")  # 冷却键按家族合并，pid 不参与
JOURNAL_PATH_ENV = "ASTOCK_JOURNAL_PATH"   # 测试/演练注入临时日志，禁止碰生产 journal
CORRUPT_SUFFIX = ".corrupt.jsonl"   # 隔离出来的坏行/半行：journal.jsonl → journal.corrupt.jsonl
TAIL_FRAGMENT_MAX_CHARS = 2000      # 隔离记录里保留碎片原文的上限（防止异常长行撑爆状态文件）

# 写后读回校验（q-836）：追加完成后在同一把锁内把本次写入段读回来核对。
READBACK_ENV = "ASTOCK_JOURNAL_READBACK"   # off/0/false 关掉读回（排障/极端性能）
READBACK_KIND = "readback"                 # corrupt 记录里的 kind 值
EVT_AT_RE = re.compile(r"\bat=([0-9]{4}-[0-9]{2}-[0-9]{2}[0-9T:.+\-]*)")
EVT_NAME_RE = re.compile(r"^EVT=([a-z][a-z0-9_]*)")
#: 队列协议事件：所有写入方（queue.evt_log / cycle relinquish、reclaim / incident）都带 at=，
#: 缺了就说明这行没写完整。其余 EVT 运维行（stop_consumed / pause_* 等）本来不带，
#: 默认放行——宁可少报一次，不可把合法事件隔离掉。
EVT_AT_REQUIRED = frozenset({"claim", "claim_fail", "fallback", "release",
                             "relinquish", "finish", "reclaim", "forward_record"})
CORRUPT_SCAN_TAIL_BYTES = 1 << 20   # 隔离记录去重时只扫 corrupt 文件尾部 1MB


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def actor(cli: str | None = None) -> str:
    return (cli or os.environ.get(ACTOR_ENV) or "manual").strip() or "manual"


def task(cli: str | None = None) -> str:
    return (cli or os.environ.get(TASK_ENV) or "").strip()


def lock_path_for(path: Path | None = None) -> Path:
    """锁文件跟着日志文件走（测试传 tmp 路径时不会去抢生产的锁）。"""
    p = path or ARCHIVE
    return Path(str(p) + ".lock")


def _try_lock(fh) -> bool:
    """非阻塞抢锁；抢不到返回 False（调用方轮询）。"""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:  # 已被别人持有
        return False


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def acquire_lock(lock: Path, wait: float = LOCK_WAIT) -> Any:
    """跨进程锁：成功返回已加锁的文件对象，超时返回 None（不抛）。"""
    deadline = time.time() + max(0.0, wait)
    fh = None
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fh = lock.open("a+b")
        fh.seek(0)
    except OSError as exc:
        print(f"journal: 锁文件打不开（{type(exc).__name__}: {exc}），改走无锁原子追加", file=sys.stderr)
        try:
            if fh is not None:
                fh.close()
        except OSError:
            pass
        return None
    while True:
        if _try_lock(fh):
            return fh
        if time.time() >= deadline:
            try:
                fh.close()
            except OSError:
                pass
            print(f"journal: 等锁超时 {wait:.1f}s，改走无锁原子追加（不阻塞主流程）", file=sys.stderr)
            return None
        time.sleep(LOCK_POLL)


def _ends_with_newline(p: Path) -> bool:
    """文件尾是否换行。错判成 False 只会多一个空行，不会伤数据。"""
    try:
        size = p.stat().st_size
        if size <= 0:
            return True
        with p.open("rb") as fh:
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) == b"\n"
    except OSError:
        return True


def _append_bytes_win(p: Path, payload: bytes) -> None:
    """Windows 内核级追加：CreateFileW(FILE_APPEND_DATA) + WriteFile。

    关键在 FILE_APPEND_DATA：每次 WriteFile 由内核原子地写到**当时的文件末尾**，
    不像 CRT `_O_APPEND` 那样"先 seek 再写"，因此两个进程同时写也只是前后脚，
    不会互相覆盖。短写就地循环补齐（同一句柄仍是追加语义）。
    """
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = k32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    write = k32.WriteFile
    write.argtypes = [wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD,
                      ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    write.restype = wintypes.BOOL
    close = k32.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    handle = create(str(p), 0x00000004,  # FILE_APPEND_DATA
                    0x00000001 | 0x00000002 | 0x00000004,  # SHARE_READ|WRITE|DELETE
                    None, 4, 0x00000080, None)  # OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL
    if not handle or handle == wintypes.HANDLE(-1).value:
        raise OSError(f"CreateFileW 失败（WinError {ctypes.get_last_error()}）")
    try:
        rest = payload
        while rest:
            written = wintypes.DWORD(0)
            if not write(handle, rest, len(rest), ctypes.byref(written), None):
                raise OSError(f"WriteFile 失败（WinError {ctypes.get_last_error()}）")
            if written.value <= 0:
                raise OSError("WriteFile 写了 0 字节")
            rest = rest[written.value:]
    finally:
        close(handle)


def _append_bytes(p: Path, payload: bytes) -> None:
    """追加整行 bytes：一次系统调用写完，别人插不进来。"""
    if os.name == "nt":
        try:
            _append_bytes_win(p, payload)
            return
        except OSError as exc:  # ctypes/句柄异常时才退化，别把日志写崩
            print(f"journal: 内核追加失败（{exc}），退回 os.write", file=sys.stderr)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
    fd = os.open(str(p), flags, 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def corrupt_path_for(journal: Path | None = None) -> Path:
    """坏行隔离文件跟着日志文件走：journal.jsonl → journal.corrupt.jsonl。"""
    p = journal or ARCHIVE
    return p.parent / f"{p.stem}{CORRUPT_SUFFIX}"


def _tail_fragment(p: Path) -> tuple[int, bytes] | None:
    """尾部半行检测：返回 (起始偏移, 碎片 bytes)；以换行结尾/文件为空返回 None。

    只在最后一次换行之后找「没有换行的尾巴」。读尾部最多 1MB，够覆盖任何一条
    正常记录（detail 截断在 400 字、行最长也就几百字节），异常长的尾巴从末尾
    往前推，起点按实际最后一个换行算。
    """
    try:
        size = p.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None
    with p.open("rb") as fh:
        fh.seek(size - 1)
        if fh.read(1) == b"\n":
            return None
        chunk = min(size, 1 << 20)
        fh.seek(size - chunk)
        buf = fh.read(chunk)
        fh.seek(size - len(buf))
        last_nl = buf.rfind(b"\n")
        start = size - len(buf) + last_nl + 1
        fh.seek(start)
        return start, fh.read()


def quarantine_tail(p: Path, *, reason: str = "tail-fragment") -> dict[str, Any] | None:
    """在 journal 锁内调用：把尾部半行搬到 corrupt 文件，再从日志里截掉。

    为什么不直接补一个换行（旧行为）：补换行只是让碎片「独立成行」，
    坏行还在日志里，任何按行 json.loads 的审计每次都会红。搬到隔离文件后
    日志本身恢复为纯合法 JSONL，碎片原文也没丢，可人工回捞。
    搬写失败时不截断（宁可留一条坏行，不可丢一条数据）。
    """
    frag = _tail_fragment(p)
    if frag is None:
        return None
    start, payload = frag
    rec = {
        "ts": now_iso(),
        "source": str(p),
        "kind": reason,
        "offset": start,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "text": payload.decode("utf-8", errors="replace")[:TAIL_FRAGMENT_MAX_CHARS],
    }
    cp = corrupt_path_for(p)
    cp.parent.mkdir(parents=True, exist_ok=True)
    _append_bytes(cp, (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    os.truncate(p, start)
    return rec


def _append_journal_bytes(p: Path, payload: bytes) -> None:
    """journal 主文件的追加口：单测在这里注入短写/丢换行，不牵连 corrupt 文件的写入。"""
    _append_bytes(p, payload)


def readback_enabled() -> bool:
    return (os.environ.get(READBACK_ENV) or "").strip().lower() not in {"off", "0", "false", "no"}


def start_offset(p: Path) -> int | None:
    """写前偏移：文件不存在按 0 算（首次写入也要能读回校验），其它异常返回 None。"""
    try:
        return p.stat().st_size
    except FileNotFoundError:
        return 0
    except OSError:
        return None


def _read_region(p: Path, start: int) -> bytes:
    """读回 [start, EOF)。独立成函数，单测可注入读回失败。"""
    with p.open("rb") as fh:
        fh.seek(start)
        return fh.read()


def _line_issues(buf: bytes) -> list[str]:
    """逐行校验读回内容：JSON 行必须解析成 dict；EVT 行按事件名/at= 前缀校验。"""
    issues: list[str] = []
    for i, raw in enumerate(buf.splitlines(), 1):
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            issues.append(f"第{i}行为空行（本次写入不该产生空行）")
            continue
        if line.startswith("EVT="):
            m = EVT_NAME_RE.match(line)
            if not m:
                issues.append(f"第{i}行 EVT 事件名不合法：{line[:60]!r}")
                continue
            if m.group(1) in EVT_AT_REQUIRED and not EVT_AT_RE.search(line):
                issues.append(f"第{i}行 EVT={m.group(1)} 缺 at= 时间戳")
            continue
        try:
            item = json.loads(line)
        except ValueError as exc:
            issues.append(f"第{i}行 JSON 不可解析（{exc}）：{line[:60]!r}")
            continue
        if not isinstance(item, dict):
            issues.append(f"第{i}行 JSON 非对象（{type(item).__name__}）")
    return issues


def _short_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def known_isolation(journal: Path, offset: int, sha_expected: str) -> bool:
    """同一段坏数据是否已经隔离过：按 (offset, 期望 sha256) 判，重复校验不重复记账。"""
    cp = corrupt_path_for(journal)
    try:
        size = cp.stat().st_size
        with cp.open("rb") as fh:
            fh.seek(max(0, size - CORRUPT_SCAN_TAIL_BYTES))
            tail = fh.read()
    except OSError:
        return False
    for raw in tail.splitlines():
        try:
            rec = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("kind") != READBACK_KIND:
            continue
        if rec.get("offset") == offset and rec.get("sha256_expected") == sha_expected:
            return True
    return False


def isolate_readback(p: Path, start: int, payload: bytes, got: bytes,
                     issues: list[str], *, repair: bool) -> dict[str, Any]:
    """把读回校验失败的一段搬到 corrupt 文件（带指纹/原文/问题清单），可选截回写前。

    只记一条、可重复调用：`known_isolation` 先按 (offset, 期望 sha) 去重，
    否则同一段坏数据被校验两次就会在 corrupt 里留两行。
    `repair=False` 时（没拿到锁）只记录不截断：别人可能还在同一段后追加，动刀会误伤。
    """
    sha_expected = hashlib.sha256(payload).hexdigest()
    sha_actual = hashlib.sha256(got).hexdigest()
    rec: dict[str, Any] = {
        "ts": now_iso(),
        "source": str(p),
        "kind": READBACK_KIND,
        "offset": start,
        "bytes_expected": len(payload),
        "bytes_actual": len(got),
        "sha256_expected": sha_expected,
        "sha256_actual": sha_actual,
        "repair_planned": "truncate" if repair else "record-only",
        "issues": issues[:8],
        "text": got.decode("utf-8", errors="replace")[:TAIL_FRAGMENT_MAX_CHARS],
    }
    cp = corrupt_path_for(p)
    try:
        cp.parent.mkdir(parents=True, exist_ok=True)
        if not known_isolation(p, start, sha_expected):
            _append_bytes(cp, (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError as exc:
        print(f"journal: 读回隔离写不进去（{type(exc).__name__}: {exc}），只打印不抛",
              file=sys.stderr)
        return rec
    if repair:
        try:
            os.truncate(p, start)
        except OSError as exc:
            print(f"journal: 读回隔离后截断失败（{type(exc).__name__}: {exc}），坏段留在日志里",
                  file=sys.stderr)
    return rec


def verify_appended(p: Path, start: int, payload: bytes, *, isolate: bool = True,
                    repair: bool = True) -> list[str]:
    """读回本次写入段并校验，返回问题清单（空列表＝通过）。永不抛。

    四道闸门：
      ① 字节数：`stat.st_size - start` 必须等于写入 payload 长度；
      ② 内容：读回 bytes 必须与写入 bytes 一致（同长度但不同字节也算坏）；
      ③ 换行：读回段尾部必须是 `\\n`（否则下一次追加会和它粘成一行）；
      ④ 逐行：JSON 行能 `json.loads` 成 dict；`EVT=` 行事件名合法且协议事件带 `at=`。
    读回本身失败（权限/句柄/杀软）只打印「无法校验」并放行——不隔离、不冒泡。
    """
    try:
        size = p.stat().st_size
        got = _read_region(p, start)
    except OSError as exc:
        print(f"journal: 写后读回失败（{type(exc).__name__}: {exc}），按「无法校验」放行",
              file=sys.stderr)
        return []
    expected = len(payload)
    actual = max(0, size - start)
    issues: list[str] = []
    if got != payload:
        if payload and payload in got:
            # 无锁退化写时邻居可能正好插在我们后面：我们这一整块仍在，不是本次写入的错
            return []
        if actual != expected:
            issues.append(f"字节数不符：期望 {expected} 实得 {actual}")
        else:
            issues.append(f"内容不一致：同长度不同字节（期望 {_short_sha(payload)} "
                          f"实得 {_short_sha(got)}）")
    if got and not got.endswith(b"\n"):
        issues.append("缺换行：读回段尾部未以 \\n 结束")
    else:
        issues.extend(_line_issues(got))
    if not issues:
        return []
    print(f"journal: 写后读回校验未通过｜{'；'.join(issues)}", file=sys.stderr)
    if isolate:
        isolate_readback(p, start, payload, got, issues, repair=repair)
    return issues


def dedup_path_for(journal: Path | None = None) -> Path:
    """冷却状态文件跟着日志文件走：journal.jsonl → journal.dedup.json。"""
    p = journal or ARCHIVE
    return p.parent / f"{p.stem}{DEDUP_SUFFIX}"


def dedup_lock_path_for(journal: Path | None = None) -> Path:
    """冷却状态单独一把锁：与 journal 的追加锁分开，避免嵌套抢同一把锁。"""
    return Path(str(dedup_path_for(journal)) + ".lock")


def dedup_enabled() -> bool:
    return (os.environ.get(DEDUP_ENV) or "").strip().lower() not in {"off", "0", "false", "no"}


def dedup_window() -> float:
    raw = (os.environ.get(DEDUP_WINDOW_ENV) or "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            print(f"journal: {DEDUP_WINDOW_ENV}={raw!r} 不是数字，按默认 {DEDUP_WINDOW:.0f}s",
                  file=sys.stderr)
            return DEDUP_WINDOW
        if not math.isfinite(value) or value > DEDUP_WINDOW_MAX:
            # inf / nan / 天文数字＝窗口永远不到，该 key 的重复会被永久吞掉（q-558）
            print(f"journal: {DEDUP_WINDOW_ENV}={raw!r} 超出 [0, {DEDUP_WINDOW_MAX:.0f}]s，"
                  f"按默认 {DEDUP_WINDOW:.0f}s", file=sys.stderr)
            return DEDUP_WINDOW
        return max(0.0, value)
    return DEDUP_WINDOW


def detail_prefix(detail: str) -> str:
    """target 为空时的兜底分组键：取 detail 的首个分类词。

    现场（2026-12-07）派工器的 warn 全是 `target=''`，detail 形如
    `slot_task_mismatch｜派出 q-461…`、`reconcile｜队列在跑 q-444 但槽位缺记…`。
    只按 (actor, action, target) 冷却会把「认领错位」和「槽位补登」并成一条——
    那不是降噪，是把两类问题一起埋掉。所以空 target 退到 detail 分类词。

    2026-12-07（q-498）追加：分类词里的**数字一律归一成 #**。
    `stop 文件陈旧 1200s（超 900s），已清除` 这种消息没有 ｜ 分隔，取首 24 字时
    数字随每次调用变化（1200/1201…），冷却键跟着漂移，等于完全没冷却。
    数字本来就不是「问题类别」，真正区分问题的是文字；归一后同类只落一条。
    """
    text = (detail or "").strip()
    for sep in ("｜", "|", "：", ":"):
        text = text.split(sep, 1)[0]
    text = re.sub(r"\d+", "#", text)
    return text.strip()[:DEDUP_PREFIX_MAX]


def actor_family(actor: str) -> str:
    """冷却键里的 actor：把 `<家族>:<pid>` 归一成家族名。

    派工器是**每轮重启的短进程**：2026-12-07 当天 journal 里 warn/error 的
    actor 有 40 个不同 `dispatcher:<pid>`，q-466 的冷却键按完整 actor 算，
    每个新进程都算「新 key」，各自写一遍。归一后 40 个进程共享同一窗口，
    才真正做到「同一类问题窗内只留一条」。记录里的 actor 保持带 pid 的原样，
    只是不参与冷却键——排障仍能看出是哪个进程写的。
    只归一派工器家族；tick:q-xxx 各任务独立，绝不能合并。
    """
    a = (actor or "").strip()
    head, sep, tail = a.partition(":")
    if sep and tail.isdigit() and head in PID_SUFFIX_FAMILIES:
        return head
    return a


_TICK_ACTOR = re.compile(r"^tick:(q-[A-Za-z0-9_.-]+)$")


def canonical_actor(actor: str) -> str:
    """统计/查询口径：``tick:q-XXX`` 与 ``q-XXX`` 是同一路。

    派工器注入 ``ASTOCK_ACTOR=tick:<任务号>``，但同一条路手工补记时常写成裸
    ``q-XXX``（2026-12-08 q-842 两种都写过），`stats` 会把它拆成两个人。
    这里只做**展示与匹配**的归并；冷却键仍走 `actor_family`（不同任务绝不能共享
    冷却窗口），`tick:` 后面不是 q- 号时原样返回，不误并无关 actor。
    """
    a = (actor or "").strip()
    m = _TICK_ACTOR.match(a)
    return m.group(1) if m else a


def dedup_key(rec: dict) -> str:
    """冷却键：actor 家族 + action + target；target 为空退到 detail 分类词。"""
    target = str(rec.get("target") or "").strip()
    if not target:
        target = "detail:" + detail_prefix(str(rec.get("detail") or ""))
    return "\x1f".join([actor_family(str(rec.get("actor") or "")),
                        str(rec.get("action") or ""), target])


def default_archive() -> Path:
    """写入口的默认日志文件：`ASTOCK_JOURNAL_PATH` 可注入临时路径。

    单测里 dispatcher 的 `_sibling("journal").log(...)` 走的就是默认路径；
    没有注入口时每次跑测试都往生产 journal 灌 warn（q-488 处理过 gitlock 的同款问题）。
    这里每次调用现读环境变量（不在 import 期固化），子进程与热加载模块都生效。

    例外：调用方（多为用例）若把模块级 `ARCHIVE` 换成了别的路径，以改写为准——
    显式 monkeypatch 比环境变量更具体，不能被会话级 env 悄悄盖掉。
    """
    if ARCHIVE != _PRISTINE_ARCHIVE:
        return ARCHIVE
    raw = (os.environ.get(JOURNAL_PATH_ENV) or "").strip()
    return Path(raw) if raw else ARCHIVE


def load_dedup_state(path: Path) -> dict[str, Any]:
    """读冷却状态；缺失/损坏一律当空表（宁可多落一行，不可漏掉一条）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    entries = data.get("entries") if isinstance(data, dict) else None
    window = data.get("window") if isinstance(data, dict) else None
    try:
        window = float(window) if window is not None else None
    except (TypeError, ValueError):
        window = None
    return {"version": 1, "window": window, "entries": entries if isinstance(entries, dict) else {}}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _summary_record(entry: dict[str, Any], count: int) -> dict[str, Any]:
    """窗口收口行：把被压掉的重复次数写进同一行，一条顶掉一整个窗口。"""
    note = ""
    if entry.get("sanitized") == "first_epoch_future":
        note = "｜首条时间戳在未来（时钟回拨），窗口已按接收时刻重算"
    detail = (f"同一问题窗内共 {count} 条（期间又 {count - 1} 次｜x{count}）已合并"
              f"{note}｜首条 {entry.get('first_ts') or '?'}｜{entry.get('detail') or ''}")
    return {
        "ts": now_iso(),
        "actor": str(entry.get("actor") or "manual"),
        "task": str(entry.get("task") or ""),
        "action": str(entry.get("action") or "warn"),
        "target": str(entry.get("target") or ""),
        "detail": detail[:MAX_DETAIL],
        "pid": int(entry.get("pid") or os.getpid()),
        "host": str(entry.get("host") or socket.gethostname()),
    }


def _finite_float(value: Any) -> float | None:
    """转成有限浮点；转不了或 NaN/inf 一律 None（调用方按坏值处理，别信它）。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def sanitize_state_window(raw: Any, fallback: float) -> float:
    """状态文件里的窗口只在 [DEDUP_WINDOW_MIN, DEDUP_WINDOW_MAX] 内可信，越界一律回落（q-558）。

    文件是可被手改 / 跨机拷贝 / 老版本带进来的运行时状态，不等于操作人的显式意图：
    写个 `86400*365` 的「一年窗口」等于把这个 key 的重复永久吞掉。环境变量
    `ASTOCK_JOURNAL_DEDUP_WINDOW` 是显式覆盖，走 `dedup_window()`，那里只挡 inf/超大值，
    允许压到分钟以下（单测/演练要看秒级窗口）。
    """
    value = _finite_float(raw)
    if value is None or value < DEDUP_WINDOW_MIN or value > DEDUP_WINDOW_MAX:
        return fallback
    return value


def sanitize_dedup_state(state: dict[str, Any], now: float,
                         fallback_window: float) -> tuple[float, dict[str, Any], list[dict[str, Any]]]:
    """fail-closed 消毒：坏状态只许「少压」，不许「永压」。返回 (窗口, 条目, 待补收口行)。

    q-466 的承诺是「宁可多落一行，不可漏掉一条」，但旧口径对状态文件「写什么信什么」，
    两种脏法会让某个 key 永不释放、重复永久被吞（q-544 的 drill 5/6 已现场取证）：

    - `first_epoch` 在未来（时钟回拨 / 跨机拷贝 / 时区错）→ `now - first` 恒为负，窗口永不到；
    - `window` 被写大（一年）→ 该 key 一年内只留一行，等于静默。

    这里先消毒再判定：
      - 时间戳缺失 / 非有限 / ≤0 的条目：无法判断窗口 → **立刻释放**
        （count>1 补一条 xN 收口行，count==1 静默丢弃，不留垃圾）；
      - 时间戳领先 now 超过 `DEDUP_FUTURE_SLACK`：夹到 now 并打 `sanitized` 标记，
        由 `dedup_decide` 把**当前这条**落盘、以它为界重开窗口（夹完继续压就等于没修）；
      - `count` 非法：按 1 计，收口行不会因为负数变成静默丢弃；
      - 窗口越界：回落 `fallback_window`，修好的值随下一次写盘落回状态文件 → 脏状态自愈。
    """
    window = sanitize_state_window(state.get("window"), fallback_window)
    raw_entries = state.get("entries")
    entries: dict[str, Any] = raw_entries if isinstance(raw_entries, dict) else {}
    extra: list[dict[str, Any]] = []
    for key in list(entries.keys()):
        entry = entries.get(key)
        if not isinstance(entry, dict):
            entries.pop(key, None)
            continue
        try:
            count = int(entry.get("count") or 1)
        except (TypeError, ValueError):
            count = 1
        entry["count"] = max(1, count)
        first = _finite_float(entry.get("first_epoch"))
        if first is None or first <= 0:
            if entry["count"] > 1:
                extra.append(_summary_record(entry, entry["count"]))
            entries.pop(key, None)
            continue
        if first > now + DEDUP_FUTURE_SLACK:
            entry["first_epoch"] = now
            entry["sanitized"] = "first_epoch_future"
    return window, entries, extra


def dedup_decide(rec: dict[str, Any], journal: Path | None = None,
                 now: float | None = None) -> tuple[bool, list[dict[str, Any]]]:
    """冷却判定（纯函数 + 状态文件）。返回 (本条是否抑制, 需先补落的收口行)。

    - 窗口按**首条**起算（固定窗口），洪泛停止不会无限延长；
    - 过窗条目：count>1 生成一条 xN 收口行，count==1 静默丢弃（不留垃圾）；
    - 抑制时只累加 count，不写 journal.jsonl；调用方负责把收口行 + 本条一次写盘；
    - 读进来的状态先过 `sanitize_dedup_state`：坏时间戳/越界窗口不许把事件永久吞掉（q-558）。
    """
    now = time.time() if now is None else float(now)
    state_path = dedup_path_for(journal)
    state = load_dedup_state(state_path)
    window, entries, extra = sanitize_dedup_state(state, now, dedup_window())

    for key in list(entries.keys()):
        entry = entries.get(key)
        if not isinstance(entry, dict):
            entries.pop(key, None)
            continue
        try:
            first = float(entry.get("first_epoch") or 0.0)
        except (TypeError, ValueError):
            first = 0.0
        if now - first >= window:
            try:
                count = int(entry.get("count") or 1)
            except (TypeError, ValueError):
                count = 1
            if count > 1:
                extra.append(_summary_record(entry, count))
            entries.pop(key, None)

    key = dedup_key(rec)
    entry = entries.get(key)
    suppressed = False
    if isinstance(entry, dict) and entry.get("sanitized") == "first_epoch_future":
        # 该键刚被时钟回拨消毒：当前这条就是新窗口的首条，必须落盘
        # （夹到 now 之后继续抑制，窗口又会「永远到不了」，等于没修）
        # count==1 说明这一窗口里只压过一条且已在之前落过盘，不补垃圾收口行
        if int(entry.get("count") or 1) > 1:
            extra.append(_summary_record(entry, int(entry.get("count") or 1)))
        entries.pop(key, None)
        entry = None
    if isinstance(entry, dict):
        try:
            entry["count"] = int(entry.get("count") or 1) + 1
        except (TypeError, ValueError):
            entry["count"] = 2
        entry["last_ts"] = rec["ts"]
        entry["last_epoch"] = now
        suppressed = True
    else:
        entries[key] = {
            "first_ts": rec["ts"], "first_epoch": now,
            "last_ts": rec["ts"], "last_epoch": now, "count": 1,
            "actor": rec["actor"], "action": rec["action"], "target": rec["target"],
            "task": rec["task"], "detail": rec["detail"],
            "pid": rec["pid"], "host": rec["host"],
        }
    _atomic_write_json(state_path, {
        "version": 1, "updated_at": now_iso(), "window": window, "entries": entries,
    })
    return suppressed, extra


def write(event: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """追加一条事件。永不抛异常——日志写不进去不该把正在干活的 tick 带崩。

    写入路径：拿 `<path>.lock` → 补尾换行（若上次是撕裂行）→ 整行 bytes 单次 os.write。
    """
    p = path or default_archive()
    rec = {
        "ts": str(event.get("ts") or now_iso()),
        "actor": str(event.get("actor") or actor()),
        "task": str(event.get("task") or task()),
        "action": str(event.get("action") or "note"),
        "target": str(event.get("target") or ""),
        "detail": str(event.get("detail") or "")[:MAX_DETAIL],
        "pid": int(event.get("pid") or os.getpid()),
        "host": str(event.get("host") or socket.gethostname()),
    }
    suppressed = False
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        extra: list[dict[str, Any]] = []
        dlock = None
        if rec["action"] in DEDUP_ACTIONS and dedup_enabled():
            # 冷却状态锁在外层、journal 追加锁在内层，全局只有这一个顺序，不会互锁
            dlock = acquire_lock(dedup_lock_path_for(p))
            if dlock is not None:
                suppressed, extra = dedup_decide(rec, p)
        try:
            # 被抑制时也要把收口行落盘：消毒释放的 xN 或被别的键挤出来的收口一条都不能丢
            rows = extra if suppressed else [*extra, rec]
            if rows:
                payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                lock = acquire_lock(lock_path_for(p))
                try:
                    if lock is not None:
                        try:
                            quarantine_tail(p)
                        except OSError as exc:
                            # 隔离失败就退回补换行：碎片仍在，但新记录不会被粘上去
                            print(f"journal: 尾行隔离失败（{type(exc).__name__}: {exc}），改补换行",
                                  file=sys.stderr)
                    prefix = b"" if _ends_with_newline(p) else b"\n"
                    blob = prefix + payload.encode("utf-8")
                    start = start_offset(p)
                    _append_journal_bytes(p, blob)
                    if start is not None and readback_enabled():
                        issues = verify_appended(p, start, blob, isolate=lock is not None,
                                                 repair=lock is not None)
                        if issues:
                            rec["readback"] = "isolated"
                finally:
                    if lock is not None:
                        _unlock(lock)
                        try:
                            lock.close()
                        except OSError:
                            pass
        finally:
            if dlock is not None:
                _unlock(dlock)
                try:
                    dlock.close()
                except OSError:
                    pass
    except OSError as exc:  # 磁盘满 / 权限 / 杀软占用
        print(f"journal: 写入失败（{type(exc).__name__}: {exc}），不影响主流程", file=sys.stderr)
    if suppressed:
        rec["dedup"] = "suppressed"  # 只影响返回值展示，journal.jsonl 里没有这一行
    return rec


def scan_bad_entries(path: Path | None = None) -> list[dict[str, Any]]:
    """完整性自检：返回 [{lineno, head, sha256}]，空列表=干净。只读，不改文件。

    sha256 取整行（不截断），登记表按指纹比对；行号只用于展示，不用于匹配——
    append-only 文件的历史行号会随新增记录漂移，指纹不会。
    """
    p = path or ARCHIVE
    bad: list[dict[str, Any]] = []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return bad
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        # 协议 v2 协作事件：plaintext `EVT=...` 行与 JSONL 混排（board.py 按前缀解析），
        # 不是坏行，不计入完整性自检。
        if line.strip().startswith("EVT="):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            bad.append({"lineno": i, "head": line[:80], "sha256": line_sha256(line)})
            continue
        if not isinstance(item, dict):
            bad.append({"lineno": i, "head": line[:80], "sha256": line_sha256(line)})
    return bad


def scan_bad_lines(path: Path | None = None) -> list[tuple[int, str]]:
    """兼容旧调用：[(行号, 行首片段)]。"""
    return [(e["lineno"], e["head"]) for e in scan_bad_entries(path)]


def line_sha256(line: str) -> str:
    return hashlib.sha256(line.rstrip("\n").encode("utf-8")).hexdigest()


def known_bad_path(journal: Path | None = None) -> Path:
    """登记表跟着日志文件走：journal.jsonl → journal.known_bad.json。

    测试传 tmp 路径时会得到 tmp 的登记表，不会拿生产的已知坏行去放行夹具。
    """
    p = journal or ARCHIVE
    return p.parent / f"{p.stem}{KNOWN_BAD_SUFFIX}"


def load_known_bad(path: Path) -> dict[str, dict[str, Any]]:
    """读登记表；文件缺失/损坏一律当空表（宁可多报，不可漏报）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = data.get("entries") if isinstance(data, dict) else data
    out: dict[str, dict[str, Any]] = {}
    for item in entries or []:
        if isinstance(item, dict):
            fp = item.get("sha256")
            if isinstance(fp, str) and fp:
                out[fp] = item
    return out


def split_known_bad(entries: list[dict[str, Any]],
                    registry: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    known = [e for e in entries if e["sha256"] in registry]
    new = [e for e in entries if e["sha256"] not in registry]
    return known, new


def append_plaintext(line: str, path: Path | None = None) -> None:
    """追加一行协议 v2 明文事件（`EVT=... by=.. id=.. rc=.. at=..`），不做 JSON 编码。

    与既有 JSONL 混排在同一 journal；`scan_bad_entries` 已对 `EVT=` 前缀放行，
    不会被完整性自检判成坏行。写失败不抛——日志失败不该把正在干活的 tick 带崩。
    """
    p = path or default_archive()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        body = line.rstrip("\n") + "\n"
        lock = acquire_lock(lock_path_for(p))
        try:
            if lock is not None:
                try:
                    quarantine_tail(p)
                except OSError:
                    pass
            prefix = b"" if _ends_with_newline(p) else b"\n"
            blob = prefix + body.encode("utf-8")
            start = start_offset(p)
            _append_journal_bytes(p, blob)
            if start is not None and readback_enabled():
                verify_appended(p, start, blob, isolate=lock is not None,
                                repair=lock is not None)
        finally:
            if lock is not None:
                _unlock(lock)
                try:
                    lock.close()
                except OSError:
                    pass
    except OSError as exc:
        print(f"journal: 明文事件写入失败（{type(exc).__name__}: {exc}）", file=sys.stderr)


def log(action: str, detail: str, target: str = "", *, actor_id: str | None = None,
        task_id: str | None = None, path: Path | None = None) -> dict[str, Any]:
    """给兄弟模块用的短接口（它们按路径加载本模块，不 import）。"""
    return write({"action": action, "detail": detail, "target": target,
                  "actor": actor_id, "task": task_id}, path)


def read_all(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or ARCHIVE
    out: list[dict[str, Any]] = []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            out.append(item)
    return out


def count_evt_lines(path: Path | None = None, day: str | None = None) -> int:
    """数协议 v2 的 `EVT=` 明文行（q-770）；给了 day 就按 `at=<day>…` 前缀过滤。

    `read_all` 只读 JSON、静默跳过 EVT——宁可「不报」也不「乱猜」。代价是 stats
    的「N 条事件」少列了 EVT 那一部分（今天约占 15%）。这里按原样数行，
    不改 read_all 的语义（EVT 不参与按人统计，claim/claim_fail 有 JSON 孪生）。
    """
    p = path or ARCHIVE
    n = 0
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("EVT="):
            continue
        if day:
            m = re.search(r"\bat=([0-9T:.\-]+)", line)
            if not m or not m.group(1).startswith(day):
                continue
        n += 1
    return n


def count_evt_undated(path: Path | None = None) -> int:
    """数全库里没有 `at=` 时间戳的 EVT 行（q-775）。

    `count_evt_lines(day)` 按 `at=<day>` 前缀过滤，缺 `at=` 的行两头不靠、静默消失：
    既不算任何一天，也没人知道它存在。这里把它们单列出来，口径是「 timeless，
    不计入本日」——不猜日期，也不改 read_all / 按人聚合（claim 计数仍只认 JSON）。
    """
    p = path or ARCHIVE
    n = 0
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("EVT="):
            continue
        if not re.search(r"\bat=([0-9T:.\-]+)", line):
            n += 1
    return n


def _fmt(rec: dict[str, Any]) -> str:
    who = rec.get("actor") or "?"
    what = rec.get("action") or "?"
    target = f" → {rec['target']}" if rec.get("target") else ""
    return f"{rec.get('ts','?')} [{who}]{'' if not rec.get('task') else ' ' + rec['task']} {what}{target}：{rec.get('detail','')}"


def cmd_tail(args: argparse.Namespace) -> int:
    rows = read_all(Path(args.path) if args.path else None)[-max(1, args.n):]
    for r in rows:
        print(_fmt(r))
    if not rows:
        print("（journal 还没有记录）")
    return 0


def cmd_since(args: argparse.Namespace) -> int:
    rows = [r for r in read_all(Path(args.path) if args.path else None)
            if str(r.get("ts", "")) >= args.at][-max(1, args.n):]
    for r in rows:
        print(_fmt(r))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    day = args.date or date.today().isoformat()
    p = Path(args.path) if args.path else None
    rows = [r for r in read_all(p) if str(r.get("ts", "")).startswith(day)]
    evt_n = count_evt_lines(p, day)
    evt_undated = count_evt_undated(p)
    if not rows and not evt_n and not evt_undated:
        print(f"{day}：journal 无记录")
        return 0
    print(f"{day}：{len(rows)} 条事件")
    print(f"  另有 EVT 明文行 {evt_n} 条（协议 v2 双写，未参与按人统计；"
          "claim/claim_fail 有 JSON 孪生，只读 JSON 不漏认领与收口）")
    print(f"    其中缺 at= {evt_undated} 条（不计入本日）")
    print("按人：")
    groups: dict[str, dict[str, Any]] = {}
    for r in rows:
        raw = str(r.get("actor") or "?")
        key = canonical_actor(raw) or "?"
        g = groups.get(key)
        if g is None:
            g = groups[key] = {"n": 0, "acts": Counter(), "raws": Counter()}
        g["n"] += 1
        g["acts"][r.get("action")] += 1
        g["raws"][raw] += 1
    for name in sorted(groups, key=lambda k: -groups[k]["n"]):
        g = groups[name]
        # 只有一种写法时保持原样显示（老输出不变）；出现两种写法才改用归并名
        display = next(iter(g["raws"])) if len(g["raws"]) == 1 else name
        line = f"  {display:<22} {g['n']:>3} 条｜" + \
               "、".join(f"{a}×{c}" for a, c in g["acts"].most_common(6))
        if len(g["raws"]) > 1:  # 明细列保留原始写法，便于回查是哪一种
            line += "（原始写法 " + "、".join(
                f"{k}×{v}" for k, v in g["raws"].most_common()) + "）"
        print(line)
    noise = Counter((r.get("actor") or "?", r.get("action") or "?", r.get("target") or "")
                    for r in rows if (r.get("action") or "") in DEDUP_ACTIONS)
    if noise:
        total = sum(noise.values())
        print(f"噪声 TOP5（{'/'.join(sorted(DEDUP_ACTIONS))} 共 {total} 条，冷却窗口 {int(dedup_window())}s）：")
        for (who, act, tgt), n in noise.most_common(5):
            print(f"  {n:>5} 条 {n / total:>6.1%}｜{who} {act} → {tgt or '（target 空）'}")
    else:
        print("噪声 TOP5：无 warn/error 记录")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    """按 actor / 日期 / 动作查历史；`--by q-XXX` 同时命中 `tick:q-XXX` 写法。"""
    rows = read_all(Path(args.path) if args.path else None)
    if args.date:
        rows = [r for r in rows if str(r.get("ts", "")).startswith(args.date)]
    if args.action:
        rows = [r for r in rows if (r.get("action") or "") == args.action]
    if args.by:
        want = canonical_actor(args.by)
        rows = [r for r in rows if canonical_actor(str(r.get("actor") or "")) == want]
    rows = rows[-max(1, args.n):]
    if not rows:
        print("（没有匹配的记录）")
        return 0
    print(f"{len(rows)} 条匹配：")
    for r in rows:
        print(_fmt(r))
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    rec = write({"action": args.action, "detail": args.detail, "target": args.target,
                 "actor": args.actor, "task": args.task,
                 "ts": args.ts}, Path(args.path) if args.path else None)
    note = "（同一 key 窗口内已合并，未写盘）" if rec.get("dedup") == "suppressed" else ""
    print(f"JOURNAL {rec['ts']} [{rec['actor']}] {rec['action']}：{rec['detail']}{note}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """完整性自检：已登记的历史残片只报「已知」，未登记的新坏行 rc=1。

    这样 check 才能当闸门用：q-356 留下的 2147 尾截碎片不该让每一次自检都红，
    但任何**新**坏行必须立刻拦住。
    """
    p = Path(args.path) if args.path else None
    kp = Path(args.known_bad) if args.known_bad else known_bad_path(p)
    entries = scan_bad_entries(p)
    registry = load_known_bad(kp)
    known, new = split_known_bad(entries, registry)
    print(f"journal: {str(p or ARCHIVE)}｜坏行 {len(entries)}（已知 {len(known)}/新 {len(new)}）")
    for e in known[:20]:
        print(f"  L{e['lineno']}: {e['head']}  [已知]")
    for e in new[:20]:
        print(f"  L{e['lineno']}: {e['head']}  [新]")
    if new:
        print(f"  未登记坏行：{', '.join('L' + str(e['lineno']) for e in new[:10])}；"
              f"确认是历史残片后 `journal.py mark-bad --lineno ... --note \"...\"` 登记", file=sys.stderr)
    return 1 if new else 0


def cmd_mark_bad(args: argparse.Namespace) -> int:
    """把已确认的历史残片登记进指纹表（只写登记表，不碰 journal.jsonl）。"""
    p = Path(args.path) if args.path else None
    kp = Path(args.known_bad) if args.known_bad else known_bad_path(p)
    entries = scan_bad_entries(p)
    if not entries:
        print("journal: 没有坏行，无需登记")
        return 0
    wanted = entries
    if args.lineno:
        wanted = [e for e in entries if e["lineno"] in set(args.lineno)]
        missing = sorted(set(args.lineno) - {e["lineno"] for e in wanted})
        if missing:
            print(f"journal: 这些行号不是坏行/不存在：{missing}", file=sys.stderr)
    registry = load_known_bad(kp)
    added = 0
    for e in wanted:
        if e["sha256"] in registry:
            continue
        registry[e["sha256"]] = {
            "sha256": e["sha256"],
            "preview": e["head"],
            "first_seen_lineno": e["lineno"],
            "registered_at": now_iso(),
            "note": args.note or "已确认历史残片",
        }
        added += 1
    payload = {
        "version": 1,
        "updated_at": now_iso(),
        "journal": str(p or ARCHIVE),
        "entries": sorted(registry.values(), key=lambda x: str(x.get("sha256"))),
    }
    kp.parent.mkdir(parents=True, exist_ok=True)
    tmp = kp.with_suffix(kp.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, kp)
    print(f"journal: 登记 {added} 条（已在表内 {len(wanted) - added} 条）→ {kp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="统一工作日志：谁、什么时候、干了什么")
    ap.add_argument("--path", default="", help="覆盖日志文件路径（测试用）")
    ap.add_argument("--known-bad", default="",
                    help="覆盖坏行指纹登记表路径（默认 <journal>.known_bad.json）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_log = sub.add_parser("log", help="追加一条事件")
    p_log.add_argument("--action", default="note")
    p_log.add_argument("--detail", required=True)
    p_log.add_argument("--target", default="")
    p_log.add_argument("--actor", default=None)
    p_log.add_argument("--task", default=None)
    p_log.add_argument("--ts", default=None)
    p_log.set_defaults(func=cmd_log)

    p_tail = sub.add_parser("tail", help="看最后几条")
    p_tail.add_argument("--n", type=int, default=20)
    p_tail.set_defaults(func=cmd_tail)

    p_since = sub.add_parser("since", help="从某个时间往后看")
    p_since.add_argument("--at", required=True)
    p_since.add_argument("--n", type=int, default=200)
    p_since.set_defaults(func=cmd_since)

    p_stats = sub.add_parser("stats", help="按人统计当天做了什么（tick:q-X 与 q-X 归并）")
    p_stats.add_argument("--date", default=None)
    p_stats.set_defaults(func=cmd_stats)

    p_query = sub.add_parser("query", help="按 actor/日期/动作查历史（tick:q-X 与 q-X 同一路）")
    p_query.add_argument("--by", default="", help="actor；tick:q-XXX 与 q-XXX 两种写法都命中")
    p_query.add_argument("--date", default="", help="日期前缀过滤（YYYY-MM-DD）")
    p_query.add_argument("--action", default="", help="动作过滤（claim/done/push…）")
    p_query.add_argument("--n", type=int, default=200)
    p_query.set_defaults(func=cmd_query)

    p_check = sub.add_parser("check", help="完整性自检：已知残片只报，新坏行 → rc=1")
    p_check.set_defaults(func=cmd_check)

    p_mark = sub.add_parser("mark-bad", help="把已确认的历史残片登记进指纹表")
    p_mark.add_argument("--lineno", type=int, nargs="*", default=[], help="只登记这些行号（默认全部坏行）")
    p_mark.add_argument("--note", default="", help="为什么它是历史残片")
    p_mark.set_defaults(func=cmd_mark_bad)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
