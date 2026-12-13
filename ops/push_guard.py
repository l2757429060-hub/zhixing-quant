"""ops/push_guard.py — 推送失败时临时借 FlClash 代理（AUTONOMY §3.6 的唯一例外）

背景：GitHub HTTPS git 端点在这台机器上常被阻断，仓库一直用 `push_via_api.py`
走 API 推送；API 偶发超时/被墙时就推不上去。用户 2026-12-06 授权：
推送失败时可以把 FlClash 打开。

做法（不碰系统代理、不开 TUN，避免全局 DNS 被劫持）：
1. 先原样跑一次推送；
2. 失败且 127.0.0.1:7890 不通 → 启动 `C:\\FlClash\\FlClash.exe`，等端口就绪；
3. 只在推送子进程里注入 `HTTPS_PROXY/HTTP_PROXY=http://127.0.0.1:7890`，本机地址走 NO_PROXY；
4. 推完只关「本次由本脚本拉起的那棵进程树」。

q-151 补第五步：代理**起不来**（FlClash 不存在 / 端口超时）时不再放弃，清掉所有 proxy 变量
并钉 `http.https://github.com.proxy=` 走一次无代理直连，成败都写 journal（via=无代理直连）；
任何一次成功都不再拉第二个 FlClash。

2026-12-06 事故与口径修正（用户批准）：
当晚 `--close-only` 用 `taskkill /IM` 强杀了用户手动开着的 FlClash，
21:05–22:26 两个客户端执行沙箱全部不可用——FlClash 若以 TUN/系统代理接管全部流量，
杀掉它的 core 等于拔网线，而那时推送早就成功了，关它没有任何收益。
所以默认行为改成：**只关自己拉起的（按 PID 杀进程树），预设实例一律不动**。
真要把手开的那个也关掉，得显式加 `--close`。

参数：
    --keep        连本次拉起的也不关（调试用）
    --close       关闭所有 FlClash 实例（含用户预先打开的），危险，需显式指定
    --close-only  只执行 --close 的动作，不推送
    --status      只做分叉自检：本地 HEAD tree 与远端 main tree 比对，另数 ahead/behind
                  （rc=0 一致且可 fast-forward / 1 有分叉 / 2 取不到）
                  同一块还打印一行 OUTBOX（q-796）：推送失败 outbox 的积压组数/文件数/
                  最老已过小时/超 24h 组数/需人工组数，数字直接取自
                  `scripts/push_outbox_triage.py` 的 build_result（只读，不影响本条 rc）
                  并单独判 origin/main **引用**是否过期（q-329）：tree 一致而引用落后时
                  **自动把本地跟踪引用对齐到 HEAD**（q-428，`git update-ref
                  refs/remotes/origin/main <HEAD>`，只动本地引用、不 fetch 不 pull），
                  随后 `git rev-list --count origin/main..HEAD` 为 0；
                  落后/分叉/取不到远端一律不动，只打印原因。`--no-align` 退回只读提示
                  （打「建议 git fetch --prune（不要 pull --rebase）」），rc 仍为 0——
                  `git status` 那个 ahead 是假的，不许当成真分叉
    --fork-report 按 patch-id（git cherry）数「真独有 / 同补丁重复」，回答
                  「这条 ahead 到底是有内容没推、还是历史被重建过两次」
                  （rc=0 无真独有 / 1 有真独有 / 2 判不了：本地没有 origin/main）
    --fresh-check  借用 7890 代理跑一次 `git fetch origin main`（只关本次拉起的进程树），
                  比较前后 `refs/remotes/origin/main` 的 sha：**fresh**（tip 未变，rc=0）/
                  **stale**（tip 变了，打印旧新 sha 与 `rev-list` 差异条数，rc=1）/
                  **unreachable**（代理起不来或 fetch 失败，rc=2）。回答的是
                  「本地引用那个 sha 还是不是远端现状」——`--status` 只比 HEAD 与引用，答不了这个。
                  q-771 起：代理/fetch 断了而 GitHub API 还通时，改走 API 取远端 main sha
                  与本地引用对照（输出 `source=api`，stale 时 `behind=-` 明示数不出条数）；
                  API 也取不到才是 `reason=unreachable-both`。fetch 成功时一律 `source=fetch`。
    --fetch-timeout N  `--fresh-check` 里 git fetch 子进程的最长秒数（默认 90）
    --timeout N   等 7890 就绪的秒数
    --push-timeout N  git push 子进程的最长秒数（默认 480）

锁的耦合（b-042）：push 是持着 `ops/.git_write.lock` 做的，而 gitlock 的强制回收阈值
是 600s（q-330 起；此前 900s）。push 超时必须比回收线留出余量（默认 480s，差 120s），
`--push-timeout` 给到 ≥ STALE-60 直接拒绝。
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
from paths import get_path as paths_get_path  # noqa: E402
PY = ROOT / ".venv" / "Scripts" / "python.exe"

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", ROOT / "ops" / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD

# 优先仓库内版本（scripts/push_via_api.py，有单测、可复跑）；仓库副本缺失时退回旧 workspace 脚本。
PUSH_REPO = ROOT / "scripts" / "push_via_api.py"
PUSH = paths_get_path("doubao_cli")
FLCLASH = Path(r"C:\FlClash\FlClash.exe")
PROXY = "http://127.0.0.1:7890"
CREDS = Path(r"C:\Users\user\.git-credentials")
# 必须比 gitlock.STALE（600s，q-330）留足余量：push 是持锁做的，超时撞上强制回收
# 就等于把锁白送给下一个 tick（b-042）。test_push_guard 断言这条关系，改它先改测试。
PUSH_TIMEOUT = 480
# 单次调用的自动重试上限：任何分类失败后最多再自动试 1 次，失败即落积压、退出非 0，
# 绝不循环重试（2026-12-07 伤口：积压期通道反复挂起，锁被占住不放）。
MAX_RETRY = 1
# 子进程多少秒没有任何新输出就判 hung（不是失败重试，是卡死：杀自己拉起的进程树后退出）。
HUNG_TIMEOUT = 120
# 失败积压台账（JSONL，只追加；本线自己的出口记录，不碰 ops/backlog.json 等他人台账）。
FAILURE_LOG = ROOT / "ops" / "push_failures.jsonl"
# 积压快照报告（可重生成：--status 每次覆盖写当天这份）。
BACKLOG_REPORT = ROOT / "reports" / "push_backlog_2026-12-07.md"
# 推送失败 outbox（push_guard 自己落的积压记录）；`--status` 只读分诊，不写。
OUTBOX_DIR = ROOT / "data" / "outbox" / "push"
# 生产 journal（只读审计用；写入仍走 ops/journal.py，别在本模块直接追加）。
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
# push 事件的 actor 来源（q-808）：此前只靠 journal 的 ASTOCK_ACTOR，被 tick 拉起时多半
# 没继承到，624 条 push 行全落 manual，事后分不清哪一路推的。这里显式按 tick 取。
ACTOR_ENV_KEYS = ("DOUBAO_TICK", "ASTOCK_ACTOR", "ASTOCK_TASK")
_ACTOR_CLI: str | None = None      # 命令行 --actor 显式覆盖（只对本次进程生效）


def resolve_actor(cli: str | None = None) -> str:
    """push 事件记在「哪一路 tick 推的」：--actor > DOUBAO_TICK > ASTOCK_ACTOR > ASTOCK_TASK > manual。

    ``ASTOCK_TASK`` 是任务号（如 q-815），统一补成 ``tick:q-815``，与 claim/done 的留痕同形，
    分桶时才不会把同一路拆成两种写法。缺失才落 ``manual``（人工/未知来源，照实记）。
    """
    who = (cli or _ACTOR_CLI or "").strip()
    if who:
        return who
    for key in ACTOR_ENV_KEYS:
        val = (os.environ.get(key) or "").strip()
        if not val:
            continue
        if key == "ASTOCK_TASK" and not val.startswith("tick:"):
            return f"tick:{val}"
        return val
    return "manual"


def resolve_task() -> str | None:
    """journal 的 task 字段：只认 ASTOCK_TASK（任务号），没有就不写。"""
    return (os.environ.get("ASTOCK_TASK") or "").strip() or None


def push_script() -> Path:
    """推送脚本路径：仓库内副本优先，缺失才退回旧 workspace 脚本。"""
    return PUSH_REPO if PUSH_REPO.exists() else PUSH


def lock_stale() -> int:
    """取 gitlock 的强制回收阈值，供命令行校验用；读不到就按保守默认 900s。"""
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("ops_gitlock_for_push", ROOT / "ops" / "gitlock.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return int(mod.STALE)
    except Exception:  # noqa: BLE001
        return 900



def token() -> str:
    text = CREDS.read_text(encoding="utf-8", errors="replace") if CREDS.exists() else ""
    match = re.search(r"gh[ops]_[A-Za-z0-9]+", text)
    return match.group(0) if match else ""


def proxy_alive(timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 7890), timeout=timeout):
            return True
    except OSError:
        return False


def wait_proxy(seconds: int) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if proxy_alive():
            return True
        time.sleep(1)
    return False


def _push_env(mode: str) -> dict:
    """组装推送子进程环境；mode ∈ direct / proxy / noproxy。

    - proxy：只在子进程注入 7890，本机地址走 NO_PROXY；
    - noproxy：清掉所有 proxy 变量，并钉 URL 级 proxy 为空（一次性 GIT_CONFIG 覆盖，
      不写持久 git 配置）；
    - direct：沿用父进程环境，只补 GH_TOKEN。
    """
    env = dict(os.environ)
    env["GH_TOKEN"] = token()
    if mode == "proxy":
        env["HTTPS_PROXY"] = PROXY
        env["HTTP_PROXY"] = PROXY
        env["NO_PROXY"] = "127.0.0.1,localhost"
    elif mode == "noproxy":
        for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            env.pop(key, None)
        env["NO_PROXY"] = "*"
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = "http.https://github.com.proxy"
        env["GIT_CONFIG_VALUE_0"] = ""
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    """杀自己拉起的子进程整棵树（/T 连带 core/孙进程）；不按映像名杀别人的实例。"""
    if proc.poll() is None:
        _proc().run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                     capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _push_script_path() -> Path:
    """子进程脚本：演练可用环境变量 PUSH_GUARD_SCRIPT 覆盖（默认仓库内副本）。"""
    override = os.environ.get("PUSH_GUARD_SCRIPT")
    return Path(override) if override else push_script()


def run_push_monitored(mode: str = "direct", timeout: int = PUSH_TIMEOUT,
                       hung_timeout: int = HUNG_TIMEOUT) -> tuple[bool, str, dict]:
    """带无进展监控的推送子进程；返回 (ok, out, classify_result)。

    - 读线程逐行收输出，``hung_timeout`` 内没有任何新输出就判 hung，杀进程树后退出；
    - 总时长超过 ``timeout`` 判超时（不冒充成功）；
    - 杀的只是本函数拉起的这棵子进程树；git 写锁由调用方（tick_commit / gitlock）持有，
      本函数返回后调用方立即 release，push_guard 不在自己手里占写锁。
    """
    env = _push_env(mode)
    try:
        proc = _proc().Popen([str(PY), str(_push_script_path())], cwd=str(ROOT),
                             stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env=env, encoding="utf-8", errors="replace")
    except OSError as exc:
        return False, f"拉起推送子进程失败：{type(exc).__name__}: {exc}", classify_push("", rc=1)

    lines: list[str] = []
    progress = {"at": time.time()}

    def _reader() -> None:
        try:
            for line in proc.stdout:
                lines.append(line)
                progress["at"] = time.time()
        except (OSError, ValueError):
            pass
        finally:
            close = getattr(proc.stdout, "close", None)
            if callable(close):
                try:
                    close()
                except OSError:
                    pass

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    start = time.time()
    hung = False
    reason = ""
    while True:
        if proc.poll() is not None:
            break
        now_t = time.time()
        if now_t - start > timeout:
            reason = f"总时长超过 {timeout}s"
            _kill_tree(proc)
            hung = True
            break
        if now_t - progress["at"] > hung_timeout:
            reason = f"{hung_timeout}s 无新输出"
            _kill_tree(proc)
            hung = True
            break
        time.sleep(1)
    reader.join(timeout=2)
    out = "".join(lines)
    if hung:
        out = (out + "\n" if out else "") + f"[push_guard] {reason}，已终止子进程树"
        return False, out, classify_push(out, hung=True)
    ok = proc.returncode == 0 and ("update ref: 200" in out or "already in sync" in out)
    return ok, out, classify_push(out, rc=proc.returncode)


def run_push(use_proxy: bool, timeout: int = PUSH_TIMEOUT) -> tuple[bool, str]:
    ok, out, _ = run_push_monitored("proxy" if use_proxy else "direct", timeout=timeout)
    return ok, out


def run_push_noproxy(timeout: int = PUSH_TIMEOUT) -> tuple[bool, str]:
    """最后兜底：清掉所有 proxy 变量，钉 URL 级 proxy 为空走无代理直连（q-151）。"""
    ok, out, _ = run_push_monitored("noproxy", timeout=timeout)
    return ok, out


def jlog(action: str, detail: str, target: str = "") -> None:
    """推送是「谁把代码送出去了」的唯一凭据，必须进 journal；写不进去也不影响推送。

    q-808：actor 由本模块按 tick 环境自己判定（``resolve_actor``），不再依赖调用方的
    ASTOCK_ACTOR 是否继承到；detail 与退出码一个字都不改。
    """
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_journal_from_push", ROOT / "ops" / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.log(action, detail, target, actor_id=resolve_actor(), task_id=resolve_task())
    except Exception:  # noqa: BLE001
        pass


# ── 只读审计：近 N 条 push 事件按 actor 分桶（q-808） ────────────────────────
# 回答的是「最近这些推送是谁推的、manual 还占多少」，给按路分账用。只读 journal，
# 不补写历史、不重算三态，也不改任何退出码。


def actor_bucket_report(n: int = 50, path: Path | str | None = None) -> dict:
    """近 ``n`` 条 push 事件按 actor 分桶；journal 读不出时 readable=False（不冒充 0）。"""
    p = Path(path) if path else JOURNAL
    rows: list[dict] = []
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"path": str(p), "readable": False, "total": 0, "manual": 0,
                "manual_share": None, "by_actor": {}, "since_ts": None, "until_ts": None}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("action") == "push":
            rows.append(rec)
    rows = rows[-max(1, int(n)):]
    counts = Counter(str(r.get("actor") or "?") for r in rows)
    manual = counts.get("manual", 0)
    return {"path": str(p), "readable": True, "total": len(rows), "manual": manual,
            "manual_share": round(manual / len(rows), 4) if rows else None,
            "by_actor": dict(counts.most_common()),
            "since_ts": rows[0].get("ts") if rows else None,
            "until_ts": rows[-1].get("ts") if rows else None}


def render_actor_buckets(rep: dict, n: int = 50) -> str:
    """把分桶结果打成几行文本（可 grep PUSH_ACTOR_BUCKETS）。"""
    if not rep.get("readable"):
        return f"PUSH_ACTOR_BUCKETS 读不出 journal：{rep.get('path')}（rc 不变，照实报）"
    share = rep.get("manual_share")
    share_txt = "—" if share is None else f"{share * 100:.1f}%"
    head = (f"PUSH_ACTOR_BUCKETS 近 {n} 条 push｜事件 {rep['total']}｜manual {rep['manual']}"
            f"（{share_txt}）")
    span = f"{rep.get('since_ts') or '—'} → {rep.get('until_ts') or '—'}"
    lines = [head, f"  窗口：{span}"]
    for name, cnt in (rep.get("by_actor") or {}).items():
        lines.append(f"  {name:<24}{cnt:>4}")
    return "\n".join(lines)


# ================================================================ 失败分类（q-460）
# 2026-12-07 伤口：rate_limit / proxy_dead / dns / tls_reset / auth / too_large / hung
# 全糊在一句「推送失败」里，退避靠盲等、挂起不杀进程、失败后还反复重试。这里把失败拆成
# 互斥枚举，每类带自己的处置策略；分类是纯函数，单测直接喂错误串即可，不触网。

class Cls:
    RATE_LIMIT = "rate_limit"
    PROXY_DEAD = "proxy_dead"
    DNS = "dns"
    TLS_RESET = "tls_reset"
    AUTH = "auth"
    TOO_LARGE = "too_large"
    HUNG = "hung"
    NO_REMOTE_CHANGE = "no_remote_change"
    DIVERGED = "diverged"
    UNKNOWN = "unknown"


# 处置表：retry=本次调用内是否允许再自动试一次；wait=退避依据；manual=是否必须人工介入。
DISPOSITION = {
    Cls.RATE_LIMIT: {"retry": True, "wait": "reset", "manual": False,
                     "note": "解析 reset 时刻退避到点再试，最多 1 次；超预算转人工"},
    Cls.PROXY_DEAD: {"retry": True, "wait": "direct", "manual": False,
                     "note": "7890 未就绪/被拒 → 回落无代理直连一次"},
    Cls.DNS: {"retry": True, "wait": "proxy", "manual": False,
              "note": "解析失败 → 换通道（代理）再试一次，仍失败转人工"},
    Cls.TLS_RESET: {"retry": True, "wait": "retry", "manual": False,
                     "note": "连接被重置 → 换通道再试一次，仍失败转人工"},
    Cls.AUTH: {"retry": False, "wait": "none", "manual": True,
               "note": "401/403 权限或凭据失效：不重试，先修 token/权限"},
    Cls.TOO_LARGE: {"retry": False, "wait": "none", "manual": True,
                    "note": "载荷过大：需拆分提交/缩减文件，不重试"},
    Cls.HUNG: {"retry": False, "wait": "none", "manual": True,
               "note": "无进展超时：已杀子进程树，转人工查通道"},
    Cls.NO_REMOTE_CHANGE: {"retry": False, "wait": "none", "manual": False,
                           "note": "远端已是最新（already in sync），不是失败"},
    Cls.DIVERGED: {"retry": False, "wait": "none", "manual": True,
                   "note": "422 非快进/引用被拒：本地与远端历史分叉，需先 fetch 对齐或 rebase，"
                           "不自动重试、不允许强推"},
    Cls.UNKNOWN: {"retry": True, "wait": "retry", "manual": True,
                  "note": "未识别错误：换通道再试一次，仍失败转人工"},
}


def _first_line(text: str) -> str:
    for ln in (text or "").splitlines():
        ln = ln.strip()
        if ln:
            return ln[:160]
    return ""


def parse_reset_seconds(out: str, now: float | None = None) -> float | None:
    """从错误输出解析「还要等几秒」；解析不到返回 None（不许盲等一个默认值）。

    认这几种形状：``Retry-After: 30``（秒）、``RATELIMIT-RESET: <epoch>``、
    ``retry after 30 seconds``、``reset at 12:27``（今天/下一个钟点）。
    """
    text = out or ""
    now = now if now is not None else time.time()
    m = re.search(r"Retry-After:\s*(\d+)", text, re.I)
    if m:
        return max(0.0, float(m.group(1)))
    m = re.search(r"RATELIMIT-RESET:\s*(\d{9,})", text, re.I)
    if m:
        return max(0.0, float(m.group(1)) - now)
    m = re.search(r"retry after\s+(\d+)\s*s", text, re.I)
    if m:
        return max(0.0, float(m.group(1)))
    m = re.search(r"reset at\s*(\d{1,2}):(\d{2})", text, re.I)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        target = datetime.fromtimestamp(now).replace(hour=hh, minute=mm, second=0, microsecond=0)
        secs = target.timestamp() - now
        if secs < 0:
            secs += 86400
        return max(0.0, secs)
    return None


def _result(cls: str, detail: str, retry_after: float | None, now: float | None) -> dict:
    disp = DISPOSITION[cls]
    if disp["retry"] and retry_after is not None:
        ts = datetime.fromtimestamp((now if now is not None else time.time()) + retry_after)
        next_at = ts.strftime("%Y-%m-%d %H:%M:%S") + " 自动重试"
    elif disp["retry"]:
        next_at = "换通道自动重试 1 次"
    elif disp["manual"]:
        next_at = "人工处理"
    else:
        next_at = "无需处理（已是最新）"
    return {"cls": cls, "detail": detail or "（无错误输出）", "retry_after": retry_after,
            "retry": disp["retry"], "manual": disp["manual"], "next": next_at,
            "note": disp["note"]}


def classify_push(out: str, rc: int = 0, *, hung: bool = False,
                  now: float | None = None) -> dict:
    """把一次推送输出归到互斥失败枚举；返回结构化结果 dict。

    字段：cls / detail / retry_after(秒或 None) / retry / manual / next / note。
    ``next`` 给人看：自动重试时刻（YYYY-MM-DD HH:MM:SS）或「人工处理」。
    """
    text = out or ""
    low = text.lower()
    norm = re.sub(r"[^a-z0-9]", "", low)  # 去标点/空格归一形，防 "ConnectionReset" 漏配
    if hung:
        return _result(Cls.HUNG, "子进程无进展超时（hung）", None, now)
    if "already in sync" in low or "nothing to push" in low:
        return _result(Cls.NO_REMOTE_CHANGE, _first_line(text) or "already in sync", None, now)

    def has(*pats: str) -> bool:
        return any(p in low for p in pats)

    def hasn(*pats: str) -> bool:
        return any(p in norm for p in pats)

    # 顺序敏感：403 既可能是限额（rate_limit）也可能是权限（auth），限额关键词优先。
    if re.search(r"\b429\b", text) or has("secondary rate limit", "rate limit", "retry-after",
                                          "x-ratelimit-reset", "ratelimit-reset") or \
            hasn("secondaryratelimit", "ratelimit", "retryafter", "ratelimitreset"):
        return _result(Cls.RATE_LIMIT, _first_line(text), parse_reset_seconds(text, now), now)
    if re.search(r"\b401\b", text) or has("bad credentials", "bad token", "bad username",
                                          "authorization", "403") or \
            hasn("badcredentials", "badtoken", "badusername"):
        # 走到这里说明没命中限额关键词 → 权限/凭据问题。
        return _result(Cls.AUTH, _first_line(text), None, now)
    if re.search(r"\b413\b", text) or has("too large", "payload too", "exceeds a limit",
                                          "file size"):
        return _result(Cls.TOO_LARGE, _first_line(text), None, now)
    if re.search(r"\b422\b", text) or has("not a fast forward", "cannot be updated",
                                          "non-fast-forward", "non fast forward",
                                          "divergent", "diverged", "rejected") or \
            hasn("notafastforward", "cannotbeupdated", "nonfastforward", "divergent",
                 "diverged"):
        return _result(Cls.DIVERGED, _first_line(text), None, now)
    if "11001" in text or has("getaddrinfo", "could not resolve", "name or service not known",
                               "resolve host") or hasn("getaddrinfo", "couldnotresolve", "resolvehost"):
        return _result(Cls.DNS, _first_line(text), None, now)
    if has("connection refused", "econnrefused") or hasn("connectionrefused", "econnrefused") or \
            ("7890" in text and "refused" in low):
        return _result(Cls.PROXY_DEAD, _first_line(text), None, now)
    if "10054" in text or has("connection reset", "econnreset", "broken pipe", "reset by peer") or \
            hasn("connectionreset", "econnreset", "brokenpipe", "resetbypeer"):
        return _result(Cls.TLS_RESET, _first_line(text), None, now)
    if "TimeoutExpired" in text or "超时" in text or hasn("timeoutexpired"):
        # 总时长超时/挂起：归 hung，杀进程树后转人工，不重试。
        return _result(Cls.HUNG, _first_line(text), None, now)
    if rc != 0:
        return _result(Cls.UNKNOWN, _first_line(text) or f"exit rc={rc}", None, now)
    return _result(Cls.UNKNOWN, _first_line(text) or "无输出", None, now)


# ------------------------------------------------- 失败事件指回本地提交（q-800）
# 失败行只有 cls/detail/next，事后看不出「这条 429 是哪个提交推不上去的」——积压里
# 若干条同 cls 的失败混在一起，靠时间戳对不回 commit。头 8 位是只读 rev-parse 的
# 副产物：读不到就写 `?`，绝不抛异常、绝不改判定与 rc（push 行为一个字都不动）。

_SHA8 = re.compile(r"[0-9a-f]{8,40}")


def head_tag(head: str | None = None) -> str:
    """本地 HEAD 的前 8 位；读不到/不是 sha 一律降级 `?`，异常不外抛。"""
    if head is None:
        try:
            head = local_head()
        except Exception as exc:  # noqa: BLE001 — 留痕字段不许把推送带崩
            print(f"WARN 读本地 HEAD 失败（{type(exc).__name__}），失败事件 head=?", file=sys.stderr)
            return "?"
    tag = (head or "").strip().lower()
    return tag[:8] if _SHA8.fullmatch(tag) else "?"


def annotate_fail(res: dict, head: str | None = None) -> dict:
    """给失败结果补 `head=`：detail 开头加一段，cls/next/retry 等字段原样保留。

    幂等：detail 已经是 `head=…` 开头就不再叠前缀（record 与 print 各调一次也安全）。
    """
    tag = head_tag(head)
    detail = str(res.get("detail") or "（无错误输出）")
    if not detail.startswith("head="):
        detail = f"head={tag}｜{detail}"
    return {**res, "head": tag, "detail": detail}


# --------------------------- journal 层补本地完整 head（q-807，补 q-785 归因缺口）
# q-800 已让失败行带 `head=<8 位>`，但 q-785 的归因脚本只认 `local <sha>` 形状；8 位短 sha
# 也不便于直接 git cat-file 复核。所以 journal 这一层单独再补两件事：`head=<40 位本地 HEAD>`
# 与 `local <40 位>`（与 local_head 同源）。只动 journal 文本：stdout 失败行、积压 JSONL、
# 推送判定与 rc 一个字都不改。成功事件不加（验收口径）。

_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_HEAD_PREFIX = re.compile(r"head=(?:[0-9a-f]{7,40}|-|\?)(?:｜|$)")


def head_full(head: str | None = None) -> str:
    """本地 HEAD 的完整 40 位 sha；读不到/不是 sha 一律降级 `-`，异常不外抛。

    与 `local_head()` 同源（同一个 rev-parse 兜底链），保证 journal 里的 head 与
    自检文本里的 local sha 指同一个提交；读不到写 `-` 而不是抛异常。
    """
    if head is None:
        try:
            head = local_head()
        except Exception as exc:  # noqa: BLE001 — 留痕字段不许把推送带崩
            print(f"WARN 读本地 HEAD 失败（{type(exc).__name__}），留痕 head=-", file=sys.stderr)
            return "-"
    tag = str(head or "").strip().lower()
    return tag if _FULL_SHA.fullmatch(tag) else "-"


def _strip_head_prefix(detail: str) -> str:
    """去掉 annotate_fail 叠的短 head= 前缀（8 位/`?`），免得好端一条记录出现两个 head=。"""
    text = str(detail or "")
    m = _HEAD_PREFIX.match(text)
    return text[m.end():] if m else text


def fail_journal_detail(res: dict, via: str, head: str | None = None) -> str:
    """失败事件进 journal 的 detail：`推送失败[via]｜cls=…｜head=<40hex|->｜<错误首行>｜local <40hex>｜next=…`。

    - `head=` 是 q-807 的验收项（读不到降级 `head=-`，不崩）；
    - `local <sha>` 沿用 journal_push_proof_audit.parse_detail 的口径，新失败事件不再算「缺 local sha」；
    - cls / next / 原始错误首行（截 80 字）原样保留，判定与退出码不受影响。
    """
    sha = head_full(head)
    err = _strip_head_prefix(res.get("detail"))[:80]
    parts = [f"推送失败[{via}]", f"cls={res.get('cls')}", f"head={sha}"]
    if err:
        parts.append(err)
    if sha != "-":
        parts.append(f"local {sha}")
    parts.append(f"next={res.get('next')}")
    return "｜".join(parts)


def unverified_journal_detail(text: str, head: str | None = None) -> str:
    """未验证事件进 journal 的文本：在「推送未验证」后插 `head=<40hex>｜`。

    为什么插在动词后而不是句尾：审计用 `（…）$` 抽 err，句尾追加会把括号顶掉。
    顺手把 `local ?` 补成完整 sha（同源可解析）；已带同一个 head= 就不重复（幂等）。
    """
    sha = head_full(head)
    tag = f"head={sha}"
    out = str(text or "")
    if tag in out:
        return out
    if sha != "-" and "local ?" in out:
        out = out.replace("local ?", f"local {sha}", 1)
    if "推送未验证" in out:
        return out.replace("推送未验证", f"推送未验证 {tag}｜", 1)
    return f"{out} {tag}" if out else tag


def format_fail_line(res: dict) -> str:
    """结构化失败行：`PUSH FAIL｜cls=<枚举>｜detail=head=<sha8|?>｜<原始错误首行>｜next=<…>`。"""
    return f"PUSH FAIL｜cls={res['cls']}｜detail={res['detail']}｜next={res['next']}"


def record_push_failure(res: dict, via: str, summary: dict | None = None) -> None:
    """失败落积压台账（JSONL 追加一行）+ journal 留痕；写失败不影响退出码。

    q-800：detail 与 rec["head"] 都带本地提交前 8 位（读不到 `?`），失败事件能指回提交。
    q-807：journal 这条另带 head=<40 位> 与 `local <40 位>`（与 local_head 同源），
    q-785 的归因口径能直接解析出本地提交；JSONL 与 stdout 字段保持不变。
    """
    res = annotate_fail(res)
    rec = {"at": datetime.now().isoformat(timespec="seconds"), "via": via,
           "cls": res["cls"], "detail": res["detail"], "head": res["head"],
           "next": res["next"],
           "retry_after": res["retry_after"], "manual": res["manual"]}
    if summary:
        rec["ahead"] = summary.get("ahead")
        rec["behind"] = summary.get("behind")
        rec["pending"] = summary.get("total")
    try:
        FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with FAILURE_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass
    jlog("push", fail_journal_detail(res, via), "github:main")


def _state_sha() -> str:
    try:
        data = json.loads((ROOT / ".git" / "pushed_state.json").read_text(encoding="utf-8"))
        return f"{str(data.get('local_head') or '')[:8]}→{str(data.get('remote_head') or '')[:8]}"
    except (OSError, ValueError):
        return ""


PUSH_STATE_PATH = ROOT / ".git" / "pushed_state.json"


def push_state() -> dict:
    """读 `.git/pushed_state.json`（每次成功推送由推送路径写入）；读不到就当没基线。"""
    try:
        data = json.loads(PUSH_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def baseline_ref() -> tuple[str, str, str]:
    """返回 (local_head, remote_head, source)；source=`pushed_state` 或 `stale-ref`。"""
    state = push_state()
    local = str(state.get("local_head") or "").strip()
    remote = str(state.get("remote_head") or "").strip()
    if local:
        return local, remote, "pushed_state"
    return "", "", "stale-ref"


def _rev_count(a: str, b: str) -> int | None:
    """`git rev-list --count a..b`；提交不存在/命令失败一律 None（不许当成 0）。"""
    out = _git("rev-list", "--count", f"{a}..{b}")
    return int(out) if out.isdigit() else None


# ---------------------------------------------------------------- 分叉自检（q-121）
# 为什么不能只看 commit sha：这台机器的推送走 GitHub API，API 会重建提交对象，
# 同一个 tree 推两次可能得到不同的 commit sha。所以「有没有分叉」只能比 tree；
# sha 不同但 tree 相同 = 内容一致，不是分叉。

def _git(*args: str) -> str:
    try:
        out = _proc().run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                          timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    # 单测会把 subprocess.run 换成只记账的假实现（返回 None）；留痕功能不许把它带崩。
    if getattr(out, "returncode", 1) != 0:
        return ""
    return (getattr(out, "stdout", "") or "").strip()


def local_head() -> str:
    return _git("rev-parse", "HEAD") or _local_head_from_refs()


def local_tree() -> str:
    return _git("rev-parse", "HEAD^{tree}")


def ahead_behind() -> tuple[int, int] | None:
    """本地相对**上次真正推出去的那一对**（pushed_state）的 (领先, 落后) 提交数。

    为什么不用 origin/main：这台机器的推送走 GitHub API，API 会重建提交对象，
    `refs/remotes/origin/main` 指向的是上次 fetch 拉下来的重建 sha，本地永远不可能有它，
    于是 `HEAD..origin/main` 恒为非零——同一份内容被长期误报成「双向分叉」（2026-12-07 实测
    ahead=25/behind=19，两侧 tree 完全一致）。所以基线必须换成 `.git/pushed_state.json`
    里上一次推送写下的 local_head / remote_head：

    - ahead = 上次推送之后本地又攒了几个提交；
    - behind = 远端重建 sha 若恰好存在于本地才数（通常不存在，记 0）；
      真正「远端有新东西」的形状会在 tree 比对里以 diverge 出现，不需要靠 behind 猜；
    - 基线缺失（文件丢了/没写过）才退回 origin/main，并用 `stale-ref` 标出来，
      让读数字的人知道这一行不可信，而不是把旧噪声当成真分叉。
    """
    base, remote_ref, source = baseline_ref()
    if source == "pushed_state":
        ahead = _rev_count(base, "HEAD")
        if ahead is None:
            return None
        behind = 0
        if remote_ref and _git("rev-parse", "--verify", f"{remote_ref}^{{commit}}"):
            behind = _rev_count("HEAD", remote_ref) or 0
        return ahead, behind
    ahead = _rev_count("origin/main", "HEAD")
    behind = _rev_count("HEAD", "origin/main")
    if ahead is None or behind is None:
        return None
    return ahead, behind


# ------------------------------------------------- 真独有 / 重复补丁（q-155）
# 为什么还要 patch-id：ahead 只数「本地多几个提交」，数不出这批提交里有多少是
# 远端已经有的同一份补丁（API 重建 sha 会造出一整条重复历史）。2026-12-07 实测
# 本地 38 个提交对 origin/main 是 0 独有 / 38 重复——ahead 看着吓人，实际一个字节
# 都没漏推。收编这类分叉时，「能丢哪些提交」只能由 patch-id 回答。

def patch_id_report(upstream: str = "origin/main") -> dict | None:
    """返回 {unique, duplicate, commits:[(sha, subject)]}；没有 upstream 引用就 None。"""
    if not _git("rev-parse", "--verify", f"{upstream}^{{commit}}"):
        return None
    lines = [ln for ln in _git("cherry", upstream, "HEAD").splitlines() if ln.strip()]
    commits = []
    for ln in lines:
        if ln.startswith("+"):
            sha = ln[2:].strip()
            commits.append((sha, _git("show", "-s", "--format=%s", sha)))
    return {"unique": len(commits), "duplicate": len([ln for ln in lines if ln.startswith("-")]),
            "commits": commits, "upstream": upstream}


def cmd_fork_report() -> int:
    up = _git("rev-parse", "--short", "origin/main")
    report = patch_id_report()
    if report is None:
        print("判不了：本地没有 origin/main 引用（先 git fetch origin main）；rc=2")
        return 2
    print(f"基线 origin/main {up or '?'}（本地引用，可能过期）")
    print(f"patch-id 真独有 {report['unique']} / 同补丁重复 {report['duplicate']}")
    for sha, subject in report["commits"]:
        print(f"  + {sha[:8]} {subject[:70]}")
    if report["unique"]:
        print("这些补丁远端没有：要重放/推送；重复提交可以丢，独有的一条都不能丢")
        return 1
    print("OK 没有真独有补丁：领先/同内容不同链只是历史被重建过，不是内容分叉")
    return 0


def _slug_from_url(url: str) -> str:
    match = re.search(r"github\.com[:/]([^/]+)/([^/.]+)", url or "")
    return f"{match.group(1)}/{match.group(2)}" if match else ""


def _git_dirs(root: Path | None = None) -> tuple[Path, Path]:
    """把「仓库根」解析成 (gitdir, commondir)，兼容 `git worktree`。

    普通仓库：`.git` 是目录，两者相同。
    linked worktree：`.git` 是**文件**，内容一行 `gitdir: <path>`（指向
    `<主仓>/worktrees/<name>`）；该目录下常有 `commondir` 指向主仓。
    config、`refs/heads/*`、`packed-refs` 都在 commondir 上，而 `HEAD` 是
    每个 worktree 各自的（在 gitdir 里）。读错目录就会静默返空——本函数就是修这个。

    解析不出来时原样返回 `<root>/.git`，让调用方照旧走「读不到 → 空」的分支。
    """
    base = root or ROOT
    dot = base / ".git"
    try:
        if dot.is_dir():
            return dot, dot
        text = dot.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return dot, dot
    match = re.search(r"^gitdir:\s*(.+)$", text, re.M)
    if not match:
        return dot, dot
    gitdir = Path(match.group(1).strip())
    if not gitdir.is_absolute():
        gitdir = (base / gitdir).resolve()
    try:
        common = (gitdir / "commondir").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return gitdir, gitdir
    if not common:
        return gitdir, gitdir
    commondir = Path(common)
    if not commondir.is_absolute():
        commondir = (gitdir / commondir).resolve()
    return gitdir, commondir


def _slug_from_git_config(root: Path | None = None) -> str:
    """`git` 子进程返空时兜底：直接从 `commondir/config` 的 `[remote "origin"]` 读 url。

    2026-12-07 的「成功但无 sha」有 15 条，根因是 repo_slug 依赖 `git remote get-url`；
    git 被子进程/权限/代理环境弄哑时 slug 变空，_push_proof 就退化成 remote ?。
    """
    try:
        text = (_git_dirs(root)[1] / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    block = re.search(r'\[remote\s+"origin"\]\s*(.*?)(?=\n\[|\Z)', text, re.S)
    if not block:
        return ""
    url = re.search(r'^\s*url\s*=\s*(\S+)', block.group(1), re.M)
    return _slug_from_url(url.group(1)) if url else ""


def _local_head_from_refs(root: Path | None = None) -> str:
    """`git rev-parse` 返空时兜底：读 `commondir/refs/heads/main`（再退 packed-refs）。

    detached HEAD 也认：gitdir 的 `HEAD` 里若是 40 位 sha，直接当 HEAD；我们只做留痕，
    不做引用解析，读到的就是本机当前提交。worktree 的 HEAD 在 gitdir，分支 ref 在 commondir。
    """
    gitdir, commondir = _git_dirs(root)
    for ref in ("refs/heads/main", "refs/heads/master"):
        try:
            text = (commondir / ref).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if re.fullmatch(r"[0-9a-f]{40}", text):
            return text
    try:
        packed = (commondir / "packed-refs").read_text(encoding="utf-8")
    except OSError:
        packed = ""
    for line in packed.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] and parts[1] in ("refs/heads/main", "refs/heads/master"):
            if re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                return parts[0]
    try:
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        head = ""
    if re.fullmatch(r"[0-9a-f]{40}", head):
        return head
    return ""


def repo_slug() -> str:
    return _slug_from_url(_git("remote", "get-url", "origin")) or _slug_from_git_config()


def _read_body(resp) -> bytes:
    """分块循环读到 EOF；不依赖单次 ``read()`` / Content-Length 一次读全超长响应。"""
    chunks: list[bytes] = []
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def api_get(url: str, timeout: int = 20, retries: int = 2) -> dict:
    """GitHub API GET；瞬时截断/超时有限次重试，仍失败才上抛（判 unknown）。"""
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token()}",
        "User-Agent": "astock-push-guard",
    })
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = _read_body(resp)
            return json.loads(raw.decode("utf-8"))
        except (http.client.IncompleteRead, json.JSONDecodeError, OSError, TimeoutError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    raise last  # type: ignore[misc]


def remote_main() -> tuple[str, str, str]:
    """返回 (远端 main 的 commit sha, 该 commit 的 tree sha, 错误说明)。"""
    slug = repo_slug()
    if not slug:
        return "", "", "拿不到 origin 仓库名"
    try:
        ref = api_get(f"https://api.github.com/repos/{slug}/git/ref/heads/main")
        commit_sha = str((ref.get("object") or {}).get("sha") or "")
        if not commit_sha:
            return "", "", "API 未返回 ref.object.sha"
        commit = api_get(f"https://api.github.com/repos/{slug}/git/commits/{commit_sha}")
    except Exception as exc:  # noqa: BLE001 —— 网络/鉴权都会走到这里，只当「判不了」
        return "", "", f"{type(exc).__name__}: {exc}"
    tree_sha = str((commit.get("tree") or {}).get("sha") or "")
    if not tree_sha:
        return commit_sha, "", "API 未返回 commit.tree.sha"
    return commit_sha, tree_sha, ""


# ------------------------------------------- origin/main 引用新鲜度（q-329）
# `git status` 报的「ahead 262, behind 220」在这台机器上基本是假的：推送走 GitHub API，
# API 会重建提交对象，`refs/remotes/origin/main` 长期停在某次 fetch 的旧 sha 上。
# 两个数字本身分不出「引用过期」与「真分叉」——能分的只有 tree：
# tree 一致 = 内容早推出去了（引用过期，rc 仍 0，只提示 fetch --prune）；
# tree 不一致且引用两侧都缺提交 = 真有内容没对上（ALERT，rc=1）。

def ref_drift() -> dict | None:
    """本地 origin/main **引用**相对 HEAD 的提交差（只读，不碰任何引用）。

    返回 {"ref", "ahead", "behind"}：ahead=HEAD 有而引用没有，behind=引用有而 HEAD 没有；
    引用不存在 / 数不出来返回 None（不许当成 0/0）。
    """
    ref = _git("rev-parse", "--verify", "origin/main^{commit}")
    if not ref:
        return None
    ahead = _rev_count("origin/main", "HEAD")
    behind = _rev_count("HEAD", "origin/main")
    if ahead is None or behind is None:
        return None
    return {"ref": ref, "ahead": ahead, "behind": behind}


# ------------------------------------------- 引用自动对齐（q-428）
# q-329 只把「引用过期」当提示打出来，于是假 ahead 一直留在本地：`git status -sb` 天天报
# `[ahead N]`，复核/交接的人得再看一眼 push_guard 才敢确认没漏推。既然 tree 相同就是
# 「内容一致」的硬证据，那就把本地跟踪引用直接指到 HEAD，让 rev-list 归零——
# 只动 `refs/remotes/origin/main` 这一个本地缓存，不 fetch、不 pull、不 push、不碰分支。
#
# 为什么 API 重建让引用永远对不上：推送走 GitHub API，每次都会重建提交对象，远端 main 的
# commit sha 在本地根本不存在；`origin/main` 于是停在某次 fetch 的旧链上，与 HEAD 互有对方
# 没有的「孪生提交」。tree 一样说明两边内容逐字节相同，改引用不会丢任何内容。

TRACKING_REF = "refs/remotes/origin/main"


def _git_ok(*args: str) -> tuple[bool, str]:
    """跑一条**会改仓库**的 git 子命令，返回 (是否成功, 输出)。

    为什么不复用 `_git`：它把「失败」与「没有输出」都糊成空串，而 `git update-ref`
    成功时恰好一个字都不打印——分不出来就等于不知道有没有写成。
    """
    try:
        proc = _proc().run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                          timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    code = getattr(proc, "returncode", 1)
    out = ((getattr(proc, "stdout", "") or "") + (getattr(proc, "stderr", "") or "")).strip()
    return code == 0, out


def align_ref(info: dict | None = None) -> dict:
    """tree 一致时把本地 `refs/remotes/origin/main` 对齐到 HEAD（q-428）。

    只写本地跟踪引用，不联网、不动工作区。返回
    `{"action": "updated"|"skip", "reason", "changed", ...}`，四种情况一律跳过并给原因：

    - 取不到远端（state=unknown）：连远端在哪都不知道，不改；
    - tree 不一致（state=diverge）：有真内容没对上，拿引用盖掉等于把证据藏起来；
    - 双向分叉（forked）：本地与远端各有对方没有的提交，plain push 会被拒，得先重放；
    - 本地落后远端（tree 不同且引用有 HEAD 没有的提交）：别用旧 HEAD 覆盖远端位置；
    - 引用已对齐（ahead=0）：没有可消的假 ahead。
    """
    info = info or divergence()
    state = info.get("state")
    if state == "unknown":
        return {"action": "skip", "changed": False,
                "reason": f"取不到远端（{info.get('error') or '未知原因'}）"}
    drift = ref_drift()
    if drift is None:
        return {"action": "skip", "changed": False,
                "reason": "本地没有 origin/main 引用（从没 fetch 过）"}
    if state == "diverge":
        if drift["behind"] > 0 and drift["ahead"] == 0:
            return {"action": "skip", "changed": False, "drift": drift,
                    "reason": f"本地落后远端 {drift['behind']} 条（引用有 HEAD 没有的提交），不回写 HEAD"}
        return {"action": "skip", "changed": False, "drift": drift,
                "reason": "tree 不一致：有内容没对上，不能拿引用盖掉"}
    if info.get("forked"):
        return {"action": "skip", "changed": False, "drift": drift,
                "reason": f"双向分叉 ahead={info.get('ahead')} behind={info.get('behind')}："
                          "两侧各有对方没有的提交，先重放再对齐"}
    if drift["ahead"] == 0:
        return {"action": "skip", "changed": False, "drift": drift,
                "reason": "引用已与 HEAD 对齐（ahead=0）"}
    head = info.get("local_head") or local_head()
    if not re.fullmatch(r"[0-9a-f]{40}", head or ""):
        return {"action": "skip", "changed": False, "drift": drift,
                "reason": f"本地 HEAD sha 不可用（{head or '空'}），不敢写引用"}
    ok, out = _git_ok("update-ref", TRACKING_REF, head)
    if not ok:
        return {"action": "skip", "changed": False, "drift": drift,
                "reason": f"git update-ref 失败（{out[:80] or '无输出'}）"}
    left = _rev_count("origin/main", "HEAD")
    note = f"已把 {TRACKING_REF} 指到本地 HEAD {head[:8]}（只动本地引用，没 fetch 没 pull）"
    if drift["behind"] > 0:
        note += f"；被顶掉的旧引用落后侧 {drift['behind']} 条是 API 重建的孪生提交（tree 一致＝内容相同）"
    return {"action": "updated", "changed": True, "reason": note,
            "from": drift["ref"], "to": head, "after": left, "drift": drift}


def divergence() -> dict:
    """本地 HEAD 与远端 main 的一致度：只看 tree，不看 commit sha；另带 ahead/behind 与基线来源。"""
    head, tree = local_head(), local_tree()
    remote_commit, remote_tree, err = remote_main()
    counts = ahead_behind()
    ahead, behind = counts if counts else (None, None)
    base_local, base_remote, source = baseline_ref()
    # 双向分叉：两边都有对方没有的提交。tree 一致也可能是这种形状（同内容、不同链），
    # 所以它必须独立于 tree 判定，单独报（q-136 的坑就在「只看 tree 就漏了」）。
    # 基线是 pushed_state 时，behind 只在远端重建 sha 恰好落在本地时才非零，
    # 否则 API 重建造成的「同内容不同链」会被长期误报成 ALERT（q-152）。
    forked = bool(counts and counts[0] > 0 and counts[1] > 0)
    if err or not tree or not remote_tree:
        state = "unknown"
    elif tree == remote_tree:
        state = "same"
    else:
        state = "diverge"
    return {"local_head": head, "local_tree": tree, "remote_head": remote_commit,
            "remote_tree": remote_tree, "state": state, "error": err,
            "ahead": ahead, "behind": behind, "forked": forked,
            "baseline": source, "baseline_local": base_local, "baseline_remote": base_remote}


# --------------------------------------------------------------- 积压量化（q-461）

def line_of(subject: str) -> str:
    """从提交标题归出「线」：优先 q-xxx 任务号；否则 conventional 前缀 type(scope)；再否则冒号前段。"""
    m = re.search(r"q-\d+", subject or "")
    if m:
        return m.group(0)
    m = re.match(r"^[A-Za-z]+(?:\([^)]*\))?", subject or "")
    if m and m.group(0):
        return m.group(0)
    if ":" in (subject or ""):
        return subject.split(":", 1)[0].strip()[:20] or "other"
    return "other"


def _pending_commits(base: str | None) -> list[dict]:
    """基点之后、本地 HEAD 之前的提交（最老在前）；字段 sha/date/subject/line。"""
    rng = f"{base}..HEAD" if base else "HEAD"
    text = _git("rev-list", "--reverse", "--format=%h%x1f%aI%x1f%s", rng)
    commits: list[dict] = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\x1f")
        if len(parts) < 3:
            continue
        sha, date, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        commits.append({"sha": sha, "date": date, "subject": subject, "line": line_of(subject)})
    return commits


def _age_human(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60)}m"


def backlog_summary() -> dict:
    """待推积压的量化快照：ahead/behind、最老未推提交、按线分组、积压时长。"""
    base, _remote_ref, source = baseline_ref()
    commits = _pending_commits(base or None)
    by_line = Counter(c["line"] for c in commits)
    counts = ahead_behind()
    ahead, behind = counts if counts else (None, None)
    oldest = commits[0] if commits else None
    age_seconds: float | None = None
    if oldest:
        try:
            dt = datetime.fromisoformat(oldest["date"])
            age_seconds = max(0.0, (datetime.now(timezone.utc).astimezone() - dt).total_seconds())
        except ValueError:
            age_seconds = None
    return {"ahead": ahead, "behind": behind, "baseline": source,
            "total": len(commits), "commits": commits, "by_line": dict(by_line),
            "oldest": oldest, "age_seconds": age_seconds}


def render_backlog_md(summary: dict, *, generated_at: str | None = None) -> str:
    now_s = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ahead = summary["ahead"] if summary["ahead"] is not None else "?"
    behind = summary["behind"] if summary["behind"] is not None else "?"
    lines = ["# 推送积压快照（push_guard --status 自动生成，可重生成）", "",
             f"- 生成时间：{now_s}",
             f"- ahead {ahead} / behind {behind}（基线 {summary['baseline']}）",
             f"- 待推提交：{summary['total']} 条"]
    oldest = summary["oldest"]
    if oldest:
        age = _age_human(summary["age_seconds"])
        lines += ["", "## 最老未推提交",
                  f"- 提交：`{oldest['sha']}` {oldest['date']}",
                  f"- 标题：{oldest['subject']}",
                  f"- 已积压：{age}"]
    else:
        lines += ["", "## 最老未推提交", "", "无待推提交（tree 一致即视为已同步）。"]
    if summary["by_line"]:
        lines += ["", "## 按线分组计数", "", "| 线 | 条数 |", "| --- | --- |"]
        for line, n in sorted(summary["by_line"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| {line} | {n} |")
    if summary["commits"]:
        lines += ["", "## 明细（最老在前）", "",
                  "| 提交 | 时间 | 线 | 标题 |", "| --- | --- | --- | --- |"]
        for c in summary["commits"]:
            lines.append(f"| `{c['sha']}` | {c['date']} | {c['line']} | {c['subject'][:60]} |")
    lines += ["", "## 判据说明：为什么不比 commit sha", "",
              "本仓库推送走 GitHub Git Data API，API 会为每次重放**重建提交对象**：",
              "同一份内容推上去，远端 commit sha 与本地 sha 也会不同。因此：", "",
              "- **成功判据是 tree / blob 一致**：先比 HEAD tree 与远端 main tree，",
              "  必要时逐路径比 blob sha；两边一致即内容已送达。",
              "- 「本地 sha ≠ 远端 sha」**不再记为失败**，也不写进失败原因；",
              "  只有 tree/blob 对不上才判未推送或不一致。", ""]
    return "\n".join(lines)


def write_backlog_report(summary: dict, path: Path | None = None) -> Path:
    path = path or BACKLOG_REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_backlog_md(summary), encoding="utf-8")
    return path


# ------------------------------------------- tree / blob 比对判成功（q-462）

def local_tree_entries(tree_sha: str) -> dict[str, str]:
    """本地 tree 的逐路径 blob sha：`git -c core.quotePath=false ls-tree -r <tree>`。

    关掉 quotePath：默认 git 会把非 ASCII 路径打成八进制转义，和远端明文路径对不上，
    会把中文文件名全部误判成 missing-remote（2026-12-07 verify-only 实测踩中）。
    """
    out = _git("-c", "core.quotePath=false", "ls-tree", "-r", tree_sha)
    entries: dict[str, str] = {}
    for ln in out.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\w+)\s+([0-9a-f]{40})\t(.+)$", ln)
        if m and m.group(2) == "blob":
            entries[m.group(4)] = m.group(3)
    return entries


def _gh_unescape_path(path: str) -> str:
    """GitHub Git Trees API 对含非 ASCII 的路径返回 C 风格八进制转义并包一层双引号。

    例：`"\"\350\202\241\345\205\250...\""` → 还原成真实 UTF-8 路径；不解码会把
    中文文件名全部误判成 missing-remote（2026-12-07 verify-only 实测踩中）。
    """
    if path.startswith('"') and path.endswith('"'):
        inner = path[1:-1]
        octets = [int(m.group(1), 8) for m in re.finditer(r"\\([0-7]{3})", inner)]
        if octets:
            return bytes(octets).decode("utf-8", errors="replace")
        return inner
    return path


def _remote_subtree(tree_sha: str, prefix: str) -> tuple[dict[str, str], list[dict]]:
    """拉一个子树（``recursive=1``）；返回 ``(blob 条目, 未复核清单)``。

    单批失败/截断只记该前缀，不影响其它子树；半截清单不能用来判 missing-remote。
    """
    entries: dict[str, str] = {}
    unreviewed: list[dict] = []
    slug = repo_slug()
    try:
        data = api_get(f"https://api.github.com/repos/{slug}/git/trees/{tree_sha}?recursive=1")
    except Exception as exc:  # noqa: BLE001 —— 该批失败隔离到该前缀
        unreviewed.append({"prefix": prefix, "reason": f"{type(exc).__name__}: {exc}"})
        return entries, unreviewed
    if data.get("truncated"):
        unreviewed.append({"prefix": prefix, "reason": "tree truncated=true（子树过大）"})
        return entries, unreviewed
    for e in data.get("tree", []):
        if e.get("type") != "blob":
            continue
        p = _gh_unescape_path(e["path"])
        if prefix:
            p = f"{prefix}/{p}"
        entries[p] = e["sha"]
    return entries, unreviewed


def remote_tree_entries(tree_sha: str) -> tuple[dict[str, str], list[dict]]:
    """按顶层目录分批拉远端树：根树非递归列出顶层 blob/子树，再逐子树递归。

    返回 ``(entries, unreviewed)``：entries 为已复核路径→blob sha；
    unreviewed 为 ``{prefix, reason}``，记录哪一批没取到 / 被截断。
    """
    slug = repo_slug()
    if not slug or not tree_sha:
        return {}, [{"prefix": "/", "reason": "缺 slug 或 tree sha"}]
    try:
        root = api_get(f"https://api.github.com/repos/{slug}/git/trees/{tree_sha}")
    except Exception as exc:  # noqa: BLE001
        return {}, [{"prefix": "/", "reason": f"根树读取失败：{type(exc).__name__}: {exc}"}]
    entries: dict[str, str] = {}
    unreviewed: list[dict] = []
    if root.get("truncated"):
        unreviewed.append({"prefix": "/", "reason": "根树 truncated=true"})
        return entries, unreviewed
    for e in root.get("tree", []):
        name = _gh_unescape_path(e["path"])
        if e.get("type") == "blob":
            entries[name] = e["sha"]
        elif e.get("type") == "tree":
            sub, bad = _remote_subtree(e["sha"], prefix=name)
            entries.update(sub)
            unreviewed.extend(bad)
    return entries, unreviewed


def _under_prefix(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _compare_blobs(local: dict[str, str], remote: dict[str, str],
                   unreviewed: list[dict]) -> tuple[list[dict], list[str], int]:
    """逐路径比对；落在未复核前缀下的路径不计差异，单列未复核。"""
    prefixes = [u["prefix"] for u in unreviewed]
    diffs: list[dict] = []
    un_paths: set[str] = set()
    for path in sorted(set(local) | set(remote)):
        if any(_under_prefix(path, p) for p in prefixes):
            un_paths.add(path)
            continue
        if path not in remote:
            diffs.append({"path": path, "side": "missing-remote", "local": local.get(path, "")[:8]})
        elif path not in local:
            diffs.append({"path": path, "side": "missing-local", "remote": remote.get(path, "")[:8]})
        elif local[path] != remote[path]:
            diffs.append({"path": path, "side": "blob",
                          "local": local[path][:8], "remote": remote[path][:8]})
    checked = len(set(local) | set(remote)) - len(un_paths)
    return diffs, sorted(un_paths), checked


def blob_mismatches(local_tree_sha: str | None = None,
                    remote_tree_sha: str | None = None) -> list[dict]:
    """逐路径比 blob；返回差异清单（missing-remote / missing-local / blob 不一致）。"""
    local = local_tree_entries(local_tree_sha or local_tree())
    remote, _unrev = remote_tree_entries(remote_tree_sha or remote_main()[1])
    diffs, _un, _n = _compare_blobs(local, remote, [])
    return diffs


def verify_blobs() -> dict:
    """只读复核：本地 HEAD 与远端 main 的 blob 是否逐路径一致。

    state ∈ match / mismatch / partial / unknown：
    - match：已复核路径全部一致，且无未复核；
    - mismatch：已复核路径里有差异（仍附未复核清单）；
    - partial：已复核路径一致，但另有路径因分批失败 / 截断未复核；
    - unknown：根树 / 本地树取不到，整体判不了。
    """
    _head, tree = local_head(), local_tree()
    _rcommit, rtree, err = remote_main()
    if err or not tree or not rtree:
        return {"state": "unknown", "error": err or "tree 缺失", "mismatches": [],
                "checked": 0, "unreviewed": [], "unreviewed_detail": []}
    local = local_tree_entries(tree)
    if not local:
        return {"state": "unknown", "error": "本地树读不到条目", "mismatches": [],
                "checked": 0, "unreviewed": [], "unreviewed_detail": []}
    remote, unreviewed = remote_tree_entries(rtree)
    diffs, un_paths, checked = _compare_blobs(local, remote, unreviewed)
    if diffs:
        state = "mismatch"
    elif un_paths:
        state = "partial"
    else:
        state = "match"
    return {"state": state, "mismatches": diffs, "checked": checked,
            "unreviewed": un_paths, "unreviewed_detail": unreviewed,
            "local_tree": tree, "remote_tree": rtree}


def cmd_verify_only() -> int:
    """`--verify-only`：只读复核 tree/blob，不推送、不写引用。"""
    info = divergence()
    print(f"local  HEAD {info['local_head'][:8] or '?'} tree {info['local_tree'][:8] or '?'}")
    if info["state"] == "unknown":
        print(f"远端取不到：{info['error'] or '未知原因'}；blob 复核判不了（rc=2）")
        return 2
    print(f"remote main {info['remote_head'][:8]} tree {info['remote_tree'][:8]}")
    res = verify_blobs()
    if res["state"] == "unknown":
        print(f"blob 复核判不了：{res['error']}（rc=2）")
        return 2
    un = res.get("unreviewed") or []
    print(f"blob 已复核 {res['checked']} 个路径")
    if res["state"] == "match":
        print("OK blob 一致（commit sha 不同只是 API 重建提交，不算不一致）")
        return 0
    if res["state"] == "partial":
        reasons = "; ".join(sorted({u["reason"] for u in res.get("unreviewed_detail", [])}))
        print(f"PARTIAL 已复核 {res['checked']} 条一致；另有 {len(un)} 条未复核：{reasons}（rc=2）")
        for p in un[:30]:
            print(f"  - [未复核] {p}")
        return 2
    print(f"MISMATCH {len(res['mismatches'])} 个路径不一致：")
    for d in res["mismatches"][:30]:
        print(f"  - [{d['side']}] {d['path']} local={d.get('local', '-')} remote={d.get('remote', '-')}")
    if un:
        print(f"另有 {len(un)} 条未复核（不计入差异）")
    return 1


def _print_backlog(summary: dict) -> None:
    """把积压快照打到 --status 输出里：最老未推提交、按线分组、积压时长。"""
    oldest = summary["oldest"]
    if oldest:
        print(f"backlog 待推 {summary['total']} 条；最老 {oldest['sha']} {oldest['date']}"
              f"（{oldest['subject'][:50]}）；已积压 {_age_human(summary['age_seconds'])}")
    else:
        print(f"backlog 待推 {summary['total']} 条")
    if summary["by_line"]:
        parts = [f"{k}={v}" for k, v in sorted(summary["by_line"].items(),
                                               key=lambda kv: (-kv[1], kv[0]))]
        print("按线：" + "，".join(parts))


_OUTBOX_MOD = None


def _outbox_triage():
    """按文件路径加载 scripts/push_outbox_triage.py（q-758 的只读分诊），复用其 build_result。

    不复制判定逻辑：组数/超 24h/需人工全部由 triage 的同一结构给出，这里只做展示。
    脚本缺失/导入失败返回 None，由调用方降级成 `OUTBOX ?`，不得因此改 --status 的 rc。
    """
    global _OUTBOX_MOD
    if _OUTBOX_MOD is None:
        import importlib.util
        import sys

        path = ROOT / "scripts" / "push_outbox_triage.py"
        spec = importlib.util.spec_from_file_location("push_outbox_triage_for_status", path)
        mod = importlib.util.module_from_spec(spec)
        # dataclass 装饰器要能在 sys.modules 里找到自己的模块，否则报 NoneType.__dict__。
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _OUTBOX_MOD = mod
    return _OUTBOX_MOD


def outbox_reading(dir_path: Path | None = None, now: datetime | None = None) -> dict:
    """读 outbox 分诊读数（只读）：与 `scripts/push_outbox_triage.py --json` 同一 build_result。"""
    triage = _outbox_triage()
    return triage.build_result(triage.scan_dir(dir_path or OUTBOX_DIR), now or datetime.now())


def _fmt_outbox_age(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}h"


def outbox_line(reading: dict) -> str:
    """把分诊读数压成一行 OUTBOX；数字直接取 build_result 的 groups/files/rows。"""
    rows = reading["rows"]
    oldest = max((r["age_h"] for r in rows if r["age_h"] is not None), default=None)
    overdue = sum(1 for r in rows if r["overdue"])
    human = sum(1 for r in rows if r["needs_human"])
    counts = (f"文件={reading['files']} 最老={_fmt_outbox_age(oldest)} "
              f"超24h={overdue} 需人工={human}")
    if not rows:
        return f"OUTBOX 0 组（{counts}；{_rel(OUTBOX_DIR)} 无 *.json）"
    return f"OUTBOX 组数={reading['groups']}（{counts}；同源 scripts/push_outbox_triage.py）"


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def _print_outbox(dir_path: Path | None = None, now: datetime | None = None) -> dict | None:
    """把 OUTBOX 一行打进 --status；任何异常只降级为提示，不碰 rc。"""
    try:
        reading = outbox_reading(dir_path, now)
    except Exception as exc:  # noqa: BLE001 — 读数失败不许拖垮分叉自检
        print(f"OUTBOX ?（读不到 scripts/push_outbox_triage.py：{type(exc).__name__}: {exc}）")
        return None
    print(outbox_line(reading))
    return reading


def _cmd_status_body(align: bool = True) -> int:
    info = divergence()
    print(f"local  HEAD {info['local_head'][:8] or '?'} tree {info['local_tree'][:8] or '?'}")
    if info["baseline"] == "stale-ref":
        print("基线：.git/pushed_state.json 不可用 → 退回 origin/main（stale-ref），数字可能受 API 重建影响")
    else:
        print(f"基线：pushed_state（上次推送 local {info['baseline_local'][:8] or '?'}"
              f" → remote {info['baseline_remote'][:8] or '?'}）")
    if info["ahead"] is None:
        print("fork ahead=? behind=?（数不出来：origin/main 或 HEAD 缺失）")
    else:
        print(f"fork ahead={info['ahead']} behind={info['behind']}")
    _print_backlog(BACKLOG_SUMMARY)
    _print_outbox()
    if info["state"] == "unknown":
        print(f"远端取不到：{info['error'] or '未知原因'}；判不了是否分叉（rc=2）")
        return 2
    print(f"remote main {info['remote_head'][:8]} tree {info['remote_tree'][:8]}")
    drift = ref_drift()
    if drift is None:
        print("origin/main 引用不可用（没 fetch 过）：只按 tree 判，引用新鲜度未知")
    elif drift["behind"] > 0 and info["state"] == "diverge":
        # 真分叉：内容真的对不上（tree 不同），且引用两侧各有对方没有的提交。
        print(f"ALERT 真分叉：tree 不一致，且 origin/main 引用两侧都缺提交"
              f"（本地领先 {drift['ahead']} / 落后 {drift['behind']}）——"
              "有真内容没推上去，先看清哪边缺什么再重放（不要 force push）")
        return 1
    elif drift["ahead"] > 0 and info["state"] == "same":
        # 引用停在旧 sha 上，但 tree 已对齐：这就是 git status 那个假 ahead 的来源。
        # q-428 起不再只提示：直接把本地跟踪引用对齐到 HEAD，让 rev-list 归零。
        verdict = align_ref(info) if align else {
            "action": "skip", "changed": False, "reason": "--no-align：只读模式不动引用"}
        if verdict["changed"]:
            print(f"ref 过期 {drift['ahead']} 条：{verdict['reason']}；"
                  f"git rev-list --count origin/main..HEAD = {verdict.get('after')}")
        else:
            print(f"ref 过期 {drift['ahead']} 条：本地 origin/main 引用停在 {drift['ref'][:8]}，"
                  f"与 HEAD 差 领先 {drift['ahead']} / 落后 {drift['behind']}（落后侧是旧链上的重建提交）；"
                  f"未对齐：{verdict['reason']}；建议 git fetch --prune（不要 pull --rebase）")
    elif drift["behind"] > 0:
        print(f"ref 比 HEAD 新 {drift['behind']} 条：引用已 fetch 到更后面的位置，tree 一致即无需处理"
              "（不动它：回写 HEAD 会丢掉远端那边已有的提交）")
    if info["forked"]:
        print(f"ALERT 双向分叉 ahead={info['ahead']} behind={info['behind']}："
              "本地有远端没有的提交、远端也有本地没有的提交——plain push 必被拒，"
              "先 rebase 摘掉重复提交再推")
        if info["state"] == "same":
            # 同内容不同链也要报：tree 相等不代表推得上去，这是 q-136 漏判的那种形状。
            print("WARN tree 一致但提交链双向分叉：内容没丢，plain push 仍会被拒")
            return 1
    if info["state"] == "same":
        print("OK 本地与远端 tree 一致（commit sha 不同只是 API 重建提交，不算分叉）")
        return 0
    print("WARN 本地 HEAD 的 tree 与远端 main 不一致：有未推送提交，或本地落后")
    return 1


BACKLOG_SUMMARY: dict = {}


def cmd_status(align: bool = True, write_report: bool = False) -> int:
    """分叉自检 + 积压量化；``write_report`` 为真时重生成当天积压报告。"""
    global BACKLOG_SUMMARY
    BACKLOG_SUMMARY = backlog_summary()
    rc = _cmd_status_body(align)
    if write_report:
        write_backlog_report(BACKLOG_SUMMARY)
    return rc


RC_PUSH_OK = 0           # 推上去了，且远端 sha/tree 读得到、tree 一致（或用回执自证一致）
RC_PUSH_FAIL = 1         # 推送命令本身失败（无代理直连路径另有 rc=3）
RC_PUSH_UNVERIFIED = 4   # 推送命令成功，但远端读不到或 tree 不一致：记「未验证」，不许记成功


def push_verdict(ok: bool, info: dict | None) -> tuple[str, str, int]:
    """推送结果三态（q-450，b-341）：成功 / 未验证 / 失败。

    q-431 一天里 7 次「推送成功」都是这么来的：`git push` 返回 0，但 GitHub API 403
    （core 配额 5000/5000 用尽）读不到 remote sha，旧代码照样写「推送成功」——
    留痕比不留更糟，因为下一个 tick 会以为远端真到了，跳过复核。
    判据改成：
      推送失败                        → 失败
      推送成功但读不到远端（403/超时） → 未验证（rc=4）
      推送成功但 tree 不一致           → 未验证（推上去的和本地不是同一份内容）
      推送成功且 tree 一致             → 成功（rc=0）

    q-572 起「读不回」不再直接定案：`settle_push` 会先用推送回执里的 tree 自证，
    证不出来才是未验证；API 可读但 tree 不一致时再逐路径 blob 复核（见下）。
    """
    if not ok:
        return "failed", "失败", RC_PUSH_FAIL
    if not info or info.get("state") == "unknown":
        return "unverified", "未验证", RC_PUSH_UNVERIFIED
    if info.get("state") != "same":
        return "unverified", "未验证", RC_PUSH_UNVERIFIED
    return "ok", "成功", RC_PUSH_OK


# -------------------------------------- 读不回时的自证（q-572）
# 2026-12-07 实测：本地 tree 566dd0bc 与远端一致、直连推成功（update ref: 200），
# 随后的 API 读回复核 403/超时 → 旧口径 rc=4「未验证」。这种记录一天刷出几十条，
# 下一路看到「未验证」又重推一遍；而推送那一刻的证据其实还在手上：
# scripts/push_via_api.py 会把服务器建出的最终 commit tree 打成 `push tree <sha>`，
# 它等于本地 HEAD tree 就证明「本地这份内容已经在远端」，不用再花 API 配额读一遍。

PUSH_TREE_RE = re.compile(r"push tree ([0-9a-f]{40})")
UPDATE_REF_RE = re.compile(r"update ref: (\d{3})")


def push_receipt_proof(out: str) -> dict:
    """用推送子进程的回执自证「远端 tree == 本地 HEAD tree」。

    只认两样：``update ref: 200``（服务器接受了 ref 更新）与 ``push tree <sha>``
    （服务器建出的最终 tree）。``already in sync`` / ``nothing to push`` 是子进程
    已经读过远端 head 并确认一致，同样算内容已在远端。
    state ∈ match / mismatch / unknown；unknown 带 reason，绝不把「没证据」当一致。
    """
    local = local_tree()
    text = out or ""
    if not local:
        return {"state": "unknown", "reason": "本地 HEAD tree 读不到", "local_tree": ""}
    if "already in sync" in text or "nothing to push" in text:
        return {"state": "match", "reason": "推送脚本确认远端与本地一致（无需推送）",
                "local_tree": local, "remote_tree": local, "source": "already_in_sync"}
    status = UPDATE_REF_RE.search(text)
    if not status or status.group(1) != "200":
        return {"state": "unknown", "reason": "回执里没有 update ref: 200", "local_tree": local}
    tree = PUSH_TREE_RE.search(text)
    if not tree:
        return {"state": "unknown", "reason": "回执里没有 push tree（推送脚本未打印）",
                "local_tree": local}
    pushed = tree.group(1)
    return {"state": "match" if pushed == local else "mismatch",
            "local_tree": local, "remote_tree": pushed, "source": "push_receipt"}


def local_content_on_remote(info: dict) -> dict:
    """tree 不一致时回答一件事：本地内容是不是**全部**已经在远端（只是远端多了别人）。

    并发推送（8 路同时推）下 remote 会领先，root tree 必然与本地不同；这不等于
    「本地这份没推上去」。只信逐路径 blob 复核：本地有路径缺失/内容不同 = missing，
    只有远端多出的路径 = ahead；取不全 = unknown（不猜）。
    """
    local_sha = str(info.get("local_tree") or "")
    remote_sha = str(info.get("remote_tree") or "")
    if not local_sha or not remote_sha:
        return {"state": "unknown", "reason": "缺 tree sha"}
    local = local_tree_entries(local_sha)
    remote, unreviewed = remote_tree_entries(remote_sha)
    if not local or not remote:
        return {"state": "unknown", "reason": "tree 条目读不到"}
    diffs, un_paths, checked = _compare_blobs(local, remote, unreviewed)
    bad = [d for d in diffs if d["side"] in ("missing-remote", "blob")]
    extra = [d for d in diffs if d["side"] == "missing-local"]
    if bad:
        return {"state": "missing", "bad": len(bad), "checked": checked,
                "sample": [d["path"] for d in bad[:5]]}
    if un_paths:
        return {"state": "partial", "unreviewed": len(un_paths), "checked": checked}
    return {"state": "ahead", "extra": len(extra), "checked": checked}


def settle_push(ok: bool, info: dict | None, out: str = "") -> dict:
    """三态收敛（q-572）：读不回/读不对时先自证，证不出来才记未验证。

    返回 {state, word, rc, note}：
      - 推送命令失败                    → 失败 rc=1
      - API 读得到且 tree 一致           → 成功 rc=0
      - API 读不回（403/限流/超时）      → 回执 tree 自证：一致=成功 rc=0+告警；
                                          不一致/没证据=未验证 rc=4
      - API 读得到但 tree 不一致         → 逐路径 blob：本地内容全在远端（远端领先）
                                          = 成功 rc=0+告警；本地有路径缺失=未验证 rc=4
    """
    base_state, base_word, base_rc = push_verdict(ok, info)
    if base_rc != RC_PUSH_UNVERIFIED:
        return {"state": base_state, "word": base_word, "rc": base_rc, "note": ""}
    if not info or info.get("state") == "unknown":
        proof = push_receipt_proof(out)
        if proof["state"] == "match":
            return {"state": "ok", "word": "成功", "rc": RC_PUSH_OK,
                    "note": f"API 读不回，凭推送回执自证 tree 一致 {proof['local_tree'][:8]}"
                            "（blob 未复核）"}
        if proof["state"] == "mismatch":
            return {"state": "unverified", "word": "未验证", "rc": RC_PUSH_UNVERIFIED,
                    "note": f"API 读不回，回执 tree {str(proof.get('remote_tree'))[:8]}"
                            f" ≠ 本地 {proof['local_tree'][:8]}"}
        return {"state": "unverified", "word": "未验证", "rc": RC_PUSH_UNVERIFIED,
                "note": f"API 读不回，回执也自证不了：{proof.get('reason', '')}"}
    cont = local_content_on_remote(info)
    if cont["state"] == "ahead":
        return {"state": "ok", "word": "成功", "rc": RC_PUSH_OK,
                "note": f"远端领先 {cont['extra']} 条并发提交，本地内容已全部在远端"
                        f"（逐路径复核 {cont['checked']} 条）"}
    if cont["state"] == "missing":
        return {"state": "unverified", "word": "未验证", "rc": RC_PUSH_UNVERIFIED,
                "note": f"tree 不一致：本地 {cont['bad']} 个路径不在远端或内容不同"
                        f"（{', '.join(cont.get('sample') or [])}）"}
    return {"state": "unverified", "word": "未验证", "rc": RC_PUSH_UNVERIFIED,
            "note": f"tree 不一致且逐路径复核不全（{cont.get('reason') or 'partial'}）"}


_LAST_PUSH_NOTE: dict = {"note": ""}


def _push_outcome(ok: bool, via: str, out: str = "") -> tuple[str, int]:
    """返回（留痕文本, 退出码）。留痕失败不许把「推送已经成功」这件事带崩，整段兜异常。"""
    _LAST_PUSH_NOTE["note"] = ""
    try:
        info = divergence()
    except Exception as exc:  # noqa: BLE001
        word = "未验证" if ok else "失败"
        rc = RC_PUSH_UNVERIFIED if ok else RC_PUSH_FAIL
        return f"{via}推送{word}（自检异常 {type(exc).__name__}）", rc
    verdict = settle_push(ok, info, out)
    # 措辞必须保住旧标签「推送成功」（q-450 跟进）：scripts/journal_push_proof_audit.py
    # 与 scripts/push_journal_audit.py 都按这四个字认「这一次是成功的推送」。
    # 只写「直连成功」时，真推上去的记录会被两份只读审计算进「失败事件」——留痕反而更难对账。
    word = f"推送{verdict['word']}"
    local = str(info.get("local_head") or "?")[:8] or "?"
    if verdict["state"] == "ok":
        _LAST_PUSH_NOTE["note"] = verdict["note"]
        if verdict["note"]:
            return (f"{via}{word} local {local} / remote ?"
                    f"（{verdict['note']}）", verdict["rc"])
        remote = str(info.get("remote_head") or "?")[:8] or "?"
        return f"{via}{word} local {local} → remote {remote}（tree 一致）", verdict["rc"]
    if info.get("state") == "unknown":
        err = str(info.get("error") or "")[:60]
        return (f"{via}{word} local {local} / remote ?（{err}；{verdict['note']}）",
                verdict["rc"])
    remote = str(info.get("remote_head") or "?")[:8] or "?"
    note = verdict["note"] or "tree 不一致"
    return f"{via}{word} local {local} → remote {remote}（{note}）", verdict["rc"]


def _push_proof(ok: bool, via: str, out: str = "") -> str:
    """兼容旧签名：只要留痕文本；判定与退出码走 `_push_outcome`。"""
    return _push_outcome(ok, via, out)[0]


def start_flclash() -> subprocess.Popen | None:
    if not FLCLASH.exists():
        return None
    return _proc().Popen([str(FLCLASH)], cwd=str(FLCLASH.parent),
                         stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_own(proc: subprocess.Popen | None, *, wait_port: int = 10) -> None:
    """只关本次拉起的进程树（/T 连带 FlClashCore 子进程），别人的实例一根手指都不碰。

    为什么用 PID 而不是 /IM：/IM 按映像名杀，会把用户手动开的那个一起带走——
    2026-12-06 就是这么把整机网络弄断的。
    """
    if proc is None:
        return
    if proc.poll() is None:
        _proc().run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                     capture_output=True, text=True, stdin=subprocess.DEVNULL)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    deadline = time.time() + wait_port
    while time.time() < deadline:
        if not proxy_alive(0.5):
            break
        time.sleep(1)


def stop_all() -> None:
    """关闭所有 FlClash 实例（含用户自己开的）。只有显式 --close / --close-only 才走到这里。"""
    for name in ("FlClash", "FlClashCore"):
        _proc().run(["taskkill", "/IM", f"{name}.exe", "/F"], capture_output=True,
                     text=True, stdin=subprocess.DEVNULL)
    deadline = time.time() + 15
    while time.time() < deadline:
        if not proxy_alive(0.5):
            break
        time.sleep(1)


def _success_report(ok: bool, via: str, args, started, borrowed: bool, out: str = "") -> int:
    """成功 / 未验证统一收口：留痕、清理代理树、打印结论。

    `out` 是推送子进程的原始输出——API 读不回时 `_push_outcome` 要拿它里面的
    `push tree` 回执自证（q-572）；没有回执才回落成「未验证」。
    """
    text, rc = _push_outcome(ok, via, out)
    # q-807：只有「未验证」这一档在 journal 里补本地完整 head；PUSH OK 不加（验收口径）。
    # print 的结论行与返回的 rc 完全不变，留痕字段不影响推送判定。
    jlog("push", text if rc == RC_PUSH_OK else unverified_journal_detail(text), "github:main")
    if rc == RC_PUSH_OK:
        print(f"PUSH OK（{via}）")
        if _LAST_PUSH_NOTE.get("note"):
            print(f"WARN {_LAST_PUSH_NOTE['note']}")
    else:
        print(f"PUSH UNVERIFIED（{via}推上去了，但远端读不到/不一致，rc={rc}）")
    if args.close:
        stop_all()
        print("FlClash 已关闭（--close 显式指定）")
    elif not args.keep and started is not None:
        stop_own(started)
        print("已关闭本次拉起的 FlClash 进程树（预设实例未动）")
    elif borrowed:
        print("借用的现有代理保持原样（不是本脚本拉起的，不关）")
    return rc


def _fail_report(res: dict, via: str, started, borrowed: bool, args,
                 summary: dict | None = None) -> int:
    """失败统一收口：清自己拉起的代理树 → 落积压台账 → 打结构化失败行 → 非 0 退出。"""
    if args.close:
        stop_all()
    elif not args.keep and started is not None:
        stop_own(started)
    res = annotate_fail(res)
    record_push_failure(res, via, summary)
    print(format_fail_line(res))
    return 3 if via == "无代理直连" else RC_PUSH_FAIL


def _tail(out: str) -> str:
    return out.strip().splitlines()[-1] if out.strip() else "push: no output"


# 演练用注入错误串（--simulate-fail）；不触网、不把真实限额打满。
_SIMULATED_ERRORS = {
    "rate_limit": "API ERR status=429 method=GET path=/git/ref/heads/main\n"
                  "RETRY-AFTER: 30\nBODY: secondary rate limit exceeded",
    "proxy_dead": "URLError(ConnectionRefusedError(10061, 'Connection refused')): 127.0.0.1:7890",
    "dns": "urllib.error.URLError: <urlopen error [Errno 11001] getaddrinfo failed>",
    "tls_reset": "ConnectionResetError: [WinError 10054] 远程主机强迫关闭了一个现有的连接",
    "auth": "API ERR status=401 method=GET BODY: Bad credentials",
    "too_large": "API ERR status=413 BODY: request payload too large",
    "diverged": "API ERR status=422 method=PATCH path=/git/refs/heads/main BODY: "
                '{"message":"Update is not a fast forward","status":"422"}',
    "hung": "[push_guard] 120s 无新输出，已终止子进程树",
}


# ------------------------------------------------ origin/main 引用新鲜度一条命令（q-764）
# `--status` 回答的是「本地引用与 HEAD 差几条」，回答不了「引用上那个 sha 还是不是远端现状」：
# 引用可能是几天前 fetch 下来的，ahead=0 看着很干净，远端其实已经往前走了好几条。
# 这里只做一件事：借 7890 跑 `git fetch origin main`，前后比 `refs/remotes/origin/main` 的 sha。
# 不推、不 pull、不动工作区；只写本地跟踪引用（fetch 的固有行为）。

FETCH_TIMEOUT = 90


def _short_sha(sha: str | None) -> str:
    return (sha or "")[:8] or "-"


def fetch_main(timeout: int = FETCH_TIMEOUT) -> tuple[bool, str]:
    """经 7890 代理跑一次 `git fetch --prune origin main`；返回 (ok, 原始输出)。"""
    try:
        proc = _proc().run(["git", "fetch", "--prune", "origin", "main"], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, env=_push_env("proxy"))
    except subprocess.TimeoutExpired:
        return False, f"git fetch 超时 {timeout}s"
    except OSError as exc:
        return False, f"拉起 git fetch 失败：{type(exc).__name__}: {exc}"
    out = ((getattr(proc, "stdout", "") or "") + (getattr(proc, "stderr", "") or "")).strip()
    return getattr(proc, "returncode", 1) == 0, out


def format_fresh_line(verdict: str, *, old: str = "", new: str = "",
                      behind: int | str | None = None, ahead: int | str | None = None,
                      proxy: str = "", reason: str = "", source: str = "",
                      via: str = "", elapsed: float | None = None) -> str:
    """一行机器可读结论：`FRESH_CHECK <fresh|stale|unreachable> k=v …`。

    `behind/ahead` 允许字符串 `-`：API 对照路径下本地没有远端新提交对象，
    条数数不出来，必须明示「不可数」而不是留空或编一个 0（q-771）。
    """
    parts = [f"FRESH_CHECK {verdict}", f"old={_short_sha(old)}", f"new={_short_sha(new)}"]
    if behind is not None:
        parts.append(f"behind={behind}")
    if ahead is not None:
        parts.append(f"ahead={ahead}")
    if proxy:
        parts.append(f"proxy={proxy}")
    if source:
        parts.append(f"source={source}")
    if reason:
        parts.append(f"reason={reason}")
    if via:
        parts.append(f"via={via}")
    if elapsed is not None:
        parts.append(f"elapsed={elapsed:.1f}s")
    return " ".join(parts)


def fresh_verdict(old: str, new: str) -> tuple[str, str]:
    """(verdict, reason) 纯判定；旧引用缺失单列成 stale + old-ref-missing。"""
    if not old:
        return "stale", "old-ref-missing"
    if old == new:
        return "fresh", ""
    return "stale", "tip-moved"


def api_remote_head(timeout: int = 20, retries: int = 1) -> tuple[str, str]:
    """GitHub API 取远端 main 的 commit sha；返回 (sha, 错误说明)。

    只借 `git/ref/heads/main` 一个只读端点——不读 tree、不写引用，也不冒充 fetch：
    它给的是远端当前 tip 的 sha，用在 fetch 断线时的**对照**判定上。
    """
    slug = repo_slug()
    if not slug:
        return "", "拿不到 origin 仓库名"
    try:
        ref = api_get(f"https://api.github.com/repos/{slug}/git/ref/heads/main",
                      timeout=timeout, retries=retries)
    except Exception as exc:  # noqa: BLE001 —— 网络/鉴权都会走到这里，只当「取不到」
        return "", f"{type(exc).__name__}: {exc}"
    sha = str((ref.get("object") or {}).get("sha") or "")
    if not sha:
        return "", "API 未返回 ref.object.sha"
    return sha, ""


def _fresh_api_fallback(old: str, *, proxy: str, via: str, t0: float) -> int:
    """代理/fetch 断了之后的对照判定：API 的远端 main sha vs 本地 origin/main。

    `source=api` 明示这是 sha 对照、不是 fetch 结果（`via=` 记 fetch 断在哪一步）。
    stale 时 `behind=- ahead=-`：本地没有远端新提交对象，`rev-list` 数不出条数，
    不许编一个数字（q-771 验收口径）。API 也取不到 → `unreachable-both` rc=2。
    """
    sha, api_err = api_remote_head()
    if not sha:
        line = format_fresh_line("unreachable", old=old, proxy=proxy, source="api",
                                 reason="unreachable-both", via=via,
                                 elapsed=time.time() - t0)
        print(line)
        if api_err:
            print(f"API 也取不到：{api_err}")
        jlog("fetch", line, "github:main")
        return 2

    if old and sha == old:
        verdict, reason, behind, ahead = "fresh", "", None, None
    else:
        verdict = "stale"
        reason = "old-ref-missing" if not old else "tip-moved"
        behind = ahead = "-"

    line = format_fresh_line(verdict, old=old, new=sha, behind=behind, ahead=ahead,
                             proxy=proxy, source="api", reason=reason, via=via,
                             elapsed=time.time() - t0)
    print(line)
    if verdict == "fresh":
        print(f"远端 main 与本地 origin/main 一致：{_short_sha(sha)}（API 对照，未经 fetch）")
    else:
        print(f"远端 main 已变化：{_short_sha(old)} → {_short_sha(sha)}"
              f"（API 对照；本地无远端新提交，behind/ahead 不可数）")
    jlog("fetch", line, "github:main")
    return 0 if verdict == "fresh" else 1


def cmd_fresh_check(args) -> int:
    """`--fresh-check` 入口：准备代理 → fetch → 比 sha → 收口（只关自己拉起的进程树）。"""
    started = None
    borrowed = False
    t0 = time.time()
    old = _git("rev-parse", "--verify", "origin/main^{commit}")

    if proxy_alive():
        borrowed = True
        print("7890 已在监听，借用现有代理 fetch（fetch 完不动它）")
    else:
        started = start_flclash()
        if started is None:
            return _fresh_api_fallback(old, proxy="down", via="no-flclash", t0=t0)
        print(f"已拉起 FlClash（pid {started.pid}），等 7890 …")
        if not wait_proxy(args.timeout):
            stop_own(started)
            return _fresh_api_fallback(old, proxy="started", via="proxy-timeout", t0=t0)

    proxy_tag = "borrowed" if borrowed else "started"
    try:
        ok, out = fetch_main(getattr(args, "fetch_timeout", FETCH_TIMEOUT))
    finally:
        if started is not None and not args.keep:
            stop_own(started)
            print("已关闭本次拉起的 FlClash 进程树（预设实例未动）")

    if not ok:
        if out:
            print(_tail(out))
        return _fresh_api_fallback(old, proxy=proxy_tag, via="fetch-failed", t0=t0)

    new = _git("rev-parse", "--verify", "origin/main^{commit}")
    if not new:
        line = format_fresh_line("unreachable", old=old, proxy=proxy_tag,
                                 reason="ref-absent-after-fetch", elapsed=time.time() - t0)
        print(line)
        jlog("fetch", line, "github:main")
        return 2

    verdict, reason = fresh_verdict(old, new)
    behind = ahead = None
    if verdict == "stale" and old and new:
        behind = _rev_count(old, new)
        ahead = _rev_count(new, old)
    line = format_fresh_line(verdict, old=old, new=new, behind=behind, ahead=ahead,
                             proxy=proxy_tag, source="fetch", reason=reason,
                             elapsed=time.time() - t0)
    print(line)
    if verdict == "fresh":
        print(f"origin/main 未变：{_short_sha(new)} 就是远端现状")
    else:
        print(f"origin/main 已变化：{_short_sha(old)} → {_short_sha(new)}"
              f"（远端新增 {behind} 条，本地独有 {ahead} 条）")
    jlog("fetch", line, "github:main")
    return 0 if verdict == "fresh" else 1


def _final_direct(args) -> int:
    """代理想拉没拉起来时的最后一次尝试：无代理直连（q-151）。"""
    ok, out = run_push_noproxy(timeout=args.push_timeout)
    print(_tail(out))
    res = classify_push(out, rc=0 if ok else 1)
    if ok:
        return _success_report(True, "无代理直连", args, None, False, out)
    return _fail_report(res, "无代理直连", None, False, args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送失败时临时走 FlClash 代理；默认只关本次拉起的")
    ap.add_argument("--timeout", type=int, default=60, help="等 7890 就绪的秒数")
    ap.add_argument("--keep", action="store_true", help="连本次拉起的也保留（调试用）")
    ap.add_argument("--close", action="store_true",
                    help="关闭所有 FlClash 实例（含你预先打开的）；默认只关本次拉起的")
    ap.add_argument("--close-only", action="store_true", help="只执行 --close，不推送")
    ap.add_argument("--status", action="store_true",
                    help="只做分叉自检：比本地 HEAD tree 与远端 main tree（rc=0 一致 / 1 分叉 / 2 取不到）")
    ap.add_argument("--no-align", action="store_true",
                    help="配合 --status：tree 一致时也不回写 origin/main 引用（只打印 fetch 建议）")
    ap.add_argument("--fork-report", action="store_true",
                    help="只做 patch-id 自检：真独有 / 同补丁重复（rc=0 无独有 / 1 有独有 / 2 判不了）")
    ap.add_argument("--fresh-check", action="store_true",
                    help="只判 origin/main 引用新鲜度：借 7890 fetch 后比 sha（rc=0 fresh / 1 stale / 2 取不到）；"
                         "代理/fetch 断了改走 GitHub API 对照（source=api，behind=-）")
    ap.add_argument("--fetch-timeout", type=int, default=FETCH_TIMEOUT,
                    help=f"--fresh-check 里 git fetch 最长秒数（默认 {FETCH_TIMEOUT}s）")
    ap.add_argument("--verify-only", action="store_true",
                    help="只读复核 tree/blob 逐路径一致；不推送、不写引用")
    ap.add_argument("--dry-run", action="store_true", help="只打印待推积压，不触网、不写远端")
    ap.add_argument("--no-report", action="store_true", help="配合 --status：不重生成积压报告文件")
    ap.add_argument("--hung-timeout", type=int, default=HUNG_TIMEOUT,
                    help=f"子进程多少秒无新输出判 hung（默认 {HUNG_TIMEOUT}s），判 hung 即杀子进程树")
    ap.add_argument("--simulate-fail", choices=sorted(_SIMULATED_ERRORS),
                    help="演练：注入指定分类的假失败串，打印结构化 PUSH FAIL 行，不触网")
    ap.add_argument("--push-timeout", type=int, default=PUSH_TIMEOUT,
                    help=f"git push 子进程最长秒数（默认 {PUSH_TIMEOUT}）；必须比 gitlock STALE 至少小 60s，"
                         "否则 push 挂满时写锁会被别的 tick 抢走")
    ap.add_argument("--actor-buckets", nargs="?", type=int, const=50, default=None,
                    metavar="N",
                    help="只读：近 N 条 push 事件按 actor 分桶（缺省 50）；不推送、不补写历史、不改 rc")
    ap.add_argument("--actor", default=None,
                    help="显式指定本次 push 事件的 journal actor（缺省按 DOUBAO_TICK/ASTOCK_* 环境）")
    args = ap.parse_args(argv)

    global _ACTOR_CLI
    _ACTOR_CLI = (args.actor or "").strip() or None

    if args.actor_buckets:
        print(render_actor_buckets(actor_bucket_report(args.actor_buckets), args.actor_buckets))
        return 0

    if args.status:
        return cmd_status(align=not args.no_align, write_report=not args.no_report)
    if args.fresh_check:
        return cmd_fresh_check(args)
    if args.fork_report:
        return cmd_fork_report()
    if args.verify_only:
        return cmd_verify_only()

    stale = lock_stale()
    if args.push_timeout >= stale - 60:
        print(f"REFUSE --push-timeout {args.push_timeout}s 不小于 gitlock STALE {stale}s - 60s 余量；"
              "持锁 push 会被僵尸判定抢锁（b-042）")
        return 2

    if args.close_only:
        stop_all()
        print("FlClash 已关闭，7890 已下线" if not proxy_alive(0.5) else "已发关闭指令，7890 仍在监听")
        return 0

    if args.dry_run:
        summary = backlog_summary()
        print(f"DRY-RUN 待推 {summary['total']} 条（不触网、不写远端）")
        if summary["oldest"]:
            print(f"最老 {summary['oldest']['sha']} {summary['oldest']['date']}")
        return 0

    if args.simulate_fail:
        res = classify_push(_SIMULATED_ERRORS[args.simulate_fail], rc=1,
                             hung=args.simulate_fail == "hung")
        res = annotate_fail(res)
        record_push_failure(res, "simulate")
        print(format_fail_line(res))
        return RC_PUSH_FAIL

    # 通道 A：直连
    ok, out = run_push(use_proxy=False, timeout=args.push_timeout)
    print(_tail(out))
    res = classify_push(out, rc=0 if ok else 1)
    if ok or res["cls"] == Cls.NO_REMOTE_CHANGE:
        return _success_report(True, "直连", args, None, False, out)

    started = None
    borrowed = False
    # 不可重试的分类（auth / too_large / hung）：不换通道盲试，直接落积压转人工。
    if not res["retry"]:
        return _fail_report(res, "直连", None, False, args)

    # rate_limit：必须读到 reset 时刻才退避；超出本次预算就转人工，不盲等。
    if res["cls"] == Cls.RATE_LIMIT and res["retry_after"] is not None:
        budget = max(10, args.push_timeout - 10)
        if res["retry_after"] <= budget:
            print(f"rate_limit：退避 {int(res['retry_after'])}s 到 reset 时刻，再自动试 1 次")
            time.sleep(res["retry_after"])
        else:
            res["next"] = "人工处理（reset 超出本次预算）"
            return _fail_report(res, "直连", None, False, args)

    # 通道 B：借现有代理 / 拉起 FlClash；起不来或没就绪就回落无代理直连（通道 C）。
    if proxy_alive():
        print("7890 已在监听，直接借现有代理重试（推完不动它）")
        borrowed = True
    else:
        started = start_flclash()
        if started is None:
            print(f"7890 不在监听，且 {FLCLASH} 不存在；改走无代理直连（不放弃）")
            return _final_direct(args)
        print(f"已拉起 FlClash（pid {started.pid}），等 7890 …")
        if not wait_proxy(args.timeout):
            stop_own(started)
            print(f"{args.timeout}s 内 7890 没就绪，已关闭本次拉起的进程树；改走无代理直连（不放弃）")
            return _final_direct(args)

    ok, out = run_push(use_proxy=True, timeout=args.push_timeout)
    print(_tail(out))
    res = classify_push(out, rc=0 if ok else 1)
    if ok or res["cls"] == Cls.NO_REMOTE_CHANGE:
        return _success_report(True, "经代理", args, started, borrowed, out)
    return _fail_report(res, "经代理", started, borrowed, args)


if __name__ == "__main__":
    raise SystemExit(main())
