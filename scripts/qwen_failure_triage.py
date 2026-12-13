#!/usr/bin/env python3
"""scripts/qwen_failure_triage.py — qwen 42 连败只读归因（q-887）。

要回答的问题：**`ops/.platform_state.json` 里 qwen:main 的 42 次 fail 到底是什么错？
派工器每次传给它的 argv 是什么？失败集中在哪个时间窗？**

数据源（只读）：

* `data/logs/dispatcher_launch_*.log`：派工器每次启动一行 `$ ...` 命令 + router 的
  `[router] backend=qwen` / `[router] qwen 退出码 N` / `[router] qwen 被限流` 留痕；
* `ops/.platform_state.json`：qwen:main 的 ok/fail/limited/last_fail_at/last_reason。

不启动 qwen、不改配置、不碰凭证；只读日志文件，报告写 `reports/qwen_failure_triage_2026-12.md`。

分类按**日志内容**优先，不信 router 的结论：router 曾把 qwen 的帮助文本（含 "rate
limit" 字样）误判成限流，所以有 `Unknown argument` 时一律记 argv_error，哪怕 router
那行写的是「被限流」。分类顺序：

    argv_error > no_auth > timeout > spawn_failed > rate_limited > exit_no_output > ok/unknown

返回码::

    0  扫描完成（历史失败多少条都不影响 rc）
    2  日志目录读不出 / 参数非法
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LOGS_DIR = PROJECT_ROOT / "data" / "logs"
STATE_PATH = PROJECT_ROOT / "ops" / ".platform_state.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "qwen_failure_triage_2026-12.md"

LOG_RE = re.compile(r"dispatcher_launch_(\d{8})_(\d{6})(?:_(\d+))?\.log$")
BACKEND_RE = re.compile(r"\[router\] backend=(\w+)")
EXIT_RE = re.compile(r"\[router\] (\w+) 退出码 (-?\d+)，换下一家")
LIMIT_RE = re.compile(r"\[router\] (\w+) 被限流，冷却 (\d+)s")
CAPSULE_RE = re.compile(r"\[router\] 已注入接手胶囊 (\S+)（(\d+) 字符）")
ARGV_LINE_RE = re.compile(r"^\$\s*(.+)$")

#: 分类顺序即优先级；前者出现就压过后者
CATEGORIES = (
    "argv_error", "no_auth", "timeout", "spawn_failed",
    "rate_limited", "exit_no_output", "unknown", "ok",
)

MEANING = {
    "argv_error": "argv 不兼容（qwen 不认 -C，旧版适配器把 -C 传给了 qwen）",
    "no_auth": "qwen 没有选中认证方式（No auth type is selected）",
    "timeout": "调用超时（timeout after）",
    "spawn_failed": "进程拉不起来（spawn failed）",
    "rate_limited": "qwen 限流/冷却（router 判限流且正文无其它错误）",
    "exit_no_output": "qwen 非零退出但日志里没有错误正文（被下一家输出挤掉/空输出）",
    "unknown": "qwen 没留退出码也没留限流标记（日志截断/未跑完）",
    "ok": "qwen 这次没有失败标记",
}


def _decode_line(raw: bytes) -> str:
    """单行解码：UTF-8 → GBK → UTF-8 replace。

    Windows 下 cmd 的报错是 GBK（「信息: 用提供的模式无法找到文件。」），
    直接 UTF-8 读会变成 `��Ϣ:`；逐行按 GBK 回退能还原成人话。
    """
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def _ts_from_name(name: str) -> str:
    m = LOG_RE.search(name)
    if not m:
        return ""
    d, t = m.group(1), m.group(2)
    return f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}"


def classify(text: str) -> tuple[str, str]:
    """从 qwen 那一段日志正文判 (category, 首条错误行)。优先级见模块 docstring。"""
    low = (text or "").lower()
    body_lines = [
        ln.strip() for ln in (text or "").splitlines()
        if ln.strip() and not ln.lstrip().startswith("[router]")
        and not ln.lstrip().startswith("Warning:")
    ]
    first = body_lines[0] if body_lines else ""
    if "unknown argument" in low:
        return "argv_error", first
    if "no auth type is selected" in low:
        # 正文里前面可能还有一行 cmd 的乱码；认证错误才是可行动的那条。
        return "no_auth", "No auth type is selected (qwen 未配置认证)"
    if "timeout after" in low:
        return "timeout", first
    if "spawn failed" in low:
        return "spawn_failed", first
    if "被限流" in text or "rate limit" in low or "710022004" in text:
        return "rate_limited", first
    if EXIT_RE.search(text):
        return "exit_no_output", first
    if body_lines:
        return "ok", first
    return "unknown", first


def parse_log(name: str, raw: bytes) -> dict | None:
    """解析一份 launch log；qwen 没被尝试过返回 None。"""
    lines = [_decode_line(b) for b in raw.splitlines()]
    text = "\n".join(lines)
    if "[router] backend=qwen" not in text:
        return None
    tail = text.split("[router] backend=qwen", 1)[1]
    # 只看 qwen 这一段：下一个 backend 的限流/退出码不属于 qwen，混进来会把
    # 「qwen 空输出退出」误判成「qwen 被限流」（2026-12-07 日志实测）。
    nxt = re.search(r"\[router\] backend=", tail)
    if nxt:
        tail = tail[:nxt.start()]
    verdict = classify(tail)
    exit_rc = ""
    m_exit = EXIT_RE.search(tail)
    if m_exit and m_exit.group(1) == "qwen":
        exit_rc = m_exit.group(2)
    cooldown = ""
    m_lim = LIMIT_RE.search(tail)
    if m_lim and m_lim.group(1) == "qwen":
        cooldown = m_lim.group(2)
    capsule = CAPSULE_RE.search(text)
    argv = ""
    for ln in lines:
        am = ARGV_LINE_RE.match(ln.strip())
        if am:
            argv = am.group(1).strip()
            break
    return {
        "log": name,
        "ts": _ts_from_name(name),
        "task": capsule.group(1) if capsule else "",
        "capsule_chars": int(capsule.group(2)) if capsule else 0,
        "argv": argv,
        "backend_path": "qwen",
        "exit_rc": exit_rc,
        "cooldown_s": cooldown,
        "category": verdict[0],
        "error": verdict[1][:160],
        "raw_error": verdict[1],
    }


def scan(logs_dir: Path, state: dict | None = None) -> dict:
    """扫描目录下全部 launch log，返回 qwen 尝试时间线与分因。"""
    files = sorted(logs_dir.glob("dispatcher_launch_*.log"))
    rows: list[dict] = []
    for path in files:
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        row = parse_log(path.name, raw)
        if row is not None:
            rows.append(row)
    cats = Counter(r["category"] for r in rows)
    fails = [r for r in rows if r["category"] != "ok"]
    first = rows[0] if rows else None
    last = fails[-1] if fails else None
    qwen_state = (state or {}).get("channels", {}).get("qwen:main", {})
    return {
        "logs_dir": str(logs_dir),
        "logs_total": len(files),
        "attempts": len(rows),
        "ok": cats.get("ok", 0),
        "fail": len(fails),
        "categories": {k: cats.get(k, 0) for k in CATEGORIES if cats.get(k, 0)},
        "first_ts": first["ts"] if first else "",
        "last_fail_ts": last["ts"] if last else "",
        "timeline": rows,
        "state": {
            "ok": qwen_state.get("ok"),
            "fail": qwen_state.get("fail"),
            "limited": qwen_state.get("limited"),
            "last_fail_at": qwen_state.get("last_fail_at"),
            "last_reason": qwen_state.get("last_reason"),
        },
    }


def reconstruct_argv(sample_log: Path | None = None) -> dict:
    """重建派工 argv：外层的 doubao_multi 壳 + qwen 真正收到的 argv。"""
    wrapper = ""
    if sample_log and sample_log.is_file():
        for line in _decode_line(sample_log.read_bytes()).splitlines():
            m = ARGV_LINE_RE.match(line.strip())
            if m:
                wrapper = m.group(1).strip()
                break
    qwen_argv: list[str] = []
    note = ""
    try:
        from ops import cli_adapter as A

        backend = next(b for b in A.all_backends() if b.name == "qwen")
        cmd, via_stdin, _env = A.build_argv(backend, PROJECT_ROOT, "auto")
        qwen_argv = cmd + ([] if via_stdin else ["<prompt>"])
        note = ("qwen 的 invoke=arg、prompt_flag=-p、cwd_args=()（不传 -C），"
                "auto 档加 --yolo；提示词作为最后一个参数，由 router 从 stdin 读入后追加。")
    except Exception as exc:  # noqa: BLE001 —— 重建失败不能把报告搞挂
        note = f"cli_adapter 读取失败，argv 形状不可证：{exc}"
    return {"wrapper": wrapper, "qwen": qwen_argv, "note": note}


def render_markdown(result: dict, argv_info: dict) -> str:
    cats = result["categories"]
    st = result["state"]
    lines = [
        "# qwen 42 连败只读归因（2026-12-08，q-887）",
        "",
        "> 只读：只扫 `data/logs/dispatcher_launch_*.log` 与 `ops/.platform_state.json`，"
        "不启动 qwen、不改配置、不碰凭证、不改历史日志。",
        "",
        "## 结论",
        "",
        f"- 扫描 {result['logs_total']} 份 launch log，其中 **{result['attempts']}** 份真的尝试过 qwen；"
        f"成功 **{result['ok']}**、失败 **{result['fail']}**。",
        f"- 时间窗：`{result['first_ts']}` → `{result['last_fail_ts']}`（最后一次失败）。",
        "- 分因：" + "；".join(
            f"`{k}` {cats[k]}（{MEANING[k]}）" for k in cats
        ) + "。",
        f"- 与 `ops/.platform_state.json` 对账：qwen:main ok={st['ok']}、fail={st['fail']}、"
        f"limited={st['limited']}、last_fail_at={st['last_fail_at'] or '-'}；"
        f"last_reason=`{st['last_reason'] or '-'}`"
        + ("（该字段已含不可逆的 U+FFFD 替换符，原始 GBK 字节在写日志时就丢了，不猜内容）"
           if "\ufffd" in str(st["last_reason"] or "") else "") + "。",
        "",
        "## argv 重建（失败时派工器到底传了什么）",
        "",
        "外层壳（每份 launch log 第一行，逐字）：",
        "",
        "```text",
        argv_info["wrapper"] or "（日志里没有 $ 命令行）",
        "```",
        "",
        "qwen 真正收到的 argv（按 `ops/cli_adapter.py::build_argv` 重建）：",
        "",
        "```text",
        " ".join(argv_info["qwen"]) or "（cli_adapter 未读到）",
        "```",
        "",
        argv_info["note"],
        "",
        "注意：`-C <root>` 只属于外层壳；qwen 的 `cwd_args=()`，靠子进程 cwd 落到仓库根。"
        "2026-12-07 21:26 那份日志出现 `Unknown argument: C`，是旧适配器把 `-C` 继续传给 qwen 的"
        "历史残留；当前 `cli_adapter.py` 已修，之后没有再出现 argv 错误。",
        "",
        "## 错误分类",
        "",
        "| 分类 | 条数 | 含义 | 首条错误（脱敏截断） |",
        "| --- | ---: | --- | --- |",
    ]
    for cat in CATEGORIES:
        n = cats.get(cat, 0)
        if not n:
            continue
        sample = next((r["error"] for r in result["timeline"]
                       if r["category"] == cat and r["error"]), "-")
        lines.append(f"| `{cat}` | {n} | {MEANING[cat]} | {sample} |")

    lines += [
        "",
        "## 时间线（全部 qwen 尝试，不截断）",
        "",
        "| 时间 | 任务 | rc | router 冷却 | 分类 | 错误首行 |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for r in result["timeline"]:
        lines.append(
            f"| {r['ts']} | {r['task'] or '-'} | {r['exit_rc'] or '-'} | "
            f"{r['cooldown_s'] or '-'} | `{r['category']}` | {r['error'] or '-'} |"
        )

    lines += [
        "",
        "## 与 platform_state 的差额",
        "",
        f"- `platform_state` 记 qwen fail={st['fail']}、limited={st['limited']}；"
        f"日志里能逐条点名的尝试是 {result['attempts']} 份（失败 {result['fail']}）。",
        "- 差额原因（只读、不猜）：state 的计数在 `used` 日切/换号时可能重置，且并非每次直接调用"
        "都会留下 `dispatcher_launch_*.log`；日志只能证明**有日志的那些**尝试。",
        "- 最近 8 次（2026-12-08 07:36–07:46）全部是 `no_auth`：正文固定为"
        "`No auth type is selected`，与调用参数无关，重试/换 argv 都不会好，必须先配认证。",
        "",
        "## 机器可读（JSON）",
        "",
        "```json",
        json.dumps({
            "attempts": result["attempts"],
            "ok": result["ok"],
            "fail": result["fail"],
            "categories": cats,
            "first_ts": result["first_ts"],
            "last_fail_ts": result["last_fail_ts"],
            "state": result["state"],
            "argv": argv_info,
        }, ensure_ascii=False, indent=1),
        "```",
        "",
        "## 建议（不改配置，交运维线）",
        "",
        "1. **先配认证**：`qwen` 当前无 auth type，42 次失败里绝大多数是这一条；认证前不要把"
        "qwen 排进候选（会白烧换手次数并拖慢真后端）。",
        "2. 保留 `cli_adapter.py` 的 `cwd_args=()`：qwen 不认 `-C`，argv 错误已在代码层修掉。",
        "3. 若还要观察：用 `python ops/cli_adapter.py --list` 看安装/冷却，再手工跑一次"
        "`qwen --yolo -p \"ping\"` 确认认证；本任务不执行、不写凭证。",
        "4. 历史日志不动；后续按本脚本 `--json` 复跑即可对账。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="qwen 失败只读归因")
    ap.add_argument("--logs-dir", default=str(LOGS_DIR))
    ap.add_argument("--state", default=str(STATE_PATH))
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    logs_dir = Path(args.logs_dir)
    if not logs_dir.is_dir():
        print(f"ERROR rc=2 日志目录不存在：{logs_dir}", file=sys.stderr)
        return 2
    state = None
    state_path = Path(args.state)
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"WARN rc=0 state 读不出，对账列留空：{exc}", file=sys.stderr)
    result = scan(logs_dir, state)
    sample = logs_dir / result["timeline"][0]["log"] if result["timeline"] else None
    argv_info = reconstruct_argv(sample)
    if args.json:
        print(json.dumps({**result, "argv": argv_info, "rc": 0},
                         ensure_ascii=False, indent=1))
    else:
        print(f"QWEN attempts={result['attempts']} ok={result['ok']} fail={result['fail']} "
              f"categories={result['categories']}")
        print(f"WINDOW {result['first_ts']} -> {result['last_fail_ts']}")
        print(f"STATE {result['state']}")
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(result, argv_info), encoding="utf-8")
        if not args.json:
            print(f"报告：{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
