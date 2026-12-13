"""ops/push_env_probe.py — 「git 走 127.0.0.1 代理」的来源定位（只读，q-591）

现象：这台机器上任何 `git` 网络命令（push / ls-remote / fetch）都强制经过
`127.0.0.1:7890`，FlClash 没开时报
`Failed to connect to github.com:443 over proxy 127.0.0.1`；而 `ops/push_guard.py`
的推送却一直是「直连推送成功」，从不需要代理。

三个候选来源，本脚本一次性全查清（不写任何配置、不改任何环境变量、不碰网络）：

1. **环境变量**：进程内 `http_proxy/https_proxy/all_proxy` + 注册表里持久化的
   `HKCU\\Environment` / `HKLM\\...\\Session Manager\\Environment`（登录后注入所有进程的源头）；
2. **git config**：`git config --list --show-origin` 里的 `http.proxy` 与
   `http.<url>.proxy`（URL 级最长匹配，覆盖 `http.proxy`）；
3. **WinINET 系统代理**：`HKCU/HKLM\\...\\Internet Settings` 的
   `ProxyEnable / ProxyServer / ProxyOverride / AutoConfigURL`（设置里的「系统代理」）。

归因规则（就是 git / requests 的真实读取行为，不是猜）：
- git（libcurl）读 **git config + 环境变量**，**不读 WinINET**；
  `http.<url>.proxy=` 空值等于显式禁用代理。
- `scripts/push_via_api.py` 用 `requests.Session()`（trust_env 默认开）打
  `api.github.com`，**只读环境变量**，**不读 git config**——所以 gitconfig 里那条
  7890 完全影响不到推送；`push_guard` 的 direct 模式只继承父进程环境，而父环境里
  （实测）一个 proxy 变量都没有，于是天然直连。

`--net` 追加只读实测（只有 `git ls-remote`，**没有任何 push / 写远端的命令**）：
默认配置 vs `-c http.<url>.proxy=` 清空的对照，用一条命令把「来源就是它」坐实。

用法：
    python ops/push_env_probe.py             # 只读采集 + 归因（不触网）
    python ops/push_env_probe.py --net       # 追加 ls-remote 对照实验（只读远端）
    python ops/push_env_probe.py --json      # 机器可读
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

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

# 会覆盖 git / requests 的代理变量（大小写都认：curl 与 requests 都做大小写兼容）
PROXY_ENV_KEYS = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
TRUSTED_ENV_KEYS = ("http_proxy", "https_proxy", "all_proxy")

HKCU_ENV = r"HKCU\Environment"
HKLM_ENV = r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
HKCU_WININET = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings"
HKLM_WININET = r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Internet Settings"

DEFAULT_HOST = "github.com"


# ------------------------------------------------------------------ 工具函数

def mask(value: str) -> str:
    """把 URL 里的 user:pass 抹掉再展示；没凭据就原样返回。"""
    if not value:
        return value
    return re.sub(r"(https?://)([^/@:]+):([^/@]+)@", r"\1***:***@", value)


def _scope_of(origin: str) -> str:
    """`file:C:/Users/x/.gitconfig` → global；`--system`/`--local` 按 git 自己的说法。"""
    low = (origin or "").lower()
    if low.startswith("file:"):
        path = low[5:]
        if re.search(r"[\\/]\.gitconfig$", path):
            return "global"
        if re.search(r"[\\/]windows[\\/]system32[\\/].*gitconfig", path) or "/etc/gitconfig" in path:
            return "system"
        return "repo-local"
    if low.startswith("command:"):
        return "command-line"
    return low or "unknown"


# ------------------------------------------------------------------ 三处采集

def parse_env_proxies(mapping: dict) -> dict:
    """从环境映射里挑出代理变量（键统一小写）；值为空串的也记下来但不计入生效。"""
    out: dict[str, str] = {}
    for key, value in (mapping or {}).items():
        low = str(key).lower()
        if low in PROXY_ENV_KEYS:
            out[low] = mask(str(value or ""))
    return out


_REG_LINE = re.compile(r"^\s{4}(\w+)\s+(REG_[A-Z_]+)\s+(.*)$")


def parse_reg_env(text: str) -> dict[str, str]:
    """解析 `reg query <Environment>` 输出；只取代理相关键。"""
    found: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = _REG_LINE.match(line)
        if not m:
            continue
        if m.group(1).lower() in PROXY_ENV_KEYS:
            found[m.group(1).lower()] = mask(m.group(3).strip())
    return found


def parse_git_config(text: str) -> list[dict]:
    """解析 `git config --list --show-origin` 输出里所有 proxy 键。

    行形如 `file:C:/Users/me/.gitconfig\thttp.https://github.com.proxy=http://127.0.0.1:7890`
    （`--show-scope` 时前面多一列 scope，两种都认）。返回
    `[{key, value, scope, origin, url}]`；`url` 是 URL 级代理对应的主机，`http.proxy` 为空。
    """
    entries: list[dict] = []
    for raw in (text or "").splitlines():
        tokens = [t for t in raw.split("\t") if t.strip()]
        if not tokens:
            continue
        # 找含 "=" 的那一段就是 key=value；它前一段是 origin，再前面可能是 scope 列。
        kv_idx = next((i for i, t in enumerate(tokens) if "=" in t), None)
        if kv_idx is None:
            continue
        kv = "=".join(tokens[kv_idx:])
        key, _, value = kv.partition("=")
        key, value = key.strip(), value.strip()
        if key != "http.proxy" and not re.fullmatch(r"http\.(?:.+\.)?proxy", key):
            continue
        origin = tokens[kv_idx - 1].strip() if kv_idx > 0 else ""
        scope = tokens[0] if tokens[0] in ("local", "global", "system", "command", "worktree") \
            and kv_idx >= 2 else _scope_of(origin)
        url = ""
        # URL 级键形如 `http.https://github.com.proxy`：中间那段自带点（github.com），
        # 只能用贪婪 `.*` 抓，再剥掉协议前缀，别用 `[^.]*`（会把 github.com 截断）。
        m = re.fullmatch(r"http\.((?:https?://)?[^.]+(?:\.[^.]+)+)\.proxy", key)
        if m:
            url = re.sub(r"^(https?://)", "", m.group(1))
        entries.append({"key": key, "value": mask(value), "scope": scope,
                        "origin": origin, "url": url.lower()})
    return entries


def git_proxy_for_host(entries: list[dict], host: str = DEFAULT_HOST) -> dict | None:
    """按 git 的 URL 匹配规则给 host 挑生效的那条：URL 级优先，其次全局 http.proxy。

    同一优先级里取路径最长者（git 的口径）；命中空值也返回——空值 = 显式禁用代理。
    """
    host = (host or "").lower()
    url_scoped = [e for e in entries if e.get("url") and host in e["url"]]
    if url_scoped:
        return max(url_scoped, key=lambda e: len(e["url"]))
    glob = [e for e in entries if e["key"] == "http.proxy"]
    return glob[-1] if glob else None


_DATA = re.compile(r"^\s{4}(ProxyEnable|ProxyServer|ProxyOverride|AutoConfigURL)\s+(REG_[A-Z_]+)\s+(.*)$")


def parse_wininet(text: str) -> dict:
    """解析 `reg query` 的 Internet Settings 输出；ProxyEnable 归成 0/1 整数。"""
    out: dict[str, object] = {}
    for line in (text or "").splitlines():
        m = _DATA.match(line)
        if not m:
            continue
        name, raw = m.group(1), m.group(3).strip()
        if name == "ProxyEnable":
            try:
                out[name] = int(raw, 16) if raw.lower().startswith("0x") else int(raw)
            except ValueError:
                out[name] = raw
        else:
            out[name] = mask(raw)
    return out


def _reg_query(key: str) -> str:
    """只读 `reg query`；非 Windows / 无 reg 一律空串（不影响归因，只少一条证据）。"""
    try:
        proc = _proc().run(["reg", "query", key], capture_output=True, text=True, timeout=10,
                            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout if getattr(proc, "returncode", 1) == 0 else ""


def _git_config_text() -> str:
    try:
        proc = _proc().run(["git", "config", "--list", "--show-origin"],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=20,
                            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return proc.stdout or ""


# ------------------------------------------------------------------ 归因

def attribute(git_entries: list[dict], env_proxies: dict, wininet: dict,
              host: str = DEFAULT_HOST) -> dict:
    """把三处证据收敛成一个结论：谁让 git 走代理、谁不影响。

    字段：
      - primary：`gitconfig:<key>` / `env:<KEY>` / `wininet` / `none`
      - git_channel：`proxy:<value>` / `direct`
      - python_channel：requests 会怎么走（`env-proxy:<value>` / `direct`）
      - wininet_enabled：系统代理开关是否打开（打开也影响不到 git / requests）
    """
    hit = git_proxy_for_host(git_entries, host)
    trusted_env = {k: v for k, v in (env_proxies or {}).items() if k in TRUSTED_ENV_KEYS and v}
    win_on = wininet.get("ProxyEnable") in (1, "1", "0x1")

    git_uses = "direct"
    primary = "none"
    if hit is not None:
        primary = f"gitconfig:{hit['key']}"
        git_uses = f"proxy:{hit['value']}" if hit["value"] else "direct"
    elif trusted_env:
        key = sorted(trusted_env)[0]
        primary = f"env:{key.upper()}"
        git_uses = f"proxy:{trusted_env[key]}"
    elif win_on:
        # WinINET 只有 WinHTTP/浏览器类客户端读；git 的 curl 与 requests 都不读。
        primary = "wininet"

    python_uses = "direct"
    if trusted_env:
        key = sorted(trusted_env)[0]
        python_uses = f"env-proxy:{trusted_env[key]}"

    return {"host": host, "primary": primary, "git_channel": git_uses,
            "python_channel": python_uses, "wininet_enabled": bool(win_on),
            "git_entry": hit, "env": dict(env_proxies or {}),
            "wininet": dict(wininet or {})}


# ------------------------------------------------------------------ 只读对照实验

def net_probe_commands() -> list[list[str]]:
    """对照实验的命令清单——**只有读命令**，没有任何 push / 写远端 / 改配置。

    第一条用默认配置，第二条用 `-c http.<host>.proxy=` 把 URL 级代理显式清空
    （一次性命令行覆盖，不写任何配置文件）。
    """
    host = DEFAULT_HOST
    return [
        ["git", "ls-remote", "--heads", "origin"],
        ["git", "-c", f"http.https://{host}.proxy=", "ls-remote", "--heads", "origin"],
    ]


def run_net_probe(timeout: int = 25) -> dict:
    """跑两条只读命令，返回各自 (ok, 首行/错误首行)；超时只记 timeout，不猜结果。"""
    results: list[dict] = []
    for cmd in net_probe_commands():
        label = "proxy-cleared" if "-c" in cmd else "default"
        try:
            proc = _proc().run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                               timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            results.append({"case": label, "status": "timeout", "detail": f"{timeout}s 无返回"})
            continue
        except OSError as exc:
            results.append({"case": label, "status": "error",
                            "detail": f"{type(exc).__name__}: {exc}"})
            continue
        ok = getattr(proc, "returncode", 1) == 0
        blob = ((proc.stdout or "") + (proc.stderr or "")).strip()
        first = blob.splitlines()[0][:160] if blob else ""
        results.append({"case": label, "status": "ok" if ok else "fail", "detail": first})
    return {"cases": results}


def journal_direct_count(path: Path | None = None) -> dict:
    """数 journal 里「直连推送成功」的条数（只读证据：push_guard 一直在直连）。

    只认带「成功」二字的记录：`直连推送未验证` 是另一回事，不能拿来证明通道畅通。
    """
    path = path or JOURNAL
    total = 0
    attempts = 0
    last = ""
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"action": "push"' not in line or "直连推送" not in line:
                continue
            attempts += 1
            if "直连推送成功" not in line:
                continue
            total += 1
            last = line
    except OSError:
        return {"count": 0, "attempts": 0, "last": "", "found": False}
    if last:
        try:
            last = json.loads(last).get("detail", "")[:120]
        except ValueError:
            last = last[:120]
    return {"count": total, "attempts": attempts, "last": last, "found": bool(total)}


# ------------------------------------------------------------------ 汇总与渲染

def collect(with_net: bool = False) -> dict:
    """一次只读采集：三处来源 + 归因 + （可选）对照实验。"""
    env_now = parse_env_proxies(dict(os.environ))
    env_persist = parse_reg_env(_reg_query(HKCU_ENV))
    env_machine = parse_reg_env(_reg_query(HKLM_ENV))
    entries = parse_git_config(_git_config_text())
    win_hkcu = parse_wininet(_reg_query(HKCU_WININET))
    win_hklm = parse_wininet(_reg_query(HKLM_WININET))
    merged_env = {**env_machine, **env_persist, **env_now}
    verdict = attribute(entries, merged_env, win_hkcu)
    report = {
        "env": {"process": env_now, "persist_hkcu": env_persist,
                "persist_hklm": env_machine},
        "git": {"entries": entries, "effective": git_proxy_for_host(entries)},
        "wininet": {"hkcu": win_hkcu, "hklm": win_hklm},
        "verdict": verdict,
        "journal": journal_direct_count(),
    }
    if with_net:
        report["net"] = run_net_probe()
    return report


def render(report: dict) -> str:
    v = report["verdict"]
    env = report["env"]
    lines = ["# 「git 必走 127.0.0.1 代理」来源定位（只读）", ""]
    lines.append("## 一、三处候选来源")
    proc = env["process"]
    lines.append(f"- 环境变量（当前进程）：{json.dumps(proc, ensure_ascii=False) if proc else '无任何 proxy 变量'}")
    persist = {**env["persist_hklm"], **env["persist_hkcu"]}
    lines.append(f"- 环境变量（注册表持久化 HKCU/HKLM）：{json.dumps(persist, ensure_ascii=False) if persist else '无'}")
    ents = report["git"]["entries"]
    if ents:
        for e in ents:
            lines.append(f"- git config：[{e['scope']}] `{e['key']}` = `{e['value']}`（{e['origin']}）")
    else:
        lines.append("- git config：无 proxy 项")
    w = report["wininet"]["hkcu"]
    lines.append(f"- WinINET(HKCU)：ProxyEnable={w.get('ProxyEnable', '?')} "
                 f"ProxyServer={w.get('ProxyServer', '-')} "
                 f"AutoConfigURL={w.get('AutoConfigURL', '-') or '-'}")
    wl = report["wininet"]["hklm"]
    lines.append(f"- WinINET(HKLM)：ProxyEnable={wl.get('ProxyEnable', '-')} "
                 f"ProxyServer={wl.get('ProxyServer', '-')}")
    lines += ["", "## 二、归因结论", "",
              f"- 主责来源：**{v['primary']}**",
              f"- git 通道：**{v['git_channel']}**",
              f"- Python(requests) 通道：**{v['python_channel']}**",
              f"- WinINET 系统代理开关：{'开' if v['wininet_enabled'] else '关'}"
              f"（{'开也只影响浏览器类客户端，git/requests 都不读' if v['wininet_enabled'] else '本来就是关的，纯属陪跑'}）"]
    if report.get("net"):
        lines += ["", "## 三、只读对照实验（git ls-remote，无任何推送）"]
        for case in report["net"]["cases"]:
            lines.append(f"- {case['case']}：{case['status']}｜{case['detail']}")
    j = report["journal"]
    lines += ["", "## 四、push_guard 为何能直连",
              "- 推送走 `scripts/push_via_api.py`（requests → api.github.com），"
              "requests 只认环境变量、不读 git config；direct 模式继承的父环境里没有代理变量。",
              f"- journal 证据：`直连推送成功` {j['count']} 条 / 直连推送合计 {j['attempts']} 条；"
              f"最近一条：{j['last'] or '（无）'}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None, collector=None) -> int:
    ap = argparse.ArgumentParser(description="定位 git 走 127.0.0.1 代理的来源（只读）")
    ap.add_argument("--net", action="store_true",
                    help="追加只读对照实验（git ls-remote 两次；不含任何推送命令）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = ap.parse_args(argv)
    report = (collector or collect)(with_net=args.net)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
