#!/usr/bin/env python3
"""ops/platform_hub.py — 跨平台智能协同：把「平台 × 账号」当成可调度的通道矩阵。

## 为什么不是再加一张优先级列表

`cli_adapter` 解决的是「这家 CLI 怎么起一个无头会话」，它给的是一张**固定顺序**的名单：
doubao → codebuddy → … → dsh。固定顺序在两种情况下会犯傻：

1. 头号选手被限流，第二家其实也不可用（没装 / 没登录），第三家才是能用的 ——
   固定顺序要白撞两次才知道，每次都是一次真实唤起成本。
2. 同一平台换账号（用户 2026-12-07 换豆包号）之后，"doubao 能用吗"这个问题的答案
   取决于**哪个账号在跑**，而不是平台本身。名单里没有账号这一维。

所以这里把调度单位从「平台」下沉到「通道」= 平台 + 账号 + 设备，并给每条通道算分：

    score = 近期成功率 × (1 − 0.7×当日额度占用率) ÷ 成本系数 × 新鲜度

- **能力匹配**是硬门槛：任务要写文件，只读通道直接出局；
- **健康**是硬门槛：冷却中 / 认证失效 / 当日额度用尽，一律降到最后（全挂了才允许兜底试）；
- **成本**做软约束：能干的里面优先便宜的（doubao 便宜于 dsh 的按量计费）；
- **负载均衡**避免一条通道被当日额度打满，其余通道闲死。

## 与 cli_adapter 的分工

- `cli_adapter`：单家的调用处方（argv 形状、探测、冷却）。
- `platform_hub`：跨家的**选择与记账**（谁先上、上了算谁的、额度还剩多少、账号是谁）。
- `cli_router`：执行换手，两边都读：顺序问 hub，失败冷却回写 adapter。

状态落 `ops/.platform_state.json`（本机运行账，不入库）；配置落 `ops/platforms.json`
（入库，不含任何密钥）。密钥仍然只在环境变量里（如 `DEEPSEEK_API_KEY`）。

## 账号切换（doubao 换号）

doubao CLI 2.39.2 没有多 profile：同一时刻只有一个登录态，换号只能 logout → login。
所以这里的"多账号"是**记账口径**而不是并发口径：

    python ops/platform_hub.py account begin doubao:backup   # 登出旧号、发起扫码、抓二维码
    python ops/platform_hub.py account confirm doubao:backup # 验证登录态，通过后标记为活跃

`begin` 会把二维码复制到 `data/logs/doubao_login_qr.png` 并打印路径，人扫完再 confirm。
未确认前不改活跃标记 —— 否则账面上"换好了"，实际还是旧号在跑。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
CONFIG = Path(os.environ.get("ASTOCK_PLATFORMS") or (ROOT / "ops" / "platforms.json"))
STATE = Path(os.environ.get("ASTOCK_PLATFORM_STATE") or (ROOT / "ops" / ".platform_state.json"))
QR_OUT = ROOT / "data" / "logs" / "doubao_login_qr.png"
LOG = ROOT / "data" / "logs" / "platform_hub.log"

# 能级：任务声明需要什么，通道必须都有
CAPS = ("write", "shell", "long", "browser")

DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "global": {"daily_cap": 1500, "note": "全通道合计的软上限，超了只告警不停派"},
    "channels": [
        {"id": "doubao:main", "platform": "doubao", "account": "main", "device": "local",
         "caps": ["write", "shell", "long"], "cost": 1.0, "daily_cap": 500,
         "enabled": True, "priority": 10, "confidence": "verified",
         "note": "主号，订阅额度内最便宜"},
        {"id": "doubao:backup", "platform": "doubao", "account": "backup", "device": "local",
         "caps": ["write", "shell", "long"], "cost": 1.0, "daily_cap": 500,
         "enabled": False, "priority": 11, "confidence": "verified",
         "note": "换号后启用；同一时刻只有一个是活跃登录态"},
        {"id": "dsh:main", "platform": "dsh", "account": "main", "device": "local",
         "caps": ["write", "shell", "long"], "cost": 1.3, "daily_cap": 400,
         "enabled": True, "priority": 20, "confidence": "verified",
         "note": "DeepSeek 按量计费，作二线"},
        {"id": "qwen:main", "platform": "qwen", "account": "main", "device": "local",
         "caps": ["write"], "cost": 1.0, "daily_cap": 300,
         "enabled": True, "priority": 30, "confidence": "guess",
         "note": "阿里免费额度；实测 argv 不认 -C、且撞过 429，降为末位考察"},
        {"id": "codebuddy:main", "platform": "codebuddy", "account": "main", "device": "local",
         "caps": ["write", "shell"], "cost": 0.9, "daily_cap": 300,
         "enabled": False, "priority": 40, "confidence": "doc", "note": "腾讯，未安装"},
    ],
}


# ---------------------------------------------------------------- 基本读写

def _now() -> datetime:
    return datetime.now()


def _iso(dt: datetime | None = None) -> str:
    return (dt or _now()).isoformat(timespec="seconds")


def _parse(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def load_config(path: Path | None = None) -> dict:
    p = Path(path or CONFIG)
    if not p.exists():
        return json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return json.loads(json.dumps(DEFAULT_CONFIG))
    data.setdefault("version", 1)
    data.setdefault("global", {})
    data.setdefault("channels", [])
    return data


def save_config(cfg: dict, path: Path | None = None) -> None:
    p = Path(path or CONFIG)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def load_state(path: Path | None = None) -> dict:
    p = Path(path or STATE)
    if not p.exists():
        return {"channels": {}, "switches": [], "day": ""}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"channels": {}, "switches": [], "day": ""}
    data.setdefault("channels", {})
    data.setdefault("switches", [])
    return data


def save_state(state: dict, path: Path | None = None) -> None:
    p = Path(path or STATE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def _blank_channel() -> dict:
    return {
        "ok": 0, "fail": 0, "limited": 0, "timeout": 0, "auth_bad": 0,
        "lat_sum_s": 0.0, "lat_n": 0,
        "last_ok_at": "", "last_fail_at": "", "last_reason": "",
        "cooldown_until": "",
        "used": {},
    }


def channel_state(state: dict, cid: str) -> dict:
    chans = state.setdefault("channels", {})
    if cid not in chans:
        chans[cid] = _blank_channel()
    else:
        base = _blank_channel()
        base.update(chans[cid])
        base["used"] = dict(base.get("used") or {})
        chans[cid] = base
    return chans[cid]


# ---------------------------------------------------------------- 记账

def _bump_used(ch: dict, day: str, delta: int = 1) -> None:
    used = ch.setdefault("used", {})
    used[day] = max(0, int(used.get(day, 0)) + delta)
    # 只留最近 14 天，别让状态文件无限长
    for k in sorted(used)[:-14]:
        used.pop(k, None)


def record(cid: str, outcome: str, latency_s: float | None = None,
           reason: str = "", *, state_path: Path | None = None,
           cooldown_s: int | None = None) -> dict:
    """记一次结果。outcome ∈ ok / fail / limited / timeout / auth。

    `limited` 与 `fail` 分开记：限流是"这家暂时别用"，普通失败是"这家可能坏了"，
    两者的恢复策略不同（限流按时间自愈，坏掉要人修）。
    """
    st = load_state(state_path)
    ch = channel_state(st, cid)
    day = _now().date().isoformat()
    now = _now()
    outcome = (outcome or "fail").lower()
    if outcome == "ok":
        ch["ok"] = int(ch["ok"]) + 1
        ch["last_ok_at"] = _iso(now)
        ch["cooldown_until"] = ""
    else:
        key = {"limited": "limited", "timeout": "timeout", "auth": "auth_bad"}.get(outcome, "fail")
        ch[key] = int(ch[key]) + 1
        ch["last_fail_at"] = _iso(now)
        ch["last_reason"] = (reason or outcome)[:160]
        if cooldown_s is None:
            cooldown_s = 300 if outcome == "limited" else (600 if outcome == "auth" else 60)
        if cooldown_s > 0:
            ch["cooldown_until"] = _iso(now + timedelta(seconds=int(cooldown_s)))
    if latency_s is not None and latency_s >= 0:
        ch["lat_sum_s"] = float(ch["lat_sum_s"]) + float(latency_s)
        ch["lat_n"] = int(ch["lat_n"]) + 1
    _bump_used(ch, day)   # 额度按通道记账：写到顶层就成了"全局已用"，单通道永远不封顶
    st["day"] = day
    save_state(st, state_path)
    _log(f"record {cid} {outcome} lat={latency_s} reason={reason[:80]}")
    return ch


def enabled_platforms(state_path: Path | None = None,
                      config_path: Path | None = None) -> set[str]:
    """配置里至少有一条「启用且未暂停」通道的平台名。

    给路由壳用：只把 hub 当"排序建议"不够——停用/暂停某家之后，注册表里它还
    在，壳会把它当"hub 不认识的补充后端"重新排进候选，停用等于没停。
    暂停（paused）与停用（enabled=False）语义不同：前者是"先别让它接活"，
    配置留着、随时 --resume 回来；两者在这里都算"不能派"。
    """
    cfg = load_config(config_path)
    return {str(c.get("platform") or c.get("id", "").split(":")[0])
            for c in (cfg.get("channels") or [])
            if c.get("enabled") and not c.get("paused")}


def known_platforms(config_path: Path | None = None) -> set[str]:
    cfg = load_config(config_path)
    return {str(c.get("platform") or c.get("id", "").split(":")[0])
            for c in (cfg.get("channels") or [])}


def reset_channel(cid: str, *, state_path: Path | None = None) -> dict:
    """清掉一张通道的运行时账（冷却 / 今日用量 / 成功失败计数），返回清之前的快照。

    什么时候用：换账号、换设备。旧号的 429 冷却和"今日已用 16/500"属于**上一张
    账号**的额度事实；新号登录后如果继续吃旧冷却，路由会把它排在后面白白闲置
    （2026-12-07 实测旧号冷却 1.8 小时，而新号额度是满的）。
    快照进 switches 留档，审计时还能看到换号前那本账。
    """
    st = load_state(state_path)
    ch = channel_state(st, cid)
    snap = {k: ch.get(k) for k in ("ok", "fail", "limited", "timeout", "auth_bad",
                                   "last_reason", "cooldown_until")}
    snap["used_today"] = int((ch.get("used") or {}).get(_now().date().isoformat(), 0))
    snap["at"] = _iso()
    blank = _blank_channel()
    blank["reset_at"] = _iso()
    st.setdefault("channels", {})[cid] = blank
    save_state(st, state_path)
    _log(f"reset {cid} before={snap}")
    return snap


def used_today(cid: str, state: dict | None = None) -> int:
    st = state or load_state()
    ch = (st.get("channels") or {}).get(cid) or {}
    return int((ch.get("used") or {}).get(_now().date().isoformat(), 0))


def cooldown_left(cid: str, state: dict | None = None) -> int:
    st = state or load_state()
    ch = (st.get("channels") or {}).get(cid) or {}
    until = _parse(ch.get("cooldown_until"))
    if not until:
        return 0
    return max(0, int((until - _now()).total_seconds()))


def avg_latency(cid: str, state: dict | None = None) -> float | None:
    st = state or load_state()
    ch = (st.get("channels") or {}).get(cid) or {}
    n = int(ch.get("lat_n") or 0)
    if not n:
        return None
    return float(ch.get("lat_sum_s") or 0) / n


# ---------------------------------------------------------------- 选路

@dataclass
class Candidate:
    channel: dict
    score: float
    blocked: str = ""      # 非空表示被硬门槛挡住，只作兜底
    detail: str = ""

    @property
    def id(self) -> str:
        return str(self.channel.get("id") or "")


def _success_rate(ch: dict) -> float:
    ok = int(ch.get("ok") or 0)
    bad = int(ch.get("fail") or 0) + int(ch.get("timeout") or 0)
    return (ok + 1.0) / (ok + bad + 1.0)


def _installed(platform: str) -> bool:
    try:
        from ops import cli_adapter as A
    except ImportError:
        try:
            sys.path.insert(0, str(ROOT / "ops"))
            import cli_adapter as A  # type: ignore
        except ImportError:
            return True  # 没有适配层就不拿安装状态卡人
    b = A._by_name(platform)
    return bool(b and b.installed())


def channel_view(ch: dict, state: dict, need: Iterable[str] = ("write",),
                 *, check_install: bool = True) -> tuple[str, int]:
    """一条通道当前的硬门槛状态与今日已用。返回 (blocked, used)，blocked 空串表示可用。"""
    cid = str(ch.get("id") or "")
    st = (state.get("channels") or {}).get(cid) or {}
    caps = {str(c) for c in (ch.get("caps") or [])}
    need_set = {str(n) for n in need}
    blocked = ""
    if not ch.get("enabled", True):
        blocked = "未启用"
    elif ch.get("paused"):
        blocked = "已暂停"
    elif need_set - caps:
        blocked = "能力不足(" + ",".join(sorted(need_set - caps)) + ")"
    elif cooldown_left(cid, state) > 0:
        blocked = f"冷却 {cooldown_left(cid, state)}s"
    elif check_install and not _installed(str(ch.get("platform") or "")):
        blocked = "未安装"
    day = _now().date().isoformat()
    used = int(((st.get("used") or {}).get(day)) or 0)
    cap = int(ch.get("daily_cap") or 0)
    if not blocked and cap and used >= cap:
        blocked = f"今日额度用尽 {used}/{cap}"
    return blocked, used


def evaluate(cfg: dict, state: dict, need: Iterable[str] = ("write",),
             *, check_install: bool = True) -> list[Candidate]:
    need_set = {str(n) for n in need}
    out: list[Candidate] = []
    for ch in cfg.get("channels") or []:
        cid = str(ch.get("id") or "")
        if not cid:
            continue
        st = (state.get("channels") or {}).get(cid) or {}
        blocked, used = channel_view(ch, state, need_set, check_install=check_install)

        sr = _success_rate(st)
        load = min(1.0, (used / int(ch.get("daily_cap") or 0))
                   if int(ch.get("daily_cap") or 0) else 0.0)
        cost = max(0.2, float(ch.get("cost") or 1.0))
        # 置信度：实跑验证过的后端先上；doc/guess 的免费额度家先当"备胎"，
        # 等真跑出成功记录、sr 涨上来再自然超车（冷启动不做假自信）。
        # 平方是为了压过"便宜"带来的加成：没验过的再便宜也不许抢头条。
        conf = {"verified": 1.0, "doc": 0.9, "guess": 0.75}.get(
            str(ch.get("confidence") or "doc"), 0.9)
        # 优先级衰减：同分时让主号先上，避免"便宜但没验过"的免费家抢头条
        prio = int(ch.get("priority") or 99)
        prio_w = 1.0 / (1.0 + 0.015 * max(0, prio - 10))
        last_ok = _parse(st.get("last_ok_at"))
        fresh = 1.0
        if last_ok and _now() - last_ok > timedelta(hours=6):
            fresh = 0.9
        score = 100.0 * sr * (conf ** 2) * (1.0 - 0.7 * load) / cost * fresh * prio_w
        if blocked:
            score = -1.0
        detail = f"sr={sr:.2f} conf={conf:.2f} load={load:.0%} cost={cost:.1f}"
        out.append(Candidate(channel=ch, score=score, blocked=blocked, detail=detail))

    # 未启用/已暂停的完全不参与；被硬门槛挡住的排在最后，同分按 priority 小的先
    active = [c for c in out if not c.blocked]
    active.sort(key=lambda c: (-c.score, int(c.channel.get("priority") or 99)))
    blocked = [c for c in out if c.blocked and c.blocked not in ("未启用", "已暂停")]
    blocked.sort(key=lambda c: int(c.channel.get("priority") or 99))
    return active + blocked


def order(need: Iterable[str] = ("write",), *, only_platforms: Iterable[str] | None = None,
          allow_blocked: bool = True, check_install: bool = True,
          state_path: Path | None = None, config_path: Path | None = None) -> list[str]:
    """给出本轮该按什么顺序试。前面的都是"没被挡住"的，后面的只作兜底。"""
    cfg = load_config(config_path)
    st = load_state(state_path)
    cands = evaluate(cfg, st, need, check_install=check_install)
    allow = {str(p) for p in only_platforms} if only_platforms else None
    ids: list[str] = []
    for c in cands:
        if c.blocked and not allow_blocked:
            continue
        plat = str(c.channel.get("platform") or "")
        if allow and plat not in allow:
            continue
        ids.append(c.id)
    return ids


def pick(need: Iterable[str] = ("write",), **kw) -> str | None:
    ids = order(need, **kw)
    return ids[0] if ids else None


# ---------------------------------------------------------------- 展示

def matrix_rows(*, state_path: Path | None = None, config_path: Path | None = None) -> list[dict]:
    cfg = load_config(config_path)
    st = load_state(state_path)
    rows = []
    # 直接遍历配置：evaluate() 会把「未启用」的通道剔出去，矩阵要显示它们
    for ch in cfg.get("channels") or []:
        cid = str(ch.get("id") or "")
        if not cid:
            continue
        blocked, used = channel_view(ch, st, ("write",))
        cand = next((c for c in evaluate(cfg, st, ("write",)) if c.id == cid), None)
        rows.append({
            "id": cid,
            "platform": ch.get("platform"),
            "account": ch.get("account"),
            "enabled": bool(ch.get("enabled", True)),
            "status": blocked or "可用",
            "score": (round(cand.score, 1) if cand and not cand.blocked else None),
            "used": used,
            "cap": int(ch.get("daily_cap") or 0),
            "ok": int(((st.get("channels") or {}).get(cid) or {}).get("ok") or 0),
            "fail": int(((st.get("channels") or {}).get(cid) or {}).get("fail") or 0),
            "limited": int(((st.get("channels") or {}).get(cid) or {}).get("limited") or 0),
            "lat_s": (round(avg_latency(cid, st), 1) if avg_latency(cid, st) else None),
        })
    return rows


def render_matrix(rows: list[dict]) -> str:
    head = f"{'通道':<18}{'状态':<18}{'分数':>6}{'今日':>9}{'成功':>5}{'失败':>5}{'限流':>5}{'延迟':>7}"
    lines = [head, "-" * len(head)]
    for r in rows:
        flag = "" if r["enabled"] else "（未启用）"
        lines.append(
            f"{r['id']:<18}{(r['status'] + flag):<18}"
            f"{(r['score'] if r['score'] is not None else '-'):>6}"
            f"{str(r['used']) + '/' + str(r['cap']):>9}"
            f"{r['ok']:>5}{r['fail']:>5}{r['limited']:>5}"
            f"{(str(r['lat_s']) + 's') if r['lat_s'] else '-':>7}"
        )
    return "\n".join(lines)


def one_line(*, state_path: Path | None = None, config_path: Path | None = None) -> str:
    rows = matrix_rows(state_path=state_path, config_path=config_path)
    ok = [r["id"] for r in rows if r["enabled"] and r["status"] == "可用"]
    bad = [f"{r['id']}({r['status']})" for r in rows if r["enabled"] and r["status"] != "可用"]
    parts = [f"通道 {len(ok)} 可用"]
    if ok:
        parts.append("优先 " + ok[0])
    if bad:
        parts.append("受阻 " + "、".join(bad))
    return "｜".join(parts)


# ---------------------------------------------------------------- 账号

def _doubao_exe() -> str | None:
    try:
        from ops import cli_adapter as A
        b = A._by_name("doubao")
        return b.exe() if b else None
    except Exception:  # noqa: BLE001
        return shutil.which("doubao.cmd") or shutil.which("doubao")


def account_begin(cid: str, *, wait_s: int = 25) -> dict:
    """登出旧账号 → 发起新登录 → 抓二维码。不改活跃标记（等 confirm）。"""
    platform, _, account = cid.partition(":")
    if platform != "doubao":
        return {"ok": False, "why": f"{platform} 不支持扫码换号；请直接配该平台的 key/登录"}
    exe = _doubao_exe()
    if not exe:
        return {"ok": False, "why": "找不到 doubao CLI"}
    try:
        subprocess.run([exe, "logout"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        pass  # 本来就没登录，logout 失败不拦
    logp = ROOT / "data" / "logs" / "doubao_login_out.log"
    logp.parent.mkdir(parents=True, exist_ok=True)
    for p in (logp, logp.with_suffix(".log.err")):
        p.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [exe, "login", "--qr=png"],
        stdout=open(logp, "w", encoding="utf-8"),
        stderr=open(logp.with_suffix(".log.err"), "w", encoding="utf-8"),
        cwd=str(ROOT), shell=False,
    )
    qr = ""
    deadline = time.time() + wait_s
    while time.time() < deadline:
        time.sleep(0.8)
        try:
            txt = logp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in txt.splitlines():
            if line.startswith("QR_IMAGE="):
                src = Path(line.split("=", 1)[1].strip())
                if src.exists():
                    QR_OUT.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, QR_OUT)
                    qr = str(QR_OUT)
                break
        if qr:
            break
    st = load_state()
    st.setdefault("pending_switch", {})["channel"] = cid
    st["pending_switch"]["pid"] = proc.pid
    st["pending_switch"]["at"] = _iso()
    save_state(st)
    _log(f"account begin {cid} pid={proc.pid} qr={qr}")
    return {"ok": bool(qr), "pid": proc.pid, "qr": qr,
            "why": "" if qr else "没抓到二维码，看 data/logs/doubao_login_out.log"}


def account_confirm(cid: str) -> dict:
    platform, _, account = cid.partition(":")
    exe = _doubao_exe()
    if platform != "doubao" or not exe:
        return {"ok": False, "why": "仅支持 doubao"}
    try:
        r = subprocess.run([exe, "auth", "status", "--verify"], capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=90)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "why": f"auth status 跑不动：{exc}"}
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    good = (r.returncode == 0) and ("login_required" not in out.lower())
    if not good:
        _log(f"account confirm {cid} FAIL rc={r.returncode}")
        return {"ok": False, "why": out[:300] or f"rc={r.returncode}"}
    cfg = load_config()
    # 新号 = 新额度：旧号的 429 冷却与今日用量必须清零，否则刚登录就被旧冷却按住
    before = reset_channel(cid)
    try:
        from ops import cli_adapter as A
        A.mark_ok(platform)   # 适配层自己那份冷却也一起清，别留两本账打架
    except Exception:  # noqa: BLE001
        pass
    for ch in cfg.get("channels") or []:
        if str(ch.get("platform")) == "doubao":
            ch["enabled"] = (str(ch.get("id")) == cid)
    save_config(cfg)
    st = load_state()
    st.setdefault("switches", []).append({"channel": cid, "at": _iso(),
                                          "account": account, "before": before})
    st["active_doubao"] = cid
    st.pop("pending_switch", None)
    save_state(st)
    _log(f"account confirm {cid} OK")
    return {"ok": True, "channel": cid, "status": out[:300]}


# ---------------------------------------------------------------- 杂项

def _log(line: str) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"{_iso()} | {line}\n")
    except OSError:
        pass


def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨平台智能协同：通道矩阵与选路")
    ap.add_argument("--matrix", action="store_true", help="打印通道矩阵")
    ap.add_argument("--line", action="store_true", help="单行摘要（巡检用）")
    ap.add_argument("--order", action="store_true", help="打印本轮选路顺序")
    ap.add_argument("--need", default="write", help="任务能力需求，逗号分隔")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--record", nargs=2, metavar=("CHANNEL", "OUTCOME"))
    ap.add_argument("--latency", type=float, default=None)
    ap.add_argument("--reason", default="")
    ap.add_argument("--cooldown", type=int, default=None)
    ap.add_argument("--enable")
    ap.add_argument("--disable")
    ap.add_argument("--pause", help="暂停一条通道：配置保留、暂不接活（可 --resume 恢复）")
    ap.add_argument("--resume", help="恢复被 --pause 暂停的通道")
    ap.add_argument("--init", action="store_true", help="把默认配置写盘")
    sub = ap.add_subparsers(dest="cmd")
    acc = sub.add_parser("account", help="豆包账号切换")
    acc.add_argument("action", choices=["begin", "confirm", "status", "list"])
    acc.add_argument("channel", nargs="?", default="doubao:main")
    args = ap.parse_args(argv)

    if args.init:
        save_config(load_config())
        print(f"已写 {CONFIG}")
        return 0
    if args.cmd == "account":
        if args.action == "begin":
            res = account_begin(args.channel)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("ok") else 2
        if args.action == "confirm":
            res = account_confirm(args.channel)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("ok") else 3
        if args.action == "list":
            cfg = load_config()
            for ch in cfg.get("channels") or []:
                if str(ch.get("platform")) == "doubao":
                    print(f"{ch['id']:<16} enabled={bool(ch.get('enabled'))} {ch.get('note','')}")
            return 0
        st = load_state()
        print(json.dumps({"active": st.get("active_doubao"),
                          "pending": st.get("pending_switch"),
                          "switches": st.get("switches", [])[-5:]},
                         ensure_ascii=False, indent=2))
        return 0

    if args.record:
        cid, outcome = args.record
        record(cid, outcome, args.latency, args.reason, cooldown_s=args.cooldown)
        print(f"recorded {cid} {outcome}")
        return 0
    if args.enable or args.disable:
        cfg = load_config()
        cid = args.enable or args.disable
        hit = False
        for ch in cfg.get("channels") or []:
            if str(ch.get("id")) == cid:
                ch["enabled"] = bool(args.enable)
                hit = True
        if not hit:
            print(f"没有这条通道：{cid}", file=sys.stderr)
            return 2
        save_config(cfg)
        print(f"{cid} enabled={bool(args.enable)}")
        return 0

    if args.pause or args.resume:
        cfg = load_config()
        cid = args.pause or args.resume
        hit = False
        for ch in cfg.get("channels") or []:
            if str(ch.get("id")) == cid:
                ch["paused"] = bool(args.pause)
                ch["paused_at"] = _iso() if args.pause else ""
                hit = True
        if not hit:
            print(f"没有这条通道：{cid}", file=sys.stderr)
            return 2
        save_config(cfg)
        _log(f"{'pause' if args.pause else 'resume'} {cid}")
        print(f"{cid} paused={bool(args.pause)}（配置保留，选路立即生效）")
        return 0

    if args.json:
        print(json.dumps({"rows": matrix_rows(), "order": order(tuple(args.need.split(",")))},
                         ensure_ascii=False, indent=2))
        return 0
    if args.line:
        print(one_line())
        return 0
    if args.order:
        print("\n".join(order(tuple(args.need.split(",")))))
        return 0
    print(render_matrix(matrix_rows()))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
