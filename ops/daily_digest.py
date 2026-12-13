"""ops/daily_digest.py — 三行日报：跑了什么 / 修了什么 / 有无异常（q-360 / q-537）

daily 职责里那段固定体检（夜训轮次 / 服务存活 / 蒸馏进度 / 台账连续性）每天都要人肉拼一遍，
拼法每次还不一样，于是「日报三行」经常膨胀成十行，或者干脆漏掉某项。这里把它固定成一条命令：

    python ops/daily_digest.py                 # 读 data/logs/system_health.json（会探真机）
    python ops/daily_digest.py --path <json>   # 按快照判，不探真机（单测/离线）

只读，**不跑巡检、不改任何控制面、不调 LLM**——体检归 watchdog 与 check_* 负责，
这里只做汇总与判定。输出**恰好三行**，退出码：全绿 0、有异常 1。

端口口径（q-537）：不再是「系统任一 false 就报掉线」——那样 8081 在非蒸馏窗口期每个 tick
都误报一次，真掉线的 8090 反而被淹掉。现在端口一条借 `scripts/service_down_audit.py`
的 verdict（端口 / 进程命令行 / 日志末段三处核对）：

    - up / up_unverified      端口实测在听 → 快照滞后，不算异常
    - idle_by_design          8081 蒸馏已达 target 后主动停 → 不算异常，
                              第三行写明「按需服务空闲」
    - down_unsupervised       8090 退出且无守护 → 异常（真掉线）
    - process_alive_port_closed / process_missing / port_conflict_foreign
                              → 异常（启动失败 / 进程没了 / 端口被别人占）
    - 探针只对快照报 down 的服务做；全绿时一个子进程都不起
    - 归因模块导入失败或探测抛错 → 回退旧口径（任一 false 即异常），宁多报不漏报

其余口径（任一命中即 1，且逐项写进第三行）：
    - 夜训：night_train.warn 为真（含 state=mismatch）
    - 蒸馏：distill.stalled 为真
    - 台账：ledger.red 为真
    - 推送：push.warn 或 forked
    - 前瞻连续性 / 盘后：forward_continuity.warn、postclose.warn（非交易日空跑已由
      postclose 自己置 non_trading_day，这里不再重复计）
    - 派工器：dispatcher.status 不是 alive
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, NamedTuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
HEALTH = ROOT / "data" / "logs" / "system_health.json"
AUDIT_MODULE = ROOT / "scripts" / "service_down_audit.py"
SERVICES = ("dashboard_8091", "legacy_8090", "teacher_8081")


class ServiceView(NamedTuple):
    """一条服务归因的最小投影（service_down_audit.Result 的子集）。

    用 NamedTuple 而非 dataclass：本模块常被 spec_from_file_location 加载（单测/巡检），
    未注册进 sys.modules 时 dataclass 会因 cls.__module__ 查不到而炸。
    """

    key: str
    label: str
    port: int
    verdict: str
    attribution: str
    ok: bool


def load(path: Path | None = None) -> dict[str, Any]:
    """读健康快照。读不到就返回空 dict（日报降级成「无快照」，不当异常）。"""
    p = path or HEALTH
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _get(h: dict[str, Any], key: str) -> dict[str, Any]:
    v = h.get(key)
    return v if isinstance(v, dict) else {}


def _load_audit() -> Any:
    """按路径加载归因模块（不改 sys.path、不执行其 main）。

    先注册进 sys.modules：service_down_audit.py 里有 @dataclass，dataclass 装配时要回查
    `sys.modules[cls.__module__]`，不注册就会 AttributeError（q-537 实跑踩到）。
    """
    name = "service_down_audit"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, AUDIT_MODULE)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {AUDIT_MODULE}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def service_states(h: dict[str, Any], *, audit: Any = None) -> dict[str, ServiceView] | None:
    """对快照里报 down 的服务做一次归因。

    返回 {key: ServiceView}（空 dict = 快照全绿，没探）；None = 归因不可用，调用方回退旧口径。
    """
    ports = _get(h, "ports")
    if not ports:
        return None
    try:
        mod = audit or _load_audit()
        want = tuple(s for s in mod.SPECS if not ports.get(s.key))
        if not want:
            return {}
        results = mod.audit(specs=want)
    except Exception:  # 归因坏了不能把日报也带崩
        return None
    return {
        r.key: ServiceView(r.key, r.label, r.port, r.verdict, r.attribution, bool(r.ok))
        for r in results
    }


def _idle_text(sv: ServiceView) -> str:
    m = re.search(r"蒸馏 (\d+)/(\d+) 已达成", sv.attribution)
    done = f"蒸馏 {m.group(1)}/{m.group(2)} 已达成，" if m else ""
    return f"{sv.key} 按需服务空闲（{done}按计划停止，非故障）"


def _bad_text(name: str, verdict: str) -> str:
    if name == "teacher_8081" and verdict == "process_missing":
        return (f"{name}（{verdict}：读不到 manifest 也无可停机记录，"
                "空闲无法证实，保守按异常）")
    return f"{name}（{verdict}）"


def _service_findings(
    h: dict[str, Any], states: dict[str, ServiceView] | None = None
) -> tuple[list[str], list[str]]:
    """端口一条的（异常, 附注）两分：附注只说明不算异常，不进第一列。"""
    ports = _get(h, "ports")
    down = [name for name in SERVICES if ports and not ports.get(name)]
    if not down:
        return [], []
    if states is None:  # 旧口径：任一 false 即掉线
        return ["服务掉线 " + "/".join(down)], []
    bad: list[str] = []
    notes: list[str] = []
    for name in down:
        sv = states.get(name)
        if sv is None:
            bad.append(f"{name}（无归因证据）")
        elif sv.verdict == "idle_by_design":
            notes.append(_idle_text(sv))
        elif sv.ok:
            notes.append(f"{name} 快照滞后（归因 {sv.verdict}，实测在听）")
        else:
            bad.append(_bad_text(name, sv.verdict))
    return (["服务掉线 " + "、".join(bad)] if bad else []), notes


def anomalies(h: dict[str, Any], states: dict[str, ServiceView] | None = None) -> list[str]:
    """把散在各段的红点收成一句话级的清单。空列表=全绿。"""
    out: list[str] = []
    if not h:
        return out
    bad, _ = _service_findings(h, states)
    out.extend(bad)
    nt = _get(h, "night_train")
    if nt.get("warn"):
        out.append("夜训可疑" + (f"（{nt['why'][:40]}）" if nt.get("why") else ""))
    ds = _get(h, "distill")
    if ds.get("stalled"):
        out.append(f"蒸馏停滞（{ds.get('done', '?')}/{ds.get('target', '?')}）")
    lg = _get(h, "ledger")
    if lg.get("red"):
        out.append(f"台账断更（最近 {lg.get('latest_trade_date', '?')}，"
                   f"{lg.get('days_since', '?')} 个交易日）")
    push = _get(h, "push")
    if push.get("warn") or push.get("forked"):
        out.append(f"推送分叉（{push.get('why') or push.get('state') or 'unknown'}）")
    fc = _get(h, "forward_continuity")
    if fc.get("warn"):
        out.append(f"前瞻连续性告警（{fc.get('why') or fc.get('state') or 'unknown'}）")
    pc = _get(h, "postclose")
    if pc.get("warn") and not pc.get("non_trading_day"):
        why = str(pc.get("why") or "unknown")[:40]
        out.append(f"盘后空跑（{why}）")
    dsp = _get(h, "dispatcher")
    if h.get("dispatcher") is not None and dsp.get("status") != "alive":
        out.append(f"派工器 {dsp.get('status') or 'unknown'}")
    return out


def _refill_note(h: dict[str, Any]) -> str:
    raw = str(h.get("refill") or "")
    if not raw:
        return ""
    m = raw[raw.find("REFILL"):] if "REFILL" in raw else raw
    m = m[:16]
    return "" if "+0" in m else m


def digest(
    h: dict[str, Any], states: dict[str, ServiceView] | None = None
) -> tuple[str, str, str]:
    """返回三行（不含换行符）：跑了什么 / 修了什么 / 有无异常。"""
    if not h:
        return ("跑了什么：没有健康快照（data/logs/system_health.json 缺失或读不了）",
                "修了什么：未知",
                "有无异常：未知（拿不到快照，按 0 处理）")

    q = _get(h, "queue")
    ds = _get(h, "distill")
    nt = _get(h, "night_train")
    ports = _get(h, "ports")
    up = sum(1 for name in SERVICES if ports.get(name))
    ran = (f"跑了什么：夜训 今日 {nt.get('today_runs', 0)} run"
           f"（paused={nt.get('paused', '?')}）；"
           f"蒸馏 {ds.get('done', '?')}/{ds.get('target', '?')}"
           + (f"（预计 {ds['eta_at'][11:16]} 补齐）" if str(ds.get("eta_at") or "")[11:16] else "")
           + f"；服务 {up}/{len(SERVICES)} 在听；队列 done {q.get('done', '?')}"
           f"/pending {q.get('pending', '?')}/failed {q.get('failed', '?')}")

    action = str(h.get("action") or "").strip()
    fixed_bits = []
    if action:
        fixed_bits.append(f"动作 {action[:40]}")
    refill = _refill_note(h)
    if refill:
        fixed_bits.append(refill)
    fixed = "修了什么：" + ("；".join(fixed_bits) if fixed_bits else "无自动修复动作")

    _, notes = _service_findings(h, states)
    bad = anomalies(h, states)
    tail = ("｜另：" + "；".join(notes)) if notes else ""
    ok = "有无异常：无异常" + (f"（检查于 {str(h['ts'])[11:19]}）" if h.get("ts") else "")
    warn = "有无异常：" + "；".join(bad)
    return ran, fixed, (warn + tail if bad else ok + tail)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三行日报（只读 system_health.json）")
    ap.add_argument("--path", default=None,
                    help="快照路径；给了就只按快照判，不探真机（单测/离线）")
    args = ap.parse_args(argv)
    path = Path(args.path) if args.path else None
    h = load(path)
    # 只有读默认快照（日常用法）才探真机；显式 --path 视作离线口径，结果可复现
    states = service_states(h) if (h and path is None) else None
    lines = digest(h, states)
    for line in lines:
        print(line)
    return 1 if anomalies(h, states) else 0


if __name__ == "__main__":
    raise SystemExit(main())
