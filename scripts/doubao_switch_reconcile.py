#!/usr/bin/env python3
"""doubao 换号账实核对（只读）：运行账 vs 配置启用状态。

背景：``ops/platform_hub.py account confirm`` 正常路径会在同一次操作里
「启用新号 + 停用旧号 + 写 switches/active_doubao」。但配置和运行账是两份文件，
任何一步失败、人工 ``--disable``、或从备份回滚 ``platforms.json``，都会留下
「state 说已经换到 doubao:backup，config 却全都没启用」的断点——此时派工把
doubao 当可用通道，实际请求全部撞墙。

本脚本把两份只读事实源对账，输出差异 JSON：

    ops/.platform_state.json   active_doubao / switches（换号流水）
    ops/platforms.json         channels[].enabled（配置是否启用）

判定口径（critical 表示账实不一致，必须人工处理）：

- ``active_disabled``       active_doubao 指向的通道 enabled=false
- ``active_missing``        active_doubao 指向配置里不存在的通道
- ``enabled_not_active``    启用的 doubao 通道与 active_doubao 不是同一条
- ``no_enabled_doubao``     一条 doubao 通道都没启用（换号断流）
- ``multi_enabled``         同时启用多条 doubao 通道（同一时刻只能一个登录态）
- ``switch_but_disabled``   最近一条 switch 记录指向的通道未启用
- ``switch_unknown_channel``最近一条 switch 记录指向配置外通道
- ``stale_active``（warn）  active_doubao 与最近一次 switch 不一致

历史 switch 记录对应的旧号被停用是**正常**的，不报错；只核对最近一条 switch。
只读：不写 ``platforms.json`` / ``.platform_state.json``，不登录、不换号；
只有显式 ``--out`` 才写一个 JSON 产物，且拒绝覆盖两个事实源。
退出码：0 一致或仅 warn，2 有 critical 差异，1 输入读不到/参数错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "doubao_switch_reconcile/v1"


def _iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).isoformat(timespec="seconds")


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    """读 JSON 对象；失败返回 (None, why)，不抛异常也不落盘。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, "顶层不是 JSON 对象"
    return data, ""


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _source(path: Path, root: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
        return {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path),
            "bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        }
    except OSError:
        return {"path": str(path), "sha256": "", "bytes": None, "mtime": ""}


def _doubao_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    """只取 platform=doubao 的通道；缺 id 的行保留为空 id 供告警，不参与匹配。"""
    channels = config.get("channels")
    if not isinstance(channels, list):
        return []
    rows: list[dict[str, Any]] = []
    for ch in channels:
        if not isinstance(ch, dict):
            continue
        cid = str(ch.get("id") or "").strip()
        platform = str(ch.get("platform") or cid.partition(":")[0] or "").strip()
        if platform != "doubao":
            continue
        rows.append({
            "id": cid,
            "account": str(ch.get("account") or ""),
            "enabled": ch.get("enabled") is True,
            "enabled_raw": ch.get("enabled"),
            "note": str(ch.get("note") or ""),
        })
    return rows


def _switch_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    raw = state.get("switches")
    if not isinstance(raw, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("channel") or "").strip()
        rows.append({
            "channel": cid,
            "at": str(item.get("at") or ""),
            "account": str(item.get("account") or ""),
        })
    return rows


def build_report(
    config: dict[str, Any],
    state: dict[str, Any],
    *,
    now: datetime | None = None,
    sources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """纯函数：给两份已解析的账，返回差异报告（不读写磁盘）。"""
    rows = _doubao_rows(config if isinstance(config, dict) else {})
    by_id = {r["id"]: r for r in rows if r["id"]}
    enabled = [r["id"] for r in rows if r["id"] and r["enabled"]]
    switches = _switch_rows(state if isinstance(state, dict) else {})
    active = str((state or {}).get("active_doubao") or "").strip()
    last = switches[-1] if switches else None

    checks: list[dict[str, Any]] = []

    def add(code: str, ok: bool, severity: str, detail: str, **extra: Any) -> None:
        row: dict[str, Any] = {
            "code": code,
            "ok": bool(ok),
            "severity": "ok" if ok else severity,
            "detail": detail,
        }
        row.update(extra)
        checks.append(row)

    if not isinstance(config, dict) or not isinstance(config.get("channels"), list):
        add("config_unreadable", False, "warn", "config 缺 channels 列表，无法核对启用状态")
    if not rows:
        add("no_doubao_channel", False, "warn", "platforms.json 里没有 platform=doubao 的通道")

    # 1) 配置面：启用数量
    if len(enabled) > 1:
        add("multi_enabled", False, "critical",
            f"同时启用多条 doubao 通道：{enabled}（同一时刻只能有一个活跃登录态）",
            channels=enabled)
    else:
        add("multi_enabled", True, "critical", "启用的 doubao 通道不超过 1 条")

    if rows and not enabled:
        add("no_enabled_doubao", False, "critical",
            "没有任何 doubao 通道 enabled=true；换号后 doubao 流量会全断",
            channels=[r["id"] for r in rows if r["id"]])
    else:
        add("no_enabled_doubao", True, "critical", "至少有一条 doubao 通道启用")

    # 2) 运行账 active_doubao vs 配置
    if not active:
        add("active_missing", True, "critical", "state.active_doubao 为空")
        if enabled:
            add("enabled_not_active", False, "critical",
                f"config 启用 {enabled}，但 state.active_doubao 为空", channels=enabled)
        else:
            add("enabled_not_active", True, "critical", "无启用通道且 active 为空，不算错")
    else:
        target = by_id.get(active)
        if target is None:
            add("active_missing", False, "critical",
                f"active_doubao={active} 不在 platforms.json 的 doubao 通道里", channel=active)
            add("active_disabled", True, "critical", "active 不在配置里，无法判断启用位")
        else:
            add("active_missing", True, "critical", f"active_doubao={active} 在配置中存在",
                channel=active)
            add("active_disabled", target["enabled"], "critical",
                f"active_doubao={active} 已启用" if target["enabled"]
                else f"active_doubao={active} 但该通道 enabled=false（换号账实不一致）",
                channel=active)
        if enabled and active not in enabled:
            add("enabled_not_active", False, "critical",
                f"启用通道 {enabled} 与 active_doubao={active} 不一致",
                channels=enabled, active=active)
        elif not enabled:
            # 不重复记 critical：断流本身由 no_enabled_doubao 报；这里只把「active 落不了地」说清
            add("enabled_not_active", True, "critical",
                f"无启用通道，active_doubao={active} 落不了地（见 no_enabled_doubao）",
                active=active)
        else:
            add("enabled_not_active", True, "critical", "启用通道与 active_doubao 一致")

    # 3) 换号流水：只看最近一条（历史旧号被停用是正常收尾）
    if last and last["channel"]:
        target = by_id.get(last["channel"])
        if target is None:
            add("switch_unknown_channel", False, "critical",
                f"最近一条 switch 指向配置外通道 {last['channel']}（{last['at']}）",
                channel=last["channel"], at=last["at"])
            add("switch_but_disabled", True, "critical", "最近 switch 通道不在配置里，跳过启用位判断")
        else:
            add("switch_unknown_channel", True, "critical", "最近一条 switch 通道在配置里")
            add("switch_but_disabled", target["enabled"], "critical",
                f"最近 switch 到 {last['channel']} 已启用" if target["enabled"]
                else f"有 switch 记录但 config 未启用：{last['channel']}（最近一次 {last['at']}）",
                channel=last["channel"], at=last["at"])
        if active and last["channel"] != active:
            add("stale_active", False, "warn",
                f"最近 switch 到 {last['channel']}，但 active_doubao={active}",
                channel=last["channel"], active=active)
        else:
            add("stale_active", True, "warn", "active_doubao 与最近一次 switch 一致")
    else:
        add("switch_unknown_channel", True, "critical", "没有 switch 记录")
        add("switch_but_disabled", True, "critical", "没有 switch 记录，无换号账可核")
        add("stale_active", True, "warn", "没有 switch 记录")

    # 历史流水里引用配置外通道：只提示，不影响当前换号结论
    history_unknown = sorted({
        sw["channel"] for sw in switches[:-1]
        if sw["channel"] and sw["channel"] not in by_id
    })
    add("history_unknown_channel", not history_unknown, "warn",
        "历史 switch 记录均能在配置里找到" if not history_unknown
        else f"历史 switch 记录引用了配置外通道：{history_unknown}",
        channels=history_unknown)

    differences = [c for c in checks if not c["ok"]]
    critical = [c for c in differences if c["severity"] == "critical"]
    warnings = [c for c in differences if c["severity"] == "warn"]
    verdict = "critical" if critical else ("warn" if warnings else "ok")

    return {
        "schema": SCHEMA,
        "generated_at": _iso(now),
        "verdict": verdict,
        "summary": {
            "doubao_channels": len(rows),
            "enabled": enabled,
            "disabled": [r["id"] for r in rows if r["id"] and not r["enabled"]],
            "active_doubao": active,
            "switch_count": len(switches),
            "last_switch": last,
            "critical_count": len(critical),
            "warn_count": len(warnings),
            "consistent": not differences,
        },
        "config": {"channels": rows},
        "state": {
            "active_doubao": active,
            "switch_count": len(switches),
            "switches": switches,
        },
        "differences": differences,
        "checks": checks,
        "read_only": {
            "modified_inputs": False,
            "note": "只读 platforms.json/.platform_state.json；未登录、未换号、未改启用位",
        },
        "sources": sources or {},
    }


def _render_text(payload: dict[str, Any]) -> str:
    s = payload.get("summary") or {}
    lines = [
        f"doubao 换号账实核对：{payload.get('verdict')}"
        f"｜通道 {s.get('doubao_channels')}｜启用 {s.get('enabled') or '[]'}"
        f"｜active={s.get('active_doubao') or '-'}｜switch {s.get('switch_count')} 条",
    ]
    for d in payload.get("differences") or []:
        lines.append(f"- [{d['severity']}] {d['code']}：{d['detail']}")
    if not payload.get("differences"):
        lines.append("- 账实一致")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="doubao 换号账实核对（只读）")
    ap.add_argument("--json", action="store_true", help="JSON 输出（默认即 JSON，保留兼容别名）")
    ap.add_argument("--text", action="store_true", help="人读摘要")
    ap.add_argument("--out", default="", help="把差异 JSON 写到指定路径（唯一写盘行为）")
    ap.add_argument("--root", default=str(ROOT), help="项目根（测试/演练用）")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    config_path = root / "ops" / "platforms.json"
    state_path = root / "ops" / ".platform_state.json"

    if args.out:
        out = Path(args.out).resolve()
        if out in (config_path.resolve(), state_path.resolve()):
            print("拒绝把 --out 指向事实源（platforms.json/.platform_state.json）", file=sys.stderr)
            return 1

    config, config_why = _load_json(config_path)
    state, state_why = _load_json(state_path)
    if config is None or state is None:
        payload = {
            "schema": SCHEMA,
            "generated_at": _iso(),
            "verdict": "error",
            "error": {
                "platforms.json": config_why or "ok",
                ".platform_state.json": state_why or "ok",
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1

    payload = build_report(config, state, sources={
        "platforms": _source(config_path, root),
        "platform_state": _source(state_path, root),
    })
    out_text = _render_text(payload) if args.text else json.dumps(
        payload, ensure_ascii=False, indent=2)
    print(out_text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(out)
        print(f"已写 {out}", file=sys.stderr)
    return 2 if payload.get("verdict") == "critical" else 0


if __name__ == "__main__":
    sys.exit(main())
