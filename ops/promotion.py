"""ops/promotion.py — 策略晋升阶梯的登记与闸门（AUTONOMY §1.3.1）

四段：lab → observing → sidechain → production，只能逐级推进，不许跳级。
每一级都有可核验的最低门槛；数字要能追溯到证据文件，编不出来就过不去。

`production` 额外要求 `--approved-by`（用户明确批准），因为注册生产策略是
AUTONOMY §1.3 的请示项。任何阶段发现未来函数/口径漂移/数据回填，用 `reset` 退回 lab。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "strategy_lab"
REGISTRY = LAB / "promotion.json"

STAGES = ["lab", "observing", "sidechain", "production"]
MIN_DAYS = {"observing": 60, "sidechain": 120, "production": 250}
MAX_DD_TOLERANCE = 5.0  # 允许比基线多回撤 5 个百分点，再多不算"更好"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load(path: Path | None = None) -> dict[str, Any]:
    path = path or REGISTRY
    if not path.exists():
        return {"version": 1, "items": {}}
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("items", {})
    return data


def save(data: dict[str, Any], path: Path | None = None) -> None:
    path = path or REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    tmp.replace(path)


def sync(data: dict[str, Any], root: Path | None = None) -> int:
    """把 strategy_lab 下新出现的副本登记为 lab（v1 不算实验）。"""
    root = root or ROOT
    lab_dir = root / "strategy_lab"
    if not lab_dir.exists():
        return 0
    added = 0
    for path in sorted(p for p in lab_dir.iterdir() if p.is_dir()):
        exp = path.name
        if exp == "v1" or exp.startswith(".") or exp.startswith("_"):
            continue
        if exp not in data["items"]:
            data["items"][exp] = {
                "exp": exp,
                "stage": "lab",
                "created_at": now(),
                "history": [{"at": now(), "stage": "lab", "reason": "sync 自动登记"}],
                "metrics": {},
                "evidence": [],
            }
            added += 1
    return added


def _stage_index(stage: str) -> int:
    return STAGES.index(stage)


def current_stage(exp: str, *, path: Path | None = None) -> str | None:
    """实验当前阶段；未登记返回 None（别把 None 读成 lab）。"""
    item = load(path)["items"].get(exp)
    return None if not item else str(item.get("stage", "lab"))


def at_least(exp: str, need: str, *, path: Path | None = None) -> bool:
    """当前阶段 ≥ need（按 STAGES 顺序）；未登记或 need 非法一律 False。"""
    cur = current_stage(exp, path=path)
    if cur is None or need not in STAGES:
        return False
    return _stage_index(cur) >= _stage_index(need)


def advance(
    exp: str,
    to: str,
    *,
    evidence: str,
    days: int,
    excess: float,
    maxdd_delta: float = 0.0,
    approved_by: str = "",
    note: str = "",
    root: Path | None = None,
    path: Path | None = None,
) -> tuple[bool, str]:
    """推进一级；返回 (是否成功, 说明)。所有门槛都过才写盘。"""
    root = root or ROOT
    data = load(path)
    sync(data, root)
    item = data["items"].get(exp)
    if not item:
        return False, f"未登记的实验：{exp}（应先 strategy_lab.py new）"
    if to not in STAGES or to == "lab":
        return False, f"目标阶段非法：{to}（退回 lab 请用 reset）"
    cur = item.get("stage", "lab")
    if _stage_index(to) != _stage_index(cur) + 1:
        return False, f"不许跳级：当前 {cur}，只能推进到 {STAGES[_stage_index(cur) + 1]}（请求 {to}）"

    ev = Path(evidence)
    ev = ev if ev.is_absolute() else root / ev
    if not ev.exists() or ev.stat().st_size < 200:
        return False, f"证据文件不存在或太短：{ev}（数字必须能追溯到报告）"
    need = MIN_DAYS[to]
    if days < need:
        return False, f"观察天数不够：{days} < {need}（{to} 阶段最低要求）"
    if excess <= 0:
        return False, f"成本后超额必须 > 0，当前 {excess}（跑不赢基线不配晋级）"
    if to in {"sidechain", "production"} and maxdd_delta < -MAX_DD_TOLERANCE:
        return False, f"回撤劣化 {maxdd_delta}pp，超过容忍 {MAX_DD_TOLERANCE}pp"
    if to == "production" and not approved_by.strip():
        return False, "production 需要 --approved-by：注册生产策略是 AUTONOMY §1.3 请示项"

    item["stage"] = to
    item["metrics"] = {"days": days, "excess": excess, "maxdd_delta": maxdd_delta}
    item.setdefault("evidence", []).append(str(ev.relative_to(root)) if str(ev).startswith(str(root)) else str(ev))
    item.setdefault("history", []).append({
        "at": now(), "stage": to, "days": days, "excess": excess,
        "maxdd_delta": maxdd_delta, "approved_by": approved_by, "note": note,
    })
    if to == "production":
        item["approved_by"] = approved_by
        item["approved_at"] = now()
    save(data, path)
    return True, f"{exp}: {cur} → {to}（{days} 日，超额 {excess}，回撤 {maxdd_delta}pp）"


def reset(exp: str, reason: str, *, path: Path | None = None) -> tuple[bool, str]:
    data = load(path)
    item = data["items"].get(exp)
    if not item:
        return False, f"未登记的实验：{exp}"
    old = item.get("stage", "lab")
    item["stage"] = "lab"
    item.setdefault("history", []).append({"at": now(), "stage": "lab", "reason": f"退回：{reason}"})
    save(data, path)
    return True, f"{exp}: {old} → lab（{reason}）"


def cmd_status(_: argparse.Namespace) -> int:
    data = load()
    sync(data)
    save(data)
    if not data["items"]:
        print("晋升登记：空")
        return 0
    for exp, item in sorted(data["items"].items()):
        m = item.get("metrics") or {}
        extra = f"｜{m.get('days', '-')} 日 超额 {m.get('excess', '-')}" if m else ""
        print(f"{exp:<24} {item.get('stage', 'lab'):<10}{extra}")
    return 0


def cmd_advance(args: argparse.Namespace) -> int:
    ok, msg = advance(
        args.exp, args.to, evidence=args.evidence, days=args.days, excess=args.excess,
        maxdd_delta=args.maxdd_delta, approved_by=args.approved_by or "", note=args.note or "",
    )
    print(("OK " if ok else "REJECT ") + msg)
    return 0 if ok else 1


def cmd_reset(args: argparse.Namespace) -> int:
    ok, msg = reset(args.exp, args.reason)
    print(("OK " if ok else "REJECT ") + msg)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="策略晋升阶梯（lab→observing→sidechain→production）")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(func=cmd_status)
    p_adv = sub.add_parser("advance")
    p_adv.add_argument("exp")
    p_adv.add_argument("--to", required=True, choices=["observing", "sidechain", "production"])
    p_adv.add_argument("--evidence", required=True)
    p_adv.add_argument("--days", type=int, required=True)
    p_adv.add_argument("--excess", type=float, required=True)
    p_adv.add_argument("--maxdd-delta", type=float, default=0.0)
    p_adv.add_argument("--approved-by", default="")
    p_adv.add_argument("--note", default="")
    p_adv.set_defaults(func=cmd_advance)
    p_reset = sub.add_parser("reset")
    p_reset.add_argument("exp")
    p_reset.add_argument("--reason", required=True)
    p_reset.set_defaults(func=cmd_reset)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
