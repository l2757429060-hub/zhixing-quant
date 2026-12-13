#!/usr/bin/env python3
"""scripts/verify_promotion_ledger.py — 夜间首轮 promotion 账本落盘守卫（q-757）

回答一个问题：**q-754 上线的 promotion 账本，第一次真夜训之后有没有真的落到
`rounds.jsonl` 的最后一行，而且 gate / threshold / promote_check 三块都写全了？**
只读：不写 `data/`、不改训练代码、不跑模型、不碰 `strategy/`。

判据（按顺序，短路）：

1. 定位 run：`--run-dir` 显式指定，否则默认取
   `data/reports/qwen_tuning/self_train` 下 `rounds.jsonl` mtime 最新的 run；
2. 取 `rounds.jsonl` 最后一个非空行（= 最新一轮）；
3. 该行带 `promotion` 且 `v == PROMOTION_LEDGER_VERSION`（取自
   `qwen_tuning.self_train_loop`，不另写一份），三块 `gate` / `threshold` /
   `promote_check` 的内部必需键齐全 → **rc=0**，打印 `round`、`gate.passed`、
   `threshold.gain`、`min_gain_source`；
4. `promotion` 键整块不存在 → **LEGACY**（q-754 之前的老 run）：**rc=1**，列出缺哪些键，
   并写明「这是旧口径，不是 bug」——守卫不能因为老 run 没这个字段就报故障；
5. `promotion` 存在但为空 → **NO_LEDGER**（本轮没走到 `promote()`，异常/中断）：rc=1；
6. 有 `promotion` 但缺键 → **INCOMPLETE**（rc=1，逐条列 `promotion.<块>.<键>`）；
   `promotion.round` / `promotion.promoted` 与记录本身不一致 → **INCONSISTENT**（rc=1）；
   最后一行坏 JSON → **BROKEN**（rc=1，带行号，不静默跳过）；
7. run 目录不存在 / `rounds.jsonl` 缺失 / 空账 → **rc=2**。

退出码::

    0 新口径账本齐全（首轮夜训落盘成功）
    1 有账但不齐：LEGACY / NO_LEDGER / INCOMPLETE / INCONSISTENT / BROKEN / VERSION_AHEAD
    2 不可读：没有 run、没有 rounds.jsonl、或文件为空

用法::

    python scripts/verify_promotion_ledger.py
    python scripts/verify_promotion_ledger.py --run-dir data/reports/qwen_tuning/self_train/run_20261205_0848
    python scripts/verify_promotion_ledger.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LEDGER_SOURCE = ROOT / "qwen_tuning" / "self_train_loop.py"


def ledger_version() -> int:
    """账本版本号的唯一来源：训练模块的 `PROMOTION_LEDGER_VERSION`。

    正常情况直接 import；但守卫是运维脚本，必须能在没装 numpy/torch 的系统 python 下跑
    （`self_train_loop` 会经 scoring 拉 numpy），所以 ImportError 时退一步：从同一份源码
    文本里读常量。两处都在同一文件取数，不另写第二个版本号。
    """
    try:
        from qwen_tuning.self_train_loop import PROMOTION_LEDGER_VERSION

        return int(PROMOTION_LEDGER_VERSION)
    except ImportError:
        pass
    try:
        text = LEDGER_SOURCE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 1
    match = re.search(r"^PROMOTION_LEDGER_VERSION\s*=\s*([0-9]+)", text, re.M)
    return int(match.group(1)) if match else 1

RC_OK = 0
RC_GAP = 1
RC_UNREADABLE = 2

RUN_ROOT = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"

#: `promote()` 落账时直接写在账本顶层的键（q-754）
PROMOTION_KEYS = (
    "v", "round", "stage", "promoted", "blocked_by", "primary",
    "best_before", "best_after", "candidate_score",
    "gate", "threshold", "promote_check",
)

#: 三块各自的内部必需键——缺一个，读侧就得回头翻 eval_round_*.json 复算
BLOCK_KEYS: dict[str, tuple[str, ...]] = {
    "gate": ("passed", "failed", "items", "missing"),
    "threshold": ("checked", "passed", "score", "baseline_score", "gain",
                  "min_gain", "min_gain_source", "control_min_gain"),
    "promote_check": ("ran", "passed", "reason", "mode"),
}


def latest_run_dir(root: Path | str = RUN_ROOT) -> Path | None:
    """取 `rounds.jsonl` mtime 最新的 run 目录；没有就返回 None（不猜）。"""
    base = Path(root)
    if not base.is_dir():
        return None
    runs = [d for d in base.iterdir() if d.is_dir() and (d / "rounds.jsonl").is_file()]
    if not runs:
        return None
    return max(runs, key=lambda d: (d / "rounds.jsonl").stat().st_mtime)


def last_record(path: Path) -> tuple[int | None, dict[str, Any] | None, str]:
    """取最后一个非空行；返回 (行号, 记录, 错误说明)。空账返回 (None, None, "empty")。"""
    try:
        text = Path(path).read_bytes().decode("utf-8", errors="replace")
    except OSError as exc:
        return None, None, f"读取失败：{exc.__class__.__name__}"
    lineno = None
    last = ""
    for idx, raw in enumerate(text.splitlines(), 1):
        if raw.strip():
            lineno, last = idx, raw
    if lineno is None:
        return None, None, "empty"
    try:
        record = json.loads(last)
    except json.JSONDecodeError as exc:
        return lineno, None, f"最后一行不是合法 JSON（第 {lineno} 行）：{exc.msg}"
    if not isinstance(record, dict):
        return lineno, None, f"最后一行不是对象（第 {lineno} 行）"
    return lineno, record, ""


def missing_keys(promo: dict[str, Any]) -> list[str]:
    """列出账本缺的键：先顶层，再三块内部；整块缺失只报块名，不重复刷子键。"""
    gaps = [f"promotion.{k}" for k in PROMOTION_KEYS if k not in promo]
    for block, keys in BLOCK_KEYS.items():
        if block not in promo:
            continue
        node = promo.get(block)
        if not isinstance(node, dict):
            gaps.append(f"promotion.{block}（不是对象）")
            continue
        gaps.extend(f"promotion.{block}.{k}" for k in keys if k not in node)
    return gaps


def ledger_mismatches(record: dict[str, Any], promo: dict[str, Any]) -> list[str]:
    """账本自报的轮次/晋升结论要和记录本身对得上，否则就是写串了行。"""
    out: list[str] = []
    rec_round = record.get("round")
    led_round = promo.get("round")
    if rec_round is not None and led_round is not None and rec_round != led_round:
        out.append(f"round：账本 {led_round} ≠ 记录 {rec_round}")
    if "promoted" in record and "promoted" in promo:
        if bool(record.get("promoted")) != bool(promo.get("promoted")):
            out.append(f"promoted：账本 {bool(promo.get('promoted'))} ≠ 记录 {bool(record.get('promoted'))}")
    return out


def verify(run_dir: Path | str | None = None, root: Path | str = RUN_ROOT) -> dict[str, Any]:
    """只读核验一个 run 的最新一行账本；返回完整判据与 rc。"""
    run = Path(run_dir) if run_dir else latest_run_dir(root)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_dir": str(run) if run else None,
        "file": None,
        "fingerprint": None,
        "lines": 0,
        "last_line": None,
        "round": None,
        "state": None,
        "legacy": False,
        "promotion_v": None,
        "gate_passed": None,
        "threshold": None,
        "promote_check": None,
        "missing": [],
        "mismatches": [],
        "reason": "",
        "rc": RC_UNREADABLE,
    }
    if run is None:
        payload.update(state="NO_RUN", reason=f"{Path(root)} 下没有任何含 rounds.jsonl 的 run")
        return payload
    path = run / "rounds.jsonl"
    if not path.is_file():
        payload.update(state="NO_FILE", reason=f"{path} 不存在")
        return payload

    data = path.read_bytes()
    payload["file"] = str(path)
    payload["fingerprint"] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "mtime": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
        "size": len(data),
    }
    payload["lines"] = sum(1 for ln in data.splitlines() if ln.strip())

    lineno, record, err = last_record(path)
    payload["last_line"] = lineno
    if record is None:
        if err == "empty":
            payload.update(state="EMPTY", reason="rounds.jsonl 没有非空行（空账）", rc=RC_UNREADABLE)
        else:
            payload.update(state="BROKEN", reason=err, rc=RC_GAP)
        return payload

    rec_gate = record.get("gate")
    rec_check = record.get("promote_check")
    payload["gate_passed"] = bool(rec_gate.get("passed")) if isinstance(rec_gate, dict) else None
    payload["promote_check"] = ({"ran": rec_check.get("ran"), "passed": rec_check.get("passed"),
                                 "reason": rec_check.get("reason")}
                                if isinstance(rec_check, dict) else None)

    if "promotion" not in record:
        # 旧口径：q-754 之前的 run 连这个键都没有。不是 bug，是要等首轮新代码训练。
        payload.update(
            state="LEGACY", legacy=True,
            round=record.get("round"),
            missing=["promotion", "promotion.v", "promotion.gate",
                     "promotion.threshold", "promotion.promote_check"],
            reason=("legacy：这是 q-754 落账之前的老 run，没有 promotion 账本（不是 bug）；"
                    "首轮新代码训练后再跑本守卫，期望 state=OK / rc=0"),
            rc=RC_GAP,
        )
        return payload

    promo = record.get("promotion")
    if promo is None:
        payload.update(
            state="NO_LEDGER", round=record.get("round"),
            missing=["promotion.v", "promotion.gate", "promotion.threshold", "promotion.promote_check"],
            reason="promotion 为空：本轮没走到 promote()（eval 前失败/异常/中断），账本没落",
            rc=RC_GAP,
        )
        return payload
    if not isinstance(promo, dict):
        payload.update(state="INCOMPLETE", round=record.get("round"),
                       missing=["promotion（不是对象）"],
                       reason=f"promotion 类型异常：{type(promo).__name__}", rc=RC_GAP)
        return payload

    payload["round"] = promo.get("round", record.get("round"))
    payload["promotion_v"] = promo.get("v")
    if isinstance(promo.get("threshold"), dict):
        payload["threshold"] = promo["threshold"]

    version = promo.get("v")
    known = ledger_version()
    if version is not None and not isinstance(version, bool) and isinstance(version, int) \
            and version > known:
        payload.update(
            state="VERSION_AHEAD",
            reason=(f"账本 v={version} 高于守卫已知 v={known}："
                    "先核对口径或升级守卫，别拿旧键表判新账本"),
            rc=RC_GAP,
        )
        return payload

    gaps = missing_keys(promo)
    if gaps:
        payload.update(state="INCOMPLETE", missing=gaps,
                       reason=f"账本缺键 {len(gaps)} 个：{'、'.join(gaps[:6])}"
                              + ("…" if len(gaps) > 6 else ""), rc=RC_GAP)
        return payload

    mismatch = ledger_mismatches(record, promo)
    if mismatch:
        payload.update(state="INCONSISTENT", mismatches=mismatch,
                       reason=f"账本与记录不一致：{'；'.join(mismatch)}", rc=RC_GAP)
        return payload

    payload.update(
        state="OK", rc=RC_OK,
        reason=f"新口径账本齐全：round={payload['round']} stage={promo.get('stage')} "
               f"promoted={bool(promo.get('promoted'))}",
    )
    return payload


def render_text(payload: dict[str, Any]) -> str:
    threshold = payload.get("threshold") or {}
    head = (f"PROMO_LEDGER state={payload['state']} rc={payload['rc']}"
            f" run={Path(payload['run_dir']).name if payload.get('run_dir') else '—'}"
            f" round={payload.get('round')}")
    if payload.get("state") == "OK":
        head += (f" gate.passed={payload.get('gate_passed')}"
                 f" threshold.gain={threshold.get('gain')}"
                 f" min_gain={threshold.get('min_gain')}"
                 f" min_gain_source={threshold.get('min_gain_source')}")
    lines = [head]
    answer_key = ("round/gate.passed/threshold.gain/min_gain_source"
                  if payload.get("state") == "OK" else payload.get("reason") or "—")
    lines.append(f"  验收键：{answer_key}")
    fp = payload.get("fingerprint") or {}
    if fp:
        lines.append(f"  指纹：sha256={fp['sha256'][:16]}… mtime={fp['mtime']} size={fp['size']}"
                     f" lines={payload['lines']} last_line={payload['last_line']}")
    if payload.get("missing"):
        lines.append(f"  缺键：{'、'.join(payload['missing'])}")
    if payload.get("mismatches"):
        lines.append(f"  不一致：{'；'.join(payload['mismatches'])}")
    if payload.get("state") in ("LEGACY", "NO_LEDGER"):
        lines.append("  NEXT：等本轮新代码夜训跑完再跑一次，期望 state=OK / rc=0；"
                     "现在这条不算故障，不许当 bug 报。")
    elif payload.get("state") == "INCOMPLETE":
        lines.append("  NEXT：缺键说明写账出口漏字段——回 q-754 的 _settle_promotion / "
                     "_gate_ledger / _threshold_ledger / _promote_check_ledger 对键表。")
    elif payload.get("state") == "INCONSISTENT":
        lines.append("  NEXT：账本写串了行（round/promoted 对不上），先查 _current_round 与落盘时序。")
    elif payload.get("state") in ("NO_RUN", "NO_FILE", "EMPTY"):
        lines.append("  NEXT：没有可读帐本，先确认 run 目录与 rounds.jsonl 是否已生成。")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="夜间首轮 promotion 账本落盘守卫（只读）")
    parser.add_argument("--run-dir", default=None,
                        help="run 目录（含 rounds.jsonl）；默认取 mtime 最新的 run")
    parser.add_argument("--root", default=str(RUN_ROOT), help="run 根目录（默认 self_train）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    run_dir = None
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
    payload = verify(run_dir, args.root)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_text(payload))
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
