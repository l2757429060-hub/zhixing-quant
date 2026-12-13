"""训练控制面：control.json 的唯一读写入口。

看板、微信网关、监督模块、自训练循环都通过本模块读写控制状态，
避免各处各自拼路径、各自解释字段。

约定
----
- 控制文件放在当前 run 目录下：``<run_dir>/control.json``；
  没有 run 目录时退化到 ``data/reports/qwen_tuning/self_train/control.json``。
- 字段（其余字段忽略，未知字段直接报错，防止拼错字段名静默失效）：

  ===========  ======  ==========================================
  paused       bool    暂停：循环在两轮之间停下等待
  epochs       int     1-8，训练轮数
  lr           float   1e-6 - 1e-3
  grad_accum   int     1-32
  min_gain     float   0 - 0.5，晋升所需最小增益
  samples      int     4-64，每轮老师采样条数
  ===========  ======  ==========================================

- 每次修改都会原子写入，并追加一条到 ``control_log.jsonl``（谁、什么时候、改了什么）。
- 读取用 :func:`load`，永远返回带默认值的完整字典，调用方不用自己补 None。
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"

DEFAULTS: dict[str, Any] = {
    "paused": False,
    "epochs": 2,
    "lr": 0.0001,
    "grad_accum": 4,
    "min_gain": 0.02,
    "samples": 12,
}

LIMITS: dict[str, tuple[float, float]] = {
    "epochs": (1, 8),
    "lr": (1e-6, 1e-3),
    "grad_accum": (1, 32),
    "min_gain": (0.0, 0.5),
    "samples": (4, 64),
}

INT_FIELDS = {"epochs", "grad_accum", "samples"}
FLOAT_FIELDS = {"lr", "min_gain"}

#: 允许出现在 control.json 里的键（除 DEFAULTS 外还有元信息）
META_FIELDS = {"updated_at", "updated_by", "reason", "round", "version"}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def latest_run() -> Path | None:
    """最近一次有 rounds.jsonl 的 run 目录。"""
    runs = [p for p in RUN_ROOT.glob("run_*") if p.is_dir()]
    if not runs:
        return None
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def resolve_run_dir(run_dir: str | Path | None = None) -> Path:
    if run_dir:
        return Path(run_dir)
    return latest_run() or RUN_ROOT


def control_path(run_dir: str | Path | None = None) -> Path:
    return resolve_run_dir(run_dir) / "control.json"


def decisions_path(run_dir: str | Path | None = None) -> Path:
    return resolve_run_dir(run_dir) / "decisions.jsonl"


def supervisor_state_path(run_dir: str | Path | None = None) -> Path:
    return resolve_run_dir(run_dir) / "supervisor_state.json"


def report_dir(run_dir: str | Path | None = None) -> Path:
    return resolve_run_dir(run_dir) / "reports"


def report_path(round_no: int, run_dir: str | Path | None = None) -> Path:
    return report_dir(run_dir) / f"round_{int(round_no):02d}.md"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def load(run_dir: str | Path | None = None) -> dict[str, Any]:
    """读控制状态，缺字段用默认值补齐。永不抛异常。"""
    state = dict(DEFAULTS)
    raw = _read_json(control_path(run_dir))
    for key in list(DEFAULTS) + sorted(META_FIELDS):
        if key in raw and raw[key] is not None:
            state[key] = raw[key]
    state["paused"] = bool(state.get("paused"))
    return state


def _coerce(field: str, value: Any) -> Any:
    if field == "paused":
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"1", "true", "yes", "on", "暂停", "停"}:
                return True
            if low in {"0", "false", "no", "off", "继续", "恢复", "跑"}:
                return False
            raise ValueError(f"paused 只认 true/false，收到 {value!r}")
        return bool(value)
    lo, hi = LIMITS[field]
    if field in INT_FIELDS:
        try:
            num = int(round(float(value)))
        except (TypeError, ValueError):
            raise ValueError(f"{field} 需要整数，收到 {value!r}") from None
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{field} 需要数字，收到 {value!r}") from None
    if num < lo or num > hi:
        raise ValueError(f"{field} 超出范围 [{lo}, {hi}]，收到 {num}")
    return num


def apply(
    updates: dict[str, Any],
    by: str = "unknown",
    reason: str = "",
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """改控制状态。返回 {ok, control, changed}；非法输入抛 ValueError。

    只接受 DEFAULTS 里的字段；``paused`` 也可以用 ``action`` 传
    （"pause"/"resume"）。
    """
    if not updates:
        raise ValueError("没有要修改的字段")
    target = resolve_run_dir(run_dir)
    state = load(target)
    changed: dict[str, Any] = {}
    incoming = dict(updates)

    action = str(incoming.pop("action", "") or "").strip().lower()
    if action in {"pause", "stop", "暂停"}:
        incoming["paused"] = True
    elif action in {"resume", "continue", "继续", "恢复"}:
        incoming["paused"] = False
    elif action:
        raise ValueError(f"未知 action: {action}")

    for key, value in incoming.items():
        if key not in DEFAULTS:
            raise ValueError(f"不支持的控制字段: {key}（可用：{'/'.join(DEFAULTS)}）")
        coerced = _coerce(key, value)
        if state.get(key) != coerced:
            changed[key] = {"from": state.get(key), "to": coerced}
        state[key] = coerced

    if not changed:
        return {"ok": True, "control": state, "changed": {}, "reply": "控制参数没变化，保持原样。"}

    state["updated_at"] = now()
    state["updated_by"] = by or "unknown"
    state["reason"] = reason or ""
    state["version"] = int(state.get("version") or 0) + 1
    _write_json_atomic(target / "control.json", state)
    _append_log(target, {"at": state["updated_at"], "by": state["updated_by"],
                         "reason": state["reason"], "changed": changed,
                         "version": state["version"]})
    return {"ok": True, "control": state, "changed": changed, "reply": describe(changed)}


def _append_log(run_dir: Path, entry: dict[str, Any]) -> None:
    path = run_dir / "control_log.jsonl"
    try:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass


def describe(changed: dict[str, Any]) -> str:
    if not changed:
        return "控制参数没变化。"
    parts = []
    for key, item in changed.items():
        parts.append(f"{key} {item['from']} → {item['to']}")
    return "已更新：" + "；".join(parts)


def summary_text(state: dict[str, Any] | None = None) -> str:
    """给微信/看板的一行中文摘要。"""
    s = state or load()
    paused = "暂停中" if s.get("paused") else "运行中"
    lines = [
        f"训练控制：{paused}",
        f"epochs={s.get('epochs')} · lr={s.get('lr')} · grad_accum={s.get('grad_accum')} · samples={s.get('samples')} · min_gain={s.get('min_gain')}",
    ]
    if s.get("updated_at"):
        lines.append(f"最后修改：{s['updated_at']} by {s.get('updated_by') or '-'}")
    return "\n".join(lines)


def read_decisions(run_dir: str | Path | None = None, limit: int = 30) -> list[dict[str, Any]]:
    path = decisions_path(run_dir)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows[-limit:][::-1]


def read_control_log(run_dir: str | Path | None = None, limit: int = 20) -> list[dict[str, Any]]:
    path = resolve_run_dir(run_dir) / "control_log.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows[-limit:][::-1]


if __name__ == "__main__":  # 手工查看/修改
    import argparse

    ap = argparse.ArgumentParser(description="查看或修改训练控制状态")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs=2, action="append", metavar=("KEY", "VALUE"), default=[])
    ap.add_argument("--by", default="cli")
    a = ap.parse_args()
    if a.pause or a.resume or a.set:
        patch: dict[str, Any] = {}
        if a.pause:
            patch["paused"] = True
        if a.resume:
            patch["paused"] = False
        for key, value in a.set:
            patch[key] = value
        print(apply(patch, by=a.by, run_dir=a.run_dir)["reply"])
    print(summary_text(load(a.run_dir)))
