r"""常驻监督：读心跳 / 轮次 / 控制 / 权重 MD5，按规则自动调参或熔断。

启动方式（只依赖标准库，不需要 torch）::

    .venv-qwen\Scripts\python.exe -m qwen_tuning.supervisor --run-dir <dir> --interval 30

单次试跑（只打印决策，不写 control.json / decisions.jsonl）::

    .venv\Scripts\python.exe -m qwen_tuning.supervisor --run-dir <dir> --once --dry-run

规则（每条决策都带 reason 和触发依据，写入 decisions.jsonl）：

- 冻结加档：最近 3 轮 adapter MD5 完全相同且未晋升 -> epochs+1（封顶 8），
  否则 grad_accum×2（封顶 32）。
- 退化降档：最近 2 轮综合分连续下降且累计 >0.05，或本轮 < 基准-0.10 ->
  lr 减半（最低 2e-5）；lr 到底再不行则 epochs=1。
- 持平微调：最近 2 轮分差 ≤0.01 且都低于基准 -> samples+4（封顶 64）。
- 晋升复位：最近一轮 promoted=true -> 复位默认 epochs=2/lr=1e-4/grad_accum=4/samples=12。
- 暴跌熔断：单轮 < 基准-0.20，或 rounds.jsonl 末尾连续 2 条带 error -> 暂停。
- 已暂停时只观察不决策；同类动作 5 分钟内不重复（去抖）。

幂等与冷却
----------
- 熔断以 ``round`` 为主键登记在 ``supervisor_state.json`` 的 ``fused_rounds``，
  同一轮后续巡检只写 ``skip`` 记录，不再产生第二条 fuse 决策。
- 人工/外部恢复（control_log 中非 supervisor 把 paused 改回 false）后写入
  ``cooldown`` 标记；冷却期内对同一轮及相邻轮（±1）不再熔断，冷却结束
  恢复正常判定。新字段仅追加在状态文件与 skip 记录里，旧字段结构不变。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from qwen_tuning import train_control

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "self_train"

DEBOUNCE_S = 300
MANUAL_COOLDOWN_S = 600
COOLDOWN_RADIUS = 1
FUSE_GAP = 0.20
DEGRADE_GAP = 0.10
DEGRADE_DROP = 0.05
FLAT_GAP = 0.01
LR_FLOOR = 2e-5
RESET_DEFAULTS = {"epochs": 2, "lr": 1e-4, "grad_accum": 4, "samples": 12}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _read_rounds(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "rounds.jsonl"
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
    return rows


def _score(row: dict[str, Any]) -> float | None:
    score = (row.get("score") or {}).get("score")
    return float(score) if isinstance(score, (int, float)) else None


class Supervisor:
    def __init__(self, args: argparse.Namespace | None = None,
                 run_dir: str | Path | None = None,
                 model_root: str | Path | None = None,
                 dry_run: bool | None = None,
                 cooldown_s: float | None = None,
                 debounce_s: float | None = None) -> None:
        self.args = args or argparse.Namespace()
        self.run_dir = train_control.resolve_run_dir(
            run_dir or getattr(self.args, "run_dir", None))
        self.model_root = Path(model_root) if model_root else MODEL_ROOT
        self.dry_run = bool(
            dry_run if dry_run is not None else getattr(self.args, "dry_run", False))
        self.cooldown_s = float(
            cooldown_s if cooldown_s is not None else MANUAL_COOLDOWN_S)
        self.debounce_s = float(
            debounce_s if debounce_s is not None else DEBOUNCE_S)
        self.state_path = train_control.supervisor_state_path(self.run_dir)
        self.state = self._load_state()
        self._backfill_fused_rounds()

    # ---------- 状态 ----------
    def _load_state(self) -> dict[str, Any]:
        return _read_json(self.state_path) or {}

    def _save_state(self, state: dict[str, Any]) -> None:
        state["pid"] = os.getpid()
        state["updated_at"] = now()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.state_path.parent),
                                   prefix=self.state_path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
            os.replace(tmp, self.state_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    # ---------- 幂等登记 / 冷却 ----------
    def _read_control_log(self) -> list[dict[str, Any]]:
        path = self.run_dir / "control_log.jsonl"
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
        return rows

    def _backfill_fused_rounds(self) -> None:
        """从历史 decisions.jsonl 回填已熔断轮次，重启后仍保持幂等。"""
        registry = self.state.setdefault("fused_rounds", {})
        if registry:
            return
        for d in train_control.read_decisions(self.run_dir, limit=500):
            if d.get("action") != "fuse" or d.get("round") is None:
                continue
            registry.setdefault(str(d["round"]), {
                "fused_at": d.get("at"),
                "reason": d.get("reason"),
            })

    def _sync_manual_cooldown(self, control: dict[str, Any], round_no: Any) -> None:
        """人工/外部把 paused 改回 false 后，为同轮及相邻轮登记一段冷却。"""
        log = self._read_control_log()
        if not log:
            return
        latest = log[-1]
        by = str(latest.get("by") or "")
        if by == "supervisor":
            return
        paused_change = (latest.get("changed") or {}).get("paused") or {}
        if paused_change.get("to") is not False:
            return
        version = int(control.get("version") or 0)
        if version <= int(self.state.get("cooldown_armed_version") or 0):
            return
        if control.get("paused"):
            return
        # 冷却锚定到最近一次被熔断的轮次；还没有熔断记录时用当前轮
        anchor = round_no
        registry = self.state.get("fused_rounds") or {}
        if registry:
            try:
                anchor = max(int(k) for k in registry)
            except (TypeError, ValueError):
                anchor = round_no
        until = datetime.now().astimezone() + timedelta(seconds=self.cooldown_s)
        self.state["cooldown"] = {
            "until": until.isoformat(timespec="seconds"),
            "round": anchor,
            "by": by,
        }
        self.state["cooldown_armed_version"] = version

    def _cooldown_active(self) -> bool:
        cd = self.state.get("cooldown")
        if not cd:
            return False
        try:
            return datetime.now().astimezone() < datetime.fromisoformat(str(cd["until"]))
        except Exception:  # noqa: BLE001
            return False

    def _in_cooldown_window(self, round_no: Any) -> bool:
        if not self._cooldown_active():
            return False
        anchor = (self.state.get("cooldown") or {}).get("round")
        if round_no is None or anchor is None:
            return True
        try:
            return abs(int(round_no) - int(anchor)) <= COOLDOWN_RADIUS
        except (TypeError, ValueError):
            return True

    def _fuse_guard(self, round_no: Any) -> str | None:
        """返回阻断原因；放行返回 None。只拦熔断，不动其它规则语义。"""
        registry = self.state.get("fused_rounds") or {}
        if round_no is not None and str(round_no) in registry:
            return "同轮已熔断，跳过重复熔断"
        if self._in_cooldown_window(round_no):
            return "人工覆盖冷却期内，暂不重复熔断"
        return None

    def _record_skip(self, decision: dict[str, Any], round_no: Any,
                     reason: str, control_before: dict[str, Any]) -> None:
        entry = {
            "at": now(),
            "round": round_no,
            "action": "skip",
            "reason": reason,
            "trigger": decision.get("trigger"),
            "params_before": control_before,
            "params_after": control_before,
            "suppressed": decision["action"],
        }
        if self.dry_run:
            print("[dry-run] 跳过：" + json.dumps(entry, ensure_ascii=False))
            return
        with train_control.decisions_path(self.run_dir).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ---------- 观测 ----------
    def _adapter_md5(self, round_no: Any) -> str:
        if round_no is None:
            return ""
        path = self.model_root / f"round_{int(round_no):02d}" / "adapter_model.safetensors"
        if not path.exists():
            return ""
        return hashlib.md5(path.read_bytes()).hexdigest()

    # ---------- 决策规则 ----------
    def _fuse(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        err_streak = 0
        for row in reversed(rounds):
            if row.get("error"):
                err_streak += 1
            else:
                break
        if err_streak >= 2:
            return {
                "action": "fuse",
                "reason": "连续异常，熔断待人工确认",
                "trigger": f"末尾连续 {err_streak} 轮带 error",
                "updates": {"paused": True},
            }
        last = rounds[-1]
        score = _score(last)
        base = last.get("baseline_score")
        if score is not None and isinstance(base, (int, float)) and score < base - FUSE_GAP:
            return {
                "action": "fuse",
                "reason": f"单轮暴跌 {score} < 基准 {base}-0.20，熔断待人工确认",
                "trigger": f"score={score} baseline={base}",
                "updates": {"paused": True},
            }
        return None

    def _reset(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        if rounds[-1].get("promoted"):
            return {
                "action": "reset",
                "reason": "本轮晋升，参数复位为默认值",
                "trigger": "promoted=true",
                "updates": dict(RESET_DEFAULTS),
            }
        return None

    def _freeze(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        recent = rounds[-3:]
        if len(recent) < 3:
            return None
        if any(r.get("promoted") for r in recent):
            return None
        hashes = [self._adapter_md5(r.get("round")) for r in recent]
        if not all(hashes) or len(set(hashes)) != 1:
            return None
        if int(control["epochs"]) < 8:
            new_epochs = min(8, int(control["epochs"]) + 1)
            updates = {"epochs": new_epochs}
            change = f"epochs {control['epochs']} → {new_epochs}"
        else:
            new_ga = min(32, int(control["grad_accum"]) * 2)
            updates = {"grad_accum": new_ga}
            change = f"grad_accum {control['grad_accum']} → {new_ga}"
        return {
            "action": "freeze_ramp",
            "reason": "权重连续 3 轮未变，样本信息量不足",
            "trigger": f"md5={hashes[0]}; rounds={[r.get('round') for r in recent]}",
            "updates": updates,
            "change": change,
        }

    def _degrade(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        recent = rounds[-2:]
        if len(recent) < 2:
            return None
        s1, s2 = _score(recent[0]), _score(recent[1])
        base = recent[-1].get("baseline_score")
        dropping = s1 is not None and s2 is not None and s1 > s2 and (s1 - s2) > DEGRADE_DROP
        below = s2 is not None and isinstance(base, (int, float)) and s2 < base - DEGRADE_GAP
        if not (dropping or below):
            return None
        parts = [f"退化降档：分数 {s1} → {s2}"]
        if dropping:
            parts.append("累计下降 >0.05")
        if below:
            parts.append("本轮低于基准 0.10")
        if float(control["lr"]) > LR_FLOOR:
            new_lr = max(LR_FLOOR, float(control["lr"]) / 2)
            updates = {"lr": new_lr}
            change = f"lr {control['lr']} → {new_lr:g}"
        else:
            updates = {"epochs": 1}
            change = "lr 已到底，epochs → 1"
            parts.append("lr 已达下限，epochs 降到 1")
        return {
            "action": "degrade",
            "reason": "；".join(parts),
            "trigger": f"score={s2} baseline={base}",
            "updates": updates,
            "change": change,
        }

    def _flat(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        recent = rounds[-2:]
        if len(recent) < 2:
            return None
        s1, s2 = _score(recent[0]), _score(recent[1])
        base = recent[-1].get("baseline_score")
        if s1 is None or s2 is None or not isinstance(base, (int, float)):
            return None
        if abs(s1 - s2) <= FLAT_GAP and s1 < base and s2 < base:
            new_samples = min(64, int(control["samples"]) + 4)
            if new_samples == int(control["samples"]):
                return None
            return {
                "action": "flat_sample",
                "reason": "最近两轮分差 ≤0.01 且都低于基准，加大采样",
                "trigger": f"scores={s1},{s2} baseline={base}",
                "updates": {"samples": new_samples},
                "change": f"samples {control['samples']} → {new_samples}",
            }
        return None

    def _decide(self, control: dict[str, Any], rounds: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not rounds:
            return None
        rules = (self._fuse, self._reset, self._freeze, self._degrade, self._flat)
        for rule in rules:
            candidate = rule(control, rounds)
            if candidate:
                return candidate
        return None

    # ---------- 去抖 ----------
    def _debounced(self, decision: dict[str, Any]) -> dict[str, Any] | None:
        action = decision["action"]
        last_at = self.state.get("last_decision_at")
        last_action = self.state.get("last_action")
        if last_action == action and last_at:
            if self._within_debounce(last_at):
                decision["debounced"] = True
                return None
        for d in train_control.read_decisions(self.run_dir, limit=200):
            if d.get("action") == action and d.get("at"):
                if self._within_debounce(d["at"]):
                    decision["debounced"] = True
                    return None
                break
        return decision

    def _within_debounce(self, stamp: str) -> bool:
        try:
            elapsed = (datetime.now().astimezone() - datetime.fromisoformat(stamp)).total_seconds()
            return elapsed < self.debounce_s
        except Exception:  # noqa: BLE001
            return False

    # ---------- 执行 ----------
    def _apply(self, decision: dict[str, Any], control_before: dict[str, Any], round_no: Any) -> None:
        if self.dry_run:
            print("[dry-run] 拟决策：" + json.dumps(decision, ensure_ascii=False))
            return
        res = train_control.apply(
            decision["updates"], by="supervisor", reason=decision["reason"], run_dir=self.run_dir,
        )
        entry = {
            "at": now(),
            "round": round_no,
            "action": decision["action"],
            "reason": decision["reason"],
            "trigger": decision["trigger"],
            "params_before": control_before,
            "params_after": res["control"],
        }
        with train_control.decisions_path(self.run_dir).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.state["last_decision_at"] = entry["at"]
        self.state["last_action"] = decision["action"]
        if decision["action"] == "fuse" and round_no is not None:
            registry = self.state.setdefault("fused_rounds", {})
            registry[str(round_no)] = {
                "fused_at": entry["at"],
                "reason": decision["reason"],
            }
        print(res["reply"], flush=True)

    def check(self) -> dict[str, Any]:
        control = train_control.load(self.run_dir)
        rounds = _read_rounds(self.run_dir)
        heartbeat = _read_json(self.run_dir / "heartbeat.json")
        decision: dict[str, Any] | None = None
        round_no = rounds[-1].get("round") if rounds else None
        if control.get("paused"):
            state = "paused_observe"
            print("已暂停：只观察不决策", flush=True)
        else:
            self._sync_manual_cooldown(control, round_no)
            decision = self._decide(control, rounds)
            if decision and decision["action"] == "fuse":
                guard = self._fuse_guard(round_no)
                if guard:
                    self._record_skip(decision, round_no, guard, control)
                    decision = None
                    state = "skip"
                else:
                    decision = self._debounced(decision)
                    if decision:
                        self._apply(decision, control, round_no)
                        state = decision["action"]
                    else:
                        state = "observe"
            elif decision:
                decision = self._debounced(decision)
                if decision:
                    self._apply(decision, control, round_no)
                    state = decision["action"]
                else:
                    state = "observe"
            else:
                state = "observe"
        persisted = dict(self.state)
        persisted.update({
            "state": state,
            "last_round_seen": round_no,
            "last_action": self.state.get("last_action"),
            "last_decision_at": self.state.get("last_decision_at"),
        })
        self._save_state(persisted)
        return {"state": state, "decision": decision, "control": control, "heartbeat": heartbeat}

    def loop(self, interval: float) -> int:
        print(f"supervisor watching {self.run_dir} interval={interval}s", flush=True)
        while True:
            self.check()
            time.sleep(interval)

    # ---------- CLI 手动干预 ----------
    def apply_manual(self, patch: dict[str, Any], by: str) -> dict[str, Any]:
        res = train_control.apply(patch, by=by, reason="人工/CLI 干预", run_dir=self.run_dir)
        print(res["reply"], flush=True)
        return res


def main() -> int:
    ap = argparse.ArgumentParser(description="自训练常驻监督")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印决策，不写 control/decisions")
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs=2, action="append", metavar=("KEY", "VALUE"), default=[])
    ap.add_argument("--by", default="supervisor-cli")
    args = ap.parse_args()

    sup = Supervisor(args)
    patch: dict[str, Any] = {}
    if args.pause:
        patch["paused"] = True
    if args.resume:
        patch["paused"] = False
    for key, value in args.set:
        patch[key] = value
    if patch:
        sup.apply_manual(patch, args.by)
        if not args.once:
            return 0
    if args.once:
        out = sup.check()
        print(json.dumps({k: out[k] for k in ("state", "decision")}, ensure_ascii=False))
        return 0
    return sup.loop(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
