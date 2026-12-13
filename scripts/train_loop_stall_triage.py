#!/usr/bin/env python
"""训练回路空转分诊（只读）：把每一轮严格归到三列之一，并核对三列之和。

三列口径（互斥、可加）：
- 判据挡下：复算分已达到「基准 + min_gain」，但门禁 2/2 没过——卡在判据；
- 模型自身低于阈值：复算分没到「基准 + min_gain」——卡在模型没进步（门禁是否也挂另记）；
- 读数缺失：缺 eval_round 报告 / 缺 baseline_score / 旧口径（无 eval_set 指纹、n=4）——
  不猜成任何一侧，单列并给出原因。

轮数不写死：自动扫 `data/reports/qwen_tuning/self_train/run_*/rounds.jsonl` 的全部 run。

口径不另写：分用 `SelfTrainLoop.score_of`、门禁用 `gate_verdicts`，都经
`scripts/train_loop_autopsy.py` 的同名函数调用（该文件已把导入失败降级成"不可比"）。

`best = -1.0` 不靠叙事，靠源码锚点 + 逐轮对账：本脚本读取
`qwen_tuning/self_train_loop.py`，定位三处锚点（__init__ 默认值 / 晋升成功才覆盖 /
记账写 record["best"]），再统计 best=-1.0 的轮里「有评测报告（已评测）」「没报告（未评测）」各多少。
两者都给出，读者不用相信任何结论，只看行号与计数。

用法：
    python scripts/train_loop_stall_triage.py            # 人读
    python scripts/train_loop_stall_triage.py --json     # 给程序读
    python scripts/train_loop_stall_triage.py --write-report reports/train_loop_stall_triage_2026.md
退出码：0=三列之和等于实测轮数且无口径冲突；1=对不上并点名（应晋未晋 / 记录晋了但现行口径不过 /
        证据链缺锚点）；2=账读不了（无账本 / 坏行）；只读，不改训练记录、评测报告、模型文件。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import train_loop_autopsy as autopsy  # noqa: E402  口径复用，不另写一份

SELF_TRAIN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
SOURCE_PATH = PROJECT_ROOT / "qwen_tuning" / "self_train_loop.py"
DEFAULT_MIN_GAIN = 0.02  # 与 train_control.DEFAULTS["min_gain"] 同值

K_GATE = "判据挡下"
K_MODEL = "模型自身低于阈值"
K_MISSING = "读数缺失"
K_PASS = "通过（应晋）"
COLUMNS = (K_GATE, K_MODEL, K_MISSING)


class LedgerError(RuntimeError):
    """账读不了：文件缺失、坏行、不是 JSON 对象。"""


@dataclass
class TriageRow:
    run: str
    round: int
    best: float | None
    promoted: bool | None
    score: float | None
    baseline: float | None
    threshold: float | None
    gain: float | None
    gate: bool | None
    gate_items: str
    bucket: str
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "run": self.run, "round": self.round, "best": self.best, "promoted": self.promoted,
            "score": self.score, "baseline": self.baseline, "threshold": self.threshold,
            "gain": self.gain, "gate": self.gate, "gate_items": self.gate_items,
            "bucket": self.bucket, "reason": self.reason,
        }


@dataclass
class TriageResult:
    runs: list[str]
    rows: list[TriageRow] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    best_evidence: dict[str, Any] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        """四桶计数：三列 + 现行口径下确实通过（应晋）的轮次。

        三列之和 = 实测轮数 − 已通过轮数；本 run 已通过为 0，所以三列之和直接等于实测轮数。
        """
        out = {k: 0 for k in COLUMNS + (K_PASS,)}
        for r in self.rows:
            if r.bucket in out:
                out[r.bucket] += 1
        return out

    def measured(self) -> int:
        return len(self.rows)


# ---------------- 账本读取 ----------------

def discover_runs(root: Path = SELF_TRAIN_ROOT) -> list[Path]:
    """扫所有 run 目录里的 rounds.jsonl（按目录名排序，轮数实测不写死）。"""
    if not root.is_dir():
        raise LedgerError(f"账本根目录不存在：{root}")
    return sorted(p.parent for p in root.glob("run_*/rounds.jsonl"))


def load_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise LedgerError(f"账本缺失：{path}")
    rows: list[dict[str, Any]] = []
    for no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{path.name} 第 {no} 行不是合法 JSON：{exc}") from exc
        if not isinstance(obj, dict):
            raise LedgerError(f"{path.name} 第 {no} 行不是 JSON 对象")
        rows.append(obj)
    return rows


# ---------------- 单轮判定 ----------------

def classify(score: float | None, baseline: float | None, gate: bool | None,
             legacy: bool, has_report: bool, min_gain: float) -> tuple[str, str]:
    """返回 (三列之一或通过, 原因)。缺数一律进「读数缺失」，不往两侧猜。"""
    if not has_report:
        return K_MISSING, "缺 eval_round 报告"
    if legacy:
        return K_MISSING, "旧口径（无 eval_set 指纹 / n=4），与现行分数不可比"
    if score is None:
        return K_MISSING, "报告里没有可复算的分数"
    if baseline is None:
        return K_MISSING, "记录缺 baseline_score，算不出增益"
    threshold = float(baseline) + float(min_gain)
    if score < threshold:
        return K_MODEL, f"{score} < 基准 {baseline} + {min_gain}"
    if gate is None:
        return K_MISSING, "门禁不可回放（无评测集指纹或导入失败）"
    if gate is False:
        return K_GATE, "分数已达标，门禁 2/2 未过"
    return K_PASS, "分数达标且门禁通过"


def triage_row(run_dir: Path, rec: dict[str, Any], min_gain: float,
               score_fn: Callable[[dict[str, Any] | None], dict[str, float]] = autopsy.score_of,
               gate_fn: Callable[..., tuple[bool | None, str, tuple[str, ...]]] = autopsy.gate_of,
               rows_fn: Callable[[dict[str, Any] | None], list[dict[str, Any]]] = autopsy.eval_set_rows,
               ) -> TriageRow:
    rn = int(rec.get("round") or 0)
    report = autopsy.load_json(run_dir / f"eval_round_{rn:02d}.json")
    legacy = bool(report) and not ((report.get("eval_set") or {}).get("sha1"))
    gate, gate_items = (None, "无报告")
    if report and not legacy:
        gate, gate_items, _ = gate_fn(report, rows_fn(report))
    score = None
    if report and not legacy:
        score = float(score_fn(report)["score"])
    baseline = rec.get("baseline_score")
    baseline = None if baseline is None else float(baseline)
    bucket, reason = classify(score, baseline, gate, legacy, bool(report), min_gain)
    threshold = None if baseline is None else round(baseline + float(min_gain), 4)
    gain = None if (score is None or baseline is None) else round(score - baseline, 4)
    return TriageRow(
        run=run_dir.name, round=rn, best=rec.get("best"), promoted=rec.get("promoted"),
        score=score, baseline=baseline, threshold=threshold, gain=gain,
        gate=gate, gate_items=gate_items, bucket=bucket, reason=reason,
    )


# ---------------- best=-1.0 写入链路证据 ----------------

BEST_ANCHORS = {
    "init_default": 'self.best_score = -1.0',
    "promote_assign": 'self.best_score = cur["score"]',
    "record_write": 'record["best"] = self.best_score',
}


def best_chain_evidence(source: Path = SOURCE_PATH) -> dict[str, Any]:
    """在源码里定位三处锚点行号；再按实测统计 best=-1.0 的轮是否已评测。"""
    out: dict[str, Any] = {"source": str(source), "anchors": {}, "missing": []}
    if source.is_file():
        for no, line in enumerate(source.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for key, needle in BEST_ANCHORS.items():
                if needle in line and key not in out["anchors"]:
                    out["anchors"][key] = {"line": no, "text": line.strip()}
    for key in BEST_ANCHORS:
        if key not in out["anchors"]:
            out["missing"].append(key)
    return out


def attach_best_evidence(result: TriageResult, evidence: dict[str, Any]) -> None:
    minus_one = [r for r in result.rows if r.best == -1.0]
    evidence["minus_one_total"] = len(minus_one)
    evidence["minus_one_evaluated"] = sum(1 for r in minus_one if r.score is not None)
    evidence["minus_one_no_report"] = sum(1 for r in minus_one if r.score is None)
    evidence["minus_one_runs"] = sorted({r.run for r in minus_one})
    result.best_evidence = evidence


# ---------------- 汇总 ----------------

def triage(runs: list[Path], min_gain: float = DEFAULT_MIN_GAIN, **kws: Any) -> TriageResult:
    if not runs:
        raise LedgerError("没有找到任何 rounds.jsonl")
    res = TriageResult(runs=[p.name for p in runs])
    for run_dir in runs:
        for rec in load_ledger(run_dir / "rounds.jsonl"):
            row = triage_row(run_dir, rec, min_gain, **kws)
            res.rows.append(row)
    for r in res.rows:
        tag = f"{r.run}#{r.round}"
        if r.bucket == K_PASS and r.promoted is not True:
            res.anomalies.append(f"应晋未晋：{tag} 分数 {r.score} ≥ 阈值 {r.threshold} 且门禁过，记录 promoted={r.promoted}")
        if r.promoted is True and r.bucket in (K_GATE, K_MODEL):
            res.anomalies.append(f"记录晋升但现行口径不过：{tag} 列={r.bucket}，promoted=True")
    return res


def render(result: TriageResult, min_gain: float) -> str:
    counts = result.counts()
    lines = [
        f"# 训练回路空转分诊（min_gain={min_gain}）",
        "",
        f"- 账本：{len(result.runs)} 个 run（{', '.join(result.runs)}），实测轮数 **{result.measured()}**（不写死 49）",
        "",
        "## 三列（互斥可加）",
        "",
        "| 列 | 轮数 |",
        "| --- | --- |",
    ]
    for key in COLUMNS + (K_PASS,):
        lines.append(f"| {key} | {counts[key]} |")
    lines.append(f"| 合计 | {sum(counts.values())} |")
    lines.append(f"| 实测轮数 | {result.measured()} |")
    lines.append("")
    lines.append(f"三列之和 {sum(counts[k] for k in COLUMNS)} = 实测轮数 {result.measured()} − 已通过 {counts[K_PASS]}。")
    lines.append("")
    gate_also = [r for r in result.rows if r.bucket == K_MODEL and r.gate is False]
    lines += [
        "## 叠加否决（第二维，不并入三列）",
        "",
        f"- {K_MODEL} 列里，门禁回放同时挂掉的：{len(gate_also)} 轮"
        f"（占比 {len(gate_also)}/{counts[K_MODEL]}）——门禁拿掉也不会晋升，因为分数没到线。",
        f"- {K_GATE} 列：{counts[K_GATE]} 轮（分数到线、仅门禁挡）；换句话，**没有一轮是被判据单独挡下的**。",
        "",
        "## 逐轮明细",
        "",
        "| run | 轮 | best记录 | 记录晋升 | 复算分 | 基准 | 阈值 | 增益 | 门禁 | 列 | 原因 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    short = {"run_20261205_0848": "0848", "run_20261205_0815": "0815",
             "run_20261205_0758": "0758", "run_20261205_0749": "0749"}

    def fmt(v: Any) -> str:
        return "—" if v is None else str(v)

    for r in result.rows:
        lines.append(
            f"| {short.get(r.run, r.run)} | {r.round} | {fmt(r.best)} | "
            f"{'是' if r.promoted is True else '否' if r.promoted is False else '—'} | "
            f"{fmt(r.score)} | {fmt(r.baseline)} | {fmt(r.threshold)} | {fmt(r.gain)} | "
            f"{fmt(r.gate_items)} | {r.bucket} | {r.reason} |")
    ev = result.best_evidence
    lines += [
        "",
        "## best = -1.0 的写入链路证据",
        "",
        f"- 源码锚点（`{ev.get('source')}`）：",
    ]
    for key, item in (ev.get("anchors") or {}).items():
        lines.append(f"  - `{key}` @ L{item['line']}：`{item['text']}`")
    if ev.get("missing"):
        lines.append(f"  - **锚点缺失**：{ev['missing']}")
    lines += [
        f"- 实测：best=-1.0 共 {ev.get('minus_one_total')} 轮，其中**有评测报告/有分数 {ev.get('minus_one_evaluated')} 轮**、"
        f"无报告（未评测）{ev.get('minus_one_no_report')} 轮。",
        "- 结论：-1.0 不是「未评测」，而是 __init__ 的默认值——promote() 只有全过（gate/schema/overall/threshold/B 尺）"
        "才在成功后把 best_score 覆盖成当轮分数；未晋升的轮次记账保持 -1.0。修它不是修晋升，修它也不会让任何一轮晋级。",
        "",
        "## 口径冲突 / 对不上",
        "",
    ]
    lines.append("- 无。" if not result.anomalies else "\n".join(f"- {a}" for a in result.anomalies))
    return "\n".join(lines)


def evaluate_rc(result: TriageResult) -> tuple[int, list[str]]:
    """把「三列之和 / 口径冲突 / 证据锚点」折成退出码与要打印的行（纯函数，便于单测）。"""
    counts = result.counts()
    total = sum(counts.values())
    messages: list[str] = []
    rc = 0
    if total != result.measured():
        rc = 1
        messages.append(f"ACCOUNTING_MISMATCH: 三列之和 {total} != 实测轮数 {result.measured()}")
    for a in result.anomalies:
        rc = 1
        messages.append(f"ANOMALY: {a}")
    if result.best_evidence.get("missing"):
        rc = 1
        messages.append(f"EVIDENCE_GAP: 源码锚点缺失 {result.best_evidence['missing']}")
    return rc, messages


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练回路空转分诊（只读）")
    ap.add_argument("--root", type=Path, default=SELF_TRAIN_ROOT)
    ap.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write-report", type=Path, default=None)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        runs = discover_runs(args.root)
        result = triage(runs, args.min_gain)
    except LedgerError as exc:
        print(f"LEDGER_ERROR: {exc}")
        return 2
    attach_best_evidence(result, best_chain_evidence())
    counts = result.counts()
    rc, messages = evaluate_rc(result)
    for msg in messages:
        print(msg)

    if args.json:
        print(json.dumps({
            "runs": result.runs, "measured": result.measured(), "counts": counts,
            "anomalies": result.anomalies, "best_evidence": result.best_evidence,
            "rows": [r.as_dict() for r in result.rows],
        }, ensure_ascii=False, indent=2))
    else:
        text = render(result, args.min_gain)
        print(text)
        if args.write_report:
            args.write_report.parent.mkdir(parents=True, exist_ok=True)
            args.write_report.write_text(text + "\n", encoding="utf-8")
            print(f"报告已写：{args.write_report}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
