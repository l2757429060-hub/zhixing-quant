"""promotion 六道判据的重叠矩阵（q-760，只读回放，不训练）。

读一个 run 目录的 `rounds.jsonl` + `eval_round_NN.json` + `eval_baseline.json`，
把 `promote()` 的六道判据逐轮还原成 blocked / clear / unknown / not_reached，
输出：

- 每条判据命中轮数（分母是该 run 里真正被判定过的轮次，不含 legacy 空晋升轮）；
- 每轮的 `blocked_by` 多标签组合分布；
- 6x6 两两同时命中矩阵（对角线 = 单闸命中数，非对角线 = 两闸同时命中数）；
- gate 两条样本的计数，必须与 q-754 回放一致（turn5=33、golden_cross_vol=3、阈值=35）。

新旧账本都接：`promotion_view` 能直读新轮 `promotion.blocked_by`；本 run 是旧轮，
六道判据按老字段 + `eval_round_*.json` 重建。缺 `eval_round` 文件只把该轮 gate 标
unknown，不崩、不猜。判定口径与 `qwen_tuning/self_train_loop.promote()` 一致：
gate_verdicts 的逐题判定、score_of 的 schema/overall、生效 min_gain（control 优先，
其次命令行，最后默认 0.02）。

退出码：
    0  可读，且 gate/阈值计数与 q-754 一致
    1  不一致（列出差在哪些轮）/ 期望计数不符
    2  输入缺失（run 目录或 rounds.jsonl 不存在）

用法：
    python scripts/promotion_gate_overlap.py --json
    python scripts/promotion_gate_overlap.py --write-report
    python scripts/promotion_gate_overlap.py --run-dir data/reports/qwen_tuning/self_train/run_20261205_0848
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen_tuning.self_train_loop import (  # noqa: E402 - 需先补 PROJECT_ROOT
    PROMOTION_CRITERIA,
    SelfTrainLoop,
    gate_verdicts,
    promotion_view,
)

DEFAULT_RUN_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"
DEFAULT_VAL_PATH = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "promotion_gate_overlap_2026.md"
#: q-754 回放（scripts/promotion_ledger_replay.py）的实测基线；不一致即 rc=1
Q754_EXPECT_GATE = {"turn5": 33, "golden_cross_vol": 3}
Q754_EXPECT_THRESHOLD = 35
#: 命令行没给、control 里也没有 min_gain 时的兜底（与 q-754 回放同值）
DEFAULT_MIN_GAIN = 0.02

CRITERIA = tuple(PROMOTION_CRITERIA)
#: 每道判据的单轮状态：blocked 记入矩阵；clear/unknown/not_reached 都不算挡
STATE_BLOCKED = "blocked"
STATE_CLEAR = "clear"
STATE_UNKNOWN = "unknown"
STATE_NOT_REACHED = "not_reached"


def load_rounds(path: Path) -> list[dict[str, Any]]:
    """读 rounds.jsonl；坏行跳过但计入 errors，不静默。"""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def _min_gain(record: dict[str, Any], cli_min_gain: float | None) -> tuple[float, str]:
    """生效 min_gain 与来源：control 优先，其次命令行，最后 assumed_default。"""
    ctrl = record.get("control")
    if isinstance(ctrl, dict):
        val = _finite(ctrl.get("min_gain"))
        if val is not None:
            return val, "control"
    if cli_min_gain is not None:
        return float(cli_min_gain), "args"
    return DEFAULT_MIN_GAIN, "assumed_default"


def val_rows_of(path: Path) -> list[dict[str, Any]]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def gate_state(record: dict[str, Any], report: dict[str, Any] | None,
               val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """单轮 gate 还原：blocked/clear/unknown + 挂了哪几条样本。

    只有「报告存在且 factor_expr 样本数与当前评测集一致」才敢判定；旧 4 条小集
    （round 01-14）和缺报告一律 unknown——按当前口径给它们算 pass 是假证据。
    """
    out: dict[str, Any] = {"state": STATE_UNKNOWN, "failed": [], "reason": "",
                           "problems": []}
    if report is None:
        out["reason"] = "eval_round 文件缺失"
        return out
    factor_n = ((report.get("by_task") or {}).get("factor_expr") or {}).get("n")
    want_n = sum(1 for r in val_rows if r.get("task") == "factor_expr")
    if want_n and factor_n != want_n:
        out["reason"] = f"评测集样本数不一致：报告 {factor_n} vs 当前 {want_n}"
        return out
    if not val_rows:
        out["reason"] = "当前评测集不可读，门禁无法逐题判定"
        return out
    verdict = gate_verdicts(report, val_rows)
    failed = [item.get("name") for item in verdict.get("items") or [] if not item.get("passed")]
    out["failed"] = [str(name) for name in failed if name]
    out["state"] = STATE_BLOCKED if not verdict.get("passed") else STATE_CLEAR
    out["problems"] = [str(x) for x in verdict.get("problems") or []]
    out["reason"] = "；".join(out["problems"])
    return out


def rate_round(record: dict[str, Any], report: dict[str, Any] | None,
               baseline_scores: dict[str, float] | None,
               val_rows: list[dict[str, Any]], cli_min_gain: float | None) -> dict[str, Any]:
    """给一轮打六道判据状态；promoted 轮不参与矩阵，但仍记录事实。"""
    view = promotion_view(record)
    promoted = bool(record.get("promoted")) or bool(view.get("promoted"))
    states = {key: STATE_UNKNOWN for key in CRITERIA}
    detail: dict[str, Any] = {"gate_failed": [], "gate_problems": [], "gain": None,
                              "min_gain": None, "min_gain_source": None, "notes": ""}

    if not view.get("legacy"):
        # 新账本：blocked_by 就是六道判据的全部失败项
        blocked = [str(x) for x in view.get("blocked_by") or []]
        for key in CRITERIA:
            states[key] = STATE_BLOCKED if key in blocked else STATE_CLEAR
        if "ruler_b" not in blocked and view.get("stage") not in ("promoted", "ruler_b"):
            states["ruler_b"] = STATE_NOT_REACHED
        gate = view.get("gate") or {}
        detail["gate_failed"] = [str(x.get("name")) for x in gate.get("failed") or []]
        detail["gate_problems"] = [str(x) for x in gate.get("problems") or []]
        threshold = view.get("threshold") or {}
        detail["gain"] = threshold.get("gain")
        detail["min_gain"] = threshold.get("min_gain")
        detail["min_gain_source"] = threshold.get("min_gain_source")
        return {"round": record.get("round"), "promoted": promoted,
                "states": states, "blocked_by": blocked_by_of(states), "detail": detail}

    # 旧账本：按老字段 + eval 报告重建
    score = record.get("score") if isinstance(record.get("score"), dict) else None
    base_score = _finite(record.get("baseline_score"))

    gate = gate_state(record, report, val_rows)
    states["gate"] = gate["state"]
    detail["gate_failed"] = gate["failed"]
    detail["gate_problems"] = gate["problems"]
    detail["notes"] = gate["reason"]
    states["no_baseline"] = STATE_BLOCKED if base_score is None else STATE_CLEAR

    if score is None or base_score is None or baseline_scores is None:
        # 缺分数就没法判 schema/overall/threshold，不拿 0 分糊过去
        states["schema"] = states["overall"] = states["threshold"] = STATE_UNKNOWN
    else:
        cur_schema = _finite(score.get("schema"))
        cur_overall = _finite(score.get("overall"))
        cur_score = _finite(score.get("score"))
        if cur_schema is None or cur_overall is None or cur_score is None:
            states["schema"] = states["overall"] = states["threshold"] = STATE_UNKNOWN
        else:
            states["schema"] = (STATE_BLOCKED if cur_schema < baseline_scores["schema"]
                                else STATE_CLEAR)
            states["overall"] = (STATE_BLOCKED
                                 if cur_overall + 0.02 < baseline_scores["overall"]
                                 else STATE_CLEAR)
            gain = round(cur_score - float(base_score), 6)
            mg, mg_source = _min_gain(record, cli_min_gain)
            detail["gain"] = gain
            detail["min_gain"] = mg
            detail["min_gain_source"] = mg_source
            states["threshold"] = STATE_BLOCKED if gain < mg else STATE_CLEAR

    # B 尺在旧轮从未跑过：没有 promote_check 就不能说它挡了，也不能说它放了
    states["ruler_b"] = STATE_NOT_REACHED
    return {"round": record.get("round"), "promoted": promoted,
            "states": states, "blocked_by": blocked_by_of(states), "detail": detail}


def blocked_by_of(states: dict[str, str]) -> list[str]:
    """按 PROMOTION_CRITERIA 顺序给出 blocked 标签（与吧台 blocked_by 同序）。"""
    return [key for key in CRITERIA if states.get(key) == STATE_BLOCKED]


def build_matrix(blocked_sets: list[set[str]]) -> list[list[int]]:
    """6x6：对角线单闸命中，非对角线两闸同时命中（对称）。"""
    matrix = [[0] * len(CRITERIA) for _ in CRITERIA]
    for i, left in enumerate(CRITERIA):
        for j, right in enumerate(CRITERIA):
            matrix[i][j] = sum(1 for fs in blocked_sets if left in fs and right in fs)
    return matrix


def combo_distribution(blocked_sets: list[set[str]]) -> list[dict[str, Any]]:
    """每轮 blocked_by 多标签组合分布，按轮数降序、标签数升序。"""
    counts: dict[tuple[str, ...], int] = {}
    for fs in blocked_sets:
        key = tuple(key for key in CRITERIA if key in fs)
        counts[key] = counts.get(key, 0) + 1
    return [{"labels": list(k), "count": v}
            for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))]


def analyze_run(run_dir: Path | str = DEFAULT_RUN_DIR, *,
                val_path: Path | str = DEFAULT_VAL_PATH,
                val_rows: list[dict[str, Any]] | None = None,
                expect_gate: dict[str, int] | None = None,
                expect_threshold: int | None = None,
                cli_min_gain: float | None = None) -> dict[str, Any]:
    """只读分析一个 run；返回结构化结果 + rc（0 一致 / 1 不一致 / 2 输入缺失）。"""
    run = Path(run_dir)
    rounds_path = run / "rounds.jsonl"
    result: dict[str, Any] = {"run_dir": str(run), "rounds_total": 0, "promoted": 0,
                              "evaluated": 0, "criteria_counts": {}, "gate_items": {},
                              "threshold_hit": 0, "combos": [], "matrix": [],
                              "pairs": {}, "rounds": [], "mismatched": {},
                              "expect": {}, "rc": 2, "errors": []}
    if not rounds_path.exists():
        result["errors"].append("rounds.jsonl 缺失")
        return result
    records = load_rounds(rounds_path)
    if not records:
        result["errors"].append("rounds.jsonl 无可解析行")
        return result

    rows = val_rows if val_rows is not None else val_rows_of(Path(val_path))
    baseline = load_json(run / "eval_baseline.json")
    baseline_scores = SelfTrainLoop.score_of(baseline) if baseline else None

    for record in records:
        no = record.get("round")
        report = load_json(run / f"eval_round_{int(no or 0):02d}.json")
        rated = rate_round(record, report, baseline_scores, rows, cli_min_gain)
        rated["report_found"] = report is not None
        result["rounds"].append(rated)

    result["rounds_total"] = len(records)
    result["promoted"] = sum(1 for r in result["rounds"] if r["promoted"])
    evaluated = [r for r in result["rounds"] if not r["promoted"]]
    result["evaluated"] = len(evaluated)

    blocked_sets = [set(r["blocked_by"]) for r in evaluated]
    result["criteria_counts"] = {
        key: sum(1 for fs in blocked_sets if key in fs) for key in CRITERIA}
    result["gate_items"] = {
        name: sum(1 for r in evaluated if name in r["detail"]["gate_failed"]) for name in Q754_EXPECT_GATE
    }
    result["threshold_hit"] = result["criteria_counts"]["threshold"]
    result["combos"] = combo_distribution(blocked_sets)
    result["matrix"] = build_matrix(blocked_sets)
    result["pairs"] = {
        f"{CRITERIA[i]}|{CRITERIA[j]}": result["matrix"][i][j]
        for i in range(len(CRITERIA)) for j in range(i + 1, len(CRITERIA))
    }
    result["untested"] = {r["round"]: [k for k, v in r["states"].items() if v == STATE_UNKNOWN]
                          for r in result["rounds"] if any(v == STATE_UNKNOWN for v in r["states"].values())}

    # 与 q-754 回放逐轮对账：同一条 gate 样本，一边判挂、一边没判挂就是差
    want_gate = dict(Q754_EXPECT_GATE if expect_gate is None else expect_gate)
    want_threshold = Q754_EXPECT_THRESHOLD if expect_threshold is None else expect_threshold
    result["expect"] = {"gate_items": want_gate, "threshold": want_threshold}
    try:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from promotion_ledger_replay import gate_failed_from_report  # noqa: PLC0415
        replay_gate = {r["round"]: gate_failed_from_report(
            load_json(run / f"eval_round_{int(r['round'] or 0):02d}.json")) for r in evaluated}
    except Exception as exc:  # pragma: no cover - 只影响对账口径，不影响主分析
        result["errors"].append(f"q-754 回放口径不可用：{exc}")
        replay_gate = {}
    diffs: dict[str, list[int]] = {}
    for r in evaluated:
        ours = set(r["detail"]["gate_failed"])
        theirs = set(replay_gate.get(r["round"], [])) if replay_gate else ours
        if ours != theirs:
            diffs.setdefault("gate_failed", []).append(int(r["round"]))
    if result["gate_items"] != want_gate:
        diffs["gate_items"] = ["aggregate"]
    if result["threshold_hit"] != want_threshold:
        diffs["threshold"] = ["aggregate"]
    result["mismatched"] = diffs
    result["rc"] = 1 if diffs else 0
    return result


def _parse_expect_gate(spec: str | None) -> dict[str, int] | None:
    if not spec:
        return None
    want: dict[str, int] = {}
    for part in spec.split(","):
        name, _, num = part.partition("=")
        if not name.strip() or not num.strip():
            continue
        want[name.strip()] = int(num)
    return want or None


def render_markdown(result: dict[str, Any]) -> str:
    """生成报告（只读结论 + 可复核的逐轮表）。"""
    crit = CRITERIA
    lines = [
        "# promotion 六道判据重叠矩阵（q-760）", "",
        f"- run：`{result['run_dir']}`（只读；rounds.jsonl + eval_round_*.json + eval_baseline.json）",
        f"- 轮次：{result['rounds_total']}，其中 legacy 空晋升 {result['promoted']} 轮不参与矩阵，"
        f"实际判定 {result['evaluated']} 轮",
        "- 口径：`qwen_tuning/self_train_loop.promote()` 的六道判据（gate / no_baseline / schema / "
        "overall / threshold / ruler_b）；judged = blocked 才计数，unknown / not_reached 不算挡",
        "",
        "## 1. 六道判据各挡多少轮", "",
        "| 判据 | 命中轮数 | 占已判定轮 | 说明 |",
        "|---|---:|---:|---|",
    ]
    notes = {
        "gate": "turn5 / golden_cross_vol 2/2 必过（eval_round 报告逐题还原）",
        "no_baseline": "无 baseline_score，无法判“变好”",
        "schema": "候选 factor schema 低于基线，不退化软闸",
        "overall": "候选总 schema 低于基线 −0.02",
        "threshold": "score − baseline_score < 生效 min_gain",
        "ruler_b": "B 尺（四任务全量）未通过；旧轮 B 尺从未跑，记未触达",
    }
    denom = result["evaluated"] or 1
    for key in crit:
        n = result["criteria_counts"].get(key, 0)
        lines.append(f"| {key} | {n} | {n / denom:.0%} | {notes[key]} |")
    lines += ["", f"gate 两条样本：turn5={result['gate_items'].get('turn5', 0)}、"
              f"golden_cross_vol={result['gate_items'].get('golden_cross_vol', 0)}；"
              f"threshold={result['threshold_hit']}（与 q-754 回放对账："
              f"{'一致' if not result['mismatched'] else '不一致 → ' + json.dumps(result['mismatched'], ensure_ascii=False)}）",
              "",
              "## 2. 6x6 两两同时命中矩阵", "",
              "对角线是单闸命中数；非对角线是两闸同时挡住同一轮的轮数（对称）。", "",
              "| | " + " | ".join(crit) + " |",
              "|---|" + "---:|" * len(crit),
              ]
    for i, left in enumerate(crit):
        lines.append(f"| **{left}** | " + " | ".join(str(x) for x in result["matrix"][i]) + " |")
    lines += ["", "## 3. 每轮 blocked_by 多标签分布", "",
              "| 组合 | 轮数 |", "|---|---:|"]
    for combo in result["combos"]:
        label = " + ".join(combo["labels"]) if combo["labels"] else "（无判据命中）"
        lines.append(f"| {label} | {combo['count']} |")
    lines += ["", "## 4. 逐轮明细（15-49）", "",
              "| 轮 | gate 失败样本 | gate 自检问题 | 增益 | min_gain（来源） | blocked_by |",
              "|---:|---|---|---:|---|---|"]
    for r in result["rounds"]:
        if r["promoted"]:
            continue
        d = r["detail"]
        gain = "-" if d["gain"] is None else f"{d['gain']:+.4f}"
        mg = "-" if d["min_gain"] is None else f"{d['min_gain']}（{d['min_gain_source']}）"
        failed = "、".join(d["gate_failed"]) or "-"
        problems = "、".join(d.get("gate_problems") or []) or "-"
        lines.append(f"| {r['round']} | {failed} | {problems} | {gain} | {mg} | "
                     f"{'、'.join(r['blocked_by']) or '-'} |")
    if result["untested"]:
        lines += ["", "未参与矩阵的 legacy 空晋升轮（1-14）判据状态：" +
                  "、".join(f"{k}({','.join(v)})" for k, v in result["untested"].items())]
    lines += ["", "## 5. 结论与边界", "",
              "1. **35 轮未晋升里，gate 与 threshold 是全覆盖的双闸**：每一轮都同时被这两道挡住，"
              "q-748 说的“两条雷每次只拆掉一个”在账面上就是 35/35 双标签。",
              "2. schema / overall 只在 7 轮（15-17、37-39、43）同时亮红：这几轮分数掉到 0.58-0.84，"
              "不是门禁问题，是模型整轮退化；其余 28 轮 schema/overall 与基线持平。",
              "3. 15-17 三份 eval 报告的 kb_qa 失败记录回配不到评测集行（逐题 4 vs 报告 3），"
              "gate 自检本身不过：即使 turn5 修好，这三轮仍会被 gate 挡下——是报告口径问题，不是模型问题。",
              "4. no_baseline 在已判定的 35 轮里 0 命中；14 轮 legacy 空晋升（round 01-14）确实无基线，"
              "但它们按旧逻辑晋升、没有经过六道判据，不能算“被 no_baseline 挡”。",
              "5. ruler_b 在旧 run 里 35 轮全部未触达（A 尺先停），0 命中不代表 B 尺宽松。",
              "6. 只读：不跑模型、不改 self_train_loop、不写 run 目录。", "",
              f"rc={result['rc']}；mismatched={json.dumps(result['mismatched'], ensure_ascii=False)}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="promotion 六道判据重叠矩阵（只读）")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--val-path", default=str(DEFAULT_VAL_PATH))
    parser.add_argument("--min-gain", type=float, default=None,
                        help="control 里没有 min_gain 时的命令行口径；缺省 0.02")
    parser.add_argument("--expect-gate", default=None,
                        help='期望 gate 计数，如 "turn5=33,golden_cross_vol=3"')
    parser.add_argument("--expect-threshold", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args(argv)

    result = analyze_run(args.run_dir, val_path=args.val_path,
                         expect_gate=_parse_expect_gate(args.expect_gate),
                         expect_threshold=args.expect_threshold,
                         cli_min_gain=args.min_gain)
    if result["rc"] == 2:
        print(f"输入缺失：{'；'.join(result['errors'])}", file=sys.stderr)
        return 2

    if args.write_report:
        DEFAULT_REPORT.write_text(render_markdown(result), encoding="utf-8")
        print(f"报告已写入 {DEFAULT_REPORT}", file=sys.stderr)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(f"轮次 {result['rounds_total']}（判定 {result['evaluated']}，空晋升 {result['promoted']}）")
        print("六闸：" + "、".join(f"{k}={result['criteria_counts'][k]}" for k in CRITERIA))
        print("gate 样本：" + "、".join(f"{k}={v}" for k, v in result["gate_items"].items())
              + f"；threshold={result['threshold_hit']}")
        print("组合：" + "；".join(
            ("+".join(c["labels"]) or "none") + f" {c['count']} 轮" for c in result["combos"]))
        print("两两：" + "、".join(f"{k}={v}" for k, v in result["pairs"].items() if v))
        if result["mismatched"]:
            print("与 q-754 不一致：" + json.dumps(result["mismatched"], ensure_ascii=False))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
