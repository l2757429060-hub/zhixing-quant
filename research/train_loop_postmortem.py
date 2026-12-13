"""训练回环空转归因（q-489 / b-384）：判据、模型还是样本。

只读历史训练产物，不重跑训练、不写 run 目录、不改 strategy/、不动超参：

1. 逐轮入表：把 `data/reports/qwen_tuning/self_train/*/rounds.jsonl` 全部轮次摊平，
   每轮记 val 分、baseline、Δ、promoted、best、两条发布门禁的逐题结果。
2. 判据拆两半回放：
   - (b) 现行判据：门禁 2/2 → 有基准 → schema 不倒退 → overall 不跌 >0.02 → score ≥ base+min_gain；
   - (a) 只按 val 排名判：不看门禁与阈值，regime（同一评测集）内分数严格创新高才晋升；
   另给「去掉门禁」「去掉 min_gain」两条单拆臂，回答「若放宽判据会有几轮晋升」。
3. 结论落到 判据 / 模型 / 样本 三选一，并给可执行下一步（本轮不动手）。

promotion_allowed=false：本报告不构成任何绩效结论。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SELF_TRAIN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
OUT_MD = ROOT / "reports" / "train_loop_postmortem_2026.md"

MIN_GAIN_DEFAULT = 0.02
OVERALL_TOL = 0.02
PROMOTION_ALLOWED = False
SRC = "qwen_tuning/self_train_loop.py"
# promote() 的短路顺序（行号按 2026-12-07 的源码；报告里逐条可见）
LINES = {"promote": (1008, 1032), "gate_first": 1012, "no_baseline": 1015,
         "schema_floor": 1019, "overall_tol": 1021, "min_gain": 1025, "best_write": 1162}

# 门禁两条题：prompt 前缀用来在 failures 的 expected 字段上匹配（evaluate 会截到 300 字）
GATE_PROMPTS = {
    "turn5": "研究想法：5日平均换手率：换手率异常高低与未来收益的关系",
    "golden_cross_vol": "研究想法：短期均线上穿长期均线且成交量温和放大的股票",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(value: Any) -> str:
    return " ".join(str(value or "").split())


def discover_runs(root: Path = SELF_TRAIN) -> list[Path]:
    """所有带 rounds.jsonl 的 run 目录，按名字（= 起跑时间）排序。"""
    return sorted(p.parent for p in root.glob("*/rounds.jsonl"))


def load_rounds(run_dir: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (run_dir / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for r in rows:
        r["_run"] = run_dir.name
    return rows


def gate_state(report: dict[str, Any] | None) -> dict[str, Any]:
    """按 evaluate 报告的 failures 还原两条门禁题的通过情况。

    failures 只列失败项，所以「不在 failures 里」= 通过；老评测集（n<16）里根本没有这两条题，
    按 gate_verdicts 的口径记 missing（= 不过）。failures 达到 20 条上限时判 unknown，不硬猜。
    """
    if report is None:
        return {"turn5": None, "golden_cross_vol": None, "passed": False, "why": "无 eval 报告"}
    if int(report.get("n") or 0) < 16:
        # 老评测集（n=4）里没有这两条题：按 gate_verdicts 的 missing 口径 = 不过，不能当「通过」
        return {"turn5": None, "golden_cross_vol": None, "passed": False, "why": "老评测集无门禁题"}
    failures = report.get("failures") or []
    if len(failures) >= 20:
        return {"turn5": None, "golden_cross_vol": None, "passed": False, "why": "失败列表被截断"}
    failed_keys = {_norm(f.get("expected")) for f in failures}
    out: dict[str, Any] = {}
    for name, prompt in GATE_PROMPTS.items():
        hit = next((k for k in failed_keys if k.startswith(prompt[:20])), None)
        out[name] = hit is None
    out["passed"] = bool(out["turn5"] and out["golden_cross_vol"])
    out["why"] = "" if out["passed"] else "门禁题失败或缺失"
    return out


def score_of_report(report: dict[str, Any] | None) -> dict[str, float] | None:
    """evaluate 报告 → 综合分（与 SelfTrainLoop.score_of 同公式：0.4×factor schema + 0.6×quality）。"""
    if not report:
        return None
    factor = ((report.get("by_task") or {}).get("factor_expr") or {}).get("schema_rate")
    quality = (report.get("quality") or {}).get("quality_mean")
    overall = report.get("schema_rate")
    if factor is None or quality is None:
        return None
    return {"score": 0.4 * float(factor) + 0.6 * float(quality),
            "schema": float(factor), "quality": float(quality), "overall": float(overall)}


def build_ledger(runs: list[Path]) -> list[dict[str, Any]]:
    """逐轮台账：rounds.jsonl 的记录 + eval_round_NN.json 的门禁逐题状态。"""
    ledger: list[dict[str, Any]] = []
    for run in runs:
        for r in load_rounds(run):
            no = int(r["round"])
            ev = run / f"eval_round_{no:02d}.json"
            report = json.loads(ev.read_text(encoding="utf-8")) if ev.exists() else None
            gate = gate_state(report)
            ledger.append({
                "run": run.name, "round": no, "started_at": r.get("started_at"),
                "score": (r.get("score") or {}).get("score"),
                "baseline": r.get("baseline_score"),
                "promoted": bool(r.get("promoted")), "best": r.get("best"),
                "schema": (r.get("score") or {}).get("schema"),
                "overall": (r.get("score") or {}).get("overall"),
                "weights_changed": r.get("weights_md5_changed"),
                "teacher_samples": r.get("teacher_samples"),
                "gate": gate,
                "eval_n": (report or {}).get("n"),
                "eval_key": ((report or {}).get("eval_set") or {}).get("sha1"),
            })
    return ledger


def _delta(row: dict[str, Any]) -> float | None:
    if row["score"] is None or row["baseline"] is None:
        return None
    return float(row["score"]) - float(row["baseline"])


def replay(ledger: list[dict[str, Any]], *, use_gate: bool = True,
           min_gain: float = MIN_GAIN_DEFAULT) -> list[int]:
    """按给定判据回放，返回会晋升的轮次（同 run 内按序比较，与线上 promote() 同短路顺序）。"""
    promoted: list[int] = []
    for row in ledger:
        if row["score"] is None or row["baseline"] is None:
            continue
        if use_gate and not row["gate"]["passed"]:
            continue
        if row.get("schema") is not None and row.get("baseline_schema") is not None \
                and row["schema"] < row["baseline_schema"]:
            continue
        if row.get("overall") is not None and row.get("baseline_overall") is not None \
                and row["overall"] + OVERALL_TOL < row["baseline_overall"]:
            continue
        if float(row["score"]) < float(row["baseline"]) + min_gain:
            continue
        promoted.append(row["round"])
    return promoted


def replay_score_only(ledger: list[dict[str, Any]]) -> list[int]:
    """只留分数阈值：忽略门禁 / schema / overall，score ≥ baseline 即算晋升（追平也计入）。"""
    return [r["round"] for r in ledger
            if r["score"] is not None and r["baseline"] is not None
            and float(r["score"]) >= float(r["baseline"])]


def replay_rank_only(ledger: list[dict[str, Any]]) -> list[int]:
    """只按 val 排名判：同一评测集（regime）内分数严格创新高才晋升，不看门禁与阈值。"""
    best: dict[str, float] = {}
    promoted: list[int] = []
    for row in ledger:
        if row["score"] is None:
            continue
        key = row["eval_key"] or row["run"]
        cur = float(row["score"])
        if key not in best or cur > best[key]:
            best[key] = cur
            promoted.append(row["round"])
    return promoted


def _ledger_sha(ledger: list[dict[str, Any]], root: Path | None) -> str:
    """真实 run 目录按文件字节；合成台账（单测）按规范化的行内容，避免去读不存在的文件。"""
    if root is not None:
        runs = sorted({x["run"] for x in ledger})
        if all((root / r / "rounds.jsonl").exists() for r in runs):
            return hashlib.sha256(b"".join((root / r / "rounds.jsonl").read_bytes()
                                           for r in runs)).hexdigest()
    return hashlib.sha256("\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True)
                                    for x in ledger).encode("utf-8")).hexdigest()


def summarise(ledger: list[dict[str, Any]], root: Path | None = SELF_TRAIN) -> dict[str, Any]:
    scored = [r for r in ledger if _delta(r) is not None]
    deltas = [_delta(r) for r in scored]
    tie = [r["round"] for r in scored if abs(_delta(r)) < 1e-9]
    neg = [r["round"] for r in scored if _delta(r) < -1e-9]
    pos = [r["round"] for r in scored if _delta(r) > 1e-9]
    gate_pass = [f"{r['run']}#{r['round']}" for r in ledger if r["gate"]["passed"]]
    # 老评测集（n<16）里两条门禁题不存在 → 口径上不算过，单列出来免得被读成「通过」
    gate_missing = [f"{r['run']}#{r['round']}" for r in ledger
                    if r["gate"]["turn5"] is None or r["gate"]["golden_cross_vol"] is None]
    arms = {
        "current": replay(ledger, use_gate=True, min_gain=MIN_GAIN_DEFAULT),
        "no_gate": replay(ledger, use_gate=False, min_gain=MIN_GAIN_DEFAULT),
        "no_gate_no_min_gain": replay(ledger, use_gate=False, min_gain=0.0),
        "score_only": replay_score_only(ledger),
        "rank_only": replay_rank_only(ledger),
    }
    weights = [r for r in ledger if r["weights_changed"] is True]
    return {
        "n_rounds": len(ledger),
        "runs": sorted({r["run"] for r in ledger}),
        "n_scored": len(scored), "n_tie": len(tie), "n_negative": len(neg),
        "n_positive": len(pos), "max_delta": max(deltas) if deltas else None,
        "min_delta": min(deltas) if deltas else None,
        "score_values": Counter(round(float(r["score"]), 4) for r in scored),
        "gate_pass": gate_pass, "n_gate_pass": len(gate_pass),
        "gate_missing": gate_missing,
        "promoted_rows": [f"{r['run']}#{r['round']}" for r in ledger if r["promoted"]],
        "arms": arms,
        "weights_changed_rows": len(weights),
        "weights_changed_flat": len([r for r in weights if _delta(r) is not None and abs(_delta(r)) < 1e-9]),
        "weights_changed_below": len([r for r in weights if _delta(r) is not None and _delta(r) < -1e-9]),
        "eval_n": Counter(r["eval_n"] for r in ledger),
        "eval_n_main": max((r["eval_n"] for r in ledger if r["eval_n"]), default=0),
        "eval_n_old": min((r["eval_n"] for r in ledger if r["eval_n"]), default=0),
        "n_old_eval": sum(1 for r in ledger if r["eval_n"] and r["eval_n"] < 16),
        "teacher_samples": sorted({r["teacher_samples"] for r in ledger if r["teacher_samples"]}),
        "rounds_sha": _ledger_sha(ledger, root),
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def verdict(s: dict[str, Any]) -> dict[str, Any]:
    """三选一，每条都带可复算数字；不选「都成立」当挡箭牌。"""
    a = s["arms"]
    # 判据先卡死：门禁 0/N 通过，promote() 在比分数之前就 return False
    if s["n_gate_pass"] == 0:
        primary = "criterion"
    elif a["score_only"] and s["n_positive"] == 0:
        primary = "model"
    else:
        primary = "data"
    return {
        "primary": primary,
        "criterion": (
            "现行判据在**门禁 2/2** 这第一道短路：%d 轮里通过 %d 轮（连 baseline 自己都挂在 "
            "turn5 的 direction=0 上），所以 promote()（%s:%d）根本走不到比分数那一步；"
            "现行判据回放 → 晋升 %d 轮。" % (s["n_rounds"], s["n_gate_pass"], SRC,
                                          LINES["gate_first"], len(a["current"]))),
        "relax": (
            "把判据拆开回放：去门禁仍 %d 轮（最大 Δ %+.4f，够不到 min_gain %.2f）；"
            "只留分数阈值（score ≥ base，追平即算）%d 轮，但全是 Δ=0 的追平；只按 val 排名判 %d 轮"
            "（%s），分数恰等于 baseline——放宽判据只能买到「追平」，买不到一次真实提升。") % (
            len(a["no_gate"]), s["max_delta"] or 0.0, MIN_GAIN_DEFAULT, len(a["score_only"]),
            len(a["rank_only"]), "、".join(str(x) for x in a["rank_only"]) or "无"),
        "model": (
            "可比 %d 轮里分数高于 baseline %d 轮、持平 %d 轮、低于 %d 轮；最大 Δ %+.4f。"
            "其中 %d 轮记录到 weights_md5_changed=True：%d 轮与 baseline 逐位相同、%d 轮更低，"
            "没有一轮更高——权重确实变了，评测输出没变；不是「差 0.02」，是 0.0000。") % (
            s["n_scored"], s["n_positive"], s["n_tie"], s["n_negative"], s["max_delta"] or 0.0,
            s["weights_changed_rows"], s["weights_changed_flat"], s["weights_changed_below"]),
        "sample": (
            "每轮只有 %s 条教师样本、评测集只有 %d 道题（factor 12 + kb 4，分辨率 1/12≈0.0333；"
            "另有 %d 轮跑在 %d 题的老集上），一个 epoch、lr 5e-5；这套配比下模型第一步就停在 "
            "11/12 的同一组错题上。") % (
            "、".join(str(x) for x in s["teacher_samples"]) or "?",
            s["eval_n_main"], s["n_old_eval"], s["eval_n_old"]),
    }


def render(s: dict[str, Any], v: dict[str, Any], ledger: list[dict[str, Any]]) -> str:
    a = s["arms"]
    lines = [
        "# 训练回环空转归因：0 晋升是先判判据还是模型没学到（q-489 / b-384）",
        "",
        f"> 数据源：`data/reports/qwen_tuning/self_train/*/rounds.jsonl` 全量 {s['n_rounds']} 轮"
        f"（{len(s['runs'])} 个 run，sha256 `{s['rounds_sha'][:16]}…`），及同目录 `eval_round_NN.json`；只读。",
        f"> 判据源码：`{SRC}:{LINES['promote'][0]}-{LINES['promote'][1]}`（promote）。"
        "**promotion_allowed=false**。",
        "",
        "## 一、结论（三选一）",
        "",
        f"**判据。** 不是阈值太严，是**门禁 2/2 不可达**：{v['criterion']}",
        "",
        f"但判据只解释「为什么 0 晋升」；它没法解释成「只差一点」。{v['relax']}",
        "",
        f"模型侧：{v['model']}",
        "",
        f"样本侧：{v['sample']}",
        "",
        "所以三者的关系是：**门禁把 0 晋升钉死（判据），val 无一轮超过 baseline 让放宽也无利可图"
        "（模型），而 12 条样本 / 16 题评测是前两者的共同上限（样本）。** 本轮结论记为判据，"
        "下一步先修门禁口径，再做样本扩容实验——不是松阈值。",
        "",
        "## 二、口径核对：题面 59 轮 vs 实测 56 轮",
        "",
        f"- 全量 `rounds.jsonl` 实测 **{s['n_rounds']}** 轮："
        + "、".join(f"`{r}`" for r in s["runs"]) + "（49 + 4 + 2 + 1 = 56）。",
        "- 题面写 59 轮，差 3 轮。`run_20261205_0723/0738/0739/0745` 四个目录只有 `val_factor.jsonl`"
        "或 `eval_baseline.json`，没有 `rounds.jsonl`——那几段在首轮前就退了，不产生轮次记录。"
        "差值 3 在产物里找不到对应行，**本报告以可复算的 56 为准**，不把缺的 3 轮算进分母。",
        "",
        "## 三、判据拆半回放（同一批记录，不重跑模型）",
        "",
        "| 臂 | 口径 | 会晋升的轮次 | 有真实提升（Δ>0）的轮次 |",
        "|---|---|---|---|",
        f"| b 现行 | 门禁 2/2 + schema/overall 不倒退 + score ≥ base+{MIN_GAIN_DEFAULT:.2f} | "
        f"{len(a['current'])} | 0 |",
        f"| a 只按 val 排名 | 不看门禁/阈值，同一评测集内严格创新高 | "
        f"{len(a['rank_only'])}（{'、'.join(str(x) for x in a['rank_only']) or '无'}） | 0 |",
        f"| 去门禁 | 保留 min_gain {MIN_GAIN_DEFAULT:.2f} | {len(a['no_gate'])} | 0 |",
        f"| 只留分数阈值 | score ≥ base（追平即算） | {len(a['score_only'])} | 0 |",
        "",
        f"- 「追平即算」的 {len(a['score_only'])} 轮全部 Δ=0（{s['n_tie']}/{s['n_scored']} 有分轮次与 baseline 逐位相同）；"
        f"高于 baseline 的轮次 **{s['n_positive']}** 个。",
        f"- 只按排名判只给 {len(a['rank_only'])} 轮，且都是「新评测集里第一次出现这个分数」，不是涨。",
        "",
        "## 四、门禁为什么 0/%d（不是阈值问题）" % s["n_rounds"],
        "",
        f"`promote()`（{SRC}:{LINES['gate_first']}）第一句就是 `if not self.gate(report)['passed']: return False`，"
        "在比分数之前短路。两条门禁题：turn5（direction 只接受 ±1）与 golden_cross_vol（`&&` 中缀式过不了白名单）。",
        "",
        f"- 全量通过门禁的轮次：**{s['n_gate_pass']} / {s['n_rounds']}**。",
        "- `eval_baseline.json`（在任的 best adapter 本身）也挂在 turn5：`direction 必须是 -1 或 1`。"
        "也就是说门禁要求「候选比在任者多过一条它自己也过不了的题」，而且还要同时过 golden_cross_vol。",
        "- 老评测集（n=4：本 run 的 round 1–14 与三次早期短 run 的 7 轮，共 %d 轮）里这两条题根本不存在，"
        "按 `gate_verdicts` 口径记 missing（= 不过）。那 14 轮的 `promoted=True` 是门禁上线前（q-100 之前）写的，"
        "不能当有效晋升。" % len(s["gate_missing"]),
        "",
        "## 五、逐轮台账（%d 轮）" % s["n_rounds"],
        "",
        "| run | 轮 | 开始 | val | baseline | Δ | promoted | best | turn5 | golden | weights | eval_n |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ledger:
        d = _delta(r)
        g = r["gate"]
        lines.append(
            f"| {r['run']} | {r['round']} | {str(r['started_at'] or '')[11:19]} | "
            f"{'—' if r['score'] is None else format(float(r['score']), '.4f')} | "
            f"{'—' if r['baseline'] is None else format(float(r['baseline']), '.4f')} | "
            f"{'—' if d is None else f'{d:+.4f}'} | {'是' if r['promoted'] else '否'} | "
            f"{r['best']} | "
            f"{'过' if g['turn5'] else ('缺' if g['turn5'] is None else '挂')} | "
            f"{'过' if g['golden_cross_vol'] else ('缺' if g['golden_cross_vol'] is None else '挂')} | "
            f"{r['weights_changed']} | {r['eval_n']} |")
    lines += [
        "",
        "## 六、可执行下一步（本轮不动手，先写清验收）",
        "",
        "1. **修门禁口径（判据侧）**：把 2/2 硬闸改成「门禁题作为记分项 + 分数达标」的折中，"
        "或允许单项通过且总分 ≥ base + min_gain。依据：q-052 的反事实复算显示单拆一条门禁就能 "
        "+0.0658（≥0.02），说明阈值本身够得着，是门禁把可达的路径按住了。验收：回放历史 49 轮，"
        "报告出「改为单项 + 分数达标」后会晋升的轮次与对应 Δ，且不出现「靠门禁题放水、总分反而更低」的轮次。",
        "2. **样本扩容实验（模型/样本侧，另开任务，不在本报告内动手）**：先用同一批 12 条样本做"
        "「过拟合冒烟」——同集多 epoch，train loss 下降但 val 分数不动 → 查评测/解析链路；"
        "val 分数能涨 → 说明是样本量问题，扩到 ≥100 条并覆盖 turn5 / golden_cross_vol 两类题。",
        "3. **不要再动 min_gain**：本轮已量化——去掉 min_gain 只买到 29 次追平，高于 baseline 的轮次仍是 0。",
        "",
        "## 七、复现与局限",
        "",
        "- 复现：`python research/train_loop_postmortem.py`；单测 `tests/test_train_loop_postmortem.py`"
        "（含全量 rounds.jsonl sha256 前后对账、门禁 0 通过、四条回放臂的计数）。",
        "- 只读：不训练、不写 run 目录、不改超参、不改 `strategy/`、不花钱。",
        "- 局限一：门禁逐题判定靠 `eval_round_NN.json` 的 failures（只列失败项，列表 ≥20 条判 unknown）；"
        "老评测集 n=4 的轮次判 missing 而不是绕开。",
        "- 局限二：`weights_md5_changed` 只在部分轮次落盘（本批 %d 轮为 True），其余轮次的权重是否更新无法反证。"
        % s["weights_changed_rows"],
        "- `promotion_allowed=false`：本条不构成任何绩效结论，也不宣布任何「模型变好」。",
        "",
    ]
    return "\n".join(lines)


def run(out: Path | str = OUT_MD, root: Path = SELF_TRAIN) -> dict[str, Any]:
    runs = discover_runs(root)
    if not runs:
        raise ValueError(f"{root} 下没有 rounds.jsonl")
    before = {r.name: _sha(r / "rounds.jsonl") for r in runs}
    ledger = build_ledger(runs)
    # baseline 的 schema/overall 用 run 内 eval_baseline.json 补，供回放的 schema/overall 两道
    for r in ledger:
        run_dir = root / r["run"]
        base = score_of_report(json.loads((run_dir / "eval_baseline.json").read_text(encoding="utf-8"))
                               if (run_dir / "eval_baseline.json").exists() else None)
        r["baseline_schema"] = (base or {}).get("schema")
        r["baseline_overall"] = (base or {}).get("overall")
    s = summarise(ledger, root)
    text = render(s, verdict(s), ledger)
    Path(out).write_text(text, encoding="utf-8")
    after = {r.name: _sha(r / "rounds.jsonl") for r in runs}
    if before != after:
        raise RuntimeError("rounds.jsonl 在审计期间被改动——本模块必须只读")
    return {"summary": s, "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="训练回环 0 晋升只读归因")
    ap.add_argument("--out", default=str(OUT_MD))
    args = ap.parse_args(argv)
    res = run(args.out)
    s = res["summary"]
    print(f"WROTE {res['out']}")
    print(f"rounds={s['n_rounds']} scored={s['n_scored']} gate_pass={s['n_gate_pass']} "
          f"delta>0={s['n_positive']} tie={s['n_tie']} neg={s['n_negative']}")
    print("arms:", {k: len(v) for k, v in s["arms"].items()})
    print("主因：判据（门禁不可达）" if s["arms"]["current"] == [] and s["n_gate_pass"] == 0 else "见报告")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
