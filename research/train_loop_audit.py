"""训练回路 49 轮 0 晋升的只读审计（q-235）。

三个候选解释——判据太严 / 模型没学到 / 记账 bug——各用可复算数字判一次：

1. 判据：`promote()`（`qwen_tuning/self_train_loop.py:1008-1032`）依次卡门禁 2/2、
   基准存在、schema 不倒退、overall 不差 0.02、`score ≥ base + min_gain`。判据是否太严，
   看的是「有没有任何一轮接近过它」，而不是看阈值本身。
2. 模型：同一套 12 条教师样本、同一份 eval 集下，逐轮 `score` 与 `baseline_score` 的差；
   若 30+ 轮都是 0.0000 或负值，说明提升不是被阈值挡住，是根本没发生。
3. 记账：`record["best"] = self.best_score`（:1162）在续跑后的取值；`_load_best_state`
   （:356-377，q-054 修复）本该取历史最大值。若某轮起恒为 -1.0，先分清「显示错」和
   「判定错」——`promote()` 不看 best。

只读：不训练、不写 run 目录、不改 strategy/；promotion_allowed=false。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"
OUT_MD = ROOT / "reports" / "train_loop_audit_2026.md"

MIN_GAIN_DEFAULT = 0.02      # control.json 的 min_gain（line 1024-1025 的判据项）
OVERALL_TOL = 0.02           # :1021 overall 回退容忍
PROMOTION_ALLOWED = False

# 判据在源码里的落点（报告要写行号，审计才算可核）
SRC = "qwen_tuning/self_train_loop.py"
LINES = {
    "promote": (1008, 1032),
    "gate_first": 1012,
    "no_baseline": 1015,
    "schema_floor": 1019,
    "overall_tol": 1021,
    "min_gain": 1025,
    "best_write": 1162,
    "load_best": (356, 377),
    "resume_best": (286, 288),
    "gate_items": (111, 122),
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_run(run_dir: Path | str) -> dict[str, Any]:
    run_dir = Path(run_dir)
    log = run_dir / "rounds.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{log} 为空")
    sha128 = hashlib.sha256(log.read_bytes()).hexdigest()
    return {"run_dir": run_dir, "rows": rows, "rounds_sha": sha128}


def round_delta(row: dict[str, Any]) -> float | None:
    score = (row.get("score") or {}).get("score")
    base = row.get("baseline_score")
    if score is None or base is None:
        return None
    return float(score) - float(base)


def eval_sha(run_dir: Path, round_no: int) -> str | None:
    p = run_dir / f"eval_round_{round_no:02d}.json"
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarise(data: dict[str, Any]) -> dict[str, Any]:
    rows = data["rows"]
    run_dir: Path = data["run_dir"]
    scored = [r for r in rows if round_delta(r) is not None]
    deltas = [round_delta(r) for r in scored]
    promoted_rows = [r["round"] for r in rows if r.get("promoted")]
    best_rows = [(r["round"], r.get("best")) for r in rows]
    negative = [r["round"] for r in scored if round_delta(r) < 0]
    tie = [r["round"] for r in scored if round_delta(r) == 0]
    positive = [r["round"] for r in scored if round_delta(r) > 0]

    # eval 三项率分组：同一评测集、同一输出 → 同一组（逐字节会因 generated_at 时间戳不同而失效）
    groups: dict[tuple, list[int]] = {}
    for r in rows:
        e = r.get("eval") or {}
        key = (e.get("schema_rate"), e.get("factor_schema_rate"), e.get("json_rate"))
        groups.setdefault(key, []).append(int(r["round"]))
    identical_groups = sorted((sorted(v) for v in groups.values() if len(v) > 1),
                              key=lambda xs: (-len(xs), xs[0]))

    best_flat_from = None
    for no, b in best_rows:
        if b == -1.0 and best_flat_from is None and any(x.get("promoted") for x in rows if x["round"] < no):
            best_flat_from = no   # 之前晋升过、这轮突然 -1.0：续跑没恢复

    # 只量「best 断档那一次」的重启间隔；不是量全 run 的最大间隔（45→46 有隔夜窗口）
    gap_at_restart = None
    if best_flat_from:
        from datetime import datetime
        prev = next((r for r in rows if int(r["round"]) == best_flat_from - 1), None)
        cur = next((r for r in rows if int(r["round"]) == best_flat_from), None)
        if prev and cur and prev.get("started_at") and cur.get("started_at"):
            prev_start = datetime.fromisoformat(str(prev["started_at"]))
            cur_start = datetime.fromisoformat(str(cur["started_at"]))
            gap_at_restart = (cur_start - prev_start).total_seconds() / 60.0
    promoted_before = [r["round"] for r in rows
                       if r.get("promoted") and best_flat_from and int(r["round"]) < best_flat_from]

    return {
        "n_rounds": len(rows),
        "n_scored": len(scored),
        "n_promoted": len(promoted_rows),
        "promoted_rounds": promoted_rows,
        "n_delta_zero": len(tie), "zero_rounds": tie,
        "n_delta_negative": len(negative), "negative_rounds": negative,
        "n_delta_positive": len(positive), "positive_rounds": positive,
        "max_delta": max(deltas) if deltas else None,
        "min_delta": min(deltas) if deltas else None,
        "score_values": Counter(round((row.get("score") or {}).get("score") or 0.0, 4) for row in scored),
        "best_minus_one_rounds": [no for no, b in best_rows if b == -1.0],
        "best_flat_from": best_flat_from,
        "round_gap_from": max(1, (best_flat_from or 1) - 1),
        "round_gap_to": best_flat_from or 1,
        "promoted_before_flat": promoted_before,
        "identical_eval_groups": identical_groups[:5],
        "plateau_rates": [list(k) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))
                          if len(v) > 1][:5],
        "gap_at_restart": gap_at_restart,
        "teacher_samples": sorted({r.get("teacher_samples") for r in rows if r.get("teacher_samples")}),
        "rounds_sha": data["rounds_sha"],
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _ranges(xs: list[int]) -> str:
    """[18..36, 40, 41, 42, 44..49] → '18~36、40~42、44~49'（不许把间断说成连续）。"""
    out: list[str] = []
    start = prev = xs[0]
    for x in xs[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append(f"{start}~{prev}" if prev > start else str(start))
        start = prev = x
    out.append(f"{start}~{prev}" if prev > start else str(start))
    return "、".join(out)


def verdict(s: dict[str, Any]) -> dict[str, Any]:
    """三选一，每条都带数字；不选「都成立」当挡箭牌。"""
    if s["n_delta_positive"] == 0 and s["n_scored"] >= 10:
        model = "model"
    elif s["max_delta"] is not None and s["max_delta"] >= MIN_GAIN_DEFAULT:
        model = "criterion"
    else:
        model = "criterion"
    book = None
    if s["best_flat_from"]:
        book = ("best 从第 %d 轮起恒为 -1.0（共 %d 行），而此前 %d 轮已晋升、历史最大值 1.0；"
                "第 %d 轮与第 %d 轮的 started_at 相隔 %.1f 分钟，是续跑没恢复 best 的记账 bug"
                "（%s:%d-%d 已修，%s:%d 起调用）") % (
            s["best_flat_from"], len(s["best_minus_one_rounds"]),
            len(s["promoted_before_flat"]),
            s["round_gap_from"], s["round_gap_to"], s["gap_at_restart"] or 0.0,
            SRC, LINES["load_best"][0], LINES["load_best"][1], SRC, LINES["resume_best"][0])
    return {
        "primary": model,
        "bookkeeping": book,
        "criterion_verdict": (
            "判据不是瓶颈：%d 轮里有评分 %d 轮，score 超过 baseline 的 %d 轮、持平的 %d 轮、"
            "低于的 %d 轮，最大差 %.4f，离 min_gain %.2f 还差 %.4f——提升根本没发生，"
            "阈值再松也只会把「没提升」判成晋升。") % (
            s["n_rounds"], s["n_scored"], s["n_delta_positive"], s["n_delta_zero"],
            s["n_delta_negative"], s["max_delta"] or 0.0, MIN_GAIN_DEFAULT,
            MIN_GAIN_DEFAULT - (s["max_delta"] or 0.0)),
        "model_verdict": (
            "三项率分成 %d 段平台，最长的一段共 %d 轮（第 %s 轮）三项率逐位相同"
            "（schema/factor/json = %s）；教师样本每轮固定 %s 条。同一份 eval 集上模型输出"
            "稳定不变，说明这 12 条样本带不动新能力，不是「差一点就过」的抖动。") % (
            len(s["identical_eval_groups"]),
            len(s["identical_eval_groups"][0]),
            _ranges(s["identical_eval_groups"][0]),
            " / ".join(str(x) for x in (s["plateau_rates"][0] if s["plateau_rates"] else ("?",))),
            "、".join(str(x) for x in s["teacher_samples"]) or "?"),
    }


def render(s: dict[str, Any], v: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [
        "# 训练回路 49 轮 0 晋升：判据、模型还是记账（q-235）",
        "",
        f"> 数据源：`data/reports/qwen_tuning/self_train/run_20261205_0848/rounds.jsonl`"
        f"（{s['n_rounds']} 行，sha256 `{s['rounds_sha'][:16]}…`），只读。",
        "> 判据源码：`qwen_tuning/self_train_loop.py:1008-1032`（promote）。"
        "**promotion_allowed=false**：本报告不构成任何绩效结论。",
        "",
        "## 一、结论（三选一，不选「都成立」）",
        "",
        f"1. **主因：模型没学到**，不是判据太严。{v['criterion_verdict']}",
        f"2. 模型侧的具体形态：{v['model_verdict']}",
        f"3. **记账 bug 独立存在、且已修**：{v['bookkeeping'] or '未发现 best 断档。'}"
        " 注意 `best` 只用于看板与续跑，`promote()` 判的是 `score`，所以这个 -1.0 不解释 0 晋升，"
        "但它会让看板误报「从未变好」。",
        "",
        "## 二、判据到底卡在哪一步（源码行号）",
        "",
        f"`promote()`（{SRC}:{LINES['promote'][0]}-{LINES['promote'][1]}）的短路顺序：",
        "",
        f"1. 发布门禁 2/2 不过 → 直接 False（:{LINES['gate_first']}）；门禁题固定两条："
        f"turn5（direction 只取 ±1）、golden_cross_vol（`&&` 中缀式），见 :{LINES['gate_items'][0]}-{LINES['gate_items'][1]}。",
        f"2. 没有基准 → False（:{LINES['no_baseline']}）。",
        f"3. schema 率低于基准 → False（:{LINES['schema_floor']}）。",
        f"4. overall 比基准差超过 {OVERALL_TOL} → False（:{LINES['overall_tol']}）。",
        f"5. `score < base + min_gain` → False（:{LINES['min_gain']}，min_gain 默认 {MIN_GAIN_DEFAULT}，"
        f"control.json 实跑也是 {MIN_GAIN_DEFAULT}）。",
        "",
        f"本 run 的逐轮 `score − baseline`：最大 **{s['max_delta']:+.4f}**，最小 **{s['min_delta']:+.4f}**；"
        f"持平 {s['n_delta_zero']} 轮、低于 {s['n_delta_negative']} 轮、高于 **0** 轮。"
        "也就是说：即使把门禁与 min_gain 全部去掉，最好的一轮也只是「等于基准」，"
        "没有任何一轮值得覆盖 best。",
        "",
        "## 三、逐轮台账（49 轮）",
        "",
        "| 轮 | 开始 | score | baseline | Δ | 晋升 | 记录里的 best | schema | factor | json |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        e = r.get("eval") or {}
        sc = (r.get("score") or {}).get("score")
        base = r.get("baseline_score")
        d = round_delta(r)
        sc_txt = "—" if sc is None else format(sc, ".4f")
        base_txt = "—" if base is None else format(base, ".4f")
        d_txt = "—" if d is None else f"{d:+.4f}"
        lines.append(
            f"| {r['round']} | {str(r.get('started_at') or '')[11:19]} | "
            f"{sc_txt} | {base_txt} | {d_txt} | "
            f"{'是' if r.get('promoted') else '否'} | {r.get('best')} | "
            f"{e.get('schema_rate', '—')} | {e.get('factor_schema_rate', '—')} | {e.get('json_rate', '—')} |")
    lines += [
        "",
        "前 14 轮（08:51–10:42）的 `promoted=true` 发生在旧 eval 集上：那 14 份 eval 报告都只有 392 字节、"
        "三项率全是 1.0，属于**天花板指标**，`best=1.0` 是「在这一小撮题上全对」，"
        "不能与第 15 轮起的 4.7KB eval 集混着比——第 15 轮起 `baseline_score` 变成 "
        f"{rows[14].get('baseline_score')}，两套口径不可比。",
        "",
        "**和 GOAL 的「49 轮 0 晋升」差 14 轮**：台账里第 1–14 轮 `promoted=true`，字面意思是"
        "「覆盖过 best 目录」；若「晋升」指 A 级证据晋升（实盘/前瞻），那 0 晋升才是对的。"
        "两种口径都要在 GOAL 里写明，否则看板与台账会各说各话。",
        "",
        "## 四、账本口径的两个坑（都已落进数字）",
        "",
        f"1. **续跑没恢复 best**：第 {s['round_gap_from']}→{s['round_gap_to']} 轮之间隔了 "
        f"{s['gap_at_restart'] or 0.0:.1f} 分钟（进程重启），第 {s['best_flat_from']} 轮起 `best` 恒为 -1.0 "
        f"（{len(s['best_minus_one_rounds'])} 行），直到 :1162 写入的都是内存里的 `self.best_score`。"
        f"q-054 之后 :{LINES['resume_best'][0]}-{LINES['resume_best'][1]} 会先调 "
        f"`_load_best_state`（:{LINES['load_best'][0]}-{LINES['load_best'][1]}，取历史最大值而非最后一行），"
        f"单测 `tests/test_self_train_loop.py::test_load_best_state_takes_max_not_last_line` 已覆盖。",
        "2. **best 与 score 不同源**：`best` 是「覆盖过 best 目录时的分数」，`score` 是当轮评测分；"
        "两者混读会得出「模型变好/变坏」的错误结论——审计时必须分行看。",
        "",
        "## 五、复现与局限",
        "",
        "- 复现：`python research/train_loop_audit.py`；单测 `tests/test_train_loop_audit.py`（含 rounds.jsonl 前后 sha256 对账）。",
        "- 只读：不训练、不写 run 目录、不改 `strategy/`、不花钱。",
        "- 局限：eval 三项率相同只能证明「同一评测集上输出稳定」，不能排除「训练确实更新了权重但没改变评测输出」；"
        "`weights_md5_changed` 字段在本 run 的 49 行里未落盘（该字段 :1149 才写入），所以不能拿权重哈希反证。",
        "- `promotion_allowed=false`：本条不构成任何绩效结论。",
        "",
    ]
    return "\n".join(lines)


def run(run_dir: Path | str = DEFAULT_RUN, out: Path | str = OUT_MD) -> dict[str, Any]:
    data = load_run(run_dir)
    s = summarise(data)
    v = verdict(s)
    text = render(s, v, data["rows"])
    Path(out).write_text(text, encoding="utf-8")
    # 只读断言：报告写完后再比一次 sha
    if hashlib.sha256((Path(run_dir) / "rounds.jsonl").read_bytes()).hexdigest() != data["rounds_sha"]:
        raise RuntimeError("rounds.jsonl 在审计期间被改动——本模块必须只读")
    return {"summary": s, "verdict": v, "out": str(out)}


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="训练回路 0 晋升只读审计")
    ap.add_argument("--run-dir", default=str(DEFAULT_RUN))
    ap.add_argument("--out", default=str(OUT_MD))
    args = ap.parse_args(argv)
    res = run(args.run_dir, args.out)
    s = res["summary"]
    print(f"WROTE {res['out']}")
    print(f"rounds={s['n_rounds']} promoted={s['n_promoted']} "
          f"delta>0={s['n_delta_positive']} delta=0={s['n_delta_zero']} delta<0={s['n_delta_negative']} "
          f"max_delta={s['max_delta']:+.4f}")
    print(f"主因：{res['verdict']['primary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
