"""蒸馏缺口三类样本质量抽查（q-447）。

只读：读 samples.jsonl / failures.jsonl 快照，产出
  1) 去重：hash、用户提示（normalized）、助手输出、以及**同一提示内的标签一致性**；
  2) 长度分布：user / assistant / summary / reason / answer；
  3) 标签一致性：schema 合规、事件类型 vs 原文关键词、direction 极性、抽出的数字是否可回溯。

不改任何训练口径，不写 samples.jsonl。

用法：
    python research/distill_gap_quality_audit.py --input .cache/q447/samples_snap.jsonl \
        --failures .cache/q447/failures_snap.jsonl --examples 20
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from typing import Any

GAP_TASKS = ("kb_qa", "announcement_extract", "ai_review")

SYS_TASK_RE = re.compile(r"\[TASK:([a-z_]+)\]")
PUNCT_RE = re.compile(r"[\s，。、；：！？（）《》【】“”‘’·,.!?;:\"'()\[\]<>/\\|~`@#$%^&*+=_{}—\-…]+")
CODE_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n|\n```$")

EVENT_ENUM = {
    "buyback",
    "shareholder_increase",
    "shareholder_decrease",
    "earnings_forecast",
    "major_contract",
    "dividend",
    "suspension",
    "other",
}

EVENT_KEYWORDS = {
    "buyback": ("回购",),
    "shareholder_increase": ("增持",),
    "shareholder_decrease": ("减持",),
    "earnings_forecast": ("业绩", "预增", "预亏", "预告", "净利润"),
    "major_contract": ("合同", "中标", "订单", "项目"),
    "dividend": ("分红", "派息", "利润分配"),
    "suspension": ("停牌", "暂停交易"),
}
POSITIVE_EVENTS = {"buyback", "shareholder_increase", "dividend", "major_contract"}
NEGATIVE_EVENTS = {"shareholder_decrease"}


def norm(text: str) -> str:
    return PUNCT_RE.sub("", text or "").lower()


def parse_assistant(raw: str) -> tuple[Any, str]:
    text = (raw or "").strip()
    try:
        return json.loads(text), "ok"
    except Exception:
        pass
    stripped = CODE_FENCE_RE.sub("", text).strip()
    try:
        return json.loads(stripped), "fenced_ok"
    except Exception:
        return None, "fail"


def pct(part: int, whole: int) -> float:
    return round(100.0 * part / whole, 2) if whole else 0.0


def quantiles(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "min": None, "max": None}
    s = sorted(values)
    if len(s) >= 20:
        q = statistics.quantiles(s, n=10)
        p10, p50, p90 = q[0], statistics.median(s), q[8]
    else:
        p10, p50, p90 = s[0], statistics.median(s), s[-1]
    return {
        "n": len(s),
        "p10": round(p10, 2),
        "p50": round(p50, 2),
        "p90": round(p90, 2),
        "min": s[0],
        "max": s[-1],
    }


def num_in_text(num: float, text: str) -> bool:
    """原文里能否找到这个数字（含 亿/万 换算）。"""
    for c in {f"{num:g}", str(int(num)) if float(num).is_integer() else f"{num:g}"}:
        if c and c in text:
            return True
    if f"{num / 1e8:g}" in text or f"{num / 1e4:g}" in text:
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--failures", default="")
    ap.add_argument("--examples", type=int, default=0, help="每类异常打印多少条样例")
    args = ap.parse_args()

    recs: list[dict] = []
    bad_lines = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                bad_lines += 1
    if bad_lines:
        print(f"[warn] 半行/坏行 {bad_lines}", file=sys.stderr)

    C = collections.Counter()
    EX: dict[str, list] = collections.defaultdict(list)
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    prompt_group: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)

    for r in recs:
        task = r.get("task")
        by_task[task].append(r)
        msgs = {m.get("role"): m.get("content", "") for m in r.get("messages", [])}
        prompt_group[(task, norm(msgs.get("user", "")))].append(r)

    C["records"] = len(recs)
    C["dup_hash"] = len(recs) - len({r.get("hash") for r in recs})

    # ---- 去重：提示层 / 输出层
    seen_asst: set[str] = set()
    dup_asst = 0
    for r in recs:
        msgs = {m.get("role"): m.get("content", "") for m in r.get("messages", [])}
        a = norm(msgs.get("assistant", ""))
        if a in seen_asst:
            dup_asst += 1
        seen_asst.add(a)
    C["dup_assistant_norm"] = dup_asst

    prompt_stats: dict[str, Any] = {}
    for task, rs in by_task.items():
        groups = [g for (t, _), g in prompt_group.items() if t == task]
        n = len(rs)
        uq = len(groups)
        C[f"uniq_prompt:{task}"] = uq
        repeats = [len(g) for g in groups]
        per_prompt_distinct_ans = []
        for g in groups:
            ans = {
                norm({m.get("role"): m.get("content", "") for m in r["messages"]}.get("assistant", ""))
                for r in g
            }
            per_prompt_distinct_ans.append(len(ans) / len(g))
        prompt_stats[task] = {
            "records": n,
            "unique_prompts": uq,
            "redundancy_pct": pct(n - uq, n),
            "repeat_p50": statistics.median(repeats) if repeats else 0,
            "repeat_max": max(repeats) if repeats else 0,
            "distinct_answer_ratio_p50": round(statistics.median(per_prompt_distinct_ans), 3)
            if per_prompt_distinct_ans
            else 0,
            "top_repeats": [
                {"count": len(g), "prompt": norm({m.get("role"): m.get("content", "") for m in g[0]["messages"]}.get("user", ""))[:40]}
                for g in sorted(groups, key=len, reverse=True)[:5]
            ],
        }

    # ---- 逐条检查
    lens: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        task = r.get("task")
        msgs = {m.get("role"): m.get("content", "") for m in r.get("messages", [])}
        sysp, user, asst = msgs.get("system", ""), msgs.get("user", ""), msgs.get("assistant", "")
        lens[task]["user"].append(len(user))
        lens[task]["assistant"].append(len(asst))

        m = SYS_TASK_RE.search(sysp)
        if not m:
            C["sys_prompt_without_task_tag"] += 1
        elif m.group(1) != task:
            C["sys_task_tag_mismatch"] += 1
            EX["sys_task_tag_mismatch"].append((task, m.group(1)))

        parsed, status = parse_assistant(asst)
        C[f"json_{status}"] += 1
        if status == "fail":
            EX[f"json_fail:{task}"].append(asst[:100].replace("\n", " "))
            continue
        if not isinstance(parsed, dict):
            C["json_not_object"] += 1
            continue
        keys = set(parsed)

        if task == "kb_qa":
            if keys != {"answer", "sources"}:
                C["kb_key_set_off"] += 1
                EX["kb_key_set_off"].append(sorted(keys))
            ans, src = parsed.get("answer"), parsed.get("sources")
            if isinstance(ans, str):
                n = len(ans)
                C["kb_answer_n"] += 1
                C["kb_len_sum"] += n
                lens[task]["answer"].append(n)
                if n < 100:
                    C["kb_answer_short_100"] += 1
                if n > 300:
                    C["kb_answer_long_300"] += 1
                if "资料中没有直接说明" in ans or "资料中未" in ans or "未提及" in ans or "没有直接说明" in ans:
                    C["kb_abstain"] += 1
            else:
                C["kb_answer_not_str"] += 1
            if not isinstance(src, list):
                C["kb_sources_not_list"] += 1
            else:
                if not src:
                    C["kb_sources_empty"] += 1
                user_norm = norm(user)
                for s in src:
                    if not isinstance(s, str):
                        C["kb_source_not_str"] += 1
                        continue
                    C["kb_source_total"] += 1
                    if norm(s) and norm(s) in user_norm:
                        C["kb_source_grounded"] += 1
                    else:
                        C["kb_source_ungrounded"] += 1
                        EX["kb_source_ungrounded"].append((s, user[:50]))

        elif task == "announcement_extract":
            expected = {
                "event_type", "direction", "strength", "confidence",
                "amount_yuan", "ratio_pct", "horizon_days", "summary",
            }
            if keys != expected:
                C["ann_key_set_off"] += 1
                EX["ann_key_set_off"].append(sorted(expected ^ keys))
            et = parsed.get("event_type")
            C[f"ann_event:{et}"] += 1
            if et not in EVENT_ENUM:
                C["ann_event_enum_off"] += 1
                EX["ann_event_enum_off"].append(et)
            d = parsed.get("direction")
            if isinstance(d, bool) or d not in (-1, 0, 1):
                C["ann_direction_off"] += 1
            else:
                C[f"ann_direction:{d}"] += 1
            for k in ("strength", "confidence"):
                v = parsed.get(k)
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                    C[f"ann_{k}_off"] += 1
                else:
                    lens[task][k].append(float(v))
            av, rv = parsed.get("amount_yuan"), parsed.get("ratio_pct")
            if av is not None and (isinstance(av, bool) or not isinstance(av, (int, float))):
                C["ann_amount_type_off"] += 1
            if rv is not None and (isinstance(rv, bool) or not isinstance(rv, (int, float))):
                C["ann_ratio_type_off"] += 1
            hv, su = parsed.get("horizon_days"), parsed.get("summary")
            if isinstance(hv, bool) or not isinstance(hv, int):
                C["ann_horizon_not_int"] += 1
            else:
                C[f"ann_horizon_value:{hv}"] += 1
                if hv > 0:
                    C["ann_horizon_present"] += 1
                    if str(hv) in user:
                        C["ann_horizon_grounded"] += 1
                    else:
                        C["ann_horizon_ungrounded"] += 1
                        EX["ann_horizon_ungrounded"].append((hv, user[:60]))
            if isinstance(su, str):
                C["ann_summary_n"] += 1
                lens[task]["summary"].append(len(su))
                if len(su) > 30:
                    C["ann_summary_over_30"] += 1
                    EX["ann_summary_over_30"].append(su)

            hit = [k for k, kws in EVENT_KEYWORDS.items() if any(w in user for w in kws)]
            if hit and et not in hit:
                C["ann_event_text_conflict"] += 1
                EX["ann_event_text_conflict"].append((user[:90].replace("\n", "|"), et, hit))
            if (et in POSITIVE_EVENTS and d == -1) or (et in NEGATIVE_EVENTS and d == 1):
                C["ann_direction_polarity_conflict"] += 1
                EX["ann_direction_polarity_conflict"].append((et, d, user[:90].replace("\n", "|")))
            if et == "earnings_forecast" and any(w in user for w in ("预亏", "亏损", "下滑", "减值")) and d == 1:
                C["ann_direction_polarity_conflict"] += 1
                EX["ann_direction_polarity_conflict"].append(("earnings_forecast", d, user[:90]))
            for k, v in (("ratio_pct", rv), ("amount_yuan", av)):
                if v is None:
                    continue
                C[f"ann_{k}_present"] += 1
                if num_in_text(float(v), user):
                    C[f"ann_{k}_grounded"] += 1
                else:
                    C[f"ann_{k}_ungrounded"] += 1
                    EX[f"ann_{k}_ungrounded"].append((v, user[:90].replace("\n", "|")))

        elif task == "ai_review":
            expected = {"confidence", "veto", "boost", "reason"}
            if keys != expected:
                C["review_key_set_off"] += 1
                EX["review_key_set_off"].append(sorted(keys))
            cf = parsed.get("confidence")
            if isinstance(cf, float) and 0 <= cf <= 1:
                C["review_conf_in_0_1_scale"] += 1
                cf = cf * 100
            if isinstance(cf, bool) or not isinstance(cf, (int, float)) or not 0 <= cf <= 100:
                C["review_conf_off"] += 1
            else:
                lens[task]["confidence"].append(float(cf))
                if int(cf) == 50:
                    C["review_conf_eq_50"] += 1
                C["review_conf_n"] += 1
                C["review_conf_sum"] += int(cf)
            for k in ("veto", "boost"):
                v = parsed.get(k)
                if not isinstance(v, bool):
                    C[f"review_{k}_not_bool"] += 1
                else:
                    C[f"review_{k}:{v}"] += 1
            if parsed.get("veto") is True and parsed.get("boost") is True:
                C["review_veto_and_boost"] += 1
            rs = parsed.get("reason")
            if isinstance(rs, str):
                C["review_reason_n"] += 1
                lens[task]["reason"].append(len(rs))
                if len(rs) > 30:
                    C["review_reason_over_30"] += 1
                    EX["review_reason_over_30"].append(rs)
            else:
                C["review_reason_not_str"] += 1

    # ---- 同一提示内标签是否稳定（重复题 = 标签噪声放大器）
    stability: dict[str, Any] = {}
    for task in ("announcement_extract", "ai_review"):
        fields = ["event_type", "direction"] if task == "announcement_extract" else ["veto", "boost", "confidence"]
        groups = [g for (t, _), g in prompt_group.items() if t == task and len(g) > 1]
        stat = {"prompts": len(groups), "fields": {}}
        for f in fields:
            incons = 0
            for g in groups:
                vals = set()
                for r in g:
                    p, st = parse_assistant({m.get("role"): m.get("content", "") for m in r["messages"]}.get("assistant", ""))
                    if isinstance(p, dict):
                        v = p.get(f)
                        if f == "confidence" and isinstance(v, float) and 0 <= v <= 1:
                            v = round(v * 100)
                        vals.add(json.dumps(v, ensure_ascii=False))
                if len(vals) > 1:
                    incons += 1
            stat["fields"][f] = {
                "inconsistent_prompts": incons,
                "inconsistent_rate_pct": pct(incons, len(groups)),
            }
            if f in ("event_type", "veto"):
                EX[f"stability:{task}:{f}"] = [] if not incons else []
        stability[task] = stat

    # ---- 汇总
    out: dict[str, Any] = {
        "input": args.input,
        "records": len(recs),
        "by_task": {t: len(v) for t, v in by_task.items()},
        "dedupe": {
            "dup_hash": C["dup_hash"],
            "dup_assistant_norm": dup_asst,
            "dup_assistant_rate_pct": pct(dup_asst, len(recs)),
        },
        "prompt_diversity": prompt_stats,
        "length": {t: {k: quantiles(v) for k, v in d.items()} for t, d in lens.items()},
        "stability": stability,
        "counters": {k: v for k, v in sorted(C.items())},
    }
    if args.failures:
        kinds, per_task, total = collections.Counter(), collections.defaultdict(collections.Counter), 0
        with open(args.failures, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                total += 1
                k = rec.get("kind") or "unknown"
                kinds[k] += 1
                per_task[rec.get("task")][k] += 1
        out["failures"] = {
            "total": total,
            "kinds": dict(kinds.most_common()),
            "by_task": {t: dict(c.most_common()) for t, c in per_task.items()},
        }
    if args.examples:
        out["examples"] = {
            k: [list(x) if isinstance(x, tuple) else x for x in v[: args.examples]]
            for k, v in EX.items()
        }

    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
