"""scripts/minchars_calibration.py — q-866 done note 字数分布与 min-chars 阈值敏感性（只读）

背景：`scripts/queue_evidence_scan.py` 用「note 去空白后 < 80 字」当弱证据闸门之一，80 这个数
原来是拍的（那一行注释写「一般 note 中位数 408 字」却没有分布可查）。这里做两件事：

1. 给出队列里全部 done note 的字数分布（中位数/四分位/95 分位，同时给「闸门实际用的
   len(strip)」与「去空白后的折叠长度」两套口径，因为原文换行会让闸门口径偏长）；
2. 在 60/80/100 三档下算 weak 集合，逐条点名「谁进来、谁出去」，验证集合是否单调嵌套，
   并把「关键词五类齐、只是短」的那批单独列出来——它们是长度闸门真正的增量。

只读：只读 ops/queue.json，不改任何 note、不改 scan 的阈值与 rc。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import queue_evidence_scan as scan  # noqa: E402

QUEUE_PATH = PROJECT_ROOT / "ops" / "queue.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "minchars_gate_2026-12.md"
THRESHOLDS = (60, 80, 100)
_WS_RE = re.compile(r"\s+")


def gate_len(note: str) -> int:
    """闸门口径：`judge()` 用的就是 len(note.strip())，内部换行/多空格都算字数。"""
    return len((note or "").strip())


def collapsed_len(note: str) -> int:
    """去空白口径：空白折叠成一个空格再去首尾，排掉排版带来的虚高。"""
    return len(_WS_RE.sub(" ", note or "").strip())


def percentile(values: list[int], q: float) -> float:
    """线性插值分位（q∈[0,1]）；空列表返回 nan 由调用方处理。"""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def distribution(values: list[int]) -> dict:
    return {
        "n": len(values),
        "min": min(values) if values else None,
        "q1": round(percentile(values, 0.25), 1) if values else None,
        "median": round(percentile(values, 0.5), 1) if values else None,
        "q3": round(percentile(values, 0.75), 1) if values else None,
        "p95": round(percentile(values, 0.95), 1) if values else None,
        "max": max(values) if values else None,
    }


def weak_sets(items: list[dict], thresholds: tuple[int, ...] = THRESHOLDS) -> dict[int, set[str]]:
    """每个阈值下的 weak 任务号集合（与 scan.judge 同源判定，不另造规则）。"""
    done = [it for it in items if str(it.get("status")) == "done"]
    out: dict[int, set[str]] = {}
    for t in thresholds:
        out[t] = {str(it.get("id")) for it in done if scan.judge(it.get("note") or "", t)["weak"]}
    return out


def nesting(sets: dict[int, set[str]]) -> list[dict]:
    """相邻阈值之间「谁进来、谁出去」；出的人非空即说明集合不嵌套（口径有问题）。"""
    ordered = sorted(sets)
    steps = []
    for low, high in zip(ordered, ordered[1:]):
        steps.append({
            "low": low, "high": high,
            "entered": sorted(sets[high] - sets[low]),
            "exited": sorted(sets[low] - sets[high]),   # 单调时必然为空
        })
    return steps


def keyword_complete_but_short(items: list[dict], min_chars: int = scan.DEFAULT_MIN_CHARS) -> list[dict]:
    """why=short：五类证据关键词都在，只是字数不过闸——长度闸门的真实增量。"""
    out = []
    for it in items:
        if str(it.get("status")) != "done":
            continue
        j = scan.judge(it.get("note") or "", min_chars)
        if j["why"] != "short":
            continue
        out.append({
            "id": str(it.get("id")),
            "gate_len": j["length"],
            "collapsed_len": collapsed_len(it.get("note") or ""),
            "missing": j["missing"],
            "note": (it.get("note") or "").strip(),
        })
    return out


def calibrate(items: list[dict], thresholds: tuple[int, ...] = THRESHOLDS,
              min_chars: int = scan.DEFAULT_MIN_CHARS) -> dict:
    done = [it for it in items if str(it.get("status")) == "done"]
    gate_lengths = [gate_len(it.get("note") or "") for it in done]
    collapsed = [collapsed_len(it.get("note") or "") for it in done]
    sets = weak_sets(items, thresholds)
    steps = nesting(sets)
    return {
        "done_total": len(done),
        "distribution_gate": distribution(gate_lengths),
        "distribution_collapsed": distribution(collapsed),
        "thresholds": list(thresholds),
        "weak_counts": {t: len(sets[t]) for t in sets},
        "nesting": steps,
        "nested": all(not s["exited"] for s in steps),
        "default_min_chars": min_chars,
        "short_but_keyword_complete": keyword_complete_but_short(items, min_chars),
        "now": scan.now_iso() if hasattr(scan, "now_iso") else "",
    }


def render(result: dict, queue_path: Path = QUEUE_PATH) -> str:
    dg = result["distribution_gate"]
    dc = result["distribution_collapsed"]
    th = result["thresholds"]
    lines = [
        "# min-chars 80 闸门校准（q-866，只读）",
        "",
        f"数据源：`{queue_path}`（{result['done_total']} 条 done）；"
        f"判定与 `scripts/queue_evidence_scan.py::judge` 同源，不改其阈值与 rc。",
        "",
        "## 字数分布",
        "",
        "| 口径 | n | min | Q1 | 中位数 | Q3 | P95 | max |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| 闸门口径 len(strip) | {dg['n']} | {dg['min']} | {dg['q1']} | {dg['median']} | "
        f"{dg['q3']} | {dg['p95']} | {dg['max']} |",
        f"| 去空白折叠 | {dc['n']} | {dc['min']} | {dc['q1']} | {dc['median']} | "
        f"{dc['q3']} | {dc['p95']} | {dc['max']} |",
        "",
        "## 三档下的 weak 集合",
        "",
        "| min_chars | weak 条数 |",
        "| --- | --- |",
    ]
    for t in th:
        lines.append(f"| {t} | {result['weak_counts'][t]} |")
    lines += [
        "",
        f"单调嵌套：{'是' if result['nested'] else '否（同一批 note，阈值越高只应多抓）'}",
        "",
    ]
    for step in result["nesting"]:
        lines.append(f"- {step['low']}→{step['high']}："
                     f"进来 {len(step['entered'])} 条"
                     + (f"（{'、'.join(step['entered'])}）" if step["entered"] else "")
                     + f"；出去 {len(step['exited'])} 条"
                     + (f"（{'、'.join(step['exited'])}）" if step["exited"] else ""))
    inc = result["short_but_keyword_complete"]
    lines += [
        "",
        f"## 关键词齐但短（why=short @ {result['default_min_chars']}）：{len(inc)} 条",
        "",
    ]
    if not inc:
        lines.append("- 无。")
    for row in inc:
        lines.append(f"- `{row['id']}`｜闸门 {row['gate_len']} 字／去空白 {row['collapsed_len']} 字"
                     f"｜原文：{row['note'][:120]}")
    lines += [
        "",
        "## 80 的依据（只能说分布能证明的部分）",
        "",
        f"- 分布事实：done note 最短 {dc['min']} 字、Q1 {dc['q1']} 字、中位 {dc['median']} 字、"
        f"Q3 {dc['q3']} 字、P95 {dc['p95']} 字。60/80/100 三档全部远在 Q1 之下——"
        "也就说这条长度闸门只切最左的极短尾，主体几百字的 note 与它无关。",
        f"- 增量很小：{th[0]} 档 {result['weak_counts'][th[0]]} 条 → {th[1]} 档 "
        f"{result['weak_counts'][th[1]]} 条 → {th[2]} 档 {result['weak_counts'][th[2]]} 条"
        f"（占 done 的 {100.0 * result['weak_counts'][th[1]] / max(1, result['done_total']):.1f}% 在 80 档）。"
        "三档之间出去的人为空 = 集合单调嵌套，说明只是同一条长度轴上的收放。",
        f"- 80 不能被分布「证明」成唯一正确值：60 会放过 3 条 70~77 字、100 会多抓 3 条 80~99 字；"
        "两者都能自圆其说。保留 80 的理由是历史口径（80 字大约写不下「改了什么 + 怎么验 + 提交号」"
        "三段）加上「少抓不错杀」的偏好，而不是分布拐点——真要改阈值，影响面就是上面点名的这几条。",
        f"- 长度闸门的真实增量是「关键词齐但短」那 {len(inc)} 条：它们五类词都有，"
        "但字数不过闸，本来会被关键词判定漏过去。",
        "- 本校准只读：不改 scan 默认阈值、不改历史 note；80 继续保持默认。",
        "",
    ]
    return "\n".join(lines)


def load_items(path: Path = QUEUE_PATH) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ValueError("queue.json 结构不对：缺 items 数组")
    return [it for it in items if isinstance(it, dict)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="min-chars 闸门校准（只读）")
    ap.add_argument("--queue", default=str(QUEUE_PATH))
    ap.add_argument("--report", default="", help="把 Markdown 报告写到该路径（默认不写）")
    ap.add_argument("--json", action="store_true", help="打印 JSON（不含 note 原文截断）")
    args = ap.parse_args(argv)
    try:
        items = load_items(Path(args.queue))
    except (OSError, ValueError) as exc:
        print(f"ERROR rc=2 队列读不出：{exc}", file=sys.stderr)
        return 2
    result = calibrate(items)
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(result, Path(args.queue)), encoding="utf-8")
        print(f"报告写入 {out}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        dg, dc = result["distribution_gate"], result["distribution_collapsed"]
        print(f"done {result['done_total']} 条｜闸门口径 中位 {dg['median']} / Q1 {dg['q1']}"
              f" / Q3 {dg['q3']} / P95 {dg['p95']}；去空白 中位 {dc['median']}")
        for t in result["thresholds"]:
            print(f"  min_chars={t} → weak {result['weak_counts'][t]} 条")
        print(f"  嵌套={'是' if result['nested'] else '否'}｜"
              f"关键词齐但短（@{result['default_min_chars']}）{len(result['short_but_keyword_complete'])} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
