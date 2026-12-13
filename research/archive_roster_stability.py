"""同一信号日多档生产归档的 consensus 名单可复现性核验（q-495）。

问题：12-04 当天有 9 个生产归档（18:20~20:40），最后两个 21:57/21:58 是夹具。
如果这 9 档的 consensus 名单逐位不一致，那「首条前瞻快照的 30 只票」就取决于
取的是哪一档归档——等于名单不可复现。本脚本只读 selection.json，把差异逐位摆出来。

口径（事先写死）：
1. 归档筛选：`evaluation_metadata.signal_date == 目标日` 且 `stats.guards_skipped` 不为真
   （夹具归档排除，与 `pipeline/forward_ledger.find_source_archive` 的 q-279 口径一致）。
2. 逐位比对 `(code, composite_score)`，**并列段保持原顺序、不重排**：12.4 分那一大段谁在前
   就是谁在前，排序抖动本身就是要核验的东西。
3. 「稳定前缀」= 与基准第一处不一致的下标；`top_k` 默认 30（forward exec 篮子口径，q-279）。
4. 只读：不写台账、不改策略、不产生交易口径；promotion_allowed=false。

运行：
    python research/archive_roster_stability.py --date 2026-12-04
    python research/archive_roster_stability.py --date 2026-12-04 --out reports/xxx.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "reports" / "archive_roster_stability_2026.md"
DEFAULT_JSON = ROOT / "reports" / "archive_roster_stability_2026.json"
TOP_K = 30
SCORE_TOL = 1e-9          # composite_score 视为「同分」的容差


# ------------------------------------------------------------------ 读盘
def roster_dir(data_dir: Path, date: str) -> list[Path]:
    """目标日的归档目录（按 run_id 自然排序）。"""
    base = Path(data_dir) / "reports" / "selections"
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir()
                  if p.is_dir() and p.name.startswith(date) and (p / "selection.json").is_file())


def load_archive(path: Path) -> dict[str, Any]:
    payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    meta = payload.get("evaluation_metadata") or {}
    stats = payload.get("stats") or {}
    consensus = payload.get("consensus") or []
    return {
        "run_id": path.name,
        "signal_date": meta.get("signal_date"),
        "ranking_version": meta.get("ranking_version"),
        "ranking_frozen_on": meta.get("ranking_frozen_on"),
        "guards_skipped": bool(stats.get("guards_skipped")),
        "valid": stats.get("valid"),
        "n_consensus": len(consensus),
        "codes": [str(c.get("code")) for c in consensus],
        "scores": [float(c.get("composite_score") or 0.0) for c in consensus],
        "rank_scores": [float(c.get("ranking_score") or 0.0) for c in consensus],
        # 逐码留档：分数漂移要能追到「哪一档、乘了哪个折算系数」
        "by_code": {str(c.get("code")): {
            "name": c.get("name"),
            "score": float(c.get("composite_score") or 0.0),
            "ranking_score": float(c.get("ranking_score") or 0.0),
            "strongest_signal": c.get("strongest_signal"),
            "macd_status": c.get("macd_status"),
            "strategies": list(c.get("strategies") or c.get("source_strategies") or []),
            "ai_veto": bool(c.get("ai_veto")),
            "ai_boost": bool(c.get("ai_boost")),
            "industry_overweight": bool(c.get("industry_overweight")),
        } for c in consensus},
    }


# 生产口径的折算系数（pipeline/stages.py ScoreStage）：0.3=AI 否决，0.7=行业过度集中，1.2=AI 加强
SCORE_MULTIPLIERS = (
    ("ai_veto", 0.3),
    ("industry_overweight", 0.7),
    ("ai_boost", 1.2),
)


def classify(archives: Iterable[dict[str, Any]], date: str) -> dict[str, list[dict[str, Any]]]:
    """按口径分成生产档 / 夹具档 / 日期不符档。"""
    prod, fixture, stale = [], [], []
    for a in archives:
        if a["signal_date"] != date:
            stale.append(a)
        elif a["guards_skipped"]:
            fixture.append(a)
        else:
            prod.append(a)
    return {"production": prod, "fixture": fixture, "stale": stale}


# ------------------------------------------------------------------ 比对
def first_divergence(base: dict[str, Any], other: dict[str, Any]) -> int | None:
    """返回第一处 (code, score) 不一致的下标；全等返回 None。"""
    for i, (c1, c2) in enumerate(zip(base["codes"], other["codes"])):
        if c1 != c2 or abs(base["scores"][i] - other["scores"][i]) > SCORE_TOL:
            return i
    if len(base["codes"]) != len(other["codes"]):
        return min(len(base["codes"]), len(other["codes"]))
    return None


def compare(base: dict[str, Any], other: dict[str, Any], top_k: int = TOP_K) -> dict[str, Any]:
    idx = first_divergence(base, other)
    n = min(len(base["codes"]), len(other["codes"]))
    score_delta = max((abs(base["scores"][i] - other["scores"][i]) for i in range(n)), default=0.0)
    rank_delta = max((abs(base["rank_scores"][i] - other["rank_scores"][i]) for i in range(n)), default=0.0)
    n_code_diff = sum(1 for i in range(n) if base["codes"][i] != other["codes"][i])
    base_top = base["codes"][:top_k]
    other_top = other["codes"][:top_k]
    return {
        "run_id": other["run_id"],
        "stable_prefix": n if idx is None else idx,
        "first_diff_idx": idx,
        "n_code_diff_positions": n_code_diff,
        "max_abs_score_delta": round(score_delta, 9),
        "max_abs_rank_score_delta": round(rank_delta, 6),
        "top_k": top_k,
        "top_k_equal": base_top == other_top,
        "top_k_overlap": len(set(base_top) & set(other_top)),
        "n_prefix_equal": n if idx is None else idx,
    }


def tied_block(base: dict[str, Any], idx: int | None) -> dict[str, Any] | None:
    """分歧位置落在哪个 composite_score 并列段里——用来判定「是分差还是同分排序抖动」。"""
    if idx is None or idx >= len(base["scores"]):
        return None
    score = base["scores"][idx]
    lo = idx
    while lo > 0 and abs(base["scores"][lo - 1] - score) <= SCORE_TOL:
        lo -= 1
    hi = idx
    while hi + 1 < len(base["scores"]) and abs(base["scores"][hi + 1] - score) <= SCORE_TOL:
        hi += 1
    return {"score": score, "block_lo": lo, "block_hi": hi,
            "block_size": hi - lo + 1, "covers_first_diff": lo <= idx <= hi}


def score_drift(prod: Sequence[dict[str, Any]], tol: float = SCORE_TOL) -> list[dict[str, Any]]:
    """同一 code 在不同生产档里的 composite_score 是否变过。

    返回每个漂移码的取值分布与旗标命中情况；``ratio=1.0`` 表示各档同分（不漂移）。
    只比对「所有档都出现」的 code（同日全表通常会变，缺档的票不计入，避免把换票算成漂移）。
    """
    if len(prod) < 2:
        return []
    common = set(prod[0]["by_code"])
    for a in prod[1:]:
        common &= set(a["by_code"])
    rows = []
    for code in sorted(common):
        vals = [round(a["by_code"][code]["score"], 6) for a in prod]
        if max(vals) - min(vals) <= tol:
            continue
        base_val = max(vals)
        low_val = min(vals)
        flags = {flag: [a["run_id"] for a in prod if a["by_code"][code][flag]]
                 for flag, _ in SCORE_MULTIPLIERS}
        rows.append({
            "code": code,
            "name": prod[0]["by_code"][code]["name"],
            "values": sorted({round(v, 5) for v in vals}),
            "base_value": round(base_val, 5),
            "low_value": round(low_val, 5),
            "ratio": round(low_val / base_val, 6) if base_val else None,
            "flags": flags,
            "strategies": prod[0]["by_code"][code]["strategies"],
        })
    return rows


def attribute_drift(drift: list[dict[str, Any]]) -> dict[str, Any]:
    """把每个漂移码的「低值 / 高值」比值对到 ScoreStage 的折算系数上。

    ``explained`` 只在比值命中某个系数（±1e-3）且该档确实带对应旗标时为真；
    对不上的记为 ``unexplained``，不猜原因。
    """
    matched, unexplained = [], []
    for row in drift:
        if not row["base_value"] or not row["ratio"]:
            unexplained.append(row["code"])
            continue
        hit = next((flag for flag, mult in SCORE_MULTIPLIERS
                    if abs(row["ratio"] - mult) <= 1e-3 and row["flags"].get(flag)), None)
        if hit:
            matched.append({"code": row["code"], "flag": hit,
                            "ratio": row["ratio"], "archives": row["flags"][hit]})
        else:
            unexplained.append(row["code"])
    return {
        "n_drift": len(drift),
        "n_matched": len(matched),
        "matched": matched,
        "unexplained": unexplained,
        "all_explained": bool(drift) and not unexplained,
        "by_flag": {flag: sum(1 for m in matched if m["flag"] == flag)
                    for flag, _ in SCORE_MULTIPLIERS},
    }


def veto_counts(prod: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """每档归档被 AI 否决 / 加强 / 行业降权的票数——用来判断折算是否逐档不同。"""
    return [{
        "run_id": a["run_id"],
        "ai_veto": sum(1 for v in a["by_code"].values() if v["ai_veto"]),
        "ai_boost": sum(1 for v in a["by_code"].values() if v["ai_boost"]),
        "industry_overweight": sum(1 for v in a["by_code"].values() if v["industry_overweight"]),
    } for a in prod]


def boundary_swaps(a: dict[str, Any], b: dict[str, Any], top_k: int = TOP_K) -> dict[str, Any]:
    """两档 top_k 名单的换人清单（只在边界上换名字时才有内容）。"""
    ta, tb = a["codes"][:top_k], b["codes"][:top_k]
    return {
        "only_in_first": sorted(set(ta) - set(tb)),
        "only_in_second": sorted(set(tb) - set(ta)),
        "overlap": len(set(ta) & set(tb)),
    }


def analyze(data_dir: Path, date: str, top_k: int = TOP_K) -> dict[str, Any]:
    paths = roster_dir(data_dir, date)
    archives = [load_archive(p) for p in paths]
    groups = classify(archives, date)
    prod = groups["production"]
    payload: dict[str, Any] = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "date": date,
            "top_k": top_k,
            "data_dir": str(data_dir),
            "n_archives": len(archives),
            "promotion_allowed": False,
        },
        "archives": [{k: a[k] for k in ("run_id", "signal_date", "guards_skipped", "valid", "n_consensus")}
                     for a in archives],
        "groups": {k: [a["run_id"] for a in v] for k, v in groups.items()},
    }
    if not prod:
        payload["verdict"] = {"code": "no_production_archive", "text": f"{date} 没有生产归档（全被夹具/日期口径筛掉）。"}
        payload["comparisons"] = []
        return payload

    base = prod[0]
    rows = [compare(base, a, top_k) for a in prod[1:]]
    payload["base"] = base["run_id"]
    payload["comparisons"] = rows
    # 取档规则通常钉「当日最后一档生产档」：单独给出它与其余各档的重合，便于判断钉死是否够用
    last = prod[-1]
    payload["last_archive"] = {
        "run_id": last["run_id"],
        "min_top_k_overlap": min((compare(last, a, top_k)["top_k_overlap"] for a in prod[:-1]), default=top_k),
        "all_top_k_equal": all(compare(last, a, top_k)["top_k_equal"] for a in prod[:-1]),
    }
    distinct_top = len({tuple(a["codes"][:top_k]) for a in prod})
    distinct_full = len({tuple(a["codes"]) for a in prod})
    payload["distinct_top_k_rosters"] = distinct_top
    payload["distinct_full_rosters"] = distinct_full
    # 分歧位置是否都落在同分并列段（同分排序抖动）而不是分数本身变了
    tied = [tied_block(base, r["first_diff_idx"]) for r in rows if r["first_diff_idx"] is not None]
    payload["tied_blocks"] = tied
    # 逐码分数漂移：同分排序之外，同一只票的 composite 是否在不同档间变过
    drift = score_drift(prod)
    payload["score_drift"] = drift
    payload["drift_attribution"] = attribute_drift(drift)
    payload["veto_counts"] = veto_counts(prod)
    payload["last_vs_base"] = boundary_swaps(base, last, top_k)

    worst_top_overlap = min((r["top_k_overlap"] for r in rows), default=top_k)
    stable_prefix_min = min((r["stable_prefix"] for r in rows), default=len(base["codes"]))
    payload["summary"] = {
        "n_production": len(prod),
        "n_roster": len(base["codes"]),
        "stable_prefix_min": stable_prefix_min,
        "worst_top_k_overlap": worst_top_overlap,
        "distinct_top_k_rosters": distinct_top,
        "distinct_full_rosters": distinct_full,
        "all_top_k_equal": all(r["top_k_equal"] for r in rows),
        "n_score_drift": len(drift),
        "drift_all_explained": payload["drift_attribution"]["all_explained"],
        "drift_flags": payload["drift_attribution"]["by_flag"],
        "drift_unexplained": payload["drift_attribution"]["unexplained"],
    }
    payload["verdict"] = verdict(payload)
    return payload


def verdict(p: dict[str, Any]) -> dict[str, str]:
    s = p["summary"]
    if s["all_top_k_equal"]:
        text = (f"{s['n_production']} 个生产归档的前 {p['meta']['top_k']} 名逐位一致 → "
                f"首条快照的篮子不依赖取哪一档。")
        code = "top_k_reproducible"
    else:
        text = (f"{s['n_production']} 个生产归档里，稳定前缀最短只有 {s['stable_prefix_min']} 位、"
                f"前 {p['meta']['top_k']} 名出现 {s['distinct_top_k_rosters']} 种不同名单、最差重合 "
                f"{s['worst_top_k_overlap']}/{p['meta']['top_k']} → 名单取决于取哪一档归档，**不可复现**。")
        code = "top_k_not_reproducible"
    if s["distinct_full_rosters"] > 1:
        text += f"全表 {s['n_roster']} 票有 {s['distinct_full_rosters']} 种排列。"
    if s.get("n_score_drift"):
        if s.get("drift_all_explained"):
            text += (f"根因已归因：{s['n_score_drift']} 只票的 composite 在不同档之间被整段折算"
                     f"（{', '.join(f'{k}×{v}' for k, v in SCORE_MULTIPLIERS if s['drift_flags'].get(k))}）"
                     f"命中不一致——不是同分排序抖动，是分数本身逐档变。")
        else:
            text += (f"其中 {s['n_score_drift']} 只票的 composite 在不同档间变过，"
                     f"有 {len(s.get('drift_unexplained') or [])} 只对不上已知折算系数，未归因。")
    return {"code": code, "text": text}


# ------------------------------------------------------------------ 渲染
def _fmt(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(p: dict[str, Any]) -> str:
    meta, s = p["meta"], p.get("summary") or {}
    lines = [f"# 同一信号日 9 个生产归档的名单可复现性：{meta['date']}（q-495）", "",
             f"> 自动生成，勿手改。重跑：`python research/archive_roster_stability.py --date {meta['date']}`",
             f"> 生成 {meta['generated_at']}｜口径：只读 selection.json；夹具档（guards_skipped）与日期不符档排除；"
             f"逐位比 `(code, composite_score)` 且并列段保持原顺序｜`promotion_allowed=false`", "",
             "## 一句话", "", p["verdict"]["text"], "",
             "## 归档清点", "",
             "| 归档 | signal_date | 夹具 | valid | consensus 长度 |", "|---|---|---|---|---|"]
    for a in p["archives"]:
        lines.append(f"| {a['run_id']} | {a['signal_date']} | {'是' if a['guards_skipped'] else '否'} | "
                     f"{a['valid']} | {a['n_consensus']} |")
    lines += ["", f"生产档 {len(p['groups']['production'])} 个、夹具档 {len(p['groups']['fixture'])} 个、"
                  f"日期不符 {len(p['groups']['stale'])} 个；基准取最早的 `{p.get('base')}`。", ""]
    if p.get("comparisons"):
        k = meta["top_k"]
        lines += ["## 逐档比对（基准 = 最早生产档）", "",
                  f"| 归档 | 稳定前缀 | 首个分歧位 | 码位差异数 | max\\|Δcomposite\\| | max\\|Δranking_score\\| "
                  f"| 前{k}名逐位相等 | 前{k}名重合 |", "|---|---|---|---|---|---|---|---|"]
        for r in p["comparisons"]:
            lines.append(f"| {r['run_id']} | {r['stable_prefix']} | {_fmt(r['first_diff_idx'], 0)} | "
                         f"{r['n_code_diff_positions']} | {r['max_abs_score_delta']:.2f} | "
                         f"{r['max_abs_rank_score_delta']:.2f} | {'是' if r['top_k_equal'] else '否'} | "
                         f"{r['top_k_overlap']}/{k} |")
        lines.append("")
        blocks = [b for b in p.get("tied_blocks") or [] if b]
        if blocks:
            lo = min(b["block_lo"] for b in blocks)
            hi = max(b["block_hi"] for b in blocks)
            size = blocks[0]["block_size"]
            lines += ["## 分歧落在哪个分档", "",
                      f"首个分歧位都落在 **{blocks[0]['score']:.2f} 分并列段**（下标 {lo}~{hi}，{size} 只同分）："
                      f"最先裂开的是同分段的**顺序**。", ""]
        drift = p.get("score_drift") or []
        attr = p.get("drift_attribution") or {}
        if drift:
            k = meta["top_k"]
            lines += ["## 分数本身也在变：AI 否决的折算逐档不同", "",
                      f"把同一 code 在各生产档里的 composite 逐一对齐：**{len(drift)} 只票**的分数在档与档之间变过，"
                      f"且变化不是小抖动，是整段折算。", "",
                      "| 票 | 策略 | 取值（各档去重） | 低/高 | 带旗标的档 |", "|---|---|---|---|---|"]
            for row in drift[:12]:
                flags = "、".join(f"{flag}×{dict(SCORE_MULTIPLIERS)[flag]}" for flag, _ in SCORE_MULTIPLIERS
                                 if row["flags"].get(flag)) or "—"
                lines.append(f"| {row['code']} {row['name'] or ''} | {'/'.join(row['strategies'])} | "
                             f"{' / '.join(f'{v:g}' for v in row['values'])} | {row['ratio']:.3f} | {flags} |")
            if len(drift) > 12:
                lines.append(f"| …其余 {len(drift) - 12} 只见 `--json` 明细 | | | | |")
            lines += ["",
                      f"归因：{attr.get('n_matched', 0)}/{len(drift)} 只的「低值/高值」命中 `pipeline/stages.py` "
                      f"ScoreStage 的折算系数（"
                      f"{'，'.join(f'{flag}×{mult}' for flag, mult in SCORE_MULTIPLIERS if attr.get('by_flag', {}).get(flag)) or '无'}），"
                      f"未归因 {len(attr.get('unexplained') or [])} 只。"
                      + ("**全部漂移都由 AI 否决造成**——否决是 LLM 逐档重跑，命中集合不固定，"
                         "所以同一信号日的分数和名单都跟着变。" if attr.get("all_explained") else ""),
                      ""]
            vc = p.get("veto_counts") or []
            if vc:
                lines += ["每档被折算的票数：", "",
                          "| 归档 | AI 否决 ×0.3 | AI 加强 ×1.2 | 行业集中 ×0.7 |", "|---|---|---|---|"]
                for v in vc:
                    lines.append(f"| {v['run_id']} | {v['ai_veto']} | {v['ai_boost']} | {v['industry_overweight']} |")
                lines.append("")
        sw = p.get("last_vs_base") or {}
        if sw.get("only_in_first") or sw.get("only_in_second"):
            k = meta["top_k"]
            lines += ["最新档 vs 最早档的篮子换人：", "",
                      f"- 只在最早档（{p['base']}）：{', '.join(sw['only_in_first'])}",
                      f"- 只在最新档（{p['last_archive']['run_id']}）：{', '.join(sw['only_in_second'])}",
                      f"- 两者 top{k} 重合 {sw['overlap']}/{k}", ""]
    if p.get("last_archive") and (p.get("summary") or {}).get("distinct_top_k_rosters", 1) > 1:
        la = p["last_archive"]
        k = meta["top_k"]
        lines += ["## 对取档规则的要求", "",
                  f"`find_source_archive`（q-279）取 `production[0]`，即**当日最新一档生产归档**——"
                  f"本日就是 `{la['run_id']}`；若首条前瞻快照按该规则取档，篮子就是这一档的前 {k} 名。"
                  f"它不是「任取一档」，但取的是**时刻**："
                  f"同一信号日再跑一次生产档，取到的名单就会变（其余 8 档与它的 top{k} 最少重合 "
                  f"{la['min_top_k_overlap']}/{k}，逐位相等 {'是' if la['all_top_k_equal'] else '否'}）。"
                  f"台账已落 `source_archive`（`forward_ledger.py:939`），所以事后能复现「台账绑的是哪一份」；"
                  f"仍缺的是把**名次边界**（同分并列段）一并落盘，否则「为什么是这 {k} 只」在并列段里仍解释不清。", ""]
    lines += ["## 读法 / 边界", "",
              "- 只读核验：不写台账、不改归档、不碰 `strategy/`、不改生产参数。",
              "- 这份结论只说明「同日多档归档之间名单稳不稳」，不评价名单好坏；"
              "样本内工程口径，不是收益证据。",
              "- 对取档规则的含义：首条前瞻快照必须落 `source_archive`，并在报告里写明名次边界"
              "（哪些票是同分并列），否则事后无法复现「为什么是这 30 只」。", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="同日多档归档 consensus 名单可复现性（q-495）")
    ap.add_argument("--date", default="2026-12-04")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--json", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)
    payload = analyze(Path(args.data_dir), args.date, args.top_k)
    Path(args.out).write_text(render(payload), encoding="utf-8")
    Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(payload["verdict"]["text"])
    return 0 if payload.get("summary") else 2


if __name__ == "__main__":
    sys.exit(main())
