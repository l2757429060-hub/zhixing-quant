#!/usr/bin/env python
"""三份「名单」的只读对账：把 q-686 的「30 只」钉到具体哪一份。

为什么需要这个：``q-686`` 的验收写「picks 与 ``reports/portfolio_picks_latest.json``
的当日信号集合逐位一致（30 只）」，``q-826`` 写「picks 名单与 selection.json 逐位
一致」，``q-689`` 又写「selection.json ↔ snapshot 名单/权重对账」。三句话说的是三个
不同的集合，而同一天它们可能连一只都不重合。这个脚本只做一件事：把当天所有相关
名单各自数出来、两两求交并列出差集票，让人一眼看出谁跟谁不是一回事。

四份名单（A/B/C/D）：

* ``A`` picks —— ``reports/portfolio_picks_latest.json``：``scripts/oos_portfolio.py``
  用 OOS 通过的 8 个因子等权合成的研究用 paper 组合，不是生产选股结果。
* ``B`` selection.json consensus —— 台账记录 ``source_archive`` 指向的那份归档
  （``pipeline/forward_ledger.py`` 的 ``build_daily_snapshot`` 实际读取的就是它）。
* ``C`` snapshot predictions.consensus —— 台账行的打分篮子，理论上 = B。
* ``D`` snapshot predicted_cost.basket.codes —— 成本篮子，规则是 ``consensus 前 30``
  （``COST_BASKET_MAX=30`` / ``COST_BASKET_RULE``）。旧 schema 的行没有这个字段。

另外单列 ``B_prod``（当日最新的非夹具归档，``guards_skipped`` 为假）作为旁证：
12-04 的夹具归档 ``valid=38/consensus=1``，同日生产归档 ``valid=4984/consensus=132``。

判定口径（写死，运行时不放宽）：

* ``rc=0 ALIGNED``：A/B/C 集合相等（顺序不计），D 存在时 = ``C[:30]``。
* ``rc=1 SET_MISMATCH``：A ≠ C，或 C ≠ B，或 D ≠ ``C[:30]``——逐类点名并列出差集票。
* ``rc=2 INPUT_MISSING``：picks / 台账 / 归档任一缺失，或该日没有台账记录。

只读：不写台账、不改归档、不落盘任何数据。退出码与判定都只是证据，不代表收益判断。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PICKS = ROOT / "reports" / "portfolio_picks_latest.json"
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
COST_BASKET_MAX = 30

SET_NAMES = ("A_picks", "B_selection", "C_snapshot", "D_basket")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def picks_codes(payload: dict) -> list[str]:
    return [str(item.get("code", "")).strip() for item in payload.get("picks") or [] if item.get("code")]


def consensus_codes(payload: dict) -> list[str]:
    return [str(item.get("code", "")).strip() for item in payload.get("consensus") or [] if item.get("code")]


def pick_record(records: list[dict], trade_date: str) -> tuple[dict | None, list[str]]:
    """该日优先取 backfill=0 的一条；同状态下取 predicted_at 最新。返回 (记录, 备注)。"""
    rows = [r for r in records if str(r.get("trade_date", "")) == trade_date]
    if not rows:
        return None, ["该交易日没有台账记录"]
    clean = [r for r in rows if r.get("backfill") == 0]
    pool = clean or rows
    chosen = max(pool, key=lambda r: str(r.get("predicted_at", "")))
    notes: list[str] = []
    if len(rows) > 1:
        notes.append(
            f"该日台账 {len(rows)} 行，选用 predicted_at={chosen.get('predicted_at')} "
            f"backfill={chosen.get('backfill')} 的一行"
        )
    if not clean:
        notes.append("该日没有 backfill=0 的行，按现状取最新，不冒充真实前瞻")
    return chosen, notes


def production_archive(selections: Path, trade_date: str) -> dict[str, Any] | None:
    """当日最新的非夹具归档（``stats.guards_skipped`` 为真即夹具）。"""
    if not selections.exists():
        return None
    candidates = sorted(
        (p for p in selections.iterdir()
         if p.is_dir() and p.name.startswith(f"{trade_date}_") and (p / "selection.json").exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    for path in candidates:
        payload = load_json(path / "selection.json")
        stats = payload.get("stats") or {}
        if stats.get("guards_skipped") is not True:
            return {
                "name": path.name,
                "codes": consensus_codes(payload),
                "valid": stats.get("valid"),
                "guards_skipped": False,
            }
    return None


def pairwise(left_name: str, left: list[str], right_name: str, right: list[str]) -> dict[str, Any]:
    lset, rset = set(left), set(right)
    return {
        "left": left_name,
        "right": right_name,
        "n_left": len(left),
        "n_right": len(right),
        "n_inter": len(lset & rset),
        "only_left": [c for c in left if c in lset - rset],
        "only_right": [c for c in right if c in rset - lset],
    }


def reconcile(
    picks_payload: dict,
    ledger_payload: dict,
    archive_payload: dict,
    archive_name: str,
    selections_dir: Path,
    trade_date: str,
    source_archive: str | None,
) -> dict[str, Any]:
    """纯计算：给定四份 payload，产出一份可打印/可断言的判定。"""
    sets: dict[str, list[str] | None] = {
        "A_picks": picks_codes(picks_payload),
        "B_selection": consensus_codes(archive_payload),
        "C_snapshot": [],
        "D_basket": None,
    }
    record, notes = pick_record(ledger_payload.get("records") or [], trade_date)
    if record is not None:
        predictions = record.get("predictions") or {}
        sets["C_snapshot"] = [str(x.get("code", "")).strip() for x in predictions.get("consensus") or []]
        basket = predictions.get("predicted_cost") or {}
        codes = ((basket.get("basket") or {}).get("codes")) if isinstance(basket, dict) else None
        if codes:
            sets["D_basket"] = [str(c).strip() for c in codes]
    prod = production_archive(selections_dir, trade_date)

    present = {k: v for k, v in sets.items() if v is not None}
    comparisons = []
    names = [n for n in SET_NAMES if n in present]
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            comparisons.append(pairwise(left, present[left], right, present[right]))
    prod_ranks: dict[str, int] = {}
    if prod and prod["codes"]:
        comparisons.append(pairwise("A_picks", present["A_picks"], "B_prod", prod["codes"]))
        prod_ranks = {
            code: idx + 1 for idx, code in enumerate(prod["codes"]) if code in set(present["A_picks"])
        }

    reasons: list[str] = []
    a, b, c = set(sets["A_picks"]), set(sets["B_selection"]), set(sets["C_snapshot"])
    if record is None:
        reasons.append("该交易日没有台账记录")
    if archives_disagree(source_archive, archive_name):
        reasons.append(
            f"台账 source_archive={source_archive} 与本次读取的归档 {archive_name} 不一致"
        )
    if a != c:
        reasons.append(f"q-686 口径不成立：A picks {len(a)} 只 ≠ C 快照 {len(c)} 只")
    if b != c:
        reasons.append(f"B 归档 {len(b)} 只 ≠ C 快照 {len(c)} 只（快照不是从这份归档重建的）")
    d = sets["D_basket"]
    if d is not None:
        expected = sets["C_snapshot"][:COST_BASKET_MAX]
        if d != expected:
            reasons.append(
                f"D 成本篮子 {len(d)} 只 ≠ C 前 {COST_BASKET_MAX}（{len(expected)} 只）"
            )
    else:
        notes.append("该行没有 predicted_cost.basket（旧 schema），成本篮子规则无从核验")

    thirty = {k: len(v) for k, v in present.items() if len(v) == COST_BASKET_MAX}
    basket_rule_size = min(COST_BASKET_MAX, len(sets["C_snapshot"]))
    verdict = "ALIGNED" if not reasons else "SET_MISMATCH"
    return {
        "trade_date": trade_date,
        "verdict": verdict,
        "reasons": reasons,
        "notes": notes,
        "sets": {k: {"n": len(v), "codes": v} if v is not None else {"n": None, "codes": None} for k, v in sets.items()},
        "comparisons": comparisons,
        "thirty_length_sets": thirty,
        "basket_expected_size": basket_rule_size,
        "production_archive": prod,
        "prod_overlap_ranks": prod_ranks,
        "source_archive": source_archive,
        "archive_used": archive_name,
        "ledger_row": {
            "predicted_at": (record or {}).get("predicted_at"),
            "backfill": (record or {}).get("backfill"),
        },
    }


def archives_disagree(source_archive: str | None, archive_name: str) -> bool:
    if not source_archive:
        return False
    return Path(str(source_archive)).name != Path(archive_name).name


def render(result: dict[str, Any], sample: int = 8) -> str:
    lines = [f"# 名单口径对账 {result['trade_date']}｜{result['verdict']}"]

    def head(name: str) -> dict:
        return result["sets"][name]

    lines.append("")
    lines.append("## 各份名单")
    for name in SET_NAMES:
        info = head(name)
        if info["n"] is None:
            lines.append(f"- {name}: 缺（字段/文件不存在）")
            continue
        codes = info["codes"]
        shown = ", ".join(codes[:sample]) + (" …" if len(codes) > sample else "")
        lines.append(f"- {name}: {info['n']} 只｜{shown}")
    prod = result["production_archive"]
    if prod:
        lines.append(
            f"- B_prod（旁证，当日生产归档 {prod['name']}）: {len(prod['codes'])} 只"
            f"｜valid={prod['valid']}｜前 {min(sample, len(prod['codes']))} 位 "
            + ", ".join(prod["codes"][:sample])
        )
        ranks = result.get("prod_overlap_ranks") or {}
        if ranks:
            lines.append(
                "- A 在 B_prod 里的名次: "
                + ", ".join(f"{code}=第 {rank} 名" for code, rank in ranks.items())
            )
    else:
        lines.append("- B_prod（旁证）: 当日没有非夹具归档")

    lines.append("")
    lines.append("## 两两交集 / 差集")
    for cmp in result["comparisons"]:
        only_l = ", ".join(cmp["only_left"][:sample]) or "无"
        only_r = ", ".join(cmp["only_right"][:sample]) or "无"
        suffix_l = f"（共 {len(cmp['only_left'])}）" if len(cmp["only_left"]) > sample else ""
        suffix_r = f"（共 {len(cmp['only_right'])}）" if len(cmp["only_right"]) > sample else ""
        lines.append(
            f"- {cmp['left']}({cmp['n_left']}) ∩ {cmp['right']}({cmp['n_right']}) = {cmp['n_inter']}"
            f"｜仅左: {only_l}{suffix_l}｜仅右: {only_r}{suffix_r}"
        )

    lines.append("")
    lines.append("## 「30 只」归属")
    if result["thirty_length_sets"]:
        lines.append(
            "- 长度为 30 的集合: "
            + ", ".join(f"{k}={v}" for k, v in result["thirty_length_sets"].items())
        )
    else:
        lines.append("- 没有长度为 30 的集合")
    lines.append(
        f"- 成本篮子按规则应取 C 前 {COST_BASKET_MAX}：实际 {result['basket_expected_size']} 只"
        f"（= min(30, |C|)）；D 是否存在: {'是' if head('D_basket')['n'] is not None else '否'}"
    )
    if result["reasons"]:
        lines.append("")
        lines.append("## 冲突点名")
        for reason in result["reasons"]:
            lines.append(f"- {reason}")
    if result["notes"]:
        lines.append("")
        lines.append("## 备注")
        for note in result["notes"]:
            lines.append(f"- {note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三份名单只读对账（q-834）")
    parser.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    parser.add_argument("--picks", default=str(DEFAULT_PICKS), help="portfolio_picks_latest.json")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="daily_snapshots.json")
    parser.add_argument("--archive", default=None, help="归档目录或 selection.json；缺省用台账 source_archive")
    parser.add_argument("--selections-dir", default=str(DEFAULT_SELECTIONS), help="归档根目录")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--sample", type=int, default=8, help="每处最多列出的票数")
    args = parser.parse_args(argv)

    picks_path = Path(args.picks)
    ledger_path = Path(args.ledger)
    selections_dir = Path(args.selections_dir)
    for label, path in (("picks", picks_path), ("ledger", ledger_path)):
        if not path.exists():
            print(f"INPUT_MISSING {label}: {path} 不存在")
            return 2

    picks_payload = load_json(picks_path)
    ledger_payload = load_json(ledger_path)
    record, _notes = pick_record(ledger_payload.get("records") or [], args.date)
    if record is None:
        print(f"INPUT_MISSING 台账里没有 trade_date={args.date} 的记录")
        return 2

    if args.archive:
        archive_path = Path(args.archive)
        if archive_path.name != "selection.json":
            archive_path = archive_path / "selection.json"
    else:
        source_archive = record.get("source_archive")
        if not source_archive:
            print(f"INPUT_MISSING 台账行没有 source_archive，无法定位当日 selection.json")
            return 2
        archive_path = selections_dir / Path(str(source_archive)).name / "selection.json"
    if not archive_path.exists():
        print(f"INPUT_MISSING archive: {archive_path} 不存在")
        return 2

    archive_payload = load_json(archive_path)
    result = reconcile(
        picks_payload=picks_payload,
        ledger_payload=ledger_payload,
        archive_payload=archive_payload,
        archive_name=archive_path.parent.name,
        selections_dir=selections_dir,
        trade_date=args.date,
        source_archive=record.get("source_archive"),
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result, sample=args.sample))
    return 0 if result["verdict"] == "ALIGNED" else 1


if __name__ == "__main__":
    sys.exit(main())
