"""L0 逐位复现核验器（q-759，只读）：同日两份 picks 的 名单 / 分数 / 换手 三项比对。

为什么需要：`strategy_lab/README.md` 规则 4 写着「先复现再改」——任何实验上桌前，
必须先在副本上复现生产基线，**名单/分数/换手逐位一致（差 0.0）**。但「复现过」这件事
一直只有重跑一条路子（`strategy_lab/parity.py`：同数据同池跑两个包、20 期月频）。
落盘的那份票本身没人核对：`reports/portfolio_picks_latest.json`（生产 30 名）与
`reports/strategy_lab/sidechain/_baseline/picks_*.json`（lab 基线同日 top）到底是同一批票吗？

本脚本补的是**产物口径**，不是重跑口径：只读两份已经写好的 picks JSON，
同日比名单、同一只票比分数、比换手。不跑引擎、不 import strategy_lab、不改 strategy/。

## 口径

* **日期**：`signal_date` / `trade_date` / `date` / `evaluation_metadata.signal_date` 任一即可，
  两侧必须同日（只比日期字符串，不比时刻）。
* **名单**：条目列表 `picks` / `top` / `selections`。每条 `name` 与 `score` 必填；
  `code` 有就当匹配键——生产 `name` 是中文简称、lab 常见的 `name` 是代码串，
  **按 name 比会全错**，所以默认按 code 比。两侧都只有 name 才退回按 name 比；
  一侧有 code 另一侧只有 name 属于「键口径不同」，判不了（rc=2），不硬配。
* **分数**：同键逐位比，最大绝对差 ≤ `--tol`（默认 1e-12）。
* **换手**：取文件自报的 `turnover` / `turnover_vs_prev` / `reconciliation.turnover_vs_prev`
  / `stats.turnover_vs_prev`；两边都取到才比，且**严格要求相等（差 == 0.0，不留容差）**——
  这是 README 规则 4 的原话。任一侧取不到（字段缺失或值为 null）＝判不了。

## rc

* ``0``：三项全一致——名单 N/N、最大分数差 ≤ tol、换手差 == 0.0。
* ``1``：判为**有差异**——名单缺失/多出、分数超差、换手不等。
* ``2``：**判不了**——文件缺失/坏 JSON/空文件/日期不一致/键口径不同/换手只有一侧/
  名单数与 ``--expect-n`` 不符/任一侧 status 不是 ok（如 lab 仍在 blocked）。
  2 是「输入不足」，既不是「一致」也不是「差异」；不要把它当 PASS 读。

## 用法

```
python scripts/l0_repro_check.py \
    --prod reports/portfolio_picks_latest.json \
    --lab  reports/strategy_lab/sidechain/_baseline/picks_20261204.json
python scripts/l0_repro_check.py ... --json out.json --md-out reports/l0_repro_2026.md
python scripts/l0_repro_check.py ... --expect-n 5      # lab 当日只出 5 名的臂
```
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "l0_repro_2026.md"

EXIT_PASS, EXIT_DIFF, EXIT_UNDECIDABLE = 0, 1, 2

DEFAULT_TOL = 1e-12
DEFAULT_EXPECT_N = 30

DATE_KEYS = ("signal_date", "trade_date", "date", "evaluation_metadata.signal_date")
LIST_KEYS = ("picks", "top", "selections")
TURNOVER_KEYS = (
    "turnover",
    "turnover_vs_prev",
    "reconciliation.turnover_vs_prev",
    "stats.turnover_vs_prev",
)


class PicksError(Exception):
    """输入不可读 / 不符合约定。带一个短码，报告里直接给读者看。"""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _dig(doc: Any, dotted: str) -> Any:
    """`a.b.c` 取值；任一环缺失返回 None（不猜默认值）。"""
    cur = doc
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _first(doc: dict, keys: Iterable[str]) -> tuple[str, Any]:
    for key in keys:
        val = _dig(doc, key)
        if val is not None:
            return key, val
    return "", None


@dataclass
class Pick:
    key: str
    name: str
    score: float
    code: str


@dataclass
class PickSet:
    path: str
    date: str
    items: list[Pick]
    key_kind: str  # "code" / "name"
    turnover: float | None
    turnover_source: str
    status: str
    schema: str = ""


def _as_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PicksError("BAD_SCORE", f"{where} 的 score 不是数字：{value!r}")
    return float(value)


def load_picks(path: str | Path) -> PickSet:
    """读一份 picks JSON。读不出就抛 PicksError，绝不返回「空但看起来合法」的对象。"""
    paper = Path(path)
    if not paper.exists():
        raise PicksError("FILE_MISSING", f"找不到 {paper}")
    try:
        raw = paper.read_text(encoding="utf-8")
    except OSError as exc:
        raise PicksError("FILE_UNREADABLE", f"{paper} 读不出来：{exc}") from exc
    if not raw.strip():
        raise PicksError("EMPTY_FILE", f"{paper} 是空文件")
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise PicksError("BAD_JSON", f"{paper} 不是合法 JSON：{exc}") from exc
    if not isinstance(doc, dict):
        raise PicksError("BAD_SHAPE", f"{paper} 顶层不是对象")

    date_key, date_val = _first(doc, DATE_KEYS)
    if not date_val or not isinstance(date_val, str):
        raise PicksError(
            "NO_DATE", f"{paper} 找不到日期字段（试过 {', '.join(DATE_KEYS)}）"
        )

    list_key, rows = _first(doc, LIST_KEYS)
    if rows is None:
        raise PicksError(
            "NO_PICKS", f"{paper} 找不到名单字段（试过 {', '.join(LIST_KEYS)}）"
        )
    if not isinstance(rows, list):
        raise PicksError("BAD_SHAPE", f"{paper} 的 {list_key} 不是数组")
    if not rows:
        raise PicksError("EMPTY_PICKS", f"{paper} 的 {list_key} 为空数组（0 条）")

    items: list[Pick] = []
    kinds: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise PicksError("BAD_ROW", f"{paper} 的 {list_key}[{idx}] 不是对象")
        name = row.get("name")
        if name is None or not str(name).strip():
            raise PicksError(
                "NO_NAME", f"{paper} 的 {list_key}[{idx}] 缺 name——名单口径无法对账"
            )
        score = _as_float(row.get("score"), f"{paper} {list_key}[{idx}]")
        code = row.get("code")
        code = str(code).strip() if code not in (None, "") else ""
        key = code or str(name).strip()
        kinds.add("code" if code else "name")
        items.append(Pick(key=key, name=str(name).strip(), score=score, code=code))

    key_kind = kinds.pop() if len(kinds) == 1 else "mixed"

    turn_key, turn_val = _first(doc, TURNOVER_KEYS)
    turnover: float | None = None
    if isinstance(turn_val, (int, float)) and not isinstance(turn_val, bool):
        turnover = float(turn_val)

    status = str(doc.get("status") or "").strip()
    return PickSet(
        path=str(paper),
        date=str(date_val).strip(),
        items=items,
        key_kind=key_kind,
        turnover=turnover,
        turnover_source=turn_key if turnover is not None else "",
        status=status,
        schema=str(doc.get("schema") or ""),
    )


def compare(
    prod: PickSet,
    lab: PickSet,
    expect_n: int = DEFAULT_EXPECT_N,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """三项逐位比对。纯函数，不读盘、不打印。

    判定顺序（为什么不是「只要有一项缺失就 2」）：
    比对**本身不成立**（日期不同、键口径不同、票没跑通）→ rc=2，此时名单差不是证据；
    比对成立但**已证出差异**（缺票/多票/分数超差/换手不等）→ rc=1，缺的那一项也照列；
    比对成立、三项都没证出差异，但换手一侧没自报 → rc=2（这一项判不了，不能冒充一致）；
    三项都成立 → rc=0。
    """
    invalid: list[str] = []
    gaps: list[str] = []
    diffs: list[str] = []
    names_ok = scores_ok = turnover_ok = False
    turnover_status = "UNAVAILABLE"
    prod_keys = [p.key for p in prod.items]
    lab_keys = [p.key for p in lab.items]
    prod_map = {p.key: p for p in prod.items}
    lab_map = {p.key: p for p in lab.items}
    only_prod = sorted(set(prod_keys) - set(lab_keys))
    only_lab = sorted(set(lab_keys) - set(prod_keys))
    common = sorted(set(prod_keys) & set(lab_keys))
    overlap = len(common)

    over_rows: list[dict[str, Any]] = []
    max_diff = 0.0
    for key in common:
        diff = abs(prod_map[key].score - lab_map[key].score)
        max_diff = max(max_diff, diff)
        if diff > tol:
            over_rows.append(
                {
                    "key": key,
                    "name_prod": prod_map[key].name,
                    "name_lab": lab_map[key].name,
                    "score_prod": prod_map[key].score,
                    "score_lab": lab_map[key].score,
                    "diff": diff,
                }
            )

    # ── 三类：比对不成立(invalid) / 证据缺口(gaps) / 已证差异(diffs) ─────────
    if prod.date != lab.date:
        invalid.append(f"DATE_MISMATCH：生产 {prod.date} vs lab {lab.date}（不同日不能对票）")
    if prod.key_kind != lab.key_kind:
        invalid.append(
            f"KEY_MISMATCH：生产按 {prod.key_kind} 配、lab 按 {lab.key_kind} 配，无法逐位配票"
        )
    for label, ps in (("生产", prod), ("lab", lab)):
        if ps.key_kind == "mixed":
            invalid.append(f"MIXED_KEYS：{label} 同一份文件里既有无 code 也有有 code 的条目")
        if ps.status and ps.status != "ok":
            invalid.append(f"STATUS_NOT_OK：{label} status={ps.status}（这份票本身没跑通）")

    comparable = not invalid
    # 两侧名单集合相同时才谈「条数是不是 30」；集合不同是缺票/多票，属已证差异不属口径问题
    if comparable and not only_prod and not only_lab:
        for label, ps in (("生产", prod), ("lab", lab)):
            if expect_n and len(ps.items) != expect_n:
                gaps.append(
                    f"N_MISMATCH：{label} {len(ps.items)} 条、要求 {expect_n} 条，{expect_n}/{expect_n} 无从判"
                )
                comparable = False
    elif comparable:
        if only_prod:
            diffs.append(f"NAMES_MISSING：lab 缺 {len(only_prod)} 只（仅生产有）")
        if only_lab:
            diffs.append(f"NAMES_EXTRA：lab 多 {len(only_lab)} 只（仅 lab 有）")

    names_ok = comparable and not only_prod and not only_lab and (
        not expect_n or (len(prod.items) == len(lab.items) == expect_n))

    if not invalid:
        if over_rows:
            diffs.append(f"SCORE_OVER：{len(over_rows)} 只超出 {tol:g}（最大差 {max_diff:.3g}）")
        scores_ok = not over_rows
        if prod.turnover is not None and lab.turnover is not None:
            tdiff = abs(prod.turnover - lab.turnover)
            turnover_status = "OK" if tdiff == 0.0 else "DIFF"
            turnover_ok = tdiff == 0.0
            if not turnover_ok:
                diffs.append(
                    f"TURNOVER_DIFF：生产 {prod.turnover!r} vs lab {lab.turnover!r}"
                    f"（差 {tdiff:g}，要求 0.0）"
                )
        else:
            lack = [label for label, ps in (("生产", prod), ("lab", lab)) if ps.turnover is None]
            gaps.append(
                f"TURNOVER_UNAVAILABLE：{'/'.join(lack)} 没自报换手"
                f"（试过 {', '.join(TURNOVER_KEYS)}），这一项判不了"
            )

    # 已证差异优先于「第三项缺证据」：不能因为有项没数据，就把已经看到的缺票当没发生
    if invalid:
        verdict, rc = "INCONCLUSIVE", EXIT_UNDECIDABLE
    elif diffs:
        verdict, rc = "DIFF", EXIT_DIFF
    elif gaps:
        verdict, rc = "INCONCLUSIVE", EXIT_UNDECIDABLE
    else:
        verdict, rc = "PASS", EXIT_PASS

    # 根因线索（推断，不进判据）：同键分数差是「算错几只」还是「换了量纲」，看峰值比
    hints: list[str] = []
    hi_prod = max((abs(p.score) for p in prod.items), default=0.0)
    hi_lab = max((abs(s.score) for s in lab.items), default=0.0)
    if hi_prod > 0 and hi_lab > 0:
        scale = hi_lab / hi_prod
        if not 0.5 <= scale <= 2.0:
            hints.append(
                f"HINT_SCALE：两侧分数峰值 lab/生产 ≈ {scale:.3g}"
                f"（{hi_lab:.4g} vs {hi_prod:.4g}），量纲不同——分数项要先对齐归一化口径再比，"
                "别把量纲差读成「算错了 N 只票」"
            )
    if abs(len(prod.items) - len(lab.items)) >= 3:
        hints.append(
            f"HINT_N：两侧名单 生产 {len(prod.items)} / lab {len(lab.items)}，"
            "规模不同时「缺 N 只」主要是产出口径不同（不是同一类产物），先确认两边应出同一个 N"
        )

    return {
        "verdict": verdict,
        "rc": rc,
        "reasons": invalid + diffs + gaps,
        "invalid": invalid,
        "gaps": gaps,
        "hints": hints,
        "score_peak": {"prod": hi_prod, "lab": hi_lab},
        "prod": {"path": prod.path, "date": prod.date, "n": len(prod.items),
                 "key_kind": prod.key_kind, "status": prod.status,
                 "turnover": prod.turnover, "turnover_source": prod.turnover_source},
        "lab": {"path": lab.path, "date": lab.date, "n": len(lab.items),
                "key_kind": lab.key_kind, "status": lab.status,
                "turnover": lab.turnover, "turnover_source": lab.turnover_source},
        "names": {
            "n_prod": len(prod.items),
            "n_lab": len(lab.items),
            "expect_n": expect_n,
            "overlap": overlap,
            "only_prod": only_prod,
            "only_lab": only_lab,
            "ok": names_ok,
        },
        "scores": {"tol": tol, "max_abs_diff": max_diff, "over": over_rows, "ok": scores_ok},
        "turnover": {
            "prod": prod.turnover,
            "lab": lab.turnover,
            "diff": None if turnover_status == "UNAVAILABLE" else abs(prod.turnover - lab.turnover),
            "status": turnover_status,
            "ok": turnover_ok,
        },
    }


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.6g}" if value != 0 else "0"


def render(payload: dict[str, Any]) -> str:
    meta, cmp_ = payload["meta"], payload["compare"]
    names, scores, turn = cmp_["names"], cmp_["scores"], cmp_["turnover"]
    lines = [
        "# L0 逐位复现核验：同日 lab vs 生产 picks（名单 / 分数 / 换手）",
        "",
        "> `scripts/l0_repro_check.py` 自动生成，勿手改。只读两份落盘 picks，不跑引擎、不碰 `strategy/`。",
        f"> 生成时间：{meta['run_at']}｜生产 `{cmp_['prod']['path']}`（{cmp_['prod']['date']}）",
        f"｜lab `{cmp_['lab']['path']}`（{cmp_['lab']['date']}）",
        "",
        f"## 判定：**{cmp_['verdict']}**（rc={cmp_['rc']}）",
        "",
        "| 项 | 口径 | 实测 | 结果 |",
        "|---|---|---|---|",
        f"| 名单 | {names['expect_n']}/N 全等（无缺失、无多出） "
        f"| 生产 {names['n_prod']} / lab {names['n_lab']}｜重合 {names['overlap']} "
        f"| {'PASS' if names['ok'] else 'FAIL'} |",
        f"| 分数 | 同键最大绝对差 ≤ {scores['tol']:g} "
        f"| 最大差 {_fmt(scores['max_abs_diff'])}｜超差 {len(scores['over'])} 只 "
        f"| {'PASS' if scores['ok'] else 'FAIL'} |",
        f"| 换手 | 差 == 0.0（无容差） "
        f"| 生产 {_fmt(turn['prod'])} / lab {_fmt(turn['lab'])}｜差 {_fmt(turn['diff'])} "
        f"| {turn['status']} |",
        "",
    ]

    next_steps = {
        "PASS": "这三项逐位一致：这份落盘票可以当「lab 复现了生产」的产物级证据（仍不代表收益结论）。",
        "DIFF": "两份产物不是同一批票（或同一量纲）：**不能据此声称 lab 复现了生产**。"
                "先按下面「根因线索」核对产出口径（同名同日、同一 N、同一归一化）；"
                "只想判代码忠实性，走重跑口径 `python strategy_lab/parity.py`。",
        "INCONCLUSIVE": "这份比对不成立（见上表未通过项）：先补齐输入（同日、同键口径、"
                        "换手来源、两边同一 N），再重跑本脚本；**不要**把 2 读成 PASS。",
    }[cmp_["verdict"]]
    lines += ["## 结论与下一步", "", next_steps, ""]
    if cmp_["reasons"]:
        lines += ["## 未通过项（逐条）", ""]
        lines += [f"- {r}" for r in cmp_["reasons"]]
        lines.append("")
    else:
        lines += ["## 未通过项（逐条）", "", "- 无：三项逐位一致。", ""]

    lines += ["## 名单差异（逐只）", ""]
    if names["only_prod"] or names["only_lab"]:
        lines += ["| 方向 | 代码/名称 |", "|---|---|"]
        lines += [f"| 仅生产有（lab 缺） | {k} |" for k in names["only_prod"]]
        lines += [f"| 仅 lab 有（生产无） | {k} |" for k in names["only_lab"]]
        lines.append("")
    else:
        lines += ["无：两侧名单集合相同。", ""]

    lines += ["## 分数超差（逐只）", ""]
    if scores["over"]:
        lines += ["| 键 | 生产 score | lab score | 绝对差 |", "|---|---|---|---|"]
        lines += [
            f"| {r['key']} | {r['score_prod']:.6f} | {r['score_lab']:.6f} | {r['diff']:.3g} |"
            for r in scores["over"]
        ]
        lines.append("")
    else:
        lines += ["无：同键分数全在容差内（或没有可比键）。", ""]

    if cmp_.get("hints"):
        lines += ["## 根因线索（推断，不进判据）", ""]
        lines += [f"- {h}" for h in cmp_["hints"]]
        lines.append("")

    lines += [
        "## 换手来源",
        "",
        f"- 生产：`{cmp_['prod']['turnover_source'] or '未提供'}` → {_fmt(turn['prod'])}",
        f"- lab：`{cmp_['lab']['turnover_source'] or '未提供'}` → {_fmt(turn['lab'])}",
        "",
        "## 口径与边界",
        "",
        "- 只比**已落盘的票**；「代码是否忠实」仍由 `strategy_lab/parity.py` 重跑口径回答，两者互补。",
        "- 匹配键优先用 `code`（生产的 `name` 是中文简称、lab 常填代码，按 name 比会全错）；"
        "两侧键口径不同直接判不了，不硬配。",
        "- 换手要求严格相等（README 规则 4「差 0.0」），不做浮点容差；任一侧没自报或值为 null 就是判不了。",
        "- rc=2 是「输入不足」：别把它当 PASS，也别把它当「复现失败」——含义是这份比对不成立。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L0 逐位复现核验器（同日 picks 三比）")
    ap.add_argument("--prod", required=True, help="生产 picks JSON")
    ap.add_argument("--lab", required=True, help="lab picks JSON")
    ap.add_argument("--expect-n", type=int, default=DEFAULT_EXPECT_N,
                    help=f"名单应有多少条（默认 {DEFAULT_EXPECT_N}；0=不校验条数）")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL, help="分数绝对差阈值（默认 1e-12）")
    ap.add_argument("--json", dest="json_out", help="另存机器可读结果")
    ap.add_argument("--md-out", default="", help=f"写报告（如 {DEFAULT_REPORT}）")
    ap.add_argument("--print", dest="print_only", action="store_true", help="只打印，不写任何文件")
    args = ap.parse_args(argv)

    try:
        prod = load_picks(args.prod)
        lab = load_picks(args.lab)
    except PicksError as exc:
        print(f"UNDECIDABLE｜{exc.code}｜{exc.detail}", file=sys.stderr)
        if not args.print_only and args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(
                "# L0 逐位复现核验\n\n## 判定：**UNDECIDABLE**（rc=2）\n\n"
                f"- 输入读不出来：`{exc.code}` {exc.detail}\n", encoding="utf-8")
        return EXIT_UNDECIDABLE

    cmp_ = compare(prod, lab, expect_n=args.expect_n, tol=args.tol)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/l0_repro_check.py",
            "expect_n": args.expect_n,
            "tol": args.tol,
        },
        "compare": cmp_,
    }

    names, scores, turn = cmp_["names"], cmp_["scores"], cmp_["turnover"]
    print(
        f"{cmp_['verdict']}｜rc={cmp_['rc']}｜名单 {names['overlap']}/{names['expect_n']}"
        f"（生产 {names['n_prod']} / lab {names['n_lab']}）"
        f"｜缺 {len(names['only_prod'])} 多 {len(names['only_lab'])}"
        f"｜分数最大差 {scores['max_abs_diff']:.3g}（超差 {len(scores['over'])}）"
        f"｜换手 {turn['status']} 差 {_fmt(turn['diff'])}",
        flush=True,
    )
    for reason in cmp_["reasons"]:
        print(f"  - {reason}", flush=True)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.md_out and not args.print_only:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render(payload), encoding="utf-8")
        print(f"报告 → {out}", flush=True)
    return cmp_["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
