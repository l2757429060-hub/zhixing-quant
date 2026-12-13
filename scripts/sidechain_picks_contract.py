"""sidechain picks 字段契约巡检（q-797，纯只读）

为什么需要：q-792 给 ``reports/strategy_lab/sidechain/<exp>/picks_YYYYMMDD.json`` 补了四个
可核对字段（``data_cutoff.as_of`` / ``n_scored`` / ``scored_codes_n`` 与
``reconciliation.baseline_source``），但落盘器一旦回归（比如又把 trade_date 写成
last_bar_date、或拿 len(top) 冒充 n_scored），没有任何闸门会当场报出来；写入端单测只保护
"写的时候对"，保护不了"已经落盘的那批文件还是不是对的口径"。

四条判定（逐文件，违规逐条打印，任一违规 rc=1）：
  1) ``n_scored >= len(top)``：名单不可能比进评分的票还多（截断后 top 只能更少）；
  2) ``scored_codes_n <= n_scored``：不重复代码数不可能超过评分票数；
  3) ``last_bar_date <= as_of`` 且 ``status=ok`` 时非空：数据截止日不能晚于请求日，
     ok 的名单不能声称"没有 bar"；
  4) ``baseline_source ∈ {self_copy, independent_file, independent_run, missing}``：
     来源必须诚实标注，拼错的值等于没标。

旧格式（q-792 之前落盘的 picks，三个新标记 as_of / n_scored / baseline_source 全缺）
判 ``legacy`` 跳过、逐文件计数——历史 5 份 ``_baseline`` 是审计锚点，不回填、也不误报。
只出现部分新字段的文件算 ``partial_schema`` 违规（半新半旧比全旧更危险）。

只读：不 import 引擎、不改 picks、不跑回测、不写 ``strategy/``。

退出码：0 = 全部 checked 文件合规；1 = 有违规；2 = 输入缺失/没有 picks。

用法::
    python scripts/sidechain_picks_contract.py
    python scripts/sidechain_picks_contract.py --root data/probe/q792_smoke --json
    python scripts/sidechain_picks_contract.py \
        --root reports/strategy_lab/sidechain data/probe/q792_smoke \
        --md-out reports/sidechain_picks_contract_2026.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "reports" / "strategy_lab" / "sidechain"
BASELINE_SOURCES = ("self_copy", "independent_file", "independent_run", "missing")


def _int(value: Any) -> int | None:
    """严格取整数：bool/float/字符串一律不当整数用（口径字段不允许被悄悄强转）。"""
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


def _date(value: Any) -> date | None:
    """把 'YYYY-MM-DD' 或 ISO 时间戳的前 10 位解析成 date；解析不了返回 None。"""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def inspect(doc: dict[str, Any]) -> dict[str, Any]:
    """单文件判定；返回 legacy 标记、违规清单与读出的字段值（供渲染/测试）。"""
    cutoff = doc.get("data_cutoff") or {}
    rec = doc.get("reconciliation") or {}
    status = str(doc.get("status") or "")
    top = doc.get("top") or []
    n_top = len(top)

    has_as_of = "as_of" in cutoff
    has_n_scored = "n_scored" in cutoff or "n_scored" in rec
    has_scored_n = "scored_codes_n" in cutoff or "scored_codes_n" in rec
    has_source = "baseline_source" in rec

    # 旧格式：三个新标记全缺（q-792 之前的历史 picks 就是这种）
    legacy = not (has_as_of or has_n_scored or has_source)

    fields = {
        "status": status,
        "as_of": cutoff.get("as_of"),
        "last_bar_date": cutoff.get("last_bar_date"),
        "n_scored": cutoff.get("n_scored", rec.get("n_scored")),
        "scored_codes_n": cutoff.get("scored_codes_n", rec.get("scored_codes_n")),
        "baseline_source": rec.get("baseline_source"),
        "n_top": n_top,
    }
    if legacy:
        return {"legacy": True, "violations": [], "fields": fields}

    problems: list[str] = []
    missing = [k for k, present in
               (("as_of", has_as_of), ("n_scored", has_n_scored),
                ("baseline_source", has_source)) if not present]
    if missing:
        problems.append("partial_schema: 新字段只出现一部分，缺 " + ",".join(missing))

    # 1) as_of 必须是合法日期
    as_of = _date(cutoff.get("as_of"))
    if has_as_of and as_of is None:
        problems.append(f"as_of_invalid: {cutoff.get('as_of')!r} 不是 YYYY-MM-DD")

    # 3) last_bar_date：非空、不晚于 as_of
    if "last_bar_date" not in cutoff:
        problems.append("last_bar_date_missing: 新格式文件缺 data_cutoff.last_bar_date")
    else:
        raw_last = cutoff.get("last_bar_date")
        last = _date(raw_last)
        if raw_last in (None, "") and status == "ok":
            problems.append("last_bar_date_empty: status=ok 但 last_bar_date 为空")
        elif raw_last not in (None, "") and last is None:
            problems.append(f"last_bar_date_invalid: {raw_last!r} 不是 YYYY-MM-DD")
        if last is not None and as_of is not None and last > as_of:
            problems.append(f"last_bar_date_after_as_of: {last} > {as_of}")

    # 1) n_scored >= len(top)；2) scored_codes_n <= n_scored
    n_scored = _int(cutoff.get("n_scored", rec.get("n_scored")))
    scored_n = _int(cutoff.get("scored_codes_n", rec.get("scored_codes_n")))
    if has_n_scored:
        if n_scored is None:
            if cutoff.get("n_scored") is not None or rec.get("n_scored") is not None:
                problems.append("n_scored_invalid: 不是整数")
            elif n_top:
                problems.append(f"n_scored_missing: 有 {n_top} 只 top 却 n_scored=null（截断不可见）")
        else:
            if n_scored < 0:
                problems.append(f"n_scored_negative: {n_scored}")
            if n_scored < n_top:
                problems.append(f"n_scored_below_top: n_scored={n_scored} < len(top)={n_top}")
    if n_scored is not None and not has_scored_n:
        problems.append("scored_codes_n_missing: n_scored 有值但 scored_codes_n 缺失")
    if scored_n is not None and n_scored is None:
        problems.append("scored_codes_n_without_n_scored: scored_codes_n 有值但 n_scored 缺失")
    if scored_n is not None and n_scored is not None:
        if scored_n < 0:
            problems.append(f"scored_codes_n_negative: {scored_n}")
        if scored_n > n_scored:
            problems.append(f"scored_codes_n_above_n_scored: {scored_n} > {n_scored}")

    # 4) baseline_source 四值
    src = rec.get("baseline_source")
    if has_source and src not in BASELINE_SOURCES:
        problems.append(f"baseline_source_invalid: {src!r} 不在 {list(BASELINE_SOURCES)}")

    # 补充契约：ok 的名单不能是空的（否则 status 与 top 互相矛盾）
    if status == "ok" and n_top == 0:
        problems.append("status_ok_without_top: status=ok 但 top 为空")

    return {"legacy": False, "violations": problems, "fields": fields}


def check_file(path: Path) -> dict[str, Any]:
    rel = path.as_posix().replace(ROOT.as_posix() + "/", "")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"file": rel, "legacy": False, "violations": [f"input_error: {exc}"],
                "fields": {}}
    if not isinstance(doc, dict):
        return {"file": rel, "legacy": False, "violations": ["input_error: 顶层不是 JSON 对象"],
                "fields": {}}
    row = inspect(doc)
    row["file"] = rel
    row["exp"] = doc.get("exp", path.parent.name)
    row["trade_date"] = doc.get("trade_date")
    row["schema"] = doc.get("schema")
    return row


def audit(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    files = sorted(root.rglob("picks_*.json")) if root.exists() else []
    rows = [check_file(p) for p in files]
    legacy = [r for r in rows if r["legacy"]]
    checked = [r for r in rows if not r["legacy"]]
    failed = [r for r in checked if r["violations"]]
    return {
        "root": root.as_posix(),
        "files": len(rows),
        "legacy_count": len(legacy),
        "checked_count": len(checked),
        "failed_count": len(failed),
        "violation_count": sum(len(r["violations"]) for r in failed),
        "rows": rows,
    }


def combine(payloads: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """多根扫描汇总；逐根明细放 `per_root`，总分用于 rc 与报告头。"""
    rows = [r for p in payloads for r in p["rows"]]
    return {
        "roots": [p["root"] for p in payloads],
        "per_root": [{k: p[k] for k in ("root", "files", "legacy_count",
                                        "checked_count", "failed_count", "violation_count")}
                     for p in payloads],
        "files": len(rows),
        "legacy_count": sum(p["legacy_count"] for p in payloads),
        "checked_count": sum(p["checked_count"] for p in payloads),
        "failed_count": sum(p["failed_count"] for p in payloads),
        "violation_count": sum(p["violation_count"] for p in payloads),
        "rows": rows,
    }


def render(payload: dict[str, Any]) -> str:
    lines = [
        "# sidechain picks 字段契约巡检（q-797）",
        "",
        "> 自动生成，只读：`python scripts/sidechain_picks_contract.py`。"
        "不 import 引擎、不改历史 picks、不碰 `strategy/`。",
        f"> 扫描根：{'、'.join('`' + r + '`' for r in payload.get('roots') or [payload.get('root', '')])}"
        f"｜文件 {payload['files']} 份"
        f"（legacy {payload['legacy_count']}｜checked {payload['checked_count']}）"
        f"｜违规 {payload['violation_count']} 条（{payload['failed_count']} 份文件）",
        "",
        "## 逐文件结果",
        "",
        "| 文件 | 状态 | legacy/checked | len(top) | n_scored | scored_codes_n | as_of | last_bar_date | baseline_source | 违规 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["rows"]:
        f = r.get("fields") or {}
        bucket = "legacy" if r["legacy"] else "checked"
        bad = "；".join(r["violations"]) if r["violations"] else "—"

        def show(key: str) -> str:
            value = f.get(key)
            return "—" if value is None or value == "" else str(value)

        lines.append(
            f"| {r['file']} | {show('status')} | {bucket} | {show('n_top')} "
            f"| {show('n_scored')} | {show('scored_codes_n')} "
            f"| {show('as_of')} | {show('last_bar_date')} "
            f"| {show('baseline_source')} | {bad} |"
        )
    lines += [
        "",
        "## 口径",
        "",
        "- 新格式四个字段：`data_cutoff.as_of` / `n_scored` / `scored_codes_n`、"
        "`reconciliation.baseline_source`（q-792 引入）。",
        "- 旧格式（三个新标记全缺）判 `legacy` 跳过：历史 `_baseline` picks 是审计锚点，不回填。",
        "- 只出现部分新字段 = `partial_schema` 违规；四项判定见脚本头部文档。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="sidechain picks 字段契约巡检（只读）")
    ap.add_argument("--root", nargs="+", default=[str(DEFAULT_ROOT)],
                    help="一个或多个扫描根（默认 reports/strategy_lab/sidechain；冒烟可指 data/probe/...）")
    ap.add_argument("--json", action="store_true", help="打印机器可读结果")
    ap.add_argument("--md-out", default="")
    args = ap.parse_args(argv)

    try:
        payload = combine([audit(Path(r)) for r in args.root])
    except OSError as exc:
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2
    if payload["files"] == 0:
        print(f"EMPTY: {'、'.join(args.root)} 下没有 picks_*.json", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"FILES {payload['files']}｜legacy {payload['legacy_count']}"
              f"｜checked {payload['checked_count']}"
              f"｜violations {payload['violation_count']}")
        for p in payload.get("per_root") or []:
            print(f"  - {p['root']}：files {p['files']}｜legacy {p['legacy_count']}"
                  f"｜checked {p['checked_count']}｜violations {p['violation_count']}")
        for r in payload["rows"]:
            if r["legacy"]:
                print(f"LEGACY {r['file']}（旧格式，跳过判定）")
            elif r["violations"]:
                for v in r["violations"]:
                    print(f"FAIL {r['file']}: {v}")
            else:
                print(f"PASS {r['file']}")

    if args.md_out:
        Path(args.md_out).write_text(render(payload), encoding="utf-8")
        print(f"写入 {args.md_out}")
    return 1 if payload["failed_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
