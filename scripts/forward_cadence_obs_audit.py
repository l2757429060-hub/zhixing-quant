"""cadence_obs × predicted_cost.basket 同源核验（q-618，只读）。

首条真实前瞻快照 2026-12-07 22:30 才落盘；在那之前要能**一条命令**回答一件事：

    ``cadence_obs`` 两档（monthly / quarterly）的当日名单，和 ``predicted_cost.basket``
    的名单，是不是同一份 ``predictions.consensus`` 前 30？

口径出处 ``pipeline/forward_ledger.py`` 模块文档：``cadence_obs`` 的 ``source_basis``
自报「predictions.consensus 按排名前 30（与 predicted_cost.basket 同一名单口径）」，
两处各自独立构造，谁先漂移都只有对账能看出来。

三条判据（每条对应一类失败，互不吞并）::

    名单错位  某个名单与 consensus 前缀逐位不等（含两档与成本篮子互不相等）
    篮子缺数  声明只数 / 实际只数与 consensus 可用只数（≤30）不符
    时点不符  trade_date / as_of / signal_date / history 末日晚于当日

另外单列``字段缺失``（老行没有这两个键），不混进上面三类。

用法（本机必须用仓库 .venv，``pipeline/__init__`` 会 import pandas）::

    .venv\\Scripts\\python.exe scripts/forward_cadence_obs_audit.py            # 默认干跑 12-04 真记录
    .venv\\Scripts\\python.exe scripts/forward_cadence_obs_audit.py --json
    .venv\\Scripts\\python.exe scripts/forward_cadence_obs_audit.py --demo-bad  # 3 类负样本各自命中

退出码：0=PASS（无发现）；1=FAIL（有发现）；2=台账读不了。

**只读**：打开台账读 JSON、在内存里用生产构造函数补齐缺块（12-04 老行没有这两个键），
不写台账、不写归档、不改 schema、不自动修复；跑前跑后打印台账 sha256 供核对。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_LEDGER = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: 成本篮子与节奏名单共同的上限（``COST_BASKET_MAX`` / ``CADENCE_TOP_N``）。
TOP_N = 30

CLASS_NAME_MISMATCH = "名单错位"
CLASS_BASKET_SHORT = "篮子缺数"
CLASS_TIMEPOINT = "时点不符"
CLASS_MISSING = "字段缺失"
CLASSES: tuple[str, ...] = (
    CLASS_NAME_MISMATCH, CLASS_BASKET_SHORT, CLASS_TIMEPOINT, CLASS_MISSING,
)

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_BAD_LEDGER = 2


# ───────────────────────────────────────────────────────────── 纯函数判据
def _dedup_codes(consensus: Sequence[dict] | None) -> list[str]:
    """consensus → 去空、去重（保留首次出现）的 code 序列；与 ``_cadence_basket`` 同口径。"""
    out: list[str] = []
    seen: set[str] = set()
    for item in consensus or []:
        code = str(item.get("code", "")).strip()
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(code)
    return out


def _finding(cls: str, field: str, detail: str) -> dict[str, str]:
    return {"class": cls, "field": field, "detail": detail}


def _first_diff(got: Sequence[str], want: Sequence[str]) -> int | None:
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return i
    return None


def _audit_code_list(
    field: str,
    got: Sequence[str],
    want: Sequence[str],
    label: str,
) -> list[dict[str, str]]:
    """一个名单 vs 期望前缀：先报错位（逐位），再报缺数（只数）。"""
    findings: list[dict[str, str]] = []
    idx = _first_diff(got, want)
    if idx is not None:
        findings.append(_finding(
            CLASS_NAME_MISMATCH, field,
            f"{label} 第 {idx + 1} 位不一致：台账 {got[idx]!r} vs consensus {want[idx]!r}"
        ))
    if len(got) != len(want):
        if len(got) < len(want):
            detail = (f"{label} 只数 {len(got)} < consensus 可用 {len(want)}"
                      f"（缺 {len(want) - len(got)} 只：{'/'.join(want[len(got):])}）")
        else:
            detail = (f"{label} 只数 {len(got)} > consensus 可用 {len(want)}"
                      f"（多出 {len(got) - len(want)} 只，不是 consensus 前缀）")
        findings.append(_finding(CLASS_BASKET_SHORT, field, detail))
    return findings


def audit_record(
    record: dict[str, Any],
    *,
    top_n: int = TOP_N,
    ledger_records: Sequence[dict] | None = None,
) -> dict[str, Any]:
    """逐条核验一行快照；返回 ``{verdict, findings, summary}``，纯读不写。"""
    trade_date = str(record.get("trade_date") or "")
    consensus = (record.get("predictions") or {}).get("consensus") or []
    raw_codes = [str(i.get("code", "")).strip() for i in consensus if str(i.get("code", "")).strip()]
    dedup_codes = _dedup_codes(consensus)
    cost_want = raw_codes[:TOP_N]
    cadence_want = dedup_codes[:top_n]

    findings: list[dict[str, str]] = []
    cost = record.get("predicted_cost")
    cadence_obs = record.get("cadence_obs")

    # ── 字段缺失（老行）：只报一次，不混进三类
    if not isinstance(cost, dict):
        findings.append(_finding(CLASS_MISSING, "predicted_cost", "缺字段（老行无此键）"))
    if not isinstance(cadence_obs, dict):
        findings.append(_finding(CLASS_MISSING, "cadence_obs", "缺字段（老行无此键）"))

    # ── 成本篮子
    basket = (cost or {}).get("basket") if isinstance(cost, dict) else None
    cost_codes: list[str] = []
    if isinstance(basket, dict):
        cost_codes = [str(c).strip() for c in (basket.get("codes") or [])]
        findings += _audit_code_list("predicted_cost.basket.codes", cost_codes, cost_want, "成本篮子")
        size = basket.get("size")
        if size != len(cost_codes):
            findings.append(_finding(
                CLASS_BASKET_SHORT, "predicted_cost.basket.size",
                f"声明 size={size!r} != 实际 codes 只数 {len(cost_codes)}"
            ))
        consensus_count = basket.get("consensus_count")
        if consensus_count != len(raw_codes):
            findings.append(_finding(
                CLASS_BASKET_SHORT, "predicted_cost.basket.consensus_count",
                f"consensus_count={consensus_count!r} != predictions.consensus 只数 {len(raw_codes)}"
            ))
    elif isinstance(cost, dict):
        findings.append(_finding(CLASS_MISSING, "predicted_cost.basket", "缺 basket 子块"))

    # ── 节奏两档
    if isinstance(cadence_obs, dict):
        top = cadence_obs.get("top_n")
        if top != top_n:
            findings.append(_finding(
                CLASS_NAME_MISMATCH, "cadence_obs.top_n",
                f"top_n={top!r} != 口径 {top_n}（两档名单上限不一致即为不同源）"
            ))
        for name in ("monthly", "quarterly"):
            block = (cadence_obs.get("cadences") or {}).get(name)
            if not isinstance(block, dict):
                findings.append(_finding(CLASS_MISSING, f"cadence_obs.cadences.{name}", "缺该档"))
                continue
            codes = [str(c).strip() for c in (block.get("basket_codes") or [])]
            findings += _audit_code_list(
                f"cadence_obs.cadences.{name}.basket_codes", codes, cadence_want, f"{name} 名单",
            )
            if block.get("top_n") != top:
                findings.append(_finding(
                    CLASS_NAME_MISMATCH, f"cadence_obs.cadences.{name}.top_n",
                    f"档内 top_n={block.get('top_n')!r} != 顶层 {top!r}"
                ))
            if isinstance(basket, dict) and codes != cost_codes:
                idx = _first_diff(codes, cost_codes)
                findings.append(_finding(
                    CLASS_NAME_MISMATCH, f"cadence_obs.cadences.{name}.basket_codes",
                    (f"与成本篮子第 {idx + 1} 位不一致：{codes[idx]!r} vs {cost_codes[idx]!r}"
                     if idx is not None else
                     f"与成本篮子只数不等：{len(codes)} vs {len(cost_codes)}")
                ))

    # ── 时点
    def _tp(field: str, got: Any, want: str, what: str) -> None:
        if got != want:
            findings.append(_finding(CLASS_TIMEPOINT, field, f"{what}={got!r} != trade_date {want!r}"))

    if isinstance(cost, dict):
        _tp("predicted_cost.trade_date", cost.get("trade_date"), trade_date, "成本块 trade_date")
    if isinstance(cadence_obs, dict):
        _tp("cadence_obs.trade_date", cadence_obs.get("trade_date"), trade_date, "观测块 trade_date")
        for name in ("monthly", "quarterly"):
            block = (cadence_obs.get("cadences") or {}).get(name)
            if isinstance(block, dict):
                _tp(f"cadence_obs.cadences.{name}.as_of", block.get("as_of"), trade_date, f"{name}.as_of")
        hist = cadence_obs.get("history") or {}
        last = hist.get("last_date")
        if last is not None and str(last) >= trade_date:
            findings.append(_finding(
                CLASS_TIMEPOINT, "cadence_obs.history.last_date",
                f"历史末日晚于/等于当日：last_date={last!r} >= trade_date {trade_date!r}（当日行被当成了历史）"
            ))
    _tp("data_cutoff.signal_date", (record.get("data_cutoff") or {}).get("signal_date"), trade_date, "data_cutoff.signal_date")

    # ── history.records 与台账更早的「不同交易日」数
    if isinstance(cadence_obs, dict) and ledger_records is not None:
        earlier = sorted({
            str(r.get("trade_date") or "")
            for r in ledger_records
            if str(r.get("trade_date") or "") and str(r.get("trade_date")) < trade_date
        })
        hist = cadence_obs.get("history") or {}
        got = hist.get("records")
        if got != len(earlier):
            findings.append(_finding(
                CLASS_TIMEPOINT, "cadence_obs.history.records",
                f"history.records={got!r} != 台账更早交易日数 {len(earlier)}（{'/'.join(earlier) or '空'}）"
            ))

    warnings: list[str] = []
    if not raw_codes:
        warnings.append(
            "consensus 为空：三份名单同为 0 只，同源核验无从落地——PASS 只表示「没有冲突」，"
            "不表示「已验证」（空名单的降级说明归 prep_obs_field_schema 的 today_predictions_empty）"
        )

    by_class = {c: 0 for c in CLASSES}
    for f in findings:
        by_class[f["class"]] = by_class.get(f["class"], 0) + 1
    return {
        "trade_date": trade_date,
        "run_id": record.get("run_id"),
        "consensus_count": len(raw_codes),
        "cost_basket_size": len(cost_codes),
        "cadence_basket_sizes": {
            name: len(((cadence_obs or {}).get("cadences") or {}).get(name, {}).get("basket_codes") or [])
            for name in ("monthly", "quarterly")
        } if isinstance(cadence_obs, dict) else {},
        "findings": findings,
        "warnings": warnings,
        "by_class": by_class,
        "verdict": "FAIL" if findings else "PASS",
    }


# ───────────────────────────────────────────────────── 干跑补齐（生产同源构造函数）
def dry_run_record(
    record: dict[str, Any],
    *,
    top_n: int = TOP_N,
    ledger_records: Sequence[dict] | None = None,
    data_dir: Any = None,
) -> dict[str, Any]:
    """把缺 ``predicted_cost`` / ``cadence_obs`` 的老行**在内存里**补齐成首条快照形状。

    只调生产构造函数（与 ``build_daily_snapshot`` 同参同序），返回新 dict；
    ``record`` 本身不被修改，台账文件不被写。
    """
    from pipeline.forward_ledger import build_cadence_observation, predicted_cost_block

    trade_date = str(record["trade_date"])
    consensus = (record.get("predictions") or {}).get("consensus") or []
    filled = dict(record)
    if not isinstance(filled.get("predicted_cost"), dict):
        filled["predicted_cost"] = predicted_cost_block(
            [item.get("code") for item in consensus], trade_date, data_dir)
    if not isinstance(filled.get("cadence_obs"), dict):
        history = ledger_records
        if history is None:
            history = []
        filled["cadence_obs"] = build_cadence_observation(trade_date, consensus, history, top_n=top_n)
    return filled


# ─────────────────────────────────────────────────────────────────── 负样本
def demo_bad_cases(
    record: dict[str, Any],
    *,
    top_n: int = TOP_N,
    ledger_records: Sequence[dict] | None = None,
    data_dir: Any = None,
) -> list[dict[str, Any]]:
    """用同一行真记录造 3 个负样本，每个只破坏一处，返回 [{name, expect, record}]。"""
    import copy

    base = dry_run_record(record, top_n=top_n, ledger_records=ledger_records, data_dir=data_dir)
    if not base["predicted_cost"]["basket"]["codes"]:
        raise ValueError("这一行 consensus 为空，三份名单都是 0 只，造不出名单/只数负样本")
    cases: list[dict[str, Any]] = []

    # 1) 名单错位：三份名单同一位置换成不在 consensus 里的代码
    bad = copy.deepcopy(base)
    bogus = "600519" if "600519" not in base["predicted_cost"]["basket"]["codes"] else "000002"
    bad["predicted_cost"]["basket"]["codes"][0] = bogus
    for name in ("monthly", "quarterly"):
        bad["cadence_obs"]["cadences"][name]["basket_codes"][0] = bogus
    cases.append({"name": "名单错位", "expect": CLASS_NAME_MISMATCH, "mutate": "basket.codes[0] → 非 consensus 代码", "record": bad})

    # 2) 篮子缺数：三份名单各少最后一只，size 同步（只数对不上可用只数）
    bad = copy.deepcopy(base)
    for block in [bad["predicted_cost"]["basket"]] + [
        bad["cadence_obs"]["cadences"][n] for n in ("monthly", "quarterly")
    ]:
        key = "codes" if "codes" in block else "basket_codes"
        block[key] = block[key][:-1]
        if "size" in block:
            block["size"] = len(block[key])
    cases.append({"name": "篮子缺数", "expect": CLASS_BASKET_SHORT, "mutate": "各名单去尾一只 + size 同步", "record": bad})

    # 3) 时点不符：观测块的 trade_date 挪到前一日
    bad = copy.deepcopy(base)
    prev = "2026-12-03"
    bad["cadence_obs"]["trade_date"] = prev
    cases.append({"name": "时点不符", "expect": CLASS_TIMEPOINT, "mutate": f"cadence_obs.trade_date → {prev}", "record": bad})

    return cases


# ────────────────────────────────────────────────────────────────────── CLI
def _sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _load_ledger(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("records") if isinstance(data, dict) else data
    if not isinstance(records, list):
        raise ValueError("台账结构不是 {records: [...]} 或 [...]")
    return [r for r in records if isinstance(r, dict)]


def _pick(records: Iterable[dict[str, Any]], trade_date: str | None) -> dict[str, Any]:
    rows = list(records)
    if not rows:
        raise ValueError("台账没有任何快照行")
    if trade_date:
        hits = [r for r in rows if r.get("trade_date") == trade_date]
        if not hits:
            raise ValueError(f"台账没有 trade_date={trade_date} 的行")
        return hits[-1]
    return rows[-1]


def _render(result: dict[str, Any], *, source: dict[str, Any]) -> str:
    lines = [
        "# cadence_obs × predicted_cost.basket 同源核验（q-618）",
        "",
        f"- 台账：`{source['ledger']}`（sha256_12={source['sha_before']}，只读）",
        f"- 记录：trade_date={result['trade_date']} run_id={result['run_id']}（{source['mode']}）",
        f"- 名单：consensus={result['consensus_count']} 只 → 成本篮子 {result['cost_basket_size']} 只"
        f" / 月档 {result['cadence_basket_sizes'].get('monthly', 0)} 只"
        f" / 季档 {result['cadence_basket_sizes'].get('quarterly', 0)} 只",
        "",
    ]
    if result["findings"]:
        lines.append("| 类别 | 字段 | 明细 |")
        lines.append("|---|---|---|")
        for f in result["findings"]:
            lines.append(f"| {f['class']} | `{f['field']}` | {f['detail']} |")
    else:
        lines.append("三类判据各 0 条：名单同源、只数一致、时点一致。")
    if result.get("warnings"):
        for w in result["warnings"]:
            lines.append(f"告警：{w}")
    lines += [
        "",
        "计数：" + "｜".join(f"{c} {result['by_class'].get(c, 0)} 条" for c in CLASSES),
        f"判定：**{result['verdict']}**",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="cadence_obs × predicted_cost.basket 同源核验（只读）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER), help="台账路径")
    ap.add_argument("--date", default=None, help="指定 trade_date（默认台账最后一行）")
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--json", action="store_true", help="机读输出")
    ap.add_argument("--demo-bad", action="store_true", help="3 类负样本各自命中（不读台账内容，只借真记录的 consensus）")
    args = ap.parse_args(argv)

    ledger = Path(args.ledger)
    if not ledger.exists():
        print(f"台账读不了：{ledger} 不存在", file=sys.stderr)
        return EXIT_BAD_LEDGER
    sha_before = _sha12(ledger)
    try:
        records = _load_ledger(ledger)
        record = _pick(records, args.date)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"台账读不了：{exc}", file=sys.stderr)
        return EXIT_BAD_LEDGER

    mode = "台账行自带两字段，直接核验" if isinstance(record.get("predicted_cost"), dict) and \
        isinstance(record.get("cadence_obs"), dict) else "老行缺字段 → 生产构造函数内存干跑（不落盘）"

    if args.demo_bad:
        try:
            cases = demo_bad_cases(record, top_n=args.top_n, ledger_records=records)
        except ValueError as exc:
            print(f"--demo-bad 造不出负样本：{exc}", file=sys.stderr)
            return EXIT_BAD_LEDGER
        failed = 0
        payload = []
        for i, case in enumerate(cases, 1):
            res = audit_record(case["record"], top_n=args.top_n, ledger_records=records)
            hit = res["by_class"].get(case["expect"], 0) > 0
            others = sorted(c for c, n in res["by_class"].items() if n and c != case["expect"])
            failed += 0 if (hit and not others) else 1
            payload.append({"case": case["name"], "mutate": case["mutate"],
                            "expect": case["expect"], "hit": hit, "others": others,
                            "verdict": res["verdict"], "findings": res["findings"]})
            if not args.json:
                print(f"[{i}/{len(cases)}] {case['name']}：{case['mutate']}")
                for f in res["findings"]:
                    print(f"    {res['verdict']}  {f['class']}  {f['field']}  {f['detail']}")
                print(f"    期望命中 {case['expect']} → {'YES' if hit else 'NO'}；漏到别类 {others or '无'}")
        if args.json:
            print(json.dumps({"ledger": str(ledger), "sha_before": sha_before, "mode": "demo-bad",
                              "cases": payload, "bad": failed}, ensure_ascii=False, indent=2))
        sha_after = _sha12(ledger)
        if sha_after != sha_before:
            print(f"台账被改动！{sha_before} → {sha_after}", file=sys.stderr)
            return EXIT_BAD_LEDGER
        return EXIT_PASS if failed == 0 else EXIT_FAIL

    filled = dry_run_record(record, top_n=args.top_n, ledger_records=records)
    result = audit_record(filled, top_n=args.top_n, ledger_records=records)
    sha_after = _sha12(ledger)
    source = {"ledger": str(ledger), "sha_before": sha_before, "mode": mode}
    if args.json:
        print(json.dumps({"source": source, "sha_after": sha_after, **result}, ensure_ascii=False, indent=2))
    else:
        print(_render(result, source=source))
        print(f"\n台账 sha256_12 跑前/跑后：{sha_before}/{sha_after}")
    if sha_after != sha_before:
        print(f"台账被改动！{sha_before} → {sha_after}", file=sys.stderr)
        return EXIT_BAD_LEDGER
    return EXIT_PASS if result["verdict"] == "PASS" else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
