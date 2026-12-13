"""sizing_full_ab 自报指标 vs dump 逐日复算 对账（q-767，只读）。

`reports/sizing_full_ab_2026.md` 的对照表由 `research/sizing_fuse_ab.py --merge`
机器生成，数字来自引擎 `metrics()` 的返回值，报告本身无法自证。本脚本回到
dump 的**逐日净值序列**（`data/logs/q387_b020_engine.json` 的 `navs.cash` /
`navs.nav`），按与 `research/sizing_fuse_ab.py:159-209` 相同的公式重算四个指标：

* ``total_return_pct`` = ``navs[-1].nav / initial_cash - 1``（initial_cash 默认 100 万）
* ``max_dd_pct``        = ``min(nav / nav.cummax() - 1)``（含首行 2021-12-03 建仓快照）
* ``avg_exposure_pct``  = ``mean(1 - cash/nav)``（全 1213 行，含首行）
* ``end_exposure_pct``  = 最后一行 ``1 - cash/nav``

再与两个自报来源逐项对比：

1. dump 自身 `rows[*]`（按 ``sizing`` 字段认臂）里同样的四个字段；
2. 报告正文「对照表」里 `cash/research` / `nav/research` 两行的四列。

任一 |差| > 0.01（百分点，两边都已是 2 位小数）即 rc=1 并把差异项列出来。
只读：不重跑引擎、不改 dump、不改报告；两份输入的 sha256 跑前跑后必须一致。

用法::

    python scripts/sizing_report_reconcile.py            # 写报告 + 打印摘要
    python scripts/sizing_report_reconcile.py --print     # 只打印
    python scripts/sizing_report_reconcile.py --json out.json

rc：0 一致｜1 有差异｜2 输入不可用（缺文件/结构不对/报告表不可解析）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DUMP = PROJECT_ROOT / "data" / "logs" / "q387_b020_engine.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "sizing_full_ab_2026.md"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "sizing_report_reconcile_2026.md"

ARMS: tuple[str, ...] = ("cash", "nav")
METRICS: tuple[str, ...] = (
    "total_return_pct", "max_dd_pct", "avg_exposure_pct", "end_exposure_pct",
)
METRIC_LABEL = {
    "total_return_pct": "总收益%",
    "max_dd_pct": "最大回撤%",
    "avg_exposure_pct": "均敞口%",
    "end_exposure_pct": "末敞口%",
}
HEADER_TO_METRIC = {label: metric for metric, label in METRIC_LABEL.items()}

TOL_PP = 0.01
INITIAL_CASH = 1_000_000.0

EXIT_OK, EXIT_DIVERGENT, EXIT_CANNOT_RUN = 0, 1, 2


class InputError(ValueError):
    """输入不存在 / JSON 结构不对 / 报告里找不到对照表。"""


def sha256_of(path: Path) -> str:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def load_dump(path: Path) -> dict[str, Any]:
    """读引擎 dump；结构不对抛 InputError，不猜、不补。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"dump 不存在: {p}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"dump 不是合法 JSON: {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise InputError(f"dump 顶层不是对象: {p}")
    navs = data.get("navs")
    if not isinstance(navs, dict):
        raise InputError("dump 缺 navs 对象（逐日序列），无法复算")
    for arm in ARMS:
        if not isinstance(navs.get(arm), list) or not navs[arm]:
            raise InputError(f"dump 缺 navs.{arm} 逐日序列")
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise InputError("dump 缺 rows 指标行")
    meta = data.get("meta") or {}
    if not isinstance(meta, dict):
        raise InputError("dump 的 meta 不是对象")
    return data


def rows_by_sizing(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """rows 按 sizing 认臂；重复或缺失都不猜。"""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        if not isinstance(r, dict):
            raise InputError("rows 里有非对象行")
        key = r.get("sizing")
        if not isinstance(key, str) or not key:
            raise InputError(f"rows 行缺 sizing 字段: {r!r}")
        if key in out:
            raise InputError(f"rows 里 sizing={key} 重复，拒绝猜哪一行")
        out[key] = r
    return out


def recompute_arm(navs: Sequence[dict[str, Any]], initial_cash: float = INITIAL_CASH) -> dict[str, Any]:
    """按 metrics() 同口径从逐日净值复算四项指标 + 回撤峰谷日期。"""
    rows: list[tuple[str, float, float]] = []
    for r in navs:
        if not isinstance(r, dict):
            raise InputError("navs 行不是对象")
        try:
            nav = float(r["nav"])
            cash = float(r.get("cash") or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f"navs 行缺 nav/cash: {r!r}") from exc
        if nav <= 0:
            raise InputError("navs 含非正净值，敞口与回撤无定义")
        rows.append((str(r.get("date") or ""), nav, cash))
    if not rows:
        raise InputError("navs 为空")

    nav_series = [x[1] for x in rows]
    total = nav_series[-1] / float(initial_cash) - 1.0

    dd = 0.0
    run_peak, run_peak_date = nav_series[0], rows[0][0]
    dd_peak_date, dd_trough_date = rows[0][0], rows[0][0]
    dd_peak_value, dd_trough_value = nav_series[0], nav_series[0]
    for day, nav, _cash in rows:
        if nav > run_peak:
            run_peak, run_peak_date = nav, day
        draw = nav / run_peak - 1.0
        if draw < dd:
            dd = draw
            dd_peak_date, dd_trough_date = run_peak_date, day
            dd_peak_value, dd_trough_value = run_peak, nav

    exposure = [(1.0 - cash / nav) * 100.0 for _day, nav, cash in rows]
    return {
        "total_return_pct": round(total * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "avg_exposure_pct": round(sum(exposure) / len(exposure), 2),
        "end_exposure_pct": round(exposure[-1], 2),
        "days": len(rows),
        "first_date": rows[0][0],
        "last_date": rows[-1][0],
        "initial_nav": nav_series[0],
        "final_nav": nav_series[-1],
        "dd_peak_date": dd_peak_date,
        "dd_trough_date": dd_trough_date,
        "dd_peak_nav": dd_peak_value,
        "dd_trough_nav": dd_trough_value,
    }


def parse_report_table(text: str) -> dict[str, dict[str, float]]:
    """从报告正文「对照表」里解析两臂四列；找不到就抛 InputError。"""
    header_idx: dict[str, int] | None = None
    arms: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            if header_idx is not None and arms:
                break
            continue
        tokens = [t.strip() for t in stripped.split("|")]
        if header_idx is None:
            if "配置" in tokens and all(label in tokens for label in HEADER_TO_METRIC):
                header_idx = {label: tokens.index(label) for label in HEADER_TO_METRIC}
            continue
        if not tokens[0].startswith(("cash/", "nav/")):
            continue
        arm = tokens[0].split("/")[0]
        if arm not in ARMS or arm in arms:
            continue
        need = max(header_idx.values())
        if len(tokens) <= need:
            raise InputError(f"报告表 {arm} 行列数不足：{stripped!r}")
        vals: dict[str, float] = {}
        for label, i in header_idx.items():
            try:
                vals[HEADER_TO_METRIC[label]] = float(tokens[i])
            except ValueError as exc:
                raise InputError(f"报告表 {arm} 行 {label} 不是数字：{tokens[i]!r}") from exc
        arms[arm] = vals
    if header_idx is None:
        raise InputError("报告里找不到「配置/总收益%/最大回撤%/均敞口%/末敞口%」对照表")
    if set(arms) != set(ARMS):
        raise InputError(f"报告对照表缺臂：有 {sorted(arms)}，要 {list(ARMS)}")
    return arms


def _diff(recomputed: float, claimed: Any) -> float | None:
    return None if not isinstance(claimed, (int, float)) else round(float(recomputed) - float(claimed), 4)


def reconcile(dump: dict[str, Any], report_text: str, tol: float = TOL_PP,
              initial_cash: float = INITIAL_CASH) -> dict[str, Any]:
    """复算两臂并与 dump rows / 报告表逐项对比。"""
    dump_rows = rows_by_sizing(dump.get("rows") or [])
    report_arms = parse_report_table(report_text)
    meta_days = dump.get("meta", {}).get("days")

    checks: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    arms_out: dict[str, Any] = {}

    for arm in ARMS:
        rec = recompute_arm(dump["navs"][arm], initial_cash=initial_cash)
        dump_row = dump_rows.get(arm)
        rep_row = report_arms[arm]
        arms_out[arm] = {"recomputed": rec, "dump_row": dump_row, "report_row": rep_row}

        if dump_row is None:
            differences.append({"code": "MISSING_DUMP_ROW", "arm": arm,
                                "detail": "dump rows 里没有这个臂的自报指标"})
        if isinstance(meta_days, int) and meta_days != rec["days"]:
            differences.append({"code": "DAYS_MISMATCH", "arm": arm,
                                "detail": f"meta.days={meta_days}，navs.{arm} 实际 {rec['days']} 行"})
        if dump_row is not None and isinstance(dump_row.get("days"), int) \
                and dump_row["days"] != rec["days"]:
            differences.append({"code": "DAYS_MISMATCH", "arm": arm,
                                "detail": f"rows.days={dump_row['days']}，实际 {rec['days']} 行"})

        for metric in METRICS:
            d_val = None if dump_row is None else _diff(rec[metric], dump_row.get(metric))
            r_val = _diff(rec[metric], rep_row.get(metric))
            d_ok = d_val is not None and abs(d_val) <= tol
            r_ok = r_val is not None and abs(r_val) <= tol
            checks.append({
                "arm": arm, "metric": metric, "label": METRIC_LABEL[metric],
                "recomputed": rec[metric],
                "dump": None if dump_row is None else dump_row.get(metric),
                "report": rep_row.get(metric),
                "dump_diff": d_val, "report_diff": r_val,
                "dump_ok": d_ok, "report_ok": r_ok,
            })
            if d_val is None:
                differences.append({"code": "MISSING_DUMP_METRIC", "arm": arm, "metric": metric,
                                    "detail": "dump rows 该臂缺这个字段"})
            elif not d_ok:
                differences.append({"code": "RECOMPUTE_VS_DUMP", "arm": arm, "metric": metric,
                                    "recomputed": rec[metric], "claimed": dump_row.get(metric),
                                    "diff": d_val, "tol": tol,
                                    "detail": f"复算 {rec[metric]} vs dump {dump_row.get(metric)}，差 {d_val:+.2f}pp"})
            if r_val is None:
                differences.append({"code": "MISSING_REPORT_METRIC", "arm": arm, "metric": metric,
                                    "detail": "报告对照表该臂缺这个列"})
            elif not r_ok:
                differences.append({"code": "RECOMPUTE_VS_REPORT", "arm": arm, "metric": metric,
                                    "recomputed": rec[metric], "claimed": rep_row.get(metric),
                                    "diff": r_val, "tol": tol,
                                    "detail": f"复算 {rec[metric]} vs 报告 {rep_row.get(metric)}，差 {r_val:+.2f}pp"})

    return {
        "status": "CONSISTENT" if not differences else "DIVERGENT",
        "tolerance_pp": tol,
        "initial_cash": initial_cash,
        "checks": checks,
        "differences": differences,
        "arms": arms_out,
        "dump_meta": {k: dump.get("meta", {}).get(k) for k in ("start", "end", "days", "grid", "fuse_override")},
        "check_count": len(checks),
    }


def _fmt2(value: Any) -> str:
    return "—" if not isinstance(value, (int, float)) else f"{float(value):.2f}"


def render(state: dict[str, Any], dump_path: Path, report_path: Path,
           dump_sha: tuple[str, str], report_sha: tuple[str, str]) -> str:
    """对账报告（markdown）。"""
    if state["status"] == "CONSISTENT":
        conclusion = (f"**结论：一致（0 条差异）。** 两臂四个指标（总收益/最大回撤/均敞口/末敞口）在 "
                      f"±{state['tolerance_pp']:.2f}pp 内与 dump rows 和报告对照表逐项一致。")
    else:
        conclusion = (f"**结论：有差异（{len(state['differences'])} 条）。** "
                      "逐项差异见下方清单，未做任何修正（只读对账）。")
    lines = [
        "# q-767 sizing_full_ab 自报指标 vs dump 逐日复算｜对账",
        "",
        conclusion,
        "",
        "**这份是什么**：`reports/sizing_full_ab_2026.md` 的对照表由 `research/sizing_fuse_ab.py "
        "--merge` 机器生成，数字取自引擎 `metrics()`，报告本身不能自证。本脚本不回跑引擎，"
        "只用 dump 里的逐日净值序列重算同样四项，再与两个自报来源对比。",
        "",
        "## 输入（只读，跑前/跑后 sha256）",
        "",
        f"- dump：`{dump_path}`｜{dump_sha[0][:16]}… → {dump_sha[1][:16]}…"
        f"｜{'未变' if dump_sha[0] == dump_sha[1] else '**跑后被改动**'}",
        f"- 报告：`{report_path}`｜{report_sha[0][:16]}… → {report_sha[1][:16]}…"
        f"｜{'未变' if report_sha[0] == report_sha[1] else '**跑后被改动**'}",
        "",
        "## 口径",
        "",
        "- 复算与 `research/sizing_fuse_ab.py:159-209` `metrics()` 同式："
        "`total = nav[-1]/initial_cash - 1`；`dd = min(nav/nav.cummax() - 1)`；"
        "`exposure = 1 - cash/nav`，均敞口取全序列算术平均、末敞口取最后一行。",
        f"- 序列含首行建仓快照（2021-12-03，nav=cash={state['initial_cash']:,.0f}），"
        "与引擎 `daily_nav` 一致；`initial_cash` 用 "
        f"{state['initial_cash']:,.0f}（引擎 `eng.initial_cash`）。",
        "- 两边数字都已是 2 位小数，判定阈值取严格 `|差| > 0.01` 个百分点："
        "0.01 算舍入内通过，0.02 起算差异。",
        "",
        "## 逐项结果",
        "",
        "| 臂 | 指标 | 复算 | dump rows meta | 报告正文 | 差(dump) | 差(报告) | 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in state["checks"]:
        d_txt = "—" if c["dump_diff"] is None else f"{c['dump_diff']:+.2f}"
        r_txt = "—" if c["report_diff"] is None else f"{c['report_diff']:+.2f}"
        ok = "OK" if c["dump_ok"] and c["report_ok"] else "**FAIL**"
        lines.append(
            f"| {c['arm']} | {c['label']} | {c['recomputed']:.2f} | "
            f"{_fmt2(c['dump'])} | {_fmt2(c['report'])} | {d_txt} | {r_txt} | {ok} |"
        )
    lines += ["", "## 差异清单", ""]
    if not state["differences"]:
        lines.append("无。8 项（2 臂 × 4 指标）× 2 个来源 = 16 个读数全部在阈值内。")
    else:
        for i, d in enumerate(state["differences"], 1):
            lines.append(f"{i}. `{d['code']}`｜{d.get('arm', '')}"
                         f"{('/' + d['metric']) if d.get('metric') else ''}｜{d['detail']}")
        lines.append("")
        lines.append("处置：本脚本只报差异，不改报告也不改 dump；"
                     "要修正需重跑 `research/sizing_fuse_ab.py --merge` 或按差异改写报告数字，"
                     "并留 decisions_log。")
    lines += [
        "",
        "## 结构核对",
        "",
        f"- dump meta：start={state['dump_meta'].get('start')}｜"
        f"end={state['dump_meta'].get('end')}｜days={state['dump_meta'].get('days')}｜"
        f"grid={state['dump_meta'].get('grid')}｜fuse={state['dump_meta'].get('fuse_override')}",
    ]
    for arm in ARMS:
        rec = state["arms"][arm]["recomputed"]
        lines.append(
            f"- {arm} 臂：{rec['days']} 行（{rec['first_date'][:10]} → {rec['last_date'][:10]}），"
            f"回撤峰 {rec['dd_peak_date'][:10]}（{rec['dd_peak_nav']:,.0f}）→ "
            f"谷 {rec['dd_trough_date'][:10]}（{rec['dd_trough_nav']:,.0f}）"
        )
    lines += [
        "",
        "## 复现与 rc",
        "",
        "```powershell",
        "python scripts/sizing_report_reconcile.py --print   # rc=0 一致 / 1 有差异 / 2 输入不可用",
        "python -m pytest tests/test_sizing_report_reconcile.py -q",
        "```",
        "",
        "只读：不重跑引擎、不写 `data/`、不改 `strategy/`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="sizing_full_ab 自报指标 vs dump 逐日复算（只读）")
    ap.add_argument("--dump", default=str(DEFAULT_DUMP))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--json", default="", help="另存机器读 JSON（可选）")
    ap.add_argument("--print", dest="to_stdout", action="store_true")
    ap.add_argument("--tol", type=float, default=TOL_PP, help="判定阈值（百分点），默认 0.01")
    ap.add_argument("--initial-cash", type=float, default=INITIAL_CASH)
    args = ap.parse_args(argv)

    dump_path, report_path = Path(args.dump), Path(args.report)
    dump_before, report_before = sha256_of(dump_path), sha256_of(report_path)
    try:
        dump = load_dump(dump_path)
        report_text = report_path.read_text(encoding="utf-8")
        state = reconcile(dump, report_text, tol=args.tol, initial_cash=args.initial_cash)
    except FileNotFoundError:
        print(f"ERROR 报告不存在: {report_path}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    except (InputError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return EXIT_CANNOT_RUN

    dump_after, report_after = sha256_of(dump_path), sha256_of(report_path)
    state["inputs"] = {
        "dump": str(dump_path), "report": str(report_path),
        "dump_sha256": {"before": dump_before, "after": dump_after},
        "report_sha256": {"before": report_before, "after": report_after},
    }
    if (dump_before, report_before) != (dump_after, report_after):
        state["differences"].append({"code": "INPUT_CHANGED", "arm": "",
                                     "detail": "对账过程中输入文件被改动，结论不可信"})
        state["status"] = "DIVERGENT"

    report = render(state, dump_path, report_path,
                    (dump_before, dump_after), (report_before, report_after))
    if args.to_stdout:
        print(report)
    else:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"写入 {out}")
    if args.json:
        out_json = Path(args.json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"写入 {out_json}")

    bad = [c for c in state["checks"] if not (c["dump_ok"] and c["report_ok"])]
    for c in state["checks"]:
        print(f"{c['arm']:5s} {c['metric']:18s} 复算 {c['recomputed']:8.2f}｜"
              f"dump {c['dump'] if c['dump'] is not None else '—'}｜"
              f"报告 {c['report']:.2f}｜"
              f"差 {c['dump_diff'] if c['dump_diff'] is not None else '—'}/"
              f"{c['report_diff'] if c['report_diff'] is not None else '—'}｜"
              f"{'OK' if c['dump_ok'] and c['report_ok'] else 'FAIL'}")
    print(f"对账：{state['status']}｜{state['check_count']} 项｜差异 {len(state['differences'])} 条｜"
          f"不一致读数 {len(bad)} 项")
    return EXIT_OK if state["status"] == "CONSISTENT" else EXIT_DIVERGENT


if __name__ == "__main__":
    sys.exit(main())
