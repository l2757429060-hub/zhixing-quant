"""strategy_lab/sidechain_runner.py — L2 侧链：每日并行出票 + 与生产基线对账

为什么需要（b-029 / q-082）：晋升阶梯把 ``observing → sidechain`` 定义为「独立入口与生产
并行出票，不接真钱、不影响主流程，并行验证 ≥120 交易日」，但此前没有任何代码真的产出过
sidechain 的每日名单——没有 picks，就没有名单重合与换手，120 日门槛永远只是文字。

口径（三条硬约束）：
1. **只读**：只读本地日线 CSV（``data/<前缀>/<代码>.csv``）与生产策略代码，
   不写 ``strategy/``、不写 ``sidechain/``、不下单、不改任何主流程文件。
2. **闸门优先**：实验必须已在 ``strategy_lab/promotion.json`` 里到 ``sidechain`` 或
   ``production``，且证据文件存在、且实验自带 ``picks.py`` 出票入口；任一不满足即
   ``status=blocked``，**不产出 picks、不推断口径**（AUTONOMY §1.3.1 不许跳级）。
3. **可对账**：每份 ``picks_YYYYMMDD.json`` 带当日基线 top30、重合名单、与上一份
   有效 picks 的双边换手估计，以及数据截止日；缺数据记 blocked，不补、不伪造成绩。

实验出票入口契约（``strategy_lab/<exp>/picks.py``）::

    def produce(dates, bars, names, top_n=30) -> dict[str, list[dict] | dict]:
        # dates: [pd.Timestamp]；bars: {code: DataFrame}；返回 {YYYY-MM-DD: top}
        # 返回项也可以是 {"top": [...], "n_scored": int, "scored_codes_n": int}，
        # 带截断前票数；legacy 列表形态下 picks 的 n_scored 写 null，不拿 len(top) 冒充。

出票落在 ``reports/strategy_lab/sidechain/<exp>/picks_YYYYMMDD.json``（小型留档，进 git，
120 日并行验证要能逐日对账）；基线落在 ``.../sidechain/_baseline/``，同一个 schema。

用法：``gate/once/baseline`` 三个子命令，见 README。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_lab import parity  # noqa: E402

TOP_N = parity.TOP_N
SCHEMA = "sidechain_picks/v1"
OUT_ROOT = ROOT / "reports" / "strategy_lab" / "sidechain"
REGISTRY = ROOT / "strategy_lab" / "promotion.json"
ELIGIBLE = ("sidechain", "production")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stage_of(exp: str, registry: Path = REGISTRY) -> str | None:
    """实验当前阶段（口径与 ops/promotion.py 共用，不另造一套）；未登记返回 None。"""
    from ops import promotion

    return promotion.current_stage(exp, path=registry)


def gate(exp: str, *, root: Path = ROOT, registry: Path = REGISTRY) -> dict[str, Any]:
    """侧链发放闸门。三项都要过：阶段、证据、出票入口。"""
    from ops import promotion

    reasons: list[str] = []
    stage = stage_of(exp, registry)
    if stage is None:
        reasons.append("未在 promotion.json 登记（先 strategy_lab.py new）")
    elif not promotion.at_least(exp, "sidechain", path=registry):
        reasons.append(f"当前阶段 {stage}，sidechain 要求 {ELIGIBLE[0]} 或 {ELIGIBLE[1]}（不许跳级）")

    try:
        item = (json.loads(registry.read_text(encoding="utf-8")).get("items") or {}).get(exp, {})
    except (OSError, ValueError):
        item = {}
    evidence = [root / p for p in item.get("evidence", [])]
    if not evidence:
        reasons.append("无证据文件登记（晋升数字必须可追溯到报告）")
    for path in evidence:
        if not path.exists() or path.stat().st_size < 200:
            reasons.append(f"证据文件缺失或过短：{path}")

    hook = root / "strategy_lab" / exp / "picks.py"
    if not hook.exists():
        reasons.append(f"缺少出票入口 strategy_lab/{exp}/picks.py（无法确认 lab 口径与实验一致）")
    return {"exp": exp, "stage": stage, "ok": not reasons, "reasons": reasons}


def _top(row: dict[str, Any]) -> dict[str, Any]:
    return {"code": row["code"], "score": float(row["score"]),
            "name": row.get("name", row["code"])}


BASELINE_SOURCES = ("self_copy", "independent_file", "independent_run", "missing")


def last_bar_date(bars: dict[str, pd.DataFrame], as_of: str | pd.Timestamp) -> str:
    """池内在 `as_of` 及之前**真实存在的最后一个 bar 日期**（不是 as_of 本身）。

    q-792 之前 `run_baseline/run_once` 直接把 `trade_date` 写进 `data_cutoff.last_bar_date`，
    周末/停牌/单只缺数据时它都会「声称」当天 bar 齐备——审计脚本据此判 CUTOFF_STALE。
    这里逐只取 `date <= as_of` 的最大日期再取池内最大，读出来才是数据事实。
    """
    stamp = pd.Timestamp(as_of)
    seen: list[pd.Timestamp] = []
    for df in bars.values():
        if df is None or df.empty or "date" not in df.columns:
            continue
        days = df["date"][df["date"] <= stamp].dropna()
        if not days.empty:
            seen.append(pd.Timestamp(days.max()))
    return max(seen).strftime("%Y-%m-%d") if seen else ""


def _cutoff(bars: dict[str, pd.DataFrame], as_of: str,
            n_scored: int | None = None, scored_codes_n: int | None = None) -> dict[str, Any]:
    """落盘的数据截止事实：as_of 是请求日，last_bar_date 是池内真实最后 bar。"""
    return {
        "as_of": as_of,
        "last_bar_date": last_bar_date(bars, as_of),
        "universe": len(bars),
        "n_scored": n_scored,
        "scored_codes_n": scored_codes_n,
    }


TURNOVER_DENOMINATOR = "prev"  # 换手分母口径：上一份名单条数，**不是** parity 的 top_n


def turnover_denominator_of(rec: dict[str, Any] | None, default: str = TURNOVER_DENOMINATOR) -> str:
    """读 `reconciliation.turnover_denominator`；旧格式（q-788 之前）没有该字段，按 prev 兼容。

    只认已知口径；空值/未知值一律退回 `default`，不让下游把拼错的分母当成另一种算法。
    """
    value = (rec or {}).get("turnover_denominator")
    return value if value in ("prev", "cur", "min", "max", "top_n") else default


def turnover_prev_n_of(rec: dict[str, Any] | None) -> int | None:
    """读 `reconciliation.turnover_prev_n`（分母的条数，非比值）；缺失/非正整数返回 None。"""
    value = (rec or {}).get("turnover_prev_n")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def reconcile(top: list[dict], baseline: list[dict], prev: list[dict] | None,
              *, baseline_source: str = "missing",
              n_scored: int | None = None,
              scored_codes_n: int | None = None) -> dict[str, Any]:
    """对账字段：与基线当日 top30 重合、与上一份有效 picks 的双边换手估计。

    双边换手 = 对称差条数 / 上一份名单条数（**分母 = 上一份名单条数，不是 parity 的 top_n**；
    两者只在名单满 TOP_N 名时等价，lab 每期 5~8 名时分母不同会读出 3.75~6 倍的差，
    见 q-782 的 ops/picks_turnover.py 证据）。分母口径与条数同份输出，省得读的人再猜。

    `baseline_source` 必须诚实标注 baseline_top 从哪来：`self_copy`（`_baseline` 自己抄自己，
    重合必然=len(top)，不能当对账证据）、`independent_file`（复用同日已落盘基线）、
    `independent_run`（本次另跑生产包）。`n_scored/scored_codes_n` 是截断前的评分票数（q-792）。
    """
    cur_codes = {r["code"] for r in top}
    base_codes = {r["code"] for r in baseline}
    # 闸门未过/当日无结果时不出名单：重合数记 null，避免「0 重合」被读成真实对账
    overlap = sorted(cur_codes & base_codes) if top else []
    turnover = None
    prev_date = None
    prev_n = None
    if prev:
        prev_codes = {r["code"] for r in prev}
        prev_n = len(prev_codes)
        turnover = round(len(cur_codes ^ prev_codes) / max(1, prev_n), 4)
        prev_date = None  # 由落盘方填
    return {
        "baseline_top_n": len(baseline),
        "baseline_source": baseline_source,
        "baseline_overlap": len(overlap) if top else None,
        "baseline_overlap_codes": overlap,
        "n_scored": n_scored,
        "scored_codes_n": scored_codes_n,
        "turnover_vs_prev": turnover,
        # 分母口径与分母条数一起落盘：没有上一份名单时两者留 null，读的人按 prev 兼容
        "turnover_denominator": TURNOVER_DENOMINATOR if turnover is not None else None,
        "turnover_prev_n": prev_n if turnover is not None else None,
        "prev_picks_date": prev_date,
    }


def picks_path(exp: str, trade_date: str, out_root: Path = OUT_ROOT) -> Path:
    return out_root / exp / f"picks_{trade_date.replace('-', '')}.json"


def previous_ok(path: Path) -> tuple[str, list[dict]] | None:
    """同目录里时间上最接近且状态 ok 的上一份 picks。"""
    files = sorted(path.parent.glob("picks_*.json")) if path.parent.exists() else []
    earlier = [p for p in files if p.name < path.name]
    for cand in reversed(earlier):
        try:
            doc = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("status") == "ok" and doc.get("top"):
            return str(doc.get("trade_date")), doc["top"]
    return None


def _legacy_shape(data_cutoff: dict[str, Any] | None) -> bool:
    """是不是 q-792 之前那种旧调用形态：``data_cutoff`` 里根本没有 ``as_of``。

    为什么不能直接把 doc 丢给 ``inspect`` 判 legacy：``reconcile`` 恒定写
    ``n_scored`` / ``scored_codes_n`` / ``baseline_source`` 三个键，``inspect`` 的
    「三标记全缺」永远不成立，旧调用会被误判成 ``partial_schema``——这正是
    「legacy 旧格式不误伤」要挡的地方。旧形态落盘时也不写这三个键（写了就是半新半旧，
    比全旧更危险），让文件在巡检里老老实实判 ``legacy``。
    """
    return "as_of" not in (data_cutoff or {})


def _contract_violations(doc: dict[str, Any], *, counts_unknown: bool) -> list[str]:
    """用 q-797 的巡检口径判这份 doc；不另写一套契约，避免两边判定漂移。

    ``counts_unknown``（截断前票数两个都没给，来自 lab 的 legacy 列表入口）时放过
    ``n_scored_missing``：写 null 是「不知道」，不是「写错了」，不拿 len(top) 冒充才是
    q-792 的原始意图。其余违规照常上报。
    """
    from scripts.sidechain_picks_contract import inspect

    problems = inspect(doc)["violations"]
    if counts_unknown:
        problems = [p for p in problems if not p.startswith("n_scored_missing")]
    return problems


def write_picks(exp: str, trade_date: str, status: str, top: list[dict], baseline: list[dict],
                reasons: Sequence[str], data_cutoff: dict[str, Any], stage: str | None,
                out_root: Path = OUT_ROOT, *, baseline_source: str = "missing",
                n_scored: int | None = None, scored_codes_n: int | None = None) -> Path:
    path = picks_path(exp, trade_date, out_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = previous_ok(path)
    rec = reconcile(top, baseline, prev[1] if prev else None,
                    baseline_source=baseline_source, n_scored=n_scored,
                    scored_codes_n=scored_codes_n)
    rec["prev_picks_date"] = prev[0] if prev else None
    legacy = _legacy_shape(data_cutoff)
    if legacy:
        for key in ("n_scored", "scored_codes_n", "baseline_source"):
            rec.pop(key, None)

    doc = {
        "schema": SCHEMA,
        "exp": exp,
        "stage": stage,
        "trade_date": trade_date,
        "generated_at": now(),
        "status": status,
        "blocked_reasons": list(reasons),
        "data_cutoff": data_cutoff,
        "top": top,
        "baseline_top": baseline,
        "reconciliation": rec,
        "safety": {"read_only": True, "affects_main_flow": False, "touches_strategy_pkg": False},
    }

    # 落盘自检（q-816）：先序列化到同目录临时文件、对磁盘上的这份字节跑契约判定，
    # 合规才 os.replace 到正式路径。这样违规时正式文件（含上一份旧 picks）一个字节都不动，
    # 不会留下半截坏文件；临时文件在 finally 里清掉。
    counts_unknown = n_scored is None and scored_codes_n is None
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        on_disk = json.loads(tmp.read_text(encoding="utf-8"))
        if not legacy:
            problems = _contract_violations(on_disk, counts_unknown=counts_unknown)
            if problems:
                detail = "\n".join(f"- {p}" for p in problems)
                raise ValueError(
                    f"picks 契约自检失败，{path} 未落盘（{len(problems)} 条违规）：\n{detail}"
                )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _bars_for(codes: Sequence[str], data_dir: Path) -> dict[str, pd.DataFrame]:
    bars = {}
    for code in codes:
        df = parity.load_bars(code, data_dir)
        if df is not None:
            bars[code] = df
    return bars


def _dates(bars: dict[str, pd.DataFrame], end: str, count: int) -> list[pd.Timestamp]:
    ref = max(bars.values(), key=len) if bars else None
    if ref is None:
        return []
    days = sorted(set(ref["date"][ref["date"] <= pd.Timestamp(end)].dt.normalize()))
    return days[-count:]


def run_baseline(dates: Sequence[pd.Timestamp], codes: Sequence[str], data_dir: Path,
                 names: dict[str, str], out_root: Path = OUT_ROOT,
                 produce: Callable[..., dict] = parity.run_package) -> list[Path]:
    """生产基线出票（只读生产包），每期落一份 picks 供实验对账。"""
    bars = _bars_for(codes, data_dir)
    if not bars:
        return []
    payload = produce("prod", bars, names, dates)
    written = []
    for row in payload["periods"]:
        trade_date = row["date"]
        top = [_top(r) for r in row["top"]]
        n_scored = row.get("n_scored")
        scored_codes_n = row.get("scored_codes_n")
        cutoff = _cutoff(bars, trade_date, n_scored, scored_codes_n)
        written.append(write_picks("_baseline", trade_date, "ok" if top else "blocked", top, top,
                                   [] if top else ["当日无评分结果（数据缺口）"], cutoff,
                                   "production", out_root, baseline_source="self_copy",
                                   n_scored=n_scored, scored_codes_n=scored_codes_n))
    return written


def _baseline_top(trade_date: str, out_root: Path) -> tuple[str, list[dict], dict[str, Any]]:
    """同日基线 top30：已有落盘就复用，保证与 baseline 批次同一份口径。

    返回 `(source, top, meta)`：source=`independent_file`（读到同日基线文件）或 `missing`；
    meta 带基线那份的截断前票数，供实验 picks 记录基线侧规模（q-792）。
    """
    path = picks_path("_baseline", trade_date, out_root)
    if path.exists():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        rec = doc.get("reconciliation") or {}
        cutoff = doc.get("data_cutoff") or {}
        if doc.get("status") == "ok" and doc.get("top"):
            meta = {
                "n_scored": rec.get("n_scored", cutoff.get("n_scored")),
                "scored_codes_n": rec.get("scored_codes_n", cutoff.get("scored_codes_n")),
            }
            return "independent_file", doc["top"], meta
    return "missing", [], {}


def _lab_top_and_counts(produced: Any) -> tuple[list[dict], int | None, int | None, str]:
    """实验出票入口返回值的两种合法形态：

    * 旧契约：`{date: [top rows]}` —— 只能拿到截断后的名单，n_scored 诚实写 null；
    * 新契约：`{date: {"top": [...], "n_scored": int, "scored_codes_n": int}}` —— 带截断前票数。

    不拿 len(top) 冒充 n_scored：那样截断永远看不出来（q-792 的核心问题）。
    """
    value = produced
    if isinstance(value, dict) and "top" in value:
        rows = value.get("top") or []
        n_scored = value.get("n_scored")
        scored_n = value.get("scored_codes_n")
        return rows, n_scored, scored_n, "entry"
    return list(value or []), None, None, "unavailable"


def run_once(exp: str, trade_date: str, *, codes: Sequence[str], data_dir: Path,
             names: dict[str, str], root: Path = ROOT, registry: Path = REGISTRY,
             out_root: Path = OUT_ROOT) -> Path:
    """单个交易日：先判闸门，再出 picks 并与同日基线对账。"""
    bars = _bars_for(codes, data_dir)
    if not bars:
        raise SystemExit(f"{data_dir} 下没有可用日线，不出票")
    dates = [pd.Timestamp(trade_date)]
    baseline_source, baseline, baseline_meta = _baseline_top(trade_date, out_root)
    if not baseline:
        period = parity.run_package("prod", bars, names, dates)["periods"][0]
        baseline = [_top(r) for r in period["top"]]
        baseline_source = "independent_run"
        baseline_meta = {"n_scored": period.get("n_scored"),
                         "scored_codes_n": period.get("scored_codes_n")}
    chk = gate(exp, root=root, registry=registry)
    cutoff = _cutoff(bars, trade_date)
    if not chk["ok"]:
        return write_picks(exp, trade_date, "blocked", [], baseline, chk["reasons"], cutoff,
                           chk["stage"], out_root, baseline_source=baseline_source)

    module = importlib.import_module(f"strategy_lab.{exp}.picks")
    produced = module.produce(dates, bars, names, TOP_N)
    rows, n_scored, scored_codes_n, _ = _lab_top_and_counts(produced.get(trade_date, []))
    top = [_top(r) for r in rows]
    cutoff = _cutoff(bars, trade_date, n_scored, scored_codes_n)
    if not top:
        return write_picks(exp, trade_date, "blocked", [], baseline,
                           ["实验入口当日无结果（数据缺口，不补行）"], cutoff,
                           chk["stage"], out_root, baseline_source=baseline_source,
                           n_scored=n_scored, scored_codes_n=scored_codes_n)
    return write_picks(exp, trade_date, "ok", top, baseline, [], cutoff, chk["stage"], out_root,
                       baseline_source=baseline_source, n_scored=n_scored,
                       scored_codes_n=scored_codes_n)


def _default_end(codes: Sequence[str], data_dir: Path) -> str:
    bars = _bars_for(codes, data_dir)
    return max((df["date"].iloc[-1] for df in bars.values())).strftime("%Y-%m-%d") if bars else ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="sidechain 每日并行出票与对账")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_gate = sub.add_parser("gate")
    p_gate.add_argument("--exp", required=True)
    p_once = sub.add_parser("once")
    p_once.add_argument("--exp", required=True)
    p_once.add_argument("--date", default="")
    p_base = sub.add_parser("baseline")
    p_base.add_argument("--dates", type=int, default=5)
    p_base.add_argument("--end", default="")
    for p in (p_once, p_base):
        p.add_argument("--codes", type=int, default=300)
        p.add_argument("--data-dir", default="data")
        p.add_argument("--out-root", default=str(OUT_ROOT),
                       help="落盘根目录（默认 reports/strategy_lab/sidechain；冒烟可指临时目录，不覆盖真 picks）")
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        chk = gate(args.exp)
        print(f"{'PASS' if chk['ok'] else 'BLOCKED'} {args.exp} stage={chk['stage']}")
        for reason in chk["reasons"]:
            print(f"  - {reason}")
        return 0 if chk["ok"] else 2

    from factor_discovery.evaluator import load_universe
    codes = load_universe(args.codes, args.data_dir)
    data_dir = Path(args.data_dir)
    names = parity.load_names()
    if args.cmd == "once":
        date = args.date or _default_end(codes, data_dir)
        path = run_once(args.exp, date, codes=codes, data_dir=data_dir, names=names,
                        out_root=Path(args.out_root))
        doc = json.loads(path.read_text(encoding="utf-8"))
        print(f"{doc['status'].upper()} {args.exp} {date} → {path}")
        for reason in doc["blocked_reasons"]:
            print(f"  - {reason}")
        return 0 if doc["status"] == "ok" else 2

    bars = _bars_for(codes, data_dir)
    end = args.end or _default_end(codes, data_dir)
    dates = _dates(bars, end, args.dates)
    written = run_baseline(dates, codes, data_dir, names, Path(args.out_root))
    print(f"baseline {len(written)} 期 → {Path(args.out_root) / '_baseline'}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
