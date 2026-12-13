#!/usr/bin/env python3
"""scripts/forward_snapshot_dryrun.py — 首条快照的前置干跑（q-607，只写临时目录）

为什么要有它：22:30 那条每日链（``scripts/forward_ledger_daily.py``）第一次真跑时如果
字段缺失 / 写入不幂等，代价是**首条 A 级证据被写坏**——台账 append-only，错了只能人工按字节
还原（12-07 就发生过一次）。所以趁白天把整链在**沙箱**里走一遍：

    1. 用真实归档的一份拷贝搭一个临时 ``data/``（只改 ``evaluation_metadata.generated_at``
       与 ``signal_date`` 到目标交易日；``consensus`` 名单原样保留 → 排名/成本口径都走真数据）；
    2. 把 22:30 下闸的时钟冻结到当日 22:31（``pipeline.forward_ledger._gate_now``），
       让门禁按「到点」放行，而不是依赖现在几点；
    3. 调**生产同一条命令** ``scripts/forward_ledger_daily.py record --backfill 0``；
    4. 断言：``backfill=0``、字段齐全（signal_date / 持仓（consensus 名单）/ 排名 / 成本口径）、
       第二次跑台账字节逐位相同（幂等）；生产台账 stat 前后不变（沙箱没漏）。

不碰生产：不写 ``data/reports/forward_ledger``、不写 ``data/forward/``、不写
``data/reports/selections`` 与 selection.json；临时目录默认在系统 temp，可用
``--tmp-dir`` 指定，收工不自动删（留给审计看）。

用法（仓库根目录，项目虚拟环境）::

    .venv\\Scripts\\python.exe scripts/forward_snapshot_dryrun.py                 # 目标日=今天
    .venv\\Scripts\\python.exe scripts/forward_snapshot_dryrun.py --date 2026-12-04
    .venv\\Scripts\\python.exe scripts/forward_snapshot_dryrun.py --json

退出码：0 全过（可以到点直接跑）｜2 断言失败（字段缺/不幂等/漏写生产）｜3 blocked（找不到可用
真实归档，没东西可预演——不是通过）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from datetime import datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline.forward_ledger as fl  # noqa: E402

REQUIRED_FIELDS = (
    "record_type", "schema_version", "trade_date", "predicted_at", "backfill",
    "source_archive", "predictions_status", "data_cutoff", "input_summary",
    "predictions", "predicted_cost", "content_hash",
)


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def pick_source_archive(selections_dir: Path) -> tuple[Path | None, str]:
    """取最近一份**生产**归档（guards_skipped/synthetic 的夹具不要——那会把名单缩成几只）。"""
    if not selections_dir.is_dir():
        return None, "selections 目录不存在"
    best: Path | None = None
    for p in sorted(selections_dir.iterdir()):
        if not p.is_dir() or not (p / "selection.json").exists():
            continue
        if fl._archive_skip_reason(p):  # 与 build_daily_snapshot 同一口径
            continue
        best = p
    if best is None:
        return None, "没有可用的生产归档（全是夹具/离线归档）"
    return best, ""


def stage_archive(src: Path, data_dir: Path, trade_date: str) -> Path:
    """把真实归档拷进沙箱，只把「生成时刻」和 signal_date 挪到目标交易日。"""
    payload = json.loads((src / "selection.json").read_text(encoding="utf-8-sig"))
    meta = payload.get("evaluation_metadata")
    if not isinstance(meta, dict):
        meta = payload["evaluation_metadata"] = {}
    meta["generated_at"] = f"{trade_date}T22:30:00+08:00"
    if "signal_date" in meta:
        meta["signal_date"] = trade_date
    stats = payload.get("stats")
    if isinstance(stats, dict):  # 沙箱归档不能是夹具（build 会判 non_production）
        stats.pop("guards_skipped", None)
    payload.pop("synthetic_data", None)
    stamped = datetime.now().strftime("%H%M%S_%f")
    dest = data_dir / "reports" / "selections" / f"{trade_date}_{stamped}_dryrun"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8", newline="\n")
    return dest


def _freeze_clock(trade_date: str):
    """把下闸时钟冻结到该交易日 22:31（返回还原函数）。"""
    original = fl._gate_now
    moment = datetime.combine(datetime.fromisoformat(trade_date).date(), time(22, 31),
                              tzinfo=fl.SHANGHAI)
    fl._gate_now = lambda: moment
    return lambda: setattr(fl, "_gate_now", original)


def _load_daily_module():
    spec = importlib.util.spec_from_file_location(
        "forward_ledger_daily_under_dryrun", ROOT / "scripts" / "forward_ledger_daily.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call_daily(daily, argv: list[str]) -> int:
    """forward_ledger_daily.main() 只读 sys.argv（生产命令入口就这么写的），
    这里按原样喂 argv，跑完还原——不复制它的 argparse 口径。"""
    old = sys.argv
    sys.argv = ["scripts/forward_ledger_daily.py"] + argv
    try:
        return daily.main()
    finally:
        sys.argv = old


def _check_fields(record: dict, trade_date: str) -> list[str]:
    problems = [f"缺字段 {k}" for k in REQUIRED_FIELDS if k not in record]
    if problems:
        return problems
    if record["backfill"] != 0:
        problems.append(f"backfill={record['backfill']!r}，真实前瞻必须是 0")
    cutoff = record.get("data_cutoff") or {}
    if cutoff.get("signal_date") != trade_date:
        problems.append(f"signal_date={cutoff.get('signal_date')!r} != {trade_date}")
    if cutoff.get("data_as_of") != trade_date:
        problems.append(f"data_as_of={cutoff.get('data_as_of')!r} != {trade_date}")
    if not str(record.get("source_archive") or "").startswith(f"{trade_date}_"):
        problems.append(f"source_archive={record.get('source_archive')!r} 不是目标日归档")
    if record.get("predictions_status") != "ok":
        problems.append(f"predictions_status={record.get('predictions_status')!r}")
    preds = record.get("predictions") or {}
    consensus = preds.get("consensus") or []
    if not consensus:
        problems.append("predictions.consensus 为空：没有持仓/排名")
    for item in consensus:
        if not all(k in item for k in ("rank", "code", "composite_score", "strategies")):
            problems.append(f"consensus 行缺 rank/code/score/strategies：{sorted(item)[:6]}")
            break
    cost = record.get("predicted_cost") or {}
    cal = cost.get("calibers") or {}
    if "fixed_1pct" not in cal:
        problems.append("predicted_cost.calibers.fixed_1pct 缺失")
    elif not (cal.get("fixed_1pct") or {}).get("cost_bp_by_turn_anchor"):
        problems.append("成本口径 cost_bp_by_turn_anchor 为空")
    if "basket" not in cost:
        problems.append("predicted_cost.basket 缺失（换算名单/来源口径无从对账）")
    if "degraded" not in cost:
        problems.append("predicted_cost.degraded 缺失（降级标记必须显式）")
    digest = str(record.get("content_hash") or "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        problems.append(f"content_hash 不是 64 位十六进制：{digest[:16]!r}")
    return problems


def run(trade_date: str, tmp_dir: Path | None = None, root: Path = ROOT) -> dict:
    src_root = Path(root) / "data"
    prod_ledger = fl.ledger_path(src_root)
    prod_before = _sha(prod_ledger)
    prod_stat_before = prod_ledger.stat().st_mtime_ns if prod_ledger.exists() else None

    source, err = pick_source_archive(src_root / "reports" / "selections")
    result: dict = {"trade_date": trade_date, "status": "blocked", "rc": 3,
                    "source_archive": source.name if source else None,
                    "problems": [err] if err else [], "checks": {}, "temp_dir": None,
                    "field_names": [], "command": (
                        f".venv/Scripts/python.exe scripts/forward_ledger_daily.py record "
                        f"--date {trade_date} --backfill 0")}
    if source is None:
        return result

    tmp = Path(tmp_dir) if tmp_dir else Path(tempfile.mkdtemp(prefix=f"aqs_fwdry_{trade_date}_"))
    sandbox_data = tmp / "data"
    result["temp_dir"] = str(tmp)
    result["staged_archive"] = stage_archive(source, sandbox_data, trade_date).name

    daily = _load_daily_module()
    restore = _freeze_clock(trade_date)
    try:
        rc1 = _call_daily(daily, ["record", "--date", trade_date, "--backfill", "0",
                                  "--data-dir", str(sandbox_data)])
        if rc1 != 0:  # 3=门禁拦下；沙箱里被拦也是真问题
            result["problems"].append(f"第一次 record rc={rc1}（沙箱内被门禁/空归档拦下）")
            result["checks"]["first_run_rc"] = rc1
            return result
        ledger = fl.ledger_path(sandbox_data)
        bytes1 = _sha(ledger)
        records1 = fl.list_snapshots(sandbox_data)

        rc2 = _call_daily(daily, ["record", "--date", trade_date, "--backfill", "0",
                                  "--data-dir", str(sandbox_data)])
        bytes2 = _sha(ledger)
        records2 = fl.list_snapshots(sandbox_data)
    finally:
        restore()

    record = records1[-1] if records1 else {}
    problems = _check_fields(record, trade_date)
    if rc2 != 0:
        problems.append(f"第二次 record rc={rc2}")
    if bytes1 != bytes2:
        problems.append("第二次跑台账字节变了（写不幂等，append-only 被破坏）")
    if len(records2) != len(records1):
        problems.append(f"第二次跑多出记录：{len(records1)} → {len(records2)}")
    if _sha(prod_ledger) != prod_before or (
            prod_ledger.stat().st_mtime_ns if prod_ledger.exists() else None) != prod_stat_before:
        problems.append("生产台账被动了（沙箱漏写）")

    result.update(status="pass" if not problems else "fail", rc=0 if not problems else 2,
                  problems=problems, field_names=sorted(record),
                  checks={"first_run_rc": rc1, "second_run_rc": rc2,
                          "records": len(records2), "ledger_bytes_stable": bytes1 == bytes2,
                          "production_ledger_untouched": _sha(prod_ledger) == prod_before,
                          "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
                          "matched_count": (record.get("predictions") or {}).get("matched_count"),
                          "cost_degraded": (record.get("predicted_cost") or {}).get("degraded"),
                          "content_hash": record.get("content_hash")})
    return result


def render(r: dict) -> str:
    head = (f"forward 快照前置干跑｜{r['trade_date']}｜status={r['status']}"
            f"｜源归档={r['source_archive']}｜沙箱={r['temp_dir']}")
    lines = [head]
    if r.get("staged_archive"):
        lines.append(f"  沙箱归档 {r['staged_archive']}（真实 consensus 名单原样保留，只挪生成时刻）")
    if r["checks"]:
        c = r["checks"]
        lines.append(f"  两次 record rc={c.get('first_run_rc')}/{c.get('second_run_rc')}"
                     f"｜记录 {c.get('records')}｜台账字节不变={c.get('ledger_bytes_stable')}"
                     f"｜consensus={c.get('consensus_count')}｜matched={c.get('matched_count')}")
        lines.append(f"  成本块降级={c.get('cost_degraded')}（沙箱没有行情，降级是预期）"
                     f"｜content_hash={str(c.get('content_hash'))[:16]}…")
    for p in r["problems"]:
        lines.append(f"  ! {p}")
    lines.append(f"  到点要跑的那一条命令: {r['command']}（22:30 之后；16:00-22:30 会被门禁挡）")
    lines.append(f"退出码 {r['rc']}（0=可到点直接跑｜2=断言失败｜3=blocked/门禁拦下）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 首条快照前置干跑（只写临时目录）")
    ap.add_argument("--date", default=None, help="目标交易日，默认上海今天")
    ap.add_argument("--tmp-dir", default=None, help="沙箱目录（默认 temp 新建，不自动删）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    trade_date = args.date or datetime.now(fl.SHANGHAI).date().isoformat()
    r = run(trade_date, Path(args.tmp_dir) if args.tmp_dir else None)
    print(json.dumps(r, ensure_ascii=False, indent=2) if args.json else render(r))
    return r["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
