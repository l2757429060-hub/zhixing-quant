#!/usr/bin/env python3
"""research/forward_chain_rehearsal.py — 三闸全绿预演：一份合成数据集喂三条真命令（q-653 / b-537）

为什么要有这一件：22:30 之后的三道闸（gate → check_forward_chain --record → selection_vs_snapshot_diff）
各自都有单测，但**没有任何一个测试拿同一份数据把三条串起来**。三条脚本读的是同一份台账/归档，
却各用各的读法（gate 走 `forward_snapshot_check` 五项、record 走日志 END 行 + 台账 forward 计数、
diff 自己一套逐位判据）——口径只要有一处对不上，22:30 那晚就会出现「闸1 PASS、闸3 FAIL」这种
互相打架的结果，而那时候没人有精力逐个查。

所以这里造一份**结构上像真的**合成数据集（归档 selection.json + 台账一条 backfill=0 的 22:31 记录 +
一条当日 END record_rc=0 的日志行），带显式路径参数把三条真命令各跑一遍，断言：

* 正常样本：三条 rc 全 0（≠「哪条脚本被改坏了」）；
* 22:29 样本：gate 必须判非 0（早于闸线就不是收盘后前瞻）；
* backfill=1 样本：gate 与 diff 都必须判非 0（补录不许当 A 级证据）。

判据仍由三条脚本给，这里只负责造数据、跑命令、把三份 stdout 摆在一起。

用法::

    .venv\\Scripts\\python.exe research/forward_chain_rehearsal.py            # 内存里跑三例，打表
    .venv\\Scripts\\python.exe research/forward_chain_rehearsal.py --report   # 另写预演报告
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATE = "2026-12-07"
ARCHIVE = f"{DATE}_215853_654238"
GENERATED = f"{DATE}T21:58:53.655895+08:00"
GOOD_PICK = f"{DATE}T22:31:05+08:00"
EARLY_PICK = f"{DATE}T22:29:00+08:00"

#: 30 只合成名单（代码/名称/分数）。权重两边都写，免得 diff 落到 WEIGHT_ABSENT 的 DEGRADED。
CODES = [(f"{600000 + i * 7:06d}", f"合成{i + 1:02d}", round(9.5 - i * 0.1, 3)) for i in range(30)]


@dataclass
class Fixture:
    """一份合成数据集的全部路径（三条命令各取自己那几份）。"""

    base: Path
    ledger: Path
    selections: Path
    archive_dir: Path
    log: Path
    state: Path
    picks: Path
    record: dict = field(default_factory=dict)


def selection_payload(date: str = DATE, *, with_weights: bool = True) -> dict:
    """归档 selection.json：结构照生产归档（evaluation_metadata + stats + consensus）。"""
    items = []
    for code, name, score in CODES:
        item = {"code": code, "name": name, "composite_score": score,
                "strategies": ["BrickChartStrategy"]}
        if with_weights:
            item["weight"] = round(1.0 / len(CODES), 6)
        items.append(item)
    return {
        "evaluation_metadata": {
            "signal_date": date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "ranking_frozen_on": "2026-09-04",
            "generated_at": GENERATED,
        },
        "stats": {"valid": 4984},
        "consensus": items,
        "matched": [],
    }


def record_payload(selection: dict, date: str = DATE, *, predicted_at: str = GOOD_PICK,
                   backfill: int = 0) -> dict:
    """台账一条记录：字段照 forward_e2e_audit 的必备项，content_hash 用台账口径现算。"""
    from pipeline.forward_ledger import _content_hash, _hash_body

    meta = selection["evaluation_metadata"]
    consensus = [{"rank": i, "code": p["code"], "name": p["name"],
                  "composite_score": p["composite_score"],
                  "strategies": p["strategies"], "macd_status": "dif_positive",
                  "strongest_signal": "brick_xg", "industry": "沪市主板", "resonance": "single",
                  **({"weight": p["weight"]} if "weight" in p else {})}
                 for i, p in enumerate(selection["consensus"], start=1)]
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "9b1c7f3d5e6a4b2c8d0e1f2a3b4c5d6e",
        "trade_date": date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": meta["ranking_version"],
        "model_fingerprint": {"fingerprint": "4eb41e9e6da4",
                              "ranking_version": meta["ranking_version"], "legacy": False},
        "data_cutoff": {"signal_date": meta["signal_date"],
                        "archive_generated_at": meta["generated_at"], "data_as_of": date},
        "backfill": backfill,
        "source_archive": ARCHIVE,
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": selection["stats"]["valid"],
                          "signal_date": meta["signal_date"],
                          "point_in_time_complete": meta["point_in_time_complete"],
                          "ranking_version": meta["ranking_version"],
                          "archives_on_date": 1},
        "predictions": {"consensus": consensus, "matched": [],
                        "consensus_count": len(consensus), "matched_count": 0},
        # 闸1 的名单自洽要拿它跟 consensus 前 30 逐位比：同一份快照里两套篮子不许分叉
        "predicted_cost": {"schema": "cost-v1", "basket": {
            "codes": [p["code"] for p in selection["consensus"][:30]],
            "size": min(30, len(selection["consensus"])), "rule": "equal_weight_top30"}},
        "amv_timing": {"active": False, "signal_date": date},
    }
    record["content_hash"] = _content_hash(_hash_body(record))
    return record


def build(base: Path, date: str = DATE, *, predicted_at: str = GOOD_PICK,
          backfill: int = 0, with_weights: bool = True) -> Fixture:
    """在 base 下铺一份完整数据集；返回三条命令各自要用的路径。"""
    selections = base / "selections"
    archive_dir = selections / ARCHIVE
    archive_dir.mkdir(parents=True, exist_ok=True)
    selection = selection_payload(date, with_weights=with_weights)
    (archive_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    record = record_payload(selection, date, predicted_at=predicted_at, backfill=backfill)
    ledger = base / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": [record]},
                                 ensure_ascii=False, indent=2), encoding="utf-8")

    log = base / "forward_ledger_daily.log"
    log.write_text(
        f"[周一 {date.replace('-', '/')} 22:30:29.83] END record_rc=0 verify_rc=0 "
        "score_rc=0 picks_rc=0 paper_rc=0\n", encoding="utf-8")
    return Fixture(base=base, ledger=ledger, selections=selections, archive_dir=archive_dir,
                   log=log, state=base / "forward_chain_state.json",
                   picks=base / "portfolio_picks_latest.json", record=record)


def commands(fx: Fixture, date: str = DATE) -> list[tuple[str, list[str]]]:
    """三条真命令 + 各自参数（全部显式指向合成数据集，绝不碰生产台账）。"""
    gate = [sys.executable, str(ROOT / "scripts" / "first_snapshot_gate.py"),
            "--date", date, "--ledger", str(fx.ledger),
            "--selections-dir", str(fx.selections), "--picks-file", str(fx.picks),
            "--no-incident"]
    record = [sys.executable, str(ROOT / "scripts" / "check_forward_chain.py"),
              "--date", date, "--log", str(fx.log), "--selections", str(fx.selections),
              "--ledger", str(fx.ledger), "--state-file", str(fx.state),
              # 时间注入：验收时点是 22:35，预演在白天跑必须把「现在」钉在当晚 22:40，
              # 否则闸2 恒 PENDING（rc=2），预演就永远看不到「三闸全绿」那一行。
              "--now", f"{date}T22:40:00", "--record"]
    diff = [sys.executable, str(ROOT / "scripts" / "selection_vs_snapshot_diff.py"),
            "--date", date, "--archive", str(fx.archive_dir),
            "--selections-dir", str(fx.selections), "--ledger", str(fx.ledger)]
    return [("gate", gate), ("record", record), ("diff", diff)]


@dataclass
class Case:
    """一例预演：合成参数 + 三条命令的 (rc, 输出)。"""

    name: str
    predicted_at: str
    backfill: int
    rcs: dict[str, int] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def all_zero(self) -> bool:
        return all(rc == 0 for rc in self.rcs.values()) and len(self.rcs) == 3


def run_case(name: str, *, predicted_at: str = GOOD_PICK, backfill: int = 0,
             timeout: int = 120) -> Case:
    """在临时目录里铺数据集并顺序跑三条命令（顺序与 22:30 之后的真实流程一致）。"""
    case = Case(name=name, predicted_at=predicted_at, backfill=backfill)
    with tempfile.TemporaryDirectory(prefix="fcr_") as tmp:
        fx = build(Path(tmp), predicted_at=predicted_at, backfill=backfill)
        for key, cmd in commands(fx):
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout,
                                  stdin=subprocess.DEVNULL)
            case.rcs[key] = int(proc.returncode)
            case.outputs[key] = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return case


def _first_line(text: str, *, prefer: str = "") -> str:
    """取一行摘要：优先含 prefer 的那行（闸1 的判定在「签字门」行，不在表头）。"""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if prefer:
        for line in lines:
            if prefer in line:
                return line[:200]
    return lines[0][:200] if lines else "（无输出）"


def format_case(case: Case) -> str:
    marks = " ".join(f"{key}={rc}" for key, rc in case.rcs.items())
    return (f"{case.name}｜predicted_at={case.predicted_at}｜backfill={case.backfill}｜{marks}"
            f"\n    闸1 {_first_line(case.outputs.get('gate', ''), prefer='签字门')}"
            f"\n    闸2 {_first_line(case.outputs.get('record', ''))}"
            f"\n    闸3 {_first_line(case.outputs.get('diff', ''))}")


CASES = [
    ("正常样本", GOOD_PICK, 0),
    ("22:29 早于闸线", EARLY_PICK, 0),
    ("backfill=1 事后补录", GOOD_PICK, 1),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三闸全绿预演（合成数据，只读生产）")
    ap.add_argument("--report", action="store_true", help="另写 reports/forward_chain_rehearsal_2026.md")
    ap.add_argument("--timeout", type=int, default=120, help="单条命令超时秒数")
    args = ap.parse_args(argv)

    results = [run_case(name, predicted_at=ts, backfill=bf, timeout=args.timeout)
               for name, ts, bf in CASES]
    for case in results:
        print(format_case(case))

    good = results[0]
    ok_good = good.all_zero
    ok_early = good.rcs.get("gate") == 0 and results[1].rcs.get("gate", 0) != 0
    ok_backfill = (results[2].rcs.get("gate", 0) != 0 and results[2].rcs.get("diff", 0) != 0)
    verdict = "PASS" if (ok_good and ok_early and ok_backfill) else "FAIL"
    print(f"{verdict} 预演｜正常样本三闸全 0={ok_good}｜22:29 被闸1 拦下={ok_early}"
          f"｜backfill=1 被闸1+闸3 拦下={ok_backfill}")

    if args.report:
        path = ROOT / "reports" / "forward_chain_rehearsal_2026.md"
        body = ["# 三闸全绿预演（q-653 / b-537）", "",
                f"生成时间：{__import__('datetime').datetime.now().isoformat(timespec='seconds')}",
                "", "## 结论", "",
                f"{verdict}：正常样本三闸 rc 全 0；22:29 被闸1 拦下；backfill=1 被闸1+闸3 拦下。",
                "", "## 三例逐条", ""]
        for case in results:
            body += [f"### {case.name}", "", "```", format_case(case), "```", ""]
        path.write_text("\n".join(body), encoding="utf-8")
        print(f"报告 → {path.relative_to(ROOT)}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
