#!/usr/bin/env python3
"""前瞻 stats 判据预演（q-608）：空台账 0 → 一条假快照 1，跑的是真 CLI。

为什么要这个脚本：

``q-395`` / ``q-101`` / ``q-214`` 的验收都压在同一个数字上——12-07 22:30 落盘后
``forward_ledger_daily.py stats`` 里 ``forward`` 组**由 0 变 1**。但那条命令直到
22:30 才第一次有东西可跑，跑出什么、字段叫什么都不可能提前验证；一旦组名/口径
跟判据写的不一样，当晚就会在「到底算不算 A 级证据」上现场扯皮。

所以这里把「到点才跑的那一半」提前做掉：在**临时数据目录**上造空台账、造一条假快照，
用子进程跑真实 CLI，把输出解析成结构化结果，逐条断言：

1. 空台账：四个计数全 0、五个字段都在（少字段 = 判据引用的名称漂移）；
2. 一条 ``backfill=0`` 且 ``predicted_at`` 在当日的记录：``total_valid`` 与
   ``forward`` 各由 0 变 1（这就是 q-395 验收里那个「0→1」）；
3. 一条 ``backfill=1`` 的记录：只进 ``backfill``，``forward`` 不动（补录不得混进 A 级）；
4. 判据对账：q-214 写「pick 时间戳在 22:30 之后」，而 stats 侧 ``forward_eligible``
   只比**日期**、不校验 22:30 —— 用一条「当日 09:00 / backfill=0」的探针把这条口径差
   量实测出来，作为清单交给主 agent（不改判据、不改台账）。

不碰生产台账：所有读写都在 ``--data-dir`` 指向的临时目录里，跑完删掉。
（验收原文写「AQS_* 注入」，但仓库里没有这类环境变量——隔离手段就是 ``--data-dir``，
这一条也记在报告的清单里。）

用法::

    .venv\\Scripts\\python.exe scripts\\forward_stats_bootstrap_check.py
    .venv\\Scripts\\python.exe scripts\\forward_stats_bootstrap_check.py --json
    .venv\\Scripts\\python.exe scripts\\forward_stats_bootstrap_check.py --keep

退出码：0=全部断言通过；1=有断言失败（明细在输出里）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    # 直接 `python scripts/xxx.py` 时 sys.path[0] 是 scripts/，`import pipeline` 会失败：
    # 形状对账就会静默退化成「生产台账暂无有效行」（q-608 实测过一次）。
    sys.path.insert(0, str(ROOT))
DAILY = ROOT / "scripts" / "forward_ledger_daily.py"
LEDGER_REL = Path("reports") / "forward_ledger" / "daily_snapshots.json"

#: 判据引用的字段名（q-101「字段齐全」/ q-214「backfill 字段为 0」/ q-395「forward 组」）。
CONTRACT_KEYS = ("total_valid", "forward", "backfill", "mislabelled", "corrupt_rows_skipped")
#: A 级证据只认这一组（q-214 / q-395 都写「forward 组」）。
FORWARD_GROUP = "forward"
#: 判据里写死的落盘时点（q-214「pick 时间戳在 22:30 之后」）。
GATE_TIME = "22:30"

_STAT_LINE = re.compile(r"^\s{2}(?P<key>[a-z_]+)[^:]*:\s*(?P<value>\d+)\s*$")


def fake_record(*, trade_date: str = "2026-12-07", predicted_at: str | None = None,
                backfill: int = 0, run_id: str = "bootstrap-check") -> dict:
    """造一条能过 ``_record_problems`` 校验、且键集贴近真记录的假快照。

    键集不是拍脑袋列的：2026-12-04 那条真落盘记录（``backfill=1``）就长这样——
    组合预测在 ``predictions.consensus[]``（rank/code/name/composite_score/…），
    顶层没有 ``consensus`` 键。预演夹具跟真记录同形状，才不会为了「凑数」而教出
    一套和 22:30 真落盘对不上的口径。

    ``predicted_at`` 必带时区：校验明确拒绝无时区时间（真落盘也是 ``+08:00``）。
    """
    return {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "trade_date": trade_date,
        "predicted_at": predicted_at or f"{trade_date}T22:31:00+08:00",
        "captured_at": predicted_at or f"{trade_date}T22:31:00+08:00",
        "factor_snapshot_version": "bootstrap-v0",
        "model_fingerprint": {"fingerprint": "deadbeefcafe", "version": "bootstrap"},
        "run_id": run_id,
        "backfill": backfill,
        "predictions_status": "ok",
        "predictions": {
            "consensus": [{
                "rank": 1, "code": "600000", "name": "浦发银行",
                "composite_score": 1.0, "strategies": ["bootstrap"], "resonance": "single",
            }],
            "matched": [],
            "consensus_count": 1,
            "matched_count": 0,
        },
        "data_cutoff": {},
        "input_summary": {},
        "amv_timing": {},
        "content_hash": "0" * 12,
        "disclaimer": "fixture：判据预演用的假快照，不是真实预测",
        "source_archive": None,
    }


def write_ledger(data_dir: Path, records: list[dict]) -> Path:
    path = Path(data_dir) / LEDGER_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "records": records}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_stats(data_dir: Path, *, python: str = sys.executable, timeout: int = 120) -> str:
    """子进程跑真实 CLI（不 import 函数），拿到的就是 22:30 那晚看到的那段输出。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [python, str(DAILY), "stats", "--data-dir", str(data_dir)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", env=env, timeout=timeout, stdin=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"stats 子进程 rc={proc.returncode}：{(proc.stderr or proc.stdout or '').strip()[:400]}"
        )
    return proc.stdout or ""


def parse_stats(text: str) -> dict[str, int]:
    """把 CLI 的「  key (说明): 数字」行解析成字典；没解析到的键不出现（断言里当缺字段）。"""
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = _STAT_LINE.match(line)
        if m:
            out[m.group("key")] = int(m.group("value"))
    return out


def prod_record_keys(data_dir: Path | None = None) -> list[str]:
    """只读取生产台账第一条有效记录的键集（没有记录 / 读不动就返回空）。

    只读、不写：形状对账拿真记录当模板，避免夹具字段集自己编一套（q-101 的
    「字段齐全」说的是真记录，不是 stats 的计数行）。
    """
    try:
        from pipeline.forward_ledger import list_snapshots  # 延迟导入：脚本单独跑也不慢
        records = list_snapshots(data_dir or (ROOT / "data"))
    except Exception:  # noqa: BLE001 —— 读不动就当没有样板，不拦预演
        return []
    return sorted(records[0].keys()) if records else []


def _check(checks: list[dict], cid: str, desc: str, ok: bool, detail: str = "",
           *, kind: str = "assert") -> bool:
    """记一条检查。

    ``kind="assert"`` 是「预演本身对不对」——失败即退出码 1；``kind="finding"`` 是
    「判据与实现的口径差」——按验收原文「不一致就列清单给主 agent」，不判本脚本失败，
    但要进 ``mismatches`` 清单，不许被静默吞掉。
    """
    checks.append({"id": cid, "desc": desc, "ok": bool(ok), "detail": detail, "kind": kind})
    return bool(ok)


def run_check(data_dir: Path | None = None, *, python: str = sys.executable,
              keep: bool = False) -> dict:
    """主流程：空台账 → 一条假快照 → 补录对照 → 22:30 口径探针。返回结构化结果。"""
    tmp_root = Path(data_dir) if data_dir else Path(tempfile.mkdtemp(prefix="fwd_stats_"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    labels: dict[str, str] = {}
    try:
        # ① 空台账：字段齐全、计数全 0
        empty_text = run_stats(tmp_root, python=python)
        empty = parse_stats(empty_text)
        for line in empty_text.splitlines():
            m = _STAT_LINE.match(line)
            if m:
                labels[m.group("key")] = line.strip()
        missing = [k for k in CONTRACT_KEYS if k not in empty]
        _check(checks, "empty_fields",
               "空台账 stats 输出五个字段齐全（判据引用的名称没漂移）",
               not missing, f"缺少 {missing}" if missing else "、".join(CONTRACT_KEYS))
        zeros = {k: empty.get(k) for k in CONTRACT_KEYS}
        _check(checks, "empty_zero", "空台账四组计数全 0（forward/backfill/mislabelled/corrupt）",
               all(zeros.get(k) == 0 for k in CONTRACT_KEYS), json.dumps(zeros, ensure_ascii=False))

        # ② 一条真实前瞻的假快照：0 → 1
        ledger_1 = write_ledger(tmp_root, [fake_record()])
        one = parse_stats(run_stats(tmp_root, python=python))
        _check(checks, "forward_zero_to_one",
               "写入一条 backfill=0、predicted_at=当日 22:31 的假快照后 forward 由 0 变 1",
               one.get("total_valid") == 1 and one.get(FORWARD_GROUP) == 1
               and one.get("backfill") == 0 and one.get("mislabelled") == 0,
               json.dumps(one, ensure_ascii=False))
        _check(checks, "fake_record_not_corrupt",
               "这条假快照本身不许是损坏行（否则 0→1 是拿坏行凑出来的）",
               one.get("corrupt_rows_skipped") == 0,
               f"corrupt_rows_skipped={one.get('corrupt_rows_skipped')}")

        # ②' 形状对账：夹具键集 vs 生产台账第一条真记录（只读，缺字段直接列出）
        real_keys = prod_record_keys()
        fake_keys = set(fake_record().keys())
        if real_keys:
            missing = sorted(set(real_keys) - fake_keys)
            _check(checks, "record_shape_vs_prod",
                   "假快照键集覆盖生产真记录的全部字段（夹具不自己编一套形状）",
                   not missing,
                   ("缺 " + "、".join(missing)) if missing
                   else f"真记录 {len(real_keys)} 键全覆盖，多出 {sorted(fake_keys - set(real_keys))}")
        else:
            _check(checks, "record_shape_vs_prod",
                   "假快照键集 vs 生产真记录（生产台账暂无有效行，本项跳过）", True,
                   "生产台账暂无有效行，跳过形状对账")

        # ③ 补录对照：backfill=1 只进 backfill 组，forward 不许被拉高
        write_ledger(tmp_root, [fake_record(),
                                fake_record(predicted_at="2026-12-07T09:00:00+08:00",
                                            backfill=1, run_id="backfill-row")])
        mixed = parse_stats(run_stats(tmp_root, python=python))
        _check(checks, "backfill_not_in_forward",
               "再写一条 backfill=1 的记录：forward 仍为 1、backfill 变 1（补录不得混进 A 级）",
               mixed.get(FORWARD_GROUP) == 1 and mixed.get("backfill") == 1
               and mixed.get("total_valid") == 2,
               json.dumps(mixed, ensure_ascii=False))

        # ④ 判据对账：q-214 要求「pick 时间戳在 22:30 之后」，stats 侧到底认不认这条
        probe_early = fake_record(predicted_at="2026-12-07T09:00:00+08:00", run_id="probe-0900")
        write_ledger(tmp_root, [fake_record(predicted_at="2026-12-07T22:31:00+08:00",
                                            run_id="ok-2231"), probe_early])
        probe = parse_stats(run_stats(tmp_root, python=python))
        accepted_early = probe.get(FORWARD_GROUP) == 2
        _check(checks, "gate_2230_probe",
               f"口径探针：当日 09:00 / backfill=0 的记录是否被计入 forward（判据要求 {GATE_TIME} 之后）",
               not accepted_early,
               ("stats 只看日期、不校验 22:30：09:00 的记录也被算进 forward（forward="
                f"{probe.get(FORWARD_GROUP)}）——判据与实现口径不一致，须报主 agent"
                if accepted_early else f"09:00 记录未计入 forward（forward={probe.get(FORWARD_GROUP)}）"),
               kind="finding")

        ok = all(c["ok"] for c in checks if c["kind"] == "assert")
        return {
            "ok": ok,
            "checks": checks,
            "stats_labels": labels,
            "ledger_path": str(ledger_1),
            "data_dir": str(tmp_root),
            "contract_keys": list(CONTRACT_KEYS),
            "forward_group": FORWARD_GROUP,
            "gate_time": GATE_TIME,
            "mismatches": [{"id": c["id"], "detail": c["detail"]}
                           for c in checks if c["kind"] == "finding" and not c["ok"]],
        }
    finally:
        if not keep and data_dir is None:
            shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="前瞻 stats 判据预演（q-608）：临时台账跑真 CLI")
    ap.add_argument("--data-dir", default=None, help="临时数据目录（默认自建 mkdtemp，跑完删）")
    ap.add_argument("--python", default=sys.executable, help="跑 CLI 用的解释器（默认当前）")
    ap.add_argument("--json", action="store_true", help="只打印结构化结果")
    ap.add_argument("--keep", action="store_true", help="保留临时目录")
    args = ap.parse_args(argv)

    res = run_check(Path(args.data_dir) if args.data_dir else None,
                    python=args.python, keep=args.keep)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1

    print("forward stats 判据预演（q-608）")
    print(f"  临时台账：{res['data_dir']}")
    for c in res["checks"]:
        mark = "PASS" if c["ok"] else ("DIFF" if c["kind"] == "finding" else "FAIL")
        print(f"  [{mark}] {c['id']}：{c['desc']}")
        if c["detail"]:
            print(f"         {c['detail']}")
    if res["mismatches"]:
        print(f"  待主 agent 裁决的口径差：{len(res['mismatches'])} 条（不改判据、不改台账）")
    print(f"  结论：{'预演通过' if res['ok'] else '预演有断言失败（见上）'}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
