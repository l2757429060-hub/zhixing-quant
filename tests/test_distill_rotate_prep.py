"""蒸馏批次轮换预演单测（q-556）。

全部用 tmp 夹具造数据，不碰真 batch 目录、不动计划任务、不起老师。
锁三件事：

1. **判决**：批次满 → ROTATE（rc=2）+ 归档/新批两条命令；未满 → CONTINUE（rc=0），不许
   在没满的时候也给一份「归档」命令（那会被人照抄把在跑的批次搬走）。
2. **口径**：done 以 hashes 唯一 hash 为准（manifest 在窗口里是旧数），台账带 BOM 时第一行
   不能丢（PS 5.1 的 Add-Content -Encoding UTF8 写出来就是 BOM）。
3. **只读**：跑一遍之后工作目录里一个文件都不能多、不能改——这脚本的产出就是打印。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.distill_rotate_prep import (
    main,
    window_throughput,
)

TASKS = ("factor_expr", "announcement_extract", "kb_qa", "ai_review")


def _write_batch(
    root: Path,
    *,
    done: int = 2000,
    target: int = 2000,
    manifest_done: int | None = None,
    completed: bool = True,
    by_task: dict[str, int] | None = None,
    dup_hashes: int = 0,
    manifest: bool = True,
) -> Path:
    batch = root / "data" / "reports" / "qwen_tuning" / "distill_batch"
    batch.mkdir(parents=True, exist_ok=True)
    by_task = by_task or {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    if manifest:
        (batch / "manifest.json").write_text(
            json.dumps(
                {
                    "target": target,
                    "done": done if manifest_done is None else manifest_done,
                    "completed": completed,
                    "stop_reason": "target" if completed else "budget",
                    "finished_at": "2026-12-07T12:22:48+08:00",
                    "by_task": by_task,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    if done:
        rows = [json.dumps({"hash": f"h{i}"}) for i in range(done)]
        if dup_hashes:  # 重复 hash 不该把 done 抬上去
            rows += [json.dumps({"hash": f"h{i}"}) for i in range(dup_hashes)]
        rows.insert(1, "{坏行")
        (batch / "hashes.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return batch


def _write_ledger(root: Path, rows: list[dict], bom: bool = True) -> Path:
    p = root / "data" / "logs" / "distill_window_runs.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    p.write_text(("\ufeff" + text) if bom else text, encoding="utf-8")
    return p


def _seeds(root: Path, demand: dict[str, int] | None = None) -> Path:
    demand = demand or {"factor_expr": 8, "announcement_extract": 58, "kb_qa": 18, "ai_review": 14}
    p = root / "qwen_tuning" / "seeds.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for task, n in demand.items():
        lines += [json.dumps({"task": task, "user": f"{task} 提示 {i}"}, ensure_ascii=False) for i in range(n)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _argv(root: Path) -> list[str]:
    return [
        "--batch-dir", str(root / "data" / "reports" / "qwen_tuning" / "distill_batch"),
        "--archive-root", str(root / "data" / "reports" / "qwen_tuning" / "archive"),
        "--ledger", str(root / "data" / "logs" / "distill_window_runs.jsonl"),
        "--seeds", str(root / "qwen_tuning" / "seeds.jsonl"),
        "--date", "2026-12-07",
    ]


FULL_LEDGER = [
    {"ts": "2026-12-07T11:19:33", "budget_s": 1700, "exit": 5, "done_before": 1737, "done_after": 1848, "added": 111},
    {"ts": "2026-12-07T11:53:57", "budget_s": 1800, "exit": 1, "done_before": 1848, "done_after": 1956, "added": 108},
    {"ts": "2026-12-07T12:22:49", "budget_s": 360, "exit": 0, "done_before": 1998, "done_after": 2000, "added": 2},
]


# ------------------------------------------------------------------ 判决


def test_full_batch_rotates_and_prints_two_commands(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    rc = main(_argv(tmp_path))
    out = capsys.readouterr().out

    assert rc == 2, "批次满了必须以 rc=2 收尾，否则到点流程会当它是「无需动作」"
    assert "判决：ROTATE" in out
    assert "空转" in out, "必须把 04:10 空转这件事写出来，不能只说「已满」"
    # 第 1 条：归档
    assert "Move-Item" in out
    assert "archive/distill_batch_2000_2026-12-07" in out
    assert "New-Item" in out, "归档目标目录要先建，不然 Move-Item 直接失败"
    # 第 2 条：两套候选参数，且都要拍板
    assert "-Target 2600" in out
    assert "-Target 2000 -Task announcement_extract,kb_qa,ai_review" in out
    assert "都要用户拍板" in out


def test_partial_batch_only_continue_no_archive(tmp_path, capsys):
    _write_batch(tmp_path, done=1200, target=2000, completed=False, manifest_done=1200)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    rc = main(_argv(tmp_path))
    out = capsys.readouterr().out

    assert rc == 0
    assert "判决：CONTINUE" in out
    assert "不需要归档" in out
    assert "Move-Item" not in out, "没满还给出归档命令，照抄就跑飞了"
    assert "-Target 2600" not in out, "没满不该劝人换参数"


def test_hashes_beat_stale_manifest_done(tmp_path, capsys):
    # 真实场景：窗口在跑时 manifest 还写上窗的 1026，hashes 已经 2000
    _write_batch(tmp_path, done=2000, target=2000, manifest_done=1026)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    rc = main(_argv(tmp_path))
    out = capsys.readouterr().out

    assert rc == 2, "按 manifest 旧数会判成还能续跑，实际开窗必空转"
    assert "done（hashes 口径）：2000" in out
    assert "manifest.done=1026" in out and "按 hashes 判" in out


def test_duplicate_hashes_do_not_inflate_done(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000, dup_hashes=5)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    rc = main(_argv(tmp_path))
    out = capsys.readouterr().out

    assert rc == 2
    assert "done（hashes 口径）：2000" in out, "重复 hash 不该当成 2005 条"


def test_missing_manifest_and_hashes_fails_loudly(tmp_path, capsys):
    _write_batch(tmp_path, done=0, manifest=False)
    rc = main(_argv(tmp_path))
    err = capsys.readouterr().err

    assert rc == 1
    assert "FAIL" in err
    assert "别开窗" in err or "先查数据目录" in err


# ------------------------------------------------------------------ 口径细节


def test_ledger_bom_first_row_is_counted(tmp_path):
    # PS 5.1 的 Add-Content -Encoding UTF8 会写 BOM；用 utf-8 读会把第一行吞掉，
    # 而第一行往往就是唯一一条整窗轮次
    _write_ledger(
        tmp_path,
        [{"ts": "2026-12-07T07:35:06", "budget_s": 3600, "exit": 1, "added": 142}],
        bom=True,
    )
    tp = window_throughput(tmp_path / "data" / "logs" / "distill_window_runs.jsonl")

    assert tp["n"] == 1
    assert round(tp["mid"]) == 142


def test_throughput_ignores_target_short_and_nonrun_exits(tmp_path):
    _write_ledger(
        tmp_path,
        [
            {"ts": "1", "budget_s": 3600, "exit": 1, "added": 142},   # 采
            {"ts": "2", "budget_s": 360, "exit": 0, "added": 2},      # 达标短窗，折小时=20，不许采
            {"ts": "3", "budget_s": 3600, "exit": 3, "added": 0},     # 被时间窗拦下，没真跑
            {"ts": "4", "budget_s": 600, "exit": 2, "added": 0},      # 老师不在线
        ],
    )
    tp = window_throughput(tmp_path / "data" / "logs" / "distill_window_runs.jsonl")

    assert tp["n"] == 1, "只有 exit∈{1,5} 且 added>0 才算有效轮次"
    assert round(tp["mid"]) == 142


# ------------------------------------------------------------------ 配比证据


def test_option_b_stops_factor_expr_and_a_worsens_skew(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    assert main(_argv(tmp_path)) == 2
    out = capsys.readouterr().out

    # B 的配比是按真提示池算的：三任务里没有 factor_expr，本批就该是 0 条
    assert "factor_expr：本批约 0 条" in out
    assert "B｜" in out and "announcement_extract 64.4%" in out
    # A 照旧四任务：factor_expr 在池里占 57%，全库占比反而被推到 49.9%
    assert "factor_expr 57.1%" in out
    assert "全库 49.9%" in out


def test_archive_dest_exists_is_warned(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)
    dest = tmp_path / "data" / "reports" / "qwen_tuning" / "archive" / "distill_batch_2000_2026-12-07"
    dest.mkdir(parents=True)

    rc = main(_argv(tmp_path))
    out = capsys.readouterr().out

    assert rc == 2
    assert "WARN" in out and "Move-Item 会直接失败" in out


def test_new_targets_stay_inside_batch_bounds(tmp_path, capsys):
    # manifest 里写着 1500（历史坏值）也不许给出 1999 这种参数：distill_batch 起完老师才 ValueError
    _write_batch(tmp_path, done=1600, target=1500)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    assert main(_argv(tmp_path)) == 2
    out = capsys.readouterr().out
    assert "-Target 2600" in out and "-Target 2000 -Task" in out
    assert "-Target 1500" not in out


def test_json_output_is_machine_readable(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    rc = main(_argv(tmp_path) + ["--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 2
    assert payload["read_only"] is True
    assert payload["assess"]["verdict"] == "ROTATE"
    assert payload["archive"]["dest"].endswith("distill_batch_2000_2026-12-07")
    assert {o["key"] for o in payload["options"]} == {"A", "B"}


# ------------------------------------------------------------------ 只读


def test_prep_writes_nothing(tmp_path, capsys):
    _write_batch(tmp_path, done=2000, target=2000)
    _write_ledger(tmp_path, FULL_LEDGER)
    _seeds(tmp_path)

    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    before_names = {p.name for p in tmp_path.rglob("*")}

    assert main(_argv(tmp_path)) == 2
    capsys.readouterr()

    after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    after_names = {p.name for p in tmp_path.rglob("*")}

    assert after == before, "脚本是只读的，任何文件都不许被改"
    assert after_names == before_names, "不许建归档目录、不许建临时文件"
    assert not (tmp_path / "data" / "reports" / "qwen_tuning" / "archive").exists()
