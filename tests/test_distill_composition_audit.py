"""tests/test_distill_composition_audit.py — 蒸馏样本配比体检的口径（q-471）

钉住四件容易混的事：
1. 偏差的符号与红标阈值：偏差 = 现有占比 − 需求占比，**严格大于 10pp** 才标红；
2. 需求条数按最大余数法折算，各条数之和必须恰为 target（不能多也不能少）；
3. 缺口的符号：正=要补采，负=已超额（不是「缺口为负所以要删」）；
4. 「只补不删」要多少总量由占比最高的那条决定，且新补条数之和 = 总量差；
5. 体检只读：不写 manifest、不删样本、不改 target。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dc = _load("distill_composition_audit_under_test", "research/distill_composition_audit.py")

# 与生产 seeds 同构的需求占比：98 条提示 = 58 / 18 / 14 / 8
SEED_ROWS = (
    [{"task": "announcement_extract"}] * 58
    + [{"task": "kb_qa"}] * 18
    + [{"task": "ai_review"}] * 14
    + [{"task": "factor_expr"}] * 8
)
QUOTA_2000 = {"announcement_extract": 1184, "kb_qa": 367, "ai_review": 286, "factor_expr": 163}


def _write(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _samples(counts: dict[str, int]) -> list[dict]:
    return [{"task": t} for t, n in counts.items() for _ in range(n)]


# ---------------------------------------------------------------- 读盘 / 计数


def test_read_jsonl_skips_blank_and_bad_lines(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"task": "kb_qa"}\n\nnot-json\n{"task": "ai_review"}\n', encoding="utf-8")
    rows = dc.read_jsonl(path)
    assert dc.task_counts(rows) == {"kb_qa": 1, "ai_review": 1}


def test_task_counts_marks_unknown_and_missing():
    counts = dc.task_counts([{"task": "kb_qa"}, {"task": ""}, {"prompt": "x"}])
    assert counts["kb_qa"] == 1
    assert counts["<unknown>"] == 2


# ---------------------------------------------------------------- 需求折算


def test_demand_quotas_sum_to_target_and_match_seed_mix():
    quotas = dc.demand_quotas(SEED_ROWS, 2000)
    assert sum(quotas.values()) == 2000
    assert quotas == QUOTA_2000


def test_demand_quotas_survives_empty_seeds():
    assert dc.demand_quotas([], 500) == {t: 0 for t in dc.TASKS}


def test_largest_remainder_sums_to_total_for_uneven_shares():
    shares = {"a": 0.5, "b": 0.3, "c": 0.2}
    for total in (1, 7, 99, 1000):
        out = dc.largest_remainder(shares, total)
        assert sum(out.values()) == total


def test_largest_remainder_zero_target_is_all_zero():
    assert dc.largest_remainder({"a": 1.0}, 0) == {"a": 0}


# ---------------------------------------------------------------- 缺口与偏差


def test_gap_sign_positive_means_need_more_samples():
    rows = {r["task"]: r for r in dc.gap_rows({"factor_expr": 808, "announcement_extract": 521,
                                              "kb_qa": 406, "ai_review": 265}, QUOTA_2000)}
    assert rows["announcement_extract"]["gap"] == 663
    assert rows["factor_expr"]["gap"] == -645


def test_gap_rows_sorted_by_gap_desc():
    rows = dc.gap_rows({"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265},
                       QUOTA_2000)
    assert [r["gap"] for r in rows] == sorted((r["gap"] for r in rows), reverse=True)


def test_deviation_pp_sign_and_red_threshold_is_strict():
    # 现有占比恰好比需求高 10.0pp → 不标红；高 11pp → 标红
    quotas = {"kb_qa": 45, "ai_review": 55, "factor_expr": 0, "announcement_extract": 0}
    at_line = dc.gap_rows({"kb_qa": 55, "ai_review": 45}, quotas)
    over_line = dc.gap_rows({"kb_qa": 56, "ai_review": 44}, quotas)
    assert [r["red"] for r in at_line if r["task"] == "kb_qa"] == [False]
    assert [r["red"] for r in over_line if r["task"] == "kb_qa"] == [True]
    assert abs(next(r["delta_pp"] for r in at_line if r["task"] == "kb_qa") - 10.0) < 1e-9


def test_production_skew_flags_two_tasks_red():
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    rows = dc.gap_rows(counts, QUOTA_2000)
    red = {r["task"] for r in rows if r["red"]}
    assert red == {"factor_expr", "announcement_extract"}
    factor = next(r for r in rows if r["task"] == "factor_expr")
    assert factor["delta_pp"] == pytest.approx(40.4 - 8.15, abs=0.2)


# ---------------------------------------------------------------- 只补不删的总量


def test_dilution_total_is_driven_by_worst_over_representation():
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    plan = dc.dilution_plan(counts, QUOTA_2000)
    # factor_expr 808 / 8.2% ≈ 9900，其它任务所需总量都更低
    assert plan["total"] >= 9800 and plan["total"] <= 10000
    assert plan["extra"] == plan["total"] - 2000
    assert sum(plan["per_task"].values()) == plan["extra"]
    assert plan["per_task"]["factor_expr"] == 0  # 超额那条不再补
    assert plan["multiplier"] == pytest.approx(plan["total"] / 2000)


def test_dilution_plan_of_balanced_corpus_is_identity():
    quotas = {"factor_expr": 4, "kb_qa": 4, "announcement_extract": 0, "ai_review": 0}
    plan = dc.dilution_plan({"factor_expr": 4, "kb_qa": 4}, quotas)
    assert plan["total"] == 8
    assert plan["extra"] == 0
    assert set(plan["per_task"].values()) == {0}


# ---------------------------------------------------------------- 产能分配


def test_quota_fill_plan_marks_unreachable_when_capacity_zero():
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    plan = dc.quota_fill_plan(counts, QUOTA_2000, 0)
    assert plan["spent"] == 0
    assert plan["unreachable"] == {"announcement_extract": 663, "ai_review": 21}


def test_quota_fill_plan_respects_capacity_and_caps_at_quota():
    counts = {"factor_expr": 0, "announcement_extract": 0, "kb_qa": 0, "ai_review": 0}
    plan = dc.quota_fill_plan(counts, QUOTA_2000, 100)
    assert plan["spent"] == 100
    assert all(n <= QUOTA_2000[t] for t, n in plan["plan"].items())


# ---------------------------------------------------------------- 时间窗


def test_policy_switch_time_takes_first_mark_only(tmp_path):
    log = tmp_path / "distill_window.log"
    log.write_text(
        "[2026-12-07 10:00:00] 全量四任务\n"
        "[2026-12-07 10:54:32] 只采这些任务：announcement_extract\n"
        "[2026-12-07 11:30:00] 只采这些任务：kb_qa\n",
        encoding="utf-8",
    )
    ts = dc.policy_switch_time(log)
    assert ts is not None and ts.hour == 10 and ts.minute == 54


def test_policy_switch_time_missing_log_is_none(tmp_path):
    assert dc.policy_switch_time(tmp_path / "nope.log") is None


def test_split_by_policy_counts_before_and_after():
    policy_at = dc.parse_at("2026-12-07T10:54:32+08:00")
    hashes = [
        {"task": "factor_expr", "at": "2026-12-07T09:00:00+08:00"},
        {"task": "kb_qa", "at": "2026-12-07T11:00:00+08:00"},
        {"task": "kb_qa", "at": "2026-12-07T11:10:00+08:00"},
        {"task": "kb_qa", "at": "bad"},
    ]
    split = dc.split_by_policy(hashes, policy_at)
    assert split["before"]["factor_expr"] == 1
    assert split["after"]["kb_qa"] == 2
    assert split["bad_at"] == 1


def test_hourly_growth_keeps_last_n_hours():
    hashes = [
        {"task": "kb_qa", "at": f"2026-12-07T{h:02d}:10:00+08:00"} for h in range(6, 14)
    ]
    buckets = dc.hourly_growth(hashes, hours=3)
    assert [b["hour"] for b in buckets] == ["2026-12-07T11", "2026-12-07T12", "2026-12-07T13"]
    assert all(b["counts"] == {"kb_qa": 1} for b in buckets)


# ---------------------------------------------------------------- 端到端（只读）


def _payload(tmp_path: Path, counts: dict[str, int], log_at: str = "2026-12-07T10:54:32+08:00"):
    log = tmp_path / "distill_window.log"
    log.write_text(f"[{log_at.replace('T', ' ')[:19]}] 只采这些任务\n", encoding="utf-8")
    manifest = {"target": 2000, "done": sum(counts.values()), "stop_reason": "target"}
    return dc.build_payload(
        samples=_samples(counts),
        hashes=[{"task": t, "at": log_at} for t in counts],
        seeds=SEED_ROWS,
        manifest=manifest,
        log_path=log,
        checked_at="2026-12-07T12:30:00+08:00",
    )


def test_build_payload_states_counts_demand_and_red_flags(tmp_path):
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    payload = _payload(tmp_path, counts)
    assert payload["current"]["total"] == 2000
    assert payload["target"] == 2000
    assert set(payload["red_tasks"]) == {"factor_expr", "announcement_extract"}
    rows = {r["task"]: r for r in payload["current"]["rows"]}
    assert rows["announcement_extract"]["quota"] == 1184
    assert rows["announcement_extract"]["gap"] == 663
    assert payload["dilution"]["extra"] > 7000


def test_markdown_marks_red_rows_and_gives_collection_advice(tmp_path):
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    md = dc.build_markdown(_payload(tmp_path, counts))
    factor_line = next(line for line in md.splitlines() if line.startswith("| factor_expr |"))
    ann_line = next(line for line in md.splitlines() if line.startswith("| announcement_extract |"))
    kb_line = next(line for line in md.splitlines() if line.startswith("| kb_qa |"))
    assert "🔴" in factor_line and "🔴" in ann_line
    assert "🔴" not in kb_line
    assert "补采建议" in md
    assert "9915" in md or "9900" in md  # 只补不删所需总量
    assert "降采样" in md
    assert "target" in md and "不改" in md


def test_build_payload_does_not_touch_manifest(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir()
    manifest_path = batch / "manifest.json"
    manifest = {"target": 2000, "done": 4, "stop_reason": "target"}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = manifest_path.read_bytes()
    dc.build_payload(
        samples=_samples({"factor_expr": 4}),
        hashes=[{"task": "factor_expr", "at": "2026-12-07T09:00:00+08:00"}],
        seeds=SEED_ROWS,
        manifest=json.loads(manifest_path.read_text(encoding="utf-8")),
        log_path=tmp_path / "no.log",
    )
    assert manifest_path.read_bytes() == before


def test_main_writes_report_and_json_without_touching_batch(tmp_path):
    batch = tmp_path / "batch"
    batch.mkdir()
    counts = {"factor_expr": 808, "announcement_extract": 521, "kb_qa": 406, "ai_review": 265}
    _write(batch, "samples.jsonl", _samples(counts))
    _write(batch, "hashes.jsonl", [{"task": t, "at": "2026-12-07T11:00:00+08:00"} for t in counts])
    manifest = {"target": 2000, "done": 2000, "stop_reason": "target"}
    (batch / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    before = (batch / "manifest.json").read_bytes()
    seeds = _write(tmp_path, "seeds.jsonl", SEED_ROWS)
    out = tmp_path / "reports" / "mix.md"
    jout = tmp_path / "reports" / "mix.json"

    rc = dc.main([
        "--batch-dir", str(batch), "--seeds", str(seeds), "--log", str(tmp_path / "no.log"),
        "--out", str(out), "--json-out", str(jout),
    ])

    assert rc == 0
    assert "🔴" in out.read_text(encoding="utf-8")
    payload = json.loads(jout.read_text(encoding="utf-8"))
    assert payload["target"] == 2000
    assert (batch / "manifest.json").read_bytes() == before
