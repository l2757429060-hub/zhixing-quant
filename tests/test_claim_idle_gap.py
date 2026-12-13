"""tests/test_claim_idle_gap.py — 「拒后空转」口径钉子（q-707）

这份审计最容易出的三个错，都不是算错数，而是口径错：

1. **把「连拒 3 次」算成 3 段** → 同一段等待被重复计入，p90 被「同一分钟里拒了三次」灌水；
2. **把未闭环的样本塞进分位** → 拒完之后就退场的路，右端会被拉到 journal 末尾（整夜），
   p90 直接变成几百分钟；
3. **把旧格式/回落认领漏掉** → 老 `…（by tick:q-N）` 的认领成功不认，`EVT=fallback` 不认，
   大量「其实拿到了活」的 episode 被误判成未闭环。

另外 journal 是并发追加写的，撕裂行必然出现，解析必须按行跳过而不是整份崩掉。

本文件用合成行钉死这些口径，不依赖真实 journal（真实数据在报告里）。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # dataclass + `from __future__ import annotations` 要靠 sys.modules 里的模块解析类型，
    # 不先注册会在 exec_module 阶段 AttributeError（Python 3.14 实测）。
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "claim_idle_gap.py", "claim_idle_gap_under_test")


def row(ts: str, actor: str, action: str, target: str = "q-100", detail: str = "") -> dict:
    return {"ts": ts, "actor": actor, "action": action, "target": target, "detail": detail}


def refuse(ts: str, actor: str, target: str = "q-100", reason: str = "file_conflict") -> dict:
    return row(ts, actor, "claim_refused", target,
               f"EVT=claim_fail by={actor} id={target} rc=6 at={ts} reason={reason}｜REFUSE: 文件重叠")


def success(ts: str, actor: str, target: str = "q-100") -> dict:
    return row(ts, actor, "claim", target,
               f"EVT=claim by={actor} id={target} rc=0 at={ts}｜认领｜某任务")


def episodes_of(rows: list[dict]) -> list:
    refs, oks, _ = mod.collect_events(rows)
    horizons: dict[str, datetime] = {}
    for r in rows:
        a = mod.normalize_actor(r.get("actor"))
        ts = mod.parse_ts(r.get("ts"))
        if a and ts and (a not in horizons or ts > horizons[a]):
            horizons[a] = ts
    return mod.build_episodes(refs, oks, horizons)


def test_torn_lines_and_bom_are_skipped_not_fatal():
    """并发追加的撕裂行、BOM 行都要能吃掉：坏行计数、好行照常解析。"""
    lines = [
        "\ufeff" + json.dumps(refuse("2026-12-07T10:00:00", "tick:q-001")),
        "",
        '{"ts": "2026-12-07T10:01:00", "actor": "tick:q-001", "act',   # 撕裂行
        "not json at all",
        json.dumps(success("2026-12-07T10:05:00", "tick:q-001")),
    ]
    rows, bad, blank = mod.load_rows(lines)
    assert len(rows) == 2
    assert bad == 2
    assert blank == 1
    refs, oks, dropped = mod.collect_events(rows)
    assert len(refs) == 1 and len(oks) == 1
    assert dropped.get("bad_ts", 0) == 0


def test_actor_normalization_keeps_only_lane_identity():
    """裸 tick / tick:tick / manual 分不出是哪条路，必须剔出统计，不能压成一个巨慢 actor。"""
    assert mod.normalize_actor("tick:q-469") == "q-469"
    assert mod.normalize_actor("tick-q082") == "q-082"
    assert mod.normalize_actor("tick") == ""
    assert mod.normalize_actor("tick:tick") == ""
    assert mod.normalize_actor("manual") == ""
    assert mod.normalize_actor(None) == ""
    rows = [refuse("2026-12-07T10:00:00", "tick:tick")]
    refs, oks, dropped = mod.collect_events(rows)
    assert refs == [] and dropped  # 记进 dropped，而不是静默消失


def test_refusal_reason_classification_both_formats():
    """新格式认 reason=<code>，老格式只有中文 message，按关键词兜底；两者都要归到同一个桶。"""
    new = "EVT=claim_fail by=tick:q-1 id=q-1 rc=6 at=2026-12-07T10:00:00 reason=file_conflict｜REFUSE: 文件重叠"
    old = "并发已满 8/8｜caller=tick:q-1"
    unknown = "说不清为什么但就是拒了"
    assert mod.classify_refusal(new)[0] == "FILE_CONFLICT"
    assert mod.classify_refusal(old)[0] == "CONCURRENCY_FULL"
    assert mod.classify_refusal(old)[1] is None
    assert mod.classify_refusal(new)[1] == 6
    assert mod.classify_refusal(unknown)[0] == "UNKNOWN"


def test_consecutive_refusals_collapse_into_one_episode():
    """10:00 与 10:05 连拒、10:20 拿到活：只算 1 段，gap=首拒→成功，tail=末拒→成功。"""
    rows = [
        refuse("2026-12-07T10:00:00", "tick:q-001", "q-100"),
        refuse("2026-12-07T10:05:00", "tick:q-001", "q-100"),
        success("2026-12-07T10:20:00", "tick:q-001", "q-101"),
    ]
    eps = episodes_of(rows)
    assert len(eps) == 1
    ep = eps[0]
    assert ep.n_refusals == 2
    assert ep.closed
    assert ep.gap_min == 20.0          # 首拒 10:00 → 10:20
    assert ep.tail_gap_min == 15.0     # 末拒 10:05 → 10:20
    assert ep.success_target == "q-101"


def test_success_before_refusal_makes_refusal_open_and_censored_by_actor_horizon():
    """成功在拒之前 → 这段拒没有「下一次成功」，按未闭环处理，右端取该 actor 最后一次留痕。"""
    rows = [
        success("2026-12-07T09:00:00", "tick:q-002", "q-200"),
        refuse("2026-12-07T09:40:00", "tick:q-002", "q-201"),
        row("2026-12-07T09:55:00", "tick:q-002", "done", "q-200", "收工"),
        # 另一条路在很晚还有留痕：不该成为 q-2 的右端
        row("2026-12-08T06:00:00", "tick:q-009", "done", "q-900", "别人收工"),
    ]
    eps = episodes_of(rows)
    assert len(eps) == 1
    ep = eps[0]
    assert not ep.closed
    assert ep.actor == "q-002"
    assert ep.gap_min == 15.0   # 09:40 → 09:55（该路末次留痕），不是 → 次日 06:00
    assert ep.success_ts is None


def test_open_episodes_excluded_from_percentiles():
    """未闭环不能进 p50/p90：否则一个「拒完就退场」的样本会把 p90 拉到整夜。"""
    rows = [
        refuse("2026-12-07T10:00:00", "tick:q-003"),
        success("2026-12-07T10:02:00", "tick:q-003"),
        refuse("2026-12-07T11:00:00", "tick:q-004"),
        row("2026-12-07T11:00:30", "tick:q-004", "done", "q-400", "退场"),
        row("2026-12-08T08:00:00", "tick:q-008", "decision", "", "别处留痕"),
    ]
    summary = mod.summarize(episodes_of(rows))
    assert summary["episodes_closed"] == 1
    assert summary["episodes_open"] == 1
    assert summary["p50_gap_min"] == 2.0
    assert summary["p90_gap_min"] == 2.0
    assert summary["max_gap_min"] == 2.0


def test_percentile_nearest_rank_not_interpolated():
    """最近秩法：n=10 时 p90 取第 9 个（不是插值成 9.1），小样本不被美化。"""
    vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
    assert mod.percentile(vals, 0.5) == 5.0
    assert mod.percentile(vals, 0.9) == 9.0
    assert mod.percentile([7.0], 0.9) == 7.0
    assert mod.percentile([], 0.5) != mod.percentile([], 0.5)  # nan


def test_fallback_counts_as_success_but_rc_nonzero_does_not():
    """回落认领也算拿到活（否则 q-641 那类会被误判成未闭环）；rc≠0 的 fallback 不算。"""
    ok_row = row("2026-12-07T17:12:16", "tick:q-641", "fallback", "q-642",
                 "EVT=fallback by=tick:q-641 id=q-642 rc=0 at=2026-12-07T17:12:16 reason=primary=q-641 rc=6")
    bad_row = row("2026-12-07T17:30:00", "tick:q-641", "fallback", "q-643",
                  "EVT=fallback by=tick:q-641 id=q-643 rc=5 at=2026-12-07T17:30:00")
    assert mod.is_claim_success(ok_row) == (True, "fallback")
    assert mod.is_claim_success(bad_row) == (False, "")

    rows = [refuse("2026-12-07T17:04:25", "tick:q-641", "q-641"), ok_row]
    eps = episodes_of(rows)
    assert len(eps) == 1 and eps[0].closed and eps[0].success_kind == "fallback"


def test_old_format_claim_is_still_a_success():
    """12-08 之前的老格式 `标题…（by tick:q-N）` 必须认成成功，不能因为没 EVT 前缀漏掉。"""
    old = row("2026-12-07T02:02:52", "tick:q-169", "claim", "q-176",
              "决策留痕的并发与时钟：decisions_log 追加工具（by tick:q-169）")
    assert mod.is_claim_success(old) == (True, "claim")
    evt_other = row("2026-12-07T02:02:52", "tick:q-169", "claim", "q-176", "EVT=done by=x id=y rc=0")
    assert mod.is_claim_success(evt_other)[0] is False
    assert mod.is_claim_success(row("2026-12-07T02:02:52", "tick:q-001", "claim_refused", "q-1"))[0] is False


def test_long_list_only_contains_closed_over_threshold():
    rows = [
        refuse("2026-12-07T10:00:00", "tick:q-005"),
        success("2026-12-07T10:45:00", "tick:q-005"),
        refuse("2026-12-07T11:00:00", "tick:q-006"),
        success("2026-12-07T11:10:00", "tick:q-006"),
        refuse("2026-12-07T12:00:00", "tick:q-007"),   # 未闭环，即使时长很长也不能进超长名单
        row("2026-12-07T13:30:00", "tick:q-007", "done", "q-700", "退场"),
    ]
    summary = mod.summarize(episodes_of(rows), long_min=30.0)
    long_actors = [e.actor for e in summary["long_episodes"]]
    assert long_actors == ["q-005"]
    assert summary["long_count"] == 1


def test_analyze_is_read_only(tmp_path: Path):
    """只读：analyze 不写任何文件（报告要显式 --md 才写），也不碰 queue.json。"""
    journal = tmp_path / "journal.jsonl"
    journal.write_text("\n".join([
        json.dumps(refuse("2026-12-07T10:00:00", "tick:q-001")),
        json.dumps(success("2026-12-07T10:30:00", "tick:q-001")),
        '{"ts": "2026-12-07T10:31:00", "actor": "tick:q-001", "act',
    ]), encoding="utf-8")
    before = {p.name: p.stat().st_mtime for p in tmp_path.iterdir()}
    summary = mod.analyze(journal)
    after = {p.name: p.stat().st_mtime for p in tmp_path.iterdir()}
    assert before == after
    assert summary["bad_lines"] == 1
    assert summary["episodes_closed"] == 1
    assert summary["p50_gap_min"] == 30.0
    # CLI 的 --no-write 也不写
    assert mod.main(["--journal", str(journal), "--no-write"]) == 0
    assert {p.name: p.stat().st_mtime for p in tmp_path.iterdir()} == before


def test_main_json_is_serializable(tmp_path: Path, capsys):
    """--json 的输出必须能 json.loads（Episode/datetime 不能裸着漏进去）。"""
    journal = tmp_path / "j.jsonl"
    journal.write_text("\n".join([
        json.dumps(refuse("2026-12-07T10:00:00", "tick:q-001")),
        json.dumps(success("2026-12-07T10:20:00", "tick:q-001")),
    ]), encoding="utf-8")
    assert mod.main(["--journal", str(journal), "--json", "--no-write"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["episodes_closed"] == 1
    assert payload["episodes"][0]["actor"] == "q-001"
    assert payload["episodes"][0]["gap_min"] == 20.0
