"""tests/test_check_forward.py — forward 断更检测的判据（q-094）

三条容易搞错的地方各钉一条：周末不算断更、补录不算新观测、断更阈值 2 天。
CLI 走一遍临时台账 + 临时交易日历，避免碰真实 data/。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_check_forward_under_test", ROOT / "ops" / "check_forward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cf = _load()

# 2026-11-30 是周一：周一..周五 5 个交易日
CAL = [date(2026, 11, 30), date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4)]


def _rec(d: str, backfill: int = 0, rtype: str = "daily_forecast_snapshot") -> dict:
    rec = {"record_type": rtype, "trade_date": d, "predicted_at": f"{d}T21:00:00+08:00"}
    if backfill:
        rec["backfill"] = backfill
    return rec


def test_snapshot_dates_excludes_backfill_and_other_types():
    recs = [_rec("2026-12-01"), _rec("2026-12-02", backfill=1), _rec("2026-12-03", rtype="other")]
    assert cf.snapshot_dates(recs) == [date(2026, 12, 1)]


def test_weekend_is_not_stale():
    """周五有快照、周日判定：交易日口径下断更 0 天，不能因为过了周末就报警。"""
    assert cf.trading_as_of(date(2026, 12, 6), CAL) == date(2026, 12, 4)
    assert cf.missing_days(date(2026, 12, 4), date(2026, 12, 4), CAL) == []
    rc, msg = cf.judge([], date(2026, 12, 4))
    assert rc == 0 and "OK" in msg


def test_two_day_gap_is_tolerated():
    """缺周一周二 = 2 个交易日，不报警（阈值 >2 才报）。"""
    missing = cf.missing_days(date(2026, 11, 27), date(2026, 12, 1), CAL)
    assert missing == [date(2026, 11, 30), date(2026, 12, 1)]
    assert cf.judge(missing, date(2026, 11, 27))[0] == 0


def test_three_day_gap_alerts_with_dates():
    missing = cf.missing_days(date(2026, 11, 27), date(2026, 12, 2), CAL)
    rc, msg = cf.judge(missing, date(2026, 11, 27))
    assert rc == 1 and "断更 3 个交易日" in msg and "2026-11-30" in msg


def test_no_snapshot_is_unknown_not_healthy():
    rc, msg = cf.judge([], None)
    assert rc == 2 and "没有任何" in msg


def test_as_of_beyond_calendar_falls_back_to_last_trading_day(tmp_path):
    """台账只到日历最后一天时，as_of 落在日历之外不该算断更。"""
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    loaded = cf.load_calendar(cal)
    assert loaded == CAL
    assert cf.trading_as_of(date(2027, 1, 1), loaded) == CAL[-1]


def test_cli_exit_codes_on_tmp_files(tmp_path, capsys):
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_rec("2026-11-30")]}), encoding="utf-8")

    rc_ok = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-01"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0 and "断更 1 个交易日" in out_ok

    rc_bad = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-04"])
    out_bad = capsys.readouterr().out
    assert rc_bad == 1 and "缺的交易日" in out_bad and "2026-12-03" in out_bad

    rc_empty = cf.main(["--ledger", str(tmp_path / "nope.json"), "--calendar", str(cal)])
    assert rc_empty == 2


# --------------------------------------------- 当日快照验收（q-142）
# 断更只看「有没有」：12-07 22:30 的首份快照写成空壳也照样 PASS。这里钉的是第二层。


def _pick(i: int, **over) -> dict:
    pick = {"rank": i, "code": f"{i:06d}", "composite_score": 8.0 + i / 10}
    pick.update(over)
    return pick


def _full_rec(d: str, n: int = 30, **over) -> dict:
    """合格快照样本：q-578 起合格还要求归档自报 point_in_time_complete=True。"""
    rec = {
        "record_type": "daily_forecast_snapshot",
        "trade_date": d,
        "predicted_at": f"{d}T21:00:00+08:00",
        "backfill": 0,
        "predictions_status": "ok",
        "input_summary": {"point_in_time_complete": True, "signal_date": d,
                          "valid_candidates": n},
        "predictions": {"consensus": [_pick(i + 1) for i in range(n)]},
    }
    rec.update(over)
    return rec


def test_verify_pass_when_fields_complete():
    """30 票、date/code/score/rank 齐全、backfill=0 → PASS。"""
    from datetime import date as _d

    rc, msg, issues = cf.verify_snapshot([_full_rec("2026-12-04")], _d(2026, 12, 4))
    assert (rc, issues) == (0, [])
    assert "PASS" in msg and "30" in msg


def test_verify_does_not_hardcode_30_by_default():
    """台账的 consensus 是共识票（12-04 真实只有 1 票）：不显式 --expect 时不许钉 30。"""
    from datetime import date as _d

    rc, msg, issues = cf.verify_snapshot([_full_rec("2026-12-04", n=1)], _d(2026, 12, 4))
    assert rc == 0 and not issues, f"1 票是真实口径，不该被判 FAIL：{msg}"


def test_verify_fails_on_short_list_when_expect_given():
    """显式钉 30 时才按 30 判；条数不符要 FAIL 并把实际条数写出来。"""
    from datetime import date as _d

    rc, msg, issues = cf.verify_snapshot([_full_rec("2026-12-04", n=29)], _d(2026, 12, 4), expect=30)
    assert rc == 1 and "FAIL" in msg
    assert any("29" in i and "30" in i for i in issues)


def test_verify_fails_when_consensus_count_disagrees():
    """列表长度与 consensus_count 对不上 = 快照自身不自洽。"""
    from datetime import date as _d

    rec = _full_rec("2026-12-04", n=30)
    rec["predictions"]["consensus_count"] = 28
    rc, _, issues = cf.verify_snapshot([rec], _d(2026, 12, 4))
    assert rc == 1 and any("consensus_count=28" in i for i in issues)


def test_verify_fails_on_empty_list():
    from datetime import date as _d

    rc, _, issues = cf.verify_snapshot([_full_rec("2026-12-04", n=0)], _d(2026, 12, 4))
    assert rc == 1 and any("为空" in i for i in issues)


def test_verify_fails_on_missing_field_with_index():
    """缺 score / 缺 code 要指到第几票缺哪个字段。"""
    from datetime import date as _d

    picks = [_pick(i + 1) for i in range(30)]
    picks[3]["composite_score"] = None
    picks[7]["code"] = ""
    rec = _full_rec("2026-12-04", predictions={"consensus": picks})
    rc, msg, issues = cf.verify_snapshot([rec], _d(2026, 12, 4))
    assert rc == 1
    assert any("第4票" in i and "score" in i for i in issues)
    assert any("第8票" in i and "code" in i for i in issues)


def test_verify_rejects_pick_date_mismatch():
    """票自带 date 时必须是记录那一天，写错日子也算 FAIL。"""
    from datetime import date as _d

    picks = [_pick(i + 1) for i in range(30)]
    picks[0]["date"] = "2026-12-03"
    rc, _, issues = cf.verify_snapshot([_full_rec("2026-12-04", predictions={"consensus": picks})],
                                       _d(2026, 12, 4))
    assert rc == 1 and any("date" in i and "2026-12-03" in i for i in issues)


def test_verify_ignores_backfill_only_day():
    """当日只有补录（backfill=1）→ 不算当日观测，FAIL。"""
    from datetime import date as _d

    rc, msg, issues = cf.verify_snapshot([_full_rec("2026-12-04", backfill=1)], _d(2026, 12, 4))
    assert rc == 1 and "没有非补录" in msg
    assert issues


def test_verify_bad_expect_is_unknown():
    from datetime import date as _d

    rc, msg, _ = cf.verify_snapshot([_full_rec("2026-12-04")], _d(2026, 12, 4), expect=0)
    assert rc == 2 and "BAD_ARG" in msg


def test_cli_verify_is_opt_in_and_reports_issues(tmp_path, capsys):
    """--verify 才加判；不加时老口径不变（当日无快照也只按断更判）。"""
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_full_rec("2026-12-01", n=29)]}),
                      encoding="utf-8")

    plain = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-01"])
    assert plain == 0, "不加 --verify 时行为必须与 q-094 一致"

    verified = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-01",
                        "--verify", "--expect", "30"])
    out = capsys.readouterr().out
    assert verified == 1 and "FAIL" in out
    assert "条数 29 ≠ 30" in out

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")
    ok = cf.main(["--ledger", str(empty), "--calendar", str(cal),
                  "--as-of", "2026-12-01", "--verify"])
    assert ok == 1, "当日没有快照时 --verify 必须 FAIL，不能靠断更判定放过"
    assert "没有非补录" in capsys.readouterr().out

    ledger.write_text(json.dumps({"version": 1, "records": [_full_rec("2026-12-01")]}), encoding="utf-8")
    passed = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-01",
                      "--verify"])
    assert passed == 0 and "PASS" in capsys.readouterr().out


# --------------------------------------------- 真实前瞻口径统一（q-358）
# 只挡 `backfill` 标记会被标签骗过去：12-04 那条 backfill=0、predicted_at=12-05T21:53 的记录
# 是隔天补跑，旧口径却把它当成"最近快照"判 OK，与 check_ledger / forward_e2e_audit 相反。
# 这里把口径钉到 `pipeline.forward_ledger.forward_eligible`，并钉住两边结论一致。


def _mislabelled_rec(d: str = "2026-12-04", n: int = 1, **over) -> dict:
    """真实台账里那条 12-04 的错标行：backfill=0，但 predicted_at 是次日 21:53。"""
    rec = _full_rec(d, n=n, predicted_at="2026-12-05T21:53:20+08:00")
    rec.update(over)
    return rec


def test_snapshot_dates_excludes_mislabelled_backfill_zero():
    """backfill=0 但 predicted_at 晚于 trade_date：隔天补跑，不算新观测。"""
    assert cf.snapshot_dates([_mislabelled_rec()]) == []
    assert cf.snapshot_dates([_rec("2026-12-03"), _mislabelled_rec()]) == [date(2026, 12, 3)]


def test_verify_fails_on_mislabelled_snapshot():
    """当日有行、backfill 还写着 0，但时间戳说明是补跑 → FAIL，并指出哪条哪个时间戳。"""
    rc, msg, issues = cf.verify_snapshot([_mislabelled_rec()], date(2026, 12, 4))
    assert rc == 1 and "FAIL" in msg and "前瞻条件" in msg
    assert issues, "FAIL 必须带出原因，不能只给一句结论"
    assert "predicted_at=2026-12-05T21:53:20+08:00" in issues[0]
    assert "trade_date=2026-12-04" in issues[0]


def test_verify_fails_when_archive_was_generated_next_day():
    """predicted_at 是当日，但引用的归档是次日生成的 → 同样是事后补跑。"""
    rec = _full_rec("2026-12-04", data_cutoff={"archive_generated_at": "2026-12-05T09:10:00+08:00"})
    rc, _, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1
    assert any("archive_generated_at=2026-12-05" in i for i in issues)


def test_verify_prefers_valid_row_when_same_day_has_both():
    """同日一条错标 + 一条有效（22:30 那一条）：取有效那条验收，不能因为先见到错标的就 FAIL。"""
    rc, msg, issues = cf.verify_snapshot([_mislabelled_rec(), _full_rec("2026-12-04")],
                                         date(2026, 12, 4))
    assert (rc, issues) == (0, []) and "PASS" in msg


def test_check_ledger_and_check_forward_agree_on_same_record():
    """同一条记录两个检查器必须同一结论：口径只许有一个来源（forward_eligible）。"""
    spec = importlib.util.spec_from_file_location("ops_check_ledger_under_test",
                                                 ROOT / "ops" / "check_ledger.py")
    ledger = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ledger)

    cases = [
        (_full_rec("2026-12-04"), True),                                   # 当日 22:30 落盘
        (_mislabelled_rec(), False),                                       # backfill 写 0 的补跑
        (_full_rec("2026-12-04", backfill=1), False),                      # 标了补录
        (_full_rec("2026-12-04", predicted_at=""), False),                  # 时间戳缺失
    ]
    for rec, expected in cases:
        assert ledger.is_forward(rec) is expected, f"check_ledger 判错：{rec}"
        assert cf.is_real_forward(rec) is expected, f"check_forward 判错：{rec}"

    good = _full_rec("2026-12-04")
    assert cf.snapshot_dates([good, _mislabelled_rec()]) == [date(2026, 12, 4)]
    assert cf.verify_snapshot([_mislabelled_rec()], date(2026, 12, 4))[0] == 1


def test_cli_mislabelled_snapshot_is_unknown_not_ok(tmp_path, capsys):
    """真实台账现状：唯一那条快照就是错标的。断更不能判 OK，--verify 必须 FAIL。"""
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_mislabelled_rec()]}), encoding="utf-8")

    plain = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-04"])
    out = capsys.readouterr().out
    assert plain == 2, "拿错标行当最近快照判 OK 就是误报健康"
    assert "没有任何真实前瞻快照" in out
    assert "错标 1 条" in out, "错标条数要打出来，否则复核只看到「无法判定」不知道原因"

    verified = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-04",
                        "--verify"])
    out = capsys.readouterr().out
    assert verified == 1 and "不满足前瞻条件" in out and "predicted_at=2026-12-05" in out


# --------------------------------------------- point_in_time_complete 判据（q-578）
# 断更只看「有没有」，字段验收看「齐不齐」，两样都拦不住「归档自报输入不完整」。
# pit=False 说明选股时数据缺/日期用错：这种快照字段再齐也只是个壳，不算合格前瞻。
# 口径与写侧 `pipeline.forward_ledger.resolve_archive_contract` 一致：只有 bool True 认证。


def test_pit_true_passes_without_pit_issue():
    rc, msg, issues = cf.verify_snapshot([_full_rec("2026-12-04")], date(2026, 12, 4))
    assert (rc, issues) == (0, []) and "PASS" in msg


def test_pit_false_blocks_snapshot_and_shows_actual_value():
    rec = _full_rec("2026-12-04")
    rec["input_summary"]["point_in_time_complete"] = False
    rc, msg, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1 and "FAIL" in msg
    assert any("point_in_time_complete=False" in i for i in issues)


def test_pit_missing_is_blocked_and_reports_none():
    """缺失与写侧 absent_default_false 同口径：拦，并写明实测 None（不是静默放过）。"""
    rec = _full_rec("2026-12-04", input_summary={"valid_candidates": 30})
    rc, _, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1 and any("point_in_time_complete=None" in i for i in issues)


def test_pit_non_bool_string_is_blocked():
    """归档写 "true" 字符串不算 True：只有 bool True 才认证，别被字面骗过去。"""
    rec = _full_rec("2026-12-04", input_summary={"point_in_time_complete": "true"})
    rc, _, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1 and any("point_in_time_complete='true'" in i for i in issues)


def test_pit_false_reports_source_and_contract_problem():
    """写侧既然记了来源和 problems，验收就把它们带出来，省得复核去翻归档。"""
    rec = _full_rec("2026-12-04", input_summary={
        "point_in_time_complete": False,
        "contract": {"point_in_time_complete_source": "absent_default_false",
                     "problems": ["point_in_time_complete_missing_or_non_bool=None"]}})
    rc, _, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1 and "absent_default_false" in issues[0]
    assert "point_in_time_complete_missing_or_non_bool=None" in issues[0]


def test_pit_false_does_not_swallow_existing_issues():
    """新判据不许顶掉既有 date/code/score/rank 判据：同一快照两条问题都要露出来。"""
    picks = [_pick(i + 1) for i in range(30)]
    picks[2]["composite_score"] = None
    rec = _full_rec("2026-12-04", input_summary={"point_in_time_complete": False},
                    predictions={"consensus": picks})
    rc, _, issues = cf.verify_snapshot([rec], date(2026, 12, 4))
    assert rc == 1
    assert any("score" in i for i in issues)
    assert any("point_in_time_complete=False" in i for i in issues)


def test_pit_true_row_wins_when_shell_written_later():
    """同日两条真前瞻：后写的 pit=False 壳子不该把先写的合格记录顶掉（同 q-358 的取行口径）。"""
    good = _full_rec("2026-12-04")
    shell = _full_rec("2026-12-04", predicted_at="2026-12-04T22:40:00+08:00",
                      input_summary={"point_in_time_complete": False})
    rc, msg, issues = cf.verify_snapshot([good, shell], date(2026, 12, 4))
    assert (rc, issues) == (0, []) and "PASS" in msg


def test_verify_item_marks_pit_false_as_fail(tmp_path):
    """--chain 走的 verify_item 也必须是 FAIL，不能只有直连 verify_snapshot 拦得住。"""
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    rec = _full_rec("2026-12-01")
    rec["input_summary"]["point_in_time_complete"] = False
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [rec]}), encoding="utf-8")

    item = cf.verify_item(ledger, cal, date(2026, 12, 1))
    assert item["status"] == "FAIL" and "point_in_time_complete=False" in item["detail"]


def test_cli_verify_pit_false_is_fail_but_plain_unchanged(tmp_path, capsys):
    """断更判据不看 pit：不加 --verify 时行为与 q-094 完全一致；加了才 FAIL。"""
    cal = tmp_path / "cal.csv"
    cal.write_text("date,close\n" + "\n".join(f"{d.isoformat()},1" for d in CAL), encoding="utf-8")
    rec = _full_rec("2026-12-01")
    rec["input_summary"]["point_in_time_complete"] = False
    ledger = tmp_path / "snaps.json"
    ledger.write_text(json.dumps({"version": 1, "records": [rec]}), encoding="utf-8")

    plain = cf.main(["--ledger", str(ledger), "--calendar", str(cal), "--as-of", "2026-12-01"])
    assert plain == 0, "断更口径不含 pit，改动不许外溢到不带 --verify 的路径"

    verified = cf.main(["--ledger", str(ledger), "--calendar", str(cal),
                        "--as-of", "2026-12-01", "--verify"])
    out = capsys.readouterr().out
    assert verified == 1 and "point_in_time_complete=False" in out
