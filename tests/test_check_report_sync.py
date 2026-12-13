"""ops/check_report_sync.py 的契约测试（q-315 / q-378）。

这份巡检最容易两个方向出错：把「md 比 json 晚」当成漂移（正常流程），
以及把旧口径报告的新键缺失判成 FAIL（一开闸就 41 份全红）。两个方向各钉一条。
q-378 又加一条：md-only 历史缺键靠基线豁免，但基线是**名单**不是规则，
新报告写漏口径仍必须 WARN；基线坏掉时 fail-open（多报），不得静默放行。
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("check_report_sync", ROOT / "ops" / "check_report_sync.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pair(tmp_path: Path, run_at: str, md_offset_min: float, payload: dict) -> tuple[Path, Path]:
    jp = tmp_path / "x.json"
    mp = tmp_path / "x.md"
    jp.write_text(json.dumps({"meta": {"run_at": run_at}, **payload}, ensure_ascii=False), encoding="utf-8")
    mp.write_text("# 报告\n\n净超额 +3.27%，换手 33.42。\n", encoding="utf-8")
    # 把 md 的 mtime 掰到 run_at + offset
    stamp = time.mktime(time.strptime(run_at[:19], "%Y-%m-%dT%H:%M:%S")) + md_offset_min * 60
    os.utime(mp, (stamp, stamp))
    return jp, mp


def test_md_newer_than_json_is_not_a_failure(tmp_path):
    mod = _load()
    jp, mp = _pair(tmp_path, "2026-12-07T08:00:00+08:00", +120, {"alpha": 3.27})
    res = mod.check_pair(jp, mp, drift_min=30, cost_since="2026-12-07T07:00")
    assert res["level"] != "FAIL"
    assert all(i["kind"] != "md_stale" for i in res["issues"])


def test_md_older_than_json_is_a_failure(tmp_path):
    mod = _load()
    jp, mp = _pair(tmp_path, "2026-12-07T08:00:00+08:00", -120, {"alpha": 3.27})
    res = mod.check_pair(jp, mp, drift_min=30, cost_since="2026-12-07T07:00")
    assert res["level"] == "FAIL"
    assert any(i["kind"] == "md_stale" for i in res["issues"])


def test_cost_units_only_fail_on_new_convention(tmp_path):
    mod = _load()
    jp, mp = _pair(tmp_path, "2026-12-06T15:34:17+08:00", +5, {"cost": {"legacy_bp": 27.2}})
    old = mod.check_pair(jp, mp, drift_min=30, cost_since="2026-12-07T07:00")
    assert old["level"] in ("INFO", "WARN")          # 旧口径：登记，不 FAIL（json mtime 回填痕迹算 WARN）
    assert any(i["kind"] == "cost_units_incomplete" and i["level"] == "INFO" for i in old["issues"])
    jp, mp = _pair(tmp_path, "2026-12-07T08:00:00+08:00", +5, {"cost": {"legacy_bp": 27.2}})
    new = mod.check_pair(jp, mp, drift_min=30, cost_since="2026-12-07T07:00")
    assert new["level"] == "FAIL"                    # 新口径缺 13.615：真漂移


def test_scan_exit_codes(tmp_path):
    mod = _load()
    assert mod.main(["--dir", str(tmp_path / "missing"), "--json"]) == 2
    jp, mp = _pair(tmp_path, "2026-12-07T08:00:00+08:00", +5, {"cost": {"current_bp": 13.615, "legacy_bp": 27.2}})
    assert mod.main(["--dir", str(tmp_path), "--json"]) in (0, 1)


# ------------------------------------- md-only 成本报告守卫（q-370）
# 只有 md、没有同名 json 的报告以前完全绕过巡检：成本口径缺一档也没人发现。
# 判据只看内容（两档写全或显式 legacy_cost_note），不看 mtime——git checkout 会重写
# mtime，按时间分新旧会在重拉之后整批翻成 WARN，噪声当信号。


def test_md_only_cost_warns_when_legacy_bp_missing(tmp_path):
    mod = _load()
    md = tmp_path / "cost_note.md"
    md.write_text("# 成本\n\n按 13.615bp 口径重算，净超额 +3.27%。\n", encoding="utf-8")
    rec = mod.check_md_only(md)
    assert rec is not None and rec["level"] == "WARN"
    assert rec["issues"][0]["kind"] == "md_only_cost"
    assert "27.2" in rec["issues"][0]["detail"]


def test_md_only_cost_ok_when_both_keys_or_legacy_note(tmp_path):
    mod = _load()
    both = tmp_path / "a.md"
    both.write_text("# 成本\n\n13.615bp 与旧乘子 27.2 一并列出，滑点按开盘价。\n", encoding="utf-8")
    assert mod.check_md_only(both)["level"] == "OK", "两档写全就合规"
    noted = tmp_path / "b.md"
    noted.write_text("# 旧报告\n\n成本按旧乘子，legacy_cost_note：本表早于新口径。\n", encoding="utf-8")
    assert mod.check_md_only(noted)["level"] == "OK", "显式 legacy_cost_note 也算合规"


def test_md_only_cost_ignores_reports_without_cost_words(tmp_path):
    mod = _load()
    md = tmp_path / "plain.md"
    md.write_text("# 因子衰减\n\nIC 0.03，t=1.2。\n", encoding="utf-8")
    assert mod.check_md_only(md) is None


def test_md_only_cost_judgement_ignores_mtime(tmp_path):
    """旧 mtime 不豁免：判据只看内容，重拉仓库不会整批翻成 WARN、也不会整批洗白。"""
    mod = _load()
    md = tmp_path / "old.md"
    md.write_text("# 成本\n\n净超额 +3.27%。\n", encoding="utf-8")
    stamp = time.mktime(time.strptime("2026-12-01T09:00:00", "%Y-%m-%dT%H:%M:%S"))
    os.utime(md, (stamp, stamp))
    rec = mod.check_md_only(md)
    assert rec["level"] == "WARN"
    assert "无同名 json" in rec["issues"][0]["detail"]


def test_scan_counts_md_only_cost_and_keeps_pairs(tmp_path):
    mod = _load()
    jp, mp = _pair(tmp_path, "2026-12-07T08:00:00+08:00", +5,
                   {"cost": {"current_bp": 13.615, "legacy_bp": 27.2}})
    (tmp_path / "mdonly.md").write_text("# 成本\n\n13.615bp。\n", encoding="utf-8")
    (tmp_path / "mdok.md").write_text("# 成本\n\n13.615bp 与 27.2 都在。\n", encoding="utf-8")
    res = mod.scan(tmp_path, cost_since="2026-12-07T07:00")
    assert res["summary"]["pairs"] == 1, "成对巡检的结论不变"
    assert res["summary"]["md_only_cost"] == 2
    assert res["summary"]["md_only_cost_ok"] == 1
    assert res["summary"]["md_only_cost_warn"] == 1
    assert [p["md"] for p in res["md_only"]] == ["mdok.md", "mdonly.md"]
    text = mod.render(res)
    assert "md-only 成本报告缺键" in text and "mdonly.md" in text
    assert "mdok.md" not in text, "合规的不列进缺键表"


# ---------------------------------------------------------------- md-only 基线（q-378）
# 49 份历史 md-only 报告缺口径键，天天 WARN 等于没有警报。基线只豁免**登记过名字**的那几份，
# 新缺键照样 WARN——所以这里钉两件事：登记过的变 EXEMPT、没登记断面依旧 WARN；基线坏掉时
# 宁可多报（fail-open），不许静默放行。

def test_baseline_exempts_registered_md_and_keeps_new_warn(tmp_path):
    mod = _load()
    (tmp_path / "old.md").write_text("# 成本\n\n按 13.615bp 口径重算。\n", encoding="utf-8")
    (tmp_path / "new.md").write_text("# 成本\n\n滑点按 16bp 假设。\n", encoding="utf-8")
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"exempt": ["old.md", "gone.md"]}, ensure_ascii=False), encoding="utf-8")
    exempt, note = mod.load_baseline(base)
    assert exempt == {"old.md", "gone.md"} and note == ""
    res = mod.scan(tmp_path, baseline=exempt)
    s = res["summary"]
    assert s["md_only_cost_exempt"] == 1 and s["md_only_cost_warn"] == 1
    assert s["baseline_size"] == 2 and s["baseline_stale"] == 1, "登记了但没命中的条目要显式报"
    assert [p["md"] for p in res["md_only"] if p["level"] == "EXEMPT"] == ["old.md"]
    text = mod.render(res)
    assert "历史豁免 1" in text and "新增 WARN 1" in text
    assert "old.md" not in text, "豁免的只计数，不列进缺键表"


def test_write_baseline_roundtrip_exempts_exactly_what_it_saw(tmp_path):
    mod = _load()
    (tmp_path / "a.md").write_text("# 成本\n\n13.615bp。\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# 成本\n\n13.615bp 与 27.2 都写全。\n", encoding="utf-8")
    raw = mod.scan(tmp_path, baseline=set())
    assert raw["summary"]["md_only_cost_warn"] == 1
    out = mod.write_baseline([p["md"] for p in raw["md_only"] if p["level"] == "WARN"],
                             tmp_path / "base.json", now="2026-12-07T09:00:00+08:00")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["exempt"] == ["a.md"] and payload["count"] == 1
    exempt, note = mod.load_baseline(out)
    assert exempt == {"a.md"} and note == ""
    after = mod.scan(tmp_path, baseline=exempt)
    assert after["summary"]["md_only_cost_warn"] == 0
    assert after["summary"]["md_only_cost_exempt"] == 1


def test_broken_or_missing_baseline_fails_open_to_warn(tmp_path):
    mod = _load()
    (tmp_path / "a.md").write_text("# 成本\n\n13.615bp。\n", encoding="utf-8")
    bad = tmp_path / "base.json"
    bad.write_text("{not json", encoding="utf-8")
    exempt, note = mod.load_baseline(bad)
    assert exempt == set() and "解析失败" in note
    res = mod.scan(tmp_path, baseline=exempt)
    assert res["summary"]["md_only_cost_warn"] == 1, "基线坏了不许静默洗白"
    exempt2, note2 = mod.load_baseline(tmp_path / "nope.json")
    assert exempt2 == set() and "不存在" in note2


def test_a_new_md_appearing_later_is_not_covered_by_an_earlier_baseline(tmp_path):
    """基线是名单不是规则：新报告名字不在名单里，就必须继续 WARN。"""
    mod = _load()
    base = tmp_path / "base.json"
    mod.write_baseline(["historical.md"], base)
    (tmp_path / "brand_new.md").write_text("# 成本\n\n只写了 27.2，漏了新口径。\n", encoding="utf-8")
    res = mod.scan(tmp_path, baseline=mod.load_baseline(base)[0])
    assert res["summary"]["md_only_cost_warn"] == 1
    assert res["md_only"][0]["md"] == "brand_new.md"


def test_cli_json_path_reads_baseline_and_keeps_rc_zero(tmp_path, capsys):
    mod = _load()
    (tmp_path / "old.md").write_text("# 成本\n\n13.615bp。\n", encoding="utf-8")
    base = tmp_path / "base.json"
    mod.write_baseline(["old.md"], base)
    rc = mod.main(["--dir", str(tmp_path), "--baseline", str(base), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["summary"]["md_only_cost_exempt"] == 1
    assert out["summary"]["md_only_cost_warn"] == 0
