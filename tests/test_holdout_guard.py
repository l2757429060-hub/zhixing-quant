"""tests/test_holdout_guard.py — 揭封前完整性闸门（q-095）

覆盖 accept 的三条主路径 + 退出码：
    篡改    产物被改 → 哈希/字节数不一致 → 1
    越界    面板数据跑出密封区间 / 区间与训练窗口重叠 / 声明区间不一致 → 1
    提前读  揭封日未到或未登记 revealed → 2（且不解析结果内容）
另加：只读性（跑完 check / read 后 holdout 目录逐字节不变）、训练窗口登记与代码常量一致。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


guard = _load("holdout_guard_under_test", "ops/holdout_guard.py")

PANEL_HEADER = "date,code,open,high,low,close,volume,amount,turnover,market_cap"
# 覆盖度判据（q-238）要求全区间每日截面中位数 ≥300、每月首个交易日 ≥20：
# 所以「干净基线」的夹具必须是 300 只的真实规模，不能再拿 2 只票糊过去。
HEALTHY_CODES = tuple(f"{i:06d}" for i in range(1, 301))


def _row(d: str, code: str) -> str:
    return f"{d},{code},10.0,10.2,9.8,10.0,1000000,10000000.0,1.2,5000000000.0"


def build(tmp_path: Path, **over) -> dict:
    """在 tmp_path 下造一套最小 holdout 目录（panel + sealed + manifest）。"""
    cfg = {
        "start": "2020-01-01", "end": "2020-12-31",
        "dates": ("2020-01-02", "2020-06-01", "2020-12-31"),
        "codes": HEALTHY_CODES, "thin": {},
        "meta_rows": None, "meta_stocks": None, "declared": None,
        "revealed": False, "verdict": "fail", "death": "测试死因：覆盖不足",
        "payload_fp": None, "add_orphan": False, "tamper_result": False,
        "archived": False,
    }
    cfg.update(over)

    panel_dir = tmp_path / "data" / "holdout" / "panel"
    sealed_dir = tmp_path / "data" / "holdout" / "sealed"
    panel_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    rows = 0
    body: list[str] = [PANEL_HEADER]
    for d in cfg["dates"]:
        day_codes = cfg["codes"][: int(cfg["thin"][d])] if d in cfg["thin"] else cfg["codes"]
        body.extend(_row(d, c) for c in day_codes)
        rows += len(day_codes)
    csv_body = "\n".join(body)
    panel_csv = panel_dir / "panel_2020.csv"
    panel_csv.write_text(csv_body + "\n", encoding="utf-8")
    panel_sha = hashlib.sha256(panel_csv.read_bytes()).hexdigest()

    meta = {
        "start": cfg["start"], "end": cfg["end"], "panel_file": "panel_2020.csv",
        "stocks": cfg["meta_stocks"] if cfg["meta_stocks"] is not None else len(cfg["codes"]),
        "rows": cfg["meta_rows"] if cfg["meta_rows"] is not None else rows,
        "built_at": "2026-12-05T19:48:00+08:00",
    }
    (panel_dir / "interval.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "month": "2026-12", "verdict": cfg["verdict"], "death_cause": cfg["death"],
        "metrics": {"aggregate": {"annual_net": 0.1234, "sharpe_net": 0.9}},
        "meta": {"panel_fingerprint": {"panel_sha256": cfg["payload_fp"] or panel_sha}},
    }
    result_body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    result_path = sealed_dir / "result_2026-12.json"
    result_path.write_bytes(result_body)

    entry = {
        "artifact": "result_2026-12.json", "kind": "result",
        "sha256": hashlib.sha256(result_body).hexdigest(),
        "size_bytes": len(result_body), "sealed_at": "2026-12-05T23:53:30+08:00",
        "note": "测试封存", "source": "test", "revealed": cfg["revealed"],
        "revealed_at": "2026-12-05T23:55:00+08:00" if cfg["revealed"] else None,
    }
    manifest = {
        "version": 1,
        "interval": cfg["declared"] if cfg["declared"] is not None
        else {"start": cfg["start"], "end": cfg["end"]},
        "created_at": "2026-12-05T19:45:37+08:00",
        "updated_at": "2026-12-05T23:53:30+08:00",
        "entries": [entry],
        "archived_entries": [],
    }
    if cfg["archived"]:
        arch_dir = sealed_dir / "archive" / "2026-12-05T202811-0800"
        arch_dir.mkdir(parents=True, exist_ok=True)
        arch_body = b'{"month":"2026-12","verdict":"fail"}'
        (arch_dir / "result_2026-12.json").write_bytes(arch_body)
        manifest["archived_entries"].append({
            "artifact": "result_2026-12.json",
            "sha256": hashlib.sha256(arch_body).hexdigest(),
            "size_bytes": len(arch_body), "sealed_at": "2026-12-05T20:28:11+08:00",
            "archived_at": "2026-12-05T23:53:30+08:00", "reason": "替换占位基线",
            "archived_path": "archive/2026-12-05T202811-0800/result_2026-12.json",
        })
    (sealed_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if cfg["tamper_result"]:
        result_path.write_bytes(result_body + b"\n")
    if cfg["add_orphan"]:
        (sealed_dir / "leftover.json").write_text("{}", encoding="utf-8")

    return {"root": tmp_path, "panel_csv": panel_csv, "result": result_path,
            "manifest": manifest, "entry": entry}


def codes(*paths: Path) -> list[int]:
    return [p.returncode for p in paths]


# ── 干净基线 ────────────────────────────────────────────────────────────


def test_clean_holdout_passes(tmp_path):
    b = build(tmp_path)
    assert guard.main(["check", "--root", str(b["root"])]) == 0
    st = guard.check(b["root"])
    assert st["status"] == "OK" and st["problems"] == []
    assert st["panel"]["rows"] == 900 and st["panel"]["stocks"] == 300
    assert st["panel"]["coverage"]["median"] == 300.0
    assert st["panel"]["coverage"]["thin_months"] == []
    assert st["panel"]["date_min"] == "2020-01-02" and st["panel"]["date_max"] == "2020-12-31"
    assert st["interval"]["start"] == "2020-01-01"


def test_archived_copy_hash_is_verified(tmp_path):
    b = build(tmp_path, archived=True)
    assert guard.main(["check", "--root", str(b["root"])]) == 0
    archived = b["root"] / "data" / "holdout" / "sealed" / "archive"
    (archived / "2026-12-05T202811-0800" / "result_2026-12.json").write_text("{}", encoding="utf-8")
    assert guard.main(["check", "--root", str(b["root"])]) == 1


# ── 篡改 ────────────────────────────────────────────────────────────────


def test_tampered_result_is_blocked(tmp_path):
    b = build(tmp_path, tamper_result=True)
    assert guard.main(["check", "--root", str(b["root"])]) == 1
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    assert any("哈希不一致" in p for p in st["problems"])


def test_size_mismatch_is_blocked(tmp_path):
    b = build(tmp_path)
    manifest = b["manifest"]
    manifest["entries"][0]["size_bytes"] = 1
    (b["root"] / "data" / "holdout" / "sealed" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    assert any("字节数不一致" in p for p in st["problems"])


def test_missing_artifact_is_blocked(tmp_path):
    b = build(tmp_path)
    b["result"].unlink()
    st = guard.check(b["root"])
    assert any("缺失产物" in p for p in st["problems"])


def test_orphan_file_is_blocked(tmp_path):
    b = build(tmp_path, add_orphan=True)
    st = guard.check(b["root"])
    assert any("未登记文件 leftover.json" in p for p in st["problems"])


# ── 越界 ────────────────────────────────────────────────────────────────


def test_panel_dates_outside_interval_is_blocked(tmp_path):
    b = build(tmp_path, dates=("2020-01-02", "2021-01-04"))
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    assert any("越界" in p and "2021-01-04" in p for p in st["problems"])


def test_panel_count_mismatch_is_blocked(tmp_path):
    b = build(tmp_path, meta_rows=99)
    st = guard.check(b["root"])
    assert any("面板 rows 与登记不一致" in p for p in st["problems"])


def test_interval_overlapping_training_is_blocked(tmp_path):
    b = build(tmp_path, start="2023-12-01", end="2024-03-31",
              dates=("2023-12-04", "2024-03-29"))
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    hits = st["overlaps"]
    assert {h["name"] for h in hits} >= {"factor_discovery/train", "factor_discovery/valid"}
    assert all(h["overlap_days"] > 0 for h in hits)


def test_declared_interval_mismatch_is_blocked(tmp_path):
    b = build(tmp_path, declared={"start": "2019-01-01", "end": "2020-12-31"})
    st = guard.check(b["root"])
    assert any("manifest 声明区间" in p for p in st["problems"])


def test_real_interval_has_no_overlap_with_registry():
    # 生产区间（2020）与登记的训练窗口必须无交集：这是 holdout 成立的前提
    start, end = date(2020, 1, 1), date(2020, 12, 31)
    assert guard.interval_overlaps(start, end) == []


def test_training_windows_match_code_constants():
    # 登记表不是手抄的散文：至少 factor_discovery 三段必须与代码常量逐位一致
    from factor_discovery.evaluator import DEFAULT_TEST, DEFAULT_TRAIN, DEFAULT_VAL

    by_name = {w["name"]: (w["start"], w["end"]) for w in guard.TRAINING_WINDOWS}
    assert by_name["factor_discovery/train"] == DEFAULT_TRAIN
    assert by_name["factor_discovery/valid"] == DEFAULT_VAL
    assert by_name["factor_discovery/test"] == DEFAULT_TEST


# ── 提前读 / 揭封闸门 ───────────────────────────────────────────────────


def test_early_read_is_refused(tmp_path, capsys):
    b = build(tmp_path)
    rc = guard.main(["read", "--root", str(b["root"]), "--month", "2027-01",
                     "--today", "2026-12-07"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "未到揭封日" in out and "还剩 25 天" in out
    assert "结论" not in out  # 拒绝时不带任何结果内容


def test_read_requires_revealed_flag(tmp_path, capsys):
    b = build(tmp_path, revealed=False)
    rc = guard.main(["read", "--root", str(b["root"]), "--month", "2026-12",
                     "--today", "2026-12-07"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "未登记揭封" in out and "revealed=false" in out


def test_read_after_reveal_returns_only_verdict(tmp_path, capsys):
    b = build(tmp_path, revealed=True, verdict="fail", death="覆盖不足")
    rc = guard.main(["read", "--root", str(b["root"]), "--month", "2026-12",
                     "--today", "2026-12-07"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "不通过" not in out  # 这里存的是原始 verdict 值，不是中文
    assert "结论：fail" in out and "死因：覆盖不足" in out
    # 细粒度指标不得出现（AUTONOMY §7）
    assert "annual_net" not in out and "0.1234" not in out


def test_read_blocks_when_tampered(tmp_path):
    b = build(tmp_path, revealed=True, tamper_result=True)
    assert guard.main(["read", "--root", str(b["root"]), "--month", "2026-12",
                       "--today", "2026-12-07"]) == 1


def test_read_blocks_on_panel_drift(tmp_path):
    b = build(tmp_path, revealed=True,
              payload_fp="0" * 64)
    rc = guard.main(["read", "--root", str(b["root"]), "--month", "2026-12",
                     "--today", "2026-12-07"])
    assert rc == 1
    st = guard.read_result(b["root"], month="2026-12", today=date(2026, 12, 7))
    assert "面板漂移" in st["reason"]


def test_invalid_month_is_blocked(tmp_path):
    b = build(tmp_path)
    assert guard.main(["read", "--root", str(b["root"]), "--month", "2027-13",
                       "--today", "2026-12-07"]) == 1
    assert guard.main(["check", "--root", str(b["root"]), "--month", "abc"]) == 1


# ── 只读性 ──────────────────────────────────────────────────────────────


def test_guard_never_writes_holdout(tmp_path):
    b = build(tmp_path, revealed=True)

    def snapshot() -> dict[str, tuple]:
        out = {}
        for p in (b["root"] / "data" / "holdout").rglob("*"):
            if p.is_file():
                st = p.stat()
                out[str(p)] = (st.st_size, st.st_mtime_ns,
                               hashlib.sha256(p.read_bytes()).hexdigest())
        return out

    before = snapshot()
    guard.main(["check", "--root", str(b["root"]), "--month", "2026-12"])
    guard.main(["read", "--root", str(b["root"]), "--month", "2026-12",
                "--today", "2026-12-07"])
    guard.read_result(b["root"], month="2026-12", today=date(2026, 12, 7))
    assert snapshot() == before


# ── 报告头绑定巡检（report / q-118）───────────────────────────────────────

def _report(tmp_path: Path, month: str, body: str) -> Path:
    d = tmp_path / "reports"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"holdout_{month}.md"
    p.write_text(body, encoding="utf-8")
    return p


def _bound_body(sha: str, size, evaluated_at: str) -> str:
    return (
        "# Holdout 揭封报告 2026-12\n\n"
        f"- artifact_sha256：{sha}\n"
        f"- size_bytes：{size}\n"
        f"- evaluated_at：{evaluated_at}\n"
    )


def test_report_matches_manifest_is_ok(tmp_path):
    b = build(tmp_path)
    _report(b["root"], "2026-12",
            _bound_body(b["entry"]["sha256"], b["entry"]["size_bytes"], b["entry"]["sealed_at"]))
    assert guard.main(["report", "--root", str(b["root"]), "--month", "2026-12"]) == 0
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "OK" and st["problems"] == []


def test_report_sha_mismatch_is_mismatch(tmp_path):
    b = build(tmp_path)
    _report(b["root"], "2026-12",
            _bound_body("0" * 64, b["entry"]["size_bytes"], b["entry"]["sealed_at"]))
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "MISMATCH"
    assert any("产物哈希失配" in p for p in st["problems"])
    assert guard.main(["report", "--root", str(b["root"]), "--month", "2026-12"]) == 1


def test_old_report_without_binding_fields_is_mismatch(tmp_path):
    """2026-12 的真实报告就长这样：没有 artifact_sha256/size_bytes/evaluated_at。"""
    b = build(tmp_path)
    _report(b["root"], "2026-12", "# Holdout 揭封报告 2026-12\n\n- 结论：不通过\n")
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "MISMATCH"
    assert any("缺绑定字段" in p for p in st["problems"])


def test_report_bound_to_archived_artifact_is_mismatch(tmp_path):
    b = build(tmp_path, archived=True)
    arch = b["manifest"]["archived_entries"][0]
    _report(b["root"], "2026-12",
            _bound_body(arch["sha256"], arch["size_bytes"], b["entry"]["sealed_at"]))
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "MISMATCH"
    assert any("已归档产物" in p for p in st["problems"])


def test_report_missing_is_blocked(tmp_path):
    b = build(tmp_path)
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "BLOCKED"
    assert any("报告不存在" in p for p in st["problems"])
    assert guard.main(["report", "--root", str(b["root"]), "--month", "2026-12"]) == 1


def test_report_without_manifest_entry_is_blocked(tmp_path):
    b = build(tmp_path)
    manifest = b["manifest"]
    manifest["entries"] = []
    (b["root"] / "data" / "holdout" / "sealed" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    _report(b["root"], "2026-12", _bound_body("0" * 64, 1, "2026-12-05T23:53:30+08:00"))
    st = guard.report_state(b["root"], month="2026-12")
    assert st["status"] == "BLOCKED"
    assert any("产物未登记" in p for p in st["problems"])


def test_report_header_accepts_chinese_labels_and_table_rows():
    text = ("| 产物 sha256 | " + "a" * 64 + " |\n"
            "产物sha256：bbb\n"
            "- 字节数：23226\n"
            "- 评估时间: 2026-12-05T23:53:30+08:00\n")
    got = guard.parse_report_header(text)
    assert got["artifact_sha256"] == "a" * 64   # 首次命中优先，后面的行不覆盖
    assert got["size_bytes"] == "23226"
    assert got["evaluated_at"] == "2026-12-05T23:53:30+08:00"


def test_report_month_required_and_never_writes(tmp_path, capsys):
    b = build(tmp_path)
    _report(b["root"], "2026-12",
            _bound_body(b["entry"]["sha256"], b["entry"]["size_bytes"], b["entry"]["sealed_at"]))
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (b["root"] / "data" / "holdout").rglob("*") if p.is_file()}
    assert guard.main(["report", "--root", str(b["root"])]) == 1        # 缺 --month
    assert "需要 --month" in capsys.readouterr().out
    guard.main(["report", "--root", str(b["root"]), "--month", "2026-12"])
    after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (b["root"] / "data" / "holdout").rglob("*") if p.is_file()}
    assert after == before


# ── 覆盖度判据（q-238）──────────────────────────────────────────────────

MONTH_FIRST_2020 = ("2020-01-02", "2020-02-03", "2020-03-02", "2020-04-01", "2020-05-06",
                    "2020-06-01", "2020-07-01", "2020-08-03", "2020-09-01", "2020-10-09",
                    "2020-11-02", "2020-12-01")


def test_thin_month_first_trading_day_blocks(tmp_path):
    """前几个月首个交易日只有 5~15 只 → 截面塌缩，直接 BLOCKED 并写清日期与只数。"""
    b = build(tmp_path, dates=MONTH_FIRST_2020,
              thin={"2020-01-02": 5, "2020-02-03": 5, "2020-03-02": 15, "2020-04-01": 15})
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    hits = [p for p in st["problems"] if "截面塌缩" in p]
    assert len(hits) == 4
    assert any("2020-01-02" in p and "仅 5 只" in p for p in hits)
    assert st["panel"]["coverage"]["thin_months"][0] == {"date": "2020-01-02", "n": 5}
    assert guard.main(["check", "--root", str(b["root"])]) == 1


def test_low_median_cross_section_blocks(tmp_path):
    """每个月首个交易日都够 20 只，但全区间中位数只有 100 只 → 仍然 BLOCKED。"""
    b = build(tmp_path, dates=MONTH_FIRST_2020, codes=HEALTHY_CODES[:100])
    st = guard.check(b["root"])
    assert st["status"] == "BLOCKED"
    assert any("中位数 100 只" in p and "300" in p for p in st["problems"])
    assert st["panel"]["coverage"]["thin_months"] == []


def test_healthy_panel_has_no_coverage_problem(tmp_path):
    b = build(tmp_path, dates=MONTH_FIRST_2020)
    st = guard.check(b["root"])
    assert st["status"] == "OK", st["problems"]
    assert st["panel"]["coverage"]["median"] == 300.0
    assert st["panel"]["coverage"]["days"] == len(MONTH_FIRST_2020)


def test_real_2020_panel_is_blocked_by_coverage():
    """真实面板：2020-01-02 只有 6 只、02-03 只有 6 只、03-02 只有 15 只（precheck §2）。"""
    state = guard.panel_state(ROOT / "data" / "holdout" / "panel")
    assert state["coverage"]["median"] >= guard.MEDIAN_SECTION_FLOOR   # 中位数是够的
    hits = [p for p in state["problems"] if "截面塌缩" in p]
    assert any("2020-01-02" in p and "仅 6 只" in p for p in hits)
    assert any("2020-02-03" in p for p in hits)
    assert len(hits) == 3                                              # 01、02、03 三个月
    st = guard.check(ROOT)
    assert st["status"] == "BLOCKED"
    assert any("截面塌缩" in p for p in st["problems"])


# ── 揭封演练（q-353）────────────────────────────────────────────────────

def test_rehearse_runs_four_steps_and_passes(capsys):
    """默认在临时目录造合成夹具：四步全 PASS、退出码 0，不碰真实 holdout。"""
    rc = guard.main(["--rehearse", "--today", "2026-12-06"])
    out = capsys.readouterr().out
    assert rc == 0
    for step in ("1/4 哈希与字节登记 PASS", "2/4 区间隔离 PASS",
                 "3/4 揭封读取 PASS", "4/4 报告绑定 PASS"):
        assert step in out, out
    assert "RESULT PASS" in out
    assert "不读真实 sealed 结果" in out


def test_rehearse_fixture_missing_artifact_fails(tmp_path, capsys):
    """夹具缺件（结果文件被删）→ 第 1 步 FAIL、退出码 1，不许签 PASS。"""
    b = build(tmp_path, revealed=True)
    b["result"].unlink()
    rc = guard.main(["--rehearse", "--fixture", str(tmp_path), "--today", "2026-12-06"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "1/4 哈希与字节登记 FAIL" in out
    assert "RESULT FAIL" in out


def test_rehearse_detects_hash_mismatch(tmp_path, capsys):
    """结果文件被改过一字节（字节数变）→ 第 1 步 FAIL，演练给出 1。"""
    build(tmp_path, revealed=True, tamper_result=True)
    rc = guard.main(["--rehearse", "--fixture", str(tmp_path), "--today", "2026-12-06"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "1/4 哈希与字节登记 FAIL" in out


def test_rehearse_leaves_real_sealed_dir_untouched(capsys):
    """演练只读夹具：真实 sealed 目录逐文件哈希前后一致，输出里的 fixture 不是仓库根。"""
    real = ROOT / "data" / "holdout" / "sealed"

    def snapshot():
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in real.rglob("*") if p.is_file()} if real.exists() else {}

    before = snapshot()
    rc = guard.main(["--rehearse", "--today", "2026-12-06"])
    out = capsys.readouterr().out
    assert rc == 0 and snapshot() == before
    assert str(ROOT) not in out.split("fixture=")[-1].split("（")[0]
