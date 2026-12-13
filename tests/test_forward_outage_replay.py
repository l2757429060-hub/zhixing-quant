"""tests/test_forward_outage_replay.py — q-803 落盘器断档只读回放

钉子按验收口径排（全部用假数据目录，不碰 data/ 真档）：
1) 部分缺（23/5192 形态）→ 落盘器 rc=3 且 stdout 点名 predictions_status: archive_not_found，缺票数报出；
2) 全缺（0 有当日 bar）→ 同上，缺票数=全池；
3) 齐全（全池有 bar + 生产归档）→ rc=0 放行，predictions_status=ok；
4) 分母钉死 5192 → 缺票数正好是 5192-23=5169（不用真造 5192 个文件）；
5) 只有夹具归档 → no_production_archive（与 archive_not_found 是两个死因，不许混）；
6) --real 只在「确定会被拒写」时才真跑，否则拒绝执行（只读护栏）；
7) CLI 输入错误 → rc=2，默认小规模跑通 → rc=0。
8) q-811 --ledger-out：真数据镜像 + 临时台账，放行路径 1 行/ok/hash verify，生产台账字节不变；
   当日无生产归档回落最新归档日；一个生产归档都没有时如实拒绝、不造镜像。
9) q-843 --repeat N：同一镜像连跑 record，第 1 次 written、第 2..N 次 already_present，台账仍 1 行。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.forward_outage_replay as replay


def _root(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.mkdir(parents=True)
    return path


# ----------------------------------------------------------- 1) 部分缺
def test_partial_tier_blocks_and_names_archive_not_found(tmp_path):
    result = replay.replay_tier("partial", _root(tmp_path, "partial"),
                                total=52, with_bar=23, trade_date="2026-12-07")
    assert result["rc"] == 3
    assert result["names_archive_not_found"] is True
    assert result["predictions_status"] == "archive_not_found"
    assert result["coverage"]["with_bar"] == 23
    assert result["coverage"]["missing"] == 29
    assert result["ok"] is True
    assert result["one_liner"].startswith("符合预期 partial")
    assert "缺 29" in result["one_liner"]


# ----------------------------------------------------------- 2) 全缺
def test_none_tier_blocks_with_full_universe_missing(tmp_path):
    result = replay.replay_tier("none", _root(tmp_path, "none"),
                                total=52, with_bar=23, trade_date="2026-12-07")
    assert result["rc"] == 3
    assert result["predictions_status"] == "archive_not_found"
    assert result["coverage"]["with_bar"] == 0
    assert result["coverage"]["missing"] == 52
    assert result["ok"] is True


# ----------------------------------------------------------- 3) 齐全放行
def test_full_tier_writer_accepts(tmp_path):
    result = replay.replay_tier("full", _root(tmp_path, "full"),
                                total=52, with_bar=23, trade_date="2026-12-07")
    assert result["rc"] == 0
    assert result["predictions_status"] == "ok"
    assert result["status_line"] == "written"
    assert result["names_archive_not_found"] is False
    assert result["coverage"]["missing"] == 0
    assert result["ok"] is True


# ----------------------------------------------------------- 4) 5192-23 量级
def test_universe_pin_reports_5169_missing_without_materialising_5192_files(tmp_path):
    """只造 23 个文件、分母钉 5192：缺票数必须是 5169（12-07 的 5192-23 量级）。"""
    root = _root(tmp_path, "pinned")
    data = replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-07")
    cov = replay.coverage_count(data, "2026-12-07", universe=5192)
    assert cov["with_bar"] == 23
    assert cov["total"] == 5192
    assert cov["missing"] == 5169

    result = replay.replay_tier("partial", root, total=23, with_bar=23,
                                trade_date="2026-12-07", universe=5192)
    assert result["rc"] == 3
    assert result["coverage"]["missing"] == 5169
    assert "23/5192" in result["one_liner"] and "缺 5169" in result["one_liner"]
    assert result["ok"] is True


# ----------------------------------------------------------- 5) 夹具归档 ≠ 缺归档
def test_fixture_only_archive_is_no_production_archive(tmp_path):
    root = _root(tmp_path, "fixture_only")
    data = replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-07")
    # 手工落一个 guards_skipped=True 的夹具归档（不是生产来源）
    path = data / "reports" / "selections" / "2026-12-07_195800_000001"
    path.mkdir(parents=True)
    (path / "selection.json").write_text(json.dumps({
        "timestamp": path.name,
        "evaluation_metadata": {"signal_date": "2026-12-07", "point_in_time_complete": True},
        "stats": {"valid": 38, "guards_skipped": True},
        "consensus": [{"code": "000000"}],
    }, ensure_ascii=False), encoding="utf-8")

    run = replay.run_writer(data, "2026-12-07")
    assert run["rc"] == 3
    assert "no_production_archive" in (run["predictions_status"] or "")
    assert run["names_archive_not_found"] is False


# ----------------------------------------------------------- 6) 真机只读护栏
def test_real_mode_refuses_to_run_when_archive_looks_usable(monkeypatch, tmp_path):
    """预判不会拒写时不许真跑 CLI（否则会写台账），只报只读预判。"""
    monkeypatch.setattr(replay, "real_precheck",
                        lambda *_a, **_k: {"predictions_status": "ok", "consensus_count": 30,
                                           "backfill_auto": 1, "would_block_with_bf0": False})
    result = replay.replay_real(tmp_path, "2026-12-07", universe=5192)
    assert result["ran"] is False
    assert result["ok"] is False
    assert result["ledger_unchanged"] is True
    assert "拒绝执行" in result["note"]


# ----------------------------------------------------------- 7) CLI
def test_cli_small_run_returns_zero():
    rc = replay.main(["--total", "52", "--with-bar", "23", "--tiers", "partial,none",
                      "--real", "no"])
    assert rc == 0


def test_cli_bad_input_returns_two():
    assert replay.main(["--as-of", "2026-13-07", "--real", "no"]) == 2
    assert replay.main(["--total", "5", "--with-bar", "6", "--real", "no"]) == 2
    assert replay.main(["--tiers", "nope", "--real", "no"]) == 2
    assert replay.main(["--repeat", "0", "--real", "no"]) == 2
    assert replay.main(["--repeat", "2", "--real", "no"]) == 2


# ------------------------------------------- 8) q-811 --ledger-out：真数据 + 临时台账
def _ledger_rows(data_dir: Path) -> int:
    from pipeline.forward_ledger import list_snapshots
    return len(list_snapshots(data_dir=Path(data_dir)))


def _read_ledger_bytes(data_dir: Path) -> bytes:
    from pipeline.forward_ledger import ledger_path
    return ledger_path(Path(data_dir)).read_bytes()


def test_ledger_out_writes_temp_ledger_and_leaves_production_untouched(tmp_path):
    """放行路径在真数据上跑通：临时台账 1 行/ok/hash verify，生产台账字节不变。"""
    from pipeline.forward_ledger import record_daily_snapshot

    root = _root(tmp_path, "prod")
    # 先给「生产」台账种一行 12-03 的历史记录，让「行数不变」有基线可测
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-03",
                         archive="production")
    record_daily_snapshot("2026-12-03", data_dir=root / "data", backfill=0, with_neutral=False)
    # 再换成 12-04 的当日 bar 与生产归档（12-03 归档保留，供历史行来源合法）
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")

    before_rows = _ledger_rows(root / "data")
    before_bytes = _read_ledger_bytes(root / "data")
    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out",
                                           "2026-12-04", universe=23)

    assert result["ran"] is True
    assert result["date_source"] == "as_of"
    assert result["rc"] == 0
    assert result["temp_ledger_rows"] == 1
    assert result["temp_ledger_statuses"] == ["ok"]
    assert result["hash_verified"] is True, result["hash_error"]
    assert result["production_ledger_unchanged"] is True
    assert result["ok"] is True
    # 生产台账一个字节都没动，临时台账落在 --ledger-out 目录下
    assert _ledger_rows(root / "data") == before_rows == 1
    assert _read_ledger_bytes(root / "data") == before_bytes
    assert Path(result["ledger_path"]).is_file()
    assert str(result["ledger_path"]).startswith(str((tmp_path / "out").resolve()))


def test_ledger_out_falls_back_to_latest_production_date(tmp_path):
    """当日没有生产归档 → 回落真机最新有生产归档的那天，并在输出里标 date_source。"""
    root = _root(tmp_path, "fallback")
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")

    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out",
                                           "2026-12-07", universe=23)

    assert result["trade_date"] == "2026-12-04"
    assert result["date_source"] == "fallback_latest_production_archive"
    assert result["ok"] is True
    assert result["temp_ledger_rows"] == 1
    assert "（fallback_latest_production_archive）" in result["one_liner"]


def test_ledger_out_refuses_when_no_production_archive(tmp_path):
    """一个生产归档都没有 → 不造镜像、不真跑，如实报「无放行路径可演练」。"""
    root = _root(tmp_path, "noprod")
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-07")

    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out",
                                           "2026-12-07", universe=23)

    assert result["ran"] is False
    assert result["ok"] is False
    assert "无放行路径可演练" in result["note"]
    assert not (tmp_path / "out" / "mirror").exists()


def test_remove_mirror_unlinks_without_touching_real_data(tmp_path):
    """摘镜像只摘链接：真 CSV 与真归档一必须还在（否则 rmtree 会吃掉 28GB 真数据）。"""
    root = _root(tmp_path, "safe")
    data = replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                                archive="production")
    info = replay.build_ledger_mirror(data, tmp_path / "out")
    mirror = Path(info["mirror"])
    assert (mirror / "00").is_dir()
    assert (mirror / "reports" / "selections").is_dir()

    replay.remove_mirror(mirror)

    assert not mirror.exists()
    assert len(list((data / "00").glob("*.csv"))) == 23
    assert (data / "reports" / "selections" / "2026-12-04_204049_064526").is_dir()


def test_cli_ledger_out_small_run_returns_zero(tmp_path):
    root = _root(tmp_path, "cli")
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")
    rc = replay.main(["--tiers", "", "--real", "no",
                      "--data-dir", str(root / "data"), "--as-of", "2026-12-04",
                      "--universe", "23", "--ledger-out", str(tmp_path / "cli_out")])
    assert rc == 0


# ------------------------------------------- 9) q-824 --mirror-subset：少挂但仍要能跑通
def _noisy_fixture(root: Path) -> Path:
    """在放行档夹具上再撒一层「落盘器根本不读」的目录/文件：全挂会把这些都挂进镜像。"""
    data = replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                                archive="production")
    for name in ("probe", "worklog", "archive"):
        (data / name).mkdir()
        (data / name / "noise.txt").write_text("1", encoding="utf-8")
    (data / "industry_map.json").write_text("{}", encoding="utf-8")
    (data / "reports" / "other").mkdir()
    (data / "reports" / "other" / "note.md").write_text("x", encoding="utf-8")
    for shard in ("30", "60", "68"):
        (data / shard).mkdir()
        (data / shard / "000001.csv").write_text(replay.HEADER, encoding="utf-8")
    return data


def test_mirror_subset_links_fewer_entries_and_drops_unread_dirs(tmp_path):
    data = _noisy_fixture(tmp_path / "rich")
    full = replay.build_ledger_mirror(data, tmp_path / "full")
    sub = replay.build_ledger_mirror(data, tmp_path / "sub", subset=True)

    assert full["subset"] is False and sub["subset"] is True
    assert sub["entries"] < full["entries"], (sub["entries"], full["entries"])
    assert sum(sub["kinds"].values()) == sub["entries"]

    mirror_full, mirror_sub = Path(full["mirror"]), Path(sub["mirror"])
    # 全挂：噪音目录都在；子集：只留落盘器会读的那几个
    assert (mirror_full / "probe").is_dir() and (mirror_full / "reports" / "other").is_dir()
    assert not (mirror_sub / "probe").exists()
    assert not (mirror_sub / "reports" / "other").exists()
    for name in ("00", "30", "60", "68"):
        assert (mirror_sub / name).is_dir(), name
    assert (mirror_sub / "reports" / "selections").is_dir()
    assert (mirror_sub / "industry_map.json").is_file()
    # 两个「必须全新」的空目录在两种模式下都在
    assert (mirror_sub / "logs").is_dir() and not any((mirror_sub / "logs").iterdir())
    assert (mirror_sub / "reports" / "forward_ledger").is_dir()
    assert not any((mirror_sub / "reports" / "forward_ledger").iterdir())
    # 没挂的条目要点名（models 在夹具里不存在，也应出现在 skipped）
    assert "models" in sub["skipped"] and "probe" in sub["skipped"]


def test_ledger_out_subset_still_passes_all_acceptance(tmp_path):
    """子集模式真跑：rc=0、临时台账 1 行 ok、hash verify 通过、生产台账字节不变。"""
    data = _noisy_fixture(tmp_path / "run")
    before_rows = _ledger_rows(data)
    before_bytes = _read_ledger_bytes(data) if before_rows else b""

    result = replay.replay_real_ledger_out(data, tmp_path / "out", "2026-12-04",
                                           universe=23, subset=True)

    assert result["mirror_subset"] is True
    assert result["rc"] == 0
    assert result["temp_ledger_rows"] == 1
    assert result["temp_ledger_statuses"] == ["ok"]
    assert result["hash_verified"] is True, result["hash_error"]
    assert result["production_ledger_unchanged"] is True
    assert result["ok"] is True
    assert "（子集）" in result["one_liner"]
    assert not (Path(result["mirror"]) / "probe").exists()
    assert _ledger_rows(data) == before_rows
    if before_rows:
        assert _read_ledger_bytes(data) == before_bytes


def test_cli_mirror_subset_requires_ledger_out():
    assert replay.main(["--tiers", "", "--real", "no", "--mirror-subset"]) == 2


# ------------------------------------------- 10) q-822 --ledger-out 复用 --real 的 coverage
def _count_gate_calls(monkeypatch):
    """把覆盖率门禁的真实入口包一层：数「真机大树被枚举了几遍」。"""
    gate = replay._load("daily_coverage_gate")
    calls = {"n": 0}
    original = gate.coverage_report

    def wrapper(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(gate, "coverage_report", wrapper)
    return calls


def _aligned_fixture(tmp_path):
    """as_of 当日就有生产归档的夹具：--real 与 --ledger-out 会落在同一天。"""
    root = _root(tmp_path, "aligned")
    return replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                                archive="production")


def test_ledger_out_reuses_real_coverage_only_one_scan(monkeypatch, tmp_path):
    """同一天两条路径同跑：大树只枚举 1 遍，两次输出的 coverage 逐字段一致。"""
    data = _aligned_fixture(tmp_path)
    calls = _count_gate_calls(monkeypatch)
    stats = {"calls": 0, "seconds": 0.0, "reused": 0, "saved_seconds": 0.0}

    real = replay.replay_real(data, "2026-12-04", universe=23, stats=stats)
    assert calls["n"] == 1
    assert real["coverage"]["trade_date"] == "2026-12-04"
    assert real["coverage"]["reused"] is False

    ledger = replay.replay_real_ledger_out(data, tmp_path / "out", "2026-12-04", universe=23,
                                           coverage=real["coverage"], stats=stats)

    assert ledger["ok"] is True, ledger["note"]
    assert calls["n"] == 1, "复用后不该再枚举一遍真机 CSV"
    assert stats["calls"] == 1 and stats["reused"] == 1
    assert stats["saved_seconds"] > 0 or stats["saved_seconds"] >= 0
    assert ledger["coverage_reuse"] == "reused"
    for field in ("with_bar", "total", "enumerated", "missing", "source", "trade_date"):
        assert ledger["coverage"][field] == real["coverage"][field], field
    assert "复用 --real 的扫描" in ledger["one_liner"]


def test_ledger_out_recomputes_when_ledger_out_falls_back_to_another_day(monkeypatch, tmp_path):
    """--real 按 as_of、--ledger-out 回落到最新归档日：覆盖率不许跨日复用，必须重算并点名原因。"""
    data = _aligned_fixture(tmp_path)  # 只有 12-04 的生产归档
    calls = _count_gate_calls(monkeypatch)
    stats = {"calls": 0, "seconds": 0.0, "reused": 0, "saved_seconds": 0.0}

    real = replay.replay_real(data, "2026-12-07", universe=23, stats=stats)
    assert calls["n"] == 1

    ledger = replay.replay_real_ledger_out(data, tmp_path / "out2", "2026-12-07", universe=23,
                                           coverage=real["coverage"], stats=stats)

    assert ledger["trade_date"] == "2026-12-04"
    assert ledger["coverage_reuse"] == "date_mismatch"
    assert calls["n"] == 2, "跨日必须重算，否则 coverage 数字是假的"
    assert ledger["coverage"]["trade_date"] == "2026-12-04"
    assert ledger["coverage"]["reused"] is False
    assert ledger["ok"] is True, ledger["note"]


def test_ledger_out_no_coverage_reuse_reenumerates(monkeypatch, tmp_path):
    """A/B 对照开关：关掉复用就必须再扫一遍（用来测「复用省了多少」）。"""
    data = _aligned_fixture(tmp_path)
    calls = _count_gate_calls(monkeypatch)
    stats = {"calls": 0, "seconds": 0.0, "reused": 0, "saved_seconds": 0.0}

    real = replay.replay_real(data, "2026-12-04", universe=23, stats=stats)
    ledger = replay.replay_real_ledger_out(data, tmp_path / "out3", "2026-12-04", universe=23,
                                           coverage=real["coverage"], reuse_coverage=False,
                                           stats=stats)

    assert calls["n"] == 2
    assert ledger["coverage_reuse"] == "disabled"
    assert stats["reused"] == 0
    for field in ("with_bar", "total", "missing"):
        assert ledger["coverage"][field] == real["coverage"][field], field


def test_cli_real_plus_ledger_out_prints_one_big_tree_scan(capsys, tmp_path):
    """整条 CLI 走一遍：--real 与 --ledger-out 同日时只报 1 次大树扫描，并打印墙钟。

    当日有生产归档 → ``--real`` 按只读护栏**拒绝真跑**（ok=False，故总 rc=1，这是 q-803 的既有口径），
    但它已经把 coverage 算出来了，``--ledger-out`` 直接复用，不再枚举第二遍。
    """
    data = _aligned_fixture(tmp_path)
    rc = replay.main(["--tiers", "", "--real", "yes", "--json", "--as-of", "2026-12-04",
                      "--data-dir", str(data), "--universe", "23",
                      "--ledger-out", str(tmp_path / "cli_out")])
    assert rc == 1  # --real 在可写日拒绝执行 → real ok=False
    payload = json.loads(capsys.readouterr().out)
    assert payload["real"]["ran"] is False
    assert payload["coverage_scans"]["calls"] == 1
    assert payload["coverage_scans"]["reused"] == 1
    assert payload["real_ledger_out"]["coverage_reuse"] == "reused"
    assert payload["real_ledger_out"]["ok"] is True
    for field in ("with_bar", "total", "missing"):
        assert payload["real_ledger_out"]["coverage"][field] == payload["real"]["coverage"][field]
    assert set(payload["wall_clock"]) >= {"real", "ledger_out", "total"}


def test_cli_no_coverage_reuse_flag_scans_twice(capsys, tmp_path):
    """A/B：--no-coverage-reuse 让同一棵树被枚举两遍（对照组的墙钟更慢）。"""
    data = _aligned_fixture(tmp_path)
    replay.main(["--tiers", "", "--real", "yes", "--json", "--as-of", "2026-12-04",
                 "--data-dir", str(data), "--universe", "23", "--no-coverage-reuse",
                 "--ledger-out", str(tmp_path / "cli_out2")])
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage_scans"]["calls"] == 2
    assert payload["coverage_scans"]["reused"] == 0
    assert payload["real_ledger_out"]["coverage_reuse"] == "disabled"


# ------------------------------------------- 11) q-843 --repeat：同一镜像连跑 record 的幂等
def test_ledger_out_repeat_two_runs_is_idempotent(tmp_path):
    """同一 DIR/mirror 连跑 2 次：written → already_present，台账仍 1 行，生产台账字节不变。"""
    from pipeline.forward_ledger import record_daily_snapshot

    root = _root(tmp_path, "repeat")
    # 生产台账先种一条 12-03 的历史行，作为「行数/sha 不变」的基线
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-03",
                         archive="production")
    record_daily_snapshot("2026-12-03", data_dir=root / "data", backfill=0, with_neutral=False)
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")
    before_rows = _ledger_rows(root / "data")
    before_bytes = _read_ledger_bytes(root / "data")

    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out",
                                           "2026-12-04", universe=23, repeat=2)

    assert result["repeat"] == 2
    assert result["run_statuses"] == ["written", "already_present"]
    assert [item["rc"] for item in result["runs"]] == [0, 0]
    assert [item["temp_ledger_rows"] for item in result["runs"]] == [1, 1]
    assert result["temp_ledger_rows"] == 1
    assert result["temp_ledger_statuses"] == ["ok"]
    assert result["hash_verified"] is True, result["hash_error"]
    assert result["production_ledger_unchanged"] is True
    assert result["ok"] is True, result["note"]
    assert result["runs"][1]["status_line"].startswith("already_present")
    assert "连跑 2 次 status=written→already_present" in result["one_liner"]
    assert _ledger_rows(root / "data") == before_rows == 1
    assert _read_ledger_bytes(root / "data") == before_bytes


def test_cli_repeat_two_runs_returns_zero(capsys, tmp_path):
    """CLI 接线：--repeat 2 走同一条镜像，JSON 里 run_statuses 是 written/already_present。"""
    data = _aligned_fixture(tmp_path)
    rc = replay.main(["--tiers", "", "--real", "no", "--json", "--as-of", "2026-12-04",
                      "--data-dir", str(data), "--universe", "23",
                      "--ledger-out", str(tmp_path / "cli_repeat"), "--repeat", "2"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["real_ledger_out"]["repeat"] == 2
    assert payload["real_ledger_out"]["run_statuses"] == ["written", "already_present"]
    assert payload["real_ledger_out"]["temp_ledger_rows"] == 1


# ------------------------------------------- 12) q-854 --concurrency：两进程抢同一镜像台账
def test_ledger_out_concurrent_two_processes_leave_exactly_one_row(tmp_path):
    """同一 DIR/mirror 同时起 2 个 record：恰好 1 个 written、1 个 already_present，台账仍 1 行。

    未加跨进程锁时这条会失败：两进程都读到空台账、各自 append，后写覆盖先写，
    **两边都自报 written**（2026-12-08 真机复现），台账行数看着是 1 但审计链丢了一条证据。
    """
    from pipeline.forward_ledger import record_daily_snapshot

    root = _root(tmp_path, "concurrent")
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-03",
                         archive="production")
    record_daily_snapshot("2026-12-03", data_dir=root / "data", backfill=0, with_neutral=False)
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")
    before_bytes = _read_ledger_bytes(root / "data")

    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out",
                                           "2026-12-04", universe=23, concurrency=2)

    assert result["concurrency"] == 2
    assert result["ok"] is True, result["note"]
    assert result["written_count"] == 1
    assert result["already_present_count"] == 1
    assert sorted(item["status"] for item in result["runs"]) == ["already_present", "written"]
    assert [item["rc"] for item in result["runs"]] == [0, 0]
    assert result["temp_ledger_rows"] == 1
    assert result["temp_ledger_duplicate_keys"] == []
    assert result["temp_ledger_corrupt_rows"] == 0
    assert result["temp_ledger_statuses"] == ["ok"]
    assert result["hash_verified"] is True, result["hash_error"]
    assert result["production_ledger_unchanged"] is True
    assert _read_ledger_bytes(root / "data") == before_bytes
    assert "并发 2 进程" in result["one_liner"]


def test_ledger_out_concurrent_three_workers_still_one_written(tmp_path):
    """3 个进程同时抢同一镜像：written=1、already_present=2，临时台账仍恰好 1 行。"""
    from pipeline.forward_ledger import record_daily_snapshot

    root = _root(tmp_path, "concurrent3")
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-03",
                         archive="production")
    record_daily_snapshot("2026-12-03", data_dir=root / "data", backfill=0, with_neutral=False)
    replay.build_fixture(root, total=23, with_bar=23, trade_date="2026-12-04",
                         archive="production")

    result = replay.replay_real_ledger_out(root / "data", tmp_path / "out3",
                                           "2026-12-04", universe=23, concurrency=3)

    assert result["ok"] is True, result["note"]
    assert result["written_count"] == 1
    assert result["already_present_count"] == 2
    assert len(result["runs"]) == 3
    assert result["temp_ledger_rows"] == 1
    assert result["temp_ledger_duplicate_keys"] == []


def test_cli_concurrency_requires_ledger_out_and_excludes_repeat(capsys, tmp_path):
    """接线护栏：--concurrency 只在 --ledger-out 下有效，且不能和 --repeat>1 同用。"""
    data = _aligned_fixture(tmp_path)
    base = ["--tiers", "", "--real", "no", "--as-of", "2026-12-04", "--data-dir", str(data)]
    assert replay.main(base + ["--concurrency", "0"]) == 2
    assert replay.main(base + ["--concurrency", "2"]) == 2
    assert replay.main(base + ["--ledger-out", str(tmp_path / "cli_conc"),
                               "--concurrency", "2", "--repeat", "2"]) == 2


def test_cli_concurrency_two_returns_zero(capsys, tmp_path):
    """CLI 接线：--concurrency 2 走同一条镜像，JSON 里 written=1 / already_present=1。"""
    data = _aligned_fixture(tmp_path)
    rc = replay.main(["--tiers", "", "--real", "no", "--json", "--as-of", "2026-12-04",
                      "--data-dir", str(data), "--universe", "23",
                      "--ledger-out", str(tmp_path / "cli_conc_ok"), "--concurrency", "2"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["real_ledger_out"]["concurrency"] == 2
    assert payload["real_ledger_out"]["written_count"] == 1
    assert payload["real_ledger_out"]["already_present_count"] == 1
    assert payload["real_ledger_out"]["temp_ledger_rows"] == 1
    assert payload["real_ledger_out"]["ok"] is True
