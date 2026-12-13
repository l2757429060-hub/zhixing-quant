"""q-733 forward 池新鲜度守卫的单元测试：空快照 / 全新鲜 / 全 stale / 部分 / 停牌。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import forward_universe_freshness as fuf

TARGET = "2026-12-07"
PREV = "2026-12-04"
BAR_HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap"


def _write_snapshot(path: Path, codes: dict[str, str], *, as_of: str = "2026-12-08T02:05:28+08:00") -> Path:
    payload = {
        "schema": "daily-rows-snapshot/v1",
        "as_of": as_of[:10],
        "generated_at_local": as_of,
        "codes": {code: {"rows": 1600, "first": "2020-04-30", "last": last} for code, last in codes.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _write_bar(data_dir: Path, code: str, *, day: str, volume: float = 1000000.0,
               amount: float = 5000000.0) -> Path:
    folder = data_dir / code[:2]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{code}.csv"
    path.write_text(
        BAR_HEADER + "\n"
        f"{day},10.0,10.5,9.9,10.4,{volume},{amount},0.5,1000000.0\n"
        f"{PREV},9.8,10.1,9.7,10.0,900000,4500000.0,0.45,990000.0\n",
        encoding="utf-8",
    )
    return path


def _codes_file(path: Path, codes: list[str]) -> Path:
    path.write_text(json.dumps(codes), encoding="utf-8")
    return path


def _run(tmp_path: Path, snapshot: Path | None, codes: list[str], data_dir: Path,
         extra: list[str] | None = None, target: str | None = None) -> int:
    argv = ["--pool-size", str(len(codes))]
    argv += ["--codes-file", str(_codes_file(tmp_path / "codes.json", codes))]
    argv += ["--data-dir", str(data_dir)]
    if snapshot is not None:
        argv += ["--snapshot", str(snapshot)]
    if target:
        argv += ["--target-date", target]
    argv.append("--quiet")
    return fuf.main(argv + (extra or []))


def test_empty_snapshot_is_no_basis(tmp_path: Path) -> None:
    """空快照 → rc 3（没有判据，不许把「没数据」当「新鲜」）。"""
    snap = tmp_path / "empty.json"
    snap.write_text("{}", encoding="utf-8")
    assert _run(tmp_path, snap, ["000001", "000002"], tmp_path / "data") == 3

    missing = tmp_path / "absent.json"
    assert _run(tmp_path, missing, ["000001"], tmp_path / "data") == 3


def test_all_fresh_pool_passes(tmp_path: Path) -> None:
    """池内每只票当天都有 bar 且有量有额 → rc 0。"""
    codes = ["000001", "600000", "688981"]
    data = tmp_path / "data"
    for code in codes:
        _write_bar(data, code, day=TARGET)
    snap = _write_snapshot(tmp_path / "snap.json", {code: TARGET for code in codes})
    assert _run(tmp_path, snap, codes, data) == 0


def test_all_stale_pool_blocks(tmp_path: Path) -> None:
    """整池都停在上一个交易日 → rc 3（前瞻日无法按当日价下单）。"""
    codes = ["000001", "600000"]
    data = tmp_path / "data"
    for code in codes:
        _write_bar(data, code, day=PREV)
    snap = _write_snapshot(tmp_path / "snap.json", {code: PREV for code in codes})
    assert _run(tmp_path, snap, codes, data) == 3


def test_partial_pool_returns_one(tmp_path: Path) -> None:
    """一只新鲜、一只落后 → rc 1。"""
    data = tmp_path / "data"
    _write_bar(data, "000001", day=TARGET)
    _write_bar(data, "600000", day=PREV)
    snap = _write_snapshot(tmp_path / "snap.json", {"000001": TARGET, "600000": PREV})
    assert _run(tmp_path, snap, ["000001", "600000"], data) == 1


def test_fresh_but_suspended_is_not_tradable(tmp_path: Path) -> None:
    """当天 bar 在，但成交额为 0（000004 式残档）→ 判不可下单，rc 3。"""
    data = tmp_path / "data"
    _write_bar(data, "000004", day=TARGET, amount=0.0)
    snap = _write_snapshot(tmp_path / "snap.json", {"000004": TARGET})
    assert _run(tmp_path, snap, ["000004"], data) == 3

    # 关掉停牌检查后同一份数据按「只看日期」应算新鲜
    assert _run(tmp_path, snap, ["000004"], data, extra=["--no-suspension-check"]) == 0


def test_code_absent_from_snapshot_counts_as_missing(tmp_path: Path) -> None:
    data = tmp_path / "data"
    _write_bar(data, "000001", day=TARGET)
    snap = _write_snapshot(tmp_path / "snap.json", {"000001": TARGET})
    summary = fuf.summarize(
        fuf.classify(["000001", "600999"], fuf.load_snapshot(snap), TARGET, data_dir=data),
        pool_size=2, target=TARGET, snapshot=fuf.load_snapshot(snap),
        pool_source="codes_file", target_reason="测试", snapshot_path=str(snap),
    )
    assert summary["bucket_counts"]["missing"] == 1
    assert summary["tradable_count"] == 1
    assert fuf.exit_code(summary) == 1


def test_resolve_target_from_snapshot_timestamp(tmp_path: Path) -> None:
    """02:05 生成 → 目标日是上一个已收盘交易日 12-07；16:10 生成 → 12-07 已收盘。"""
    snap = _write_snapshot(tmp_path / "snap.json", {"000001": TARGET}, as_of="2026-12-08T02:05:28+08:00")
    target, _ = fuf.resolve_target(fuf.load_snapshot(snap), None)
    assert target == "2026-12-07"

    snap2 = _write_snapshot(tmp_path / "snap2.json", {"000001": TARGET}, as_of="2026-12-04T16:10:00+08:00")
    target2, _ = fuf.resolve_target(fuf.load_snapshot(snap2), None)
    assert target2 == "2026-12-04"


def test_non_trading_target_is_refused(tmp_path: Path) -> None:
    snap = _write_snapshot(tmp_path / "snap.json", {"000001": TARGET})
    target, reason = fuf.resolve_target(fuf.load_snapshot(snap), "2026-12-05")
    assert target is None
    assert "交易日" in reason


def test_pool_replica_matches_board_balance(tmp_path: Path) -> None:
    """stdlib 复刻：四板均衡、数量不超 n、确定性（同 seed 重复一致）。"""
    names = {f"00{i:04d}": "a" for i in range(1, 61)}
    names.update({f"60{i:04d}": "b" for i in range(1, 61)})
    names.update({f"30{i:04d}": "c" for i in range(1, 41)})
    names.update({f"68{i:04d}": "d" for i in range(1, 21)})
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stock_names.json").write_text(json.dumps(names), encoding="utf-8")

    pool = fuf._pool_replica(40, data_dir)
    assert len(pool) == 40
    assert len(pool) == len(set(pool))
    boards = {code[:2] for code in pool}
    assert boards == {"00", "30", "60", "68"}
    assert pool == fuf._pool_replica(40, data_dir)


def test_last_bar_handles_bom_and_missing(tmp_path: Path) -> None:
    data = tmp_path / "data"
    path = data / "00" / "000001.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xef\xbb\xbf" + (BAR_HEADER + "\n" + f"{TARGET},10,10.5,9.9,10.4,100,500,0.1,0\n").encode())
    bar = fuf.last_bar(path)
    assert bar is not None and bar["date"] == TARGET and bar["amount"] == 500.0
    assert fuf.last_bar(data / "00" / "999999.csv") is None
    assert fuf.suspension_reason(None) is not None
