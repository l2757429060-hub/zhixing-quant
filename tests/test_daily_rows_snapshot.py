"""tests/test_daily_rows_snapshot.py — q-726 每日行数快照的口径钉子

钉住六件事（任何一条松了，快照就变成「看着有数、对不上账」）：
1. **首份无前序**：第一份不报 diff、不崩、rc=0；
2. **行数减少**：逐只报出 delta（截断的第一手证据），首根 bar 变晚单独点名；
3. **新增/消失**：新文件进 added、被删文件进 removed；
4. **不覆盖**：同日快照内容不同 → rc=3，旧文件一个字节不动；同日同数据 → rc=0 且不重写（mtime 不动）；
5. **与回归对接**：快照 JSON 直接喂 `daily_history_regression.py --previous`，ROWS_DROPPED 要真报出来；
6. **只读**：跑完 data/ 下每个 CSV 的 size/mtime 不变、文件数不变。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "daily_rows_snapshot.py", "daily_rows_snapshot_under_test")
reg = _load(ROOT / "scripts" / "daily_history_regression.py", "daily_history_regression_for_snapshot_test")

HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap"


def _write_csv(data_dir: Path, code: str, dates: list[str]) -> Path:
    sub = data_dir / code[:2]
    sub.mkdir(parents=True, exist_ok=True)
    p = sub / f"{code}.csv"
    body = [HEADER] + [f"{d},1,1,1,1,100,0,0,0" for d in dates]
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def _dates(n: int, start: str = "2026-01") -> list[str]:
    """造 n 个连续日历日（形状 unimportant，只要日期合法且递增）。"""
    out = []
    y, m, d = 2026, 1, 1
    for _ in range(n):
        out.append(f"{y:04d}-{m:02d}-{d:02d}")
        d += 1
        if d > 28:
            d, m = 1, m + 1
    return out


def _run(data_dir: Path, out_dir: Path, as_of: str, *extra: str) -> int:
    return mod.main(["--data-dir", str(data_dir), "--out-dir", str(out_dir),
                     "--as-of", as_of, *extra])


def _snap(out_dir: Path, as_of: str) -> dict:
    return json.loads((out_dir / f"{as_of}.json").read_text(encoding="utf-8"))


def test_first_snapshot_has_no_previous(tmp_path: Path, capsys):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01", "2026-12-02"])

    assert _run(data, out, "2026-12-07") == mod.EXIT_OK

    payload = _snap(out, "2026-12-07")
    assert payload["schema"] == "daily-rows-snapshot/v1"
    assert payload["codes"]["600001"] == {"rows": 2, "first": "2026-12-01", "last": "2026-12-02"}
    assert payload["totals"]["codes"] == 1
    assert "首份快照" in capsys.readouterr().out


def test_rows_increase_is_reported_as_up(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01", "2026-12-02"])
    assert _run(data, out, "2026-12-07") == mod.EXIT_OK

    _write_csv(data, "600001", ["2026-12-01", "2026-12-02", "2026-12-03"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK

    prev = _entries(out, "2026-12-07")
    cur = _entries(out, "2026-12-08")
    d = mod.diff_snapshots(prev, cur, "2026-12-07")
    assert d.rows_up == [("600001", 2, 3)]
    assert d.rows_down == []


def _entries(out_dir: Path, as_of: str) -> dict:
    return mod.load_snapshot(out_dir / f"{as_of}.json")


def test_rows_decrease_and_first_bar_move_are_the_truncation_evidence(tmp_path: Path, capsys):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "000048", ["2026-01-05", "2026-01-06", "2026-12-07"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK

    # 第二天：整段 1 月历史被切掉，首根变成 10-20（行数同时减少）
    _write_csv(data, "000048", ["2026-10-20", "2026-12-07"])
    assert _run(data, out, "2026-12-09") == mod.EXIT_OK

    prev = _entries(out, "2026-12-08")
    cur = _entries(out, "2026-12-09")
    d = mod.diff_snapshots(prev, cur, "2026-12-08")
    assert d.rows_down == [("000048", 3, 2)]
    assert d.first_moved == [("000048", "2026-01-05", "2026-10-20")]

    text = capsys.readouterr().out
    assert "行数减少" in text and "-1" in text


def test_new_file_and_removed_file_are_both_reported(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    assert _run(data, out, "2026-12-07") == mod.EXIT_OK

    _write_csv(data, "600002", ["2026-12-02"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    d = mod.diff_snapshots(_entries(out, "2026-12-07"), _entries(out, "2026-12-08"), "prev")
    assert d.added == ["600002"] and d.removed == []

    (data / "60" / "600002.csv").unlink()
    assert _run(data, out, "2026-12-09") == mod.EXIT_OK
    d = mod.diff_snapshots(_entries(out, "2026-12-08"), _entries(out, "2026-12-09"), "prev")
    assert d.removed == ["600002"] and d.added == []


def test_same_day_changed_data_refuses_to_overwrite(tmp_path: Path, capsys):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    target = out / "2026-12-08.json"
    before = target.read_text(encoding="utf-8")

    _write_csv(data, "600001", ["2026-12-01", "2026-12-02"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_SNAPSHOT_EXISTS

    assert target.read_text(encoding="utf-8") == before, "同名快照被覆盖了"
    assert json.loads(before)["codes"]["600001"]["rows"] == 1
    assert "REFUSE" in capsys.readouterr().out


def test_same_day_same_data_is_idempotent_and_keeps_mtime(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    target = out / "2026-12-08.json"
    mtime = target.stat().st_mtime_ns
    text = target.read_text(encoding="utf-8")

    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    assert target.stat().st_mtime_ns == mtime, "同数据重跑把快照重写了（mtime 变了）"
    assert target.read_text(encoding="utf-8") == text


def test_force_writes_new_timestamp_file_not_overwrite(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    target = out / "2026-12-08.json"
    before = target.read_text(encoding="utf-8")

    _write_csv(data, "600001", ["2026-12-01", "2026-12-02"])
    assert _run(data, out, "2026-12-08", "--force") == mod.EXIT_OK

    assert target.read_text(encoding="utf-8") == before
    extra = [p for p in out.glob("2026-12-08.*.json")]
    assert len(extra) == 1, "同日 --force 应另存一份时间戳文件"
    assert json.loads(extra[0].read_text(encoding="utf-8"))["codes"]["600001"]["rows"] == 2


def test_snapshot_is_drop_in_previous_for_regression(tmp_path: Path):
    """快照 → 回归 --previous：ROWS_DROPPED 必须真报出来（不是字段名碰巧一样）。"""
    data, out = tmp_path / "data", tmp_path / "snaps"
    spans = _dates(40)
    for code in ("600002", "600003"):
        _write_csv(data, code, spans)
    _write_csv(data, "600001", spans)                 # 昨日 40 行
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK

    _write_csv(data, "600001", spans[-4:])            # 今日只剩 4 行
    assert _run(data, out, "2026-12-09") == mod.EXIT_OK

    snapshot = out / "2026-12-08.json"
    prev = reg.load_previous(snapshot)
    assert prev["600001"]["rows"] == 40, "回归读不到快照的 rows，对接是假的"

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"eligible_codes": ["600001"]}), encoding="utf-8")
    delist = tmp_path / "members.csv"
    delist.write_text("code,name,listing_date,delisting_date,source,note\n", encoding="utf-8")

    res = reg.run("2026-12-09", data, baseline, delist, snapshot)
    v = next(x for x in res.verdicts if x.code == "600001")
    assert any(f.startswith("ROWS_DROPPED") for f in v.flags), f"没报 ROWS_DROPPED：{v.flags}"


def test_data_dir_is_never_written(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    _write_csv(data, "600002", ["2026-12-02"])
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in data.rglob("*.csv")}

    assert _run(data, out, "2026-12-08") == mod.EXIT_OK
    assert _run(data, out, "2026-12-09") == mod.EXIT_OK

    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in data.rglob("*.csv")}
    assert before == after, "data/ 下 CSV 被写过了（只读被破坏）"


def test_diff_only_mode_writes_no_snapshot(tmp_path: Path):
    data, out = tmp_path / "data", tmp_path / "snaps"
    _write_csv(data, "600001", ["2026-12-01"])
    assert _run(data, out, "2026-12-08") == mod.EXIT_OK

    assert _run(data, out, "2026-12-09", "--diff") == mod.EXIT_OK
    assert not (out / "2026-12-09.json").exists(), "--diff 不该落新快照"


def test_empty_data_dir_is_an_error_not_zero_rows(tmp_path: Path):
    out = tmp_path / "snaps"
    assert _run(tmp_path / "nowhere", out, "2026-12-08") == mod.EXIT_NO_DATA
    assert not (out / "2026-12-08.json").exists()
