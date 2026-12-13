"""结算日 T+5 前置三查的守门（q-647）。

不碰真实行情：临时 data 目录只放合成日线，台账/baseline 全是临时 JSON。
覆盖验收要求的 5 条：交易日 / 非交易日 / 停牌 / 复权不一致 / 台账缺文件，
另加全绿 rc=0、显式错结算日（12-11）被拒、零成交量判停牌、baseline 对账分叉。
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import q647_preflight as qp  # noqa: E402

ENTRY = date(2026, 12, 7)
SETTLE = date(2026, 12, 14)
SIGNAL = "2026-12-04"


def _trading_days(start: date, end: date) -> list[date]:
    """用真实交易日历展开区间（2026 年是官方休市表，verified）。"""
    from utils.trading_calendar import is_trading_day

    out, probe = [], start
    while probe <= end:
        if is_trading_day(probe):
            out.append(probe)
        probe += timedelta(days=1)
    return out


def _write_bars(data_dir: Path, code: str, closes: dict[date, float],
                volume: dict[date, float] | None = None) -> None:
    sub = data_dir / code[:2]
    sub.mkdir(parents=True, exist_ok=True)
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    for day, close in sorted(closes.items()):
        vol = (volume or {}).get(day, 1000.0)
        lines.append(f"{day},{close},{close},{close},{close},{vol},0,0,0")
    (sub / f"{code}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bars(code: str, days: list[date], start_close: float = 10.0,
          jump_at: date | None = None, zero_vol_at: date | None = None) -> tuple[dict, dict]:
    closes, vols = {}, {}
    price = start_close
    for i, day in enumerate(days):
        price = start_close * (1 + 0.001 * i)  # 平缓上行的合成序列
        if jump_at is not None and day == jump_at:
            price = closes[days[i - 1]] * 0.50   # 腰斩：只有未复权除权才会这样
        closes[day] = round(price, 2)
        vols[day] = 0.0 if day == zero_vol_at else 1000.0
    return closes, vols


def _ledger(tmp_path: Path, codes: list[tuple[str, str]]) -> Path:
    payload = {
        "version": 1,
        "records": [{
            "kind": "composite_oos_v1",
            "signal_date": SIGNAL,
            "recorded_at": "2026-12-06T14:51:02+08:00",
            "picks": [{"code": c, "name": n, "score": 0.5} for c, n in codes],
            "settlements": {"5": {"status": "pending", "reason": "尚无入场交易日", "as_of": SIGNAL}},
        }],
    }
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _green_env(tmp_path: Path, codes: list[tuple[str, str]] | None = None) -> dict:
    """两票、全绿：行情到 12-04（入场日未到 → ②记 WAIT），最后 60 根无越限跳变。"""
    codes = codes or [("600000", "浦发银行"), ("000001", "平安银行")]
    data = tmp_path / "data"
    days = _trading_days(date(2026, 9, 1), date(2026, 12, 4))
    for code, _ in codes:
        closes, vols = _bars(code, days)
        _write_bars(data, code, closes, vols)
    ledger = _ledger(tmp_path, codes)
    baseline_dir = data / "forward"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, name in codes:
        closes, _ = _bars(code, days)
        rows.append({"code": code, "name": name, "close": closes[days[-1]],
                     "prev_close": closes[days[-1]], "quote_ts": "20261207155230"})
    (baseline_dir / "price_baseline_20261207.json").write_text(
        json.dumps({"trade_date": "2026-12-07", "rows": rows}, ensure_ascii=False), encoding="utf-8")
    return {"ledger": ledger, "data": data, "baseline_dir": baseline_dir}


# ── ① 交易日 / 非交易日 ─────────────────────────────────────────────────────


def test_settle_date_is_trading_day(tmp_path):
    env = _green_env(tmp_path)
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    cal = payload["items"][0]
    assert cal["status"] == qp.PASS, cal["detail"]
    assert cal["settle_date"] == "2026-12-14" and cal["is_trading_day"] is True
    assert cal["provenance"] == "verified"
    assert cal["trading_days_entry_to_settle"] == 5
    assert cal["entry_date"] == "2026-12-07"
    assert payload["ok"] is True and payload["rc"] == 0


def test_non_trading_day_fails(tmp_path):
    env = _green_env(tmp_path)
    payload = qp.run(env["ledger"], env["data"], settle_date=date(2026, 12, 13),
                     baseline_dir=env["baseline_dir"])
    cal = payload["items"][0]
    assert cal["status"] == qp.FAIL
    assert any("不是交易日" in e for e in cal["errors"])
    assert payload["rc"] == 1


def test_explicit_wrong_settle_date_rejected(tmp_path):
    """GOAL 曾把首个 5 日兑现日记成 12-11；显式传入错日期必须被拒，不许悄悄按它算。"""
    env = _green_env(tmp_path)
    payload = qp.run(env["ledger"], env["data"], settle_date=date(2026, 12, 11),
                     baseline_dir=env["baseline_dir"])
    cal = payload["items"][0]
    assert cal["status"] == qp.FAIL
    assert any("不一致" in e and "2026-12-14" in e for e in cal["errors"])


# ── ② 停牌 / 缺文件 ────────────────────────────────────────────────────────


def test_suspended_code_listed(tmp_path):
    """回看窗里缺一个交易日 bar = 停牌，必须点名代码与日期。"""
    env = _green_env(tmp_path)
    days = _trading_days(date(2026, 9, 1), date(2026, 12, 4))
    missing = days[-3]
    closes, vols = _bars("600000", [d for d in days if d != missing])
    _write_bars(env["data"], "600000", closes, vols)
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    susp = payload["items"][1]
    assert susp["status"] == qp.FAIL
    row = next(r for r in susp["rows"] if r["code"] == "600000")
    assert row["status"] == qp.FAIL and missing.isoformat() in row["missing_days"]
    assert any("600000" in a for a in susp["anomalies"])
    assert payload["rc"] == 1


def test_zero_volume_counts_as_suspended(tmp_path):
    env = _green_env(tmp_path)
    days = _trading_days(date(2026, 9, 1), date(2026, 12, 4))
    closes, vols = _bars("600000", days, zero_vol_at=days[-2])
    _write_bars(env["data"], "600000", closes, vols)
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    row = next(r for r in payload["items"][1]["rows"] if r["code"] == "600000")
    assert row["status"] == qp.FAIL
    assert days[-2].isoformat() in row["zero_volume_days"]


def test_missing_csv_file_fails(tmp_path):
    """台账持仓在行情目录里没有文件：必须 FAIL 并点名，而不是静默跳过。"""
    env = _green_env(tmp_path)
    (env["data"] / "00" / "000001.csv").unlink()
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    assert payload["rc"] == 1
    susp = payload["items"][1]
    assert susp["status"] == qp.FAIL
    row = next(r for r in susp["rows"] if r["code"] == "000001")
    assert row["exists"] is False and "文件不存在" in row["reason"]
    assert any("000001" in a and "文件不存在" in a for a in susp["anomalies"])


# ── ③ 复权口径 ─────────────────────────────────────────────────────────────


def test_adjustment_seam_detected(tmp_path):
    """主板单日 -50% 只可能是未复权除权：必须 FAIL 且报日期与幅度。"""
    env = _green_env(tmp_path)
    days = _trading_days(date(2026, 9, 1), date(2026, 12, 4))
    seam = days[-5]
    closes, vols = _bars("600000", days, jump_at=seam)
    _write_bars(env["data"], "600000", closes, vols)
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    adj = payload["items"][2]
    assert adj["status"] == qp.FAIL
    row = next(r for r in adj["rows"] if r["code"] == "600000")
    assert row["status"] == qp.FAIL and row["max_return_date"] == seam.isoformat()
    assert row["max_abs_return"] > 0.40
    # 腰斩 + 次日回补：两腿都会越限，首日才是接缝日
    assert len(row["exceed_days"]) >= 2 and row["exceed_days"][0] == seam.isoformat()
    assert any("未复权" in a for a in adj["anomalies"])


def test_nav_matrix_missing_code_fails(tmp_path):
    """台账取价矩阵少一票（closes_for 拿不到）时 nav 会静默踢出该票，必须拦。"""
    env = _green_env(tmp_path)
    (env["data"] / "00" / "000001.csv").unlink()
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    nav = payload["items"][2]["nav_source"]
    assert nav["status"] == qp.FAIL
    assert "000001" in nav["missing"]


def test_baseline_mismatch_fails(tmp_path):
    """外部读数 prev_close 与 CSV 收盘差 >0.2% = 两个基准价，必须 FAIL。"""
    env = _green_env(tmp_path)
    path = env["baseline_dir"] / "price_baseline_20261207.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["rows"][0]["prev_close"] = round(data["rows"][0]["prev_close"] * 1.05, 2)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    base = payload["items"][3]
    assert base["status"] == qp.FAIL and base["mismatched"]


def test_baseline_absent_is_skip(tmp_path):
    env = _green_env(tmp_path)
    (env["baseline_dir"] / "price_baseline_20261207.json").unlink()
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    assert payload["items"][3]["status"] == qp.SKIP
    assert payload["rc"] == 0


# ── 台账本身读不了 / 渲染 ───────────────────────────────────────────────────


def test_ledger_missing_or_empty_fails(tmp_path):
    payload = qp.run(tmp_path / "nope.json", tmp_path / "data")
    assert payload["rc"] == 1 and "台账文件不存在" in payload["error"]
    empty = tmp_path / "empty.json"
    empty.write_text('{"records": []}', encoding="utf-8")
    payload = qp.run(empty, tmp_path / "data")
    assert payload["rc"] == 1 and "没有记录" in payload["error"]


def test_render_contains_three_tables(tmp_path):
    env = _green_env(tmp_path)
    payload = qp.run(env["ledger"], env["data"], baseline_dir=env["baseline_dir"])
    text = qp.render(payload)
    for needle in ("结算日是否交易日", "持仓标的是否停牌", "复权口径是否同源",
                   "nav 同源", "口径与局限"):
        assert needle in text
    assert "2026-12-14" in text and "2026-12-07" in text


def test_board_limit_by_code_segment():
    assert qp.board_limit("600000") == 0.10
    assert qp.board_limit("300014") == 0.20
    assert qp.board_limit("688192") == 0.20
    assert qp.board_limit("830799") == 0.30
