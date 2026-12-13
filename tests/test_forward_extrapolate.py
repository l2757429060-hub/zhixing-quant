"""tests/test_forward_extrapolate.py — forward 六个月外推口径（q-149）

守五件事：
1. 台账为空 / 只有补录 / 只有白标签 → `NO_BASELINE` rc=2，不许硬编一个「0 条有效但有结论」；
2. 单条有效记录：窗口 = 首条 + 6 个月，走满才出区间，区间两端由锚点算出来（数字可复算）；
3. 没走满 6 个月：只报窗口与进度百分比，**不宣布结论**（这是 q-149 的硬口径）；
4. 缺日/断更：按 forward_continuity 的签名 `gap:<起>~<止>` 显式跳过并写出原因，覆盖率里扣掉；
5. 打平点自检：净 @打平点 必须是 0，被人改了口径就 FAIL 而不是照常出数。

全部走 tmp 台账 / tmp 锚点，不读真实台账（多路 tick 同时跑，真实台账随时在变）。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_extrapolate_under_test",
                                               ROOT / "scripts" / "forward_extrapolate.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

#: 测试用锚点：年换手 10、净 alpha 5%（16bp 假设）→ 打平点必须是 16 + 5%/10 = 66bp
#: （自检会拦下不匹配的组合，所以这里不能用「随手写个数」当打平点）。
#: 毛年化 = 0.05 + 10×16bp = 6.6%；半年 = 3.3%；成本 @16bp 半年 = 0.8% → 净 2.5%；
#: 成本 @66bp 半年 = 3.3% → 净 0.0%（打平点自检 PASS）。
ANCHOR = {"meta": {"run_at": "2026-12-06T15:34:17+08:00"},
          "alpha": {"alpha_annual": 0.05, "t_stat": 0.3},
          "cost": {"turnover_sum": 10.0, "current_cost_bp": 16.0, "breakeven_bp": 66.0},
          "rebalance_variants": []}


def _write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _anchor(tmp_path: Path) -> Path:
    return _write(tmp_path / "alpha.json", ANCHOR)


def _rec(day: str, *, backfill: int = 0, predicted_at: str | None = None,
         consensus: int = 3) -> dict:
    """一条台账记录：默认当日 22:30 落盘（backfill=0 且时间戳合法 = forward_eligible）。"""
    return {
        "trade_date": day,
        "predicted_at": predicted_at or f"{day}T22:30:05+08:00",
        "backfill": backfill,
        "predictions_status": "ok",
        "predictions": {"consensus": [{"code": f"60000{i}"} for i in range(consensus)], "matched": []},
        "data_cutoff": {"archive_generated_at": f"{day}T21:58:00+08:00"},
    }


def _main_json(argv) -> tuple[int, dict]:
    """跑 main(--json) 并取回它打到 stdout 的 JSON。"""
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = fx.main(argv)
    text = buf.getvalue().strip()
    return code, (json.loads(text.splitlines()[-1]) if text else {})


def test_empty_ledger_is_no_baseline(tmp_path):
    """空台账：没有基线就 rc=2 且明确说「无从谈起」，不许给 0 条有效配一个结论。"""
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json", {"records": []})),
                            "--anchor-alpha", str(_anchor(tmp_path)),
                            "--now", "2026-12-07", "--json"])
    assert code == 2
    assert out["state"] == "NO_BASELINE"
    assert out["split"]["total"] == 0
    assert "无从谈起" in out["reason"]
    assert out["promotion_allowed"] is False


def test_backfill_only_ledger_is_no_baseline(tmp_path):
    """只有补录（backfill=1）：补录不算前瞻，仍是无基线。"""
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json",
                                               {"records": [_rec("2026-12-04", backfill=1)]})),
                            "--anchor-alpha", str(_anchor(tmp_path)),
                            "--now", "2026-12-07", "--json"])
    assert code == 2 and out["state"] == "NO_BASELINE"
    assert out["split"] == {"total": 1, "valid": 0, "backfill": 1, "mislabelled": 0}


def test_whitelabel_record_is_not_forward(tmp_path):
    """backfill=0 但 predicted_at 晚于 trade_date = 标签异常，不能拿来当基线（12-04 那条就是）。"""
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json", {"records": [
        _rec("2026-12-04", predicted_at="2026-12-05T21:53:20+08:00")]})),
        "--anchor-alpha", str(_anchor(tmp_path)), "--now", "2026-12-07", "--json"])
    assert code == 2 and out["state"] == "NO_BASELINE"
    assert out["split"]["mislabelled"] == 1


def test_two_segments_numbers_are_reproducible(tmp_path):
    """单条有效记录 + 窗口走满：两段数字与手算一致（半年毛 3.3%、净 2.5%/0.0%）。"""
    records = [_rec("2026-06-01")]
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json", {"records": records})),
                            "--anchor-alpha", str(_anchor(tmp_path)),
                            "--now", "2026-12-02", "--json"])
    assert code == 0 and out["state"] == "COMPLETE"
    assert out["window"] == {"start": "2026-06-01", "end": "2026-12-01",
                             "covered_end": "2026-12-01"}
    seg = out["segments"]
    assert abs(seg["gross_annual"] - 0.066) < 1e-9
    assert abs(seg["gross_window"] - 0.033) < 1e-9
    row_assumed, row_break = seg["rows"]
    assert (row_assumed["bp"], round(row_assumed["cost"], 6), round(row_assumed["net"], 6)) == (16.0, 0.008, 0.025)
    assert (row_break["bp"], round(row_break["cost"], 6), round(row_break["net"], 6)) == (66.0, 0.033, 0.0)
    assert "区间" in out["conclusion"] and "promotion_allowed=false" in out["conclusion"]


def test_breakeven_selfcheck_fails_when_anchor_inconsistent(tmp_path):
    """把打平点写成 30bp（与净 alpha / 换手不匹配）：必须 FAIL，不许照常出区间。"""
    bad = dict(ANCHOR, cost={"turnover_sum": 10.0, "current_cost_bp": 16.0, "breakeven_bp": 30.0})
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json", {"records": [_rec("2026-06-01")]})),
                            "--anchor-alpha", str(_write(tmp_path / "b.json", bad)),
                            "--now", "2026-12-02", "--json"])
    assert code == 3
    assert out["state"] != "COMPLETE"
    assert "口径校验 FAIL" in out["conclusion"]
    assert "打平点口径自检不过" in out["reason"]


def test_in_progress_reports_pct_without_conclusion(tmp_path, capsys):
    """窗口只走一半：只报窗口与进度百分比，不宣布结论（q-149 硬口径）。"""
    ledger = _write(tmp_path / "l.json", {"records": [_rec("2026-06-01")]})
    code = fx.main(["--ledger", str(ledger), "--anchor-alpha", str(_anchor(tmp_path)),
                    "--now", "2026-09-01"])
    out = capsys.readouterr().out
    assert code == 0
    assert "IN_PROGRESS" in out
    assert "2026-06-01 ~ 2026-12-01" in out
    assert "进度 49.7" in out or "进度 50" in out  # 92/183 天
    assert "结论：未满 6 个月：不宣布结论" in out
    assert "区间" not in out


def test_gap_signature_is_skipped_with_reason(tmp_path, capsys):
    """台账在窗口中间断 2 个交易日：按 gap:<起>~<止> 显式跳过，覆盖率扣掉这两天。"""
    records = [_rec("2026-06-01"), _rec("2026-06-02"),
               _rec("2026-06-05"),  # 6-03、6-04 缺日
               _rec("2026-06-08")]
    ledger = _write(tmp_path / "l.json", {"records": records})
    code = fx.main(["--ledger", str(ledger), "--anchor-alpha", str(_anchor(tmp_path)),
                    "--now", "2026-06-30"])
    out = capsys.readouterr().out
    assert code == 0
    assert "gap:2026-06-03~2026-06-04" in out
    assert "跳过" in out and "没有 forward_eligible 记录" in out
    assert "台账覆盖" in out


def test_coverage_counts_only_valid_days(tmp_path):
    """覆盖率 = 有效日/交易日：补录日与缺日都不进分子。"""
    records = [_rec("2026-06-01"), _rec("2026-06-02", backfill=1), _rec("2026-06-03")]
    code, out = _main_json(["--ledger", str(_write(tmp_path / "l.json", {"records": records})),
                            "--anchor-alpha", str(_anchor(tmp_path)),
                            "--now", "2026-12-07", "--json"])
    assert code == 0
    assert out["valid_days"] == 2, "6-02 是补录，不进分子"
    assert out["coverage"] == round(2 / out["n_days"] * 100, 2)


def test_report_marks_promotion_allowed_false(tmp_path):
    """报告必须写 promotion_allowed=false，且 NO_BASELINE 时也要落盘（口径就位这件事本身要留痕）。"""
    ledger = _write(tmp_path / "l.json", {"records": []})
    report = tmp_path / "r.md"
    code = fx.main(["--ledger", str(ledger), "--anchor-alpha", str(_anchor(tmp_path)),
                    "--now", "2026-12-07", "--write", "--report", str(report)])
    assert code == 2
    text = report.read_text(encoding="utf-8")
    assert "promotion_allowed=false" in text
    assert "NO_BASELINE" in text
    assert "口径边界" in text


def test_add_months_clamps_to_month_end():
    """月底对齐：1-31 + 1 个月 = 2-28（平年），不是 3-03。"""
    assert fx.add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert fx.add_months(date(2026, 6, 1), 6) == date(2026, 12, 1)
    assert fx.add_months(date(2026, 12, 15), 2) == date(2027, 2, 15)
