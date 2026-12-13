"""scripts/forward_score.py 的端到端冒烟：临时数据目录 + 临时台账，不碰真实仓库数据。"""
from __future__ import annotations

import importlib.util
import json

import pandas as pd

from utils.csv_manager import CSVManager

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _load_cli():
    path = ROOT / "scripts" / "forward_score.py"
    spec = importlib.util.spec_from_file_location("forward_score_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_data_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rows = [
        {"date": f"2026-12-{d:02d}", "open": 10.0, "high": 11.0, "low": 9.5,
         "close": 10.0 + i, "volume": 1000, "amount": 1e7, "turnover": 1.0, "market_cap": 1e10}
        for i, d in enumerate(range(7, 19))
    ]
    path = CSVManager(str(data)).get_stock_path("000001")
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")
    ledger_dir = data / "reports" / "forward_ledger"
    ledger_dir.mkdir(parents=True)
    record = {
        "record_type": "daily_forecast_snapshot",
        "trade_date": "2026-12-06",
        "predicted_at": "2026-12-06T22:30:00+08:00",
        "backfill": 0,
        "data_cutoff": {"signal_date": "2026-12-06",
                        "archive_generated_at": "2026-12-06T21:58:53+08:00",
                        "data_as_of": "2026-12-06"},
        "model_fingerprint": {"fingerprint": "fp-cli"},
        "predictions": {"consensus": [{"rank": 1, "code": "000001", "name": "测试票"}], "matched": []},
    }
    (ledger_dir / "daily_snapshots.json").write_text(
        json.dumps({"version": 1, "records": [record]}, ensure_ascii=False), encoding="utf-8"
    )
    return data


def test_cli_scores_and_writes_files(tmp_path, capsys):
    data = _make_data_dir(tmp_path)
    cli = _load_cli()
    md, js = tmp_path / "score.md", tmp_path / "score.json"
    rc = cli.main(["--data-dir", str(data), "--horizons", "5", "--out-md", str(md), "--out-json", str(js)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "records=1" in out and "5日" in out

    md_text = md.read_text(encoding="utf-8")
    assert "| 5 日 | 1 | 1 |" in md_text and "不构成收益承诺" in md_text

    payload = json.loads(js.read_text(encoding="utf-8"))
    block = payload["by_horizon"]["5"]
    assert block["n_snapshots"] == 1 and block["n_with_realized"] == 1
    assert block["realized_net_avg"] is not None


def test_cli_returns_2_when_ledger_missing(tmp_path, capsys):
    cli = _load_cli()
    rc = cli.main(["--data-dir", str(tmp_path / "none"), "--out-md", str(tmp_path / "m.md")])
    assert rc == 2
    assert "NOT_FOUND" in capsys.readouterr().out
