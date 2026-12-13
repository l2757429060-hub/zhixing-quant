"""q-699：日线窄字段完整率审计器的口径与只读性。

测试锁的不是"某天数字"，而是**算法口径**：
* 分母必须是该日有行的文件数（不是全库），否则 12-07 的 23/5192 会被"正常日"稀释；
* "全 0 文件数"是字段级计数，同时单列"窄三连全 0"（amount+turnover+market_cap）；
* 昨日 amount>0、今日 =0 必须判回退，并给 volume×close 推算额作为"丢字段不是零成交"的证据；
* 任何读入异常（缺列/短行/升序）都要报出来，不许静默按"前 N 行当最新"。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts import daily_bar_field_completeness as audit

HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap\n"


def write_bars(root: Path, code: str, rows: list[list[str]]) -> Path:
    path = root / code[:2] / f"{code}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "\n".join(",".join(row) for row in rows) + "\n",
                    encoding="utf-8")
    return path


def make_fixture(root: Path) -> dict[str, Path]:
    """三只文件：两只 12-07 回退成 0，一只正常；12-04 三只都有正 amount。"""
    return {
        "000001": write_bars(root, "000001", [
            ["2026-12-07", "10", "11", "9", "10.5", "1000", "10500", "1.2", "0"],
            ["2026-12-04", "10", "11", "9", "10.2", "1000", "10200", "1.1", "5000"],
        ]),
        "000002": write_bars(root, "000002", [
            ["2026-12-07", "20", "21", "19", "20.5", "2000", "0", "0", "0"],
            ["2026-12-04", "20", "21", "19", "20.2", "2000", "40400", "2.2", "8000"],
        ]),
        "000003": write_bars(root, "000003", [
            ["2026-12-07", "30", "31", "29", "30.5", "3000", "0", "0", "0"],
            ["2026-12-04", "30", "31", "29", "30.2", "3000", "90600", "3.3", "9000"],
        ]),
    }


def test_per_date_counts_use_day_rows_as_denominator(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    assert stats["files_scanned"] == 3
    dates = {entry["date"]: entry for entry in stats["dates"]}
    assert set(dates) == {"2026-12-07", "2026-12-04"}
    day = dates["2026-12-07"]
    assert day["rows"] == 3
    assert day["coverage"] == "3/3"
    assert day["fields"]["amount"]["positive"] == 1
    assert day["fields"]["amount"]["zero"] == 2
    assert day["narrow_all_zero"] == 2
    assert day["fields"]["market_cap"]["zero"] == 3
    assert day["fields"]["volume"]["positive"] == 3
    # 分母是"有行的文件数"，不是全库文件数
    assert day["coverage"] == f"{day['rows']}/{stats['files_scanned']}"


def test_focus_keeps_numerator_and_denominator(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    focus = audit.focus_comparison(stats, ["2026-12-07", "2026-12-04"])
    by_date = {row["date"]: row for row in focus}
    assert by_date["2026-12-07"]["fields"]["amount"]["positive_ratio"] == "1/3"
    assert by_date["2026-12-07"]["fields"]["amount"]["zero_ratio"] == "2/3"
    assert by_date["2026-12-04"]["fields"]["amount"]["zero_ratio"] == "0/3"
    assert by_date["2026-12-07"]["fields"]["amount"]["zero_files"] == [
        "000002.csv", "000003.csv"]


def test_transitions_flag_positive_to_zero_as_regression(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    trans = audit.day_transitions(stats, "2026-12-07", "2026-12-04")
    assert trans["matched_rows"] == 3
    assert trans["counters"]["amount"]["both_positive"] == 1
    assert trans["counters"]["amount"]["positive_to_zero"] == 2
    assert trans["counters"]["market_cap"]["positive_to_zero"] == 3
    regressions = {item["file"]: item for item in trans["amount_regressions"]}
    assert set(regressions) == {"000002.csv", "000003.csv"}
    assert regressions["000002.csv"]["implied_amount"] == pytest.approx(2000 * 20.5)
    assert regressions["000002.csv"]["prev_amount"] == pytest.approx(40400.0)


def test_implied_amount_proves_field_loss_not_zero_turnover(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    day = {entry["date"]: entry for entry in stats["dates"]}["2026-12-07"]
    assert day["implied_amount"]["rows"] == 2
    assert day["implied_amount"]["sum"] == pytest.approx(2000 * 20.5 + 3000 * 30.5)


def test_missing_and_short_rows_are_counted_not_crash(tmp_path):
    path = tmp_path / "00" / "000001.csv"
    path.parent.mkdir(parents=True)
    path.write_text(HEADER + "2026-12-07,10,11,9,10.5,1000\n"
                    "2026-12-04,10,11,9,10.2,1000,10200,1.1,5000\n",
                    encoding="utf-8")
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    day = {entry["date"]: entry for entry in stats["dates"]}["2026-12-07"]
    assert day["fields"]["amount"]["missing"] == 1
    assert day["fields"]["amount"]["non_null"] == 0
    assert day["implied_amount"]["rows"] == 1  # 短行按缺失处理，但仍能识别 volume×close


def test_missing_column_and_ascending_order_reported(tmp_path):
    path = tmp_path / "00" / "000001.csv"
    path.parent.mkdir(parents=True)
    path.write_text("date,open,high,low,close,volume,amount\n"
                    "2026-12-03,10,11,9,10.2,1000,10200\n"
                    "2026-12-04,10,11,9,10.3,1000,10300\n",
                    encoding="utf-8")
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    assert stats["missing_columns"]["00/000001.csv"] == ["turnover", "market_cap"]
    assert stats["ascending_files"] == ["00/000001.csv"]
    assert stats["descending_violations"] == ["00/000001.csv"]
    # 升序文件被报出来；窗口仍按日期集合取最新 2 个，而不是"前 2 行"
    assert [entry["date"] for entry in stats["dates"]] == ["2026-12-04", "2026-12-03"]


def test_write_path_scan_classifies_candidate_fix_points(tmp_path):
    code = tmp_path / "fetcher.py"
    code.write_text(
        "def f(item):\n"
        "    return {'amount': float(item.get('amount', 0)),\n"
        "            'turnover': 0,\n"
        "            'market_cap': 0}\n"
        "df['market_cap'] = 0\n"
        "DAILY_BAR_IDENTITY_COLUMNS = ('open', 'high', 'low', 'close', 'volume')\n"
        "std[c] = pd.to_numeric(std[c], errors='coerce').fillna(0.0)\n",
        encoding="utf-8")
    hits = audit.scan_write_paths([str(code), "no/such/file.py"])
    kinds = {(hit["line"], hit["kind"]) for hit in hits}
    assert (3, "narrow_zero") in kinds       # turnover
    assert (4, "narrow_zero") in kinds       # market_cap
    assert (5, "narrow_zero") in kinds       # 整列赋值
    assert (6, "identity_contract") in kinds
    assert (7, "zero_fill") in kinds
    assert any(hit["kind"] == "missing_file" for hit in hits)


def test_real_writers_still_have_zero_hardcodes():
    """真实写入路径的只读体检：修掉这些硬编码前，审计必须报得出来。"""
    hits = audit.scan_write_paths([
        "utils/tdx_fetcher.py", "utils/kline_schema.py"])
    tdx = [hit for hit in hits if hit["path"] == "utils/tdx_fetcher.py"
           and hit["kind"] == "narrow_zero"]
    assert len(tdx) >= 3
    assert any(hit["text"].startswith("'market_cap': 0") for hit in tdx)
    assert any(hit["kind"] == "identity_contract" for hit in hits)


def test_render_markdown_carries_ratios_and_candidates(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    focus = audit.focus_comparison(stats, ["2026-12-07", "2026-12-04"])
    trans = audit.day_transitions(stats, "2026-12-07", "2026-12-04")
    hits = audit.scan_write_paths(["utils/tdx_fetcher.py"])
    markdown = audit.render_markdown(stats, focus, trans, hits)
    assert "1/3" in markdown and "2/3" in markdown
    assert "amount 回退明细（2 只" in markdown
    assert "utils/tdx_fetcher.py:357" in markdown
    assert "## 结论" in markdown


def test_findings_are_derived_from_counts(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=2, head_rows=5)
    focus = audit.focus_comparison(stats, ["2026-12-07", "2026-12-04"])
    trans = audit.day_transitions(stats, "2026-12-07", "2026-12-04")
    findings = "\n".join(audit.build_findings(stats, focus, trans))
    assert "1/3" in findings          # amount>0 的比例
    assert "2/3" in findings          # amount=0 的比例
    assert "丢字段不是零成交" in findings
    assert "2/3" in findings and "回退" in findings


def test_findings_report_absent_focus_date_honestly(tmp_path):
    make_fixture(tmp_path)
    stats = audit.scan_daily_files(tmp_path, ["00"], days=1, head_rows=5)
    focus = audit.focus_comparison(stats, ["2030-01-01"])
    findings = "\n".join(audit.build_findings(stats, focus, None))
    assert "没有行" in findings and "无法给结论" in findings


def test_main_is_readonly_and_writes_outputs(tmp_path, capsys):
    paths = make_fixture(tmp_path)
    before = {code: hashlib.sha256(path.read_bytes()).hexdigest()
              for code, path in paths.items()}
    md = tmp_path / "report.md"
    js = tmp_path / "report.json"
    rc = audit.main([
        "--data-dir", str(tmp_path), "--subdirs", "00",
        "--days", "2", "--head-rows", "5",
        "--out-md", str(md), "--out-json", str(js),
    ])
    assert rc == audit.EXIT_OK
    after = {code: hashlib.sha256(path.read_bytes()).hexdigest()
             for code, path in paths.items()}
    assert before == after  # 只读：行情文件一字节不动
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["files_scanned"] == 3
    assert payload["transitions"]["counters"]["amount"]["positive_to_zero"] == 2
    assert "2026-12-07" in md.read_text(encoding="utf-8")
    capsys.readouterr()


def test_empty_data_dir_returns_no_data(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    rc = audit.main(["--data-dir", str(empty), "--subdirs", "00", "--days", "2"])
    assert rc == audit.EXIT_NO_DATA
    assert "没有日线 CSV" in capsys.readouterr().err


@pytest.mark.parametrize("token,expected", [
    ("", None), (" nan ", None), ("None", None), ("n/a", None),
    ("0", 0.0), ("0.0", 0.0), ("-1.5", -1.5), ("1e3", 1000.0), ("inf", None),
    ("bad", None), (None, None),
])
def test_parse_number_tokens(token, expected):
    assert audit.parse_number(token) == expected
