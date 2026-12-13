"""q-701：全池日线 CSV 结构普查器的口径与只读性。

锁的是**判定口径**，不是某次真实数字：
* 表头必须逐字节等于契约（BOM 不算内容，剥掉后再比）；
* 短行/宽行按"相对表头列数"判，不许用固定 9 来掩盖表头本身错了；
* 非 UTF-8 不算坏文件，但必须报出回退编码；BOM 单独计数；
* 空行、非法日期、重复日期、排序（倒/升/混合）各自独立计数；
* 行数分布给 min/median/max，0 行文件单列；
* 扫描全程只读：不新增/删除文件，不改 mtime。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts import daily_csv_schema_census as census

HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap\n"
ROW = "2026-12-04,10.0,11.0,9.0,10.5,1000,10500.0,1.2,5000.0\n"


def write_csv(root: Path, rel: str, body: str, encoding: str = "utf-8") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding=encoding)
    return path


def test_header_contract_and_variants(tmp_path):
    write_csv(tmp_path, "00/000001.csv", HEADER + ROW)
    write_csv(tmp_path, "60/600000.csv", "date,open,high,low,close,volume,amount,turnover\n2026-12-04,1,1,1,1,1,1,1\n")
    result = census.summarize([census.scan_file(p, tmp_path) for p in census._iter_paths(tmp_path)])
    assert result["files"] == 2
    assert result["header_ok"] == 1 and result["header_bad"] == 1
    assert result["header_variants"][0]["count"] == 1
    assert result["header_cols"] == {9: 1, 8: 1}
    assert result["top"]["header_bad"][0]["cols"] == 8


def test_short_and_wide_rows_counted_against_header(tmp_path):
    body = HEADER + ROW
    body += "2026-12-03,10,11,9,10.5,1000,10500,1.2\n"          # 8 列 → 短行
    body += ROW.strip() + ",extra\n"                             # 10 列 → 宽行
    body += "2026-12-01,10,11,9,10.5,1000,10500,1.2,5000\n"      # 正常
    c = census.scan_file(write_csv(tmp_path, "00/000002.csv", body), tmp_path)
    assert c.rows == 4  # 数据行按"非空"计，坏列型也算行，只是单独计数
    assert c.short_rows == 1 and c.wide_rows == 1
    assert c.samples["short"][0].startswith("L3")
    assert c.samples["wide"][0].startswith("L4")


def test_bom_stripped_before_header_compare(tmp_path):
    path = tmp_path / "30" / "300001.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(census.BOM + (HEADER + ROW).encode("utf-8"))
    c = census.scan_file(path, tmp_path)
    assert c.bom is True
    assert c.encoding == "utf-8-bom"
    assert c.header_ok is True
    assert c.rows == 1


def test_non_utf8_falls_back_to_gb18030(tmp_path):
    body = HEADER + "2026-12-04,10,11,9,10.5,1000,10500,1.2,5000,备注\n"
    path = tmp_path / "68" / "688001.csv"
    path.parent.mkdir(parents=True)
    path.write_bytes(body.encode("gb18030"))
    c = census.scan_file(path, tmp_path)
    assert c.encoding == "gb18030"
    assert c.rows == 1
    assert c.wide_rows == 1


def test_blank_lines_counted_not_rows(tmp_path):
    body = HEADER + ROW + "\n" + "   \n" + ROW
    c = census.scan_file(write_csv(tmp_path, "00/000003.csv", body), tmp_path)
    assert c.rows == 2
    assert c.blank_lines == 2  # 纯空行 + 空白行各一条
    assert len(c.samples["blank"]) == 2


def test_bad_and_duplicate_dates(tmp_path):
    body = HEADER
    body += "2026/12/04,1,1,1,1,1,1,1,1\n"       # 分隔符错
    body += "2026-13-01,1,1,1,1,1,1,1,1\n"       # 日历上不存在
    body += ROW                                   # 2026-12-04
    body += ROW                                   # 重复
    c = census.scan_file(write_csv(tmp_path, "00/000004.csv", body), tmp_path)
    assert c.bad_dates == 2
    assert c.rows == 4  # 坏日期行也算数据行，但单独计数
    assert c.duplicate_dates == 1
    assert c.first_date == "2026-12-04"


def test_date_order_desc_asc_mixed(tmp_path):
    desc = HEADER + "2026-12-04,1,1,1,1,1,1,1,1\n2026-12-03,1,1,1,1,1,1,1,1\n"
    asc = HEADER + "2026-12-03,1,1,1,1,1,1,1,1\n2026-12-04,1,1,1,1,1,1,1,1\n"
    mixed = HEADER + "2026-12-04,1,1,1,1,1,1,1,1\n2026-12-02,1,1,1,1,1,1,1,1\n2026-12-03,1,1,1,1,1,1,1,1\n"
    orders = []
    for i, body in enumerate((desc, asc, mixed)):
        orders.append(census.scan_file(
            write_csv(tmp_path, f"00/00000{i}.csv", body), tmp_path).date_order)
    assert orders == ["desc", "asc", "mixed"]


def test_row_count_distribution_and_empty_files(tmp_path):
    for i, n in enumerate((0, 1, 3, 500)):
        body = HEADER + "".join(
            f"2026-12-{d + 1:02d},1,1,1,1,1,1,1,1\n" for d in range(min(n, 30))
        )
        write_csv(tmp_path, f"00/{i:06d}.csv", body)
    summary = census.summarize(
        [census.scan_file(p, tmp_path) for p in census._iter_paths(tmp_path)])
    assert summary["rows"]["min"] == 0
    assert summary["rows"]["max"] >= 30
    assert summary["rows"]["median"] == 2.0
    assert summary["row_buckets"]["0"] == 1
    assert summary["empty_files"] == ["00/000000.csv"]


def test_scan_is_read_only(tmp_path):
    for rel in ("00/000001.csv", "60/600000.csv"):
        write_csv(tmp_path, rel, HEADER + ROW)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    censuses = [census.scan_file(p, tmp_path) for p in census._iter_paths(tmp_path)]
    after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    assert before == after
    assert len(censuses) == 2


def test_cli_exit_codes_and_json(tmp_path, capsys):
    assert census.main(["--data-dir", str(tmp_path / "nope"), "--json"]) == census.EXIT_NO_DATA
    write_csv(tmp_path, "00/000001.csv", HEADER + ROW)
    assert census.main(["--data-dir", str(tmp_path), "--json"]) == census.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"] == 1 and payload["header_ok"] == 1
    out_md = tmp_path / "out.md"
    assert census.main(["--data-dir", str(tmp_path), "--out-md", str(out_md)]) == census.EXIT_OK
    assert "表头：契约一致 1" in out_md.read_text(encoding="utf-8")
