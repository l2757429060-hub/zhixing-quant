"""tests/test_forward_price_baseline_prep.py — 基准价预置的口径钉子（q-603）

验收（抄队列，不放宽）：
    ① 产出文件非空、价格 > 0、code 与当日候选一致；
    ② 脚本可重跑且两次输出逐位相同（幂等）；
    ③ 单测覆盖「缺价 code 记 null 不填 0」与「幂等」各 1 例。
本文件把 ①②③ 都做成可重复的断言，另外钉住「隔日行情不许冒充当日收盘」这条闸。

全程不碰网络、不碰真实 data/forward：行情用合成响应，落盘走 tmp_path。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "forward_price_baseline_prep", ROOT / "scripts" / "forward_price_baseline_prep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fbp = _load()


def _line(code: str, close: str, prev: str, ts: str = "20261207150003") -> str:
    """合成一行腾讯行情：只填 [1] 名称 / [2] 代码 / [3] 当前价 / [4] 昨收 / [30] 时间戳。"""
    seg = [""] * 31
    seg[0] = f'v_sz{code}="51'
    seg[1] = f"票{code}"
    seg[2] = code
    seg[3] = close
    seg[4] = prev
    seg[30] = ts
    return "~".join(seg) + '";'


def _body(pairs: list[tuple[str, str, str]]) -> str:
    return "\n".join(_line(*p) for p in pairs)


# --- ③ 缺价记 null，不填 0 ----------------------------------------------------

def test_missing_price_is_null_not_zero():
    """行情给 0 / 空 / 整行缺失 → close=None。落 0 会让下游算出 -100% 的假收益。"""
    body = _body([("000001", "12.18", "12.19"),
                  ("000002", "0", "9.90"),        # 停牌/无成交，报 0
                  ("000003", "", "8.80")])        # 空串
    quotes = fbp.parse_response(body)
    assert quotes["000001"]["close"] == 12.18 and quotes["000001"]["prev_close"] == 12.19
    assert quotes["000002"]["close"] is None, "0 必须当缺失，不许当价格"
    assert quotes["000003"]["close"] is None
    assert "000004" not in quotes, "整行缺失（没取到）的票不该出现在 quotes 里"

    payload = fbp.build_payload(["000001", "000002", "000003", "000004"], quotes,
                                "2026-12-07", "2026-12-07T15:55:00+08:00")
    by_code = {r["code"]: r for r in payload["rows"]}
    assert by_code["000002"]["close"] is None and by_code["000004"]["close"] is None
    assert by_code["000004"]["quote_ts"] is None
    assert payload["missing_codes"] == ["000002", "000003", "000004"]
    assert payload["priced_codes"] == 1 and payload["universe_codes"] == 4
    # JSON 里必须是 null（不是 0、不是 "0"）
    assert '"close": null' in fbp.dump(payload)
    assert '"close": 0' not in fbp.dump(payload)


# --- ② 幂等：两次输出逐位相同 ------------------------------------------------

def test_write_is_bit_identical_on_rerun(tmp_path):
    """同一交易日同一批价格重跑：文件一个字节都不变（collected_at 保留首采时间）。"""
    path = tmp_path / "price_baseline_20261207.json"
    quotes = fbp.parse_response(_body([("000001", "12.18", "12.19"), ("000002", "9.5", "9.4")]))
    codes = ["000001", "000002"]

    first = fbp.build_payload(codes, quotes, "2026-12-07", "2026-12-07T15:55:00+08:00")
    assert fbp.write_idempotent(path, first)[0] == "written"
    bytes1 = path.read_bytes()

    second = fbp.build_payload(codes, quotes, "2026-12-07", "2026-12-07T18:30:00+08:00")
    action, _ = fbp.write_idempotent(path, second)
    assert action == "idempotent", "价格没变却重写了文件，幂等破了"
    assert path.read_bytes() == bytes1, "两次输出不是逐位相同"
    assert json.loads(bytes1)["collected_at"] == "2026-12-07T15:55:00+08:00", "首采时间应保留"


def test_price_change_does_rewrite(tmp_path):
    """反向证据：价格真的变了（盘中跑过一次）就必须覆盖写，不能被幂等挡死。"""
    path = tmp_path / "b.json"
    codes = ["000001"]
    p1 = fbp.build_payload(codes, fbp.parse_response(_body([("000001", "12.10", "12.19")])),
                           "2026-12-07", "2026-12-07T10:00:00+08:00")
    assert fbp.write_idempotent(path, p1)[0] == "written"
    p2 = fbp.build_payload(codes, fbp.parse_response(_body([("000001", "12.18", "12.19")])),
                           "2026-12-07", "2026-12-07T15:55:00+08:00")
    assert fbp.write_idempotent(path, p2)[0] == "written"
    assert json.loads(path.read_text(encoding="utf-8"))["rows"][0]["close"] == 12.18


# --- ① 码表与候选一致 / 隔日行情不许冒充 --------------------------------------

def test_check_existing_rejects_code_table_drift_and_zero_price(tmp_path, capsys):
    """--check 必须按「候选顺序逐位一致」判；0 价/缺字段一律判失败（rc=2）。"""
    path = tmp_path / "b.json"
    quotes = fbp.parse_response(_body([("000001", "12.18", "12.19")]))
    good = fbp.build_payload(["000001"], quotes, "2026-12-07", "2026-12-07T15:55:00+08:00")
    assert fbp.write_idempotent(path, good)[0] == "written"
    assert fbp.check_existing(path, ["000001"]) == 0

    assert fbp.check_existing(path, ["000001", "000002"]) == 2, "候选多一只也算不一致"
    bad = dict(good)
    bad["rows"] = [dict(good["rows"][0], close=0)]
    path.write_text(fbp.dump(bad), encoding="utf-8")
    assert fbp.check_existing(path, ["000001"]) == 2, "0 价必须判失败"
    assert "CHECK_FAIL" in capsys.readouterr().out


def test_quote_date_mismatch_aborts(monkeypatch, tmp_path, capsys):
    """行情时间戳是别的日子（上午取到昨日收盘）时不许落盘——隔日价不能冒充当日收盘。"""
    monkeypatch.setattr(fbp, "collect_quotes",
                        lambda codes, fetch=fbp.fetch_batch:
                        fbp.parse_response(_line("000001", "12.18", "12.19",
                                                 ts="20261204150000")))
    rc = fbp.main(["--trade-date", "2026-12-07", "--universe", "1",
                   "--out", str(tmp_path / "x.json")])
    assert rc == 1
    assert not (tmp_path / "x.json").exists()
    assert "不符" in capsys.readouterr().err


# --- ④ q-634：码表 = 300 池 ∪ 当日生产归档 consensus ---------------------------

def _archive(selections: Path, name: str, codes: list[str], *,
             guards_skipped: bool = False, synthetic: bool = False) -> Path:
    """造一只归档目录（只写 selection.json 的 consensus/stats 字段）。"""
    selections.mkdir(parents=True, exist_ok=True)
    folder = selections / name
    folder.mkdir(parents=True, exist_ok=False)
    payload = {"consensus": [{"code": c, "name": f"票{c}"} for c in codes]}
    if guards_skipped:
        payload["stats"] = {"guards_skipped": True}
    if synthetic:
        payload["synthetic_data"] = True
        payload["evaluation_metadata"] = {"synthetic": True}
    (folder / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return folder


def test_union_keeps_pool_order_and_appends_archive_only_codes():
    """并集：池序不动，归档里池外的码按 consensus 顺序追加；重复码只留一次。"""
    pool = ["000001", "600000"]
    archive = ["600000", "300750", "688111", "300750"]
    assert fbp.union_codes(pool, archive) == ["000001", "600000", "300750", "688111"]


def test_latest_archive_skips_fixtures_and_ignores_other_dates(tmp_path):
    """取当日目录名最新的**生产**归档；夹具跳过、别的日期不认。"""
    _archive(tmp_path, "2026-12-07_150000_000001", ["000002"], guards_skipped=True)
    _archive(tmp_path, "2026-12-07_210000_000003", ["000001"])
    _archive(tmp_path, "2026-12-07_223001_000002", ["300750", "688111"])
    _archive(tmp_path, "2026-12-06_223001_000004", ["600000"])
    path, skipped = fbp.latest_production_archive("2026-12-07", tmp_path)
    assert path.name == "2026-12-07_223001_000002"
    assert skipped == [("2026-12-07_150000_000001", "guards_skipped")]
    assert fbp.archive_consensus_codes(path) == ["300750", "688111"]


def test_archive_skip_reason_matches_q623_checker(tmp_path):
    """夹具判据必须与 scripts/baseline_vs_selection_check.py 同判，两份实现不许漂移。"""
    spec = importlib.util.spec_from_file_location(
        "baseline_vs_selection_check", ROOT / "scripts" / "baseline_vs_selection_check.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)

    normal = _archive(tmp_path, "2026-12-07_223001_000001", ["000001"])
    fixture = _archive(tmp_path, "2026-12-07_223001_000002", ["000002"], guards_skipped=True)
    synth = _archive(tmp_path, "2026-12-07_223001_000003", ["000003"], synthetic=True)
    for folder, want in ((normal, ""), (fixture, "guards_skipped"), (synth, "synthetic")):
        assert fbp.archive_skip_reason(folder) == want
        assert checker.archive_skip_reason(folder) == want


def test_missing_archive_requires_flag_aborts(monkeypatch, tmp_path, capsys):
    """--require-archive 且当日归档没落盘：rc=1、不落盘（15:52 的 300 池版本不许当最终版）。"""
    monkeypatch.setattr(fbp, "load_universe_codes", lambda n=300, data_dir="data": ["000001"])
    monkeypatch.setattr(fbp, "collect_quotes",
                        lambda codes, fetch=fbp.fetch_batch:
                        fbp.parse_response(_body([("000001", "12.18", "12.19")])))
    out = tmp_path / "x.json"
    rc = fbp.main(["--trade-date", "2026-12-07", "--selections-dir", str(tmp_path / "sel"),
                   "--require-archive", "--out", str(out)])
    assert rc == 1
    assert not out.exists()
    assert "归档还没落盘" in capsys.readouterr().err


def test_main_unions_archive_and_records_meta(monkeypatch, tmp_path, capsys):
    """归档在 → 总码数 = 池 + 归档新码，payload 记清 pool/archive_added/archive_id。"""
    sel = tmp_path / "sel"
    _archive(sel, "2026-12-07_223001_000002", ["300750", "000001"])   # 000001 池内
    monkeypatch.setattr(fbp, "load_universe_codes", lambda n=300, data_dir="data": ["000001"])
    monkeypatch.setattr(fbp, "collect_quotes",
                        lambda codes, fetch=fbp.fetch_batch:
                        fbp.parse_response(_body([("000001", "12.18", "12.19"),
                                                  ("300750", "201.5", "199.0")])))
    out = tmp_path / "x.json"
    assert fbp.main(["--trade-date", "2026-12-07", "--selections-dir", str(sel),
                     "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert [r["code"] for r in payload["rows"]] == ["000001", "300750"]
    assert payload["universe_codes"] == 2
    assert payload["pool_codes"] == 1 and payload["archive_added_codes"] == 1
    assert payload["archive_id"] == "2026-12-07_223001_000002"
    assert "归档补 1" in capsys.readouterr().out


def test_check_existing_rejects_pool_only_file_when_archive_required(tmp_path, capsys):
    """文件只按 300 池生成（archive_id=null）时，--require-archive 必须判失败。"""
    path = tmp_path / "b.json"
    quotes = fbp.parse_response(_body([("000001", "12.18", "12.19"),
                                       ("300750", "201.5", "199.0")]))
    pool_only = fbp.build_payload(["000001"], quotes, "2026-12-07",
                                  "2026-12-07T15:55:00+08:00", pool_size=1, archive_id=None)
    assert fbp.write_idempotent(path, pool_only)[0] == "written"
    assert fbp.check_existing(path, ["000001", "300750"], require_archive=True,
                              archive_id="2026-12-07_223001_000002") == 2

    with_archive = fbp.build_payload(["000001", "300750"], quotes, "2026-12-07",
                                     "2026-12-07T22:31:00+08:00", pool_size=1,
                                     archive_id="2026-12-07_223001_000002")
    assert fbp.write_idempotent(path, with_archive)[0] == "written"
    assert fbp.check_existing(path, ["000001", "300750"], require_archive=True,
                              archive_id="2026-12-07_223001_000002") == 0
    assert "CHECK_OK" in capsys.readouterr().out
