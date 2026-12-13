"""sidechain picks 换手口径字段的单测（q-788）。

核查面：`reconcile()` 除了自报 `turnover_vs_prev`，还要把**分母口径**（`turnover_denominator`）
和**分母条数**（`turnover_prev_n`）一起落盘，且取值必须与 q-782 的独立推导器 `ops/picks_turnover.py`
逐位一致——此前 picks 里只有一个比值，名单不满 TOP_N 时分母是哪一种全靠注释猜（q-782 证据）。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import picks_turnover as pto  # noqa: E402
from strategy_lab import sidechain_runner as runner  # noqa: E402


def _rows(codes: list[str]) -> list[dict]:
    return [{"code": c, "score": 1.0 - i / 1000} for i, c in enumerate(codes)]


def test_denominator_fields_match_q782_deriver():
    """7 名 → 5 名、对称差 4：分母字段=prev、条数=7，比值与 q-782 推导器逐位相同。"""
    prev = _rows([f"60000{i}" for i in range(1, 8)])
    cur = _rows(["600001", "600002", "600003", "600004", "600009"])
    rec = runner.reconcile(cur, cur, prev)

    assert rec["turnover_denominator"] == "prev"
    assert rec["turnover_prev_n"] == 7
    assert rec["turnover_vs_prev"] == round(4 / 7, 4)
    derived = pto.derive([r["code"] for r in prev], [r["code"] for r in cur], "prev")
    assert (derived["numerator"], derived["denominator"]) == (4, 7)
    assert rec["turnover_vs_prev"] == round(derived["value"], 4)


def test_denominator_is_prev_not_parity_top_n():
    """名单只有 5 名时，prev 口径与 parity top_n=30 口径必须读出差值（同一对称差 2）。"""
    prev = _rows([f"60000{i}" for i in range(1, 6)])
    cur = _rows(["600001", "600002", "600003", "600010", "600011"])
    rec = runner.reconcile(cur, cur, prev)
    assert rec["turnover_prev_n"] == 5
    assert rec["turnover_vs_prev"] == round(4 / 5, 4)
    by_top_n = pto.derive([r["code"] for r in prev], [r["code"] for r in cur], "top_n", 30)
    assert by_top_n["value"] != rec["turnover_vs_prev"]


def test_legacy_reconciliation_reads_as_prev():
    """旧格式（q-788 之前落盘，没有两个新字段）按 prev 兼容读出，不炸、不静默改口径。"""
    legacy = {"turnover_vs_prev": 0.2857, "prev_picks_date": "2026-12-03"}
    assert runner.turnover_denominator_of(legacy) == "prev"
    assert runner.turnover_prev_n_of(legacy) is None
    assert runner.turnover_denominator_of(None) == "prev"
    # 已知口径照读；拼错/未登记的值退回默认，不让笔误变成另一种算法
    assert runner.turnover_denominator_of({"turnover_denominator": "top_n"}) == "top_n"
    assert runner.turnover_denominator_of({"turnover_denominator": "topn"}) == "prev"


def test_no_prev_list_keeps_fields_null_without_dividing():
    """第一份 picks（没有上一份名单）：比值为 null，两个字段也 null，不出现除零。"""
    top = _rows(["600001", "600002"])
    rec = runner.reconcile(top, top, None)
    assert rec["turnover_vs_prev"] is None
    assert rec["turnover_denominator"] is None
    assert rec["turnover_prev_n"] is None
    assert runner.turnover_denominator_of(rec) == "prev"


def test_empty_current_list_is_full_turnover_not_crash():
    """当日无名单（blocked）：对称差=上一份全部，分母仍取上一份条数。"""
    prev = _rows([f"60000{i}" for i in range(1, 8)])
    rec = runner.reconcile([], prev, prev)
    assert rec["turnover_prev_n"] == 7
    assert rec["turnover_vs_prev"] == 1.0
    assert rec["baseline_overlap"] is None
    # 上一份名单本身为空（理论上不应落盘）：不进除法
    assert runner.reconcile([], prev, [])["turnover_vs_prev"] is None


def test_write_picks_persists_meta_and_prev_n_matches_prev_file(tmp_path):
    """落盘链路：第二份文件的 prev_n 必须等于第一份文件 top 的条数。"""
    first = runner.write_picks("exp_x", "2026-12-03", "ok", _rows(["600001", "600002", "600003"]),
                              [], [], {"last_bar_date": "2026-12-03"}, "sidechain", tmp_path)
    second = runner.write_picks("exp_x", "2026-12-04", "ok", _rows(["600001", "600002", "600009"]),
                               [], [], {"last_bar_date": "2026-12-04"}, "sidechain", tmp_path)
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in (first, second)]
    assert docs[0]["reconciliation"]["turnover_prev_n"] is None
    rec = docs[1]["reconciliation"]
    assert rec["turnover_prev_n"] == len(docs[0]["top"]) == 3
    assert rec["turnover_denominator"] == "prev"
    assert rec["prev_picks_date"] == "2026-12-03"
    assert rec["turnover_vs_prev"] == round(2 / 3, 4)


BASELINE = ROOT / "reports" / "strategy_lab" / "sidechain" / "_baseline"


@pytest.mark.skipif(not BASELINE.exists(), reason="本机没有 _baseline 落盘 picks")
def test_real_baseline_pairs_recompute_to_same_value():
    """真实 4 对落盘 picks：用新口径复算的比值必须与自报值逐位相同，prev_n = 上一份条数。

    老文件（q-788 之前写的）没有两个新字段，按 prev 兼容读；复算结果就是「下次落盘会写什么」。
    """
    files = sorted(BASELINE.glob("picks_*.json"))
    pairs = 0
    for prev_path, cur_path in zip(files, files[1:]):
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        cur = json.loads(cur_path.read_text(encoding="utf-8"))
        if prev.get("status") != "ok" or cur.get("status") != "ok":
            continue
        rec = cur.get("reconciliation") or {}
        recomputed = runner.reconcile(cur["top"], cur.get("baseline_top") or [], prev["top"])
        # 自报值仍是本文件里那个数；复算必须对上（分母 = 上一份名单条数）
        assert recomputed["turnover_vs_prev"] == rec["turnover_vs_prev"], cur_path.name
        assert recomputed["turnover_prev_n"] == len(prev["top"]), cur_path.name
        assert recomputed["turnover_denominator"] == "prev"
        # 老文件缺字段 → 读取器按 prev 兼容
        assert runner.turnover_denominator_of(rec) == "prev"
        assert runner.turnover_prev_n_of(rec) is None
        pairs += 1
    assert pairs >= 1

