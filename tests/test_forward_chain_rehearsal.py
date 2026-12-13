"""tests/test_forward_chain_rehearsal.py — 三闸全绿预演的断言（q-653 / b-537）

测的是「同一份合成数据集喂三条真命令，三闸各自怎么判」，不是三条闸的判据本身：

1. 正常样本：三条 rc 全 0（22:30 落盘 → 22:35 验收 → 逐位对账，一条链走通）；
2. 22:29 样本：**只有闸1 拦**（闸2/闸3 照旧 PASS）——这是三条脚本口径分叉的实测证据，
   也是「三闸必须串着跑、不能只看闸3」的理由；
3. backfill=1：闸1 与闸3 都拦，闸2 因为「当日 forward=0」也拦（全台账 0 条）；
4. 夹具自洽：predicted_cost.basket 与 consensus 前 30 逐位一致、content_hash 重算一致。

三条真命令各跑一次约 1 秒，三例共 9 次子进程，用 module 级夹具只跑一遍。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location(
    "forward_chain_rehearsal_under_test", ROOT / "research" / "forward_chain_rehearsal.py")
fcr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fcr  # dataclass 要按 __module__ 回查
_spec.loader.exec_module(fcr)


@pytest.fixture(scope="module")
def cases() -> dict[str, fcr.Case]:
    return {name: fcr.run_case(name, predicted_at=ts, backfill=bf)
            for name, ts, bf in fcr.CASES}


def test_good_sample_three_gates_all_pass(cases):
    """正常样本：闸1/闸2/闸3 全 rc=0 —— 22:30 那晚如果一切正常，这条链会打出 PASS。"""
    good = cases["正常样本"]
    assert good.all_zero, (good.rcs, good.outputs)
    assert "PASS" in good.outputs["gate"]
    assert "PASS" in good.outputs["record"]
    assert good.outputs["diff"].startswith("PASS"), good.outputs["diff"][:80]


def test_early_pick_only_gate_blocks(cases):
    """22:29 早于闸线：只有闸1 拦；闸2/闸3 照旧过——口径分叉的实测证据。"""
    early = cases["22:29 早于闸线"]
    assert early.rcs["gate"] != 0, early.rcs
    assert "闸2 predicted_at 当日≥22:30" in early.outputs["gate"] or "FAIL" in early.outputs["gate"]
    assert early.rcs["record"] == 0, early.outputs["record"]
    assert early.rcs["diff"] == 0, early.outputs["diff"]


def test_backfill_blocks_gate_and_diff(cases):
    """backfill=1：闸1（闸3 backfill）与闸3（BACKFILL_NONZERO）都拦；闸2 因当日 forward=0 也拦。"""
    bad = cases["backfill=1 事后补录"]
    assert bad.rcs["gate"] != 0, bad.rcs
    assert bad.rcs["diff"] != 0, bad.rcs
    assert bad.rcs["record"] != 0, bad.rcs
    assert "backfill" in bad.outputs["gate"]
    assert "BACKFILL_NONZERO" in bad.outputs["diff"]


def test_fixture_is_self_consistent(tmp_path):
    """夹具自洽：两套篮子逐位一致，content_hash 用台账口径重算一致（否则预演前提就不成立）。"""
    from pipeline.forward_ledger import _content_hash, _hash_body

    fx = fcr.build(tmp_path)
    consensus = [p["code"] for p in fx.record["predictions"]["consensus"]]
    assert fx.record["predicted_cost"]["basket"]["codes"] == consensus[:30]
    assert len(consensus) == 30
    assert fx.record["content_hash"] == _content_hash(_hash_body(fx.record))
    assert fx.record["backfill"] == 0 and fx.record["predicted_at"].endswith("22:31:05+08:00")
    # 归档能被三条命令按名字找到，且不是跳门禁/夹具归档
    payload = (fx.archive_dir / "selection.json").read_text(encoding="utf-8")
    assert '"guards_skipped"' not in payload and '"synthetic_data"' not in payload
