"""tests/test_forward_settle_dryrun.py — 结算链路预演（q-134）

守两件事：

1. 12-11 第一个 5 日兑现日之前，`matured -> settled` 这条分支真的出得了数：
   tmp 台账里一条合规 forward 记录 + 一条行情，跑真 `scripts.forward_score.main`，
   5 日观察期必须 `n_with_realized >= 1` 且 `realized_net_avg` 不是 None。
2. 预演不污染 A 级证据：真实 `daily_snapshots.json` 与 `paper_ledger.json` 跑前跑后
   sha256 必须一致，真实 `data/reports/forward_score/` 不能多出文件。
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_settle_dryrun_under_test",
                                               ROOT / "research" / "forward_settle_dryrun.py")
dry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dry)

REAL_LEDGERS = (
    ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json",
    ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json",
)
REAL_SCORE_DIR = ROOT / "data" / "reports" / "forward_score"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def _score_files() -> set[str]:
    return {p.name for p in REAL_SCORE_DIR.glob("*")} if REAL_SCORE_DIR.exists() else set()


def test_matured_forward_record_settles_in_tmp(tmp_path):
    """5 日观察期在 tmp 里必须落到 closed：这是 12-11 要走的同一条分支。"""
    dry.build_fixture(tmp_path)
    rc, result = dry.settle(tmp_path)
    assert rc == 0 and result is not None
    block = dry.summarize(result)["5"]
    assert block["n_snapshots"] == 1
    assert block["n_with_realized"] == 1
    assert block["realized_net_avg"] is not None
    # 单票等权：净收益 = 毛收益 - 双边成本，方向必须为正（fixture 是单调上涨行情）
    assert block["realized_net_avg"] > 0
    day = result["days"][0]
    pick = day["horizons"]["5"]["picks"][0]
    assert pick["status"] == "closed" and pick["days_held"] == 5


def test_dryrun_leaves_real_evidence_untouched(tmp_path):
    """预演只碰 tmp：真实台账与 score 目录不许被写。"""
    before = {path: _sha(path) for path in REAL_LEDGERS}
    before_scores = _score_files()

    dry.build_fixture(tmp_path)
    rc, _ = dry.settle(tmp_path)
    assert rc == 0

    assert {path: _sha(path) for path in REAL_LEDGERS} == before
    assert _score_files() == before_scores
