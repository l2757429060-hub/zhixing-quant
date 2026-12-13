"""
端到端回归测试 — 固定 fixture 数据快照 → 选股 → hash 比对。

设计要点（v3.12 修复）：
- 数据源是 tests/fixtures/e2e_data/ 下的 50 只冻结 CSV（2026-09-04 快照），
  不再读 data/ 活数据 —— 旧版随每日数据更新必然假失败。
- 实时市值打桩为空 dict，消除腾讯 API 网络依赖与当日波动。
- fixture 中无共享指标归档，SharedIndicators 自动回退现场计算，结果确定。

检查全部策略信号、匹配结果和共识排序；基线缺失时失败，禁止自动接受新结果。
"""
import sys
import json
import hashlib
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd

from data_sources.context import DataContext
from pipeline.pipeline import Pipeline, PipelineContext
from strategy.strategy_registry import get_registry

SNAPSHOT_FILE = Path(__file__).parent / "e2e_expected.json"
FIXTURE_DIR = Path(__file__).parent / "fixtures" / "e2e_data"


def _hash_results(results: dict, matched: list, consensus: list) -> str:
    """对选股输出做确定性 hash。"""
    payload = {
        "strategy_counts": {k: len(v) for k, v in sorted(results.items())},
        "matched_top5": [
            {"code": m["stock_code"], "score": m.get("similarity_score", 0),
             "case": m.get("matched_case", "")}
            for m in sorted(matched, key=lambda x: x.get("similarity_score", 0), reverse=True)[:5]
        ],
        "consensus_top5": [
            {"code": c["code"], "score": c.get("composite_score", 0)}
            for c in sorted(consensus, key=lambda x: x.get("composite_score", 0), reverse=True)[:5]
        ],
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _full_hash(results, matched, consensus):
    # 所有股票、理由、信号字段及完整排名；列表顺序本身也是输出契约。
    raw = json.dumps({'results': results, 'matched': matched, 'consensus': consensus},
                     sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _run_pipeline_sample(max_stocks: int = 50) -> dict:
    """在冻结 fixture 上跑一次采样选股，返回可 hash 的结构。"""
    assert FIXTURE_DIR.exists(), f"e2e fixture 缺失: {FIXTURE_DIR}"
    workspace = tempfile.TemporaryDirectory(prefix='quant_e2e_')
    data_dir = Path(workspace.name) / 'data'
    shutil.copytree(FIXTURE_DIR, data_dir, ignore=shutil.ignore_patterns('reports', 'industry_map.json'))
    dc = DataContext(str(data_dir))
    # 打桩实时市值：确定性 + 零网络依赖（fixture 无 .mcap_cache 且不应联网）
    dc.get_market_caps = lambda codes: {}
    reg = get_registry()
    reg.auto_register_from_directory("strategy")

    ctx = PipelineContext(
        data=dc, max_stocks=max_stocks,
        enable_ai=False, enable_signals=False,
        parallel=False, strategies=reg.strategies,
    )
    pipeline = Pipeline()
    try:
        result = pipeline.run(ctx)
    finally:
        workspace.cleanup()

    return {
        "results": result.results,
        "matched": result.matched,
        "consensus": result.consensus,
        "valid": result.stats.get("valid", 0),
        "errors": len(result.errors),
    }


def test_e2e_regression():
    """端到端回归：固定采样 → hash 比对期望值。"""
    data = _run_pipeline_sample(max_stocks=50)
    current_hash = _hash_results(data["results"], data["matched"], data["consensus"])
    full_hash = _full_hash(data['results'], data['matched'], data['consensus'])

    # 统计信息
    total_signals = sum(len(v) for v in data["results"].values())
    print(f"\n  股票有效: {data['valid']}, 信号: {total_signals}, "
          f"匹配: {len(data['matched'])}, 错误: {data['errors']}")
    print(f"  当前 hash: {current_hash}")

    if SNAPSHOT_FILE.exists():
        expected = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
        expected_hash = expected.get("hash", "")
        expected_date = expected.get("date", "")
        assert current_hash == expected_hash, (
            f"回归测试失败！选股输出已变化。\n"
            f"  期望: {expected_hash} (日期: {expected_date})\n"
            f"  当前: {current_hash}\n"
            f"请审阅完整输出差异，不得自动重置基线。"
        )
        assert full_hash == expected.get('full_hash'), f'完整输出变化: {full_hash}'
        print(f"  ✓ 回归通过 (期望: {expected_hash}, 日期: {expected_date})")
    else:
        pytest.fail(f'缺少冻结基线: {SNAPSHOT_FILE}')


def test_e2e_no_crash():
    """最小冒烟：10只股票，确保 Pipeline 不崩。"""
    data = _run_pipeline_sample(max_stocks=10)
    assert data["errors"] == 0, f"Pipeline 出错: {data['errors']}"
    assert data["valid"] > 0, "没有任何有效股票数据"


def test_full_hash_detects_same_count_stock_replacement():
    assert _full_hash({'B1': [{'code': '000001'}]}, [], []) != \
           _full_hash({'B1': [{'code': '000002'}]}, [], [])


def test_full_hash_detects_changes_after_top_five():
    original = [{'code': str(i), 'score': i} for i in range(10)]
    changed = [dict(item) for item in original]
    changed[6]['score'] = 999
    assert _full_hash({}, [], original) != _full_hash({}, [], changed)
