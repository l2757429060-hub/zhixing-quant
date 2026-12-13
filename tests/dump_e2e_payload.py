"""Dump the e2e hash payload for A/B comparison (not a pytest test).

与 tests/test_e2e_regression.py 保持同口径（2026-09-05 第8轮对齐）：
- 在冻结夹具的临时副本上运行，排除 reports/ 与 industry_map.json ——
  旧版原地运行会吃进夹具残留状态导致 hash 漂移，还会在 finally 里
  破坏性删除夹具内的 industry_map.json；
- hash 输入与黄金基线完全一致（strategy_counts/matched_top5/consensus_top5），
  valid/errors 仅作信息展示不参与 hash —— 本脚本打印的 hash 可直接与
  tests/e2e_expected.json 的 "hash" 对表：相等即回归绿灯。
"""
import sys
import os
import json
import hashlib
import shutil
import tempfile
from pathlib import Path

# 直跑入口（无 conftest）必须自隔离：本脚本跑的是夹具数据，输出全是测试特征日志。
# 2026-09-05 10:34 直跑曾把 50 只夹具股票的整条流水线日志写进生产 logs/app.log。
os.environ.setdefault(
    "LOG_DIR", str(Path(__file__).resolve().parent.parent / "logs" / "pytest")
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_sources.context import DataContext
from pipeline.pipeline import Pipeline, PipelineContext
from strategy.strategy_registry import get_registry

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "e2e_data"


def main():
    assert FIXTURE_DIR.exists(), f"e2e fixture 缺失: {FIXTURE_DIR}"
    workspace = tempfile.TemporaryDirectory(prefix="quant_e2e_dump_")
    data_dir = Path(workspace.name) / "data"
    shutil.copytree(
        FIXTURE_DIR, data_dir,
        ignore=shutil.ignore_patterns("reports", "industry_map.json"),
    )
    dc = DataContext(str(data_dir))
    dc.get_market_caps = lambda codes: {}
    reg = get_registry()
    reg.auto_register_from_directory("strategy")

    ctx = PipelineContext(
        data=dc, max_stocks=50,
        enable_ai=False, enable_signals=False,
        parallel=False, strategies=reg.strategies,
    )
    pipeline = Pipeline()
    try:
        result = pipeline.run(ctx)
    finally:
        workspace.cleanup()

    payload = {
        "strategy_counts": {k: len(v) for k, v in sorted(result.results.items())},
        "matched_top5": [
            {"code": m["stock_code"], "score": m.get("similarity_score", 0),
             "case": m.get("matched_case", "")}
            for m in sorted(result.matched, key=lambda x: x.get("similarity_score", 0), reverse=True)[:5]
        ],
        "consensus_top5": [
            {"code": c["code"], "score": c.get("composite_score", 0)}
            for c in sorted(result.consensus, key=lambda x: x.get("composite_score", 0), reverse=True)[:5]
        ],
    }
    # hash 口径与 test_e2e_regression._hash_results 一致，可与黄金基线直接对表
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["hash"] = hashlib.sha256(raw.encode()).hexdigest()[:16]
    payload["valid"] = result.stats.get("valid", 0)
    payload["errors"] = len(result.errors)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
