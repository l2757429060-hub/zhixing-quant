"""
Walk-Forward 动态调优 + 曼城阵容仓位分配 单元测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from strategy.walkforward import (
    LineupPositionSizer, Allocation, WalkForwardOptimizer,
    CONFIDENCE_HIGH, CONFIDENCE_MID, CATEGORY_ORDER,
)


class TestLineupPositionSizer:
    def test_empty(self):
        sizer = LineupPositionSizer()
        assert sizer.allocate([]) == []

    def test_single_stock(self):
        sizer = LineupPositionSizer()
        result = sizer.allocate([{
            "stock_code": "600519", "stock_name": "茅台",
            "category": "bowl_center", "ai_confidence": 90, "ai_risk": "低",
        }], total_capital=1_000_000)
        assert len(result) == 1
        assert result[0].code == "600519"
        assert 0 < result[0].weight <= 0.15

    def test_risk_penalizes(self):
        """多股同池：高风险权重应 < 低风险（放宽类别上限避免截断效应）"""
        sizer = LineupPositionSizer(max_single=0.30, max_category=0.80)
        base = {"category": "bowl_center", "ai_confidence": 70}
        stocks = [
            {**base, "stock_code": f"S{i}", "stock_name": f"低险{i}", "ai_risk": "低"}
            for i in range(2)
        ] + [
            {**base, "stock_code": f"R{i}", "stock_name": f"高险{i}", "ai_risk": "高"}
            for i in range(2)
        ]
        result = sizer.allocate(stocks)
        low_w = sum(a.weight for a in result if a.code.startswith("S"))
        high_w = sum(a.weight for a in result if a.code.startswith("R"))
        assert high_w < low_w, f"high={high_w:.4f} should be < low={low_w:.4f}"

    def test_confidence_boosts(self):
        """多股同池：低置信度权重应 < 高置信度"""
        sizer = LineupPositionSizer(max_single=0.30, max_category=0.80)
        base = {"category": "bowl_center", "ai_risk": "中"}
        stocks = [
            {**base, "stock_code": f"H{i}", "stock_name": f"高{i}", "ai_confidence": 90}
            for i in range(2)
        ] + [
            {**base, "stock_code": f"L{i}", "stock_name": f"低{i}", "ai_confidence": 40}
            for i in range(2)
        ]
        result = sizer.allocate(stocks)
        hi_w = sum(a.weight for a in result if a.code.startswith("H"))
        lo_w = sum(a.weight for a in result if a.code.startswith("L"))
        assert lo_w < hi_w, f"low={lo_w:.4f} should be < high={hi_w:.4f}"

    def test_category_ranks(self):
        """类别优先级: bowl_center > brick_xg > near_duokong > near_short_trend"""
        sizer = LineupPositionSizer()
        base = {"stock_code": "600001", "stock_name": "X", "ai_confidence": 70, "ai_risk": "中"}
        results = {}
        for cat in ["bowl_center", "brick_xg", "near_duokong", "near_short_trend"]:
            r = sizer.allocate([{**base, "stock_code": f"A{cat}", "category": cat}])
            results[cat] = r[0].weight
        assert results["bowl_center"] >= results["near_duokong"]
        assert results["bowl_center"] >= results["near_short_trend"]

    def test_max_single_cap(self):
        """单票不超过 max_single"""
        sizer = LineupPositionSizer(max_single=0.10)
        result = sizer.allocate([{
            "stock_code": "600519", "stock_name": "茅台",
            "category": "bowl_center", "ai_confidence": 99, "ai_risk": "低",
        }], total_capital=1_000_000)
        assert result[0].weight <= 0.10 + 0.001  # 浮点容差

    def test_max_positions(self):
        """最多 N 只持仓"""
        stocks = []
        for i in range(20):
            stocks.append({
                "stock_code": f"6{i:05d}", "stock_name": f"S{i}",
                "category": "bowl_center", "ai_confidence": 60 + i,
                "ai_risk": "中",
            })
        sizer = LineupPositionSizer(max_total_positions=8)
        result = sizer.allocate(stocks, total_capital=1_000_000)
        assert len(result) <= 8

    def test_category_cap(self):
        """单类别不超过 max_category"""
        stocks = []
        for i in range(6):
            stocks.append({
                "stock_code": f"6{i:05d}", "stock_name": f"S{i}",
                "category": "bowl_center", "ai_confidence": 80,
                "ai_risk": "低",
            })
        sizer = LineupPositionSizer(max_single=0.15, max_category=0.3)
        result = sizer.allocate(stocks, total_capital=1_000_000)
        bowl_total = sum(a.weight for a in result if a.category == "bowl_center")
        assert bowl_total <= 0.30 + 0.01

    def test_format_report(self):
        sizer = LineupPositionSizer()
        result = sizer.allocate([{
            "stock_code": "600519", "stock_name": "茅台",
            "category": "bowl_center", "ai_confidence": 85, "ai_risk": "低",
        }], total_capital=1_000_000)
        report = sizer.format_report(result, 1_000_000)
        assert "600519" in report
        assert "bowl_center" in report


class TestWalkForwardSmoke:
    def test_make_windows(self):
        wfo = WalkForwardOptimizer(data_dir="tests/fixtures/nonexistent")
        windows = wfo._make_windows("2020-01-01", "2024-12-31", 2, 1)
        assert len(windows) >= 1

    def test_param_stability(self):
        wfo = WalkForwardOptimizer()
        params = [{"J_VAL": 20, "N": 2}, {"J_VAL": 20, "N": 3}, {"J_VAL": 18, "N": 2}]
        stability = wfo._param_stability(params, {"J_VAL": [15, 20, 25], "N": [2, 3, 4]})
        assert stability["J_VAL"]["mode"] == 20
        assert stability["J_VAL"]["score"] >= 0.5
