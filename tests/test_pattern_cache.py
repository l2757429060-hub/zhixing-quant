"""
案例库缓存序列化回归测试。

覆盖 B1PatternLibrary 的：
  - _serialize_features / _deserialize_features (numpy 类型处理)
  - _save_to_cache / _load_from_cache (JSON 往返)
  - np.bool_ / np.int64 / np.float64 序列化回归
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

from strategy.pattern_library import B1PatternLibrary


class TestFeatureSerialization:
    """特征序列化/反序列化往返测试"""

    def _make_lib(self):
        """创建一个无 CSV 的 library 实例用于测试序列化方法。"""
        lib = B1PatternLibrary.__new__(B1PatternLibrary)
        lib.cases = {}
        lib.CACHE_FILE = Path(tempfile.mkdtemp()) / "test_cache.json"
        return lib

    def test_numpy_types_roundtrip(self):
        """np.bool_ / np.int64 / np.float64 序列化往返。"""
        lib = self._make_lib()
        features = {
            "bool_val": np.bool_(True),
            "int_val": np.int64(42),
            "float_val": np.float64(3.14),
            "str_val": "hello",
            "nested": {
                "arr": np.array([1.0, 2.0, 3.0]),
                "flag": np.bool_(False),
            },
            "list_val": [1, 2, 3],
        }
        serialized = lib._serialize_features(features)
        json_str = json.dumps(serialized)
        loaded = json.loads(json_str)
        deserialized = lib._deserialize_features(loaded)

        assert deserialized["bool_val"] is True
        assert deserialized["int_val"] == 42.0
        assert abs(deserialized["float_val"] - 3.14) < 0.01
        assert deserialized["str_val"] == "hello"
        assert isinstance(deserialized["nested"]["arr"], np.ndarray)
        assert deserialized["nested"]["flag"] is False
        assert np.array_equal(deserialized["list_val"], [1, 2, 3])

    def test_bool_false_serialization(self):
        """np.bool_(False) 序列化为 false，不是 'False' 字符串。"""
        lib = self._make_lib()
        features = {"flag": np.bool_(False)}
        serialized = lib._serialize_features(features)
        assert serialized["flag"] is False
        assert serialized["flag"] is not True
        assert not serialized["flag"]

    def test_empty_features(self):
        lib = self._make_lib()
        assert lib._serialize_features({}) == {}
        assert lib._deserialize_features({}) == {}

    def test_cache_save_load_roundtrip(self):
        """保存→加载往返，特征不丢失。"""
        lib = self._make_lib()
        features = {
            "trend": np.float64(0.85),
            "kdj_j": np.int64(15),
            "in_bowl": np.bool_(True),
            "curve": np.array([0.1, 0.2, 0.3]),
        }
        lib.cases["test_001"] = {
            "meta": {"id": "test_001", "name": "测试股", "code": "000001",
                     "breakout_date": "2025-01-01", "lookback_days": 25,
                     "tags": ["测试"], "description": "测试案例"},
            "features": features,
        }
        lib._save_to_cache()
        assert lib.CACHE_FILE.exists()

        # 重新加载
        lib2 = self._make_lib()
        lib2.CACHE_FILE = lib.CACHE_FILE
        assert lib2._load_from_cache() is True
        assert "test_001" in lib2.cases
        loaded_features = lib2.cases["test_001"]["features"]
        assert abs(float(loaded_features["trend"]) - 0.85) < 0.01
        assert int(loaded_features["kdj_j"]) == 15
        assert bool(loaded_features["in_bowl"]) is True
        assert isinstance(loaded_features["curve"], np.ndarray)
