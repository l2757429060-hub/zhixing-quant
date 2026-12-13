"""
行业分类器 — 百度股市通 API（零鉴权）+ 本地缓存 + fallback。

申万一级行业映射，用于回测中控制行业集中度风险。
"""
import json
import time
from pathlib import Path
from typing import Optional

import requests
import logging

logger = logging.getLogger(__name__)

BAIDU_HEADERS = {
    "Host": "finance.pae.baidu.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "Chrome/117.0.0.0 Safari/537.36"
    ),
    "Accept": "application/vnd.finance-web.v1+json",
    "Origin": "https://gushitong.baidu.com",
    "Referer": "https://gushitong.baidu.com/",
}

# 基于代码区间的粗粒度 fallback（当 API 不可用时）
_BOARD_FALLBACK = {
    "300": "创业板",
    "301": "创业板",
    "688": "科创板",
    "8": "北交所",
    "600": "沪市主板",
    "601": "沪市主板",
    "603": "沪市主板",
    "605": "沪市主板",
    "000": "深市主板",
    "001": "深市主板",
    "002": "深市主板",
    "003": "深市主板",
}


def _board_from_code(code: str) -> str:
    """根据代码前缀推断板块（fallback 用）"""
    code = str(code).zfill(6)
    for prefix in ["688", "301", "300", "605", "603", "601", "600",
                   "003", "002", "001", "000", "8"]:
        if code.startswith(prefix):
            return _BOARD_FALLBACK.get(prefix, "未知")
    return "未知"


class IndustryClassifier:
    """申万行业分类器 —— 按需查询 + 本地缓存 + fallback"""

    def __init__(self, cache_dir: str = "data"):
        self.cache_file = Path(cache_dir) / "industry_map.json"
        self._map: dict = self._load_cache()
        self._api_interval = 0.3  # 百度 API 限流间隔
        self._last_api_call = 0.0

    def _load_cache(self) -> dict:
        if self.cache_file.exists():
            try:
                return json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Operation failed", exc_info=True)
        return {}

    def _save_cache(self):
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(
            json.dumps(self._map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _rate_limit(self):
        elapsed = time.time() - self._last_api_call
        if elapsed < self._api_interval:
            time.sleep(self._api_interval - elapsed)
        self._last_api_call = time.time()

    # ── 百度 PAE API ────────────────────────────────
    def _fetch_from_baidu(self, code: str) -> Optional[dict]:
        """从百度股市通拉取行业/概念/地域。失败返回 None。"""
        self._rate_limit()
        url = (
            f"https://finance.pae.baidu.com/api/getrelatedblock"
            f"?code={code}&market=ab&typeCode=all&finClientType=pc"
        )
        try:
            r = requests.get(url, headers=BAIDU_HEADERS, timeout=8)
            d = r.json()
            if str(d.get("ResultCode", -1)) != "0":
                return None
            result = {}
            for block in d.get("Result", []):
                block_type = block.get("type", "")
                names = [item.get("name", "") for item in block.get("list", [])]
                if "行业" in block_type:
                    result["industry"] = names
                elif "概念" in block_type:
                    result["concept"] = names
                elif "地域" in block_type:
                    result["region"] = names
            return result
        except Exception:
            return None

    # ── 公开接口 ────────────────────────────────────
    def get_industry(self, code: str, save: bool = True) -> str:
        """
        返回股票的一级行业名称。
        优先缓存 → 百度 API → 代码 fallback。
        save=False 时只更新内存 _map 不写盘，供批量路径统一落盘一次。
        """
        code = str(code).zfill(6)
        if code in self._map:
            return self._map[code]

        # 尝试百度 API
        data = self._fetch_from_baidu(code)
        if data and data.get("industry"):
            industry = data["industry"][0]  # 取申万一级（第一个行业）
        else:
            industry = _board_from_code(code)

        self._map[code] = industry
        if save:
            self._save_cache()
        return industry

    def get_industry_batch(self, codes: list) -> dict:
        """批量获取行业分类。返回 {code: industry}。

        未命中缓存的 code 逐个走百度 API（仍受 0.3s 限流），但只在最后
        统一写盘一次，避免原「逐股 get_industry → 每次全量 _save_cache」
        造成的 O(n²) 磁盘写入（349 只里 207 个新 code 是 score 113s 的根源）。
        """
        result = {}
        missing = []
        for raw in codes:
            code = str(raw).zfill(6)
            if code in self._map:
                result[code] = self._map[code]
            else:
                missing.append(code)
        for code in missing:
            result[code] = self.get_industry(code, save=False)
        if missing:
            self._save_cache()  # 只落盘一次
        return result

    def classify_positions(self, positions: list) -> dict:
        """
        统计持仓的行业分布。
        positions: BacktestEngine.positions (有 .code 属性)
        返回: {industry: stock_count}
        """
        dist = {}
        for pos in positions:
            ind = self.get_industry(pos.code)
            dist[ind] = dist.get(ind, 0) + 1
        return dist

    @property
    def cache_size(self) -> int:
        return len(self._map)

    def refresh_all(self):
        """清空缓存以便重新从 API 拉取"""
        self._map = {}
        if self.cache_file.exists():
            self.cache_file.unlink()
