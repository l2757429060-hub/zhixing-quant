# -*- coding: utf-8 -*-
"""
PIT 财务回填 —— 数据源适配器（东财三表 / 巨潮更正公告 / 交易所退市名单）。

设计约束
========
- 只做「抓取 + 字段映射 + 窗口过滤」，版本链装配由 ``pit_finance_schema`` 完成；
- 每个适配器对单股失败隔离：返回空列表并记录告警，不中断整批回填；
- 不修改既有 ``fundamentals.py`` / ``announcements.py`` loader；这里是独立回填链路；
- akshare 在方法内惰性导入，离线单测不触发网络、也不强制导入 akshare。

覆盖字段（第一批）：revenue / net_profit / parent_net_profit / basic_eps /
parent_equity / total_equity；ROE、净利率等由因子层派生。
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from .pit_finance_schema import (
    CANONICAL_FIELDS, FIELD_SHEET, em_symbol, in_period_window,
)

logger = logging.getLogger(__name__)


def _num(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in ("", "--", "-", "nan", "None"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _row_to_facts(code: str, row: dict[str, Any], source: str,
                  source_url: str = "") -> list[dict[str, Any]]:
    """把一行东财报表映射为多条规范事实行（空值字段不落库）。"""
    facts: list[dict[str, Any]] = []
    report_period = str(row.get("REPORT_DATE") or "")[:10]
    notice = str(row.get("NOTICE_DATE") or "")[:10]
    update = str(row.get("UPDATE_DATE") or "")[:10]
    if not report_period or not notice:
        return facts
    if not in_period_window(report_period):
        return facts
    if not source_url:
        source_url = (
            "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/"
            f"Index?type=web&code={em_symbol(code)}"
        )

    for field, meta in CANONICAL_FIELDS.items():
        column = meta["column"]
        value = _num(row.get(column))
        if value is None:
            continue  # 缺字段降级：不落 0，查询侧返回 None
        facts.append({
            "code": code,
            "report_period": report_period,
            "field": field,
            "value": value,
            "disclosure_date": notice,
            "source": source,
            "source_url": source_url,
            "update_date": update,
            "note": ("UPDATE_DATE 晚于 NOTICE_DATE，源端存在后续重述；"
                     "免费源未保留重述前原始口径数值"),
        })
    return facts


class EMFinanceSource:
    """东方财富利润表 / 资产负债表（按报告期），带 NOTICE_DATE 首次披露日。"""

    def __init__(self, use_delisted_fallback: bool = True):
        self.use_delisted_fallback = use_delisted_fallback

    @staticmethod
    def _profit_and_balance(symbol: str, delisted: bool = False):
        import akshare as ak
        if delisted:
            profit = ak.stock_profit_sheet_by_report_delisted_em(symbol=symbol)
            balance = ak.stock_balance_sheet_by_report_delisted_em(symbol=symbol)
        else:
            profit = ak.stock_profit_sheet_by_report_em(symbol=symbol)
            balance = ak.stock_balance_sheet_by_report_em(symbol=symbol)
        return profit, balance

    def fetch_stock(self, code: str) -> list[dict[str, Any]]:
        symbol = em_symbol(code)
        last_err: Optional[Exception] = None
        # 先在市接口；取不到（含已退市/代码被复用）再走退市股接口兜底
        for delisted in (False, True) if self.use_delisted_fallback else (False,):
            try:
                profit, balance = self._profit_and_balance(symbol, delisted)
                facts: list[dict[str, Any]] = []
                if profit is not None and not profit.empty:
                    for _, row in profit.iterrows():
                        facts.extend(_row_to_facts(
                            code, row.to_dict(),
                            source="eastmoney_profit_sheet"
                            if not delisted else "eastmoney_delisted_profit_sheet",
                        ))
                if balance is not None and not balance.empty:
                    for _, row in balance.iterrows():
                        facts.extend(_row_to_facts(
                            code, row.to_dict(),
                            source="eastmoney_balance_sheet"
                            if not delisted else "eastmoney_delisted_balance_sheet",
                        ))
                if facts:
                    return facts
            except Exception as e:  # 单股隔离
                last_err = e
                logger.warning("EM 取数失败 %s (%s, delisted=%s): %s",
                               code, symbol, delisted, e)
        if last_err:
            logger.warning("EM 最终未取到 %s: %s", code, last_err)
        return []


class CninfoCorrectionSource:
    """巨潮 cninfo 补充更正类公告（公告级 PIT 时间线）。

    直连 ``hisAnnouncement/query`` 接口，绕开 akshare 包装器在「零更正公告」
    时空 DataFrame 取列报错的缺陷；空结果稳定返回空列表。
    """

    CATEGORY = "补充更正"
    _CATEGORY_CODE = "category_bcgz_szsh"
    _QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
    _STOCK_JSON = "http://www.cninfo.com.cn/new/data/szse_stock.json"
    _org_map: Optional[dict[str, str]] = None

    @classmethod
    def _get_org_map(cls) -> dict[str, str]:
        if cls._org_map is None:
            import requests
            resp = requests.get(cls._STOCK_JSON, timeout=15)
            resp.raise_for_status()
            stock_list = resp.json().get("stockList", [])
            cls._org_map = {item["code"]: item["orgId"] for item in stock_list}
        return cls._org_map

    def fetch(self, code: str, start_date: str = "20190101",
              end_date: str = "20261231") -> list[dict[str, Any]]:
        import requests
        from .pit import normalize_date

        try:
            org_id = self._get_org_map().get(code, "")
            stock_item = f"{code},{org_id}" if org_id else code
            se_date = (
                f"{start_date[:4]}-{start_date[4:6]}-{start_date[6:]}~"
                f"{end_date[:4]}-{end_date[4:6]}-{end_date[6:]}"
            )
            payload = {
                "pageNum": "1", "pageSize": "30", "column": "szse",
                "tabName": "fulltext", "plate": "", "stock": stock_item,
                "searchkey": "", "secid": "", "category": self._CATEGORY_CODE,
                "trade": "", "seDate": se_date, "sortName": "", "sortType": "",
                "isHLtitle": "true",
            }
            rows: list[dict[str, Any]] = []
            page = 1
            while True:
                payload["pageNum"] = str(page)
                resp = requests.post(self._QUERY_URL, data=payload, timeout=15)
                resp.raise_for_status()
                body = resp.json()
                announcements = body.get("announcements") or []
                for item in announcements:
                    title = str(item.get("announcementTitle", "") or "")
                    ts = item.get("announcementTime")
                    if ts is None or not title:
                        continue
                    disc = normalize_date(ts).isoformat()
                    ann_id = item.get("announcementId", "")
                    org = item.get("orgId", org_id)
                    url = (
                        f"http://www.cninfo.com.cn/new/disclosure/detail?"
                        f"stockCode={code}&announcementId={ann_id}&orgId={org}"
                        f"&announcementTime={disc}"
                    )
                    rows.append({
                        "code": code,
                        "disclosure_date": disc,
                        "title": title,
                        "ann_type": self.CATEGORY,
                        "url": url,
                        "source_url": url,
                        "is_correction": True,
                        "source": "cninfo",
                        "report_period": None,
                    })
                total = int(body.get("totalAnnouncement") or 0)
                if page * 30 >= total or not announcements:
                    break
                page += 1
            return rows
        except Exception as e:
            logger.warning("cninfo 公告取数失败 %s: %s", code, e)
            return []


class DelistSource:
    """交易所退市名单（退市保留注册，历史财务仍可取）。"""

    def fetch(self) -> list[dict[str, Any]]:
        members: list[dict[str, Any]] = []
        members.extend(self._fetch_sh())
        members.extend(self._fetch_sz())
        return members

    @staticmethod
    def _fetch_sh() -> list[dict[str, Any]]:
        try:
            import akshare as ak
            df = ak.stock_info_sh_delist()
        except Exception as e:
            logger.warning("上交所退市名单取数失败: %s", e)
            return []
        out: list[dict[str, Any]] = []
        if df is None or df.empty:
            return out
        for _, row in df.iterrows():
            code = str(row.get("公司代码", "") or "").zfill(6)
            out.append({
                "code": code,
                "name": str(row.get("公司简称", "") or ""),
                "listing_date": str(row.get("上市日期", "") or "")[:10] or None,
                "delisting_date": str(row.get("暂停上市日期", "") or "")[:10] or None,
                "source": "sse_delist_list",
                "note": "上交所口径「暂停上市日期」；法定终止上市日以公告为准",
            })
        return out

    @staticmethod
    def _fetch_sz() -> list[dict[str, Any]]:
        try:
            import akshare as ak
            df = ak.stock_info_sz_delist()
        except Exception as e:
            logger.warning("深交所退市名单取数失败: %s", e)
            return []
        out: list[dict[str, Any]] = []
        if df is None or df.empty:
            return out
        cols = list(df.columns)
        for _, row in df.iterrows():
            def pick(*keys: str) -> str:
                for k in keys:
                    if k in cols:
                        return str(row.get(k, "") or "")
                return ""
            code = pick("公司代码", "证券代码", "代码").zfill(6)
            if not code:
                continue
            out.append({
                "code": code,
                "name": pick("公司简称", "证券简称", "简称"),
                "listing_date": pick("上市日期")[:10] or None,
                "delisting_date": pick("终止上市日期", "退市日期", "暂停上市日期")[:10] or None,
                "source": "szse_delist_list",
                "note": "深交所口径终止上市日期；法定退市日以公告为准",
            })
        return out
