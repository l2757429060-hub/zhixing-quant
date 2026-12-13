# -*- coding: utf-8 -*-
"""
PIT 财务回填 —— 落库 schema、字段映射与版本（revision）分配规则。

本模块只承载纯数据契约与校验逻辑，不发起网络请求，不改动 ``data_sources/pit.py``
既有契约层；``pit.py`` 的 ``FinancialFact`` / ``PITDataLayer`` 是唯一读取入口。

落库长表 schema（``data/pit_finance/facts.csv``）
====================================================
| 列名            | 口径 |
|-----------------|------|
| code            | 6 位股票代码 |
| report_period  | 报告期期末日 ISO ``YYYY-MM-DD``（季度末） |
| field           | 规范财务字段名（见 ``CANONICAL_FIELDS``） |
| value           | 字段取值（金额单位与底层源一致，元；EPS/每股类为元/股） |
| disclosure_date | **PIT 唯一可见日**：首次披露日 NOTICE_DATE；更正版本为更正披露日 |
| revision        | 1=原始披露，>=2=更正/修订版本 |
| revised_from    | 被本版本更正的上一版 ``fact_id``；原版为 None |
| source          | 来源标识（``eastmoney_profit_sheet`` 等） |
| source_url      | 来源公告/报表链接（可空） |
| update_date     | 源端最近更新日 UPDATE_DATE（仅作重述信号，不参与可见性判定） |
| fetched_at      | 本机回填抓取时间 ISO 时间戳 |
| note            | 口径/缺口备注 |

公告长表（``announcements.csv``）、成员长表（``members.csv``）沿用
``pit.AnnouncementRecord`` / ``pit.UniverseMember`` 字段名。
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable, Optional

from .pit import normalize_date

# ---------------------------------------------------------------------------
# 规范财务字段（回填第一批覆盖：净利润 / 营收 / EPS / 净资产；ROE 由因子层派生）
# ---------------------------------------------------------------------------
# (规范字段, 东财利润表/资产负债表列名, 中文口径, 单位)
CANONICAL_FIELDS: dict[str, dict[str, str]] = {
    "revenue": {
        "column": "TOTAL_OPERATE_INCOME", "label": "营业总收入", "unit": "元",
    },
    "net_profit": {
        "column": "NETPROFIT", "label": "净利润", "unit": "元",
    },
    "parent_net_profit": {
        "column": "PARENT_NETPROFIT", "label": "归母净利润", "unit": "元",
    },
    "basic_eps": {
        "column": "BASIC_EPS", "label": "基本每股收益", "unit": "元/股",
    },
    "parent_equity": {
        "column": "TOTAL_PARENT_EQUITY", "label": "归属于母公司净资产", "unit": "元",
    },
    "total_equity": {
        "column": "TOTAL_EQUITY", "label": "净资产合计", "unit": "元",
    },
}

# 回填第一批覆盖的报告期年份区间（含端点）。
# 下限取 2019：2019 年报是 2020 年同比/环比的上年基数，且退市锚点 600069 的
# 历史年报即 2019 年报；可见日（NOTICE_DATE）仍落在 2020-2026 回填窗口。
PERIOD_YEAR_MIN = 2019
PERIOD_YEAR_MAX = 2026

# 规范字段 -> 利润表来源（profit）/ 资产负债表来源（balance）
FIELD_SHEET: dict[str, str] = {
    "revenue": "profit",
    "net_profit": "profit",
    "parent_net_profit": "profit",
    "basic_eps": "profit",
    "parent_equity": "balance",
    "total_equity": "balance",
}

# 东财行情/报表接口需要的带市场前缀代码
def em_symbol(code: str) -> str:
    """6 位代码 -> 东财 ``SH600519`` / ``SZ000001`` / ``BJ832000`` 形式。"""
    if not code or len(code) != 6:
        raise ValueError(f"非法股票代码: {code!r}")
    if code.startswith(("6", "9")):
        return f"SH{code}"
    if code.startswith(("8", "4")):
        return f"BJ{code}"
    return f"SZ{code}"


def in_period_window(report_period: Any,
                    year_min: int = PERIOD_YEAR_MIN,
                    year_max: int = PERIOD_YEAR_MAX) -> bool:
    """报告期年份是否落在回填窗口内。"""
    try:
        d = normalize_date(report_period)
    except (ValueError, TypeError):
        return False
    return year_min <= d.year <= year_max


def _coerce_number(value: Any) -> Optional[float]:
    """把源端 ``--`` / None / 空串归一为 None；可转数值则转 float。"""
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


def validate_fact_row(row: dict[str, Any]) -> list[str]:
    """校验一条待落库事实行，返回错误信息列表（空列表=通过）。"""
    errors: list[str] = []
    code = str(row.get("code", ""))
    if not (len(code) == 6 and code.isdigit()):
        errors.append(f"code 必须为 6 位数字, 收到 {code!r}")

    field = str(row.get("field", ""))
    if field not in CANONICAL_FIELDS:
        errors.append(f"field {field!r} 不在规范字段表 {list(CANONICAL_FIELDS)}")

    for key in ("disclosure_date", "report_period"):
        raw = row.get(key)
        if raw is None:
            if key == "report_period":
                continue  # 快照投影允许无报告期；历史回填必须有
            errors.append(f"{key} 缺失")
            continue
        try:
            normalize_date(raw)
        except (ValueError, TypeError):
            errors.append(f"{key} 日期无法解析: {raw!r}")

    value = row.get("value")
    if value is not None and not isinstance(value, (int, float)):
        errors.append(f"value 必须为数值或 None, 收到 {type(value).__name__}")

    revision = row.get("revision", 1)
    if not isinstance(revision, int) or revision < 1:
        errors.append(f"revision 必须为 >=1 的整数, 收到 {revision!r}")
    return errors


def fact_ident(code: str, report_period: Optional[str], field: str,
               disclosure_date: str, revision: int) -> str:
    """与 ``pit.FinancialFact`` 缺省 ``fact_id`` 一致的拼接规则。"""
    return "|".join([code, str(report_period), field, disclosure_date, str(revision)])


def allocate_revisions(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 ``(code, report_period, field)`` 分组分配版本号并链接 ``revised_from``。

    规则（与 spec §4.3 一致）：
    - 组内按 ``(disclosure_date, 入仓顺序)`` 升序；
    - 第一条 ``revision=1``；其后每出现一次新的披露，``revision`` 递增；
    - ``revised_from`` 指向上一版 ``fact_id``，形成可回溯版本链；
    - 同一披露日的多条记录保留稳定顺序，版本号仍依次递增。

    输入记录需已通过 :func:`validate_fact_row`；本函数不做网络请求。
    """
    groups: dict[tuple[str, Optional[str], str], list[dict[str, Any]]] = {}
    order: list[tuple[str, Optional[str], str]] = []
    for idx, rec in enumerate(records):
        key = (str(rec["code"]),
               normalize_date(rec["report_period"]).isoformat()
               if rec.get("report_period") else None,
               str(rec["field"]))
        groups.setdefault(key, []).append((idx, rec))
        if key not in order:
            order.append(key)

    out: list[dict[str, Any]] = []
    for key in order:
        rows = sorted(groups[key], key=lambda t: (
            normalize_date(t[1]["disclosure_date"]).isoformat(), t[0]))
        prev_id: Optional[str] = None
        for rev, (_idx, rec) in enumerate(rows, start=1):
            code, period, field = key
            disc = normalize_date(rec["disclosure_date"]).isoformat()
            rec = dict(rec)
            rec["code"] = code
            rec["report_period"] = period
            rec["field"] = field
            rec["disclosure_date"] = disc
            rec["revision"] = rev
            rec["revised_from"] = prev_id
            rec["fact_id"] = fact_ident(code, period, field, disc, rev)
            prev_id = rec["fact_id"]
            out.append(rec)
    return out


def utcnow_iso() -> str:
    """本机回填时间戳（ISO 8601，秒级）。"""
    return datetime.now().replace(microsecond=0).isoformat()
