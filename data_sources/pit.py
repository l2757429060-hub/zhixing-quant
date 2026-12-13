"""
PIT (Point-in-Time) 数据层 —— as-of 可见日对齐，消除前视偏差与幸存者偏差。

设计目标
========
1. 财报 / 公告一律按「披露日 / 公告日」（as-of 可见日）对齐，而不是报告期。
   给定 as_of 日期，只能看到 ``disclosure_date <= as_of`` 的记录；
   更正公告以更正披露日为准，更正披露日之前不得看到更正后的数值。
2. 退市股保留在股票池：退市后停止更新，但历史财务 / 公告 / 行情历史仍然可见，
   查询侧只做状态标记与过滤，底层注册不删除。
3. 接口按 as-of 查询设计，可直接被回测与 OOS 复用；本模块只读适配现有
   ``data_sources`` loader，不修改任何既有 loader。

边界（已知局限，详见 ``reports/pit_alignment_spec_2026.md``）
============================================================
- 现有 ``FundamentalsDataSource.get_finance_snapshot`` 只返回当前快照，
  不带报告期与披露日；经 ``ingest_snapshot`` 入仓的事实标记为
  ``as_of_only=True``，不能用于历史 PIT 回测，只能作为当前状态投影。
- 历史财务序列需要由持久化的披露记录回填（公告 / 定期报告库），
  本层提供存储与查询契约，回填任务由上层 pipeline 完成。
- 对齐口径、字段定义、版本语义、已知缺口以规格文档为准：
  可见性判定只使用披露日一条时间轴（spec §4.2）；更正版本链规则见
  spec §4.3；退市保留规则见 spec §4.4。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Iterable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 更正 / 修订类公告标题关键词（用于把公告记录标记为更正披露）
# ---------------------------------------------------------------------------
CORRECTION_KEYWORDS = (
    "会计差错更正", "前期会计差错更正", "差错更正", "更正公告", "更正的公告",
    "补充更正", "追溯调整", "财务报告更正", "定期报告更正", "年报更正",
    "季报更正", "报告更正", "预告更正",
)

# 持久化 schema 版本，便于后续迁移
PIT_SCHEMA_VERSION = 1


# ===========================================================================
# 日期归一化
# ===========================================================================
def normalize_date(value: Any) -> date:
    """把 str / date / datetime / Timestamp / 毫秒时间戳归一化为 ``date``。

    支持格式：``YYYY-MM-DD``、``YYYY/MM/DD``、``YYYYMMDD``、datetime/date、
    pandas Timestamp、epoch 毫秒整数（cninfo ``announcementTime`` 即毫秒）。
    解析失败抛 ``ValueError``，不静默降级。
    """
    if value is None:
        raise ValueError("normalize_date: 日期值为 None")

    if isinstance(value, date):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, (int, float)):
        # 毫秒级时间戳；秒级时间戳兜底换算。A 股披露日按北京时区取日期。
        ts = float(value)
        if ts > 1e12:  # 毫秒
            ts = ts / 1000.0
        beijing = timezone(timedelta(hours=8))
        return datetime.fromtimestamp(ts, beijing).date()

    text = str(value).strip()
    if not text:
        raise ValueError("normalize_date: 日期字符串为空")

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:len(fmt) + 2], fmt).date()
        except ValueError:
            continue
    raise ValueError(f"normalize_date: 无法解析日期 '{value}'")


def _to_iso(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    return normalize_date(value).isoformat()


def is_correction_title(title: str) -> bool:
    """标题是否命中更正 / 修订类公告关键词。"""
    if not title:
        return False
    return any(kw in title for kw in CORRECTION_KEYWORDS)


# ===========================================================================
# 记录模型（不可变）
# ===========================================================================
@dataclass(frozen=True)
class FinancialFact:
    """一条按披露日对齐的财务事实。

    Attributes:
        code: 6 位股票代码。
        report_period: 报告期期末日（如 2024-12-31）；纯当前快照无报告期时为 None。
        field: 财务字段名（如 ``net_profit``、``roe``）。
        value: 字段取值。
        disclosure_date: 披露日 / 公告日 —— PIT 可见日，as-of 对齐以此为准。
        source: 数据来源标识（loader / 文件 / 手工 fixture）。
        source_url: 来源文件 / 公告链接，便于溯源（可为空）。
        revision: 版本号；1=原始披露，>=2=更正 / 修订版本。
        revised_from: 被本版本更正的上一版 fact_id；原始披露为 None。
        as_of_only: True 表示该事实来自当前快照、无报告期 / 历史披露日，
            仅供当前状态投影，禁止用于历史回测 PIT。
        note: 备注。
        fact_id: 事实唯一标识（入仓时自动生成，可显式传入）。
    """

    code: str
    report_period: Optional[str]
    field: str
    value: Any
    disclosure_date: str
    source: str = "unknown"
    source_url: str = ""
    revision: int = 1
    revised_from: Optional[str] = None
    as_of_only: bool = False
    note: str = ""
    fact_id: str = ""

    def __post_init__(self):
        disclosure_iso = _to_iso(self.disclosure_date)
        period_iso = _to_iso(self.report_period)
        object.__setattr__(self, "disclosure_date", disclosure_iso)
        object.__setattr__(self, "report_period", period_iso)
        if not self.fact_id:
            ident = "|".join([
                self.code, str(period_iso), self.field,
                disclosure_iso, str(self.revision),
            ])
            object.__setattr__(self, "fact_id", ident)


@dataclass(frozen=True)
class AnnouncementRecord:
    """一条公告记录；可见日 = 公告日期。"""

    code: str
    disclosure_date: str
    title: str
    ann_type: str = ""
    url: str = ""
    announcement_time: Optional[Any] = None  # 原始毫秒时间戳，保留溯源
    is_correction: bool = False
    source: str = "unknown"
    report_period: Optional[str] = None  # 更正类公告指向的报告期（可空）
    source_url: str = ""  # 公告链接，便于溯源（与 url 同源，冗余保留）

    def __post_init__(self):
        object.__setattr__(self, "disclosure_date", _to_iso(self.disclosure_date))
        object.__setattr__(self, "report_period", _to_iso(self.report_period))
        # 未显式标记时，按标题关键词推导更正类别；显式传 True 予以保留。
        if not self.is_correction:
            object.__setattr__(self, "is_correction", is_correction_title(self.title))


@dataclass(frozen=True)
class UniverseMember:
    """股票池成员（含已退市）。退市不删注册，只标记状态。"""

    code: str
    name: str = ""
    listing_date: Optional[str] = None       # None=上市日期未知
    delisting_date: Optional[str] = None     # None=在市 / 退市日期未知
    source: str = "unknown"
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "listing_date", _to_iso(self.listing_date))
        object.__setattr__(self, "delisting_date", _to_iso(self.delisting_date))


@dataclass(frozen=True)
class SectorMembership:
    """板块归属区间：``valid_from <= as_of < valid_to`` 生效。

    Attributes:
        code: 6 位股票代码。
        sector: 板块 / 行业名称。
        valid_from: 区间生效日（含）。
        valid_to: 区间失效日（不含）；None=至今。
        source: 来源标识。
        snapshot: True 表示该归属来自当前行业快照、无历史区间证据；
            历史 as-of 查询默认排除，不得把当前快照当历史归属。
    """

    code: str
    sector: str
    valid_from: str
    valid_to: Optional[str] = None  # None=至今
    source: str = "unknown"
    snapshot: bool = False

    def __post_init__(self):
        object.__setattr__(self, "valid_from", _to_iso(self.valid_from))
        object.__setattr__(self, "valid_to", _to_iso(self.valid_to))


# ===========================================================================
# PIT 数据层
# ===========================================================================
class PITDataLayer:
    """as-of 查询入口；回测 / OOS 只依赖本类接口，不直接碰底层 loader。"""

    def __init__(
        self,
        facts: Optional[Iterable[FinancialFact]] = None,
        announcements: Optional[Iterable[AnnouncementRecord]] = None,
        members: Optional[Iterable[UniverseMember]] = None,
        sectors: Optional[Iterable[SectorMembership]] = None,
    ):
        self._facts: list[FinancialFact] = list(facts or [])
        self._announcements: list[AnnouncementRecord] = list(announcements or [])
        self._members: list[UniverseMember] = list(members or [])
        self._sectors: list[SectorMembership] = list(sectors or [])

    # ------------------------------------------------------------------
    # 注册 / 入仓
    # ------------------------------------------------------------------
    def add_fact(self, fact: FinancialFact) -> None:
        self._facts.append(fact)

    def add_announcement(self, record: AnnouncementRecord) -> None:
        self._announcements.append(record)

    def register_member(self, member: UniverseMember) -> None:
        # 同代码重复注册时以新记录为准（保留底层不删除已退市成员的语义）
        self._members = [m for m in self._members if m.code != member.code]
        self._members.append(member)

    def add_sector_membership(self, membership: SectorMembership) -> None:
        self._sectors.append(membership)

    # ------------------------------------------------------------------
    # 财务事实 —— as-of 查询
    # ------------------------------------------------------------------
    @staticmethod
    def _fact_key(fact: FinancialFact) -> tuple[str, Optional[str], str]:
        return (fact.code, fact.report_period, fact.field)

    def _visible_facts(self, code: str, as_of: Any,
                        report_period: Optional[Any] = None,
                        include_snapshot: bool = False) -> list[FinancialFact]:
        as_of_d = normalize_date(as_of)
        period = _to_iso(report_period) if report_period is not None else None
        visible: list[FinancialFact] = []
        for fact in self._facts:
            if fact.code != code:
                continue
            if period is not None and fact.report_period != period:
                continue
            # 快照投影（as_of_only）无报告期/历史披露日，禁止进入历史回测；
            # 仅当前状态投影（get_financial_snapshot）显式纳入。
            if fact.as_of_only and not include_snapshot:
                continue
            if normalize_date(fact.disclosure_date) <= as_of_d:
                visible.append(fact)
        return visible

    def get_financial(
        self,
        code: str,
        field: str,
        as_of: Any,
        report_period: Optional[Any] = None,
    ) -> Optional[FinancialFact]:
        """返回 as_of 当时可见的最新版本财务事实；尚未披露返回 None。

        版本选择规则：同一 (code, report_period, field) 下，
        取 ``disclosure_date <= as_of`` 中披露日最新、版本号最大的一条。
        更正披露日之前，更正后的数值不可见。
        """
        visible = [
            f for f in self._visible_facts(code, as_of, report_period)
            if f.field == field
        ]
        if not visible:
            return None
        visible.sort(key=lambda f: (f.disclosure_date, f.revision))
        return visible[-1]

    def get_financial_snapshot(self, code: str, as_of: Any) -> dict[str, Any]:
        """as_of 可见的全部字段最新值快照 ``{field: value}``。

        本方法是当前状态投影，纳入 ``as_of_only`` 快照事实；历史回测请用
        :meth:`get_financial` / :meth:`get_financial_history`（自动排除快照事实）。
        """
        visible = self._visible_facts(code, as_of, include_snapshot=True)
        latest: dict[str, FinancialFact] = {}
        for fact in visible:
            cur = latest.get(fact.field)
            new_key = (fact.report_period or "", fact.disclosure_date, fact.revision)
            if cur is None:
                latest[fact.field] = fact
                continue
            cur_key = (cur.report_period or "", cur.disclosure_date, cur.revision)
            if new_key > cur_key:
                latest[fact.field] = fact
        return {field: fact.value for field, fact in latest.items()}

    def get_financial_history(
        self,
        code: str,
        field: str,
        as_of: Any,
        report_period: Optional[Any] = None,
    ) -> list[FinancialFact]:
        """as_of 之前可见的该字段全部版本（含已被更正替代的旧版），按披露日升序。"""
        visible = [
            f for f in self._visible_facts(code, as_of, report_period)
            if f.field == field
        ]
        visible.sort(key=lambda f: (f.disclosure_date, f.revision))
        return visible

    # ------------------------------------------------------------------
    # 公告 —— as-of 查询
    # ------------------------------------------------------------------
    def get_announcements(self, code: str, as_of: Any) -> list[AnnouncementRecord]:
        """as_of 可见公告，按公告日期倒序。"""
        as_of_d = normalize_date(as_of)
        rows = [
            a for a in self._announcements
            if a.code == code and normalize_date(a.disclosure_date) <= as_of_d
        ]
        rows.sort(key=lambda a: a.disclosure_date, reverse=True)
        return rows

    # ------------------------------------------------------------------
    # 股票池 / 退市 —— as-of 查询（退市保留，不删注册）
    # ------------------------------------------------------------------
    def status_of(self, code: str, as_of: Any) -> str:
        """返回 ``listed`` / ``delisted`` / ``unknown``。"""
        member = self._find_member(code)
        if member is None:
            return "unknown"
        as_of_d = normalize_date(as_of)
        if member.delisting_date and normalize_date(member.delisting_date) <= as_of_d:
            return "delisted"
        if member.listing_date and normalize_date(member.listing_date) > as_of_d:
            return "unknown"
        return "listed"

    def _find_member(self, code: str) -> Optional[UniverseMember]:
        for m in self._members:
            if m.code == code:
                return m
        return None

    def get_member(self, code: str, as_of: Any) -> Optional[UniverseMember]:
        """成员存在且 as_of 已上市（或上市日期未知）时返回；否则 None。"""
        member = self._find_member(code)
        if member is None:
            return None
        as_of_d = normalize_date(as_of)
        if member.listing_date and normalize_date(member.listing_date) > as_of_d:
            return None
        return member

    def get_universe(
        self,
        as_of: Any,
        include_delisted: bool = True,
        alive_only: bool = False,
    ) -> list[UniverseMember]:
        """as_of 时点股票池。

        - ``include_delisted=True``：已退市成员保留在池中（去幸存者偏差），
          仅由 ``status_of`` 标记为 ``delisted``；
        - ``alive_only=True``：只返回在市成员（查询侧过滤，底层不删除）；
        - ``include_delisted=False``：剔除已退市成员，等价于 ``alive_only``。
        """
        as_of_d = normalize_date(as_of)
        result: list[UniverseMember] = []
        for member in self._members:
            if member.listing_date and normalize_date(member.listing_date) > as_of_d:
                continue
            status = "delisted" if (
                member.delisting_date
                and normalize_date(member.delisting_date) <= as_of_d
            ) else "listed"
            if alive_only or not include_delisted:
                if status == "delisted":
                    continue
            result.append(member)
        result.sort(key=lambda m: m.code)
        return result

    # ------------------------------------------------------------------
    # 板块归属 —— as-of 查询
    # ------------------------------------------------------------------
    def _sector_active(self, s: SectorMembership, as_of_d: date,
                       include_snapshot: bool) -> bool:
        if s.code and normalize_date(s.valid_from) > as_of_d:
            return False
        if s.valid_to and normalize_date(s.valid_to) <= as_of_d:
            return False
        if s.snapshot and not include_snapshot:
            return False
        return True

    def get_sector(self, code: str, as_of: Any,
                   include_snapshot: bool = False) -> Optional[str]:
        """as_of 时点板块归属。

        ``include_snapshot=False``（默认，历史回测口径）：当前行业快照归属
        不计入历史归属；``True`` 时才把快照记录纳入（当前状态投影）。
        """
        as_of_d = normalize_date(as_of)
        for s in self._sectors:
            if s.code != code:
                continue
            if not self._sector_active(s, as_of_d, include_snapshot):
                continue
            return s.sector
        return None

    def get_constituents(self, sector: str, as_of: Any,
                         include_snapshot: bool = False) -> list[str]:
        """as_of 时点属于某板块的代码列表（历史口径默认排除快照归属）。"""
        as_of_d = normalize_date(as_of)
        codes: list[str] = []
        for s in self._sectors:
            if s.sector != sector:
                continue
            if not self._sector_active(s, as_of_d, include_snapshot):
                continue
            codes.append(s.code)
        return sorted(set(codes))

    def register_sector_intervals(self, code: str,
                                  intervals: Iterable[dict[str, Any]],
                                  source: str = "interval") -> list[SectorMembership]:
        """按区间批量注册板块归属，并校验区间不重叠、日期有序。

        每条 interval：``{sector, valid_from, valid_to?}``；``valid_to`` 省略
        表示至今。区间按 ``valid_from`` 排序后相邻区间不得重叠；校验失败抛
        ``ValueError``，不写入半批数据。
        """
        parsed: list[SectorMembership] = []
        for iv in intervals:
            parsed.append(SectorMembership(
                code=str(code), sector=str(iv["sector"]),
                valid_from=iv["valid_from"], valid_to=iv.get("valid_to"),
                source=source, snapshot=False,
            ))
        parsed.sort(key=lambda s: s.valid_from)
        for prev, cur in zip(parsed, parsed[1:]):
            if prev.valid_to and normalize_date(prev.valid_to) > normalize_date(cur.valid_from):
                raise ValueError(
                    f"板块区间重叠: {code} {prev.sector}[{prev.valid_from},"
                    f"{prev.valid_to}) 与 {cur.sector}[{cur.valid_from},{cur.valid_to})")
        for m in parsed:
            self.add_sector_membership(m)
        return parsed

    # ------------------------------------------------------------------
    # 适配现有 loader（只读，不修改既有 loader 源码）
    # ------------------------------------------------------------------
    def ingest_loader_announcements(self, code: str, loader: Any,
                                   limit: int = 50) -> list[AnnouncementRecord]:
        """把现有公告 loader 的输出转换为 PIT 公告记录并入仓。

        兼容现有 ``AnnouncementsDataSource.get_announcements(code, limit)``
        返回的 ``{date, title, type, url}`` 字典列表；不调用任何新网络接口。
        """
        rows = loader.get_announcements(code, limit=limit) or []
        records: list[AnnouncementRecord] = []
        for row in rows:
            raw_date = row.get("date") or row.get("announcementTime")
            if raw_date is None:
                logger.warning("公告记录缺日期，跳过: code=%s title=%s",
                               code, row.get("title"))
                continue
            title = str(row.get("title", "") or "")
            record = AnnouncementRecord(
                code=code,
                disclosure_date=_to_iso(raw_date),
                title=title,
                ann_type=str(row.get("type", "") or ""),
                url=str(row.get("url", "") or ""),
                announcement_time=row.get("announcementTime"),
                is_correction=is_correction_title(title),
                source=getattr(loader, "__class__.__name__", "loader"),
                source_url=str(row.get("url", "") or ""),
            )
            self.add_announcement(record)
            records.append(record)
        return records

    def ingest_snapshot(self, code: str, loader: Any,
                        visible_date: Any = None) -> None:
        """把现有财务快照 loader 的当前快照登记为 as-of-only 事实。

        注意：mootdx/akshare 快照无报告期与历史披露日，入仓事实
        ``as_of_only=True``，仅供当前状态投影；历史 PIT 必须由持久化披露
        记录回填，禁止把本快照用于历史回测对齐。
        """
        snapshot = loader.get_finance_snapshot(code) or {}
        visible_iso = _to_iso(visible_date) if visible_date is not None else date.today().isoformat()
        source = getattr(loader, "__class__.__name__", "loader")
        for field, value in snapshot.items():
            if value is None:
                continue
            self.add_fact(FinancialFact(
                code=code,
                report_period=None,
                field=str(field),
                value=value,
                disclosure_date=visible_iso,
                source=source,
                revision=1,
                as_of_only=True,
                note="当前快照投影，无报告期/披露日，不可用于历史 PIT",
            ))

    @classmethod
    def from_loaders(
        cls,
        announcements_loader: Any = None,
        fundamentals_loader: Any = None,
        names_map: Optional[dict[str, str]] = None,
        industry_map: Optional[dict[str, str]] = None,
        delisting_by_code: Optional[dict[str, str]] = None,
        snapshot_visible_date: Any = None,
    ) -> "PITDataLayer":
        """组合现有 loader / 本地名单构建 PIT 层（不触发网络，除非 loader 被调用）。"""
        layer = cls()
        for code, name in (names_map or {}).items():
            layer.register_member(UniverseMember(
                code=str(code), name=str(name),
                delisting_date=(delisting_by_code or {}).get(str(code)),
                source="names_map",
            ))
        for code, sector in (industry_map or {}).items():
            # 当前行业快照无历史区间证据：标记 snapshot，历史 as-of 查询排除，
            # 仅当前状态投影（include_snapshot=True）可见。
            layer.add_sector_membership(SectorMembership(
                code=str(code), sector=str(sector),
                valid_from="1900-01-01", source="industry_map", snapshot=True,
            ))
        if fundamentals_loader is not None:
            for code in (names_map or {}):
                layer.ingest_snapshot(str(code), fundamentals_loader,
                                      visible_date=snapshot_visible_date)
        if announcements_loader is not None:
            for code in (names_map or {}):
                layer.ingest_loader_announcements(str(code), announcements_loader)
        return layer

    # ------------------------------------------------------------------
    # 持久化：供回测 / OOS 复用同一份 PIT 快照
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PIT_SCHEMA_VERSION,
            "facts": [asdict(f) for f in self._facts],
            "announcements": [asdict(a) for a in self._announcements],
            "members": [asdict(m) for m in self._members],
            "sectors": [asdict(s) for s in self._sectors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PITDataLayer":
        facts = [FinancialFact(**f) for f in data.get("facts", [])]
        announcements = [AnnouncementRecord(**a) for a in data.get("announcements", [])]
        members = [UniverseMember(**m) for m in data.get("members", [])]
        sectors = [SectorMembership(**s) for s in data.get("sectors", [])]
        return cls(facts=facts, announcements=announcements,
                   members=members, sectors=sectors)

    def save_json(self, path: Any) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")

    @classmethod
    def load_json(cls, path: Any) -> "PITDataLayer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
