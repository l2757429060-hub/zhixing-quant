"""金融语料自采 → 规则转换 → 老师自蒸馏 → 混入训练 的离线管线。

只做数据构造，不触碰选股主流程与训练循环：

1. ``crawl``：从白名单源抓标题/摘要/链接/时间，落盘
   ``data/qwen_tuning/corpus/raw/<日期>.jsonl``；抓不到或被反爬只记录错误、按源跳过。
2. ``build``：规则优先（不依赖模型）把 raw 转成训练样本，追加写入
   ``data/qwen_tuning/corpus/train_mix.jsonl``，按 hash 去重，单文件上限 2000 行、
   超出按最早淘汰。
3. ``distill``：8081 老师在线时，挑量价/资金/情绪/轮动相关条目让老师产出因子样本，
   走 ``tasks.parse_json_object`` + ``validate_factor_expr`` 校验、``scoring.structural_key``
   去重；离线属于正常路径，直接跳过。

训练循环（``self_train_loop.py``）每轮按 15% 上限轮转切片混入本文件；所以这里宁少勿脏：
数字追溯不到原文的条目直接丢弃，不灌长文。

CLI::

    python -m qwen_tuning.corpus_builder --limit 30
    python -m qwen_tuning.corpus_builder --limit 60 --distill 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urljoin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "qwen_tuning" / "corpus" / "raw"
TRAIN_MIX = PROJECT_ROOT / "data" / "qwen_tuning" / "corpus" / "train_mix.jsonl"

MAX_MIX_ROWS = 2000
HTTP_TIMEOUT = 15
HTTP_RETRIES = 2
DOMAIN_INTERVAL = 1.0  # 单域名两次请求最小间隔（秒）
TEACHER_HEALTH_URL = "http://127.0.0.1:8081/health"
TEACHER_CHAT_URL = "http://127.0.0.1:8081/v1/chat/completions"
TEACHER_MODEL = "qwen4"
DISTILL_DEFAULT_LIMIT = 10
DISTILL_TIME_LIMIT = 300  # 单次蒸馏总耗时上限（秒）
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# ---------------------------------------------------------------------------
# 源白名单：写死在 SOURCES，可通过 enabled=false 或 --sources 禁用。
# kind: announcement=公告/研报类；macro=宏观/概念知识；news=普通财经新闻。
# ---------------------------------------------------------------------------
SOURCES: list[dict[str, Any]] = [
    {
        "id": "eastmoney_announcement",
        "name": "东方财富公告",
        "kind": "announcement",
        "enabled": True,
        "url": (
            "https://np-anotice-stock.eastmoney.com/api/security/ann?"
            "sr=-1&page_size=30&page_index=1&ann_type=A&client_source=web"
        ),
        "format": "em_ann",
    },
    {
        "id": "sina_roll",
        "name": "新浪财经滚动",
        "kind": "news",
        "enabled": True,
        "url": "https://feed.mix.sina.com.cn/api/roll/get?pageid=153&lid=2516&num=30&page=1",
        "format": "sina",
    },
    {
        "id": "cninfo_announcement",
        "name": "巨潮资讯公告",
        "kind": "announcement",
        "enabled": True,
        "url": "https://www.cninfo.com.cn/new/hisAnnouncement/query",
        "format": "cninfo",
        "method": "POST",
    },
    {
        "id": "stats_gov",
        "name": "国家统计局",
        "kind": "macro",
        "enabled": True,
        "url": "http://www.stats.gov.cn/sj/zxfb/",
        "format": "html_list",
    },
    {
        "id": "pbc_gov",
        "name": "央行公开信息",
        "kind": "macro",
        "enabled": True,
        "url": "http://www.pbc.gov.cn/zhengcehuobisi/125207/125213/125431/125475/index.html",
        "format": "html_list",
    },
]

# 公告/研报类关键词（按优先级匹配，先命中先归类）
_ANNO_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("buyback", ("回购", "购回公司股份")),
    ("shareholder_increase", ("增持", "股东增持", "拟增持")),
    ("shareholder_decrease", ("减持", "股东减持", "拟减持", "套现")),
    ("earnings_forecast", ("业绩预告", "预增", "预减", "扭亏", "亏损", "净利增长", "年报", "季报", "业绩快报")),
    ("major_contract", ("中标", "签订合同", "重大合同", "签约", "框架协议")),
    ("dividend", ("分红", "派息", "股利", "每10股")),
    ("suspension", ("停牌", "复牌")),
]
_POSITIVE_WORDS = ("回购", "增持", "中标", "签约", "分红", "派息", "预增", "扭亏", "复牌")
_NEGATIVE_WORDS = ("减持", "套现", "预减", "亏损", "停牌", "处罚", "违约", "退市")

# 蒸馏选题方向：量价 / 资金 / 情绪 / 行业轮动
_DISTILL_KEYWORDS = (
    "量", "价", "成交", "资金", "情绪", "换手", "轮动", "板块", "涨停", "跌停",
    "主力", "趋势", "波动", "题材", "热度", "融资", "北向", "量能", "成交额",
)

_WS = re.compile(r"\s+")
_DATE_RE = re.compile(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}")
_DIGIT_RUN = re.compile(r"\d+(?:\.\d+)?")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _clean(text: Any) -> str:
    if text is None:
        return ""
    return _WS.sub(" ", str(text)).strip()


def normalize_title(title: str) -> str:
    return _clean(title).lower()


def hash_item(title: str, url: str) -> str:
    """规范化标题 + URL 的 sha1 前 16 位，跨天去重。"""
    basis = f"{normalize_title(title)}|{url.strip()}"
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()[:16]


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _digits(text: str) -> list[str]:
    return _DIGIT_RUN.findall(text or "")


def numbers_traceable(answer: str, source: str) -> bool:
    """answer 里出现的每个数字片段都必须能在原文片段中找到；做不到就丢弃该条。"""
    source_digits = set(_DIGIT_RUN.findall(source or ""))
    for digit in _DIGIT_RUN.findall(answer or ""):
        if digit not in source_digits:
            return False
    return True


# ---------------------------------------------------------------------------
# HTTP：超时 15s、重试 2 次、单域名间隔 ≥1s、UA 伪装；失败抛异常由调用方按源跳过
# ---------------------------------------------------------------------------
_domain_last: dict[str, float] = {}


def _domain(url: str) -> str:
    return re.sub(r"^https?://", "", url).split("/")[0]


def _throttle(url: str) -> None:
    domain = _domain(url)
    last = _domain_last.get(domain, 0.0)
    wait = DOMAIN_INTERVAL - (time.monotonic() - last)
    if wait > 0:
        time.sleep(wait)
    _domain_last[domain] = time.monotonic()


def _http_request(
    source: dict[str, Any],
    session: Any = None,
) -> Any:
    import requests

    session = session or requests
    url = source["url"]
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "zh-CN,zh;q=0.9"}
    method = source.get("method", "GET").upper()
    payload: dict[str, Any] = {}
    if method == "POST":
        payload["data"] = {
            "pageNum": "1",
            "pageSize": "30",
            "column": "szse",
            "tabName": "fulltext",
            "isHLtitle": "true",
        }
    last_exc: Exception | None = None
    for attempt in range(HTTP_RETRIES + 1):
        _throttle(url)
        try:
            if method == "POST":
                resp = session.post(url, headers=headers, timeout=HTTP_TIMEOUT, **payload)
            else:
                resp = session.get(url, headers=headers, timeout=HTTP_TIMEOUT)
            if resp.status_code >= 500:
                raise RuntimeError(f"HTTP {resp.status_code}")
            # 政府站点常为 GB2312/GBK，不修正编码会解析出乱码标题
            if "text" in resp.headers.get("content-type", ""):
                resp.encoding = resp.apparent_encoding or resp.encoding
            return resp
        except Exception as exc:  # noqa: BLE001 - 按源跳过，不让整批失败
            last_exc = exc
            if attempt < HTTP_RETRIES:
                time.sleep(1.0)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 各源解析：返回 {title, summary, url, published_at} 列表
# ---------------------------------------------------------------------------
def _parse_em_ann(payload: Any, base_url: str) -> list[dict[str, str]]:
    items = ((payload or {}).get("data") or {}).get("list") or []
    out: list[dict[str, str]] = []
    for item in items:
        title = _clean(item.get("title") or item.get("title_ch"))
        if not title:
            continue
        codes = item.get("codes") or []
        stock_code = codes[0].get("stock_code", "") if codes else ""
        short_name = codes[0].get("short_name", "") if codes else ""
        columns = item.get("columns") or []
        column_name = columns[0].get("column_name", "") if columns else ""
        art_code = item.get("art_code") or ""
        url = (
            f"https://data.eastmoney.com/notices/detail/{stock_code}/{art_code}.html"
            if art_code else base_url
        )
        summary = _clean(f"{short_name} {column_name}")
        out.append({
            "title": title,
            "summary": summary,
            "url": url,
            "published_at": _clean((item.get("display_time") or "")[:10]),
        })
    return out


def _parse_sina(payload: Any, base_url: str) -> list[dict[str, str]]:
    items = ((payload or {}).get("result") or {}).get("data") or []
    out: list[dict[str, str]] = []
    for item in items:
        title = _clean(item.get("title"))
        if not title:
            continue
        ts = item.get("ctime") or item.get("created_at") or ""
        published = ""
        try:
            published = datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M") if ts else ""
        except (TypeError, ValueError, OSError):
            published = _clean(ts)
        out.append({
            "title": title,
            "summary": _clean(item.get("intro") or item.get("summary") or item.get("wapsummary") or ""),
            "url": urljoin(base_url, item.get("url") or item.get("wapurl") or ""),
            "published_at": published,
        })
    return out


def _parse_cninfo(payload: Any, base_url: str) -> list[dict[str, str]]:
    items = (payload or {}).get("announcements") or []
    out: list[dict[str, str]] = []
    for item in items:
        title = _clean(item.get("announcementTitle"))
        if not title:
            continue
        ts = item.get("announcementTime")
        published = ""
        try:
            published = datetime.fromtimestamp(int(ts) / 1000).strftime("%Y-%m-%d") if ts else ""
        except (TypeError, ValueError, OSError):
            published = _clean(ts)
        adjunct = item.get("adjunctUrl") or ""
        url = f"http://static.cninfo.com.cn/{adjunct}" if adjunct else base_url
        out.append({
            "title": title,
            "summary": _clean(item.get("announcementTypeName") or ""),
            "url": url,
            "published_at": published,
        })
    return out


_NAV_TEXTS = {"english version", "中文版", "首页", "更多", "下一页", "上一页", "登录", "注册"}


def _parse_html_list(html: str, base_url: str) -> list[dict[str, str]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        text = _clean(a.get_text())
        if len(text) < 8 or text.lower() in _NAV_TEXTS:
            continue
        url = urljoin(base_url, a["href"])
        if not url.startswith("http") or url in seen:
            continue
        parent_text = _clean(a.parent.get_text(" ", strip=True)) if a.parent else text
        match = _DATE_RE.search(parent_text)
        seen.add(url)
        out.append({
            "title": text,
            "summary": "",
            "url": url,
            "published_at": match.group(0) if match else "",
        })
    return out[:30]


_PARSERS: dict[str, Callable[[Any, str], list[dict[str, str]]]] = {
    "em_ann": _parse_em_ann,
    "sina": _parse_sina,
    "cninfo": _parse_cninfo,
}


def fetch_source(source: dict[str, Any], session: Any = None) -> list[dict[str, str]]:
    """抓取并解析单个源；任何异常向上抛，由 crawl 按源记录并跳过。"""
    resp = _http_request(source, session=session)
    fmt = source["format"]
    if fmt == "html_list":
        return _parse_html_list(resp.text, source["url"])
    payload = resp.json()
    return _PARSERS[fmt](payload, source["url"])


def _make_raw(source: dict[str, Any], item: dict[str, str]) -> dict[str, Any]:
    title = item["title"]
    url = item["url"]
    return {
        "source": source["id"],
        "url": url,
        "title": title,
        "summary": item.get("summary", ""),
        "published_at": item.get("published_at", ""),
        "fetched_at": _iso_now(),
        "hash": hash_item(title, url),
    }


# ---------------------------------------------------------------------------
# 抓取落盘
# ---------------------------------------------------------------------------
def _load_raw_hashes(raw_dir: Path, days: int | None = None) -> set[str]:
    hashes: set[str] = set()
    if not raw_dir.exists():
        return hashes
    cutoff = None
    if days:
        cutoff = datetime.now().timestamp() - days * 86400
    for path in sorted(raw_dir.glob("*.jsonl")):
        if cutoff is not None and path.stat().st_mtime < cutoff:
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                hashes.add(json.loads(line)["hash"])
            except (json.JSONDecodeError, KeyError):
                continue
    return hashes


def _iter_raw(raw_dir: Path, days: int | None = None) -> Iterable[dict[str, Any]]:
    if not raw_dir.exists():
        return
    cutoff = None
    if days:
        cutoff = datetime.now().timestamp() - days * 86400
    for path in sorted(raw_dir.glob("*.jsonl")):
        if cutoff is not None and path.stat().st_mtime < cutoff:
            continue
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def crawl(
    limit: int = 60,
    sources: list[str] | None = None,
    raw_dir: Path = RAW_DIR,
    session: Any = None,
) -> dict[str, Any]:
    """抓各源标题/摘要/链接/时间，去重后按日期落盘。返回各源成功/失败统计。"""
    selected = [
        s for s in SOURCES
        if s["enabled"] and (not sources or s["id"] in sources)
    ]
    stats: dict[str, Any] = {"sources": {}, "added": 0, "skipped_dup": 0, "raw_path": ""}
    raws: list[dict[str, Any]] = []
    # 按源均分配额，避免首个源把整条 limit 吃光，保证语料来源均衡
    quota = max(1, math.ceil(limit / max(1, len(selected))))
    for source in selected:
        try:
            items = fetch_source(source, session=session)
            stats["sources"][source["id"]] = {"ok": len(items), "error": ""}
        except Exception as exc:  # noqa: BLE001 - 单源失败不影响整批
            stats["sources"][source["id"]] = {"ok": 0, "error": f"{type(exc).__name__}: {exc}"}
            continue
        for item in items[:quota]:
            if len(raws) >= limit:
                break
            raws.append(_make_raw(source, item))

    existing = _load_raw_hashes(raw_dir)
    fresh = [r for r in raws if r["hash"] not in existing]
    stats["skipped_dup"] = len(raws) - len(fresh)

    if fresh:
        raw_dir.mkdir(parents=True, exist_ok=True)
        path = raw_dir / f"{_today()}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            for record in fresh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        stats["raw_path"] = str(path)
    stats["added"] = len(fresh)
    return stats


# ---------------------------------------------------------------------------
# 规则转换（不依赖模型）
# ---------------------------------------------------------------------------
_COMPANY_RE = re.compile(
    r"[一-龥A-Za-z0-9]{2,12}?(?:股份|集团|控股|药业|医药|科技|电子|银行|能源|化工|食品|汽车|重工|建设|环境|材料)"
)


def _extract_event_type(text: str) -> str | None:
    # 央行“逆回购”是公开市场操作，不是上市公司回购，先剔除避免误判
    text = text.replace("逆回购", "")
    for event_type, words in _ANNO_RULES:
        if any(word in text for word in words):
            return event_type
    return None


def _extract_amount(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*亿\s*元", text)
    if m:
        return round(float(m.group(1)) * 1e8, 2)
    m = re.search(r"(\d+(?:\.\d+)?)\s*万\s*元", text)
    if m:
        return round(float(m.group(1)) * 1e4, 2)
    m = re.search(r"(\d+(?:\.\d+)?)\s*元", text)
    if m:
        return round(float(m.group(1)), 2)
    return None


def _extract_ratio(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    return float(m.group(1)) if m else None


def _extract_company(text: str) -> str | None:
    m = _COMPANY_RE.search(text)
    if not m:
        return None
    return re.sub(r"^(关于同意|关于|同意|获悉)", "", m.group(0)) or None


def _direction(text: str) -> int:
    if any(w in text for w in _POSITIVE_WORDS):
        return 1
    if any(w in text for w in _NEGATIVE_WORDS):
        return -1
    return 0


def _refine(text: str, limit: int = 200) -> str:
    text = _clean(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    last_period = max(cut.rfind("。"), cut.rfind("；"), cut.rfind("，"))
    if last_period >= limit // 2:
        cut = cut[: last_period + 1]
    return cut.rstrip("，；、 ")


def _make_question(title: str) -> str:
    if re.search(r"[？?]$|怎么|为何|为什么|如何|哪些|什么是", title):
        return f"问题：{title}"
    return f"请依据资料说明：{title}"


_ANNOUNCEMENT_SOURCES = {"eastmoney_announcement", "cninfo_announcement"}
# 标题里带这些实质信息才算知识类可用；纯日期/栏目名不算
_FACT_HINT = re.compile(r"%|亿|万|利率|指数|利润|价格|消费|PMI|CPI|GDP|就业|存款|贷款|汇率|储备|增长|下降|增幅")
# 财经领域相关词：知识类条目至少命中一个，剔除境外社会/娱乐等无关新闻
_FINANCE_RELEVANCE = re.compile(
    r"股|债|利率|央行|银行|证券|指数|通胀|汇率|人民币|A股|港股|美股|成交|资金|"
    r"板块|上市|回购|减持|增持|利润|消费|价格|PMI|CPI|PPI|贷款|存款|外汇|黄金|原油|"
    r"经济|融资|北向|换手|美元|欧元|财政|税收|出口|进口|贸易|逆回购|MLF|LPR"
)


def _is_notice(raw: dict[str, Any]) -> bool:
    # 公告兜底只用于公告源；宏观/新闻源里的“公告”字样不按公告抽取
    return raw.get("source") in _ANNOUNCEMENT_SOURCES


def _convert_announcement(raw: dict[str, Any]) -> dict[str, Any] | None:
    text = f"{raw['title']} {raw.get('summary', '')}"
    event_type = _extract_event_type(text)
    if event_type is None and _is_notice(raw):
        event_type = "other"  # 诉讼/捐赠/回函等无明确多空方向的公告兜底
    if event_type is None:
        return None
    company = _extract_company(text)
    amount = _extract_amount(text)
    ratio = _extract_ratio(text)
    direction = _direction(text)
    summary = _refine(raw["title"], 60)
    if not summary:
        return None
    obj: dict[str, Any] = {
        "event_type": event_type,
        "company": company,
        "direction": direction,
        "strength": 0.6 if direction != 0 else 0.4,
        "confidence": 0.5,
        "amount_yuan": amount,
        "ratio_pct": ratio,
        "horizon_days": 30,
        "summary": summary,
    }
    # 金额/比例均由原文正则抽取（单位换算成元/百分数），不存在编造数字；
    # schema 常数（力度/把握/期限）不参与原文追溯判定。
    return {
        "task": "announcement_extract",
        "user": "从这条公告里抽取公司、事件类型、关键金额、影响方向。",
        "assistant": json.dumps(obj, ensure_ascii=False),
    }


def _convert_kb(raw: dict[str, Any]) -> dict[str, Any] | None:
    source_text = f"{raw['title']} {raw.get('summary', '')}"
    summary = raw.get("summary", "")
    answer = _refine(summary or raw["title"], 200)
    if not answer:
        return None
    # 实质性门槛：摘要够长，或标题带可复述的事实（数字/指标/宏观词）；薄栏目名直接丢
    substantive = len(_clean(summary)) >= 20 or bool(_FACT_HINT.search(raw["title"]))
    if not substantive:
        return None
    # 领域相关性：只保留财经/宏观相关条目，社会娱乐新闻不进训练集
    if not _FINANCE_RELEVANCE.search(source_text):
        return None
    if not numbers_traceable(answer, source_text):
        return None
    obj = {"answer": answer, "sources": [raw["source"]]}
    return {
        "task": "kb_qa",
        "user": _make_question(raw["title"]),
        "assistant": json.dumps(obj, ensure_ascii=False),
    }


def convert(raw: dict[str, Any]) -> dict[str, Any] | None:
    """把一条 raw 转成训练样本；不可追溯/信息不足返回 None（宁少勿脏）。"""
    title = _clean(raw.get("title", ""))
    if not title:
        return None
    announcement = _convert_announcement(raw)
    if announcement is not None:
        return announcement
    return _convert_kb(raw)


# ---------------------------------------------------------------------------
# train_mix 读写：追加、hash 去重、2000 行上限按最早淘汰
# ---------------------------------------------------------------------------
def load_mix_rows(path: Path = TRAIN_MIX) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _row_hash(row: dict[str, Any]) -> str:
    origin = row.get("_origin") or {}
    return str(origin.get("hash") or "")


def write_mix(rows: list[dict[str, Any]], path: Path = TRAIN_MIX, max_rows: int = MAX_MIX_ROWS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = rows[-max_rows:] if len(rows) > max_rows else rows
    with path.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(
    raw_dir: Path = RAW_DIR,
    mix_path: Path = TRAIN_MIX,
    days: int = 7,
    max_rows: int = MAX_MIX_ROWS,
) -> dict[str, Any]:
    """把 raw 规则转换为 train_mix 样本；返回新增/丢弃/总数统计。"""
    existing = load_mix_rows(mix_path)
    seen_hashes = {_row_hash(r) for r in existing if _row_hash(r)}
    new_rows: list[dict[str, Any]] = []
    dropped = 0
    for raw in _iter_raw(raw_dir, days=days):
        if raw["hash"] in seen_hashes:
            continue
        row = convert(raw)
        if row is None:
            dropped += 1
            continue
        row["_origin"] = {
            "source": raw["source"],
            "url": raw["url"],
            "hash": raw["hash"],
        }
        seen_hashes.add(raw["hash"])
        new_rows.append(row)

    all_rows = existing + new_rows
    write_mix(all_rows, mix_path, max_rows=max_rows)
    distribution: dict[str, int] = {}
    for row in all_rows:
        distribution[row.get("task", "")] = distribution.get(row.get("task", ""), 0) + 1
    return {
        "added": len(new_rows),
        "dropped": dropped,
        "total": len(all_rows[-max_rows:]),
        "distribution": distribution,
    }


# ---------------------------------------------------------------------------
# 自蒸馏：老师在线才跑，离线是正常路径
# ---------------------------------------------------------------------------
def _teacher_health(session: Any = None, health_url: str = TEACHER_HEALTH_URL) -> bool:
    import requests

    session = session or requests
    try:
        resp = session.get(health_url, timeout=3)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def _is_distill_relevant(raw: dict[str, Any]) -> bool:
    text = f"{raw['title']} {raw.get('summary', '')}"
    return any(word in text for word in _DISTILL_KEYWORDS)


def _teacher_chat(
    raw: dict[str, Any],
    system_prompt: str,
    session: Any = None,
    chat_url: str = TEACHER_CHAT_URL,
) -> str:
    import requests

    session = session or requests
    prompt = f"研究想法：{_refine(raw['title'], 60)}\n材料摘要：{_refine(raw.get('summary', ''), 200)}"
    payload = {
        "model": TEACHER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
    }
    resp = session.post(chat_url, json=payload, headers={"User-Agent": USER_AGENT}, timeout=120)
    resp.raise_for_status()
    body = resp.json()
    return body["choices"][0]["message"]["content"]


def distill(
    raw_dir: Path = RAW_DIR,
    mix_path: Path = TRAIN_MIX,
    limit: int = DISTILL_DEFAULT_LIMIT,
    time_limit: int = DISTILL_TIME_LIMIT,
    session: Any = None,
    health_url: str = TEACHER_HEALTH_URL,
    chat_url: str = TEACHER_CHAT_URL,
) -> dict[str, Any]:
    """挑量价/资金/情绪/轮动相关条目让老师产出因子样本；离线跳过。"""
    if not _teacher_health(session=session, health_url=health_url):
        print("老师未启动，本次跳过蒸馏", flush=True)
        return {"skipped": True, "qualified": 0, "rejected": 0}

    from qwen_tuning.scoring import structural_key
    from qwen_tuning.tasks import TASKS, parse_json_object, validate_factor_expr

    candidates = [r for r in _iter_raw(raw_dir) if _is_distill_relevant(r)][:limit]
    existing = load_mix_rows(mix_path)
    used_exprs: set[str] = set()
    used_structs: set[str] = set()
    for row in existing:
        if row.get("task") != "factor_expr":
            continue
        try:
            expr = json.loads(row["assistant"])["expression"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        used_exprs.add(expr)
        used_structs.add(structural_key(expr))

    qualified: list[dict[str, Any]] = []
    rejected = 0
    started = time.monotonic()
    for raw in candidates:
        if len(qualified) >= limit:
            break
        if time.monotonic() - started > time_limit:
            print(f"[distill] 超过 {time_limit}s 上限，停止蒸馏", flush=True)
            break
        try:
            content = _teacher_chat(raw, TASKS["factor_expr"].system_prompt, session, chat_url=chat_url)
            obj = parse_json_object(content)
            errors = validate_factor_expr(obj)
            if errors:
                rejected += 1
                continue
            expr = obj["expression"]
            if expr in used_exprs or structural_key(expr) in used_structs:
                rejected += 1
                continue
            used_exprs.add(expr)
            used_structs.add(structural_key(expr))
            qualified.append({
                "task": "factor_expr",
                "user": f"研究想法：{_refine(raw['title'], 60)}",
                "assistant": json.dumps(obj, ensure_ascii=False),
                "_origin": {"source": raw["source"], "url": raw["url"], "hash": raw["hash"]},
            })
        except Exception as exc:  # noqa: BLE001 - 单条失败只记录，不重试风暴
            rejected += 1
            print(f"[distill] 条目失败：{type(exc).__name__}: {str(exc)[:120]}", flush=True)

    if qualified:
        write_mix(existing + qualified, mix_path)
    return {"skipped": False, "qualified": len(qualified), "rejected": rejected, "candidates": len(candidates)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_source_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="金融语料自采 → 转换 → 自蒸馏管线")
    parser.add_argument("--limit", type=int, default=60, help="单次抓取条数上限（默认 60）")
    parser.add_argument("--sources", default="", help="逗号分隔的源 id 白名单，默认全部启用源")
    parser.add_argument("--days", type=int, default=7, help="参与转换/去重的 raw 天数窗口（默认 7）")
    parser.add_argument("--distill", type=int, default=0, help="蒸馏条数上限（默认 0=不蒸馏）")
    args = parser.parse_args(argv)

    source_filter = _parse_source_list(args.sources)
    crawl_stats = crawl(limit=args.limit, sources=source_filter or None)
    build_stats = build(days=args.days)
    distill_stats: dict[str, Any] = {"skipped": True, "qualified": 0, "rejected": 0}
    if args.distill > 0:
        distill_stats = distill(limit=args.distill)

    report = {"crawl": crawl_stats, "build": build_stats, "distill": distill_stats}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
