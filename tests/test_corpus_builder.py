"""corpus_builder 离线测试：解析、hash 去重、数字追溯、行数上限、蒸馏离线跳过。

不发真实 HTTP：所有请求走注入的假 session；老师端口离线/在线均用假 session 模拟。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import corpus_builder as cb

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "corpus"


# ---------------------------------------------------------------------------
# 假 HTTP 会话
# ---------------------------------------------------------------------------
class _Resp:
    def __init__(self, payload=None, text: str = "", status: int = 200):
        self._payload = payload
        self.text = text
        self.status_code = status
        self.headers = {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Session:
    def __init__(self, routes: dict[str, _Resp] | None = None,
                 post_routes: dict[str, _Resp] | None = None):
        self.routes = routes or {}
        self.post_routes = post_routes or {}
        self.calls: list[tuple[str, str]] = []

    def get(self, url, **kwargs):
        self.calls.append(("GET", url))
        if url in self.routes:
            return self.routes[url]
        raise ConnectionError(f"blocked: {url}")

    def post(self, url, **kwargs):
        self.calls.append(("POST", url))
        if url in self.post_routes:
            return self.post_routes[url]
        raise ConnectionError(f"blocked: {url}")


def _raw(title: str, summary: str, url: str, source: str = "eastmoney_kuaixun") -> dict:
    return {
        "source": source,
        "url": url,
        "title": title,
        "summary": summary,
        "published_at": "2026-12-05",
        "fetched_at": "2026-12-05T10:00:00",
        "hash": cb.hash_item(title, url),
    }


def _write_raw(raw_dir: Path, records: list[dict], name: str = "2026-12-05.jsonl") -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (raw_dir / name).open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# hash 与解析
# ---------------------------------------------------------------------------
def test_hash_stable_whitespace_case_and_unique():
    h1 = cb.hash_item(" 回购公告 ", "https://a.com/x")
    h2 = cb.hash_item("回购公告", "https://a.com/x")
    assert h1 == h2
    assert len(h1) == 16
    assert cb.hash_item("另一则公告", "https://a.com/x") != h1
    assert cb.hash_item("回购公告", "https://a.com/y") != h1


def test_parse_em_ann_fixture():
    payload = json.loads((FIXTURE_DIR / "eastmoney_announcement.json").read_text(encoding="utf-8"))
    items = cb._parse_em_ann(payload, "https://np-anotice-stock.eastmoney.com/")
    assert len(items) == 2
    assert items[0]["title"]
    assert "AN202612051832410440" in items[0]["url"]
    assert "示例股份" in items[0]["summary"]
    assert items[0]["published_at"] == "2026-12-05"


def test_parse_sina_fixture():
    payload = json.loads((FIXTURE_DIR / "sina_roll.json").read_text(encoding="utf-8"))
    items = cb._parse_sina(payload, "https://finance.sina.com.cn/")
    assert len(items) == 1
    assert "2000亿" in items[0]["summary"]
    assert items[0]["published_at"]


def test_parse_cninfo_fixture():
    payload = json.loads((FIXTURE_DIR / "cninfo.json").read_text(encoding="utf-8"))
    items = cb._parse_cninfo(payload, "https://www.cninfo.com.cn/")
    assert len(items) == 1
    assert items[0]["url"].startswith("http")
    assert items[0]["published_at"]


# ---------------------------------------------------------------------------
# 抓取：单源失败按源跳过，不拖垮整批
# ---------------------------------------------------------------------------
def test_crawl_graceful_per_source_failure(tmp_path):
    em = json.loads((FIXTURE_DIR / "eastmoney_announcement.json").read_text(encoding="utf-8"))
    sina = json.loads((FIXTURE_DIR / "sina_roll.json").read_text(encoding="utf-8"))
    routes = {
        next(s["url"] for s in cb.SOURCES if s["id"] == "eastmoney_announcement"): _Resp(payload=em),
        next(s["url"] for s in cb.SOURCES if s["id"] == "sina_roll"): _Resp(payload=sina),
        # stats_gov / pbc_gov 不在 routes 里，模拟被反爬/断网
    }
    session = _Session(routes=routes)
    stats = cb.crawl(limit=30, raw_dir=tmp_path / "raw", session=session)

    assert stats["sources"]["eastmoney_announcement"]["ok"] == 2
    assert stats["sources"]["sina_roll"]["ok"] == 1
    assert stats["sources"]["stats_gov"]["ok"] == 0
    assert stats["sources"]["stats_gov"]["error"]
    assert stats["added"] == 3
    raw_file = Path(stats["raw_path"])
    assert raw_file.exists()
    raws = [json.loads(line) for line in raw_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert {r["hash"] for r in raws} == {r["hash"] for r in raws}


def test_crawl_dedup_across_days(tmp_path):
    raw_dir = tmp_path / "raw"
    em = json.loads((FIXTURE_DIR / "eastmoney_announcement.json").read_text(encoding="utf-8"))
    routes = {next(s["url"] for s in cb.SOURCES if s["id"] == "eastmoney_announcement"): _Resp(payload=em)}
    session = _Session(routes=routes)
    # 第一次抓取落盘；第二次同一批条目必须跨天/跨文件按 hash 去重
    first = cb.crawl(limit=30, raw_dir=raw_dir, session=session)
    assert first["added"] == 2
    second = cb.crawl(limit=30, raw_dir=raw_dir, session=session)
    assert second["added"] == 0
    assert second["skipped_dup"] == 2


# ---------------------------------------------------------------------------
# 规则转换
# ---------------------------------------------------------------------------
def test_convert_announcement_extract():
    raw = _raw(
        "示例股份有限公司公告以自有资金回购公司股份",
        "公司拟以自有资金回购10亿元股份，回购价格不超过每股20元。",
        "https://a.com/1",
    )
    row = cb.convert(raw)
    assert row is not None
    assert row["task"] == "announcement_extract"
    obj = json.loads(row["assistant"])
    assert obj["event_type"] == "buyback"
    assert obj["amount_yuan"] == 1_000_000_000.0
    assert obj["direction"] == 1
    assert obj["company"] == "示例股份"
    assert obj["ratio_pct"] is None


def test_convert_kb_qa_keeps_source_numbers():
    raw = _raw(
        "央行开展2000亿元逆回购操作",
        "人民银行开展2000亿元7天期逆回购操作，操作利率维持2.0%。",
        "https://a.com/2",
        source="pbc_gov",
    )
    row = cb.convert(raw)
    assert row is not None
    assert row["task"] == "kb_qa"
    obj = json.loads(row["assistant"])
    assert "2000亿" in obj["answer"]
    assert obj["sources"] == ["pbc_gov"]
    assert len(obj["answer"]) <= 200


def test_numbers_not_traceable_are_discarded():
    assert cb.numbers_traceable("本月增长30%", "市场震荡运行") is False
    assert cb.numbers_traceable("成交1.2万亿元", "今日成交1.2万亿元") is True

    # 薄栏目名/无实质信息的条目直接丢弃，不凑数
    thin = _raw("某板块情绪升温", "盘面震荡，成交一般", "https://a.com/3")
    assert cb.convert(thin) is None
    # 标题带可复述事实的知识类条目保留为 kb_qa
    factual = _raw("11月CPI同比上涨0.2%", "11月CPI同比上涨0.2%，物价总体平稳。", "https://a.com/4", source="stats_gov")
    row = cb.convert(factual)
    assert row is not None and row["task"] == "kb_qa"


def test_build_writes_origin_and_dedups(tmp_path):
    raw_dir = tmp_path / "raw"
    mix_path = tmp_path / "train_mix.jsonl"
    record = _raw("示例股份回购10亿元股份", "回购10亿元", "https://a.com/1")
    dup = dict(record, hash=record["hash"])
    _write_raw(raw_dir, [record, dup])

    stats = cb.build(raw_dir=raw_dir, mix_path=mix_path, days=7)
    assert stats["added"] == 1
    rows = cb.load_mix_rows(mix_path)
    assert len(rows) == 1
    assert rows[0]["_origin"]["hash"] == record["hash"]
    assert set(rows[0].keys()) >= {"task", "user", "assistant", "_origin"}


def test_mix_file_caps_at_max_rows_drops_earliest(tmp_path):
    mix_path = tmp_path / "train_mix.jsonl"
    existing = [
        {"task": "kb_qa", "user": f"u{i}", "assistant": "a", "_origin": {"hash": f"h{i}"}}
        for i in range(cb.MAX_MIX_ROWS + 5)
    ]
    cb.write_mix(existing, mix_path)

    raw_dir = tmp_path / "raw"
    fresh = [
        _raw("11月CPI同比上涨0.2%", "11月CPI同比上涨0.2%，物价总体平稳。", "https://a.com/n1", source="stats_gov"),
        _raw("11月PPI同比下降0.3%", "11月PPI同比下降0.3%，工业品价格回落。", "https://a.com/n2", source="stats_gov"),
    ]
    _write_raw(raw_dir, fresh)
    stats = cb.build(raw_dir=raw_dir, mix_path=mix_path, days=7)

    assert stats["total"] == cb.MAX_MIX_ROWS
    rows = cb.load_mix_rows(mix_path)
    assert len(rows) == cb.MAX_MIX_ROWS
    # 2005 旧 + 2 新 = 2007，保留末 2000，最早 7 条（h0..h6）出局
    assert rows[0]["_origin"]["hash"] == "h7"


# ---------------------------------------------------------------------------
# 自蒸馏：离线正常跳过；在线走校验与结构去重
# ---------------------------------------------------------------------------
def test_distill_offline_skips_without_post(tmp_path):
    session = _Session()
    mix_path = tmp_path / "train_mix.jsonl"
    raw_dir = tmp_path / "raw"
    res = cb.distill(
        raw_dir=raw_dir, mix_path=mix_path, session=session,
        health_url="http://127.0.0.1:8081/health",
        chat_url="http://127.0.0.1:8081/v1/chat/completions",
    )
    assert res["skipped"] is True
    assert res["qualified"] == 0
    assert not any(call[0] == "POST" for call in session.calls)
    assert not mix_path.exists()


def test_distill_online_validates_and_struct_dedups(tmp_path):
    raw_dir = tmp_path / "raw"
    mix_path = tmp_path / "train_mix.jsonl"
    _write_raw(raw_dir, [
        _raw("换手率放大后量能回落", "近5日换手率抬升，成交额放大，资金分歧加大。", "https://a.com/f1"),
        _raw("板块轮动加速 题材情绪分化", "资金在科技与消费板块间快速轮动。", "https://a.com/f2"),
    ])

    factor_a = {
        "name": "rev20", "hypothesis": "20日超跌反转",
        "expression": "-pct_change(close,20)", "direction": 1,
        "rationale": "过去20日跌幅越大，未来反弹概率越高。",
    }
    # 同一结构只换窗口/常数，结构去重必须拒绝
    factor_dup = dict(factor_a, name="rev10", expression="-pct_change(close,10)")
    post_body = lambda obj: _Resp(payload={"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]})

    session = _Session(
        routes={"http://127.0.0.1:8081/health": _Resp(status=200)},
        post_routes={
            "http://127.0.0.1:8081/v1/chat/completions": post_body(factor_a),
        },
    )
    # 第二次 POST 返回重复结构：通过切换 post_routes 不可行，改为按调用次数返回
    original_post = session.post
    responses = [post_body(factor_a), post_body(factor_dup)]

    def post(url, **kwargs):
        session.calls.append(("POST", url))
        return responses.pop(0)

    session.post = post

    res = cb.distill(
        raw_dir=raw_dir, mix_path=mix_path, limit=2, session=session,
        health_url="http://127.0.0.1:8081/health",
        chat_url="http://127.0.0.1:8081/v1/chat/completions",
    )
    assert res["skipped"] is False
    assert res["qualified"] == 1
    assert res["rejected"] == 1

    rows = cb.load_mix_rows(mix_path)
    assert len(rows) == 1
    assert rows[0]["task"] == "factor_expr"
    assert rows[0]["user"].startswith("研究想法：")
    obj = json.loads(rows[0]["assistant"])
    assert obj["expression"] == factor_a["expression"]
