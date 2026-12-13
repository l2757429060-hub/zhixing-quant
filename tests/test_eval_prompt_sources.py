"""qwen_tuning/eval_prompt_sources.py 的单测：题源三档的取题、去重与真实行情计算。

关注点：
- 不能背答案：训练集出现过的 (task, 规范化 prompt) 不得进评测题池；
- 题源优先真实：日线合成的每个数字都要能从 `data/60` 复算，阈值分支逐档验；
- 缺料不崩：语料/日线/热点缓存缺失时返回空，而不是抛异常或伪造行情。
"""
from __future__ import annotations

import json
import random
import sys
import types

import pytest

from qwen_tuning import eval_prompt_sources as eps


# ---------- 工具 ----------

def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _bars_csv(n=30, last_volume=None, close_step=0.1, base=10.0):
    """造 data/60 格式日线：date,open,high,low,close,volume,amount,turnover,market_cap。"""
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    for i in range(n):
        close = base + close_step * i
        vol = 1000.0 if (last_volume is None or i != n - 1) else last_volume
        lines.append(
            f"2026-11-{i + 1:02d},{close:.2f},{close + 0.5:.2f},{close - 0.5:.2f},"
            f"{close:.2f},{vol:.0f},123456,{3.5:.1f},10000000000"
        )
    return "\n".join(lines) + "\n"


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    distill = tmp_path / "samples.jsonl"
    train = tmp_path / "train.jsonl"
    daily = tmp_path / "60"
    daily.mkdir()
    hot = tmp_path / "hot.json"
    for attr, value in (
        ("SEEDS", seeds),
        ("DISTILL", distill),
        ("TRAIN", train),
        ("HELD_OUT_FILES", (train,)),  # train_keys 现在按多文件并集取，测试里收成单文件
        ("DAILY_DIR", daily),
        ("HOT_STOCKS", hot),
    ):
        monkeypatch.setattr(eps, attr, value)
    return types.SimpleNamespace(
        seeds=seeds, distill=distill, train=train, daily=daily, hot=hot
    )


def _stub_ideas(monkeypatch, ideas):
    mod = types.ModuleType("overnight.optimize")
    mod.base_ideas = lambda: list(ideas)
    monkeypatch.setitem(sys.modules, "overnight.optimize", mod)


def _stub_ideas_raising(monkeypatch):
    mod = types.ModuleType("overnight.optimize")

    def boom():
        raise RuntimeError("想法池不可用")

    mod.base_ideas = boom
    monkeypatch.setitem(sys.modules, "overnight.optimize", mod)


# ---------- 规范化与取值 ----------

def test_normalize_fullwidth_case_and_punctuation():
    assert eps.normalize_prompt("２０日反转！") == "20日反转"
    assert eps.normalize_prompt("VWAP 偏离。") == "vwap偏离"
    assert eps.normalize_prompt("  放量\t突破  ") == "放量突破"


def test_normalize_empty_and_none():
    assert eps.normalize_prompt("") == ""
    assert eps.normalize_prompt(None) == ""


def test_user_of_prefers_user_field():
    assert eps.user_of({"user": " 20日反转 ", "messages": []}) == " 20日反转 "


def test_user_of_falls_back_to_user_message():
    row = {"messages": [{"role": "system", "content": "s"},
                        {"role": "user", "content": "问题"}]}
    assert eps.user_of(row) == "问题"


def test_user_of_blank_user_field_falls_back():
    row = {"user": "   ", "messages": [{"role": "user", "content": "问题"}]}
    assert eps.user_of(row) == "问题"


def test_user_of_non_string_and_missing():
    assert eps.user_of({"messages": [{"role": "user", "content": 123}]}) == ""
    assert eps.user_of({}) == ""
    assert eps.user_of({"user": 42}) == ""


def test_read_jsonl_missing_file(paths):
    assert eps.read_jsonl(paths.train) == []


def test_read_jsonl_skips_blank_and_broken_lines(paths):
    paths.train.write_text(
        "\n{\"task\": \"kb_qa\"}\n坏行\n   \n{\"task\": \"factor_expr\"}\n",
        encoding="utf-8",
    )
    assert eps.read_jsonl(paths.train) == [{"task": "kb_qa"}, {"task": "factor_expr"}]


def test_prompt_key_shape():
    assert eps.prompt_key({"task": "factor_expr", "user": "20日 反转！"}) == \
        ("factor_expr", "20日反转")
    assert eps.prompt_key({}) == ("", "")


def test_train_keys_reads_train_file(paths):
    _write_jsonl(paths.train, [
        {"task": "factor_expr", "user": "20日 反转！"},
        {"task": "kb_qa", "messages": [{"role": "user", "content": "规则问"}]},
    ])
    assert eps.train_keys() == {("factor_expr", "20日反转"), ("kb_qa", "规则问")}


# ---------- 题源 1：空闲提示 ----------

def test_free_prompts_none_when_corpora_missing(paths):
    assert eps.free_prompts(set()) == {}


def test_free_prompts_groups_dedups_and_excludes_train(paths):
    _write_jsonl(paths.distill, [
        {"task": "ai_review", "user": "候选 A"},
        {"task": "ai_review", "user": "候选 a！"},   # 规范化后与上一条重复
        {"task": "kb_qa", "user": "规则问"},
        {"task": "kb_qa", "user": " "},              # 空提示丢弃
        {"task": "ai_review", "user": "已训练过"},
    ])
    _write_jsonl(paths.seeds, [
        {"task": "kb_qa", "user": "种子问"},
        {"task": "kb_qa", "user": "规则问"},          # 跨文件重复
    ])
    _write_jsonl(paths.train, [{"task": "ai_review", "user": "已训练过"}])

    free = eps.free_prompts(eps.train_keys())
    assert free["ai_review"] == ["候选 A"]
    assert free["kb_qa"] == ["规则问", "种子问"]


def test_free_prompts_strips_text_but_keeps_punctuation(paths):
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": " 问题一 。"}])
    assert eps.free_prompts(set())["kb_qa"] == ["问题一 。"]


def test_synth_announcement_dedupes_and_respects_keys():
    keys = {("announcement_extract", eps.normalize_prompt("标题：占位 正文：占位"))}
    prompts = eps.synth_announcement(40, keys, random.Random(0))
    norms = {eps.normalize_prompt(p) for p in prompts}
    assert len(prompts) == 40
    assert len(norms) == 40                     # 题面互不重复
    assert all(p.startswith("标题：") and "正文：" in p for p in prompts)
    # 期限必须写在正文里：守卫（horizon 需可回溯）才能直接吃
    assert all(("个月" in p) or ("年" in p) for p in prompts)


def test_synth_announcement_skips_prompt_already_in_keys():
    prompts = eps.synth_announcement(200, set(), random.Random(1))
    blocked = {("announcement_extract", eps.normalize_prompt(p)) for p in prompts[:5]}
    again = eps.synth_announcement(200, blocked, random.Random(1))
    assert all(eps.normalize_prompt(p) not in {k[1] for k in blocked} for p in again)


# ---------- 题源 2：真实日线合成 ----------

def test_read_bars_missing_file(paths):
    assert eps.read_bars(paths.daily / "000001.csv") == []


def test_read_bars_header_only(paths):
    path = paths.daily / "000001.csv"
    path.write_text("date,open,high,low,close,volume,amount,turnover,market_cap\n",
                    encoding="utf-8")
    assert eps.read_bars(path) == []


def test_read_bars_oserror_returns_empty(paths):
    (paths.daily / "000001.csv").mkdir()  # 目录冒充文件：read_text 抛 OSError
    assert eps.read_bars(paths.daily / "000001.csv") == []


def test_read_bars_maps_columns_and_skips_short_and_bad(paths):
    path = paths.daily / "000001.csv"
    path.write_text(
        "date,open,high,low,close,volume,amount,turnover,market_cap\n"
        "d1,10,11,9,10.5,2000,3000,4.2,1\n"
        "d2,10,11,9\n"                        # 列数不足，跳过
        "d3,10,abc,9,10.5,2000,3000,4.2,1\n",   # 非法浮点，跳过
        encoding="utf-8",
    )
    assert eps.read_bars(path) == [
        {"close": 10.5, "high": 11.0, "low": 9.0, "volume": 2000.0, "turnover": 4.2}
    ]


def test_hot_stock_list_missing(paths):
    assert eps.hot_stock_list() == []


def test_hot_stock_list_tolerates_missing_data_key(paths):
    paths.hot.write_text(json.dumps({"other": 1}), encoding="utf-8")
    assert eps.hot_stock_list() == []


def test_hot_stock_list_filters_incomplete(paths):
    paths.hot.write_text(json.dumps({
        "data": {"stocks": [
            {"代码": "000001", "名称": "测试股", "题材归因": "题材A"},
            {"代码": "000002"},
            {"名称": "只有名字"},
        ]}
    }, ensure_ascii=False), encoding="utf-8")
    assert eps.hot_stock_list() == [{"代码": "000001", "名称": "测试股", "题材归因": "题材A"}]


def test_synth_ai_review_formats_real_bars(paths):
    paths.hot.write_text(json.dumps({
        "data": {"stocks": [{"代码": "000001", "名称": "测试股", "题材归因": "无"}]}
    }, ensure_ascii=False), encoding="utf-8")
    (paths.daily / "000001.csv").write_text(_bars_csv(30, last_volume=1600), encoding="utf-8")

    cases = eps.synth_ai_review(3, random.Random(42))
    assert len(cases) == 1
    text = cases[0]
    assert text.startswith("候选：000001（测试股），近5日涨幅+4.0%，")
    assert "今日放量（量比1.60）" in text
    assert "换手3.5%" in text
    assert "收盘站在5日线上方" in text
    assert "距20日高点-3.7%" in text
    assert "上方有套牢盘" in text
    assert text.endswith("题材：无。")


def test_synth_ai_review_without_name_uses_code(paths):
    (paths.daily / "000002.csv").write_text(_bars_csv(30), encoding="utf-8")
    cases = eps.synth_ai_review(1, random.Random(0))
    assert len(cases) == 1
    assert cases[0].startswith("候选：000002，")


def test_synth_ai_review_skips_short_history(paths):
    (paths.daily / "000003.csv").write_text(_bars_csv(24), encoding="utf-8")
    (paths.daily / "000004.csv").write_text(_bars_csv(30), encoding="utf-8")
    cases = eps.synth_ai_review(2, random.Random(1))
    assert [c for c in cases if "000003" in c] == []
    assert len(cases) == 1 and "000004" in cases[0]


def test_synth_ai_review_ignores_non_digit_filenames(paths):
    (paths.daily / "abc.csv").write_text(_bars_csv(30), encoding="utf-8")
    assert eps.synth_ai_review(1, random.Random(0)) == []


def test_synth_ai_review_limit_zero(paths):
    (paths.daily / "000001.csv").write_text(_bars_csv(30), encoding="utf-8")
    assert eps.synth_ai_review(0, random.Random(0)) == []


def test_synth_ai_review_shrinking_and_bearish_branches(paths):
    # 缩量 + 跌破 5 日线 + 距 20 日高点 < -8%：三档都落另一侧
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    for i in range(25):
        close = 30.0 - 0.5 * i
        lines.append(f"d{i},{close:.2f},{close + 0.2:.2f},{close - 0.2:.2f},{close:.2f},"
                     f"{500 if i == 24 else 1000},1,{3.5:.1f},1")
    # 末日收在 5 日线下方：末 5 根收盘 19.5/19.0/18.5/18.0/17.0，均值 18.4
    lines.append("d25,18.00,18.20,16.80,17.00,300,1,3.5,1")
    (paths.daily / "000005.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    text = eps.synth_ai_review(1, random.Random(0))[0]
    assert "今日缩量" in text
    assert "收盘跌破5日线" in text
    assert "上方套牢盘密集" in text


def test_synth_ai_review_flat_volume_and_near_high_branch(paths):
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    for i in range(30):
        close = 10.0 + 0.1 * i
        lines.append(f"d{i},{close:.2f},{close + 0.05:.2f},{close - 0.2:.2f},{close:.2f},"
                     f"1000,1,{3.5:.1f},1")
    (paths.daily / "000006.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    text = eps.synth_ai_review(1, random.Random(0))[0]
    assert "量能持平" in text
    assert "已接近20日高点" in text


# ---------- 题源 3：模板因子 ----------

def test_idea_pool_uses_optimize(monkeypatch):
    _stub_ideas(monkeypatch, ["甲", "乙"])
    assert eps.idea_pool() == ["甲", "乙"]


def test_idea_pool_falls_back_when_optimize_raises(monkeypatch):
    _stub_ideas_raising(monkeypatch)
    assert eps.idea_pool() == list(eps.FALLBACK_IDEAS)


def test_idea_pool_falls_back_when_optimize_empty(monkeypatch):
    _stub_ideas(monkeypatch, ["  ", ""])
    assert eps.idea_pool() == list(eps.FALLBACK_IDEAS)


def test_synth_factor_expands_ideas_over_templates(monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    prompts = eps.synth_factor(3, set(), random.Random(0))
    assert len(prompts) == 3
    assert set(prompts) == {tpl.format(idea="想法A") for tpl in eps.FACTOR_TEMPLATES}


def test_synth_factor_excludes_train_keys(monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    keys = {("factor_expr", eps.normalize_prompt(eps.FACTOR_TEMPLATES[0].format(idea="想法A")))}
    prompts = eps.synth_factor(5, keys, random.Random(0))
    assert len(prompts) == len(eps.FACTOR_TEMPLATES) - 1
    assert eps.FACTOR_TEMPLATES[0].format(idea="想法A") not in prompts


def test_synth_factor_limit_and_dedup(monkeypatch):
    _stub_ideas(monkeypatch, list(eps.FALLBACK_IDEAS))
    prompts = eps.synth_factor(5, set(), random.Random(0))
    assert len(prompts) == 5
    assert len(set(prompts)) == 5
    assert len({eps.normalize_prompt(p) for p in prompts}) == 5


def test_synth_factor_empty_pool(monkeypatch):
    _stub_ideas(monkeypatch, [])
    monkeypatch.setattr(eps, "FALLBACK_IDEAS", ())
    assert eps.synth_factor(3, set(), random.Random(0)) == []
