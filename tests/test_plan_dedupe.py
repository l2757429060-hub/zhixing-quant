"""ops/plan_dedupe.py 单测（q-512 / b-400）。

审计脚本最怕两件事：(1) 把不相干的任务凑成"重复"，人会开始不信这张表；
(2) 给"该不该删"下结论，越界。所以这里盖的是：明显重复要命中、不同实体不误报、
files 重叠确实能加权、英文长词不会因为字符多就把加成打满、以及**跑完不写 backlog**。

合成样本一律用 Item 直接构造，不读生产 `backlog.json`——池子每 10 分钟就在变，
测试读它等于让单测跟着别人的调度红。
"""
from __future__ import annotations

import json

import pytest

from ops import plan_dedupe as pd


def _item(iid: str, title: str, files: list[str] | None = None,
          status: str = "open", priority: int = 2) -> pd.Item:
    return pd.Item(id=iid, title=title, status=status, priority=priority, files=files or [])


# ---------------------------------------------------------------- 1 明显重复对命中


def test_obvious_duplicate_pair_is_grouped():
    a = _item("t-1", "首条真实前瞻快照核验：22:30 落盘后")
    b = _item("t-2", "首条真实前瞻快照核对：22:30 落盘之后")
    items = [a, b, _item("t-3", "五年窗成交价口径 A/B：收盘成交 vs 次日开盘")]
    res = pd.audit(items)
    assert res["group_count"] == 1
    assert res["groups"][0]["ids"] == ["t-1", "t-2"]
    assert res["groups"][0]["kind"] in {"同角度重复", "同实体不同角度"}
    assert res["groups"][0]["max_score"] >= pd.DEFAULT_THRESHOLD


# ---------------------------------------------------------------- 2 不同实体不误报


def test_unrelated_items_do_not_group():
    items = [
        _item("u-1", "2027 休市表到期核验：官方发布则整年替换 provisional"),
        _item("u-2", "journal 冷却状态并发压测：8 进程同类 warn 只许落 1 行"),
        _item("u-3", "gitlock status/list 加 --json：让 patrol 不再解析锁文本"),
    ]
    res = pd.audit(items)
    assert res["groups"] == []
    assert res["pairs_above"] == 0
    # 最高分也要显著低于阈值，否则阈值本身就没起作用
    assert res["top_pairs"][0]["score"] < pd.DEFAULT_THRESHOLD


# ---------------------------------------------------------------- 3 files 重叠加权


def test_files_overlap_lifts_pair_over_threshold():
    a = _item("f-1", "台账字段存在率：predicted_cost", files=["scripts/x.py"])
    b = _item("f-2", "台账字段口径：首现位置", files=["scripts/x.py"])
    items = [a, b]
    df = pd.doc_freq(items)
    p = pd.score_pair(a, b, df=df, max_df=pd.rare_max_df(len(items)))
    assert p["files_sim"] == 1.0
    assert p["title_eff"] < pd.DEFAULT_THRESHOLD      # 只看标题，这对不该过线
    assert p["score"] >= pd.DEFAULT_THRESHOLD         # files 完全相同把它抬过线

    # 反证：标题不变，files 换成不相干目录 → 掉回线下
    c = _item("f-3", "台账字段口径：首现位置", files=["reports/zzz.md"])
    p2 = pd.score_pair(a, c, df=pd.doc_freq([a, c]), max_df=2)
    assert p2["score"] < pd.DEFAULT_THRESHOLD


# ---------------------------------------------------------------- 4 英文长词不加成爆表


def test_long_english_token_counts_as_one_fragment():
    """`predicted_cost` 有 14 个字符；按 bigram 计分会把加成打满，按片段计分只能算 1~2 段。"""
    norm = "predicted_cost 字段"
    frags = pd.rare_fragments(norm, {"predicted", "cost"})
    assert len(frags) == 2, frags                       # 被下划线切开 → 两段，不是十四个
    assert all(len(f) <= len("predicted") for f in frags)


def test_adjacent_chinese_bigrams_collapse_to_one_fragment():
    frags = pd.rare_fragments("首条真实快照", {"首条", "条真", "真实"})
    assert frags == ["首条真实"], frags


def test_entity_bonus_is_capped():
    a = _item("b-1", "首条真实 forward 快照核验 名单 逐位 同源 落盘 回填")
    b = _item("b-2", "首条真实 forward 快照核对 名单 逐项 同源 归档 回填")
    df = pd.doc_freq([a, b, _item("b-3", "完全无关的第三件事")])
    bonus, frags = pd.entity_bonus(a, b, df, max_df=2)
    assert bonus == pd.DEFAULT_RARE_CAP, (bonus, frags)   # 片段多到该封顶
    assert len(frags) >= 3


# ---------------------------------------------------------------- 5 近阈值带不藏


def test_near_threshold_pairs_are_reported_not_swallowed():
    a = _item("n-1", "首个前瞻快照核验：落盘后")
    b = _item("n-2", "forward ledger 首条前瞻记录核对：落盘之后")
    items = [a, b]
    base = pd.score_pair(a, b, df=pd.doc_freq(items), max_df=pd.rare_max_df(len(items)))
    # 阈值定在"分数之上 0.05"，保证这一对**确实不过线**，再检查它有没有被藏掉
    res = pd.audit(items, threshold=round(base["score"] + 0.05, 4))
    assert res["groups"] == []                       # 没到线，不许硬连
    near_ids = {(p["a"], p["b"]) for p in res["near_pairs"]}
    assert ("n-1", "n-2") in near_ids                # 但必须出现在近阈值带里


# ---------------------------------------------------------------- 6 只报不删（真跑一遍 CLI）


def test_cli_never_mutates_backlog(tmp_path):
    backlog = {
        "version": 1,
        "items": [
            {"id": "z-1", "title": "首条快照核验：落盘后", "status": "open", "priority": 2,
             "files": []},
            {"id": "z-2", "title": "首条快照核对：落盘之后", "status": "queued", "priority": 2,
             "files": []},
            {"id": "z-3", "title": "休市表到期核验", "status": "done", "priority": 2, "files": []},
        ],
    }
    path = tmp_path / "backlog.json"
    path.write_text(json.dumps(backlog, ensure_ascii=False), encoding="utf-8")
    before = path.read_bytes()

    md = tmp_path / "out.md"
    js = tmp_path / "out.json"
    rc = pd.main(["--backlog", str(path), "--md", str(md), "--json", str(js)])

    assert rc == 0
    assert path.read_bytes() == before            # backlog 一个字节都没动
    assert md.exists() and js.exists()
    res = json.loads(js.read_text(encoding="utf-8"))
    assert res["item_count"] == 2                 # 只统计 open+queued，done 不参与
    assert {g["ids"][0] for g in res["groups"]} <= {"z-1", "z-2"}
