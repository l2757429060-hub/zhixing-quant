"""qwen_tuning/eval_set_layered.py 的单测：分层配比、组装去重、泄漏审计与产物落盘。

与 q-045（`tests/test_eval_set.py`）的分工：那边锁**旧**固定评测集（factor 单任务、
跨轮可比）；这边锁**新**分层评测草案（四任务按设计用途配比、三档题源、与训练集零重叠、
manifest 带缺口与泄漏审计）。题源本身的行为见 `tests/test_eval_prompt_sources.py`。

关注点：
- 尺子本身不能偏：quota 必须按 DESIGN_MIX 分到四个任务，取整误差只塞给最大的桶；
- 不能背答案：训练集出现过的 (task, 规范化 prompt) 一律不得进评测，落盘后再复核一遍；
- 缺口要如实报：题源不够就写进 gaps，不许凑数；
- 产物可复现：同 seed 同输入 → 同 sha256，manifest 与 jsonl 一致。
"""
from __future__ import annotations

import hashlib
import json
import sys
import types

import pytest

from qwen_tuning import eval_prompt_sources as eps
from qwen_tuning import eval_set_layered as esl


# ---------- 工具 ----------

def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _read_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _bars_csv(n=30, last_volume=None, close_step=0.1, base=10.0):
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
    out = tmp_path / "out" / "eval_layered_v1.jsonl"
    for attr, value in (
        ("SEEDS", seeds),
        ("DISTILL", distill),
        ("TRAIN", train),
        ("HELD_OUT_FILES", (train,)),  # train_keys 按多文件并集取，测试里收成单文件
        ("DAILY_DIR", daily),
        ("HOT_STOCKS", hot),
    ):
        monkeypatch.setattr(eps, attr, value)
    monkeypatch.setattr(esl, "DEFAULT_OUT", out)
    return types.SimpleNamespace(
        seeds=seeds, distill=distill, train=train, daily=daily, hot=hot, out=out
    )


def _stub_ideas(monkeypatch, ideas):
    mod = types.ModuleType("overnight.optimize")
    mod.base_ideas = lambda: list(ideas)
    monkeypatch.setitem(sys.modules, "overnight.optimize", mod)


def _daily_stock(paths, code="000001", name="测试股", **bar_kwargs):
    paths.hot.write_text(json.dumps({
        "data": {"stocks": [{"代码": code, "名称": name, "题材归因": "无"}]}
    }, ensure_ascii=False), encoding="utf-8")
    (paths.daily / f"{code}.csv").write_text(_bars_csv(**bar_kwargs), encoding="utf-8")


# ---------- 配比 ----------

def test_design_mix_is_40_30_20_10():
    assert esl.DESIGN_MIX == {"factor_expr": 0.40, "ai_review": 0.30,
                              "announcement_extract": 0.20, "kb_qa": 0.10}
    assert sum(esl.DESIGN_MIX.values()) == pytest.approx(1.0)


def test_quota_for_160_matches_design_mix():
    _, manifest = esl.assemble(160, 42)
    assert manifest["quota"] == {"factor_expr": 64, "ai_review": 48,
                                 "announcement_extract": 32, "kb_qa": 16}
    assert sum(manifest["quota"].values()) == 160


def test_rounding_error_goes_to_factor_bucket():
    _, manifest = esl.assemble(1, 42)
    assert manifest["quota"]["factor_expr"] == 1
    assert sum(manifest["quota"].values()) == 1


def test_small_total_quota_still_sums(paths):
    for total in (4, 7, 10):
        _, manifest = esl.assemble(total, 0)
        assert sum(manifest["quota"].values()) == total


# ---------- 组装 ----------

def test_empty_corpora_only_announcement_can_be_synthesized(paths, monkeypatch):
    # 公告题不依赖任何语料：原型模板随机填数就能造，所以缺料时它是唯一有产出的桶
    _stub_ideas(monkeypatch, [])
    monkeypatch.setattr(eps, "FALLBACK_IDEAS", ())
    rows, manifest = esl.assemble(8, 42)
    assert [r["task"] for r in rows] == ["announcement_extract"] * 2
    assert manifest["counts"] == {"factor_expr": 0, "ai_review": 0,
                                  "announcement_extract": 2, "kb_qa": 0}
    assert manifest["gaps"] == {"factor_expr": 3, "ai_review": 2,
                                "announcement_extract": 0, "kb_qa": 1}
    assert manifest["sources"] == {"synth_template": 2}


def test_empty_corpora_still_synthesizes_factor_and_announcement(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    rows, manifest = esl.assemble(4, 42)
    assert manifest["quota"] == {"factor_expr": 2, "ai_review": 1,
                                 "announcement_extract": 1, "kb_qa": 0}
    assert manifest["sources"] == {"synth_template": 3}
    assert manifest["gaps"]["factor_expr"] == 0
    assert sorted(r["task"] for r in rows) == ["announcement_extract", "factor_expr", "factor_expr"]


def test_free_prompts_are_taken_before_synthesis(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.distill, [
        {"task": "kb_qa", "user": "规则问"},
        {"task": "factor_expr", "user": "想法A的变体"},
        {"task": "ai_review", "user": "候选 A"},
        {"task": "announcement_extract", "user": "公告 A"},
    ])
    rows, manifest = esl.assemble(8, 42)
    # 空闲题先吃 4 条；factor 配额 3 只被空闲占 1、公告配额 2 只占 1，其余由模板补
    assert manifest["sources"] == {"free": 4, "synth_template": 3}
    assert manifest["gaps"] == {"factor_expr": 0, "ai_review": 1,
                                "announcement_extract": 0, "kb_qa": 0}


def test_rows_shape_and_eval_ids(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": "规则问"}])
    rows, _ = esl.assemble(10, 42)
    from qwen_tuning.tasks import TASKS

    assert len(rows) == 6  # kb 1（空闲）+ factor 3 / ann 2（合成；factor 配额 4 缺 1）
    for row in rows:
        task = row["task"]
        assert row["eval_id"].startswith(f"L1-{task}-")
        assert row["source"] in {"free", "synth_real_bars", "synth_template"}
        assert row["messages"][0] == {"role": "system", "content": TASKS[task].system_prompt}
        assert row["messages"][1]["role"] == "user"
        assert row["messages"][1]["content"].strip()
        assert eps.prompt_key(row) not in eps.train_keys()


def test_rows_never_duplicate_prompts(paths, monkeypatch):
    _stub_ideas(monkeypatch, list(eps.FALLBACK_IDEAS))
    _write_jsonl(paths.distill, [{"task": "factor_expr", "user": "研究想法：20日反转"}])
    rows, _ = esl.assemble(12, 42)
    keys = [(r["task"], eps.normalize_prompt(eps.user_of(r))) for r in rows]
    assert len(keys) == len(set(keys))


def test_train_keys_excluded_everywhere(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.train, [
        {"task": "factor_expr", "user": "想法A的变体"},
        {"task": "kb_qa", "user": "规则问"},
        {"task": "announcement_extract", "user": "公告 A"},
        *[{"task": "factor_expr", "user": tpl.format(idea="想法A")}
          for tpl in eps.FACTOR_TEMPLATES],
    ])
    _write_jsonl(paths.distill, [
        {"task": "kb_qa", "user": "规则问"},
        {"task": "factor_expr", "user": "想法A的变体"},
        {"task": "announcement_extract", "user": "公告 A"},
    ])
    _daily_stock(paths)

    rows, manifest = esl.assemble(8, 42)
    # train 里那 4 条空闲题全部被挡掉；ai 只剩 1 条真实日线合成，公告走原型模板
    assert [r["task"] for r in rows] == ["ai_review"] + ["announcement_extract"] * 2
    assert manifest["train_prompt_keys"] == 6


def test_synthesis_fills_when_free_is_short(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _daily_stock(paths)
    rows, manifest = esl.assemble(10, 42)
    assert manifest["sources"] == {"synth_real_bars": 1, "synth_template": 5}
    assert manifest["quota"]["factor_expr"] == 4
    assert manifest["gaps"]["factor_expr"] == 1
    assert manifest["gaps"]["ai_review"] == 2


def test_same_seed_is_reproducible(paths, monkeypatch):
    _stub_ideas(monkeypatch, list(eps.FALLBACK_IDEAS))
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": f"问{i}"} for i in range(5)])
    _daily_stock(paths)

    rows_a, man_a = esl.assemble(12, 7)
    rows_b, man_b = esl.assemble(12, 7)
    assert rows_a == rows_b
    keys = ("counts", "gaps", "sources", "quota", "train_prompt_keys")
    assert {k: man_a[k] for k in keys} == {k: man_b[k] for k in keys}


def test_manifest_meta(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _, manifest = esl.assemble(4, 11)
    assert manifest["schema"] == "eval_layered/v1"
    assert manifest["design_mix"] == esl.DESIGN_MIX
    assert manifest["total"] == 4
    assert manifest["seed"] == 11
    assert isinstance(manifest["generated_at"], str) and "T" in manifest["generated_at"]


# ---------- 泄漏审计 ----------

def test_leakage_audit_flags_train_overlap():
    keys = {("factor_expr", "背过的题")}
    rows = [
        {"task": "factor_expr", "messages": [{"role": "user", "content": "背过的题"}]},
        {"task": "kb_qa", "messages": [{"role": "user", "content": "背过的题"}]},
        {"task": "kb_qa", "messages": [{"role": "user", "content": "新题"}]},
    ]
    audit = esl.leakage_audit(rows, keys)
    assert audit["eval_rows"] == 3
    assert audit["leaked"] == 1
    assert audit["leak_rate_pct"] == 33.3
    assert audit["items"] == [{"task": "factor_expr", "prompt": "背过的题"}]


def test_leakage_audit_empty_rows_is_zero():
    audit = esl.leakage_audit([], set())
    assert audit["eval_rows"] == 0
    assert audit["leaked"] == 0
    assert audit["leak_rate_pct"] == 0.0


def test_leakage_audit_truncates_prompt_preview():
    prompt = "长" * 80
    rows = [{"task": "kb_qa", "messages": [{"role": "user", "content": prompt}]}]
    audit = esl.leakage_audit(rows, {("kb_qa", prompt)})
    assert audit["items"][0]["prompt"] == "长" * 60


# ---------- 产物落盘 ----------

def test_build_writes_jsonl_and_manifest(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": "问"}])
    out, manifest = esl.build(total=4, seed=42, out=paths.out)

    assert out == paths.out and out.exists()
    rows = _read_jsonl(out)
    body = out.read_text(encoding="utf-8")
    assert manifest["sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert sum(1 for line in body.splitlines() if line.strip()) == len(rows)

    manifest_path = out.with_name(out.stem + "_manifest.json")
    assert manifest_path.exists()
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved == manifest
    assert saved["leakage"]["eval_rows"] == len(rows)


def test_build_creates_parent_dirs(paths, monkeypatch, tmp_path):
    _stub_ideas(monkeypatch, ["想法A"])
    deep = tmp_path / "a" / "b" / "x.jsonl"
    monkeypatch.setattr(esl, "DEFAULT_OUT", deep)
    out, manifest = esl.build(total=2, seed=1, out=deep)
    assert out.exists()
    assert (deep.parent / "x_manifest.json").exists()
    assert manifest["seed"] == 1


def test_build_is_deterministic_for_same_seed(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": f"问{i}"} for i in range(3)])
    _, man_a = esl.build(total=6, seed=9, out=paths.out)
    _, man_b = esl.build(total=6, seed=9, out=paths.out)
    _, man_c = esl.build(total=6, seed=10, out=paths.out)
    assert man_b["sha256"] == man_a["sha256"]
    assert man_c["sha256"] != man_a["sha256"]


def test_build_reports_zero_leakage_on_clean_corpus(paths, monkeypatch):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.train, [{"task": "kb_qa", "user": "已训练"}])
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": "新问"}])
    _, manifest = esl.build(total=3, seed=42, out=paths.out)
    assert manifest["leakage"]["leaked"] == 0
    assert manifest["leakage"]["items"] == []


# ---------- CLI ----------

def test_main_writes_and_prints(paths, monkeypatch, capsys):
    _stub_ideas(monkeypatch, ["想法A"])
    _write_jsonl(paths.distill, [{"task": "kb_qa", "user": "问"}])
    target = paths.out

    rc = esl.main(["--total", "4", "--seed", "3", "--out", str(target)])
    printed = capsys.readouterr().out
    assert rc == 0
    assert f"written {target}" in printed
    assert "counts=" in printed and "leakage=" in printed
    assert target.exists()


def test_main_defaults_use_module_constants(paths, monkeypatch, capsys):
    _stub_ideas(monkeypatch, ["想法A"])
    rc = esl.main([])  # 不传参：走 DEFAULT_TOTAL/DEFAULT_OUT（已被 fixture 指到临时目录）
    assert rc == 0
    assert paths.out.exists()
    assert "leakage=" in capsys.readouterr().out
