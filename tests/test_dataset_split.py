"""qwen_tuning.dataset_split 的单元测试：离线、不加载模型、不联网。

覆盖：三切分占比与互斥、回放集 15%~20%、manifest 记 sha256、
“训练路径只读 train/val、永不打开 sealed”的隔离证明，
以及 q-455 的提示级分组（同一道题只进一个切分、sealed∩train 提示交集为 0）。
"""
from __future__ import annotations

import json
from pathlib import Path

import qwen_tuning.dataset_split as ds


def _make_record(idx: int, origin: str = "instruct", task: str = "kb_qa") -> dict:
    return {
        "task": task,
        "user": f"用户问题 {idx}",
        "assistant": json.dumps({"answer": f"回答 {idx}", "sources": ["s"]}, sort_keys=True),
        "source": "test",
        "origin": origin,
    }


def _write_payload(path: Path, records: list[dict], flag: str | None = None) -> None:
    lines = []
    for record in records:
        payload = {
            "task": record["task"],
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": record["user"]},
                {"role": "assistant", "content": record["assistant"]},
            ],
            "source": record["source"],
            "origin": record["origin"],
        }
        if flag:
            payload[flag] = True
        lines.append(json.dumps(payload, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _user_of(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "user")


def _payload_fingerprint(row: dict) -> str:
    user = _user_of(row)
    assistant = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
    return ds.fingerprint({"task": row["task"], "user": user, "assistant": assistant})


def test_split_ratios_are_disjoint() -> None:
    rows = [_make_record(i) for i in range(100)]
    splits = ds.split_rows(rows, val_ratio=0.10, sealed_ratio=0.15, seed=42)

    assert len(splits["val"]) == 10
    assert len(splits["sealed"]) == 15
    assert len(splits["train"]) == 75

    fps = {name: {ds.fingerprint(r) for r in splits[name]}
           for name in ("train", "val", "sealed")}
    assert not (fps["train"] & fps["val"])
    assert not (fps["train"] & fps["sealed"])
    assert not (fps["val"] & fps["sealed"])


def test_replay_is_subset_of_train_and_instruct() -> None:
    rows = [_make_record(i, origin="loop" if i % 2 else "instruct") for i in range(100)]
    splits = ds.split_rows(rows, seed=42)
    replay = ds._pick_replay(splits["train"], ds.REPLAY_RATIO_TARGET)

    train_fps = {ds.fingerprint(r) for r in splits["train"]}
    assert {ds.fingerprint(r) for r in replay} <= train_fps
    assert all(r["origin"] == "instruct" for r in replay)
    ratio = len(replay) / len(splits["train"])
    assert ds.REPLAY_RATIO_MIN <= ratio <= ds.REPLAY_RATIO_MAX


def test_training_loader_never_opens_sealed(tmp_path: Path, monkeypatch) -> None:
    """训练白名单只含 train/val；任何对 sealed.jsonl 的打开都必须被拦下。"""
    train = [_make_record(1, origin="instruct")]
    val = [_make_record(2, origin="instruct")]
    sealed = [_make_record(3, origin="loop")]
    replay = [_make_record(1, origin="instruct")]
    _write_payload(tmp_path / "train.jsonl", train)
    _write_payload(tmp_path / "val.jsonl", val)
    _write_payload(tmp_path / "sealed.jsonl", sealed)
    _write_payload(tmp_path / "replay.jsonl", replay, flag="replay")

    # 测试自身先读取 sealed 做互斥比对（此后安装打开拦截器）。
    sealed_rows = ds.load_jsonl(tmp_path / "sealed.jsonl")
    sealed_fps = {_payload_fingerprint(r) for r in sealed_rows}

    assert ds.SEALED_SPLIT not in ds.TRAINING_SPLITS
    assert set(ds.TRAINING_SPLITS) == {"train", "val"}

    real_open = Path.open

    def blocked_open(self: Path, *args, **kwargs):
        if self.name == "sealed.jsonl":
            raise AssertionError("训练路径试图读取 sealed 切分")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", blocked_open)

    rows = ds.load_training_splits(tmp_path)
    loader_fps = {_payload_fingerprint(r) for r in rows}
    assert loader_fps == {ds.fingerprint(train[0]), ds.fingerprint(val[0])}

    # 隔离性：训练路径返回的样本与 sealed 按完整指纹无交集。
    assert loader_fps.isdisjoint(sealed_fps)


def test_build_split_manifest_sha256_and_replay_ratio(tmp_path: Path) -> None:
    manifest = ds.build_split(tmp_path)

    counts = manifest["counts"]
    assert counts["train"] + counts["val"] + counts["sealed"] == counts["total"]
    assert counts["replay"] <= counts["train"]
    assert ds.REPLAY_RATIO_MIN <= manifest["replay_ratio"] <= ds.REPLAY_RATIO_MAX

    for split, meta in manifest["files"].items():
        on_disk = tmp_path / f"{split}.jsonl"
        assert meta["rows"] > 0
        assert meta["sha256"] == ds.sha256_file(on_disk)
        assert len(meta["sha256"]) == 64

    # 训练加载器只拿到 train+val，且与 sealed 按完整指纹互斥。
    loader_rows = ds.load_training_splits(tmp_path)
    assert len(loader_rows) == counts["train"] + counts["val"]
    loader_fps = {_payload_fingerprint(r) for r in loader_rows}
    sealed_fps = {_payload_fingerprint(r) for r in ds.load_jsonl(tmp_path / "sealed.jsonl")}
    assert loader_fps.isdisjoint(sealed_fps)


def test_build_split_is_deterministic(tmp_path: Path) -> None:
    first = ds.build_split(tmp_path / "a")
    second = ds.build_split(tmp_path / "b")

    assert first["counts"] == second["counts"]
    for split in first["files"]:
        assert first["files"][split]["sha256"] == second["files"][split]["sha256"]


def test_distill_corpus_is_a_declared_source() -> None:
    """蒸馏语料必须在来源清单里，否则 2000 条老师样本永远进不了训练集。"""
    specs = {(rel, label) for rel, label, _ in ds._SOURCE_SPECS}
    assert ("data/reports/qwen_tuning/distill_batch/samples.jsonl", "distill") in specs


def test_distill_rows_collected_and_deduped_across_sources(tmp_path: Path,
                                                           monkeypatch) -> None:
    """蒸馏行按同一套 schema 校验进入 collect_rows，且与种子语料跨源去重。"""
    distill_dir = tmp_path / "data" / "reports" / "qwen_tuning" / "distill_batch"
    seeds_dir = tmp_path / "qwen_tuning"
    distill_dir.mkdir(parents=True)
    seeds_dir.mkdir(parents=True)

    keep = [_make_record(10), _make_record(11)]
    shared = _make_record(12)  # 同一问题+同一答案，跨源应当只保留一条
    _write_payload(distill_dir / "samples.jsonl", keep + [shared])
    _write_payload(seeds_dir / "seeds.jsonl", [shared])
    bad = json.dumps({"task": "kb_qa", "messages": [{"role": "user", "content": ""}],
                      "source": "teacher_distill"})
    (distill_dir / "samples.jsonl").write_text(
        (distill_dir / "samples.jsonl").read_text(encoding="utf-8") + bad + "\n",
        encoding="utf-8")

    monkeypatch.setattr(ds, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ds, "_SOURCE_SPECS", [
        ("qwen_tuning/seeds.jsonl", "seeds", "instruct"),
        ("data/reports/qwen_tuning/distill_batch/samples.jsonl", "distill", "instruct"),
    ])
    monkeypatch.setattr(ds, "_ROUND_DIR", tmp_path / "no_such_dir")

    rows, dropped, duplicates = ds.collect_rows()

    assert len(rows) == 3, rows
    assert duplicates == 1
    assert dropped == [{"source": "distill", "reason": "schema_invalid"}]
    by_source = {r["source"]: r for r in rows}
    assert set(by_source) == {"seeds", "distill"}
    assert all(r["origin"] == "instruct" for r in rows)


# --------------------------------------------------------------------------- #
# q-455：切分必须按提示分组
# --------------------------------------------------------------------------- #

def _repeated_prompt_rows(prompts: int, answers_per_prompt: int,
                          origin: str = "instruct") -> list[dict]:
    """同一提示带多个不同答案的语料——旧按行洗牌下这类样本必跨切分。"""
    rows = []
    for p in range(prompts):
        for a in range(answers_per_prompt):
            rows.append({
                "task": "kb_qa",
                "user": f"请总结公告要点 {p}",
                "assistant": json.dumps({"answer": f"第{p}题的第{a}种回答", "sources": ["s"]},
                                        sort_keys=True),
                "source": "test",
                "origin": origin,
            })
    return rows


def test_normalize_prompt_folds_width_case_whitespace_and_punct() -> None:
    same = [
        "公告：公司拟回购股份",
        "公告:公司拟回购股份",
        "  公告: 公司拟回购股份  ",
    ]
    assert len({ds.normalize_prompt(t) for t in same}) == 1
    # 全角数字/字母等价于半角（NFKC），大小写折叠
    assert ds.normalize_prompt("２０２６年 ＡＢＣ") == ds.normalize_prompt("2026年abc")
    # 不同内容不该被并组
    assert ds.normalize_prompt("公告：公司拟回购股份") != ds.normalize_prompt("公告：公司拟减持股份")


def test_same_prompt_different_answers_land_in_one_split() -> None:
    rows = _repeated_prompt_rows(prompts=8, answers_per_prompt=5)
    splits = ds.split_rows(rows, val_ratio=0.10, sealed_ratio=0.15, seed=42)

    home: dict[tuple[str, str], str] = {}
    for name in ds._SPLIT_ORDER:
        for record in splits[name]:
            key = ds.prompt_key(record)
            assert home.setdefault(key, name) == name, f"提示 {key} 被拆到 {home[key]} 与 {name}"

    isolation = ds.split_isolation(splits)
    assert isolation["sealed_vs_train"] == {"shared_prompts": 0, "leaked_rows": 0}
    assert isolation["val_vs_train"] == {"shared_prompts": 0, "leaked_rows": 0}
    assert isolation["val_vs_sealed"] == {"shared_prompts": 0, "leaked_rows": 0}
    assert len(rows) == sum(len(splits[name]) for name in ds._SPLIT_ORDER)


def test_grouped_split_keeps_val_sealed_ratio_close() -> None:
    rows = _repeated_prompt_rows(prompts=40, answers_per_prompt=4)
    splits = ds.split_rows(rows, val_ratio=0.10, sealed_ratio=0.15, seed=42)
    n = len(rows)
    group_size = 4  # 单组行数，也是占比偏差允许的上界
    for name, ratio in (("val", 0.10), ("sealed", 0.15)):
        target = round(n * ratio)
        assert abs(len(splits[name]) - target) <= group_size, (name, len(splits[name]), target)
    # train 兜底，占比仍贴着 75%
    assert abs(len(splits["train"]) - round(n * 0.75)) <= group_size


def test_split_grouping_is_input_order_independent() -> None:
    rows = _repeated_prompt_rows(prompts=12, answers_per_prompt=3)
    shuffled = list(rows)
    import random as _random
    _random.Random(7).shuffle(shuffled)

    a = ds.split_rows(rows, seed=42)
    b = ds.split_rows(shuffled, seed=42)
    for name in ds._SPLIT_ORDER:
        assert ({ds.prompt_key(r) for r in a[name]}
                == {ds.prompt_key(r) for r in b[name]}), name
        assert len(a[name]) == len(b[name])


def test_sealed_rows_sharing_train_prompt_are_zero_after_build(tmp_path: Path,
                                                               monkeypatch) -> None:
    """落盘后从磁盘复算：sealed 里没有任何一行的提示出现在 train。"""
    corpus = _repeated_prompt_rows(prompts=10, answers_per_prompt=4)
    corpus_dir = tmp_path / "qwen_tuning"
    corpus_dir.mkdir(parents=True)
    payload = "\n".join(json.dumps({
        "task": r["task"],
        "messages": [{"role": "user", "content": r["user"]},
                     {"role": "assistant", "content": r["assistant"]}],
        "source": "test", "origin": r["origin"],
    }, ensure_ascii=False) for r in corpus) + "\n"
    (corpus_dir / "seeds.jsonl").write_text(payload, encoding="utf-8")

    monkeypatch.setattr(ds, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ds, "_SOURCE_SPECS", [("qwen_tuning/seeds.jsonl", "seeds", "instruct")])
    monkeypatch.setattr(ds, "_ROUND_DIR", tmp_path / "no_such_dir")

    out = tmp_path / "split"
    manifest = ds.build_split(out)

    assert manifest["grouping"]["by"] == "prompt"
    assert manifest["grouping"]["groups"] == 10
    assert manifest["prompt_isolation"]["sealed_vs_train"] == {"shared_prompts": 0, "leaked_rows": 0}

    def keys_of(split: str) -> set[tuple[str, str]]:
        return {ds.prompt_key({"task": row["task"], "user": _user_of(row)})
                for row in ds.load_jsonl(ds.split_path(out, split))}

    assert keys_of("train").isdisjoint(keys_of("sealed"))
    assert keys_of("train").isdisjoint(keys_of("val"))
    assert keys_of("val").isdisjoint(keys_of("sealed"))
    assert sum(manifest["counts"][s] for s in ds._SPLIT_ORDER) == manifest["counts"]["total"]


def test_verify_split_flags_prompt_leakage(tmp_path: Path) -> None:
    """只读复核：分组切分落盘 → ok=True；把 train 的一行塞进 sealed → ok=False。"""
    rows = _repeated_prompt_rows(prompts=6, answers_per_prompt=3)
    splits = ds.split_rows(rows, seed=42)
    for name in ds._SPLIT_ORDER:
        _write_payload(tmp_path / f"{name}.jsonl", splits[name])

    report = ds.verify_split(tmp_path)
    assert report["ok"] is True
    assert report["isolation"]["sealed_vs_train"] == {"shared_prompts": 0, "leaked_rows": 0}

    leaked = splits["sealed"] + [splits["train"][0]]
    _write_payload(tmp_path / "sealed.jsonl", leaked)
    report = ds.verify_split(tmp_path)
    assert report["ok"] is False
    assert report["isolation"]["sealed_vs_train"]["leaked_rows"] >= 1

    assert ds.main(["--output", str(tmp_path), "--verify"]) == 1

