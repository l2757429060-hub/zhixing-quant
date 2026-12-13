"""tests/test_gone_file_forensics.py — q-725 证据链判定钉子

钉住五件事，任何一条松了都会让「删除/搬家/从未落盘」的结论不可信：
1. **取样**：只取 MISSING 且非 920、非退市名单的代码，920/退市必须剔除；
2. **重建判定**：目录创建晚于基线、95% 文件在一个 24h 批量窗内、语料变小
   → 判重建；反例（基线时间更晚）→ 不判重建，退回「删除」；
3. **判定分类**：重建 + 有旧副本 → REBUILT_NEVER_LANDED_COPY_FOUND；
   重建 + 无副本 → REBUILT_NEVER_LANDED_NO_COPY；无资格且无副本/无提及
   → NEVER_LANDED；有提及但无资格 → UNKNOWN；
4. **提及按词边界**：`160060570` 不能命中 `600570`（防子串假阳性）；
5. **只读**：跑完 data 目录下文件大小、mtime、文件数一个都不许变。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "gone_file_forensics.py", "gone_file_forensics_under_test")

HEADER = "date,open,high,low,close,volume,amount,turnover,ma"
BASELINE_AT = "2026-09-05T23:31:10"


def _csv(path: Path, dates: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([HEADER] + [f"{d},1,1,1,1,100,0,0,1" for d in dates]) + "\n",
                    encoding="utf-8")
    return path


def _fixture(tmp: Path, baseline_at: str = BASELINE_AT) -> "mod.Config":
    """造一份最小语料：1 只在库、2 只缺（1 只有旧副本）、1 只没资格。"""
    data = tmp / "data"
    for sub in mod.BAR_SUBDIRS:
        (data / sub).mkdir(parents=True, exist_ok=True)
    _csv(data / "00" / "000001.csv", ["2026-12-04", "2026-12-03"])

    backup = tmp / "backup"
    _csv(backup / "60" / "600570.csv", ["2026-04-29", "2023-08-31", "2023-08-30"])

    regression = tmp / "regression.json"
    regression.write_text(json.dumps({
        "generated_at_local": "2026-12-08T01:49:53+08:00",
        "codes": {
            "000001": {"status": "OK"},
            "920001": {"status": "MISSING", "delist": ""},
            "600638": {"status": "MISSING", "delist": "2026-06-03"},
            "600570": {"status": "MISSING", "delist": ""},
            "600875": {"status": "MISSING", "delist": ""},
            "600999": {"status": "MISSING", "delist": ""},
        },
    }, ensure_ascii=False), encoding="utf-8")

    baseline = tmp / "audit.json"
    baseline.write_text(json.dumps({
        "generated_at": baseline_at,
        "requested_codes": 5518,
        "eligible_codes": ["000001", "600570", "600875"],
        "blocked_codes": [],
    }, ensure_ascii=False), encoding="utf-8")

    mcap = tmp / "mcap.json"
    mcap.write_text(json.dumps({"date": "2026-12-04",
                                "caps": {"000001": 1.0}}, ensure_ascii=False),
                    encoding="utf-8")

    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps({
        "generated_at": "2026-12-07T18:19:42+08:00",
        "entries": [{"path": "data/00/000001.csv"}, {"path": "data/60/600570x.csv"}],
    }, ensure_ascii=False), encoding="utf-8")

    names = tmp / "names.json"
    names.write_text(json.dumps({"000001": "平安银行", "600570": "恒生电子"},
                                ensure_ascii=False), encoding="utf-8")

    archive = tmp / "archive_index.json"
    archive.write_text(json.dumps({"current": "2026-12-04_180421",
                                   "archives": ["a", "b", "c"]}), encoding="utf-8")

    journal = tmp / "journal.jsonl"
    journal.write_text(
        '{"ts":"2026-12-08T01:50:35","detail":"q-718 提到 600570 和 600888"}\n'
        '{"ts":"2026-12-07T10:00:00","detail":"噪声 160060570 不应命中"}\n',
        encoding="utf-8")

    return mod.Config(
        regression=regression,
        baseline=baseline,
        data_dir=data,
        mcap=mcap,
        manifest=manifest,
        names=names,
        archive_index=archive,
        mention_files=(journal,),
        backup_dir=backup,
        staging_glob=(),
        check_git=False,
    )


def test_select_excludes_bj_and_delist(tmp_path: Path):
    cfg = _fixture(tmp_path, baseline_at="2026-12-31T00:00:00")  # 不触发重建
    res = mod.run(cfg)
    assert res.codes == ["600570", "600875", "600999"]
    assert res.selection == {
        "missing_total": 5,       # 920001 + 600638 + 600570 + 600875 + 600999
        "excluded_bj": 1,
        "excluded_delist": 1,
        "selected": 3,
    }


def test_verdicts_when_rebuilt(tmp_path: Path):
    cfg = _fixture(tmp_path)  # 目录现在创建，晚于 2026-09-05 → 重建
    res = mod.run(cfg)
    assert res.rebuild["rebuilt"] is True
    assert res.verdicts["600570"]["verdict"] == mod.REBUILT_COPY
    assert res.verdicts["600570"]["backup_copies"][0]["rows"] == 3
    assert res.verdicts["600875"]["verdict"] == mod.REBUILT_LOST
    # 600999 不在基线、无副本，但 journal 里有 600888（不是它）→ 从未落盘
    assert res.verdicts["600999"]["verdict"] == mod.NEVER_LANDED


def test_deleted_labels_when_not_rebuilt(tmp_path: Path):
    # 基线时间设在未来：目录创建不晚于基线 → 不判重建 → 走 DELETED_*
    cfg = _fixture(tmp_path, baseline_at="2026-12-31T00:00:00")
    res = mod.run(cfg)
    assert res.rebuild["rebuilt"] is False
    assert res.verdicts["600570"]["verdict"] == mod.DELETED_COPY
    assert res.verdicts["600875"]["verdict"] == mod.DELETED_LOST


def test_present_now_wins(tmp_path: Path):
    cfg = _fixture(tmp_path)
    _csv(cfg.data_dir / "60" / "600570.csv", ["2026-12-04"])  # 文件其实还在
    res = mod.run(cfg)
    assert res.verdicts["600570"]["verdict"] == mod.PRESENT_NOW
    assert "与回归 MISSING 矛盾" in res.verdicts["600570"]["time_clues"][0]


def test_unknown_when_mentioned_but_not_eligible(tmp_path: Path):
    cfg = _fixture(tmp_path)
    journal = cfg.mention_files[0]
    journal.write_text(
        '{"ts":"2026-12-08T01:00:00","detail":"600999 出现在某份报告里"}\n',
        encoding="utf-8")
    res = mod.run(cfg)
    assert res.verdicts["600999"]["baseline_eligible"] is False
    assert res.verdicts["600999"]["verdict"] == mod.UNKNOWN


def test_mentions_use_word_boundary(tmp_path: Path):
    cfg = _fixture(tmp_path)
    hits = mod.scan_mentions(cfg.mention_files, ["600570", "600888", "600999"])
    assert "600570" in hits                      # 正常命中
    assert len(hits["600570"]) == 1              # 160060570 那行不命中
    assert "600888" in hits                      # 第一行里的 600888 正常命中
    assert len(hits["600888"]) == 1
    assert "600999" not in hits                  # 没有就别凭空造


def test_run_is_read_only(tmp_path: Path):
    cfg = _fixture(tmp_path)
    before = sorted(
        (p.as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in cfg.data_dir.rglob("*.csv")
    )
    res = mod.run(cfg)
    assert res.codes  # 跑出了结论
    after = sorted(
        (p.as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in cfg.data_dir.rglob("*.csv")
    )
    assert before == after


def test_markdown_renders_every_code_and_clues(tmp_path: Path):
    cfg = _fixture(tmp_path)
    res = mod.run(cfg)
    md = mod.render_markdown(res)
    for code in res.codes:
        assert f"`{code}`" in md
    assert "2026-09-05T23:31:10" in md
    assert "重建" in md
    assert "共 3 只" in md or "TOTAL" in md
    assert "旧副本" in md
    # 名称回填（600570 有名字，其余没有也不能报 KeyError）
    assert "恒生电子" in md
