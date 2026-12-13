"""tests/test_weight_label_collision_audit.py — 「权重」同名碰撞审计（q-628）

守四件事：
1. **合成 4 例各判一类**（模型制品 / 持仓 / 因子 / 方案）——错分即 FAIL；
2. **同名碰撞**：一句同时写「模型制品指纹」与「持仓权重」→ `ambiguous`（`snapshot_t0_prep:88` 那类）；
3. **裸标签**：`[权重] PASS`、`| 名单 | 权重 | 字段 |` 单独把「权重」当检查项名 → 进混用清单；
4. **只读**：扫真实 reports/scripts 前后逐字节不变，报告里四类表与混用清单都在。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "weight_collision_under_test", ROOT / "scripts" / "weight_label_collision_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

#: 四个合成例子：每个只带一类信号
SYNTHETIC = {
    "model_artifact": "- 制品指纹：ml_factor.pt 的 sha256_12 已核对，权重文件未变。\n",
    "position": "- 30 只等权，权重各 1/30，市值合计复核。\n",
    "factor": "- 因子权重按 IC 归一，权重 L1 距离 1.20。\n",
    "scheme": "- 权重配置方案：逆波动率 vs 风险平价，回撤更小但换手 +3%。\n",
}

AMBIGUOUS_LINE = "- 权重口径：没有每股持仓权重字段，所以「权重和」落成「模型制品指纹校验和」。\n"
BARE_CHECK = "[权重] PASS      ml_factor.size 17909=17909；sha256_12 9aae67cb25b9\n"
BARE_TABLE = "| 名单 | 权重 | 字段 | 12-04 台账（backfill=0 那条） |\n"


def _write(dirp: Path, name: str, body: str) -> Path:
    p = dirp / name
    p.write_text(body, encoding="utf-8")
    return p


def test_synthetic_four_examples_each_get_their_class(tmp_path: Path):
    """四例各判一类；任何一例落到别的类 = FAIL。"""
    got = {}
    for expect, body in SYNTHETIC.items():
        p = _write(tmp_path, f"{expect}.md", body)
        rows = audit.scan_text(p, "report")
        assert rows, expect
        got[expect] = rows[0]["cls"]
        assert got[expect] == expect, f"{expect} 被误判成 {got[expect]}"
    assert set(got.values()) == set(SYNTHETIC)


def test_model_and_position_in_one_sentence_is_ambiguous(tmp_path: Path):
    p = _write(tmp_path, "amb.md", AMBIGUOUS_LINE)
    row = audit.scan_text(p, "report")[0]
    assert row["cls"] == "ambiguous"
    assert row["ambiguous"] is True
    assert audit.suggest_rename(row).startswith("拆两句")


def test_bare_label_check_item_is_a_collision(tmp_path: Path):
    p = _write(tmp_path, "bare.md", BARE_CHECK + BARE_TABLE)
    rows = audit.scan_text(p, "report")
    assert [r["bare_label"] for r in rows] == [True, True]
    # 裸标签行用整行判类：`[权重] PASS` 后面跟着 sha256 → 模型制品
    assert rows[0]["cls"] == "model_artifact"
    coll = audit.collisions(rows)
    assert len(coll) == 2 and all("裸标签" in c["why"] for c in coll)


def test_qualified_header_is_not_a_bare_label(tmp_path: Path):
    """`| 权重（IC 归一） |` 自带口径，不算裸标签。"""
    p = _write(tmp_path, "qual.md", "| 测试年 | 因子 | 权重（IC 归一） |\n")
    assert audit.scan_text(p, "report")[0]["bare_label"] is False


def test_real_scan_is_read_only_and_flags_snapshot_88():
    """真机扫描：snapshot_t0_prep:88 必须在混用清单里；扫前后逐字节不变。"""
    targets = [ROOT / "reports" / "snapshot_t0_prep_2026.md",
               ROOT / "scripts" / "weight_label_collision_audit.py"]
    before = {t.name: t.read_bytes() for t in targets}
    rows = audit.scan(ROOT / "reports", ROOT / "scripts")
    coll = audit.collisions(rows)
    hits = {(c["file"], c["lineno"]) for c in coll}
    assert ("snapshot_t0_prep_2026.md", 88) in hits
    after = {t.name: t.read_bytes() for t in targets}
    assert after == before


def test_report_renders_counts_and_collision_list(tmp_path: Path):
    rows = audit.scan(ROOT / "reports", ROOT / "scripts")
    summary = audit.summarize(rows)
    text = audit.build_report(summary, rows, audit.collisions(rows),
                              ROOT / "reports", ROOT / "scripts")
    for cls in ("model_artifact", "position", "factor", "scheme"):
        assert f"`{cls}`" in text
    assert "混用清单" in text and "snapshot_t0_prep_2026.md:88" in text
    assert "只读" in text


def test_missing_dirs_return_2(tmp_path: Path):
    assert audit.main(["--reports", str(tmp_path / "nope")]) == 2
    assert audit.main(["--reports", str(ROOT / "reports"),
                       "--scripts", str(tmp_path / "nope")]) == 2
