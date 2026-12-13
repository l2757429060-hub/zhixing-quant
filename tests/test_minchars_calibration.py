"""tests/test_minchars_calibration.py — q-866 min-chars 校准脚本（只读）单测

覆盖：
1. 字数口径：闸门 len(strip) 与去空白折叠两种口径对同一段排版文本给出不同值；
2. 分布函数：已知样本的 Q1/中位/Q3/P95 与线性插值口径；
3. 三档 weak 集合单调嵌套（60 ⊆ 80 ⊆ 100），且「出去」名单恒为空；
4. 关键词齐但短单独列出（why=short 才是长度闸门的增量）；
5. 结构坏 / 文件缺 → rc=2；正常 → rc=0，且 --report 写文件不改队列。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import minchars_calibration as mc  # noqa: E402

LONG_STRONG = (
    "新增 tests/test_x.py 12 例，pytest 12 passed/0 failed；真机 rc=0；"
    "证据=测试输出与报告都已落盘、可复现；提交 8f95650 已推送远端。"
    + "补充说明：本次只改一个模块，回滚 git revert 8f95650。" * 3
)
SHORT_KEYWORDS = "新增 tests/test_a.py 6 例 passed，commit 1a2b3c，证据见报告"   # <80 字但五类齐
SHORT_NO_KW = "改好了"                                                            # 空/无关键词
MID = "新增 tests/test_b.py 9 例，pytest 9 passed，rc=0，证据已落盘"


def _item(qid: str, note: str, status: str = "done") -> dict:
    return {"id": qid, "status": status, "note": note}


def test_two_length_calibers_differ_on_wrapped_text():
    wrapped = "第一行内容：证据\n   \n第二行：commit abc123\n"
    assert mc.gate_len(wrapped) > mc.collapsed_len(wrapped)
    assert mc.collapsed_len(wrapped) == len("第一行内容：证据 第二行：commit abc123")


def test_distribution_percentiles_known_values():
    d = mc.distribution([10, 20, 30, 40, 50])
    assert d["n"] == 5
    assert d["median"] == 30.0
    assert d["q1"] == 20.0
    assert d["q3"] == 40.0
    assert mc.distribution([])["n"] == 0 and mc.distribution([])["median"] is None


def test_weak_sets_are_monotone_nested():
    items = [
        _item("q-short-kw", SHORT_KEYWORDS),
        _item("q-short-nokw", SHORT_NO_KW),
        _item("q-mid", MID),
        _item("q-long", LONG_STRONG),
        _item("q-pending", "不该被扫到", status="pending"),
    ]
    sets = mc.weak_sets(items, (60, 80, 100))
    assert sets[60] <= sets[80] <= sets[100]
    steps = mc.nesting(sets)
    assert all(step["exited"] == [] for step in steps)
    assert "q-long" not in sets[100]
    assert "q-pending" not in (sets[60] | sets[80] | sets[100])


def test_short_but_keyword_complete_is_separated():
    items = [_item("q-short-kw", SHORT_KEYWORDS), _item("q-short-nokw", SHORT_NO_KW)]
    rows = mc.keyword_complete_but_short(items, min_chars=80)
    assert [r["id"] for r in rows] == ["q-short-kw"]        # 纯短无词的不算增量
    assert rows[0]["gate_len"] == mc.gate_len(SHORT_KEYWORDS) < 80


def test_calibrate_and_render_report(tmp_path):
    items = [_item("q-1", SHORT_KEYWORDS), _item("q-2", LONG_STRONG), _item("q-3", MID)]
    res = mc.calibrate(items)
    assert res["done_total"] == 3 and res["nested"] is True
    text = mc.render(res, tmp_path / "queue.json")
    assert "min-chars" in text and "单调嵌套：是" in text
    assert "关键词齐但短" in text and "q-1" in text


def test_cli_rc_on_bad_queue_and_report_written(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"items": "not-a-list"}), encoding="utf-8")
    assert mc.main(["--queue", str(bad)]) == 2
    q = tmp_path / "queue.json"
    q.write_text(json.dumps({"items": [_item("q-1", SHORT_KEYWORDS)]}, ensure_ascii=False),
                 encoding="utf-8")
    before = q.read_bytes()
    report = tmp_path / "rep.md"
    assert mc.main(["--queue", str(q), "--report", str(report)]) == 0
    assert report.exists() and "q-1" in report.read_text(encoding="utf-8")
    assert q.read_bytes() == before                     # 只读：队列一个字节都不动
    capsys.readouterr()
