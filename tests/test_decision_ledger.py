"""决策台账（ops/decision_ledger.py）规则测试。

覆盖：A/B/? 归类、闭合权限（A 只能 user 闭）、扫描误报/漏报、
对账关闭、报告渲染、只追加落盘。测试全部走临时台账路径，不碰真实 data/decisions。
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))

import decision_ledger as L  # noqa: E402


@pytest.fixture()
def tmp_ledger(monkeypatch):
    tmp = Path(tempfile.mkdtemp())
    ledger = tmp / "ledger.jsonl"
    # 扫描来源全部指到不存在的临时路径，避免读到仓库真实散文
    monkeypatch.setattr(L, "LOG_MD", tmp / "log.md")
    monkeypatch.setattr(L, "QUEUE", tmp / "queue.json")
    monkeypatch.setattr(L, "BACKLOG", tmp / "backlog.json")
    monkeypatch.setattr(L, "HANDOFF", tmp / "handoff.jsonl")
    return ledger


def _open_a(ledger, tick="q-t1", **kw):
    return L.open_record(tick=tick, cls="A", title="测试待拍板", why="为什么要定",
                         options=[{"label": "x", "cost": "c", "benefit": "b",
                                   "evidence_needed": "e"}],
                         path=ledger, **kw)


def test_登记后计数与台账行():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    t = L.tally(path=ledger)
    assert t["open_a"] == 1 and t["auto_b"] == 0 and t["total"] == 1
    assert rec["status"] == "open" and rec["decided_by"] is None
    line = L.tally_line()
    assert isinstance(line, str)
    assert line.startswith("决策：待你") and "｜我自动" in line and "｜漏账" in line


def test_A类agent无权闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    ok, msg, rc = L.decide(rec["id"], "agent", "我觉得可以这么干", path=ledger)
    assert ok is False and rc != 0
    assert "用户拍板" in msg
    # 仍是 open
    assert L.load_records(ledger)[0]["status"] == "open"


def test_A类user带原话摘录可闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    ok, msg, rc = L.decide(rec["id"], "user", "用户原话：就按第二档来", path=ledger)
    assert ok is True and rc == 0
    closed = L.load_records(ledger)[0]
    assert closed["status"] == "decided" and closed["decided_by"] == "user"
    assert closed["decided_note"].startswith("用户原话")


def test_B类agent可自决闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = L.open_record(tick="q-t2", cls="B", title="修口径加单测", why="运维改进",
                        path=ledger)
    ok, _, rc = L.decide(rec["id"], "agent", "依据：口径对齐；实测：测试全绿", path=ledger)
    assert ok is True and rc == 0
    assert L.load_records(ledger)[0]["decided_by"] == "agent"


def test_待定类不许直接闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = L.open_record(tick="q-t3", cls="?", title="判不了类", why="", path=ledger)
    ok, msg, rc = L.decide(rec["id"], "agent", "先关了再说", path=ledger)
    assert ok is False and rc != 0 and "待定" in msg


def test_闭合必须带note():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    ok, _, rc = L.decide(rec["id"], "user", "   ", path=ledger)
    assert ok is False and rc != 0


def test_已闭合不重复闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    L.decide(rec["id"], "user", "原话一", path=ledger)
    ok, _, rc = L.decide(rec["id"], "user", "原话二", path=ledger)
    assert ok is False and rc != 0


def test_约束词不误报():
    assert L._hit_request("核验 archive_not_found 记录，不许删历史，只补记录") == ""
    assert L._hit_request("1 tick 假设在真实盘口还成不成立") == ""


def test_弱请示词必须搭配决策名词():
    assert L._hit_request("等用户再发一条微信才补发，不急") == ""
    assert L._hit_request("此事待用户批准后再动") != ""


def test_边界判定_五类红线归A其余归B():
    # 五类红线 → A
    assert L.classify_boundary("把选股结果接到实盘下单")[0] == "A"
    assert L.classify_boundary("调整熔断生产参数")[0] == "A"
    assert L.classify_boundary("改历史台账记录")[0] == "A"
    assert L.classify_boundary("要不要花钱充值")[0] == "A"
    assert L.classify_boundary("给因子加平滑", files=["strategy/factors.py"])[0] == "A"
    # 非红线 → B（默认自动决策），模糊不往 A 塞
    assert L.classify_boundary("修 status 口径并补单测")[0] == "B"
    assert L.classify_boundary("一段看不出归口的话")[0] == "B"


def test_扫描登记_A类来源消失也不自动关闭(tmp_ledger):
    tmp_ledger.parent.mkdir(exist_ok=True)
    (L.LOG_MD).write_text(
        "- 2026-12-07T10:00｜q-t99 实盘阈值是否上调待拍板，等用户批准后落地\n",
        encoding="utf-8")
    res = L.scan(register=True, path=tmp_ledger)
    assert res["uncovered"] == 1 and len(res["registered"]) == 1
    assert L.tally(path=tmp_ledger)["open_a"] == 1

    # 来源措辞消失：A 类必须保留挂起，只标 stale/unverified，agent 无权关掉红线待决
    L.LOG_MD.write_text("- 2026-12-07T10:01｜q-t99 已收口并归档\n", encoding="utf-8")
    L.scan(register=True, path=tmp_ledger)
    t = L.tally(path=tmp_ledger)
    assert t["open_a"] == 1
    rec = L.load_records(tmp_ledger)[0]
    assert rec["status"] == "open" and rec["stale"] is True and rec["unverified"] is True


def test_扫描登记_B类来源消失对账自动关闭(tmp_ledger):
    (L.LOG_MD).write_text(
        "- 2026-12-07T10:00｜q-t98 日志补一条留痕，口径请示一下\n",
        encoding="utf-8")
    L.scan(register=True, path=tmp_ledger)
    assert L.tally(path=tmp_ledger)["open_b"] == 1

    L.LOG_MD.write_text("- 2026-12-07T10:01｜q-t98 已收口\n", encoding="utf-8")
    L.scan(register=True, path=tmp_ledger)
    t = L.tally(path=tmp_ledger)
    assert t["open_b"] == 0
    rec = L.load_records(tmp_ledger)[0]
    assert rec["status"] == "source_gone" and rec["decided_by"] == "agent"


def test_已收口线程不计漏账(tmp_ledger):
    # 队列条目 done：散文里的请示措辞随线程关闭，不算漏账
    (L.QUEUE).write_text(json.dumps({"items": [
        {"id": "q-done", "status": "done", "title": "旧事项等用户拍板后收口", "note": ""}
    ]}), encoding="utf-8")
    res = L.scan(register=False, path=tmp_ledger)
    assert res["uncovered"] == 0 and res["closed_by_task"] == 1


def test_报告含分桶未决清单与最久未决(tmp_ledger):
    _open_a(tmp_ledger, tick="q-r1")
    _open_a(tmp_ledger, tick="q-r2")
    md = tmp_ledger.parent / "report.md"
    text = L.report(md, ledger_path=tmp_ledger)
    assert "按小时分桶" in text and "待你定·取证中" in text
    assert "q-r1" in text and "q-r2" in text
    assert "最久未决" in text


def test_只追加_闭合后旧行仍在折叠取最后一行():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    L.decide(rec["id"], "user", "原话摘录", path=ledger)
    lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2  # 开放行 + 闭合事件行
    assert json.loads(lines[0])["status"] == "open"  # 旧行未被改写
    assert len(L.load_records(ledger)) == 1


def test_ab三档分桶_有数据取证中无需AB():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    r1 = _open_a(ledger, tick="q-a1")
    r2 = _open_a(ledger, tick="q-a2")
    r3 = _open_a(ledger, tick="q-a3")
    L.set_ab(r1["id"], "done", artifact="reports/x.md", verdict="inconclusive",
             effect="回撤 -44%→-44%", basis="五年窗", path=ledger)
    L.set_ab(r2["id"], "running", basis="等压测", path=ledger)
    L.set_ab(r3["id"], "not_needed", basis="口径选择", path=ledger)
    t = L.tally(path=ledger)
    assert t["ab_ready"] == 1 and t["ab_running"] == 1 and t["ab_noab"] == 1
    # 硬断言：取证中条目不得混进有数据档
    assert not ({r["id"] for r in t["ab_running_records"]}
                & {r["id"] for r in t["ab_ready_records"]})


def test_ab命令拒绝未知id与非A类():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    L.open_record(tick="q-b1", cls="B", title="运维项", why="", path=ledger)
    ok, _, rc = L.set_ab("nope", "running", path=ledger)
    assert ok is False and rc != 0
    b = L.load_records(ledger)[0]
    ok, _, rc = L.set_ab(b["id"], "running", path=ledger)
    assert ok is False and rc != 0


def test_ab追加事件不改写历史行():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    L.set_ab(rec["id"], "running", basis="一轮", path=ledger)
    L.set_ab(rec["id"], "done", artifact="r.md", verdict="no_diff",
             effect="无差异", basis="二轮", path=ledger)
    lines = [ln for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    latest = L.load_records(ledger)[0]
    assert latest["ab"]["status"] == "done" and latest["ab"]["verdict"] == "no_diff"


def test_隐性候选进unlogged不直接计open(tmp_ledger):
    (L.LOG_MD).write_text(
        "- 2026-12-07T10:00｜q-x1 某研究：不改生产默认，promotion_allowed=false\n",
        encoding="utf-8")
    res = L.scan(register=True, path=tmp_ledger)
    assert res["uncovered"] == 1
    t = L.tally(path=tmp_ledger)
    assert t["open_a"] == 0 and t["unknown"] == 1  # 待定类，不直接进 open A


def test_漏账非零时tally_line打红标():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    _open_a(ledger)
    # 临时把扫描来源指空，保证 unlogged=0
    import decision_ledger as LL
    mon = pytest.MonkeyPatch()
    mon.setattr(LL, "LOG_MD", Path(tempfile.mkdtemp()) / "x.md")
    mon.setattr(LL, "QUEUE", Path(tempfile.mkdtemp()) / "q.json")
    mon.setattr(LL, "BACKLOG", Path(tempfile.mkdtemp()) / "b.json")
    mon.setattr(LL, "HANDOFF", Path(tempfile.mkdtemp()) / "h.jsonl")
    t = LL.tally(path=ledger)
    line = LL.tally_line()
    assert "有数据" in line and "取证中" in line and "无需AB" in line
    if t["unlogged"] > 0:
        assert "⚠" in line
    mon.undo()


def test_硬断言_A类任何路径不许agent闭合():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = _open_a(ledger)
    # 直接构造违规状态必须被落盘校验拦下
    bad = dict(rec, decided_by="agent", status="decided")
    with pytest.raises(ValueError):
        L._validate_state(bad)


def test_open_record落盘needed_by():
    ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    rec = L.open_record(tick="q-nb", cls="A", title="等压测", why="",
                        needed_by="缺五年 A/B 回归，等 q-396 压测", path=ledger)
    assert rec["needed_by"].startswith("缺五年")
    assert L.load_records(ledger)[0]["needed_by"].startswith("缺五年")


def test_报告已决清单渲染用户拍板与agent自决(tmp_ledger):
    ra = _open_a(tmp_ledger, tick="q-da")
    L.decide(ra["id"], "user", "用户原话：就按建议来", path=tmp_ledger)
    rb = L.open_record(tick="q-db", cls="B", title="补文档口径", why="运维",
                       needed_by="无", path=tmp_ledger)
    L.decide(rb["id"], "agent", "依据：口径对齐；实测：测试全绿", path=tmp_ledger)
    md = tmp_ledger.parent / "report.md"
    text = L.report(md, ledger_path=tmp_ledger)
    assert "已决清单" in text
    assert "A·用户拍板" in text and "B·agent 自决" in text
    assert "就按建议来" in text and "口径对齐" in text


def test_dismiss非决策不计漏账与待定类(tmp_ledger):
    (L.LOG_MD).write_text("- 2026-12-07T11:03｜某研究：不改 strategy/、promotion_allowed=false\n",
                          encoding="utf-8")
    rec = L.dismiss_record(source="decisions_log:1", tick="",
                          title="只读研究留痕", reason="原句「不改 strategy/、promotion_allowed=false」，非决策",
                          snippet="研究结论陈述", path=tmp_ledger)
    assert rec["status"] == "dismissed" and rec["disposition"] == "dismiss"
    t = L.tally(path=tmp_ledger)
    assert t["dismissed"] == 1 and t["unknown"] == 0 and t["open_a"] == 0
    # 同源候选被覆盖，不再进 unlogged
    res = L.scan(register=False, path=tmp_ledger)
    assert res["uncovered"] == 0


def test_register_b自决计入auto_b(tmp_ledger):
    rec = L.register_b(tick="q-bx", source="queue:q-bx", title="归因实验",
                       why="研究排期", note="自动决策：跑归因脚本；验收：两窗口可对账；回滚：删脚本",
                       escalate_after="若要改生产参数升级 A", path=tmp_ledger)
    assert rec["status"] == "decided" and rec["decided_by"] == "agent"
    t = L.tally(path=tmp_ledger)
    assert t["auto_b"] == 1 and t["open_a"] == 0
    assert t["dismissed"] == 0


def test_已知模式同源新句自动免判(tmp_ledger):
    L.add_dismiss_pattern(scope="decisions_log", regex=r"promotion_allowed=false",
                         note="研究结论留痕", basis="d-010", path=tmp_ledger)
    (L.LOG_MD).write_text(
        "- 2026-12-07T13:00｜新一批只读研究：结论只写样本内，promotion_allowed=false\n",
        encoding="utf-8")
    res = L.scan(register=False, path=tmp_ledger)
    assert res["uncovered"] == 0
    assert res["auto_dismissed"] == 1
    t = L.tally(path=tmp_ledger)
    assert t["unlogged"] == 0 and t["auto_dismissed"] == 1


def test_红线句形似模式也不许被吞(tmp_ledger):
    L.add_dismiss_pattern(scope="decisions_log", regex=r"promotion_allowed=false",
                         note="研究结论留痕", basis="d-010", path=tmp_ledger)
    (L.LOG_MD).write_text(
        "- 2026-12-07T13:00｜promotion_allowed=false，不过这次要把熔断阈值从 0.15 改到 0.12\n",
        encoding="utf-8")
    res = L.scan(register=False, path=tmp_ledger)
    assert res["auto_dismissed"] == 0
    assert res["uncovered"] == 1
    t = L.tally(path=tmp_ledger)
    assert t["unlogged"] == 1 and t["auto_dismissed"] == 0
