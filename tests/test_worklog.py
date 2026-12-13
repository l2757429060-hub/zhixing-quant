"""跨平台交接账（worklog）单测：开账、记段、摘要拼接、收口、截断与容错。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import worklog as W  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ASTOCK_WORKLOG_DIR", str(tmp_path))
    monkeypatch.setattr(W, "DIR", tmp_path)
    yield


def test_空任务没有交接摘要():
    assert W.brief("q-nothing") == ""


def test_开账后记一段能读回目标与下一棒():
    W.open_task("q-900", title="修 BOM", goal="让 17:30 管线跑通")
    W.append("q-900", platform="doubao", account="main", rc=0, elapsed_s=12.0,
             did="定位到 ps1 无 BOM 被 PS5.1 误解码", files=["D:/Tools/run_pipeline_if_ready.ps1"],
             next_step="加 BOM 后重跑一次")
    text = W.brief("q-900")
    assert "修 BOM" in text and "上一棒：doubao:main" in text
    assert "无 BOM" in text and "加 BOM 后重跑" in text


def test_第二棒能看出这是第几棒且不重复做():
    W.open_task("q-901", goal="写完报告")
    W.append("q-901", platform="doubao", rc=0, did="写完前三章", next_step="写第四章")
    W.append("q-901", platform="dsh", rc=0, did="写完第四章", next_step="校对")
    text = W.brief("q-901")
    assert "第 2 棒" in text
    assert "写完第四章" in text          # 上一棒的产出
    assert "写完前三章" in text          # 更早的也带上，避免重复劳动
    assert "别重复做" in text


def test_限流中断会记成一段而不是丢掉():
    W.open_task("q-902", goal="跑回测")
    W.append("q-902", platform="qwen", rc=1, elapsed_s=3.0,
             did="被限流中断（300s 冷却）", note="429 710022004")
    tl = W.timeline("q-902")
    assert "qwen" in tl and "被限流" in tl


def test_收口后不再算进行中():
    W.open_task("q-903", goal="收尾")
    W.append("q-903", platform="dsh", rc=0, did="跑完")
    W.close("q-903", summary="全部通过")
    tasks = [r["task"] for r in W.active_tasks()]
    assert "q-903" not in tasks
    assert "全部通过" in W.timeline("q-903")


def test_摘要过长会截断而不是撑爆提示词():
    W.open_task("q-904", goal="长任务")
    for i in range(40):
        W.append("q-904", platform="doubao", rc=0, did=f"第{i}段" + "细节" * 80)
    text = W.brief("q-904", max_chars=200)
    assert len(text) <= 200 + 80
    assert "截断" in text
    assert "data/worklog/q-904.md" in text


def test_只留最近六十段():
    W.open_task("q-905", goal="长跑")
    for i in range(70):
        W.append("q-905", platform="doubao", rc=0, did=f"第{i}段")
    assert len(W.load("q-905")["segments"]) == W.MAX_SEGMENTS


def test_文件名非法字符被清洗():
    W.open_task("q/../evil", goal="x")
    name = W._path("q/../evil").name
    assert "/" not in name and "\\" not in name
    assert name == "q..evil.json"


def test_损坏的账不抛异常只当没记录(tmp_path):
    p = tmp_path / "q-bad.json"
    p.write_text("{not json", encoding="utf-8")
    data = W.load("q-bad")
    assert data["segments"] == []
    assert W.brief("q-bad") == ""


def test_接手胶囊必须写清验收与下一步():
    W.open_task("q-910", title="修交接", goal="换平台也能接着干",
                accept=["capsule 含 next_actions", "测试 rc=0"],
                base_commit="abc123")
    W.checkpoint("q-910", phase="implement", did="写完 capsule 渲染",
                 next_actions=["补 checkpoint 单测", "跑 pytest"],
                 files=["ops/worklog.py"], tests=[{"cmd": "pytest tests/test_worklog.py",
                                                    "rc": 0, "tail": "9 passed"}],
                 artifacts=["ops/worklog.py"])
    text = W.capsule("q-910")
    assert "接手胶囊" in text
    assert "capsule 含 next_actions" in text
    assert "补 checkpoint 单测" in text
    assert "pytest tests/test_worklog.py" in text
    assert "abc123" in text


def test_胶囊过长时先保下一动作与账本路径():
    """红队实测：旧实现从尾部硬切，长任务最先丢的是下一动作和完整账路径。"""
    long = "很长的验收条款" * 40
    packet = {
        "schema": 1, "task": "q-913", "title": "长账", "goal": "长账也要能接手",
        "accept": [long] * 8, "status": "in_progress", "phase": "implement",
        "attempt": 9, "base_commit": "abc", "workspace": {"head": "def", "dirty_count": 3},
        "files": ["ops/worklog.py"], "last_files": ["ops/worklog.py"],
        "tests": [{"cmd": "pytest -q", "rc": 0, "tail": "ok"}],
        "last_did": "做了很多" * 100,
        "next_actions": ["下一步先跑 pytest", "再补单测", "最后提交", "第四步", "第五步"],
        "next": "下一步先跑 pytest", "blockers": [], "open": [],
        "worklog_md": "D:/Projects/a-share-quant-selector/data/worklog/q-913.md",
    }
    text = W.render_capsule(packet, max_chars=2400)
    assert len(text) <= 2400
    assert "下一动作" in text and "下一步先跑 pytest" in text
    assert "铁律" in text
    assert "q-913.md" in text


def test_检查点缺下一步直接拒绝():
    W.open_task("q-911", goal="不许含糊交接")
    with pytest.raises(ValueError):
        W.checkpoint("q-911", phase="implement", did="做了一半", next_actions=[])


def test_resume_packet_带工作区与基线():
    W.open_task("q-912", goal="接手包", base_commit="deadbee")
    W.checkpoint("q-912", phase="test", did="跑完单测",
                 next_actions=["提交"], tests=[{"cmd": "pytest -q", "rc": 0}])
    p = W.resume_packet("q-912")
    assert p["base_commit"] == "deadbee"
    assert p["phase"] == "test"
    assert p["next_actions"] == ["提交"]
    assert p["workspace"]["head"]
    assert p["tests"][-1]["cmd"] == "pytest -q"


def test_非git副本从collab基线取HEAD(tmp_path, monkeypatch):
    """bundle 导入的副本没有 .git（q-709 云主机实测 head=''）；基线由 .collab_baseline.json 顶上。"""
    (tmp_path / ".collab_baseline.json").write_text(
        json.dumps({"head": "79faed9", "branch": "main", "bundle_id": "bundle-x"},
                   ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(W, "ROOT", tmp_path)
    ws = W.workspace_state()
    assert ws["head"] == "79faed9"
    assert ws["head_source"] == "collab_baseline"
    W.open_task("q-914", goal="在云主机接手")
    p = W.resume_packet("q-914")
    assert p["base_commit"] == "79faed9"
    text = W.capsule("q-914")
    assert "79faed9" in text and "bundle 基线" in text
    # 非 git 副本不判基线漂移（没有可比的 git HEAD）
    assert "基线漂移" not in text


def test_非git且无基线时HEAD为空但标明来源(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "ROOT", tmp_path)
    ws = W.workspace_state()
    assert ws["head"] == ""
    assert ws["head_source"] == "none"
    assert W.head_info()["source"] == "none"
