"""统一跨设备协同入口 ops/collab.py 单测。

覆盖：设备注册、车道推断、四车道派工（至少 1 统筹 + 1 研究）、文件冲突、
apply-lanes 只填缺失、status 汇总、跨设备单点审计、handoff 胶囊委托。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import collab as C  # noqa: E402


def _mkroot(tmp_path: Path) -> Path:
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "rounds").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _devices(root: Path, *, n: int = 1) -> dict:
    rows = [{
        "id": "desktop", "name": "DESKTOP", "os": "windows", "root": str(root),
        "transport": "local", "capabilities": ["write", "shell", "git"],
        "max_parallel": 4, "lanes": list(C.LANES), "status": "online",
    }]
    if n > 1:
        rows.append({
            "id": "vm", "name": "云主机", "os": "linux", "root": str(root),
            "transport": "ssh", "capabilities": ["write", "shell"],
            "max_parallel": 4, "lanes": ["research", "ops"], "status": "online",
        })
    return {"version": 1, "devices": rows}


def _item(i: str, *, status="pending", title="", files=None, lane=None,
          priority=2) -> dict:
    out = {"id": i, "status": status, "title": title or f"任务 {i}",
           "priority": priority, "files": files or [],
           "created_at": "2026-12-07T00:00:00"}
    if lane:
        out["lane"] = lane
    return out


def _queue(root: Path, items: list[dict]) -> None:
    _write(root / "ops" / "queue.json", {"version": 1, "seq": 999, "items": items})


def _policy(root: Path, *, max_parallel=4, lanes=None) -> None:
    _write(root / "ops" / "slot_policy.json", {
        "version": 2, "max_parallel": max_parallel,
        "lanes": lanes or {"orchestrate": 1, "research": 2, "ops": 1},
        "elastic": 0,
    })


def test_设备在线只认status_远端本地路径不探活(tmp_path):
    # 设备表跨设备共享：desktop 的 D:\ 路径在 vm 上不存在，不能被误判离线
    d = C.Device(id="desktop", name="DESKTOP", os="windows",
                 root=str(tmp_path / "definitely-not-here"), transport="local",
                 capabilities=("write", "shell", "git"), status="online")
    assert d.online is True
    off = C.Device(id="vm", name="云主机", os="linux", root="/tmp/x",
                   transport="bundle", capabilities=("read", "shell"), status="offline")
    assert off.online is False


def test_推断车道_统筹研究运维不靠人肉标签():
    assert C.infer_lane(_item("q-1", title="统筹四车道并写 handoff")) == "orchestrate"
    assert C.infer_lane(_item("q-2", title="全池 A/B 回测归因")) == "research"
    assert C.infer_lane(_item("q-3", title="修 enroll 双写", files=["ops/queue.py"])) == "ops"
    # 「调度链」不是统筹：q-681 是 forward_audit 的运维任务，曾被关键词吸进统筹槽
    assert C.infer_lane(_item("q-681",
                              title="forward_audit MISSING 分支在调度链上不可达",
                              files=["scripts/forward_audit_wire_retry.py"])) == "ops"
    assert C.infer_lane(_item("q-4", title="补 README", files=["docs/x.md"])) == "docs"
    assert C.infer_lane(_item("q-5", title="跑一次蒸馏窗口")) == "research"
    # 显式 lane 永远优先
    assert C.infer_lane(_item("q-6", title="随便", lane="audit")) == "audit"


def test_推断车道_round字样不再吸进统筹_q680_目标复核():
    # 产物名 goal_review_round003.md 里的 "round003" 曾把只读复核判成 orchestrate，
    # 占住统筹 1/1，按 ROUND_PROTOCOL §4.1 目标复核应走 research。
    assert C.infer_lane(_item("q-7", title="复核系统目标：第3轮四车道供给是否推进主目标",
                              files=["reports/goal_review_round003.md"])) == "research"
    # 文件名里带 round 但和轮次协议无关的产物，也不该被吸进统筹
    assert C.infer_lane(_item("q-8", title="统计往返耗时",
                              files=["reports/roundtrip_latency.md"])) != "orchestrate"
    # 真正的轮次/协议字样仍归统筹
    assert C.infer_lane(_item("q-9", title="开轮次并登记交接")) == "orchestrate"


def test_统筹保留席只给统筹任务_handoff工具归ops():
    # q-855 实测：handoff brief 工具任务被关键词吸进 orchestrate，占掉统筹 1/1。
    assert C.infer_lane(_item("q-855", title="handoff brief 标注超预算槽位（只读）",
                              files=["ops/handoff.py"])) == "ops"
    # 显式写 orchestrate 但只是 round.py 工具修复，同样要改判回 ops。
    assert C.infer_lane(_item("q-712", title="round.py handoff 在未终态时也能出预交接",
                              lane="orchestrate", files=["ops/round.py"])) == "ops"
    # 真统筹任务仍能占保留席。
    assert C.infer_lane(_item("q-1", title="统筹四车道并写 handoff")) == "orchestrate"


def test_普通轮次诊断不被误判成统筹_q876():
    # q-876 实测：标题里的“轮次 0 晋升”只是业务诊断，不是统筹动作；
    # 旧规则把裸“轮次”当强信号，导致它占掉统筹 1/1、真统筹无法开工。
    item = _item("q-876", title="训练回路空转诊断（只读）：轮次 0 晋升是判据还是模型",
                 files=["reports/training_loop_diagnosis.md"])
    assert not C.is_coordinator_task(item)
    assert C.infer_lane(item) != "orchestrate"
    # 明确的统筹/开轮/调度信号仍归统筹
    assert C.is_coordinator_task(_item("q-9", title="开轮次并登记交接"))


def test_ops目录下的md文档仍归文档_q883():
    # q-883 实测：文件放 ops/COLLAB.md，目录前缀命中 code_dirs，文档任务被吸进 ops。
    # 只有代码后缀或代码目录下的非文档文件才算运维。
    item = _item("q-883", title="文档：协调席提示词与远程租约契约补写 COLLAB.md",
                 files=["ops/COLLAB.md"])
    assert C.infer_lane(item) == "docs"
    # ops 下的代码文件仍归运维
    assert C.infer_lane(_item("q-886", title="修 dequeue 竞态",
                              files=["ops/queue.py"])) == "ops"


def test_四车道派工至少一门统筹一门研究(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root)
    _write(root / "ops" / "collab_devices.json", _devices(root))
    _queue(root, [
        _item("q-o", title="统筹四车道", files=["reports/orchestrate.md"], priority=1),
        _item("q-r1", title="研究 A/B 回测", files=["research/a.py"], priority=2),
        _item("q-r2", title="研究因子", files=["research/b.py"], priority=3),
        _item("q-p", title="修 enroll", files=["ops/queue.py"], priority=2),
    ])
    plan = C.assign(root, limit=4)
    assert plan["cap"] == 4
    assert [x["task"] for x in plan["selected"]] == ["q-o", "q-r1", "q-r2", "q-p"]
    assert {x["lane"] for x in plan["selected"]} == {"orchestrate", "research", "ops"}
    assert plan["selected"][0]["device"] == "desktop"
    assert plan["selected"][0]["capsule_cmd"] == "python ops/worklog.py capsule q-o"
    assert plan["lane_gaps"] == []


def test_文件冲突与设备能力会挡住而不是硬塞(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root, lanes={"orchestrate": 1, "research": 1, "ops": 1})
    _write(root / "ops" / "collab_devices.json", _devices(root))
    _queue(root, [
        _item("q-run", status="in_progress", title="在跑", files=["a.py"]),
        _item("q-same", title="撞文件", files=["a.py"], lane="research"),
        _item("q-ok", title="研究", files=["b.py"]),
        _item("q-doc", title="文档", files=["docs/x.md"]),  # 车道 docs 配额 0
    ])
    plan = C.assign(root, limit=2)
    assert [x["task"] for x in plan["selected"]] == ["q-ok"]
    assert any(h["task"] == "q-same" and "a.py" in h["reason"] for h in plan["holds"])
    assert all(x["task"] != "q-doc" for x in plan["selected"])


def test_设备不在线时明确报没有可用设备(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root, lanes={"orchestrate": 1, "research": 1, "ops": 0})
    cfg = _devices(root, n=1)
    cfg["devices"][0]["status"] = "offline"
    _write(root / "ops" / "collab_devices.json", cfg)
    _queue(root, [_item("q-r", title="研究", files=["r.py"])])
    plan = C.assign(root, limit=2)
    assert plan["selected"] == []
    assert any("没有可用设备" in h["reason"] for h in plan["holds"])


def test_apply_lanes_只填缺失不覆盖显式(tmp_path):
    root = _mkroot(tmp_path)
    _queue(root, [
        _item("q-a", title="统筹调度"),
        _item("q-b", title="研究", lane="ops"),
        _item("q-c", title="修脚本", files=["scripts/x.ps1"]),
        _item("q-d", title="handoff brief", files=["ops/handoff.py"],
              lane="orchestrate"),
    ])
    out = C.apply_lanes(root)
    assert out["changed"] == ["q-a:orchestrate", "q-c:ops", "q-d:ops"]
    data = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8"))
    lanes = {i["id"]: i["lane"] for i in data["items"]}
    assert lanes == {"q-a": "orchestrate", "q-b": "ops", "q-c": "ops", "q-d": "ops"}


def test_status_汇总设备车道与统筹任务(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root)
    _write(root / "ops" / "collab_devices.json", _devices(root, n=2))
    _queue(root, [
        _item("q-678", status="in_progress", title="统筹四车道", lane="orchestrate"),
        _item("q-r", status="in_progress", title="研究", lane="research"),
        _item("q-r2", status="in_progress", title="研究2", lane="research"),
        _item("q-p", status="in_progress", title="修脚本", lane="ops"),
        _item("q-next", title="下一研究"),
    ])
    _write(root / "data" / "collab" / "inbox" / "b1" / "repo" / "data" / "collab"
           / "import_receipt.json",
           {"bundle_id": "b1", "device_id": "vm", "device_name": "云主机",
            "imported_at": "2026-12-07T23:48:55", "source_head": "5f2d8eb",
            "tasks": ["q-678"]})
    st = C.status(root)
    assert st["coordinator"] == ["q-678"]
    assert st["peers"][0]["device_id"] == "vm"
    assert st["queue"]["in_progress"] == 4
    assert st["lanes"]["running"] == {"orchestrate": 1, "research": 2, "ops": 1,
                                     "data": 0, "audit": 0, "docs": 0}
    assert st["lanes"]["free"]["research"] == 0
    assert st["devices"][0]["online"] is True


def test_audit_有统筹任务时不再报coordinator_absent(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "collab_devices.json", _devices(root, n=2))
    _queue(root, [_item("q-678", status="in_progress", title="统筹", lane="orchestrate")])
    monkeypatch.setattr(C.S, "audit", lambda _root=root: {
        "risks": [{"kind": "coordinator_absent", "severity": "warn", "detail": "旧判据"}],
        "verdict": "warn",
    })
    out = C.audit(root)
    assert out["coordinator"] == ["q-678"]
    assert all(r["kind"] != "coordinator_absent" for r in out["risks"])
    assert out["verdict"] != "critical"


def test_audit_单设备是critical(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "collab_devices.json", _devices(root, n=1))
    monkeypatch.setattr(C.S, "audit", lambda _root=root: {"risks": [], "verdict": "ok"})
    out = C.audit(root)
    assert any(r["kind"] == "device_single_point" and r["severity"] == "critical"
               for r in out["risks"])
    assert out["verdict"] == "critical"


def test_handoff_委托给worklog胶囊(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    called = {}

    def fake(task, root=None):
        called["task"] = task
        return {"task": task, "state": {"phase": "recon"}}

    monkeypatch.setattr(C.W, "resume_packet", fake)
    out = C.handoff("q-678", root)
    assert out["task"] == "q-678"
    assert called == {"task": "q-678"}


def test_lane_open_配额0与已满都拒绝(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root, lanes={"orchestrate": 1, "research": 1, "ops": 1})
    items = [
        _item("q-r", status="in_progress", title="研究", lane="research"),
        _item("q-a", status="in_progress", title="审计", lane="audit"),
        _item("q-o", title="统筹", lane="orchestrate"),
    ]
    assert C.lane_open(items, "research", root)[0] is False
    assert C.lane_open(items, "audit", root) == (False, "车道 audit 配额 0")
    assert C.lane_open(items, "orchestrate", root) == (True, "")
    assert C.lane_open(items, "ops", root)[0] is True


def test_lane_open_非统筹任务不得占统筹保留席(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root, lanes={"orchestrate": 1, "research": 1, "ops": 1})
    items = [_item("q-855", title="handoff brief 标注超预算槽位",
                   files=["ops/handoff.py"], lane="orchestrate")]
    ok, why = C.lane_open(items, "orchestrate", root, item=items[0])
    assert ok is False
    assert "只收统筹任务" in why


def test_manifest_每路都带设备与胶囊命令(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root, lanes={"orchestrate": 1, "research": 1, "ops": 1})
    _write(root / "ops" / "collab_devices.json", _devices(root, n=2))
    _queue(root, [
        _item("q-o", title="统筹", files=["reports/o.md"], priority=1),
        _item("q-r", title="研究", files=["research/r.py"], priority=2),
        _item("q-p", title="修脚本", files=["ops/x.py"], priority=2),
    ])
    out = C.manifest(root)
    assert out["max_agents"] == 3
    assert all(w["device"] and w["capsule_cmd"].startswith("python ops/worklog.py capsule")
               for w in out["workers"])
    assert out["audit"]["verdict"] in ("ok", "warn", "critical")


# ---------------------------------------------------- verify：可接手三步门槛

def _verify_root(tmp_path: Path, *, baseline: str | None = "abc1234",
                 with_tests: bool = True) -> Path:
    root = _mkroot(tmp_path)
    _queue(root, [_item("q-x", status="in_progress", title="验证任务")])
    if baseline is not None:
        _write(root / ".collab_baseline.json", {"schema": 1, "head": baseline})
    if with_tests:
        for rel in C.VERIFY_TESTS:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
    return root


def test_verify_三项全绿_rc0(tmp_path):
    root = _verify_root(tmp_path)
    seen = {}

    def runner(r, files):
        seen["root"], seen["files"] = r, list(files)
        return 0, "2 passed in 0.5s"

    out = C.verify(root, task="q-x", test_runner=runner)
    assert out["ok"] is True and out["rc"] == 0
    assert [c["ok"] for c in out["checks"]] == [True, True, True]
    assert seen["files"] == list(C.VERIFY_TESTS)
    assert "2 passed" in out["checks"][2]["detail"]
    rendered = C._render_verify(out)
    assert rendered.count("[PASS]") == 3 and "rc=0" in rendered


def test_verify_缺基线_rc1并指出缺哪项(tmp_path, monkeypatch):
    root = _verify_root(tmp_path, baseline=None)
    # 模拟「有 git 但没落基线」：HEAD 可判定，只有基线这一项缺
    monkeypatch.setattr(C.W, "workspace_state",
                        lambda r=None: {"head": "git123", "head_source": "git",
                                        "branch": "main", "dirty_count": 0, "dirty": []})
    out = C.verify(root, task="q-x", test_runner=lambda r, f: (0, "2 passed"))
    assert out["ok"] is False and out["rc"] == 1
    assert out["checks"][0]["ok"] is False
    assert "缺基线" in out["checks"][0]["detail"]
    # 其他两项仍是绿的：只报缺的那项，不连坐
    assert out["checks"][1]["ok"] is True and out["checks"][2]["ok"] is True
    assert "基线" in C._render_verify(out)


def test_verify_非git无基线_HEAD未知(tmp_path, monkeypatch):
    root = _verify_root(tmp_path, baseline=None)
    # tmp 目录不是 git 仓，且没有基线 → handoff 的 HEAD 只能报未知
    monkeypatch.setattr(C.W, "workspace_state",
                        lambda r=None: {"head": "", "head_source": "none",
                                        "branch": "", "dirty_count": 0, "dirty": []})
    out = C.verify(root, task="q-x", test_runner=lambda r, f: (0, "2 passed"))
    assert out["rc"] == 1
    head_check = out["checks"][1]
    assert head_check["ok"] is False and "未知" in head_check["detail"]


def test_verify_缺测试_rc1点名文件(tmp_path):
    root = _verify_root(tmp_path, with_tests=False)
    out = C.verify(root, task="q-x")  # 默认 runner 会先查文件存在性，不真跑 pytest
    assert out["rc"] == 1
    test_check = out["checks"][2]
    assert test_check["ok"] is False and "缺测试" in test_check["detail"]
    assert "test_worklog.py" in test_check["detail"]


def test_local_device_id_按仓库路径认出本机(tmp_path):
    root = _mkroot(tmp_path)
    _write(root / "ops" / "collab_devices.json", _devices(root))
    assert C.local_device_id(root) == "desktop"
    assert C.local_device_id(tmp_path / "not-in-table") == ""


def test_dispatch_remote_打包任务并记租约(tmp_path, monkeypatch):
    root = _mkroot(tmp_path)
    _policy(root, max_parallel=4)
    _write(root / "ops" / "collab_devices.json", _devices(root, n=2))
    _queue(root, [_item("q-r", title="研究报告只读核对", files=["reports/x.md"])])
    payload = C.dispatch_remote(root, device="vm", tasks=["q-r"])
    assert payload["rc"] == 0
    assert payload["tasks"] == ["q-r"]
    assert Path(payload["bundle"]).is_file()
    assert C.active_remote_tasks(root) == {"q-r"}
    leases = C.load_leases(root)
    assert leases[-1]["device"] == "vm" and leases[-1]["status"] == "dispatched"
    # 回收后本机重新可以接
    assert C.recall_remote(root, packet=payload["packet_id"])["recalled"] == 1
    assert C.active_remote_tasks(root) == set()


def test_dispatch_remote_拒绝离线或能力不足设备(tmp_path):
    root = _mkroot(tmp_path)
    _policy(root)
    cfg = _devices(root, n=2)
    cfg["devices"][1]["status"] = "offline"
    _write(root / "ops" / "collab_devices.json", cfg)
    _queue(root, [_item("q-r", title="研究", files=["reports/x.md"])])
    out = C.dispatch_remote(root, device="vm", tasks=["q-r"])
    assert out["rc"] == 1 and "离线" in out["error"]
