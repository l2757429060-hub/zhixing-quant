"""tests/test_review_enroll.py — 审计 → 待办池 → 队列的最后一公里

用户 2026-12-06 的原话：「使得这套可以自动循环实现自动登记」「自动读取自动执行」。
所以这里钉的是三件事：
1) 报告末尾的 ```enroll 块能被读出来（复核者只写字，不用手工敲 plan.py add）；
2) 同一问题跨天只登记一次（去重靠稳定 key，不靠标题）；
3) FAIL 与人工项立刻进队列（等派工器派活），WARN 首见只在池里挂着。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rv = _load("ops_review_enroll_under_test", "ops/review.py")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(root), check=True, capture_output=True, text=True)


def _bare_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "user.email", "test@example.com")
    (tmp_path / "ops").mkdir(exist_ok=True)
    (tmp_path / "reports" / "reviews").mkdir(parents=True, exist_ok=True)
    (tmp_path / "reports").mkdir(exist_ok=True)
    # 空台账：plan.py 能读能写
    (tmp_path / "ops" / "backlog.json").write_text(
        json.dumps({"items": []}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (tmp_path / "ops" / "plan.py").write_text((ROOT / "ops" / "plan.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "ops" / "queue.py").write_text((ROOT / "ops" / "queue.py").read_text(encoding="utf-8"), encoding="utf-8")
    # queue.py 的 refill 会按路径加载同目录的 refill.py，一并复制
    (tmp_path / "ops" / "refill.py").write_text((ROOT / "ops" / "refill.py").read_text(encoding="utf-8"), encoding="utf-8")
    # queue.py 还会按同目录路径加载 timegate.py（时点闸唯一口径），少一份就 FileNotFoundError
    (tmp_path / "ops" / "timegate.py").write_text((ROOT / "ops" / "timegate.py").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "ops" / "queue.json").write_text(
        json.dumps({"seq": 0, "items": []}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (tmp_path / "seed.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _commit(hash_="abc1234", path="ops/x.py", adds=10, dels=2):
    return {"hash": hash_, "time": "10:00", "subject": "feat: X",
            "files": [{"path": path, "add": adds, "del": dels}],
            "adds": adds, "dels": dels}


def _ev(commits=None, dirty=None, decisions=1, day="2026-12-06"):
    return {"day": day, "commits": commits or [], "dirty": dirty or [],
            "decisions_today": decisions}


# --- 解析 -------------------------------------------------------------------

def test_parse_enroll_block():
    text = """报告正文

```enroll
claim_serial_clamp|钳制可派数|plan() 只返回 1 条 launch|t4_infra|1
another|第二件事|能验收|t2_alpha|2
```
"""
    items = rv.parse_enroll(text)
    assert len(items) == 2
    assert items[0]["key"] == "manual:claim_serial_clamp"
    assert items[0]["goal"] == "t4_infra" and items[0]["priority"] == 1
    assert items[1]["goal"] == "t2_alpha" and items[1]["priority"] == 2


def test_parse_enroll_ignores_bad_lines_and_missing_block():
    assert rv.parse_enroll("没有代码块") == []
    items = rv.parse_enroll("```enroll\nkey|标题\n# 注释\n\n|缺key|口径|\n```")
    assert items == []  # 少于三段 / 缺 key 的整行跳过


def test_parse_enroll_link_form():
    items = rv.parse_enroll("```enroll\n@b-030|已登记的问题|口径|t4_infra|1\n```")
    assert items[0]["link"] == "b-030"


# --- 自动规则带稳定 key ------------------------------------------------------

def test_findings_detail_uses_stable_keys():
    detail = rv.findings_detail(_ev([_commit(path="strategy/engine.py")]))
    assert detail[0]["key"] == "redline:abc1234"
    assert detail[0]["level"] == "FAIL"
    assert detail[0]["accept"], "没有验收口径的任务不许进池"


def test_warn_detail_has_fixed_key_across_days():
    d1 = rv.findings_detail(_ev([_commit()], dirty=["a.py"], day="2026-12-06"))
    d2 = rv.findings_detail(_ev([_commit()], dirty=["b.py"], day="2026-12-07"))
    assert [i["key"] for i in d1] == ["dirty"]
    assert [i["key"] for i in d2] == ["dirty"], "同一天多脏文件名变化，key 不能跟着变"


# --- 登记去重与入队 ---------------------------------------------------------

def test_enroll_registers_fail_and_pushes_to_queue(tmp_path):
    root = _bare_repo(tmp_path)
    res = rv.enroll(root, "2026-12-06", push_queue=True)
    # 只有一条 init 提交：规模没越线，能自动发现的只有 WARN（首见只观察）
    assert res["added"] == [] and res["queued"] == []
    assert res["skipped"], "首见的 WARN 应该被记下并跳过"

    # 换成手工登记（FAIL 级），立刻要进队列
    (root / "reports" / "reviews" / "review_2026-12-06.md").write_text(
        "判定 FAIL\n\n```enroll\nclamp|钳制可派数|plan() 只返回 1 条|t4_infra|1\n```\n",
        encoding="utf-8",
    )
    res = rv.enroll(root, "2026-12-06")
    assert len(res["added"]) == 1
    assert res["queued"], "FAIL/人工项必须直接进队列"
    q = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8"))
    assert any(i["title"] == "钳制可派数" for i in q["items"])


def test_enroll_is_idempotent_on_same_day(tmp_path):
    root = _bare_repo(tmp_path)
    (root / "reports" / "reviews" / "review_2026-12-06.md").write_text(
        "```enroll\nk1|一次就好|能验收|t4_infra|1\n```\n", encoding="utf-8"
    )
    r1 = rv.enroll(root, "2026-12-06")
    r2 = rv.enroll(root, "2026-12-06")
    assert len(r1["added"]) == 1
    assert r2["added"] == [] and any("已登记" in why for _, why in r2["skipped"])
    bl = json.loads((root / "ops" / "backlog.json").read_text(encoding="utf-8"))
    assert sum(1 for i in bl["items"] if i["title"] == "一次就好") == 1


def test_enroll_links_existing_done_item(tmp_path):
    root = _bare_repo(tmp_path)
    (root / "ops" / "backlog.json").write_text(
        json.dumps({"items": [{"id": "b-030", "title": "老问题", "goal": "t4_infra",
                              "priority": 1, "files": [], "accept": ["x"],
                              "status": "done", "note": ""}], }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (root / "reports" / "reviews" / "review_2026-12-06.md").write_text(
        "```enroll\n@b-030|同一个问题|能验收|t4_infra|1\n```\n", encoding="utf-8"
    )
    res = rv.enroll(root, "2026-12-06")
    assert res["added"] == []
    assert any("已完成" in why for _, why in res["skipped"])


def test_enroll_keeps_warn_in_pool_until_repeat(tmp_path):
    root = _bare_repo(tmp_path)
    dirty = root / "scratch.py"
    dirty.write_text("y = 2\n", encoding="utf-8")  # 弄脏工作区
    r1 = rv.enroll(root, "2026-12-06")
    assert all(i["key"] != "dirty" for i in r1["added"]), "WARN 首见不该占工位"
    r2 = rv.enroll(root, "2026-12-07")
    # 第二天仍脏 → 连续两天，进池；但 WARN 不进队列
    assert any(i["key"] == "dirty" for i in r2["added"])
    assert not any("dirty" in qid for _, qid in r2["queued"])


def test_enroll_dry_run_writes_nothing(tmp_path):
    root = _bare_repo(tmp_path)
    (root / "reports" / "reviews" / "review_2026-12-06.md").write_text(
        "```enroll\nk|标题|能验收|t4_infra|1\n```\n", encoding="utf-8"
    )
    res = rv.enroll(root, "2026-12-06", dry_run=True)
    assert len(res["added"]) == 1
    bl = json.loads((root / "ops" / "backlog.json").read_text(encoding="utf-8"))
    assert bl["items"] == []


def test_enroll_writes_queued_as_back_to_backlog(tmp_path):
    """q-675：推队列后台账必须变 queued 并绑定 queued_as，否则 refill 会把它记成 done。"""
    root = _bare_repo(tmp_path)
    (root / "reports" / "reviews" / "review_2026-12-06.md").write_text(
        "判定 FAIL\n\n```enroll\nwb|回写台账|台账状态=queued 且队列条目带 refill_key|t4_infra|1\n```\n",
        encoding="utf-8",
    )
    res = rv.enroll(root, "2026-12-06")
    assert len(res["queued"]) == 1
    bid, qid = res["queued"][0]

    bl = json.loads((root / "ops" / "backlog.json").read_text(encoding="utf-8"))
    item = next(i for i in bl["items"] if i["id"] == bid)
    assert item["status"] == "queued", "推完队列台账还停在 open，refill 会把它收口成 done"
    assert item["queued_as"] == qid
    assert item.get("queued_at")

    q = json.loads((root / "ops" / "queue.json").read_text(encoding="utf-8"))
    qitem = next(i for i in q["items"] if i["id"] == qid)
    assert qitem["refill_key"] == f"backlog:{bid}", "绑定要靠 refill_key，不靠会变的标题"
