"""tests/test_orphan_owner_triage.py — q-716 orphan 原主归因（scripts/orphan_owner_triage.py）。

钉住五件事：
1. 任务号/车道标签提取：`feat(q-714):`、裸 `q-604 ...`、`（q-130）` 三种写法都认；
   git author 全机同名，所以归属只能靠 subject；
2. 改动性质判定：仅 BOM / 仅空白 / 仅时间戳 都不算内容改动，不能建议"提交"；
3. 归属优先级：新增行点名任务号 > 新增 import 的模块原主 > 文件最近提交任务 > 无主；
4. 已知生成物（data_manifest / slot_policy.limited / forward_continuity）走写死口径，
   不被误判成"人写的代码"；
5. 全部只读：triage 跑完工作区文件内容与状态不变，报告只是建议。
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ot = _load("orphan_owner_triage", "scripts/orphan_owner_triage.py")


# --- 纯函数 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "subject,expected",
    [
        ("feat(q-714): 运行态账本分层", ["q-714"]),
        ("q-604 夹具补留档报告与 --report 出口", ["q-604"]),
        ("feat(scripts): forward 台账逐日连续性核验（q-130）", ["q-130"]),
        ("refactor(ops): 子进程统一走无窗助手 proc.py（m-main-R4）", []),
        ("", []),
    ],
)
def test_extract_qids(subject, expected):
    assert ot.extract_qids(subject) == expected


@pytest.mark.parametrize(
    "commit,expected",
    [
        ({"qid": "q-460", "actor": "m-main-R4"}, "q-460"),
        ({"qid": "", "actor": "m-main-R4"}, "m-main-R4"),
        ({"qid": "", "actor": ""}, "无主"),
        (None, "无主"),
    ],
)
def test_owner_of(commit, expected):
    assert ot.owner_of(commit) == expected


@pytest.mark.parametrize(
    "owner,expected",
    [
        ("无主", "无主"),
        ("无主（ops/data_guard.py scan 生成）", "无主"),
        ("q-714", "q-714"),
    ],
)
def test_group_key_collapses_unowned(owner, expected):
    assert ot.group_key(owner) == expected


@pytest.mark.parametrize(
    "removed,added,expected",
    [
        ([], [], "none"),
        (["\ufeffx = 1"], ["x = 1"], "bom_only"),
        (["x = 1  "], ["x = 1"], "whitespace_only"),
        (["生成：2026-12-07T00:03:44+08:00"], ["生成：2026-12-07T22:30:08+08:00"],
         "timestamp_only"),
        (["x = 1"], ["x = 2"], "content"),
        (["x = 1"], ["x = 1", "y = 2"], "content"),
    ],
)
def test_diff_kind(removed, added, expected):
    assert ot.diff_kind(removed, added) == expected


# --- 端到端：临时 git 仓库 ------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _commit(repo: Path, msg: str, paths: list[str]) -> None:
    _git(repo, "add", "--", *paths)
    _git(repo, "commit", "-m", msg, "--", *paths)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git 不可用")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Loading")
    (repo / "ops").mkdir()
    (repo / "scripts").mkdir()

    # 1) BOM 噪声：原文件带 BOM，工作区被抹掉
    target = repo / "ops" / "bom_noise.py"
    target.write_text("\ufeffx = 1\n", encoding="utf-8")
    _commit(repo, "feat(q-378): bom noise", ["ops/bom_noise.py"])
    target.write_text("x = 1\n", encoding="utf-8")

    # 2) 内容改动，新增行点名 q-604
    content = repo / "scripts" / "real_work.py"
    content.write_text("x = 1\n", encoding="utf-8")
    _commit(repo, "feat(q-500): real work", ["scripts/real_work.py"])
    content.write_text("x = 1\n# q-604 三件套漏判\n", encoding="utf-8")

    # 3) 改动随 ops/proc.py 引入（无任务号，只有车道标签）
    proc_helper = repo / "ops" / "proc.py"
    proc_helper.write_text("def run(*a, **k):\n    return None\n", encoding="utf-8")
    _commit(repo, "refactor(ops): 无窗助手（m-main-R4）", ["ops/proc.py"])
    importer = repo / "ops" / "importer.py"
    importer.write_text("def f():\n    pass\n", encoding="utf-8")
    _commit(repo, "feat(q-532): importer", ["ops/importer.py"])
    importer.write_text("import proc as P\n\ndef f():\n    pass\n", encoding="utf-8")

    # 4) 已跟踪文件被删
    gone = repo / "ops" / "gone.log"
    gone.write_text("v1\n", encoding="utf-8")
    _commit(repo, "chore(q-900): keep gone.log", ["ops/gone.log"])
    gone.unlink()

    # 5) 未跟踪生成物：ops/gen.js 由 ops/gen.py 写
    (repo / "ops" / "gen.py").write_text(
        "OUT = 'ops/gen.json'\n", encoding="utf-8")
    _commit(repo, "feat(q-693): generator", ["ops/gen.py"])
    (repo / "ops" / "gen.json").write_text('{"v": 1}\n', encoding="utf-8")
    # 6) 已知生成物 ops/data_manifest.json 也真实存在（未跟踪）
    (repo / "ops" / "data_manifest.json").write_text('{"schema": "data-manifest/v1"}\n',
                                                     encoding="utf-8")

    snapshot = {
        "generated_at": "2026-12-08T01:04:25",
        "head": "abc1234",
        "items": [
            {"path": "ops/bom_noise.py", "status": "M", "categ": "orphan"},
            {"path": "scripts/real_work.py", "status": "M", "categ": "orphan"},
            {"path": "ops/importer.py", "status": "M", "categ": "orphan"},
            {"path": "ops/gone.log", "status": "D", "categ": "orphan"},
            {"path": "ops/gen.json", "status": "??", "categ": "orphan"},
            {"path": "ops/data_manifest.json", "status": "??", "categ": "orphan"},
        ],
    }
    (tmp_path / "snapshot.json").write_text(
        json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    return repo


def test_triage_attributes_and_suggests(repo: Path, tmp_path: Path):
    report = ot.triage(repo, tmp_path / "snapshot.json")
    by_path = {it["path"]: it for it in report["items"]}

    assert by_path["ops/bom_noise.py"]["owner"] == "q-378"
    assert by_path["ops/bom_noise.py"]["diff_kind"] == "bom_only"
    assert by_path["ops/bom_noise.py"]["suggestion"].startswith("还原")

    assert by_path["scripts/real_work.py"]["owner"] == "q-604"
    assert by_path["scripts/real_work.py"]["diff_kind"] == "content"
    assert by_path["scripts/real_work.py"]["suggestion"].startswith("提交")

    # 新增 import proc → 归到 proc.py 的提交者，而不是 importer 自己的 q-532
    assert by_path["ops/importer.py"]["owner"] == "m-main-R4"
    assert "ops/proc.py" in by_path["ops/importer.py"]["basis"]

    assert by_path["ops/gone.log"]["suggestion"].startswith("提交删除")

    # 未跟踪产物：有引用它的生成脚本 → 沿用脚本的最近提交任务
    assert by_path["ops/gen.json"]["owner"] == "q-693"

    # data_manifest 走写死口径：不入扫描的"生成物"结论
    assert by_path["ops/data_manifest.json"]["suggestion"].startswith("提交")
    assert "§13.2" in by_path["ops/data_manifest.json"]["suggestion"]

    # 无主变体（data_manifest 的"无主（... 生成）"）合并进同一个"无主"组
    assert report["groups"]["无主"] == 1
    assert sum(report["groups"].values()) == report["total"] == 6


def test_triage_is_read_only(repo: Path, tmp_path: Path):
    before = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo),
                            capture_output=True, text=True).stdout
    contents = {p: (repo / p).read_text(encoding="utf-8")
                for p in ["ops/bom_noise.py", "scripts/real_work.py"]}
    ot.triage(repo, tmp_path / "snapshot.json")
    after = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo),
                           capture_output=True, text=True).stdout
    assert before == after
    for p, text in contents.items():
        assert (repo / p).read_text(encoding="utf-8") == text


def test_render_md_has_each_item_once(repo: Path, tmp_path: Path):
    report = ot.triage(repo, tmp_path / "snapshot.json")
    md = ot.render_md(report)
    assert "## 按最近提交者分组" in md
    assert "本报告只读" in md
    for it in report["items"]:
        assert md.count(f"`{it['path']}`") >= 1
    # 分组表里"无主"只出现一行（data_manifest 的"无主（...）"已并进来）
    assert md.count("| 无主 | 1 |") == 1
