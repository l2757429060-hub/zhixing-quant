"""tests/test_strategy_lab.py — 策略副本的隔离与可复现

三条必须成立的边界：
1. import 改写正确（副本能脱离生产包独立跑）；
2. 生产 strategy/ 被动过、或副本被手改，verify 必须报出来；
3. 生产代码不许 import strategy_lab（否则实验会悄悄生效）。
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_strategy_lab_under_test", ROOT / "ops" / "strategy_lab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lab = _load()


def test_rewrite_imports_handles_from_and_import():
    assert lab.rewrite_imports("from strategy.base_strategy import BaseStrategy\n", "v1") == \
        "from strategy_lab.v1.base_strategy import BaseStrategy\n"
    assert lab.rewrite_imports("import strategy.consensus as c\n", "e01") == \
        "import strategy_lab.e01.consensus as c\n"
    # 不碰生产包名以外的词
    assert lab.rewrite_imports("from strategyx import y\n", "v1") == "from strategyx import y\n"


@pytest.fixture()
def fake_repo(tmp_path):
    src = tmp_path / "strategy"
    src.mkdir()
    (src / "base.py").write_text("from strategy.other import Thing\n", encoding="utf-8")
    (src / "other.py").write_text("Thing = 1\n", encoding="utf-8")
    return tmp_path


def test_snapshot_rewrites_and_verify_clean(fake_repo):
    target = lab.snapshot("v1", root=fake_repo)
    assert "from strategy_lab.v1.other import Thing" in (target / "base.py").read_text(encoding="utf-8")
    manifest = json.loads((target / "SNAPSHOT.json").read_text(encoding="utf-8"))
    assert manifest["files"]["base.py"]["sha256"]
    assert lab.verify("v1", root=fake_repo) == []


def test_verify_catches_source_drift_and_hand_edit(fake_repo):
    lab.snapshot("v1", root=fake_repo)
    (fake_repo / "strategy" / "other.py").write_text("Thing = 2\n", encoding="utf-8")
    problems = lab.verify("v1", root=fake_repo)
    assert any("内容漂移" in p for p in problems)

    lab.snapshot("v1", root=fake_repo, force=True)
    (fake_repo / "strategy_lab" / "v1" / "base.py").write_text("# hand edit\n", encoding="utf-8")
    assert any("副本被手改" in p for p in lab.verify("v1", root=fake_repo))


def test_fork_is_independent_copy(fake_repo):
    lab.snapshot("v1", root=fake_repo)
    target = lab.fork("e01_test", root=fake_repo)
    meta = json.loads((target / "META.json").read_text(encoding="utf-8"))
    assert meta["base"] == "v1"
    assert "strategy_lab.e01_test.other" in (target / "base.py").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        lab.fork("e01_test", root=fake_repo)


def test_fork_rewrites_dir_default_and_writes_generated_manifest(fake_repo):
    """fork 要把「不带点的目录默认值」也换成实验名，并登记拷贝清单。

    2026-12-07 实测：只换带点那处，e01 的 registry 会留着
    `strategy_dir="strategy_lab.v1"`，调默认参数时悄悄加载基线模块。
    """
    (fake_repo / "strategy" / "registry.py").write_text(
        'def load(self, strategy_dir="strategy"):\n    return strategy_dir\n', encoding="utf-8")
    lab.snapshot("v1", root=fake_repo, force=True)
    target = lab.fork("e02_test", root=fake_repo)
    assert 'strategy_dir="strategy_lab.e02_test"' in (target / "registry.py").read_text(encoding="utf-8")
    manifest = json.loads((target / lab.GENERATED_NAME).read_text(encoding="utf-8"))
    assert set(manifest["files"]) == {"base.py", "other.py", "registry.py"}
    assert lab.verify_generated("e02_test", root=fake_repo) == []


def test_verify_generated_catches_hand_edit(fake_repo):
    lab.snapshot("v1", root=fake_repo)
    target = lab.fork("e03_test", root=fake_repo)
    (target / "other.py").write_text("Thing = 2\n", encoding="utf-8")
    problems = lab.verify_generated("e03_test", root=fake_repo)
    assert any("副本被手改：other.py" in p for p in problems)


def test_fork_rebuilds_skeleton_only_dir_without_dirtying_manifest(fake_repo):
    """副本不入库 → 新 clone 里只剩 META/GENERATED；重跑 new 要能原位重建且不改清单。"""
    lab.snapshot("v1", root=fake_repo)
    target = lab.fork("e04_test", root=fake_repo)
    manifest_before = (target / lab.GENERATED_NAME).read_text(encoding="utf-8")
    for p in target.glob("*.py"):
        p.unlink()
    assert lab.fork("e04_test", root=fake_repo) == target
    assert lab.verify_generated("e04_test", root=fake_repo) == []
    assert (target / lab.GENERATED_NAME).read_text(encoding="utf-8") == manifest_before


def test_fork_rebuilds_skeleton_that_keeps_experiment_owned_files(fake_repo):
    """新 clone 的空壳里还有实验自有文件（含被改过的 registry）→ 仍应允许原位重建。

    2026-12-07 实测：e01 的 ema_score.py / eval_ema.py / strategy_registry.py 是入库的，
    旧判定「目录里一个 .py 都没有」会把新 clone 误判成「实验在用」，空壳永远重建不出来。
    """
    lab.snapshot("v1", root=fake_repo)
    target = lab.fork("e05_test", root=fake_repo)
    (target / "exp_only.py").write_text("X = 1\n", encoding="utf-8")
    registered = json.loads((target / lab.GENERATED_NAME).read_text(encoding="utf-8"))["files"]
    for p in target.glob("*.py"):
        if p.name in registered:
            p.unlink()
    assert lab.fork("e05_test", root=fake_repo) == target
    assert (target / "exp_only.py").exists()
    assert (target / "base.py").exists()          # 基线拷贝被重建回来
    assert lab.verify_generated("e05_test", root=fake_repo) == []

    # 保留了登记过的拷贝 = 实验在用，不许覆盖
    with pytest.raises(FileExistsError):
        lab.fork("e05_test", root=fake_repo)



def test_shipped_e01_manifest_matches_disk():
    """仓库里 e01 副本的 GENERATED.json 必须和磁盘逐字节对得上（防手改/防漏更新）。"""
    if not (ROOT / "strategy_lab" / "e01_score_ema" / lab.GENERATED_NAME).exists():
        pytest.skip("e01 GENERATED.json 未生成")
    assert lab.verify_generated("e01_score_ema") == []


# ---------------------------------------------------------------- 空壳重建自检（q-554）
#
# 副本里的基线拷贝按设计不入库，新 clone 下来只剩 META/GENERATED/实验自有文件。
# 「重建出来的还是不是同一份副本」只能靠一条命令证明：
#   rebuild-check 在临时目录造新 clone 的形态 → fork 重建 → 核对每份哈希 + 清单未被重写。
# 真实 strategy_lab/e01_score_ema 只读，演练永远在 tmpdir 里做。


def _clone_shaped_repo(tmp_path, exp="e01_probe"):
    """造「新 clone」形态：基线在、实验目录只剩 META/清单/实验自有文件。"""
    src = tmp_path / "strategy"
    src.mkdir()
    (src / "base.py").write_text("from strategy.other import Thing\n", encoding="utf-8")
    (src / "other.py").write_text("Thing = 1\n", encoding="utf-8")
    (src / "registry.py").write_text('def load(s="strategy"):\n    return s\n', encoding="utf-8")
    lab.snapshot("v1", root=tmp_path)
    target = lab.fork(exp, root=tmp_path)
    (target / "exp_only.py").write_text("X = 1\n", encoding="utf-8")
    registered = json.loads((target / lab.GENERATED_NAME).read_text(encoding="utf-8"))["files"]
    for p in target.glob("*.py"):
        if p.name in registered:
            p.unlink()
    return target


def _tree_digest(path: Path) -> dict[str, str]:
    import hashlib
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.iterdir()) if p.is_file()}


def test_rebuild_check_passes_on_clone_shaped_skeleton_and_leaves_it_untouched(tmp_path):
    target = _clone_shaped_repo(tmp_path)
    before = _tree_digest(target)
    assert lab.rebuild_check("e01_probe", root=tmp_path) == []
    assert _tree_digest(target) == before          # 演练只在 tmpdir，不写真实目录


def test_rebuild_check_flags_hand_edited_copy(tmp_path):
    target = _clone_shaped_repo(tmp_path)
    lab.fork("e01_probe", root=tmp_path)           # 先把基线拷贝重建回来
    (target / "other.py").write_text("Thing = 99\n", encoding="utf-8")
    problems = lab.rebuild_check("e01_probe", root=tmp_path)
    assert any("副本被手改：other.py" in p for p in problems), problems


def test_rebuild_check_flags_missing_manifest_entry(tmp_path):
    target = _clone_shaped_repo(tmp_path)
    manifest = json.loads((target / lab.GENERATED_NAME).read_text(encoding="utf-8"))
    del manifest["files"]["other.py"]              # 清单缺一条
    (target / lab.GENERATED_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    problems = lab.rebuild_check("e01_probe", root=tmp_path)
    assert any("清单漏登记：other.py" in p for p in problems), problems


def test_rebuild_check_cli_is_two_state(tmp_path):
    """rc=0 通过 / rc=1 任一不一致并列出差异文件名（一条命令口径）。"""
    import sys

    target = _clone_shaped_repo(tmp_path)
    script = str(ROOT / "ops" / "strategy_lab.py")

    def run():
        return subprocess.run(
            [sys.executable, script, "rebuild-check", "--exp", "e01_probe", "--root", str(tmp_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)

    ok = run()
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "OK e01_probe" in ok.stdout

    (target / "exp_only.py").write_text("X = 2\n", encoding="utf-8")  # 实验自有文件不进清单
    assert run().returncode == 0

    lab.fork("e01_probe", root=tmp_path)
    (target / "other.py").write_text("Thing = 3\n", encoding="utf-8")
    bad = run()
    assert bad.returncode == 1
    assert "other.py" in bad.stdout


def test_real_e01_rebuild_check_is_clean_and_readonly():
    """仓库里真实的 e01 副本必须能通过重建自检，且自检不改动它。"""
    exp = ROOT / "strategy_lab" / "e01_score_ema"
    if not (exp / lab.GENERATED_NAME).exists():
        pytest.skip("e01 GENERATED.json 未生成")
    before = _tree_digest(exp)
    assert lab.rebuild_check("e01_score_ema") == []
    assert _tree_digest(exp) == before


# ---------------------------------------------------------------- 红线3：生产/实验边界
#
# 口径（2026-12-07 q-541 定）：红线3 要防的是「实验被生产**悄悄加载生效**」，
# 所以要判红的是**生产可达**的文件，而不是某个目录名。扫描范围按仓库结构定（论证见
# reports/lab_import_boundary_2026.md §1）：
#   · 生产树：strategy/ pipeline/ core/ webui/ ai_selector/ backtest/ data_sources/ utils/
#     model/ orchestration/ sidechain/ simulation/ ml_factor/ factor_discovery/ swarm/
#     overnight/ qwen_tuning/ ops/，以及根目录 .py 入口（main.py 等）；
#   · 离线树：research/ scripts/ 只产报告/CSV，但**被生产 import 到的那些文件**仍算生产可达
#     （今天 production→research 有 1 条、→scripts 有 5 条，见报告 §2，所以必须算）；
#   · 未知顶层目录默认计入（fail-closed）：新加目录不会被漏掉，只有显式列进 OFFLINE_TREES 才豁免。

PRODUCTION_TREES = frozenset({
    "ops", "strategy", "pipeline", "core", "webui", "ai_selector", "backtest",
    "data_sources", "utils", "model", "orchestration", "sidechain", "simulation",
    "ml_factor", "factor_discovery", "swarm", "overnight", "qwen_tuning",
})

# 非生产：实验副本自身、单测、离线报告/资料/诊断、编辑器钩子
OFFLINE_TREES = frozenset({
    "strategy_lab", "tests", "research", "scripts", "docs", "reports",
    "knowledge_base", "diagnostics", ".cursor",
})

# 只产报告/CSV、不进每日跑批的树；允许复用 lab 的「分析函数」，但不得复用实验副本命名空间
LAB_REUSE_TREES = frozenset({"research", "scripts"})

# 允许被离线树复用的 lab 顶层分析模块（产报告用的函数库，不含策略实现）。
# 想加新模块：先确认它不是策略副本（strategy_lab.v1 / strategy_lab.<exp>），再补一行并说明。
LAB_ANALYSIS_MODULES = frozenset({
    "yearly_stability", "ic_halflife", "industry_neutral_ab",
    "industry_neutral_round2", "weight_scheme_ab", "tradability_filter_ab",
})

LAB_IMPORT_RE = re.compile(
    r"(?m)^\s*(?:from|import)\s+strategy_lab(?:\.|\s|$)"
    r"|\bimportlib\.import_module\(\s*['\"]strategy_lab"
    r"|\b__import__\(\s*['\"]strategy_lab"
)


def _top(rel: str) -> str:
    parts = Path(rel).parts
    return parts[0] if len(parts) > 1 else "<root>"


def _in_production_scope(rel: str) -> bool:
    """未知目录一律算生产（fail-closed）；只有显式离线树豁免。"""
    return _top(rel) not in OFFLINE_TREES


def _lab_hits(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if LAB_IMPORT_RE.search(ln)]


def scan_lab_imports(paths, read_text, production_only: bool = True) -> list[tuple[str, list[str]]]:
    offenders = []
    for rel in paths:
        if production_only and not _in_production_scope(rel):
            continue
        hits = _lab_hits(read_text(rel))
        if hits:
            offenders.append((rel, hits))
    return offenders


_FROM_RE = re.compile(r"(?m)^\s*from\s+([\w.]+)\s+import\s+([^\n#]+)")
_PLAIN_RE = re.compile(r"(?m)^\s*import\s+([\w.]+)")


def _imported_modules(text: str) -> list[str]:
    mods = [m.group(1) for m in _PLAIN_RE.finditer(text)]
    for m in _FROM_RE.finditer(text):
        base, names = m.group(1), m.group(2)
        mods.append(base)
        if base.split(".")[0] in LAB_REUSE_TREES:
            for raw in names.strip("() ").split(","):
                name = raw.split(" as ")[0].strip()
                if name and name != "*":
                    mods.append(f"{base}.{name}")
    return mods


def _module_index(paths) -> dict[str, str]:
    return {rel[:-3].replace("\\", "/").replace("/", "."): rel
            for rel in paths if rel.endswith(".py")}


def reachable_offline_files(paths, read_text, max_hops: int = 3) -> list[str]:
    """从生产文件出发，沿 import 走进 research/ scripts/ 的文件（最多 max_hops 跳）。

    `from strategy_lab` 只有在生产链路能摸到时才危险，所以这里要把「生产→research→scripts」
    这种两跳也跟到底，否则离线文件里藏一句 import 就等于没守。
    """
    idx = _module_index(paths)
    seen, queue = set(), [rel for rel in paths if _in_production_scope(rel)]
    hops = {rel: 0 for rel in queue}
    while queue:
        rel = queue.pop()
        if hops[rel] >= max_hops:
            continue
        for mod in _imported_modules(read_text(rel)):
            tgt = idx.get(mod)
            if tgt is None or tgt in seen or _top(tgt) not in LAB_REUSE_TREES:
                continue
            seen.add(tgt)
            hops[tgt] = hops[rel] + 1
            queue.append(tgt)
    return sorted(seen)


def _lab_target(line: str) -> str:
    """从一行 import 里取出 strategy_lab 之后的模块路径（可为空）。"""
    m = re.search(r"strategy_lab(?:\.(\w+(?:\.\w+)*))?", line)
    if not m:
        return ""
    if m.group(1):
        return m.group(1)
    m2 = re.match(r"\s*import\s+(\w+)", line[m.end():])
    return m2.group(1) if m2 else ""


def lab_reuse_problems(paths, read_text, max_hops: int = 3) -> list[str]:
    """离线树复用 lab 的两条隔离规则。

    ① 生产可达到的离线文件不许 import strategy_lab（被摸到就等于实验生效）；
    ② 离线脚本只许 import lab 的分析函数，不许 import 实验副本命名空间
       （strategy_lab.v1.* / strategy_lab.<exp>.*），否则脚本产物会带实验口径。
    """
    problems = []
    for rel in reachable_offline_files(paths, read_text, max_hops):
        hits = _lab_hits(read_text(rel))
        if hits:
            problems.append(f"{rel}: 生产可达且 import strategy_lab：{hits}")
    for rel in paths:
        if _top(rel) not in LAB_REUSE_TREES:
            continue
        for line in _lab_hits(read_text(rel)):
            target = _lab_target(line)
            head = target.split(".")[0]
            if head and head not in LAB_ANALYSIS_MODULES:
                problems.append(
                    f"{rel}: 离线树 import 了非分析模块 strategy_lab.{target}"
                    f"（实验副本命名空间不许被离线脚本引用）"
                )
    return problems


_TRACKED_CACHE: list[str] | None = None


def _tracked_py() -> list[str]:
    global _TRACKED_CACHE
    if _TRACKED_CACHE is None:
        out = subprocess.run(
            ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
        assert out.returncode == 0, out.stderr
        _TRACKED_CACHE = out.stdout.splitlines()
    return list(_TRACKED_CACHE)


def _read(rel: str) -> str:
    path = ROOT / rel
    if not path.exists():
        # 索引里有、工作区已删（换分支/并发 tick 删中间文件）时按空文件处理，
        # 否则一条无关的缺失文件会把红线3 的守卫打成 ERROR，而不是 PASS/FAIL。
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def test_production_never_imports_lab():
    """生产运行路径只做"导入"才算违规；ops/strategy_lab.py 只是生成工具，字符串里出现包名不算。"""
    offenders = scan_lab_imports(_tracked_py(), _read)
    assert offenders == [], f"生产运行路径 import 了实验包：{offenders}"


def test_offline_lab_reuse_stays_out_of_production():
    """research/ scripts/ 复用 lab 分析函数可以，但生产摸到它、或引用实验副本命名空间就不行。"""
    problems = lab_reuse_problems(_tracked_py(), _read)
    assert problems == [], problems


def test_scan_scope_is_fail_closed_and_documented():
    """扫描范围按仓库结构定：生产树必扫、未知目录默认扫、离线树才豁免。"""
    assert PRODUCTION_TREES.isdisjoint(OFFLINE_TREES)
    for rel in ("strategy/base_strategy.py", "pipeline/x.py", "core/x.py", "webui/x.py",
                "main.py", "ops/queue.py", "sidechain/x.py", "brand_new_pkg/x.py"):
        assert _in_production_scope(rel), rel
    for rel in ("research/vector_backtest.py", "scripts/x.py", "tests/x.py",
                "strategy_lab/v1/consensus.py", "reports/x.py"):
        assert not _in_production_scope(rel), rel


def test_guard_red_on_planted_import_in_strategy():
    """坏样本自测：strategy/ 里塞一条假 import 必须判红（不写真实 strategy/，用内存路径注入）。"""
    texts = {
        "strategy/probe_redline.py": "from strategy_lab.v1.base_strategy import BaseStrategy\n",
        "strategy/clean.py": "from strategy.base_strategy import BaseStrategy\n",
    }
    offenders = scan_lab_imports(list(texts), lambda rel: texts[rel])
    assert [rel for rel, _ in offenders] == ["strategy/probe_redline.py"], offenders


def test_guard_red_on_dynamic_import_and_root_entry():
    """importlib / __import__ 字符串式导入同样判红；根目录入口文件在生产范围内。"""
    texts = {
        "pipeline/probe_dyn.py": "import importlib\nimportlib.import_module('strategy_lab.weight_scheme_ab')\n",
        "main.py": "__import__('strategy_lab')\n",
        "brand_new_pkg/probe.py": "from strategy_lab import yearly_stability\n",
    }
    offenders = scan_lab_imports(list(texts), lambda rel: texts[rel])
    assert sorted(rel for rel, _ in offenders) == sorted(texts), offenders


def test_guard_green_on_prose_mention():
    """文档/注释里提到包名不算违规（ops/strategy_lab.py 本身就是这种）。"""
    texts = {"utils/probe_doc.py": '"""说明：strategy_lab 是实验副本，生产不许 import。"""\n'}
    assert scan_lab_imports(list(texts), lambda rel: texts[rel]) == []


def test_reachability_flags_offline_file_that_production_loads():
    """坏样本自测：research/ 里 import lab、且 sidechain import 了这个 research 模块 → 判红。"""
    texts = {
        "research/vector_backtest_probe.py": "from strategy_lab import yearly_stability as ys\n",
        "sidechain/probe.py": "from research.vector_backtest_probe import load_bars\n",
    }
    problems = lab_reuse_problems(list(texts), lambda rel: texts[rel])
    assert any("research/vector_backtest_probe.py" in p and "生产可达" in p for p in problems), problems

    # 同样的 research 文件，没人 import 它 → 不判红（离线复用成立）
    lonely = {"research/vector_backtest_probe.py": "from strategy_lab import yearly_stability as ys\n"}
    assert lab_reuse_problems(list(lonely), lambda rel: lonely[rel]) == []


def test_offline_reuse_of_experiment_copy_namespace_is_red():
    """离线脚本引用实验副本（strategy_lab.v1.*）必须判红，哪怕没人 import 它。"""
    texts = {"research/probe_ab.py": "from strategy_lab.v1.consensus import ConsensusScorer\n"}
    problems = lab_reuse_problems(list(texts), lambda rel: texts[rel])
    assert any("非分析模块 strategy_lab.v1.consensus" in p for p in problems), problems


def test_shipped_snapshot_matches_production():
    if not (ROOT / "strategy_lab" / "v1" / "SNAPSHOT.json").exists():
        pytest.skip("v1 快照未生成")
    assert lab.verify("v1") == []


def test_rewrite_dynamic_package_and_default_dir():
    """registry 里两处字符串也要改写，否则副本会 importlib 生产模块（b-027 实测）。"""
    text = (
        'def auto_register_from_directory(self, strategy_dir="strategy"):\n'
        '    pkg_name = f"strategy.{module_name}"\n'
    )
    out = lab.rewrite_imports(text, "v1")
    assert 'strategy_dir="strategy_lab.v1"' in out
    assert 'f"strategy_lab.v1.{module_name}"' in out
    assert 'f"strategy.{module_name}"' not in out


def test_lab_registry_loads_lab_modules_not_production():
    """副本的 registry 必须注册副本里的类；拉生产模块等于副本名存实亡。"""
    src = ROOT / "strategy_lab" / "v1" / "strategy_registry.py"
    if not src.exists():
        pytest.skip("v1 快照未生成")
    import importlib
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    registry_cls = importlib.import_module("strategy_lab.v1.strategy_registry").StrategyRegistry
    registry = registry_cls()
    registry.auto_register_from_directory()
    assert registry.strategies, "副本一个策略都没注册上"
    modules = {type(s).__module__ for s in registry.strategies.values()}
    assert modules and all(m.startswith("strategy_lab.v1.") for m in modules), modules


def test_parity_compare_detects_name_drift():
    """对账函数本身要有牙齿：名单差一只、分数差 1e-6 都必须判 FAIL。"""
    import importlib
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    parity = importlib.import_module("strategy_lab.parity")

    top = [{"code": "000001", "score": 0.8}, {"code": "000002", "score": 0.7}]
    base = {"periods": [{"date": "2026-01-30", "n_scored": 2, "top": top}]}
    assert parity.compare(base, base, top_n=30)["ok"] is True

    drifted = {"periods": [{"date": "2026-01-30", "n_scored": 2,
                           "top": [{"code": "000001", "score": 0.8},
                                   {"code": "000003", "score": 0.7}]}]}
    assert parity.compare(base, drifted, top_n=30)["ok"] is False

    nudged = {"periods": [{"date": "2026-01-30", "n_scored": 2,
                          "top": [{"code": "000001", "score": 0.8},
                                  {"code": "000002", "score": 0.700001}]}]}
    assert parity.compare(base, nudged, top_n=30)["ok"] is False
