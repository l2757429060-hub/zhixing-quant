"""因子池刷新影响面（q-366）：谁在读 ``reports/oos_ledger_2026_results.json``，刷新后按什么顺序重跑。

背景：q-357 定位到池子的产出者是 ``scripts/oos_validate.py``，缺口是「刷新会改变下游因子集合，
但没有任何清单说清谁会被影响」。本脚本只做一件事：**只读 grep 建依赖表**。

三条硬约束（对应队列验收口径）：

1. 只读：不写池子、不执行 ``oos_validate``、不改任何既有报告；唯一输出是本脚本自己生成的新报告。
2. 可追溯：每一行都带 ``文件:行号``，不是「某处引用」这种转述。
3. 可执行：刷新后按阶段给出重跑顺序，而不是一张平铺的文件列表。

扫描口径（三种命中，缺一不可）：

- ``pool_path``：字面量引用 ``oos_ledger_2026_results.json``（默认参数、常量、文档说明都算）；
- ``passed_filter``：按 ``verdict.passed`` / ``verdict["passed"]`` / ``verdict.get("passed")`` 过滤；
- ``passing_helper``：调用 ``passing_items(...)`` 这个同口径助手。

角色与阶段决定重跑顺序：产出者(0) → 自检/wrapper(1) → scripts 消费者(2) → research 报告(3)
→ 测试(4)；``.md`` 文档只登记、不算重跑项（它们引用的是数字，改的是复核不是执行）。

用法::

    .venv\\Scripts\\python.exe research\\factor_pool_dependents.py
    .venv\\Scripts\\python.exe research\\factor_pool_dependents.py --md-out reports\\factor_pool_dependents_2026.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POOL_REL = "reports/oos_ledger_2026_results.json"
POOL_JSON = PROJECT_ROOT / POOL_REL
SELF_REL = "research/factor_pool_dependents.py"  # 自己不算依赖：否则表里永远有一条「本脚本引用池子」
SELF_REPORT_REL = "reports/factor_pool_dependents_2026.md"  # 本脚本的产物同理：不排掉会自我放大命中数
SELF_TEST_REL = "tests/test_factor_pool_dependents.py"  # 用例里写着样例字符串，扫进来也是自我引用

# 只扫这些后缀；数据/缓存目录整棵跳过（.venv 里有上千个 site-packages 文件，不跳过会白扫几分钟）
TEXT_SUFFIXES = {".py", ".md", ".ps1", ".yml", ".yaml", ".toml", ".bat"}
SKIP_DIRS = {
    ".git", ".venv", ".venv-qwen", ".venv-torch", ".cache", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".idea", ".cursor", "node_modules",
    "data", "logs",
}
MAX_BYTES = 4 * 1024 * 1024  # decisions_log.md 这类大文件仍要扫；超大生成物直接跳过

# 注意：不能写成裸 "passed"，否则会把 data_sources/validator.py 里的
# tests.freshness.passed 这类无关命中全捞进来，依赖表立刻失真。
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pool_path", re.compile(r"oos_ledger_2026_results(?:\.json)?"),),
    ("passed_filter", re.compile(r"""verdict\s*\.\s*get\(\s*["']passed["']""")),
    ("passed_filter", re.compile(r"""verdict\s*\.\s*passed\b""")),
    ("passed_filter", re.compile(r"""verdict\s*\[\s*["']passed["']\s*\]""")),
    # 常见写法 ``(data.get("verdict") or {}).get("passed")``：必须真的是取值链，
    # 不能是构造夹具的 dict 字面量 ``{"verdict": {"passed": True}}``——后者不读池子。
    ("passed_filter", re.compile(r"""\.get\(\s*["']verdict["']\s*\)[^;]{0,40}\.get\(\s*["']passed["']""")),
    ("passed_filter", re.compile(r"""\[\s*["']verdict["']\s*\]\s*\[\s*["']passed["']\s*\]""")),
    ("passing_helper", re.compile(r"passing_items\s*\(")),
)

ROLE_STAGE = {
    "producer": 0,
    "wrapper": 1,
    "preflight": 1,
    "script": 2,
    "research": 3,
    "lab": 3,
    "test": 4,
    "doc": 5,
    "other": 6,
}
ROLE_LABEL = {
    "producer": "产出者",
    "wrapper": "刷新包装",
    "preflight": "盘前自检",
    "script": "scripts 消费者",
    "research": "research 报告",
    "lab": "strategy_lab 实验",
    "test": "测试",
    "doc": "文档/报告",
    "other": "其他",
}
RERUN_ROLES = {"producer", "wrapper", "preflight", "script", "research", "lab", "test"}
KIND_LABEL = {
    "pool_path": "引用池路径",
    "passed_filter": "过滤 verdict.passed",
    "passing_helper": "调 passing_items",
}


@dataclass(frozen=True)
class Hit:
    path: str   # 仓库相对路径，posix 分隔
    lineno: int
    kind: str


@dataclass(frozen=True)
class FileRow:
    path: str
    role: str
    hits: tuple[Hit, ...]

    @property
    def stage(self) -> int:
        return ROLE_STAGE.get(self.role, ROLE_STAGE["other"])

    @property
    def needs_rerun(self) -> bool:
        return self.role in RERUN_ROLES

    @property
    def line_numbers(self) -> list[int]:
        return sorted({h.lineno for h in self.hits})

    @property
    def kinds(self) -> list[str]:
        return sorted({h.kind for h in self.hits})


def classify(rel_path: str) -> str:
    """按路径判角色。路径是唯一依据，不看内容，保证同一样本可复现。"""
    p = rel_path.replace("\\", "/")
    if p == "scripts/oos_validate.py":
        return "producer"
    if p == "scripts/factor_pool_refresh.py":
        return "wrapper"
    if p == "scripts/forward_preflight.py":
        return "preflight"
    if p.startswith("tests/"):
        return "test"
    if p.startswith("strategy_lab/"):
        return "lab"
    if p.startswith("research/"):
        return "research"
    if p.startswith("scripts/"):
        return "script"
    if p.endswith(".md"):
        return "doc"
    return "other"


def scan_text(text: str) -> list[tuple[int, str]]:
    """逐行找命中，返回 (行号, 命中类型)。同一行多种命中各记一条，便于说明它为什么是依赖。"""
    out: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for kind, pattern in _PATTERNS:
            if pattern.search(line):
                out.append((lineno, kind))
    return out


def iter_files(root: Path, suffixes: Iterable[str] = TEXT_SUFFIXES) -> Iterable[Path]:
    """遍历仓库文本文件，整棵跳过缓存/数据目录（os.walk 剪枝，不用 rglob 硬走）。"""
    suffixes = set(suffixes)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in suffixes:
                continue
            try:
                if path.stat().st_size > MAX_BYTES:
                    continue
            except OSError:
                continue
            yield path


def collect(root: Path = PROJECT_ROOT) -> list[FileRow]:
    rows: list[FileRow] = []
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        if rel in (SELF_REL, SELF_REPORT_REL, SELF_TEST_REL):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found = scan_text(text)
        if not found:
            continue
        rows.append(FileRow(rel, classify(rel), tuple(Hit(rel, ln, k) for ln, k in found)))
    rows.sort(key=lambda r: (r.stage, r.path))
    return rows


def rerun_plan(rows: Sequence[FileRow]) -> list[FileRow]:
    """刷新后要执行的文件，按 阶段→路径 排序；doc 角色不进重跑清单。"""
    return [r for r in sorted(rows, key=lambda r: (r.stage, r.path)) if r.needs_rerun]


def pool_status(json_path: Path = POOL_JSON) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    results = data.get("results") or []
    passed = [r for r in results if (r.get("verdict") or {}).get("passed") is True]
    return {
        "run_at": meta.get("run_at"),
        "oos_window": meta.get("oos_window"),
        "universe": meta.get("universe_n"),
        "n_results": len(results),
        "n_passed": len(passed),
        "passed": passed,
        "mtime": datetime.fromtimestamp(json_path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
    }


def factor_citations(names: Sequence[str], rows: Sequence[FileRow],
                     root: Path = PROJECT_ROOT) -> dict[str, list[str]]:
    """逐因子字面引用（只数文件，不数行）。没有就返回空列表，不编造「被 x 引用」。"""
    hits: dict[str, list[str]] = {name: [] for name in names}
    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        if rel in (POOL_REL, SELF_REL, SELF_REPORT_REL, SELF_TEST_REL):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name in names:
            if name and name in text:
                hits[name].append(rel)
    return {k: sorted(v) for k, v in hits.items()}


def _stage_heading(stage: int) -> str:
    return {
        0: "阶段 0｜刷新池子（唯一写盘动作，本任务不执行）",
        1: "阶段 1｜刷新后先自检（新鲜度/默认输出仍指向池子）",
        2: "阶段 2｜scripts 消费者重跑（组合、换手、alpha 口径报告）",
        3: "阶段 3｜research 报告重跑（引用「8 个通过因子」的那批）",
        4: "阶段 4｜测试复跑（依赖真实池子的用例）",
    }.get(stage, f"阶段 {stage}")


def command_for(rel: str, role: str) -> str:
    p = rel.replace("/", chr(92))
    if role == "test":
        return f".venv\\Scripts\\python.exe -m pytest {p}"
    return f".venv\\Scripts\\python.exe {p}"


def report_outputs(rel: str, root: Path = PROJECT_ROOT) -> list[str]:
    """按文件名前缀猜这个脚本写出的报告（只查 reports/ 目录，不打开文件）。"""
    if rel.startswith("tests/"):
        return []
    stem = Path(rel).stem
    found = []
    reports = root / "reports"
    if reports.is_dir():
        for path in sorted(reports.glob(f"{stem}*")):
            if path.suffix.lower() in {".md", ".json"} and path.is_file():
                found.append(path.relative_to(root).as_posix())
    return found


def render_report(rows: Sequence[FileRow], status: dict, citations: dict[str, list[str]],
                  generated_at: str | None = None) -> str:
    generated_at = generated_at or datetime.now().astimezone().isoformat(timespec="seconds")
    plan = rerun_plan(rows)
    doc_rows = [r for r in rows if not r.needs_rerun]
    n_hits = sum(len(r.hits) for r in rows)
    by_role: dict[str, list[FileRow]] = {}
    for r in rows:
        by_role.setdefault(r.role, []).append(r)

    lines: list[str] = [
        "# 因子池刷新影响面：8 个 passed 因子被谁引用、刷新后按什么顺序重跑（2026）",
        "",
        "> 自动生成，勿手改。重跑：`.venv\\Scripts\\python.exe research\\factor_pool_dependents.py "
        "--md-out reports/factor_pool_dependents_2026.md`",
        f"> 生成时间：{generated_at}",
        "> 只读：本脚本不写池子、不执行 `scripts/oos_validate.py`、不改任何既有报告；"
        "本文件是它唯一新增的产物。",
        "",
        "## 一句话",
        "",
        f"- 池子 `{POOL_REL}` 现有 **{status['n_passed']}/{status['n_results']}** 个因子通过，"
        f"`run_at={status['run_at']}`，OOS 窗口 {status['oos_window']}。",
        f"- 全仓 **{len(rows)}** 个文件、**{n_hits}** 处引用；其中刷新后**要动**的 {len(plan)} 个，"
        f"只需复核数字的文档 {len(doc_rows)} 个。",
        "- 顺序不是按文件名排的：先刷池（阶段 0），再自检（阶段 1），再消费者（阶段 2），"
        "再 research 报告（阶段 3），最后测试（阶段 4）——反过来的话，报告会对着旧池子写数字。",
        f"- 最小重跑集 = 阶段 0~2（{sum(1 for r in plan if r.stage <= 2)} 个文件）："
        "它们直接决定 `oos_portfolio` / 成本 / 换手这几条主口径；阶段 3 的 research 报告可分批，"
        "「产物报告」列标出各自会变旧的 md。",
        "- 代码侧一律取全量集合：消费者都是「所有 verdict.passed」，没有硬编码名单；"
        "文档里出现具体因子名的见 §5。",
        "",
        "## 1. 池子快照（只读）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 池子文件 | `{POOL_REL}` |",
        f"| 生成时间 `meta.run_at` | `{status['run_at']}` |",
        f"| 文件 mtime | `{status['mtime']}` |",
        f"| 因子数 | 通过 {status['n_passed']} / 提交 {status['n_results']} |",
        f"| OOS 窗口 | {status['oos_window']} |",
        f"| 股票池规模 | {status['universe']} |",
        "",
        "## 2. 当前 8 个 passed 因子",
        "",
        "| # | id | name |",
        "|---|---|---|",
    ]
    for i, item in enumerate(status["passed"], 1):
        lines.append(f"| {i} | `{item.get('id')}` | `{item.get('name')}` |")

    lines += [
        "",
        "## 3. 引用面（按角色）",
        "",
        "| 角色 | 阶段 | 文件数 | 命中数 | 刷新后 |",
        "|---|---|---|---|---|",
    ]
    for role in sorted(by_role, key=lambda r: ROLE_STAGE[r]):
        group = by_role[role]
        lines.append(
            f"| {ROLE_LABEL[role]}（`{role}`） | {ROLE_STAGE[role]} | {len(group)} | "
            f"{sum(len(g.hits) for g in group)} | {'重跑' if role in RERUN_ROLES else '只复核'} |"
        )

    lines += [
        "",
        "## 4. 明细（`文件:行号`，可追溯）",
        "",
        "| 文件 | 行号 | 命中 | 角色 | 阶段 |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        kinds = "、".join(KIND_LABEL[k] for k in r.kinds)
        lines.append(f"| `{r.path}` | {', '.join(str(n) for n in r.line_numbers)} | {kinds} | "
                     f"{ROLE_LABEL[r.role]} | {r.stage} |")

    lines += [
        "",
        "## 5. 逐因子字面引用",
        "",
    ]
    if any(citations.values()):
        lines += ["| 因子 | 引用文件 |", "|---|---|"]
        for name in [i.get("name") for i in status["passed"]]:
            refs = citations.get(name) or []
            lines.append(f"| `{name}` | {', '.join(f'`{x}`' for x in refs) if refs else '—'} |")
    else:
        lines.append("- 实测无逐因子字面引用：消费者一律按 `verdict.passed` 取全量集合，"
                     "所以 8 个因子的名单换掉后，引用关系不变、数字全变。")

    lines += [
        "",
        "## 6. 刷新后按序重跑",
        "",
        "顺序由角色决定（`research/` 的报告在 `scripts/` 消费者之后），同一阶段内按路径排；"
        "文档（`reports/*.md`）不在此列，见 §7。",
        "",
    ]
    current_stage = None
    for i, r in enumerate(plan, 1):
        if r.stage != current_stage:
            current_stage = r.stage
            lines += ["", f"### {_stage_heading(current_stage)}", "",
                     "| # | 文件 | 命中 | 产物报告（重跑后会变旧） | 建议命令 |",
                     "|---|---|---|---|---|"]
        outs = "、".join(f"`{x}`" for x in report_outputs(r.path)) or "—"
        lines.append(f"| {i} | `{r.path}` | {'、'.join(KIND_LABEL[k] for k in r.kinds)} | "
                     f"{outs} | `{command_for(r.path, r.role)}` |")

    if doc_rows:
        lines += [
            "",
            "## 7. 只复核、不重跑（文档 / 一次性脚本）",
            "",
            "这些文件把「8 个」写进了正文，刷新后数字会与池子不符；只改文字或重述口径即可，"
            "不需要执行它们的来源脚本（来源脚本已在上表）：",
            "",
        ]
        for r in doc_rows:
            lines.append(f"- `{r.path}`（行 {', '.join(str(n) for n in r.line_numbers)}）")

    lines += [
        "",
        "## 8. 扫描口径（为什么这张表可信，也为什么它不是全部）",
        "",
        "- 命中只认三种：池路径字面量、`verdict` 的 `passed` 过滤、`passing_items(...)` 调用；"
        "裸 `passed` 不认（`data_sources/validator.py` 的 `freshness.passed` 是另一回事）。",
        "- 角色只看路径，不看内容：同一个文件不会因为某行是注释就降级——注释里的路径也是口径漂移的入口。",
        "- 跳过 `.git/.venv/.venv-qwen/.venv-torch/.cache/__pycache__/.pytest_cache/data/logs`"
        "与超过 4MB 的生成物；扫不到的可能是动态拼接路径（如 `\"oos_ledger_\" + year`），"
        "本表不声称穷尽。",
        "- 不判断脚本能不能跑：本脚本只读，不 import、不执行任何被扫到的模块。",
        "",
        "## 9. 本任务没做的事",
        "",
        "- 没有重跑 `scripts/oos_validate.py`，没有改池子、没有改池子的 mtime。",
        "- 没有执行任何 research/scripts 消费脚本，没有改任何既有报告。",
        "- 没有加调度：把「池子过期就自动刷」接计划任务需要先拍板刷新频率与重跑预算。",
        "",
    ]
    return "\n".join(lines)


def build_rows(root: Path = PROJECT_ROOT) -> list[FileRow]:
    return collect(root)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="因子池刷新影响面（只读）")
    parser.add_argument("--root", default=None, help="扫描根目录，默认仓库根")
    parser.add_argument("--md-out", default=None, help="把报告写到该路径（只写这一个文件）")
    parser.add_argument("--json-out", default=None, help="可选：把依赖表 JSON 写到该路径")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else PROJECT_ROOT
    status = pool_status(root / POOL_REL)
    rows = collect(root)
    names = [item.get("name") or "" for item in status["passed"]]
    citations = factor_citations(names, rows, root)
    report = render_report(rows, status, citations)

    if args.md_out:
        Path(args.md_out).write_text(report, encoding="utf-8")
    if args.json_out:
        payload = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "pool": {k: status[k] for k in ("run_at", "oos_window", "n_results", "n_passed")},
            "rows": [
                {"path": r.path, "role": r.role, "stage": r.stage,
                 "needs_rerun": r.needs_rerun, "lines": r.line_numbers, "kinds": r.kinds}
                for r in rows
            ],
            "rerun_order": [r.path for r in rerun_plan(rows)],
        }
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    if not args.quiet:
        print(report)
    if args.md_out:
        print(f"写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
