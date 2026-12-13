"""ops/commit_scale.py — AUTONOMY §4「单次提交规模」的唯一可执行口径。

## 为什么要有这个文件（q-070，2026-12-06）

`AUTONOMY.md` §4 写着「单次自动提交 ≤300 行、≤3 文件」，但这条规则此前：
1. 没有任何类目豁免——ops 的一次基建改动（dispatcher + queue + gitlock + 测试 + 提示词）
   天然就是 6~9 个文件，守 3 文件只能拆成互相依赖的半截提交，反而更难回滚；
2. 没有任何地方会拦——`review.py` 只在事后发一条 WARN，一天十几条，没人拆，
   规则于是退化成装饰（2026-12-05~06 的越线提交就是这样堆出来的）。

所以口径改成**按类目**，并且**提交前就有闸门**：

| 类目 | 范围 | 上限（文件 / 行） | 理由 |
|---|---|---|---|
| business | 其余全部（core/、backtest/、strategy_lab/、根目录 .py …） | 3 / 300 | 「改代码就可能翻结论」的地方，保持最严 |
| support | `ops/`、`tests/`、`scripts/`、`research/`、`docs/`、`.github/`、根目录 *配置与文档* | 12 / 800 | 一次基建改动常带测试+文档，拆开就失去原子性；`research/` 是产出报告的一次性实验脚本（q-145），与 `scripts/` 同类，不是生产策略 |
| artifact | `reports/`、`data/`（脚本一次产出的报表/数据） | 12 / 2000 | 生成物，行数多少不代表改动风险 |
| 硬顶 | 任何类目 | 15 文件 / 1200 行（纯 artifact 2000 行） | 再大就必须拆批；单文件见下方「原子单文件」例外 |

**原子单文件例外（q-673，2026-12-08）**：批次里只有 1 个文件、且只是这一文件的行数超本类目上限
或超硬顶时，物理上已经无法再拆批（2026-12-07 17:51 那批「研究产物入库」就是 10+ 条单文件提交，
如 `reports/neutral_phase_attrib_2026.json` 6748 行）。这时 `evaluate()` 接受一个
`atomic_reason`：闸门自己从 `reports/decisions_log.md` 找理由——该行必须同时含
`atomic-single-file`（或「原子单文件」）和这个文件的路径，且日期在 7 天内；
找到则判 PASS 并打印理由，找不到仍是 WARN/FAIL（rc=3），报文直接给出要写的那行格式。
程序内调用方（`review.py`/`audit`）不传 `atomic_reason` 就保持严格，事后审计不会自动放行。

三处落地：

1. **提交前闸门**：`python ops/commit_scale.py check --staged`，超类目上限返回 3；
   `python ops/commit_scale.py install-hook` 把它装成 `.git/hooks/pre-commit`，
   这样不依赖 agent 记性（`git commit --no-verify` 可在明确知情时跳过）。
2. **事后审计**：`review.py` 用本文件的 `evaluate()` 判定——超类目上限发 WARN、
   超硬顶直接 FAIL 并进队列，不再是一律 WARN。
3. **历史盘点**：`python ops/commit_scale.py audit --since 2026-12-01` 逐条判历史提交，
   出「越线清单」，用来确认规则有没有真的落地。

## 用法

```
python ops/commit_scale.py policy                     # 打印类目表与上限
python ops/commit_scale.py check --staged             # 判即将提交的内容（rc=0 过 / 3 拆批）
python ops/commit_scale.py check --rev HEAD~3         # 判某个提交
python ops/commit_scale.py audit --since 2026-12-01   # 盘点历史越线
python ops/commit_scale.py install-hook               # 装 pre-commit 闸门
python ops/commit_scale.py install-hook --uninstall   # 卸掉（只删带本脚本标记的那个）
```

判定级别：`PASS` 合规；`WARN` 超本类目上限（gate 会拦，需要拆批或在 decisions_log 写明为何不可拆）；
`FAIL` 超硬顶（无条件拆批）。唯一例外是**原子单文件**：批次仅 1 个文件且只因行数超本类目上限或硬顶，
这时 gate 会去 decisions_log 找带 `atomic-single-file` 与文件路径的理由，找到判 PASS、找不到仍 WARN/FAIL。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", ROOT / "ops" / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD

# 类目上限（文件数 / 改动行数）——改这里就是改规则，AUTONOMY §4 与本文件必须同步
CAPS: dict[str, tuple[int, int]] = {
    "business": (3, 300),
    "support": (12, 800),
    "artifact": (12, 2000),
}
HARD_FILES = 15          # 任何类目硬顶：文件数
HARD_LINES = 1200        # 非纯 artifact 批次的行数硬顶
HARD_LINES_ARTIFACT = 2000   # 纯 artifact 批次的行数硬顶（= artifact 自身上限）

SUPPORT_PREFIXES = ("ops/", "tests/", "scripts/", "research/", "docs/", ".github/")
ARTIFACT_PREFIXES = ("reports/", "data/")
SUPPORT_ROOT_SUFFIX = {
    ".md", ".ini", ".txt", ".bat", ".sh", ".ps1", ".toml", ".cfg", ".yml", ".yaml", ".json",
}
CATEGORY_ZH = {"business": "业务代码", "support": "支撑代码", "artifact": "生成物"}
HOOK_MARK = "# ops/commit_scale.py 生成：提交规模闸门（AUTONOMY §4）"
DECISIONS_REL = "reports/decisions_log.md"
# 原子单文件例外（q-673）：单文件超硬顶时无法再拆批，但必须在 decisions_log 留理由。
# 标记用 ASCII 与中文各一个，便于人写也便于 grep；理由行还必须带文件路径。
ATOMIC_TAGS = ("atomic-single-file", "原子单文件")
ATOMIC_REASON_MAX_AGE_DAYS = 7
_DATE_RE = re.compile(r"20\d{2}-\d{2}-\d{2}")


def classify(path: str) -> str:
    """按路径归类。**未知一律算 business**：严格的那一类宁可多算，不可漏算。"""
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p.startswith(ARTIFACT_PREFIXES):
        return "artifact"
    if p.startswith(SUPPORT_PREFIXES):
        return "support"
    if "/" not in p and Path(p).suffix.lower() in SUPPORT_ROOT_SUFFIX:
        return "support"
    return "business"


def evaluate(entries: Iterable[dict[str, Any]], *, root_commit: bool = False,
             atomic_reason: str | None = None) -> dict[str, Any]:
    """判一次提交的规模。

    entries: [{"path": str, "add": int, "del": int}, ...]
    root_commit: 仓库首个提交（没有父提交）。整仓初始化天然几十文件，
                 按规模判只会制造一条永远拆不掉的 FAIL，所以不计。
    atomic_reason: 单文件原子批次的不可拆理由（来自 decisions_log，见 find_atomic_reason）。
                 只有「批次仅 1 个文件、且仅因行数超硬顶」时才被采用；有理由判 PASS，
                 缺理由判 FAIL（q-673：单文件物理上无法再拆，但必须留痕）。
    返回 {"files", "lines", "by_cat": {cat: {"files","lines"}}, "level", "reasons",
          "caps", "hard", "atomic": {...}}。
    """
    rows = list(entries)
    by_cat: dict[str, dict[str, int]] = {c: {"files": 0, "lines": 0} for c in CAPS}
    for e in rows:
        cat = classify(str(e.get("path", "")))
        by_cat[cat]["files"] += 1
        by_cat[cat]["lines"] += int(e.get("add") or 0) + int(e.get("del") or 0)

    files = sum(v["files"] for v in by_cat.values())
    lines = sum(v["lines"] for v in by_cat.values())
    reasons: list[str] = []
    level = "PASS"

    for cat, (cap_files, cap_lines) in CAPS.items():
        got = by_cat[cat]
        if not got["files"]:
            continue
        if got["files"] > cap_files or got["lines"] > cap_lines:
            level = "WARN"
            reasons.append(
                f"{CATEGORY_ZH[cat]} {got['files']} 文件 / {got['lines']} 行，"
                f"超过本类目上限 {cap_files} 文件 / {cap_lines} 行"
            )

    artifact_only = by_cat["business"]["files"] == 0 and by_cat["support"]["files"] == 0
    line_hard = HARD_LINES_ARTIFACT if artifact_only else HARD_LINES
    if files > HARD_FILES:
        level = "FAIL"
        reasons.append(f"共 {files} 文件，超过硬顶 {HARD_FILES} 文件")
    if lines > line_hard:
        level = "FAIL"
        reasons.append(f"共 {lines} 行，超过硬顶 {line_hard} 行")

    # 原子单文件例外：1 个文件，且只是这一个文件的行数超出本类目上限或硬顶
    # （文件数上限对单文件不可能触发）。物理上无法再拆，所以允许留痕放行。
    single_path = str(rows[0].get("path", "")) if len(rows) == 1 else ""
    single_cat = classify(single_path) if single_path else ""
    single_cap_exceeded = bool(single_path) and by_cat[single_cat]["lines"] > CAPS[single_cat][1]
    atomic = {
        "candidate": bool(single_path) and (lines > line_hard or single_cap_exceeded),
        "path": single_path if (lines > line_hard or single_cap_exceeded) else "",
        "has_reason": bool(atomic_reason),
        "reason": atomic_reason or "",
    }
    if atomic["candidate"] and not root_commit:
        cap_desc = (f"硬顶 {line_hard} 行" if lines > line_hard
                    else f"本类目上限 {CAPS[single_cat][1]} 行")
        if atomic_reason:
            level = "PASS"
            reasons = [
                f"原子单文件 {single_path} 共 {lines} 行，超{cap_desc}；"
                f"decisions_log 已写明不可拆理由"
            ]
        else:
            reasons = [
                f"原子单文件 {single_path} 共 {lines} 行，超{cap_desc}；"
                f"{DECISIONS_REL} 无对应理由（缺理由仍拦）"
            ]

    return {
        "files": files,
        "lines": lines,
        "by_cat": by_cat,
        "level": "PASS" if root_commit else level,
        "reasons": [] if root_commit else reasons,
        "root_commit": root_commit,
        "atomic": atomic,
        "caps": {c: list(v) for c, v in CAPS.items()},
        "hard": {"files": HARD_FILES, "lines": line_hard},
    }


def find_atomic_reason(path: str, root: Path = ROOT, today: date | None = None) -> str:
    """在 decisions_log 里找这个文件的「原子单文件」理由行（7 天内、含标记与路径）。

    只在闸门（cmd_check）里调用；review/audit 不传理由，保持事后严格的独立判据。
    """
    log = Path(root) / DECISIONS_REL
    if not log.is_file():
        return ""
    rel = str(path).replace("\\", "/")
    base = today or date.today()
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s or rel not in s:
            continue
        if not any(tag in s for tag in ATOMIC_TAGS):
            continue
        m = _DATE_RE.search(s)
        if m:
            try:
                d = date.fromisoformat(m.group(0))
            except ValueError:
                d = None
            if d and (base - d).days > ATOMIC_REASON_MAX_AGE_DAYS:
                continue
        return s[:400]
    return ""


def describe(res: dict[str, Any]) -> str:
    """一行结论 + 明细，给 CLI 与 review 报告共用。"""
    parts = []
    for cat, got in res["by_cat"].items():
        if got["files"]:
            cap_files, cap_lines = CAPS[cat]
            parts.append(
                f"{CATEGORY_ZH[cat]} {got['files']}/{cap_files} 文件 {got['lines']}/{cap_lines} 行"
            )
    detail = "，".join(parts) if parts else "无改动"
    head = f"{res['level']}：{res['files']} 文件 / {res['lines']} 行（{detail}）"
    if res["reasons"]:
        head += "｜" + "；".join(res["reasons"])
    return head


# --- git 读取 --------------------------------------------------------------

def _git(root: Path, *args: str) -> str:
    proc = _proc().run(
        ["git", *args], cwd=str(root), capture_output=True, text=True,
        encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} rc={proc.returncode}: {(proc.stderr or '').strip()[:200]}")
    return proc.stdout


def _num(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0  # 二进制文件 numstat 是 "-"，按 0 行算，靠文件数兜住


def entries_from_numstat(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in text.splitlines():
        cols = row.split("\t")
        if len(cols) != 3:
            continue
        add, dele, path = cols
        out.append({"path": path, "add": _num(add), "del": _num(dele)})
    return out


def staged_entries(root: Path = ROOT) -> list[dict[str, Any]]:
    return entries_from_numstat(_git(root, "diff", "--cached", "--numstat"))


def split_paths(items: Sequence[str]) -> list[str]:
    """把 ``--paths`` 拆成真实路径：空格多值与 ``a.py,b.py`` 逗号写法等价（q-858）。

    背景（2026-12-08 实测）：``--paths a.py,b.py`` 被 argparse 当成**一个**路径，
    于是报「既不在 HEAD 里、也不是现有文件」；而 ``ops/board.py check --files`` 与
    ``queue.py claim --files`` 都是逗号口径，同一路 tick 手抄一次就撞一次。这里统一：
    - 每个参数再按逗号拆，段首尾空白剥掉；
    - 空段（尾逗号、连续逗号）直接跳过，不产生空路径；
    - 重复项只留第一次，避免同一文件被计两遍（与 queue/board 的去重一致）。

    规模阈值、rc 语义、类目判定一概不动——只改「输入怎么解析成路径列表」。
    """
    out: list[str] = []
    for raw in items:
        for part in str(raw).split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return out


def path_entries(paths: Sequence[str], root: Path = ROOT) -> list[dict[str, Any]]:
    """只评估给定路径：跟踪文件按 `git diff --numstat HEAD` 算，未跟踪按文件行数算。

    为什么需要它（2026-12-07）：8 路并行时暂存区是共享的，别的 tick 也会 `git add`。
    `check --staged` 会把别人的改动一起计入，本路 4 文件 822 行被报成 7 文件 1774 行，
    闸门直接拦死——但按路径提交（`git commit -- <files>`）根本不会带走那些文件。
    """
    out: list[dict[str, Any]] = []
    try:
        tracked = {x for x in _git(root, "ls-tree", "-r", "--name-only", "HEAD").splitlines() if x}
    except SystemExit:
        tracked = set()
    for raw in paths:
        rel = Path(raw).as_posix()
        if rel in tracked:
            nums = _git(root, "diff", "--numstat", "HEAD", "--", rel).strip()
            if nums:
                cols = nums.splitlines()[0].split("\t")
                if len(cols) == 3:
                    out.append({"path": rel, "add": _num(cols[0]), "del": _num(cols[1])})
                    continue
            out.append({"path": rel, "add": 0, "del": 0})
            continue
        f = root / rel
        if not f.is_file():
            raise SystemExit(f"--paths 里的 {rel} 既不在 HEAD 里、也不是现有文件")
        out.append({"path": rel, "add": len(f.read_bytes().splitlines()), "del": 0})
    return out


def rev_entries(rev: str, root: Path = ROOT) -> list[dict[str, Any]]:
    return entries_from_numstat(_git(root, "show", "--numstat", "--format=", rev))


def commits_since(since: str, root: Path = ROOT) -> list[str]:
    return [ln.strip() for ln in _git(root, "log", f"--since={since}", "--pretty=format:%h").splitlines() if ln.strip()]


# --- 子命令 ----------------------------------------------------------------

def cmd_policy() -> int:
    print("AUTONOMY §4 提交规模（唯一口径：ops/commit_scale.py）")
    for cat, (f, l) in CAPS.items():
        print(f"- {cat:9s}（{CATEGORY_ZH[cat]}）：≤{f} 文件、≤{l} 行")
    print(f"- 硬顶：任何提交 >{HARD_FILES} 文件或 >{HARD_LINES} 行必须拆批"
          f"（纯生成物批次行数上限 {HARD_LINES_ARTIFACT}）")
    print(f"- 原子单文件例外：仅 1 文件且只因行数超本类目上限/硬顶时，{DECISIONS_REL} 有 "
          f"{ATOMIC_REASON_MAX_AGE_DAYS} 天内一行含 `{ATOMIC_TAGS[0]}` 与文件路径 → PASS；缺理由 rc=3")
    print("- 闸门：`python ops/commit_scale.py check --staged`（rc=3 拆批），可 install-hook 自动化")
    return 0


def is_root_commit(root: Path, rev: str | None) -> bool:
    """仓库首个提交（无父提交）：--staged 时看有没有 HEAD，--rev 时看父提交数。"""
    if rev:
        try:
            return len(_git(root, "rev-list", "--parents", "-n", "1", rev).split()) <= 1
        except SystemExit:
            return False
    try:
        _git(root, "rev-parse", "--verify", "HEAD")
        return False
    except SystemExit:
        return True


def cmd_check(rev: str | None, staged: bool, root: Path, quiet: bool = False,
              paths: Sequence[str] | None = None) -> int:
    if paths:
        paths = split_paths(paths)          # q-858：兼容 `--paths a.py,b.py`
        if not paths:
            raise SystemExit("--paths 里没有有效路径（全是逗号/空白）")
        entries = path_entries(paths, root)
        if not quiet:
            print(f"按路径评估 {len(entries)} 个文件（忽略索引里其他 tick 的暂存条目）")
    else:
        entries = staged_entries(root) if staged or not rev else rev_entries(rev, root)
    atomic_reason = find_atomic_reason(entries[0]["path"], root) if len(entries) == 1 else ""
    res = evaluate(entries, root_commit=False if paths else is_root_commit(root, rev),
                   atomic_reason=atomic_reason)
    if not quiet:
        print(describe(res))
        if res.get("root_commit"):
            print("-> 仓库首个提交：整仓初始化不计规模")
        if res["atomic"]["candidate"]:
            if res["atomic"]["has_reason"]:
                print(f"-> 原子单文件例外：decisions_log 理由已找到：{res['atomic']['reason']}")
            else:
                print(f"-> 原子单文件例外需要留痕：在 {DECISIONS_REL} 写一行同时含 "
                      f"`{ATOMIC_TAGS[0]}` 与 `{res['atomic']['path']}` 的理由后重跑；"
                      f"没有留痕不许 --no-verify 蒙混")
    if res["level"] == "FAIL":
        if res["atomic"]["candidate"]:
            return 3   # 上面已给出原子单文件留痕的具体写法，不再说「必须拆批」
        print("-> 超硬顶：必须拆批（业务/支撑/生成物分开提交，每批能独立回滚）")
        return 3
    if res["level"] == "WARN":
        if not res["atomic"]["candidate"]:
            print("-> 超本类目上限：拆批；确属不可拆的原子改动，在 decisions_log 写明理由后")
            print("   用 `git commit --no-verify` 提交（闸门是提醒，不是禁止，但默认要拦一次）")
        return 3
    return 0


def cmd_audit(since: str, root: Path, limit: int) -> int:
    shas = commits_since(since, root)
    total = len(shas)
    over: list[tuple[str, dict[str, Any]]] = []
    fails = 0
    for sha in shas[:limit]:
        res = evaluate(rev_entries(sha, root))
        if res["level"] != "PASS":
            over.append((sha, res))
            if res["level"] == "FAIL":
                fails += 1
    print(f"审计 {since} 以来 {min(total, limit)} 条提交（共 {total} 条）：越线 {len(over)}，其中硬顶 {fails}")
    for sha, res in over:
        subject = _git(root, "log", "-1", "--pretty=format:%s", sha).strip()
        print(f"- {sha} {describe(res)}｜{subject[:60]}")
    return 0


def hook_path(root: Path) -> Path:
    return root / ".git" / "hooks" / "pre-commit"


def cmd_install_hook(root: Path, uninstall: bool) -> int:
    path = hook_path(root)
    if uninstall:
        if path.exists() and HOOK_MARK in path.read_text(encoding="utf-8", errors="replace"):
            path.unlink()
            print(f"已卸载 {path}")
        else:
            print("没有带本脚本标记的 pre-commit，不动作（可能是别人的钩子）")
        return 0
    python = root / ".venv" / "Scripts" / "python.exe"
    exe = python.as_posix() if python.exists() else "python"
    body = f"""#!/bin/sh
{HOOK_MARK}
root=$(git rev-parse --show-toplevel) || exit 0
cd "$root" || exit 0
"{exe}" "$root/ops/commit_scale.py" check --staged || exit $?
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.replace("\n", "\r\n"), encoding="utf-8", newline="\n")
    try:
        path.chmod(0o755)
    except OSError:
        pass
    print(f"已安装 {path}（超类目上限会拦下提交；`git commit --no-verify` 可显式跳过）")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AUTONOMY §4 提交规模：唯一口径与闸门")
    ap.add_argument("--root", default=str(ROOT), help="仓库根（默认本仓库）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("policy", help="打印类目表与上限")

    chk = sub.add_parser("check", help="判提交规模（默认 --staged）")
    chk.add_argument("--staged", action="store_true", help="看暂存区（默认）")
    chk.add_argument("--rev", default=None, help="判某个提交，如 HEAD~2")
    chk.add_argument("--paths", nargs="+", default=None,
                     help="只评估列出的路径（跟踪+未跟踪都算；并发索引污染时用它）；"
                          "支持空格多值与 `a.py,b.py` 逗号写法，与 board/queue 的 --files 同口径")
    chk.add_argument("--quiet", action="store_true", help="只出退出码，不打印（钩子用）")

    aud = sub.add_parser("audit", help="盘点历史越线提交")
    aud.add_argument("--since", default="2026-12-01")
    aud.add_argument("--limit", type=int, default=200)

    hk = sub.add_parser("install-hook", help="安装/卸载 pre-commit 闸门")
    hk.add_argument("--uninstall", action="store_true")

    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    if args.cmd == "policy":
        return cmd_policy()
    if args.cmd == "check":
        return cmd_check(args.rev, args.staged, root, quiet=args.quiet, paths=args.paths)
    if args.cmd == "audit":
        return cmd_audit(args.since, root, args.limit)
    if args.cmd == "install-hook":
        return cmd_install_hook(root, args.uninstall)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
