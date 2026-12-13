"""scripts/plan_accept_lint.py — 待办 accept 的可执行性体检（q-540，只读）

为什么需要它：
    ``ops/backlog.json`` 的每条 accept 都是「到点照着做就能验收」的承诺。但 accept 是人写的，
    里面的脚本路径/命令/参数会漂移：脚本改名、参数拼错、引用了另一条还没产出的脚本。
    到点才发现，等于把这一班的时间白扔——而这正是「供给断档」最常见的死法。

    本脚本只回答一个问题：**这条 accept 里写的东西，现在照着敲会不会报错？**

判据（全部只读，不执行任何业务脚本）：
    - 路径引用：accept 里出现的 scripts/ops/tests/reports/... 路径逐条查存在性。
    - 语法：存在的 .py 用 ``compile()`` 在内存里编译（等价于 ``python -m py_compile`` 的语法
      检查，但不写 ``__pycache__``、不执行模块顶层代码）。
    - 命令探活：``python <scripts|ops>/x.py --help``，10s 超时。
      **只探自带 argparse 的脚本**——没有 argparse 的脚本会忽略 ``--help`` 直接跑业务逻辑，
      那是执行而不是探活，一律跳过（记 NO_HELP_FLAG，仅供参考）。
    - 参数拼错：把命令里用到的 ``--flag``／子命令拿去和 ``--help`` 文本比对，查不到即报。

四类结论（只有前四类进「到点会白干」清单）：
    BROKEN_REF       引用了一个既不在磁盘、也不属于本条 ``files`` 的路径
    COMPILE_FAIL     路径在，但语法编译不过
    HELP_FAIL        ``--help`` 非零退出/超时
    FLAG_MISSING     命令里的参数或子命令在 ``--help`` 里查不到
    TO_BUILD         路径就是本条自己要产出的文件（还没造）→ 正常，不算缺陷
    PENDING_DEP      路径不在磁盘，但属于**另一条** open 条目 → 依赖没先做，提示优先级
    VAGUE            accept 既没有任何可执行引用、也没有任何数字口径（验收不了）

用法：
    python scripts/plan_accept_lint.py                     # 全量体检，打印摘要
    python scripts/plan_accept_lint.py --json              # 机器可读
    python scripts/plan_accept_lint.py --no-probe          # 跳过 --help 探活（快，最保守）
    python scripts/plan_accept_lint.py --path ops/backlog.json --root .
    python scripts/plan_accept_lint.py --show-vague        # 额外打印空泛 accept 明细

退出码：0 无硬缺陷｜2 存在 BROKEN_REF/COMPILE_FAIL/HELP_FAIL/FLAG_MISSING
        （``--strict`` 时空泛 accept 也计入 2）
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent

# accept 里值得查的路径（只认仓库内已知目录 + 已知后缀，避免把 URL/日期当路径）
DIRS = (
    "scripts", "ops", "tests", "reports", "data", "pipeline", "core",
    "strategy", "strategy_lab", "docs", "research", "backtest", "ai_selector",
)
EXTS = ("py", "ps1", "md", "json", "jsonl", "csv", "yaml", "yml", "toml", "txt", "parquet")
PATH_RE = re.compile(
    r"(?<![\w/.])"
    r"((?:%s)/[A-Za-z0-9_\-/]+\.(?:%s))"
    % ("|".join(DIRS), "|".join(EXTS))
)
# python 命令：可带 .venv 前缀、-B/-u 这类短选项
CMD_RE = re.compile(
    r"(?:[\w./\\]*python[\w.]*(?:\.exe)?)\s+(?:-[BuI]+(?:=\S+)?|-[A-Za-z]\s)?\s*"
    r"([A-Za-z0-9_\-./]+\.py)([^;；，,。\n|]*)"
)
MOD_RE = re.compile(r"python[\w.]*(?:\.exe)?\s+-m\s+([A-Za-z0-9_.]+)")
FLAG_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9\-]*|(?<!\w)-[A-Za-z](?!\w)")
# 数字口径：30 只 / ≥90% / 1e-6 / rc=0 / t=1.25 之类
NUM_RE = re.compile(
    r"(?:rc\s*=|≥|≤|>|<|\d+\s*(?:%|pp|bp|只|条|个|次|行|秒|分钟|天|日|周|月|年|万|bp|ms|s))"
    r"|[0-9]+(?:\.\d+)?e-?\d+|\bt\s*=\s*\d"
    r"|(?<![\d.])[A-Za-z_][A-Za-z0-9_.]*\s*(?:==|=)\s*\d"
)
# 路径前面的「产出动词」：说明这个文件是本条要写出来的，不是要读的
OUT_VERBS = ("产出", "生成", "写入", "写进", "落", "新建", "新增", "输出", "提交", "报告落", "建立", "补上")
# 可判定断言（没有数字也要能判真假的那种）：逐位一致 / 重合 / == / 非 null / 必须
ASSERT_RE = re.compile(r"==|!=\s|null|逐位|一致|重合|必须|不得|拒绝|齐全|在场")

HARD = {"BROKEN_REF", "COMPILE_FAIL", "HELP_FAIL", "FLAG_MISSING"}


@dataclass
class Ref:
    raw: str            # accept 里出现的原文路径
    path: str           # 归一化后的仓库相对路径
    verdict: str = "OK"
    detail: str = ""


@dataclass
class Item:
    id: str
    title: str
    files: list[str]
    verdicts: dict[str, list[str]] = field(default_factory=dict)
    refs: list[Ref] = field(default_factory=list)
    vague: bool = False
    detail: str = ""

    def add(self, verdict: str, msg: str) -> None:
        self.verdicts.setdefault(verdict, []).append(msg)

    @property
    def hard(self) -> list[str]:
        return sorted(v for v in self.verdicts if v in HARD)

    @property
    def worst(self) -> str:
        if self.hard:
            return self.hard[0]
        if self.verdicts:
            return sorted(self.verdicts)[0]
        return "VAGUE" if self.vague else "OK"


def norm(path: str) -> str:
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("：:、)）】")


def extract(accept_text: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """返回 ([(路径, 前文上下文)...], [(脚本路径, 命令尾部)...])。"""
    paths = []
    for m in PATH_RE.finditer(accept_text):
        ways = norm(m.group(1))
        ctx = accept_text[max(0, m.start() - 14):m.start()]
        paths.append((ways, ctx))
    cmds = []
    for m in CMD_RE.finditer(accept_text):
        script = norm(m.group(1))
        tail = m.group(2) or ""
        cmds.append((script, tail))
    # 真实 accept 常常不写 `python` 前缀，只写 `scripts/x.py --check`：
    # 路径后同一句里出现 --flag，就当命令行处理（否则会漏掉参数拼错的检查）
    for m in PATH_RE.finditer(accept_text):
        script = norm(m.group(1))
        if not script.endswith(".py") or script in {c[0] for c in cmds}:
            continue
        rest = re.split(r"[；。\n]", accept_text[m.end():], maxsplit=1)[0]
        # 一句里可能串了两条命令（`a.py --record 与 b.py --write`）：尾巴在下一条路径处截断，
        # 否则会把 b.py 的参数算到 a.py 头上，报成假 FLAG_MISSING
        nxt = PATH_RE.search(rest)
        if nxt:
            rest = rest[:nxt.start()]
        if "--" in rest:
            cmds.append((script, rest))
    return paths, cmds


def is_output_ref(ctx: str) -> bool:
    tail = ctx[-10:]
    return any(v in tail for v in OUT_VERBS)


def _dedupe(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """同一路径多次出现只查一次；取第一次出现的前文作判据。"""
    seen: dict[str, str] = {}
    for p, ctx in pairs:
        seen.setdefault(p, ctx)
    return list(seen.items())


def has_argparse(src_path: Path) -> bool:
    try:
        text = src_path.read_text(encoding="utf-8", errors="replace")[:20000]
    except OSError:
        return False
    return "argparse" in text or "ArgumentParser" in text


def has_subparsers(src_path: Path) -> bool:
    try:
        text = src_path.read_text(encoding="utf-8", errors="replace")[:30000]
    except OSError:
        return False
    return "add_subparsers" in text


def compile_only(p: Path) -> str:
    """内存编译，返回错误描述；空串表示通过。"""
    try:
        src = p.read_text(encoding="utf-8", errors="replace")
        compile(src, str(p), "exec")
        return ""
    except SyntaxError as e:
        return f"{e.msg}（第 {e.lineno} 行）"
    except OSError as e:
        return f"读不了：{e}"
    except ValueError as e:  # 含 null 字节等
        return f"编译不了：{e}"


_help_cache: dict[str, tuple[int, str]] = {}


def pick_interpreter(root: Path) -> tuple[str, str]:
    """优先用仓库 venv（真实跑业务脚本的那个解释器），否则退回当前解释器。"""
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python", ".venv/bin/python3"):
        p = root / rel
        if p.exists():
            return str(p), f"仓库 venv（{rel}）"
    return sys.executable, "当前解释器（没找到 .venv，缺依赖会误报 HELP_FAIL）"


def probe_help(p: Path, root: Path, python: str | None = None, timeout: float = 10.0) -> tuple[int, str]:
    key = (str(p), python or sys.executable)
    if key in _help_cache:
        return _help_cache[key]
    env_norm = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    import os
    env = {**os.environ, **env_norm}
    try:
        cp = subprocess.run(
            [python or sys.executable, "-B", str(p), "--help"],
            cwd=str(root), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, env=env,
        )
        out = (cp.stdout or "") + (cp.stderr or "")
        res = (cp.returncode, out)
    except subprocess.TimeoutExpired:
        res = (-9, f"超时 {timeout:g}s（疑似 import 期重活）")
    except OSError as e:
        res = (-1, f"起不来：{e}")
    _help_cache[key] = res
    return res


def first_positional(tail: str) -> str:
    """命令尾部里第一个非选项词，当作子命令候选。"""
    for tok in tail.replace("，", " ").split():
        if not tok.startswith("-"):
            return tok.strip("，,。；;")
    return ""


def lint_items(backlog: dict, root: Path, probe: bool = True, timeout: float = 10.0,
               python: str | None = None) -> list[Item]:
    open_items = [i for i in backlog.get("items", []) if i.get("status") == "open"]
    # 谁的 files 里登记了什么：用于区分「自己的产物」和「别人的产物」
    owner: dict[str, str] = {}
    for it in open_items:
        for f in it.get("files") or []:
            owner.setdefault(norm(f), it["id"])

    out: list[Item] = []
    for it in open_items:
        own = {norm(f) for f in (it.get("files") or [])}
        item = Item(id=it["id"], title=it.get("title", ""), files=sorted(own))
        acc = "\n".join(it.get("accept") or [])
        paths, cmds = extract(acc)

        judgeable = NUM_RE.search(acc) or ASSERT_RE.search(acc)
        if not paths and not cmds and not judgeable:
            item.vague = True
            item.add("VAGUE", "没有可执行引用，也没有可判定的数字口径")

        for raw, ctx in _dedupe(paths):
            r = Ref(raw=raw, path=raw)
            p = root / raw
            if not p.exists():
                if raw in own:
                    r.verdict = "TO_BUILD"          # 本条自己要造的东西
                elif is_output_ref(ctx):
                    r.verdict = "TO_BUILD"
                    r.detail = "accept 写明由本条产出（未登记 files，建议补登记）"
                elif raw in owner:
                    r.verdict = "PENDING_DEP"
                    r.detail = f"由 {owner[raw]} 产出，尚未落地"
                else:
                    r.verdict = "BROKEN_REF"
                    r.detail = "路径不存在，也不属于任何 open 条目的产物"
            elif raw.endswith(".py"):
                err = compile_only(p)
                if err:
                    r.verdict = "COMPILE_FAIL"
                    r.detail = err
            item.refs.append(r)
            if r.verdict in HARD or r.verdict in {"PENDING_DEP"}:
                item.add(r.verdict, f"{raw}{('：' + r.detail) if r.detail else ''}")

        # 命令级探活：只对 scripts/、ops/ 下、存在且自带 argparse 的脚本
        for script, tail in cmds:
            if norm(script) != script:
                pass
            p = root / script
            if not p.exists() or p.suffix != ".py":
                continue
            if p.parent.name not in ("scripts", "ops"):
                continue
            if not has_argparse(p):
                item.add("NO_HELP_FLAG", f"{script} 无 argparse，跳过 --help（避免真跑业务）")
                continue
            if not probe:
                continue
            rc, help_text = probe_help(p, root, python=python, timeout=timeout)
            if rc != 0:
                item.add("HELP_FAIL", f"{script} --help rc={rc}：{help_text.strip().splitlines()[-1][:120] if help_text.strip() else '无输出'}")
                continue
            flags = {f for f in FLAG_RE.findall(tail)}
            missing = [f for f in flags if f not in help_text]
            if missing:
                item.add("FLAG_MISSING", f"{script}：{' '.join(missing)} 不在 --help")
            sub = first_positional(tail)
            if sub and has_subparsers(p) and sub not in help_text:
                item.add("FLAG_MISSING", f"{script}：子命令 {sub} 不在 --help")

        # 自身产物占多条的 accept，若同时没有可执行引用只可能是写报告类，不重复判空泛
        out.append(item)
    return out


def render_text(items: list[Item], show_vague: bool = False) -> str:
    lines = [f"待办 accept 体检：{len(items)} 条 open"]
    hard = [i for i in items if i.hard]
    pending = [i for i in items if "PENDING_DEP" in i.verdicts]
    vague = [i for i in items if i.vague]
    build = [i for i in items if any(r.verdict == "TO_BUILD" for r in i.refs)]

    lines.append(f"硬缺陷（到点照做会白干）{len(hard)} 条")
    for it in hard:
        for v in it.hard:
            lines.append(f"  [{v}] {it.id} {it.title}")
            for msg in it.verdicts[v]:
                lines.append(f"      - {msg}")

    lines.append(f"依赖未落地 {len(pending)} 条（不算缺陷，但说明排班顺序反了）")
    for it in pending:
        lines.append(f"  {it.id}：{'；'.join(it.verdicts['PENDING_DEP'])}")

    lines.append(f"空泛 accept {len(vague)} 条")
    for it in (vague if show_vague else vague[:0]):
        lines.append(f"  {it.id} {it.title}：{'；'.join(it.verdicts['VAGUE'])}")
    if vague and not show_vague:
        lines.append("  （--show-vague 看明细）")

    lines.append(f"含待建产物 {len(build)} 条（accept 引用的是自己要造的文件，正常）")
    ok = [i for i in items if not i.hard and not i.vague and "PENDING_DEP" not in i.verdicts]
    lines.append(f"通过 {len(ok)} 条")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="backlog accept 可执行性体检（只读）")
    ap.add_argument("--path", default="ops/backlog.json", help="backlog 文件（默认 ops/backlog.json）")
    ap.add_argument("--root", default="", help="仓库根目录（默认脚本所在仓库）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--no-probe", action="store_true", help="跳过 --help 探活")
    ap.add_argument("--show-vague", action="store_true", help="打印空泛 accept 明细")
    ap.add_argument("--strict", action="store_true", help="空泛 accept 也计入退出码 2")
    ap.add_argument("--timeout", type=float, default=10.0, help="单次 --help 超时秒数")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve() if args.root else ROOT
    bp = root / args.path
    if not bp.exists():
        print(f"读不到 backlog：{bp}", file=sys.stderr)
        return 1
    backlog = json.loads(bp.read_text(encoding="utf-8"))
    python, py_label = pick_interpreter(root)
    items = lint_items(backlog, root, probe=not args.no_probe, timeout=args.timeout, python=python)

    if args.json:
        payload = [
            {
                "id": i.id, "title": i.title, "verdicts": i.verdicts,
                "refs": [{"path": r.path, "verdict": r.verdict, "detail": r.detail} for r in i.refs],
                "vague": i.vague,
            }
            for i in items
        ]
        print(json.dumps({"probe": not args.no_probe, "interpreter": py_label, "items": payload},
                         ensure_ascii=False, indent=1))
    else:
        print(f"探活解释器：{py_label}" + ("" if args.no_probe else "｜--help 超时 10s"))
        print(render_text(items, args.show_vague))

    bad = any(i.hard for i in items) or (args.strict and any(i.vague for i in items))
    return 2 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
