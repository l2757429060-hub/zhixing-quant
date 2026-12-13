"""ops/strategy_lab.py — 生产策略的只读快照与实验副本

用户 2026-12-06 授权：`strategy/` 仍然冻结不动，但可以**备份**它，在备份副本上改。
本文件把"备份"做成可复现的三件事：

1. `snapshot`：把 `strategy/*.py` 拷成 `strategy_lab/v1/`，把 `from strategy.x`
   改写成 `from strategy_lab.v1.x`，让副本能作为独立包直接 import；
   同时写 `SNAPSHOT.json`（源 commit + 逐文件 sha256），证明副本对应哪一版生产代码。
2. `new <exp_id>`：从 v1 再 fork 一份 `strategy_lab/<exp_id>/`，实验只改这份，
   v1 永远当基线，不被污染。
3. `verify`：重算一遍"源文件 + 改写规则"的哈希，和磁盘上的 v1 对比；
   生产策略被动过、或副本被手改过，都会在这里暴露。

边界（与 AUTONOMY §1.3 一致）：
- 生产 `strategy/` 一个字节都不改；lab 也不允许被生产代码 import（tests/test_strategy_lab.py 钉住）。
- 实验结论只写样本内方向与代价，不写收益预期；从 lab 晋升回 `strategy/` 必须用户明确批准。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "strategy"
LAB = ROOT / "strategy_lab"
#: 实验副本的「逐字节拷贝清单」：登记哪些文件可随时由基线重建，按设计不入库
GENERATED_NAME = "GENERATED.json"

# `from strategy.x import y` / `import strategy.x` → `from strategy_lab.<prefix>.x ...`
_IMPORT_RE = re.compile(r"(?m)^(\s*)(from|import)(\s+)strategy(?=\.|\s|$)")
# 动态 import 的包名：`f"strategy.{module_name}"` 也要改写，否则副本会去加载生产模块
_DYNAMIC_PKG_RE = re.compile(r'f"strategy\.\{')
# 默认参数里的目录名：`auto_register_from_directory(strategy_dir="strategy")`
_DIR_ARG_RE = re.compile(r'(strategy_dir\s*=\s*)"strategy"')


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def rewrite_imports(text: str, prefix: str) -> str:
    """把生产包名改写成交验副本的包路径。prefix 例如 `v1` / `e01_slow`。

    除了 import 语句，还要改两处**字符串里的包名/目录名**，否则副本表面独立、
    实际仍通过 `importlib.import_module("strategy.x")` 拉生产模块（2026-12-06 实测：
    `strategy_lab/v1/strategy_registry.py` 的 `pkg_name` 仍写死 `strategy.`，
    注册进去的是生产类，副本名存实亡）。
    """
    def repl(match: re.Match[str]) -> str:
        indent, keyword, space = match.group(1), match.group(2), match.group(3)
        return f"{indent}{keyword}{space}strategy_lab.{prefix}"

    text = _IMPORT_RE.sub(repl, text)
    text = _DYNAMIC_PKG_RE.sub(lambda _: f'f"strategy_lab.{prefix}.{{', text)
    # 目录用点号形式：Path() 找不到 → 自动回落到 Path(__file__).parent（即副本目录），
    # fork 时也能被 `strategy_lab.<base>.` → `strategy_lab.<exp>.` 一并改掉。
    text = _DIR_ARG_RE.sub(lambda m: f'{m.group(1)}"strategy_lab.{prefix}"', text)
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, timeout=20,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def iter_sources() -> list[Path]:
    return sorted(p for p in SRC.glob("*.py") if p.is_file())


def snapshot(dest: str = "v1", *, force: bool = False, root: Path | None = None) -> Path:
    """生成只读快照 `strategy_lab/<dest>/`（已存在则拒绝，除非 force）。"""
    root = root or ROOT
    src = root / "strategy"
    target = root / "strategy_lab" / dest
    if target.exists() and any(target.iterdir()) and not force:
        raise FileExistsError(f"{target} 已存在；快照是基线，不覆盖。要新实验请用 new")
    target.mkdir(parents=True, exist_ok=True)

    manifest = {"dest": dest, "source": "strategy", "source_commit": source_commit(),
                "created_at": now(), "files": {}}
    for path in sorted(p for p in src.glob("*.py") if p.is_file()):
        text = rewrite_imports(path.read_text(encoding="utf-8"), dest)
        (target / path.name).write_text(text, encoding="utf-8", newline="\n")
        manifest["files"][path.name] = {
            "sha256": sha256_text(text),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (root / "strategy_lab").mkdir(parents=True, exist_ok=True)
    pkg_init = root / "strategy_lab" / "__init__.py"
    if not pkg_init.exists():
        pkg_init.write_text('"""strategy_lab — 策略实验副本；生产 strategy/ 冻结，禁止被生产代码 import。"""\n',
                            encoding="utf-8", newline="\n")
    (target / "SNAPSHOT.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return target


def verify(dest: str = "v1", root: Path | None = None) -> list[str]:
    """返回不一致项；空列表代表副本与当前 strategy/ 完全对得上。"""
    root = root or ROOT
    target = root / "strategy_lab" / dest
    problems: list[str] = []
    if not target.exists():
        return [f"快照不存在：{target}"]
    try:
        manifest = json.loads((target / "SNAPSHOT.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"SNAPSHOT.json 读不出：{exc}"]
    expected = set(manifest.get("files") or {})
    actual = {p.name for p in target.glob("*.py")}
    for missing in sorted(expected - actual):
        problems.append(f"缺文件：{missing}")
    for extra in sorted(actual - expected):
        problems.append(f"多文件：{extra}（副本被手改过？）")
    # 副本自身被手改：清单哈希 vs 磁盘内容
    for name in sorted(expected & actual):
        disk = sha256_text((target / name).read_text(encoding="utf-8"))
        if disk != manifest["files"][name]["sha256"]:
            problems.append(f"副本被手改：{name}")
    for path in sorted(p for p in (root / "strategy").glob("*.py") if p.is_file()):
        if path.name not in expected:
            problems.append(f"新增生产文件未入快照：{path.name}（生产被改过？）")
            continue
        text = rewrite_imports(path.read_text(encoding="utf-8"), dest)
        if sha256_text(text) != manifest["files"][path.name]["sha256"]:
            problems.append(f"内容漂移：{path.name}")
    return problems


def _is_skeleton(target: Path) -> bool:
    """判断实验目录是不是「新 clone 下来的空壳」：只剩清单/元数据/实验自有代码。

    克隆仓库时按设计不入库的基线拷贝都不在，但实验自己写的文件（如 e01 的
    ema_score.py / eval_ema.py，以及被实验改过的 strategy_registry.py）是入库的，
    所以不能再用「目录里一个 .py 都没有」当空壳标准——那样重跑 `new` 会被
    FileExistsError 挡住，空壳永远重建不出来（2026-12-07 实测 e01 有 2 个入库的自有文件）。
    判定改成：目录里所有 .py 都不在 GENERATED 清单里。有任一登记过的拷贝 = 实验在用，拒绝复用。
    清单读不出时保守判「不是空壳」，宁可让调用方报错也不覆盖别人的实验。
    """
    if not target.exists():
        return False
    pys = list(target.glob("*.py"))
    if not pys:
        return True
    try:
        registered = json.loads(
            (target / GENERATED_NAME).read_text(encoding="utf-8")).get("files") or {}
    except (OSError, ValueError):
        return False
    return not any(p.name in registered for p in pys)


def fork(exp_id: str, base: str = "v1", *, root: Path | None = None) -> Path:
    """从基线快照 fork 一个实验副本 `strategy_lab/<exp_id>/`。"""
    if not re.fullmatch(r"[a-z0-9_]{2,32}", exp_id):
        raise ValueError("exp_id 只允许小写字母/数字/下划线，2-32 位")
    root = root or ROOT
    src = root / "strategy_lab" / base
    target = root / "strategy_lab" / exp_id
    if not src.exists():
        raise FileNotFoundError(f"基线不存在：{src}（先跑 snapshot）")
    # 目录里已有登记过的基线拷贝 = 实验正在用，拒绝复用；只剩 META.json/GENERATED.json/
    # 实验自有文件的空壳（刚 clone 下来的仓库就是这样）允许原位重建，否则副本不入库就没法复跑。
    skeleton = _is_skeleton(target)
    if target.exists() and not skeleton:
        raise FileExistsError(f"{target} 已存在；实验目录不复用")
    shutil.copytree(src, target, dirs_exist_ok=skeleton,
                    ignore=shutil.ignore_patterns("__pycache__", "SNAPSHOT.json"))
    for path in target.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        # 两处都要换：包路径（带点）与目录参数（不带点，`strategy_dir="strategy_lab.v1"`）。
        # 只换带点那处会留下指回基线的目录默认值（2026-12-07 实测 e01 的 registry 就漏了）。
        text = text.replace(f"strategy_lab.{base}.", f"strategy_lab.{exp_id}.")
        text = text.replace(f'strategy_lab.{base}"', f'strategy_lab.{exp_id}"')
        path.write_text(text, encoding="utf-8", newline="\n")
    if not (target / "META.json").exists():
        (target / "META.json").write_text(
            json.dumps({"exp_id": exp_id, "base": base, "created_at": now(),
                        "source_commit": source_commit()}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n")
    if skeleton and not verify_generated(exp_id, root=root):
        return target  # 重建完与清单逐字节一致：不重写 GENERATED.json（免得时间戳弄脏工作区）
    write_generated(target, exp_id=exp_id, base=base)
    return target


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_generated(target: Path, *, exp_id: str, base: str) -> Path:
    """登记「这份副本里哪些文件是从基线逐字节拷来的」→ `GENERATED.json`。

    用途：副本按设计不入库（`eval_ema.py` 的复跑说明写死这条，避免每次实验把 24 个
    冻结策略文件复制进历史），但 `git status` 会一直把它们报成「工作区已改」，
    看板再把它们当漏声明每小时喊一遍。有了这份清单，`ops/board.py` 只在
    「路径登记过 + 磁盘内容与登记哈希一致」时跳过；谁手改了一个字节，哈希对不上，
    漏声明照旧报出来——白名单只覆盖「可复现且未被改动」这一种情况。
    """
    files = {
        p.name: {"sha256": sha256_bytes(p)}
        for p in sorted(target.glob("*.py"))
        # 实验自己新写的文件（如 ema_score.py / eval_ema.py）不登记，它们要入库
        if (target.parent / base / p.name).exists()
    }
    manifest = {"exp_id": exp_id, "base": base, "generated_at": now(),
                "source_commit": source_commit(), "files": files}
    path = target / GENERATED_NAME
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def verify_generated(exp: str, *, root: Path | None = None) -> list[str]:
    """核对实验副本里登记的拷贝有没有被手改（返回不一致项，空代表全部对得上）。"""
    root = root or ROOT
    target = root / "strategy_lab" / exp
    try:
        manifest = json.loads((target / GENERATED_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{GENERATED_NAME} 读不出：{exc}"]
    files = manifest.get("files") or {}
    problems: list[str] = []
    for name, info in sorted(files.items()):
        file = target / name
        if not file.exists():
            problems.append(f"缺文件：{name}")
            continue
        if sha256_bytes(file) != (info.get("sha256") if isinstance(info, dict) else None):
            problems.append(f"副本被手改：{name}")
    return problems


def rebuild_check(exp: str, *, root: Path | None = None) -> list[str]:
    """一条命令自检「空壳目录能否原样重建副本」；返回不一致项，空代表通过。

    做两件事，全程只读真实目录：
    1. 清单对账：`GENERATED.json` 登记的每份拷贝与磁盘逐字节比（= verify_generated）；
    2. 空壳重建演练：在临时目录造一份新 clone 的形态（基线 + 只留 META/清单/实验自有
       .py），调 `fork` 原位重建，然后核对
         · 重建后每份登记文件哈希与清单一致；
         · `GENERATED.json` 未被重写（重建是逐字节复现，不该刷新时间戳/哈希）；
         · 基线里有、清单却没登记的文件（清单漏一条）必须报出来。
    重建出来的副本按设计不入库，别人 clone 后只有这条命令能证明「重建出来的是同一份东西」。
    """
    root = root or ROOT
    target = root / "strategy_lab" / exp
    # 空壳（新 clone，只剩 META/清单/实验自有文件）本来就缺全部基线拷贝，缺文件不必报；
    # 但「目录里有拷贝却少了一份」是工作区真被删了，要报。手改任何一份则永远要报。
    skeleton = _is_skeleton(target)
    problems = [p for p in verify_generated(exp, root=root)
                if skeleton is False or not p.startswith("缺文件：")]
    try:
        manifest = json.loads((target / GENERATED_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return problems + [f"{GENERATED_NAME} 读不出，无法重建自检：{exc}"]
    registered = set(manifest.get("files") or {})
    base = manifest.get("base") or "v1"
    base_dir = root / "strategy_lab" / base
    if not base_dir.exists():
        return problems + [f"基线不存在：{base_dir}"]
    with tempfile.TemporaryDirectory(prefix="rebuild-check-") as tmp:
        shadow = Path(tmp)
        shutil.copytree(base_dir, shadow / "strategy_lab" / base,
                        ignore=shutil.ignore_patterns("__pycache__"))
        exp_shadow = shadow / "strategy_lab" / exp
        exp_shadow.mkdir(parents=True)
        shutil.copy2(target / GENERATED_NAME, exp_shadow / GENERATED_NAME)
        if (target / "META.json").exists():
            shutil.copy2(target / "META.json", exp_shadow / "META.json")
        # 实验自有的 .py 是入库的，新 clone 里会留着；登记过的拷贝不入库，这里不放
        for path in target.glob("*.py"):
            if path.name not in registered:
                shutil.copy2(path, exp_shadow / path.name)
        before = (exp_shadow / GENERATED_NAME).read_bytes()
        try:
            built = fork(exp, base=base, root=shadow)
        except (FileExistsError, ValueError, OSError) as exc:
            return problems + [f"空壳重建失败：{exc}"]
        if (built / GENERATED_NAME).read_bytes() != before:
            problems.append(f"{GENERATED_NAME} 被重建重写（清单应逐字节保持不变）")
        for name in sorted(registered):
            path = built / name
            if not path.exists():
                problems.append(f"重建缺文件：{name}")
                continue
            expected = (manifest["files"].get(name) or {}).get("sha256")
            if sha256_bytes(path) != expected:
                problems.append(f"重建哈希不一致：{name}")
        # 漏登记只针对「基线里确实有」的文件：实验自写的 ema_score.py 之类本来就不该进清单
        base_names = {p.name for p in (shadow / "strategy_lab" / base).glob("*.py")}
        for path in sorted(built.glob("*.py")):
            if path.name not in registered and path.name in base_names:
                problems.append(f"清单漏登记：{path.name}（重建出的基线文件未入清单）")
    return problems


def cmd_snapshot(args: argparse.Namespace) -> int:
    target = snapshot(args.dest, force=args.force)
    print(f"SNAPSHOT {target.relative_to(ROOT)} 源 commit {source_commit()}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    problems = verify(args.dest)
    if problems:
        print(f"DRIFT {args.dest}：")
        for line in problems:
            print(f"  - {line}")
        return 1
    print(f"OK {args.dest} 与 strategy/ 逐文件一致")
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    target = fork(args.exp_id, base=args.base)
    print(f"NEW {target.relative_to(ROOT)}（基线 {args.base}）；只改这份，v1 不动")
    return 0


def cmd_verify_exp(args: argparse.Namespace) -> int:
    problems = verify_generated(args.exp_id)
    if problems:
        print(f"DRIFT {args.exp_id}：")
        for line in problems:
            print(f"  - {line}")
        return 1
    print(f"OK {args.exp_id} 的拷贝与 {GENERATED_NAME} 登记一致")
    return 0


def cmd_rebuild_check(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve() if args.root else None
    problems = rebuild_check(args.exp, root=root)
    if problems:
        print(f"DRIFT {args.exp} 重建自检未通过：")
        for line in problems:
            print(f"  - {line}")
        return 1
    print(f"OK {args.exp} 空壳重建自检通过（{_registered_count(args.exp, root)} 份拷贝哈希一致，"
          f"{GENERATED_NAME} 未重写）")
    return 0


def _registered_count(exp: str, root: Path | None) -> int:
    try:
        manifest = json.loads(((root or ROOT) / "strategy_lab" / exp / GENERATED_NAME)
                              .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    return len(manifest.get("files") or {})


def cmd_list(_: argparse.Namespace) -> int:
    if not LAB.exists():
        print("暂无实验副本")
        return 0
    for path in sorted(p for p in LAB.iterdir() if p.is_dir()):
        meta = path / "META.json"
        base = ""
        if meta.exists():
            try:
                base = f" ← {json.loads(meta.read_text(encoding='utf-8')).get('base', '')}"
            except ValueError:
                base = " ← 元数据坏了"
        tag = "（基线）" if path.name == "v1" else ""
        print(f"{path.name}{tag}{base}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="策略快照与实验副本")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_snap = sub.add_parser("snapshot")
    p_snap.add_argument("--dest", default="v1")
    p_snap.add_argument("--force", action="store_true")
    p_snap.set_defaults(func=cmd_snapshot)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--dest", default="v1")
    p_verify.set_defaults(func=cmd_verify)
    p_new = sub.add_parser("new")
    p_new.add_argument("exp_id")
    p_new.add_argument("--base", default="v1")
    p_new.set_defaults(func=cmd_new)
    p_vexp = sub.add_parser("verify-exp", help="核对实验副本的拷贝有没有被手改")
    p_vexp.add_argument("exp_id")
    p_vexp.set_defaults(func=cmd_verify_exp)
    p_rebuild = sub.add_parser("rebuild-check", help="空壳目录重建自检（只读真实目录，在临时目录演练）")
    p_rebuild.add_argument("--exp", required=True)
    p_rebuild.add_argument("--root", default=None, help="仓库根（默认本仓库；测试/演练可指向影子目录）")
    p_rebuild.set_defaults(func=cmd_rebuild_check)
    sub.add_parser("list").set_defaults(func=cmd_list)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
