"""ops/report_selfproof.py — 生件自证合账：一条命令跑完所有带 --verify 的自动生件（q-780）

问题：`scripts/journal_push_proof_audit.py --verify` 能读回自己写的 md、逐行对读数，
但**没人一条命令去跑它**。各份生件各自「有 --verify」不等于「今天这份生件还对得上账」——
journal 持续追加，报告生成完就开始落后，下一次谁去核？这份合账就是那个固定入口。

做法（只读，不改任何别人的生件）：

1. 把 `data/logs/journal.jsonl` **快照**到临时目录（末尾没有换行的半行丢掉，
   正在追加写到一半时也能拿到一致快照）；
2. 按**本文件头登记的 REGISTRY** 逐份生件跑「重跑读数 + --verify」命令
   （生成器统一用 `--no-write --verify`：不重写别人的报告，只读回现有 md 对快照读数）；
3. 汇总：rc 0 = 全部与读数一致；1 = 有生件脱钩（点名文件与落后条数）；
   2 = 无注册件 / 生件缺表 / 生成器异常（判不了）。

判决口径（与 `journal_push_proof_audit.verify_report` 同源，不另立一套）：

- 生件里缺小标题或缺行 → 缺表（rc 2）；
- 生件里的数字 ≠ 快照读数 → 脱钩（rc 1），落后条数 = 读数 − 报告（负数表示报告超前）；
- 生成器退出码不是 0/1/2 → 判不了（按 rc 2 计，并写明生成器 rc）。

脱钩再分两种（q-798）——「报告过期」和「数字被改」不是一回事：

- **stale（报告过期）**：生件与**它自己声称的那一帧账本**重放出来的数字完全一致，
  只是那帧之后 journal 又长了（`lag > 0`）。此时点名「落后 N 条（读数快照｜journal 总行）」，
  动作是把生成器重跑一遍，谁也没改过数字。
- **drift（数字被改坏）**：按生件自报的行数截出账本前缀、重跑一次生成器，
  重放出来的表格数字与生件对不上——这才是报告里的数字被动过（或账本被重写）。
- 两处都坏 → 双报（status `stale_drift`），先说落后 N 条，再说哪几行数字对不上。

为什么必须重放而不是只看「表格数字 ≠ 当前快照」：journal 一直在追加，任何一份旧报告
的表格数字都会和当下读数不同（本次真机实测旧报告落后 238 行、6 行数字全变）。
把这种情况报成「脱钩」，等于每跑一次都误报——和 q-781 之前「rc=1 分不清过期与写错」是同一个坑。
rc 仍是 0/1/2（stale 也算 1：生件确实不能当今天的证据用），但文案与 status 分开。

已知但**不参与判决**的 --verify 脚本登记在 `GATE_ONLY`：它们的 `--verify` 校的是
输入快照/门禁/git 哈希，不读回 md 生件，硬塞进「生件对账」只会制造假警报。
不静默忽略——报告里单列一张表说明为什么没进 registry。

用法::

    python ops/report_selfproof.py                  # 快照 journal → 逐份验证 → 写 reports/report_selfproof_2026.md
    python ops/report_selfproof.py --json           # 机器读
    python ops/report_selfproof.py --no-write       # 只看不写
    python ops/report_selfproof.py --journal <path> # 换 journal（默认 data/logs/journal.jsonl）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = ROOT / "reports" / "report_selfproof_2026.md"


@dataclass(frozen=True)
class Entry:
    """一份「有读回自证」的自动生件。

    verify_args 里 `{journal}` 会被换成临时快照、`{report}` 换成生件路径；
    生成器必须支持 `--no-write --verify`（只读回现有 md，不重写），
    这样合账本身不会改动别人的报告。
    """

    key: str
    title: str
    script: str                  # 相对仓库根
    report: str                  # 相对仓库根
    verify_args: tuple[str, ...]
    lag_label: str = "push 记录"  # 判断「落后条数」优先看哪一行（q-798：快照行）
    lag_fallback: str | None = None  # 上一条行不存在时回退看哪一行
    frame_rx: str | None = None   # 从生件里读回「自称的那一帧账本行数」，用于重放区分 stale/drift


#: 首份 registry。只登记 `--verify` 会**读回 md 并对读数**的生件。
REGISTRY: tuple[Entry, ...] = (
    Entry(
        key="journal_push_proof",
        title="push 留痕完整性审计",
        script="scripts/journal_push_proof_audit.py",
        report="reports/journal_push_proof_audit_2026.md",
        verify_args=(
            "--journal", "{journal}",
            "--md-out", "{report}",
            "--no-write", "--verify",
        ),
        lag_label="journal 总行",
        lag_fallback="push 记录",
        frame_rx=r"读数快照：journal 总行 (?P<lines>\d+)",
    ),
)

#: 带 --verify 但不读回生件的脚本：登记为观察项，不参与「生件对账」判决。
GATE_ONLY: tuple[tuple[str, str], ...] = (
    ("ops/check_forward.py",
     "--verify 校验当日快照字段与条数（q-142/q-578），不写也不读 md 生件"),
    ("ops/done_evidence_audit.py",
     "--verify 用 git cat-file 解析 note 里引用的提交号，不读回自己的报告"),
    ("scripts/forward_bad_sample_fixtures.py",
     "--verify 造夹具并逐类跑两个真门禁，判的是门禁强弱，不是生件数字"),
    ("scripts/collect_compass_amv.py",
     "--verify-directory 校验导出目录的完整性与新鲜度，不读回 md"),
    ("ops/push_guard.py",
     "--verify-only 复算推送分支差异，不生成 md 生件"),
)

RX_MISMATCH = re.compile(
    r"VERIFY MISMATCH：(?P<table>[^｜\n]+)｜(?P<row>[^\n：]+)："
    r"报告 (?P<have>-?\d+) ≠ 读数 (?P<want>-?\d+)"
)
MISSING_PREFIX = "VERIFY MISSING："


def snapshot_journal(src: Path | str, dst: Path | str) -> dict[str, Any]:
    """把 journal 复制成一致快照：末尾没有换行的半行丢弃（并发追加常写到一半）。

    返回 {src, dst, bytes, lines}。仅读源文件，不改任何东西。
    """
    src, dst = Path(src), Path(dst)
    data = src.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n")
        data = data[: cut + 1] if cut >= 0 else b""
    dst.write_bytes(data)
    return {"src": str(src), "dst": str(dst), "bytes": len(data),
            "lines": data.count(b"\n")}


def parse_verify_output(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """从生成器的 --verify 输出里拆出 (脱钩行, 缺表/缺行原因)。

    只认 `journal_push_proof_audit` 那套固定口径，不猜别的文案：
    - `VERIFY MISMATCH：<表>｜<行>：报告 X ≠ 读数 Y`
    - `VERIFY MISSING：...`
    """
    issues: list[dict[str, Any]] = []
    missing: list[str] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = RX_MISMATCH.search(line)
        if m:
            have, want = int(m.group("have")), int(m.group("want"))
            issues.append({
                "table": m.group("table").strip(),
                "row": m.group("row").strip(),
                "have": have,
                "want": want,
                "lag": want - have,      # 正 = 报告落后；负 = 报告超前
            })
        elif line.startswith(MISSING_PREFIX):
            missing.append(line[len(MISSING_PREFIX):].strip())
    return issues, missing


def parse_claimed_frame(text: str, entry: "Entry") -> int | None:
    """从生件里读回它自称的账本行数（`读数快照：journal 总行 X`）。没有就返回 None。"""
    if not entry.frame_rx:
        return None
    m = re.search(entry.frame_rx, str(text or ""))
    return int(m.group("lines")) if m else None


def prefix_journal(src: Path | str, lines: int, dst: Path | str) -> Path:
    """截出 journal 的前 `lines` 个物理行，写到 dst（只读源文件）。

    用于「按生件自报的帧重放一次」：账本是只追加的，前缀稳定不变，
    所以重放出来的表格数字若与生件不同，只能是生件被动过，不是它过期。
    """
    data = Path(src).read_bytes()
    parts = data.decode("utf-8-sig", errors="replace").splitlines()
    keep = max(0, min(lines, len(parts)))
    body = "\n".join(parts[:keep])
    if keep:
        body += "\n"
    out = Path(dst)
    out.write_text(body, encoding="utf-8")
    return out


def parse_table_ints(text: str) -> dict[tuple[str, str], int]:
    """把 md 里所有 `| 标签 | 数字 | …` 行收成 {("小标题","标签"): 第一个整数}。

    只取第二格能读出整数的行；表头/分隔行/文字格自动跳过。
    比较 stale/drift 时只对这张数字表，不碰时间戳与措辞。
    """
    out: dict[tuple[str, str], int] = {}
    section = ""
    for raw in str(text or "").splitlines():
        s = raw.strip()
        if s.startswith("## "):
            section = s[3:].strip()
            continue
        if not s.startswith("|") or s.startswith("|---"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2:
            continue
        label = cells[0].strip("*` ")
        m = re.search(r"-?\d+", cells[1].replace(",", ""))
        if label and m:
            out[(section, label)] = int(m.group(0))
    return out


def replay_tables(entry: "Entry", journal: Path | str, frame: int, *,
                  python: str | None = None, root: Path | str | None = None,
                  tmpdir: Path) -> dict[tuple[str, str], int] | None:
    """按生件自报的帧截 journal 前缀，重跑生成器到临时 md，读回它的数字表。

    返回 None 表示重放失败（生成器 rc 非 0/1/2、没写出 md），此时只能退回
    「表格数字 ≠ 当前读数即脱钩」的保守判法，并在结果里标注。
    """
    root = Path(root or ROOT)
    pre = prefix_journal(journal, frame, tmpdir / "frame.jsonl")
    md_out = tmpdir / "frame.md"
    cmd = [python or sys.executable, str(root / entry.script)]
    for arg in entry.verify_args:
        if arg in ("--no-write", "--verify"):
            continue
        cmd.append(arg.format(journal=str(pre), report=str(md_out)))
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=_subprocess_env())
    if proc.returncode not in (0, 1, 2) or not md_out.exists():
        return None
    return parse_table_ints(md_out.read_text(encoding="utf-8", errors="replace"))


def pick_lag(issues: Sequence[dict[str, Any]], entry: "Entry") -> tuple[int | None, str | None]:
    """落后条数：先取 entry.lag_label 那行，没有再回退 entry.lag_fallback（q-798）。

    返回 (lag, row)。负数是报告超前（或报告自称的帧比现在还多，本身可疑）。
    """
    for label in (entry.lag_label, entry.lag_fallback):
        if not label:
            continue
        for i in issues:
            if i["row"] == label:
                return i["lag"], i["row"]
    return None, None


def classify(rc: int, issues: Sequence[dict[str, Any]], lag: int | None,
             tables_consistent: bool | None) -> str:
    """把 rc + 重放结果归一成 ok / stale / drift / stale_drift / unjudgeable（q-798）。

    - 重放成功：表格数字与「自报帧重放」一致 → 没人改过数字；落后 → stale，不落后 → ok。
      不一致 → drift（落后也一起报 → stale_drift）。
    - 重放失败（tables_consistent is None）：退回保守判法——表内任何一行不等就算 drift。
    - 快照的「有效行/字节」对不上（末行写半 / 账本被重写）不体现在数字表里，
      单独算 drift，否则会漏。
    """
    if rc == 2:
        return "unjudgeable"
    if rc == 0:
        return "ok"
    snap_rows = [i for i in issues if i["table"] == "读数快照"]
    other_rows = [i for i in issues if i["table"] != "读数快照"]
    snapshot_rewritten = any(i["row"] != "journal 总行" for i in snap_rows)
    if tables_consistent is None:
        numbers_bad = bool(other_rows)
    else:
        numbers_bad = not tables_consistent
    numbers_bad = numbers_bad or snapshot_rewritten
    stale = lag is not None and lag != 0
    if numbers_bad:
        return "stale_drift" if stale else "drift"
    return "stale" if stale else "ok"


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def check_entry(entry: Entry, journal: Path | str, *, python: str | None = None,
                root: Path | str | None = None,
                report: Path | str | None = None) -> dict[str, Any]:
    """跑一份生件的「重跑 + --verify」，返回结构化结果（不改任何文件）。

    rc 归一：0 一致 / 1 脱钩 / 2 缺表或缺报告 / 生成器异常一律按 2（判不了）。
    """
    root = Path(root or ROOT)
    journal = Path(journal)
    report_path = Path(report or root / entry.report)
    cmd = [python or sys.executable, str(root / entry.script)]
    for arg in entry.verify_args:
        cmd.append(arg.format(journal=str(journal), report=str(report_path)))
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=_subprocess_env())
    issues, missing = parse_verify_output((proc.stdout or "") + "\n" + (proc.stderr or ""))
    raw_rc = proc.returncode
    rc = raw_rc if raw_rc in (0, 1, 2) else 2
    lag, lag_row = pick_lag(issues, entry)
    tables_consistent: bool | None = None
    replayed = None
    old_text = ""
    if rc == 1:
        try:
            old_text = report_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            old_text = ""
        frame = parse_claimed_frame(old_text, entry)
        if frame is not None:
            # 生件自己写清了「读的是第几行」——落后就按它算，别回退到 push 记录：
            # push 记录那行也会因为改坏而对不上，拿它算落后会把「改坏」误报成「过期」。
            now_lines = len(Path(journal).read_bytes()
                            .decode("utf-8-sig", errors="replace").splitlines())
            lag, lag_row = now_lines - frame, entry.lag_label
        with tempfile.TemporaryDirectory(prefix="report_selfproof_frame_") as tmp:
            if frame is not None:
                fresh = replay_tables(entry, journal, frame, python=python, root=root,
                                      tmpdir=Path(tmp))
                if fresh is not None:
                    replayed = frame
                    tables_consistent = parse_table_ints(old_text) == fresh
        status = classify(rc, issues, lag, tables_consistent)
    else:
        status = classify(rc, issues, lag, None)
    tail = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
    try:
        shown = report_path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        shown = report_path.as_posix()
    return {
        "key": entry.key,
        "title": entry.title,
        "script": entry.script,
        "report": shown,
        "rc": rc,
        "raw_rc": raw_rc,
        "status": status,
        "issues": issues,
        "missing": missing,
        "lag": lag,
        "lag_row": lag_row,
        "replayed_frame": replayed,
        "tables_consistent": tables_consistent,
        "tail": tail[-1] if tail else "",
    }


def aggregate(entries: Sequence[Entry], journal: Path | str, *, python: str | None = None,
              root: Path | str | None = None) -> dict[str, Any]:
    """逐份检查并汇总：2 优先（判不了 > 脱钩 > 一致）。"""
    if not entries:
        return {"rc": 2, "reason": "无注册件（REGISTRY 为空）", "results": []}
    results = [check_entry(e, journal, python=python, root=root) for e in entries]
    if any(r["rc"] == 2 for r in results):
        rc = 2
    elif any(r["rc"] == 1 for r in results):
        rc = 1
    else:
        rc = 0
    statuses = [r["status"] for r in results]
    if rc == 2:
        reason = "有生件缺表/判不了"
    elif rc == 1 and any(s in ("drift", "stale_drift") for s in statuses):
        reason = "有生件脱钩"
    elif rc == 1:
        reason = "有生件过期（重跑生成器即可）"
    else:
        reason = "全部与读数一致"
    return {"rc": rc, "reason": reason, "results": results}


def _lag_phrase(issue: dict[str, Any]) -> str:
    lag = issue["lag"]
    if lag > 0:
        return f"落后 {lag} 条"
    if lag < 0:
        return f"超前 {abs(lag)} 条"
    return "相等"


def _entry_one_liner(r: dict[str, Any]) -> str:
    if r["status"] == "ok":
        return f"{r['report']}：与快照读数一致。"
    if r["status"] == "unjudgeable":
        reasons = "；".join(r["missing"]) or "生成器 rc 非 0/1/2"
        return f"{r['report']}：判不了（{reasons}）。"
    lag = r["lag"]
    lag_phrase = ("—" if lag is None else
                  (f"落后 {lag} 条" if lag > 0 else f"超前 {abs(lag)} 条" if lag < 0 else "相等"))
    lag_row = r.get("lag_row") or "读数"
    drift_parts = "、".join(f"{i['table']}｜{i['row']} {_lag_phrase(i)}"
                            f"（报告 {i['have']} / 读数 {i['want']}）" for i in r["issues"])
    if r["status"] == "stale":
        return (f"{r['report']}：报告过期——读数快照｜{lag_row} {lag_phrase}"
                f"（表格数字与自报帧重放一致，没人改过数字），重跑生成器即可。")
    if r["status"] == "stale_drift":
        return (f"{r['report']}：两处都坏——读数快照｜{lag_row} {lag_phrase}"
                f"（报告过期），且表格数字被改：{drift_parts}。重跑生成器后再核。")
    return f"{r['report']}：脱钩，表格数字被改（{drift_parts}）。"


def render(res: dict[str, Any], snap: dict[str, Any], now: str) -> str:
    lines = [
        "# 生件自证合账：一条命令跑完所有带 --verify 的自动生件（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/report_selfproof.py`",
        f"> 生成时间：{now}｜journal 快照：`{snap['lines']}` 行 / {snap['bytes']} 字节"
        f"（源 `{Path(snap['src']).as_posix()}`）",
        "> 只读：不改任何别人的生件；`--no-write --verify` 只读回现有 md 对快照读数。",
        "",
        "## 一句话",
        "",
        f"- 判决 rc={res['rc']}：{res['reason']}。注册生件 {len(res['results'])} 份。",
    ]
    for r in res["results"]:
        lines.append(f"- {_entry_one_liner(r)}")
    lines += [
        "",
        "## 判决口径",
        "",
        "- **快照**：先把 journal 复制到临时目录再逐份跑，末尾无换行的半行丢弃——"
        "否则并发追加时每份读数都可能落在不同的时点，合账本身变成新的漂移源。",
        "- **rc 0**：生件里的数字全部等于快照读数；**rc 1**：至少一行不等（脱钩），"
        "落后条数 = 读数 − 报告（负数 = 报告超前）；**rc 2**：缺表/缺行/生件不存在/"
        "生成器异常，判不了。",
        "- **stale 与 drift 分开（q-798）**：rc 1 里「报告过期」和「数字被改」不是一回事。"
        "按生件自报的行数截出账本前缀、重跑一次生成器：重放数字与生件一致 → **stale**"
        "（落后 N 条，重跑生成器即可）；不一致 → **drift**（表格数字被动过）；"
        "落后且数字也不一致 → **stale_drift** 双报。"
        "旧口径只看「表格数字 ≠ 当前快照」，journal 一追加就全报脱钩（本次实测旧报告落后 "
        "238 行、6 行数字全变，全是过期不是写错）。",
        "- **落后条数取哪一行（q-798）**：先取「读数快照｜journal 总行」，"
        "没有该行再回退「push 记录」——快照行才是「这份报告读的是哪一帧账本」的真值。",
        "- **只读**：生成器一律 `--no-write --verify`，不重写生件——发现脱钩后"
        "由人决定何时重跑生成器，合账不替别人改账。",
        "",
        "## 逐份结果",
        "",
        "状态：`ok` 一致 / `stale` 报告过期（重跑生成器）/ `drift` 表格数字被改 / "
        "`stale_drift` 两处都坏 / `unjudgeable` 判不了。",
        "",
        "| 生件 | 生成脚本 | 状态 | 落后条数（行） |",
        "|---|---|---|---|",
    ]
    for r in res["results"]:
        lag = "—" if r["lag"] is None else (f"{r['lag']:+d}" if r["lag"] else "0")
        lines.append(f"| `{r['report']}` | `{r['script']}` | {r['status']} | {lag} |")
    lines += ["", "### 明细", ""]
    if not res["results"]:
        lines.append("- 无注册件。")
    for r in res["results"]:
        if r["status"] == "unjudgeable":
            lines.append(f"- `{r['report']}`：判不了（生成器 rc={r['raw_rc']}）。")
            for msg in r["missing"]:
                lines.append(f"  - {msg}")
            continue
        if r["status"] == "ok":
            lines += [f"- `{r['report']}`：一致。{r['tail']}"]
            continue
        if r["status"] in ("stale", "stale_drift"):
            frame = r.get("replayed_frame")
            lines.append(f"- `{r['report']}`：**报告过期**——{r['lag_row']} 落后 {r['lag']} 条"
                         + (f"（按自报帧 {frame} 重放，表格数字一致）" if frame and r["tables_consistent"]
                            else "") + "，重跑生成器即可。")
            if r["status"] == "stale_drift":
                lines.append("  - 同时表格数字与自报帧重放不一致（数字被动过）：")
                for i in r["issues"]:
                    if i["table"] == "读数快照":
                        continue
                    lines.append(f"  - {i['table']}｜{i['row']}：{_lag_phrase(i)}"
                                 f"（报告 {i['have']} / 读数 {i['want']}）")
            continue
        lines.append(f"- `{r['report']}`：**表格数字被改**（与自报帧重放不一致）。")
        for i in r["issues"]:
            lines.append(f"  - {i['table']}｜{i['row']}：{_lag_phrase(i)}"
                         f"（报告 {i['have']} / 读数 {i['want']}）")
    lines += [
        "",
        "## 未进 registry 的 --verify 脚本（观察项，不参与判决）",
        "",
        "| 脚本 | 为什么不能算「生件对账」 |",
        "|---|---|",
    ]
    lines += [f"| `{p}` | {why} |" for p, why in GATE_ONLY]
    lines += [
        "",
        "`--verify` 存在只说明脚本能自证**输入**，不说明它写过的那份 md 还对得上读数。"
        "要进 registry，必须同时满足两条：生成一份可读的 md 生件 + `--verify` 会读回该 md 并与读数逐行比。",
        "",
        "## 复现",
        "",
        "```",
        "python ops/report_selfproof.py                 # 快照 + 逐份验证 + 写报告",
        "python ops/report_selfproof.py --no-write      # 只打印，不写报告",
        "python ops/report_selfproof.py --json          # 机器读",
        "```",
        "",
        "## 局限",
        "",
        "- 只覆盖「读回自证」这一类生件；门禁型 `--verify`（快照字段、git 哈希、夹具门禁）"
        "不在此账，列在观察项里，不静默略过。",
        "- 合账只判「生件与当下读数是否一致」，不修生件：脱钩后要不要重跑由下一次生成决定。",
        "- journal 快照丢弃末尾半行属于保守口径：极少数情况下最后一条记录要等下一轮才进账。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生件自证合账（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--python", default=None, help="跑生成器的解释器（默认当前解释器）")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="report_selfproof_") as tmp:
        snap = snapshot_journal(args.journal, Path(tmp) / "journal.snapshot.jsonl")
        res = aggregate(REGISTRY, snap["dst"], python=args.python, root=ROOT)

    if args.json:
        print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1))
        return res["rc"]

    for r in res["results"]:
        print(f"[{r['status']}] {_entry_one_liner(r)}")
    print(f"合账 rc={res['rc']}：{res['reason']}（注册 {len(res['results'])} 份，"
          f"快照 {snap['lines']} 行）")

    if not args.no_write:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        Path(args.md_out).write_text(render(res, snap, now), encoding="utf-8")
        print(f"写入 {args.md_out}")
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
