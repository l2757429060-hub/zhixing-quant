"""done 完成备注的证据强度审计（q-598）：559 条 done 里，多少只有结论、没有可核验证据。

为什么需要它：`queue.py done --note` 是唯一一条「任务真的做完了」的人工承诺。
但 8 路并行之后，note 的写法从「提交 8f95650，27 passed」退化成「已修复/已收尾/自检通过」时，
队列看板上 559 条全绿，事后却没有任何一条能反查「改了哪个文件、测试跑没跑、推没推」。
本脚本只读两份落盘件，不改队列、不跑 pytest：

- `ops/queue.json`：每条 done 的最终 note（`status=done`）
- `data/logs/journal.jsonl`：收口当时写下的 detail（note 后来被覆盖时，这里可能还留着强证据）

四个证据口径（写死在 `classify()` 里，报告与单测共用）：

1. **提交号**：7~40 位十六进制 token，且同时含数字与 a-f 字母（排除 20261205 这类纯日期）。
2. **测试证据**：`N passed` / `N 单测` / `pytest` + 绿 / `rc=N` / `exit=N`。
3. **文件证据**：note 里点了具体路径（`reports/`、`tests/`、`scripts/`……）。
4. **数字证据**：bp / pp / % / 条 等量化。

分档：
- 强：提交号 + 测试证据（能定位改动、能证明跑过）
- 中：提交号或测试证据只有一样，或有文件+数字
- 弱：以上全无（只有结论措辞）
- 空：note 为空或只有空白

`--verify` 会用 `git cat-file --batch-check` 把引用到的提交号逐个解析，
数出「写了 hash 但仓库里查不到」的条数——比「有没有写」更硬的一层。

用法：
    python ops/done_evidence_audit.py                    # 全量，写 reports/done_evidence_audit_2026.md
    python ops/done_evidence_audit.py --since 2026-12-07 # 只看某天之后收口的
    python ops/done_evidence_audit.py --json             # 只为程序读
    python ops/done_evidence_audit.py --no-report --verify
    python ops/done_evidence_audit.py --gate 0.2         # 弱备注占比超 20% 时 rc=1
退出码：0 = 正常（或未触发 gate）；1 = 弱备注占比超 --gate；2 = 读不到 queue.json。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date as Date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = REPO_ROOT / "ops" / "queue.json"
JOURNAL_PATH = REPO_ROOT / "data" / "logs" / "journal.jsonl"
REPORT_PATH = REPO_ROOT / "reports" / "done_evidence_audit_2026.md"

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", REPO_ROOT / "ops" / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD

# 十六进制 token：7~40 位，前后不能再接字母数字；必须「含数字且含 a-f 字母」，
# 否则 20261205（纯日期）和 deadbeef（纯字母）都会被误当成提交号。
_HEX = re.compile(r"(?<![0-9A-Za-z_])([0-9a-f]{7,40})(?![0-9A-Za-z_])", re.I)
# 带数字的测试证据：passed / 单测 / collected / rc / exit。没有数字的「有单测」另算 claim。
_TEST = re.compile(
    r"(\d+\s*(?:例\s*)?(?:passed|failed|skipped|errors?|collected|单测|个单测|测试|tests?))"
    r"|(passed\s*/\s*\d+)"
    r"|((?:failures?|passed|collected)\s*[:=]?\s*\d+)"
    r"|(rc\s*[:=]\s*-?\d+)"
    r"|(exit\s*[:=]?\s*(?:code\s*)?-?\d+)",
    re.I,
)
# 只有「跑过/存在」的定性说法，没有数字：能算证据线索，但不能单独撑到「强」。
_TEST_CLAIM = re.compile(r"单测覆盖|有单测|单测通过|测试通过|回放通过|全绿|green|pytest", re.I)
_ARTIFACT = re.compile(
    r"(?<![0-9A-Za-z_.])"
    r"(ops|tests|scripts|reports|research|tools|core|backtest|pipeline|data|docs|strategy_lab)"
    r"/[^\s，。；、（）()\"'`]*",
    re.I,
)
_NUMBER = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:bp|pp|%|倍|条|项|次|天|交易日|行|例|MB|GB|文件))", re.I)


def _looks_like_commit(token: str) -> bool:
    """纯数字（日期/ID）或纯字母都不算；缩写 7 位起。"""
    low = token.lower()
    return bool(re.search(r"[0-9]", low) and re.search(r"[a-f]", low))


def classify(note: str) -> dict:
    """把一条 note 拆成四类证据。返回 {"commit": [...], "test": [...], "artifact": [...],
    "number": [...], "grade": "strong|medium|weak|empty"}。"""
    text = (note or "").strip()
    if not text:
        return {"commit": [], "test": [], "artifact": [], "number": [],
                "test_claim": [], "grade": "empty"}
    commits = sorted({m.group(1) for m in _HEX.finditer(text) if _looks_like_commit(m.group(1))})
    tests = [m.group(0).strip() for m in _TEST.finditer(text)]
    claims = sorted({m.group(0) for m in _TEST_CLAIM.finditer(text)})
    artifacts = sorted({m.group(0) for m in _ARTIFACT.finditer(text)})
    numbers = [m.group(1).strip() for m in _NUMBER.finditer(text)]
    if commits and tests:
        grade = "strong"
    elif commits or tests or (artifacts and numbers) or claims:
        grade = "medium"
    else:
        grade = "weak"
    return {"commit": commits, "test": tests, "artifact": artifacts,
            "number": numbers, "test_claim": claims, "grade": grade}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(path: Path) -> tuple[list[dict], int]:
    """坏行只计数不抛：并发追加实测会把一行劈成两半，审计统计的是备注质量，不是文件完整性。"""
    rows: list[dict] = []
    bad = 0
    if not path.is_file():
        return rows, bad
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            bad += 1
    return rows, bad


def _journal_done_details(rows: list[dict]) -> dict[str, str]:
    """task -> 最后一次 done 的 detail（按 ts 覆盖）。"""
    latest: dict[str, tuple[str, str]] = {}
    for row in rows:
        if str(row.get("action", "")).lower() not in ("done", "task_done"):
            continue
        target = str(row.get("target") or row.get("task") or "")
        if not target:
            continue
        ts = str(row.get("ts") or "")
        detail = str(row.get("detail") or "")
        if target not in latest or ts >= latest[target][0]:
            latest[target] = (ts, detail)
    return {k: v[1] for k, v in latest.items()}


def verify_commits(hashes: list[str]) -> dict:
    """git cat-file --batch-check 批量解析；返回 {"resolved": [...], "missing": [...],
    "not_commit": [...]}。"""
    result = {"resolved": [], "missing": [], "not_commit": []}
    if not hashes:
        return result
    try:
        proc = _proc().run(
            ["git", "-C", str(REPO_ROOT), "cat-file", "--batch-check"],
            input="\n".join(hashes) + "\n",
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return result
    if proc.returncode != 0:
        return result
    lines = proc.stdout.splitlines()
    for token, line in zip(hashes, lines):
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "missing":
            result["missing"].append(token)
        elif len(parts) >= 2 and parts[1] == "commit":
            result["resolved"].append(token)
        elif len(parts) >= 2:
            result["not_commit"].append(token)
        else:
            result["missing"].append(token)
    return result


def audit(queue_items: list[dict], journal_rows: list[dict] | None = None,
          since: str | None = None, verify: bool = False) -> dict:
    """纯函数：给定 queue items（和可选 journal 行）算出分档统计。"""
    done = [it for it in queue_items if str(it.get("status")) == "done"]
    if since:
        done = [it for it in done if str(it.get("closed_at") or "") >= since]
    details = _journal_done_details(journal_rows or [])
    grades: Counter[str] = Counter()
    by_id: dict[str, dict] = {}
    weak: list[dict] = []
    recovered: list[dict] = []
    all_hashes: set[str] = set()
    by_day: dict[str, Counter] = defaultdict(Counter)

    for it in done:
        qid = str(it.get("id") or "?")
        note = str(it.get("note") or "")
        cls = classify(note)
        grades[cls["grade"]] += 1
        day = str(it.get("closed_at") or "")[:10] or "unknown"
        by_day[day][cls["grade"]] += 1
        all_hashes.update(cls["commit"])
        by_id[qid] = {"grade": cls["grade"], "commit": cls["commit"],
                      "test": cls["test"], "artifacts": cls["artifact"]}
        row = {"id": qid, "title": str(it.get("title") or "")[:60],
               "closed_at": str(it.get("closed_at") or ""),
               "note": re.sub(r"\s+", " ", note)[:140]}
        if cls["grade"] in ("weak", "empty"):
            weak.append(row)
            # note 被改写过时 journal 里可能留着更强的版本：单独数，不算「补写」只是可反查
            jdetail = details.get(qid) or ""
            if jdetail and classify(jdetail)["grade"] not in ("weak", "empty"):
                recovered.append({**row, "journal_grade": classify(jdetail)["grade"]})

    total = sum(grades.values())
    weak_n = grades["weak"] + grades["empty"]
    payload = {
        "total_done": total,
        "grades": dict(grades),
        "weak_share": round(weak_n / total, 3) if total else 0.0,
        "by_day": {k: dict(v) for k, v in sorted(by_day.items())},
        "weak_items": weak,
        "weak_recoverable_in_journal": recovered,
        "by_id": by_id,
    }
    if verify:
        payload["commit_verify"] = verify_commits(sorted(all_hashes))
    return payload


def format_text(payload: dict) -> str:
    g = payload["grades"]
    total = payload["total_done"]
    lines = [
        f"done 备注 {total} 条：强 {g.get('strong', 0)} / 中 {g.get('medium', 0)} "
        f"/ 弱 {g.get('weak', 0)} / 空 {g.get('empty', 0)}",
        f"只有结论、无提交号/无 rc·测试数：{payload['weak_share'] * 100:.1f}%"
        f"（{g.get('weak', 0) + g.get('empty', 0)} 条，其中空备注 {g.get('empty', 0)}）",
    ]
    if payload["weak_recoverable_in_journal"]:
        lines.append(f"其中 {len(payload['weak_recoverable_in_journal'])} 条在 journal 收口 detail 里还能查到强证据"
                     "（note 被改写过，不是没证据）")
    cv = payload.get("commit_verify")
    if cv:
        lines.append(f"引用 hash {len(cv['resolved']) + len(cv['missing']) + len(cv['not_commit'])} 个："
                     f"解析到 commit {len(cv['resolved'])}、"
                     f"tree/blob 内容指纹 {len(cv['not_commit'])}、"
                     f"查不到 {len(cv['missing'])}")
        if cv["missing"]:
            lines.append(f"查不到的样例：{cv['missing'][:6]}")
    if payload["weak_items"]:
        lines.append("")
        lines.append("弱备注样例（id｜收口时间｜note）：")
        for row in payload["weak_items"][:8]:
            lines.append(f"- {row['id']}｜{row['closed_at'][:16]}｜{row['note'][:100]}")
    return "\n".join(lines)


def write_report(payload: dict, path: Path) -> None:
    g = payload["grades"]
    total = payload["total_done"]
    md = [
        "# done 备注证据强度审计（2026-12-07，q-598）",
        "",
        "> 只读：数据来自 `ops/queue.json`（done 的最终 note）与 `data/logs/journal.jsonl`（收口当时的 detail）。",
        "> 不改队列、不改报告、不跑测试。",
        "",
        "## 结论",
        "",
        f"- 已收口任务 **{total}** 条：强 {g.get('strong', 0)}、中 {g.get('medium', 0)}、"
        f"弱 {g.get('weak', 0)}、空 {g.get('empty', 0)}。",
        f"- **只有结论、没有提交号也没有 rc/测试数：{g.get('weak', 0) + g.get('empty', 0)} 条"
        f"（{payload['weak_share'] * 100:.1f}%）**，其中空备注 {g.get('empty', 0)} 条。",
        f"- 其中 {len(payload['weak_recoverable_in_journal'])} 条能在 journal 的 done detail 里"
        "反查到强证据（note 被后来的覆盖写冲掉了）；剩下的确实只有一句结论。",
        "",
        "## 口径",
        "",
        "| 证据 | 判据 |",
        "| --- | --- |",
        "| 提交号 | 7~40 位十六进制且同时含数字与 a-f 字母（`20261205`、`deadbeef` 不算） |",
        "| 测试证据 | `N passed` / `N 单测` / `pytest` 绿 / `rc=N` / `exit=N` |",
        "| 文件证据 | note 里出现 `reports/…`、`tests/…` 等具体路径 |",
        "| 数字证据 | bp / pp / % / 条 等量化 |",
        "",
        "分档：强 = 提交号 + 测试证据；中 = 二者之一，或有文件+数字；弱 = 全无；空 = 空备注。",
        "",
    ]
    cv = payload.get("commit_verify")
    if cv:
        md += ["## hash 核验（git cat-file）", "",
               f"- 解析到 commit：{len(cv['resolved'])} 个",
               f"- tree/blob（内容指纹，不是提交）：{len(cv['not_commit'])} 个 {cv['not_commit'][:10]}",
               f"- 仓库里查不到：{len(cv['missing'])} 个 {cv['missing'][:10]}",
               "  查不到不一定是写错：远端重写/worktree 丢弃后，旧 hash 只留在备注里、本仓已无对象。",
               ""]
    md += ["## 按收口日分布", "", "| 日期 | 强 | 中 | 弱 | 空 |", "| --- | --- | --- | --- | --- |"]
    for day, counts in payload["by_day"].items():
        md.append(f"| {day} | {counts.get('strong', 0)} | {counts.get('medium', 0)} | "
                  f"{counts.get('weak', 0)} | {counts.get('empty', 0)} |")
    md += ["", "## 弱备注清单（全部）", "", "| 任务 | 收口 | note |", "| --- | --- | --- |"]
    for row in payload["weak_items"]:
        note = row["note"].replace("|", "\\|")
        md.append(f"| {row['id']} | {row['closed_at'][:16]} | {note} |")
    md += ["", "## 可执行的下一步", "",
           "- `queue.py done --note` 模板固定三段：`改了什么文件` + `验证命令与 rc/测试数` + `提交号/推送目标`；",
           "  审计用本脚本按周跑一次，弱占比当「协作质量」指标，不降级成日报赞美。",
           "- 弱备注里的历史任务不回填（历史报告不改）；只对未收口的 pending 生效。"]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="done 备注证据强度审计（只读）")
    ap.add_argument("--queue", default=str(QUEUE_PATH))
    ap.add_argument("--journal", default=str(JOURNAL_PATH))
    ap.add_argument("--report", default=str(REPORT_PATH))
    ap.add_argument("--since", help="只看 closed_at >= 该日期（YYYY-MM-DD）")
    ap.add_argument("--verify", action="store_true", help="用 git cat-file 核验引用的提交号")
    ap.add_argument("--gate", type=float, help="弱备注占比超过该值（0~1）时 rc=1")
    ap.add_argument("--json", action="store_true", help="输出 JSON（含 weak_items 全量）")
    ap.add_argument("--no-report", action="store_true", help="不写报告文件")
    args = ap.parse_args(argv)

    data = _read_json(Path(args.queue))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        print(f"[ERR] 读不到队列：{args.queue}", file=sys.stderr)
        return 2
    if args.since:
        try:
            Date.fromisoformat(args.since)
        except ValueError:
            print(f"[ERR] --since 不是 YYYY-MM-DD：{args.since}", file=sys.stderr)
            return 2
    rows, bad = _read_jsonl(Path(args.journal))
    payload = audit(data["items"], rows, since=args.since, verify=args.verify)
    payload["journal_bad_lines"] = bad

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        print(format_text(payload))
        if bad:
            print(f"（journal 有 {bad} 行坏行，已跳过）")
    if not args.no_report:
        write_report(payload, Path(args.report))
        if not args.json:
            print(f"报告：{args.report}")
    if args.gate is not None and payload["total_done"]:
        return 1 if payload["weak_share"] > args.gate else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
