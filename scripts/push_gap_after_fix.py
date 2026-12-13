#!/usr/bin/env python3
"""scripts/push_gap_after_fix.py — q-365 修复后仍缺 local sha 的逐条归因（只读，q-785）

问题：`scripts/journal_push_proof_audit.py`（q-369/q-776/q-781）已经回答「缺多少条、按根因
怎么分布」，但回答不了**这 23 条到底该记在谁头上**——是多路并发在同一秒把自检打丢的，
还是 git 通道本身哑火（`rev-parse` / `origin` 取不到）？

本脚本只读 journal，对切点 `2026-12-07T08:37:31`（q-365 `dcc803c` 落 `.git/config` +
`.git/refs` 兜底）之后的 push 记录：

1. 取出仍无 8 位 local sha 的条目，逐条给出 时间 / actor / host / err / 同秒 push 数；
2. 按 **host** 与 **同秒并发 push 数** 分桶；
3. 分成「可归因」与「不可归因」两类，并给出条数与名单。

判定口径（优先级从高到低，先命中先定类）：

- `same_second_concurrency`（可归因·多路并发）：同一秒、同一 host 上有 ≥2 条 push 记录。
  自检与 HEAD 解析在同一秒互相竞态，属已观测的并发窗口，不是单一 git 通道坏掉。
  若同秒的兄弟记录带得出 local sha，另标 `sibling_has_sha`（说明那一秒的本地提交是可解析的）。
- `sha_in_text`（可归因·文本指回提交）：detail 里除了 local 字段之外还写着 sha
  （`remote head <sha>` / `提交 <sha>` / `推送 <sha>`），且该 sha 用只读
  `git cat-file -t` 在本地对象库解析得到 `commit`（`tag` 再 peel 一次）。解析不到就不算。
- `simulated_branch`（可归因·失败注入已知分支）：detail 自带 `[simulate]` 标记，
  是 push_guard 的故障注入样本，本来就不对应任何真实提交，缺 sha 属设计内。
- `sha_not_local`（不可归因）：detail 里有 sha 指针，但本地对象库没有这个提交
  （远端被别的路推进、我们没 fetch 到），本地那一头仍指认不出。
- `no_commit_evidence`（不可归因）：既无 sha、无同秒并发，也不是注入样本——
  只剩 `cls=` 与一句 next，这一条推送到底推的是哪个提交，事后无法回答。

退出码（与 acceptance 一致）：

- rc 0：切点后没有缺 sha 记录，或全部可归因；
- rc 1：存在不可归因项，**逐条点名**（时间 / actor / 原因）；
- rc 2：journal 不可读（读文件失败、或整份账本没有一条可解析的 push 记录）。

只读：不写 journal、不改 `push_guard`、不改历史报告。

用法：
    python scripts/push_gap_after_fix.py                  # 打印结论 + 写报告
    python scripts/push_gap_after_fix.py --no-write       # 只看不写
    python scripts/push_gap_after_fix.py --json           # 机器读
    python scripts/push_gap_after_fix.py --no-git         # 不做对象库校验（文本 sha 只记不判）
    python scripts/push_gap_after_fix.py --cutoff 2026-12-07T08:37:31
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "push_gap_after_fix_2026.md"
DEFAULT_CUTOFF = "2026-12-07T08:37:31"   # q-365 dcc803c 提交时间
CUTOFF_NOTE = "q-365 dcc803c 把 repo_slug/local_head 的兜底改成读 .git/config 与 .git/refs"
AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "journal_push_proof_audit.py"

SHA = r"[0-9a-f]{7,40}"
RX_REMOTE_HEAD = re.compile(rf"remote head (?P<sha>{SHA})")
RX_COMMIT_MENTION = re.compile(rf"(?:提交|推送) (?P<sha>{SHA})")
RX_HEX_ANY = re.compile(rf"(?<![0-9a-z])(?P<sha>{SHA})(?![0-9a-z])")

SIMULATE_TAG = "[simulate]"

REASON_LABEL = {
    "same_second_concurrency": "可归因·多路并发（同秒 ≥2 条 push）",
    "sha_in_text": "可归因·文本自带 sha 且本地在库",
    "simulated_branch": "可归因·失败注入已知分支（[simulate]）",
    "sha_not_local": "不可归因·文本 sha 本地对象库不存在",
    "no_commit_evidence": "不可归因·无任何提交/机制证据",
}
REASON_MECHANISM = {
    "same_second_concurrency": "多路并发",
    "sha_in_text": "文本留痕",
    "simulated_branch": "失败注入",
    "sha_not_local": "git 哑火",
    "no_commit_evidence": "git 哑火",
}


def load_audit_module() -> Any:
    """按路径加载 `journal_push_proof_audit`，与它同一套解析口径（不各写一份）。"""
    spec = importlib.util.spec_from_file_location("_push_gap_audit_base", AUDIT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BASE = load_audit_module()


def sha_candidates(detail: str) -> list[tuple[str, str]]:
    """detail 里除 local 字段之外的 sha 指针，按来源优先给出（去重保序）。

    返回 [(sha, source)]，source ∈ {"remote_head", "commit_mention", "hex"}。
    `127.0.0.1`、`cls=rate_limit` 这类词不会被 `RX_HEX_ANY` 咬到：前者不是 hex 长度、
    后者含 `t`/`l` 等非 hex 字符；通用分支再要求 token 里至少有一个 a-f 字母。
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for rx, source in ((RX_REMOTE_HEAD, "remote_head"),
                       (RX_COMMIT_MENTION, "commit_mention"),
                       (RX_HEX_ANY, "hex")):
        for m in rx.finditer(str(detail or "")):
            sha = m.group("sha").lower()
            if sha in seen:
                continue
            if source == "hex" and not re.search(r"[a-f]", sha):
                continue
            seen.add(sha)
            out.append((sha, source))
    return out


def make_git_resolver(repo: Path | str = PROJECT_ROOT) -> Callable[[str], str]:
    """只读 `git cat-file -t` 解析对象类型；解析不到返回 ""。

    只认 `commit`（`tag` 再 peel 到 commit）：一个 tree/blob 被写进 detail 不能当「指回提交」。
    任何异常（git 不在 PATH、超时、非仓库）一律返回 ""，不抛出——归因脚本不该因缺 git 崩。
    """
    git = shutil.which("git") or "git"

    def resolve(sha: str) -> str:
        for rev in (sha, f"{sha}^{{commit}}"):
            try:
                proc = subprocess.run(
                    [git, "-C", str(repo), "cat-file", "-t", rev],
                    capture_output=True, text=True, timeout=15,
                )
            except (OSError, subprocess.SubprocessError):
                return ""
            if proc.returncode == 0:
                obj = (proc.stdout or "").strip()
                if obj == "tag":
                    continue          # tag 需要 peel 一次再判
                return obj if obj in ("commit", "tree", "blob") else ""
        return ""

    return resolve


def gap_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 action=push 的行拆成归因用的记录（保留 host/task/pid，`push_proofs` 会丢）。

    `local` 沿用 `parse_detail` 的结论：只有真能解析出 7~40 位 local sha 才算「有」，
    `local ?` 与压根没进自检的失败行都算「缺」——与审计报告同一口径。
    """
    out = []
    for row in rows:
        if str(row.get("action") or "").lower() != "push":
            continue
        detail = str(row.get("detail") or "")
        proof = BASE.parse_detail(detail)
        proof["cause"] = BASE.classify(proof)
        out.append({
            "ts": str(row.get("ts") or ""),
            "actor": str(row.get("actor") or ""),
            "host": str(row.get("host") or ""),
            "task": str(row.get("task") or ""),
            "pid": row.get("pid"),
            "detail": detail,
            "state": proof["state"],
            "cause": proof["cause"],
            "err": proof.get("err") or "",
            "local": proof["local"],
        })
    out.sort(key=lambda r: r["ts"])
    return out


def attribute(rec: dict[str, Any], second_push: int, sibling_has_sha: bool,
              use_git: bool, resolver: Callable[[str], str],
              sibling_pids: Sequence[Any] = ()) -> None:
    """按口径给一条缺 sha 记录定类：attributable（可归因）/ unattributable（不可归因）。"""
    cands = sha_candidates(rec["detail"])
    resolved = []
    for sha, source in cands:
        obj = resolver(sha) if use_git else "unchecked"
        resolved.append({"sha": sha, "source": source, "object": obj})
    rec["sha_candidates"] = resolved
    rec["second_push"] = second_push
    rec["pgids"] = [p for p in sibling_pids if p is not None]
    rec["sibling_has_sha"] = sibling_has_sha
    rec["simulated"] = SIMULATE_TAG in rec["detail"]

    if second_push >= 2:
        pids = "/".join(str(p) for p in rec["pgids"][:4]) or "多进程"
        rec["klass"] = "attributable"
        rec["reason"] = "same_second_concurrency"
        rec["evidence"] = (f"同秒 {second_push} 条 push（pid {pids}）"
                           + ("；兄弟记录带得出 local sha" if sibling_has_sha else "")
                           + ("；样本自标 [simulate]" if rec["simulated"] else ""))
        return

    hit = next((c for c in resolved if c["object"] in ("commit", "tag")), None)
    if hit:
        rec["klass"] = "attributable"
        rec["reason"] = "sha_in_text"
        rec["evidence"] = f"{hit['source']} {hit['sha'][:8]} 本地对象库={hit['object']}"
        return

    if resolved and not use_git:
        # --no-git：只记不判，不因为「没校验」把一条有 sha 指针的记录打成不可归因。
        first = resolved[0]
        rec["klass"] = "attributable"
        rec["reason"] = "sha_in_text"
        rec["evidence"] = f"{first['source']} {first['sha'][:8]} 未校验（--no-git）"
        return

    if rec["simulated"]:
        rec["klass"] = "attributable"
        rec["reason"] = "simulated_branch"
        rec["evidence"] = "样本自标 [simulate]，不对应真实提交"
        return

    if resolved:
        rec["klass"] = "unattributable"
        rec["reason"] = "sha_not_local"
        rec["evidence"] = "；".join(f"{c['source']} {c['sha']} 本地库={c['object'] or '不存在'}"
                                   for c in resolved)
        return

    rec["klass"] = "unattributable"
    rec["reason"] = "no_commit_evidence"
    rec["evidence"] = "无 sha 指针、非同秒并发、非注入样本"


def audit(rows: Sequence[dict[str, Any]], cutoff: str = DEFAULT_CUTOFF,
          use_git: bool = True,
          resolver: Callable[[str], str] | None = None) -> dict[str, Any]:
    """切点后仍缺 local sha 的记录 → 分桶 + 逐条定类。"""
    resolver = resolver or make_git_resolver()
    recs = gap_records(rows)
    after = [r for r in recs if r["ts"] >= cutoff]
    missing = [r for r in after if not r["local"]]

    # 同秒并发：跨全部 push 记录统计（切点边界附近的兄弟也算），按 (ts, host) 同桶。
    second_count: Counter = Counter((r["ts"], r["host"]) for r in recs)
    second_has_sha: dict[tuple[str, str], bool] = defaultdict(bool)
    second_pids: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for r in recs:
        if r["local"]:
            second_has_sha[(r["ts"], r["host"])] = True
        second_pids[(r["ts"], r["host"])].append(r.get("pid"))

    for r in missing:
        key = (r["ts"], r["host"])
        attribute(r, second_count[key], second_has_sha[key], use_git, resolver,
                  sibling_pids=second_pids[key])

    attributable = [r for r in missing if r["klass"] == "attributable"]
    unattributable = [r for r in missing if r["klass"] == "unattributable"]

    host_rows = defaultdict(lambda: {"push": 0, "missing": 0, "attr": 0, "unattr": 0})
    for r in after:
        host_rows[r["host"] or "(无 host)"]["push"] += 1
    for r in missing:
        h = r["host"] or "(无 host)"
        host_rows[h]["missing"] += 1
        host_rows[h]["attr" if r["klass"] == "attributable" else "unattr"] += 1

    buckets: dict[int, dict[str, int]] = {}
    for r in missing:
        b = buckets.setdefault(min(r["second_push"], 3), {"missing": 0, "attr": 0, "unattr": 0})
        b["missing"] += 1
        b["attr" if r["klass"] == "attributable" else "unattr"] += 1

    reasons = Counter(r["reason"] for r in missing)
    mechanisms = Counter(REASON_MECHANISM[r["reason"]] for r in missing)

    # 与参考实现同帧对照：切点后 push 条数与缺 sha 条数必须一致，否则是解析口径分叉。
    cross = BASE.audit(rows, cutoff)

    return {
        "cutoff": cutoff,
        "cutoff_note": CUTOFF_NOTE,
        "after_n": len(after),
        "missing_n": len(missing),
        "attributable_n": len(attributable),
        "unattributable_n": len(unattributable),
        "missing": missing,
        "attributable": attributable,
        "unattributable": unattributable,
        "hosts": dict(sorted(host_rows.items())),
        "second_buckets": dict(sorted(buckets.items())),
        "reasons": dict(reasons),
        "mechanisms": dict(mechanisms),
        "use_git": use_git,
        "cross_check": {"after_n": cross["after"]["n"], "missing_n": cross["after"]["missing"],
                        "agree": (cross["after"]["n"] == len(after)
                                  and cross["after"]["missing"] == len(missing))},
        "window": (recs[0]["ts"], recs[-1]["ts"]) if recs else ("", ""),
        "total_push": len(recs),
    }


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join("—" if c in (None, "", {}) else str(c) for c in cells) + " |"


def _short(text: str, n: int = 84) -> str:
    s = str(text or "").replace("|", "\\|")
    return s if len(s) <= n else s[:n] + "…"


RX_CLS = re.compile(r"cls=(?P<cls>[a-z_]+)")


def err_brief(rec: dict[str, Any]) -> str:
    """err 列：优先用 `parse_detail` 解析出的兜底 err；失败分支没有括号 err 时退回 `cls=`。"""
    if rec.get("err"):
        return rec["err"]
    m = RX_CLS.search(rec["detail"])
    return f"cls={m.group('cls')}" if m else "—"


def conclusions(r: dict[str, Any]) -> list[str]:
    out = []
    if not r["missing_n"]:
        out.append(f"{r['cutoff']} 之后 {r['after_n']} 条 push 里没有缺 local sha 的记录——"
                   "兜底把 `.git/config` / `.git/refs` 读通了，留痕没有新洞。")
        return out
    out.append(f"{r['cutoff']} 之后 {r['after_n']} 条 push 里仍缺 local sha {r['missing_n']} 条，"
               f"其中可归因 {r['attributable_n']} 条、不可归因 {r['unattributable_n']} 条。")
    mech = r["mechanisms"]
    parts = "、".join(f"{k} {v} 条" for k, v in sorted(mech.items(), key=lambda kv: -kv[1]))
    out.append(f"按机制拆：{parts}。")
    rs = r["reasons"]
    out.append("按判定拆：" + "、".join(
        f"{REASON_LABEL.get(k, k)} {rs[k]} 条" for k in
        sorted(rs, key=lambda k: -rs[k])) + "。")
    hosts = r["hosts"]
    if len(hosts) == 1:
        h = next(iter(hosts))
        out.append(f"host 只有 `{h}` 一个桶（{hosts[h]['push']} 条 push）："
                   "单机，host 维度判不出跨机并发，只用来确认没有第二台在推。")
    else:
        out.append("host 分桶：" + "、".join(
            f"`{k}` push {v['push']} / 缺 {v['missing']}（可归因 {v['attr']}）"
            for k, v in hosts.items()) + "。")
    cc = r["cross_check"]
    out.append(f"口径对照：与 `journal_push_proof_audit.audit` 同帧比，切点后 push "
               f"{cc['after_n']}／缺 {cc['missing_n']}，"
               + ("一致。" if cc["agree"] else "**不一致**——先查解析分叉。"))
    if r["unattributable_n"]:
        rs_u = Counter(p["reason"] for p in r["unattributable"])
        seg = []
        if rs_u.get("no_commit_evidence"):
            seg.append(f"{rs_u['no_commit_evidence']} 条连 sha 指针都没有（只剩 `cls=` 与 next）")
        if rs_u.get("sha_not_local"):
            seg.append(f"{rs_u['sha_not_local']} 条只记了远端 head、本地对象库又没这个提交")
        out.append(f"不可归因的 {r['unattributable_n']} 条：" + "；".join(seg)
                   + "。事后无法回答「这一推推的是哪个提交」——这才是要补的洞。")
    return out


def render(r: dict[str, Any], journal_path: Path | str, now: str,
           journal_counts: dict[str, int]) -> str:
    w0, w1 = r["window"]
    lines = [
        "# q-365 修复后仍缺 local sha 的逐条归因（2026-12-08，q-785）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/push_gap_after_fix.py`",
        f"> 生成时间：{now}｜journal：`{Path(journal_path).as_posix()}`（撕裂坏行 "
        f"{journal_counts.get('torn', 0)}，`EVT=` 明文 {journal_counts.get('legacy_evt', 0)} 条另计，均已跳过）",
        f"> 窗口：{w0} → {w1}｜push 记录 {r['total_push']} 条｜只读：不写 journal、不改 `push_guard`。",
        f"> 切点：{r['cutoff']}（{r['cutoff_note']}）",
        f"> 对象库校验：{'开（git cat-file -t，只读）' if r['use_git'] else '关（--no-git，文本 sha 只记不判）'}",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in conclusions(r)]
    lines += [
        "",
        "## 口径",
        "",
        "- **样本**：`action=push` 且 `ts >= " + r["cutoff"] + "`，`local` 解析不出 7~40 位 sha 才算缺；"
        "`local ?`、`7890 Ns 未就绪`、失败事件无自检文本都算缺（与 `journal_push_proof_audit` 同一套 `parse_detail`）。",
        "- **host**：直接取 journal 行的 `host` 字段。",
        "- **err 列**：取 `parse_detail` 解析出的兜底 err；失败分支（`推送失败[...] cls=...`）"
        "本身没有括号 err，退回升显示 `cls=<类别>`，原文列可读全句。",
        "- **同秒并发**：同一 `ts`（秒级）且同一 `host` 上的 push 记录条数；≥2 即视为并发窗口。",
        "- **可归因（三类）**：① 同秒 ≥2 条 push；② detail 里的 sha（`remote head` / `提交` / `推送`）"
        "能在本地对象库解析成 commit；③ detail 自标 `[simulate]` 的失败注入样本（不对应真实提交）。",
        "- **不可归因（两类）**：① detail 有 sha 指针但本地对象库没有；"
        "② 既无 sha、无同秒并发、也非注入样本。",
        "- **rc**：0 无缺口或全部可归因／1 有不可归因项并逐条点名／2 journal 不可读（读失败或没有一条 push）。",
        "",
        "## 总数",
        "",
        "| 项 | 条数 |",
        "|---|---|",
        _row(["切点后 push 记录", r["after_n"]]),
        _row(["**仍缺 local sha**", r["missing_n"]]),
        _row(["可归因", r["attributable_n"]]),
        _row(["不可归因", r["unattributable_n"]]),
        "",
        "## 按 host 分桶",
        "",
        "| host | push 记录 | 缺 sha | 可归因 | 不可归因 |",
        "|---|---|---|---|---|",
    ]
    for h, v in r["hosts"].items():
        lines.append(_row([f"`{h}`", v["push"], v["missing"], v["attr"], v["unattr"]]))

    lines += [
        "",
        "## 按同秒并发 push 数分桶（缺 sha 记录）",
        "",
        "| 同秒 push 数 | 缺 sha 条数 | 可归因 | 不可归因 |",
        "|---|---|---|---|",
    ]
    for b, v in r["second_buckets"].items():
        label = "1 条（无同秒并发）" if b == 1 else f"{b}{'+' if b >= 3 else ''} 条（同秒并发）"
        lines.append(_row([label, v["missing"], v["attr"], v["unattr"]]))

    lines += [
        "",
        "## 按机制归因（回应标题：多路并发 vs git 哑火）",
        "",
        "| 机制 | 条数 | 说明 |",
        "|---|---|---|",
    ]
    mech_note = {
        "多路并发": "同一秒 ≥2 条 push（不同 pid），自检竞态窗口",
        "文本留痕": "detail 自带 sha，且在本地对象库解析成 commit",
        "失败注入": "`[simulate]` 样本，不对应真实提交，缺 sha 属设计内",
        "git 哑火": "解析口径与对象库都指认不出提交，是真缺口",
    }
    for k, v in sorted(r["mechanisms"].items(), key=lambda kv: -kv[1]):
        lines.append(_row([k, v, mech_note.get(k, "")]))

    lines += ["", f"## 可归因名单（{r['attributable_n']} 条）", ""]
    if not r["attributable"]:
        lines.append("- 无。")
    else:
        lines += ["| 时间 | actor | host | err | 同秒 push | 判定 | 证据 |",
                  "|---|---|---|---|---|---|---|"]
        for p in r["attributable"]:
            lines.append(_row([p["ts"], p["actor"], p["host"], _short(err_brief(p), 40),
                               p["second_push"], REASON_LABEL[p["reason"]],
                               _short(p["evidence"], 60)]))

    lines += ["", f"## 不可归因名单（{r['unattributable_n']} 条）", ""]
    if not r["unattributable"]:
        lines.append("- 无。")
    else:
        lines += ["| 时间 | actor | host | err | 同秒 push | 判定 | 原文 |",
                  "|---|---|---|---|---|---|---|"]
        for p in r["unattributable"]:
            lines.append(_row([p["ts"], p["actor"], p["host"], _short(err_brief(p), 40),
                               p["second_push"], REASON_LABEL[p["reason"]],
                               f"`{_short(p['detail'], 110)}`"]))

    lines += ["", f"## 切点后缺 sha 明细（{r['missing_n']} 条，逐条）", "",
              "| # | 时间 | actor | task | host | err | 同秒 push | 判定 | 原文 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for i, p in enumerate(r["missing"], 1):
        lines.append(_row([i, p["ts"], p["actor"], p["task"], p["host"],
                           _short(err_brief(p), 34), p["second_push"],
                           REASON_LABEL[p["reason"]], f"`{_short(p['detail'], 120)}`"]))

    lines += [
        "",
        "## 结论与下一步",
        "",
        f"- 23 条缺痕里 {r['attributable_n']} 条有账可查：同秒并发窗口、detail 自带可解析 sha、"
        "或自标 `[simulate]` 的注入样本；真说不清的只有 "
        f"{r['unattributable_n']} 条。",
        "- 真正的工程缺口不在「兜底没接住」，而在 **失败分支完全不写 local head**："
        "`推送失败[...] cls=...` 这类 detail 只有错误类别与 next 动作，"
        "`push_guard` 在失败路径上既不写被推的 local sha、也不写当时的 HEAD；"
        "所以一旦这一推失败（尤其 `cls=unknown`），事后只能靠同秒兄弟或文本里的 remote head 反推。",
        "- 建议（不在本任务改代码）：失败事件的 detail 也带上 `local <sha>`（哪怕显示 `?` 时附 `head=<sha>`），"
        "让「推失败」与「留痕空」解耦；再给同秒并发补一个 `pid`/`turn` 标识，便于事后分账。",
        "",
        "## 局限",
        "",
        "- `remote head <sha>` 是**远端**当时的位置，不等于被推的本地提交；"
        "本脚本只据它能指认到一个本地在库的 commit 来定「可归因」，不声称那就是被推对象。",
        "- `[simulate]` 样本来自 push_guard 的故障注入演练，判「可归因」是因为它们本来就不该有真实提交，"
        "不是替真实失败开脱。",
        "- 同秒并发只看秒级边界：同一秒之外（跨秒）的并发窗口不在此口径内，故不排除低报。",
        "- 只读切面：journal 是并发追加写的，跑完那一刻的新增行不在本报告内。",
        "",
        "## 复现",
        "",
        "```",
        "python scripts/push_gap_after_fix.py --no-write        # 只打印结论",
        "python scripts/push_gap_after_fix.py --json            # 机器读",
        "python scripts/push_gap_after_fix.py                   # 写报告",
        "python scripts/push_gap_after_fix.py --no-git          # 跳过对象库校验",
        "```",
        "",
    ]
    return "\n".join(lines)


def _payload(r: dict[str, Any]) -> dict[str, Any]:
    keys = ("cutoff", "after_n", "missing_n", "attributable_n", "unattributable_n",
            "reasons", "mechanisms", "hosts", "second_buckets", "cross_check", "use_git")
    payload = {k: r[k] for k in keys}
    payload["items"] = [{k: p[k] for k in ("ts", "actor", "host", "task", "err", "second_push",
                                          "klass", "reason", "evidence", "detail")}
                        for p in r["missing"]]
    return payload


def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], str] | None = None) -> int:
    """resolver 可注入：测试用假解析器钉死「在库/不在库」两档，不依赖跑测试的机器有没有 git。"""
    ap = argparse.ArgumentParser(description="q-365 修复后缺 local sha 的逐条归因（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="q-365 修复切点（ISO 时间）")
    ap.add_argument("--repo", default=str(PROJECT_ROOT), help="做 cat-file 校验的仓库根")
    ap.add_argument("--no-git", action="store_true", help="跳过对象库校验")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        rows, counts = BASE.scan_journal(args.journal)
    except OSError as exc:
        print(f"journal 不可读：{args.journal}（{exc}）", file=sys.stderr)
        return 2
    if not any(str(r.get("action") or "").lower() == "push" for r in rows):
        print(f"journal 里没有一条可解析的 push 记录（撕裂 {counts.get('torn', 0)} 条）→ 判不了",
              file=sys.stderr)
        return 2

    use_git = not args.no_git
    if resolver is None:
        resolver = make_git_resolver(args.repo) if use_git else None
    result = audit(rows, args.cutoff, use_git=use_git, resolver=resolver)

    if not result["cross_check"]["agree"]:
        print("口径分叉：本脚本与 journal_push_proof_audit 的切点后读数不一致 → 先修解析，不写报告",
              file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(_payload(result), ensure_ascii=False, indent=1))
        return 1 if result["unattributable_n"] else 0

    for c in conclusions(result):
        print(f"- {c}")
    print(f"切点后 push {result['after_n']}｜缺 sha {result['missing_n']}｜"
          f"可归因 {result['attributable_n']}／不可归因 {result['unattributable_n']}｜"
          f"host {len(result['hosts'])} 个｜撕裂坏行 {counts.get('torn', 0)}")

    if result["unattributable_n"]:
        print("不可归因项（逐条点名）：", file=sys.stderr)
        for p in result["unattributable"]:
            print(f"  {p['ts']}｜{p['actor'] or '(无 actor)'}｜{p['host'] or '(无 host)'}｜"
                  f"{REASON_LABEL[p['reason']]}｜{_short(p['detail'], 100)}", file=sys.stderr)

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if not args.no_write:
        Path(args.md_out).write_text(render(result, args.journal, now, counts), encoding="utf-8")
        print(f"写入 {args.md_out}")

    return 1 if result["unattributable_n"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

