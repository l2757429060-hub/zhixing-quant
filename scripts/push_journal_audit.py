"""q-352：推送留痕对账——journal 里每次 push 成功，必须在本地 git log 里找到对应 sha。

为什么要有这个检查：`push_via_api` 把「推了什么」写进 `data/logs/journal.jsonl`，
但 journal 与 git 是两套账。没有对账时，一次「推送成功」可能对应一个已被历史重写
（rebase / 重建）吃掉的 sha，事后谁也说不清那条证据到底在不在链上。

本脚本只读两份账：

- journal：`action=push` 的事件。成功事件里的 sha 有两种写法
  （`直连推送成功 a→b`、`直连推送成功 local a → remote b（tree 一致）`），
  统一用「先出现的 7~40 位 hex 是 local，第二个是 remote」解析；
- 本地 `git log`：窗口起点默认为 journal 第一条 push 的时间（不是仓库创建日）。

三条判据：

1. **有 push 无 commit**：local sha 在本地 log 里找不到（含二次确认：前缀唯一匹配）；
2. **有 commit 无 push**：窗口内的 commit 不被任何一次已推送 tip 的祖先闭包覆盖
   ——一次 push 会带走它之前所有提交，逐条要求「每个 commit 都有自己的 push 行」
   会把正常批量推送误判成缺口，所以用祖先闭包；
3. **push 成功但没记 sha**：journal 只有「拿不到 origin 仓库名」，无法对账。

「有 push 无 commit」按**来源分诊**（q-777），不再一律算缺口：

- `foreign`：journal 行 `host` 不是本机，或 `repo`/`worktree` 字段不是本仓
  ——别人/别的副本推的，进附表，不计 `post_cutoff_push`；
- `detached`：本机、本仓，且该 sha 在**本地对象库**里存在却不在任何 ref 上
  ——典型是「仓外 worktree / 副本共享同一对象库，push 成功后主链被重写」，
  证据真实（本仓库里真有这个 commit），只是不在今天的链上；
- `unattributed`：整行没有 host/target 字段，无从归属 → 单列，不判缺口；
- `gap`（真缺口）：归属本机本仓、cutoff 之后，且本地对象库**根本没有**这个 sha
  ——journal 记了一条本仓库从未有过的提交，仍必须 rc=1。

退出码分两档（q-367）：

- **默认**：只由**真缺口**（cutoff 之后、本机本仓、且本地对象库查无此 commit）与
  **有 commit 无 push** 决定。旧链、外机外仓、重写遗留、无 sha 照实打印，但不再让 rc=1——
  它们已经不可对账或本不属本仓，让脚本永远红着只会训练出「看见 1 就当没看见」。
- **`--strict`**：恢复 q-352 的全量语义，旧链或 no-sha 各一条即 rc=1，给零容忍场景用。

远端 sha 不参与判定：API 重放会在远端重建提交（远端 sha ≠ 本地 sha），
拿远端 sha 查本地 log 必然全红。`tree 不一致` 单独列为观察项，不算配对失败。

三态计数（q-460）：`推送成功` / `推送未验证` / `推送失败` 分开计，
「未验证」（推上去了但远端读不到或 tree 不一致）不进 failed 列表；
q-450 中间态那 3 条只写「直连成功」的记录单列「措辞漂移」，同样不计失败。

只读，不改 journal、不碰 git 历史；样本外无涉（这是工程审计，不是收益结论）。
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "push_journal_audit_2026.md"
LOCAL_HOST = socket.gethostname()

HEX_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
SUCCESS_TAG = "推送成功"
UNVERIFIED_TAG = "推送未验证"
DRIFT_TAG = "直连成功"
TREE_BAD = "tree 不一致"
TREE_OK = "tree 一致"

STATE_LABEL = {
    "ok": "成功",
    "unverified": "未验证",
    "failed": "失败",
    "drift": "措辞漂移",
}

TRIAGE_LABEL = {
    "gap": "**新链缺口**",
    "foreign": "外机/外仓（不计缺口）",
    "detached": "重写遗留（对象库有，链上无）",
    "unattributed": "无来源字段（单列）",
}


def push_state(detail: str) -> str:
    """四态归类：ok / unverified / failed / drift（q-460，口径对齐 `push_guard.push_verdict`）。

    `push_guard._push_outcome` 只会写「推送成功」/「推送未验证」/「推送失败」三种前缀
    （rc=0/4/1）。q-450 改口径的中间态留下 3 条只写「直连成功」的记录：语义上是成功，
    但少了「推送」二字——单列 drift，既不算失败也不算成功，否则真推上去的记录会被算成失败。
    """
    d = str(detail or "")
    if SUCCESS_TAG in d:
        return "ok"
    if UNVERIFIED_TAG in d:
        return "unverified"
    if DRIFT_TAG in d or "经代理成功" in d:
        return "drift"
    return "failed"


def load_journal(path: Path | str = DEFAULT_JOURNAL) -> tuple[list[dict[str, Any]], int]:
    """逐行读，坏行计数不抛异常（journal 是并发追加写的，允许最后一行不完整）。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def parse_push(row: dict[str, Any]) -> dict[str, Any] | None:
    """把一个 journal 行解析成 push 读数；非 push 事件返回 None。

    local sha 取第一个 hex；remote 取第二个。只有「拿不到 origin 仓库名」这类
    没有 sha 的成功事件，``local`` 才是空——它们要进「无 sha」清单，不能静默跳过。
    """
    if str(row.get("action") or "").lower() != "push":
        return None
    detail = str(row.get("detail") or "")
    shas = HEX_RE.findall(detail)
    state = push_state(detail)
    return {
        "ts": row.get("ts"),
        "detail": detail,
        "state": state,
        "ok": state == "ok",
        "local": shas[0] if shas else None,
        "remote": shas[1] if len(shas) > 1 else None,
        "tree_ok": TREE_OK in detail if TREE_BAD not in detail else False,
        "tree_bad": TREE_BAD in detail,
        # 来源字段（q-777）：老账都带 host/target；未来可带 repo/worktree 指明副本。
        "host": str(row.get("host") or "").strip() or None,
        "target": str(row.get("target") or "").strip() or None,
        "repo": str(row.get("repo") or row.get("worktree") or "").strip() or None,
    }


def push_events(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [p for p in (parse_push(r) for r in rows) if p is not None]
    return out


def git_log(repo: Path | str, since: str | None = None) -> list[dict[str, Any]]:
    """本地 main 的提交清单（full/short/parents/ct/subject），按时间倒序。"""
    cmd = ["git", "log", "--format=%H|%h|%P|%ct|%s"]
    if since:
        cmd.insert(2, f"--since={since}")
    proc = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git log 失败：{proc.stderr.strip()[:200]}")
    commits: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        full, short, parents, ct, subject = line.split("|", 4)
        commits.append({"full": full, "short": short,
                        "parents": parents.split(), "ct": int(ct),
                        "subject": subject})
    return commits


def resolve_sha(sha: str | None, commits: Sequence[dict[str, Any]]) -> str | None:
    """把 7~40 位前缀解析成唯一 full sha；找不到或不唯一都返回 None。"""
    if not sha:
        return None
    fulls = [c["full"] for c in commits]
    if sha in fulls:
        return sha
    hits = [f for f in fulls if f.startswith(sha)]
    return hits[0] if len(hits) == 1 else None


def ancestry_covered(pushed: Sequence[str], commits: Sequence[dict[str, Any]]) -> set[str]:
    """所有已推送 tip 的祖先闭包：一次 push 覆盖它带来的全部提交。"""
    parents = {c["full"]: c["parents"] for c in commits}
    covered: set[str] = set()
    stack = [s for s in pushed if s in parents]
    while stack:
        node = stack.pop()
        if node in covered:
            continue
        covered.add(node)
        stack.extend(p for p in parents[node] if p in parents)
    return covered


def object_presence(repo: Path | str | None, shas: Sequence[str]) -> dict[str, bool]:
    """本地对象库里有没有这些 commit（一次 `git cat-file --batch-check`，不逐个起进程）。

    这是「仓外副本」与「真缺口」的分水岭：commit 对象在库里、只是不在当前 ref 上，
    说明这个 sha 确实出自本仓库（worktree/副本共享对象库），后被重写抛弃；
    对象根本不存在，才是 journal 记了一条本仓库从未有过的提交。
    repo=None（纯合成用例）不做检查，缺失即按老口径当缺口。
    """
    if not repo or not shas:
        return {}
    unique = [s for s in dict.fromkeys(shas) if s]
    if not unique:
        return {}
    proc = subprocess.run(["git", "cat-file", "--batch-check"], cwd=str(repo),
                          input="\n".join(unique) + "\n", capture_output=True, text=True)
    if proc.returncode != 0:
        return {}
    found: dict[str, bool] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            found[parts[0]] = parts[1] != "missing"
    return found


def repo_matches_source(source: str | None, repo: Path | str | None) -> bool:
    """journal 的 repo/worktree 字段是否指向本仓（按目录名比较，容忍路径写法）。"""
    if not source or not repo:
        return False
    src = str(source).replace("\\", "/").rstrip("/").lower()
    name = Path(str(repo)).resolve().name.lower()
    return src == name or src.endswith("/" + name) or name in src.split("/")


def presence_of(presence: dict[str, bool], sha: str | None) -> bool | None:
    """按前缀查对象库结果；`git cat-file` 可能把输入缩写补全成 full sha 回显。"""
    if not sha:
        return None
    if sha in presence:
        return presence[sha]
    hits = [v for k, v in presence.items() if k.startswith(sha)]
    return hits[0] if len(hits) == 1 else None


def triage_source(event: dict[str, Any], presence: dict[str, bool],
                  repo: Path | str | None) -> tuple[str, str]:
    """给「本机 log 里找不到的 push」定来源，返回 (kind, reason)。

    kind：foreign（外机/外仓）、detached（本仓库对象库有但当前链不可达）、
    unattributed（整行无来源字段）、gap（本机本仓且对象库里根本没有这个 sha）。
    """
    host, target, source_repo = event.get("host"), event.get("target"), event.get("repo")
    if not host and not target and not source_repo:
        return "unattributed", "整行无 host/target 字段，无从归属"
    if host and LOCAL_HOST and host.lower() != LOCAL_HOST.lower():
        return "foreign", f"host={host} 非本机（{LOCAL_HOST}）"
    if source_repo and not repo_matches_source(source_repo, repo):
        return "foreign", f"repo={source_repo} 非本仓"
    if presence_of(presence, str(event["local"])) is True:
        return "detached", "本仓库对象库有该 commit，但当前 ref 不可达（worktree/副本推送后被重写）"
    return "gap", "本机本仓派生的 sha，但本地对象库里没有这个提交"


def audit(rows: Sequence[dict[str, Any]], commits: Sequence[dict[str, Any]],
          repo: Path | str | None = None) -> dict[str, Any]:
    """三类配对 + 新链缺口按来源分诊（q-777）。

    ``repo`` 用于查本地对象库（判断 detached 还是真缺口）；缺省 None 时退化为
    q-352 的老口径（查不到就算缺口），纯合成用例不受影响。
    """
    events = push_events(rows)
    success = [e for e in events if e["state"] == "ok"]
    failed = [e for e in events if e["state"] == "failed"]
    unverified = [e for e in events if e["state"] == "unverified"]
    wording_drift = [e for e in events if e["state"] == "drift"]
    no_sha = [e for e in success if not e["local"]]
    pairs = [e for e in success if e["local"]]

    push_no_commit: list[dict[str, Any]] = []
    pushed_full: list[str] = []
    for e in pairs:
        full = resolve_sha(e["local"], commits)
        if full is None:
            push_no_commit.append(e)
        else:
            pushed_full.append(full)
    covered = ancestry_covered(pushed_full, commits)
    commits_no_push = [c for c in commits if c["full"] not in covered]
    tree_bad = [e for e in success if e["tree_bad"]]

    # 历史重写的边界：第一条能被本地 log 认出的 push 时间。
    # 它之前的成功事件若查不到 sha，说明那次推送的提交已被重写，不是今天的漏账。
    resolved_ts = [e["ts"] for e in pairs if resolve_sha(e["local"], commits) is not None]
    cutoff = min(resolved_ts) if resolved_ts else None
    legacy = [e for e in push_no_commit if cutoff and str(e["ts"]) < cutoff]
    candidates = [e for e in push_no_commit if not (cutoff and str(e["ts"]) < cutoff)]

    # cutoff 之后的未配对推送才做来源分诊：旧链整段本来就是重写产物，不必再分。
    presence = object_presence(repo, [str(e["local"]) for e in candidates])
    buckets: dict[str, list[dict[str, Any]]] = {"foreign": [], "detached": [],
                                               "unattributed": [], "gap": []}
    cand_recs: list[dict[str, Any]] = []
    for e in candidates:
        kind, reason = triage_source(e, presence, repo)
        rec = dict(e)
        rec["triage"] = kind
        rec["reason"] = reason
        buckets[kind].append(rec)
        cand_recs.append(rec)
    # 明细表按原时间顺序展示；旧链条目保持原对象（无 triage 字段，渲染时按 id 认）。
    push_no_commit = legacy + cand_recs

    return {
        "events": events,
        "success": success,
        "failed": failed,
        "unverified": unverified,
        "wording_drift": wording_drift,
        "states": dict(Counter(e["state"] for e in events)),
        "no_sha": no_sha,
        "pairs": pairs,
        "push_without_commit": push_no_commit,
        "commit_without_push": commits_no_push,
        "tree_mismatch": tree_bad,
        "legacy_push": legacy,
        "post_cutoff_push": buckets["gap"],
        "foreign_push": buckets["foreign"],
        "detached_push": buckets["detached"],
        "unattributed_push": buckets["unattributed"],
        "cutoff": cutoff,
        "window_start": min((str(e["ts"]) for e in events), default=None),
        "covered": len(covered),
        "commits": len(commits),
        # 默认口径：真缺口（本机本仓且对象库无此 sha）+ 漏推。外机/外仓/重写遗留只报告。
        "ok": not buckets["gap"] and not commits_no_push,
        # --strict 口径：q-352 的原语义，任何「有 push 无 commit」或「无 sha」都算失败。
        "strict_ok": not push_no_commit and not commits_no_push and not no_sha,
    }


def _md_row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join("—" if c is None or c == "" else str(c) for c in cells) + " |"


def conclusions(result: dict[str, Any]) -> list[str]:
    out: list[str] = []
    n_ok = len(result["pairs"]) - len(result["push_without_commit"])
    cand = (len(result["post_cutoff_push"]) + len(result.get("foreign_push") or [])
            + len(result.get("detached_push") or []) + len(result.get("unattributed_push") or []))
    out.append(f"{len(result['success'])} 次推送成功里，记了 sha 的 {len(result['pairs'])} 次中有 {n_ok} 次"
               f"能在本地 git log 找到；找不到的 {len(result['push_without_commit'])} 次按重写边界 "
               f"{result['cutoff']} 拆成旧链 {len(result['legacy_push'])} + 边界后 {cand}。")
    if result["post_cutoff_push"]:
        out.append(f"**{result['cutoff']} 之后仍有 {len(result['post_cutoff_push'])} 次推送查不到 commit，"
                   "且本地对象库里也没有该 sha**——这是今天真正要补的洞，先查 push 脚本是否记了错误的 local sha。")
    else:
        out.append(f"{result['cutoff']} 之后 0 条真缺口：新链的推送留痕完整"
                   "（边界后查不到的推送已按来源分诊，见下表）。")
    if result.get("foreign_push"):
        out.append(f"{len(result['foreign_push'])} 次推送来自外机或外仓（journal 的 host/repo 不是本机本仓），"
                   "进 foreign 附表，不计缺口——本仓库没有这些提交是正常的。")
    if result.get("detached_push"):
        out.append(f"{len(result['detached_push'])} 次推送的 sha 在**本仓库对象库**里存在、但不在任何 ref 上"
                   "（worktree/副本推送后主链被重写）：证据真实，单列「重写遗留」，不计缺口。")
    if result.get("unattributed_push"):
        out.append(f"{len(result['unattributed_push'])} 次查不到 sha 的推送整行没有 host/target 字段，"
                   "无从归属，单列不判缺口；建议 push 脚本以后补齐来源字段。")
    out.append(f"反向：窗口内 {result['commits']} 个 commit，"
               + ("全部被某次推送的祖先闭包覆盖（0 个漏推）。" if not result["commit_without_push"]
                  else f"有 {len(result['commit_without_push'])} 个没被任何推送覆盖——先补推再谈留痕。"))
    if result["no_sha"]:
        out.append(f"另有 {len(result['no_sha'])} 次成功推送的 journal 没记 sha（`拿不到 origin 仓库名`），"
                   "无法对账；不阻塞默认退出码，`--strict` 计入失败。push 脚本仍应在该分支补 local/remote sha。")
    st = result.get("states") or {}
    out.append("三态计数（与 `push_guard.push_verdict` 同一口径）："
               f"成功 {st.get('ok', 0)}、未验证 {st.get('unverified', 0)}、"
               f"失败 {st.get('failed', 0)}、措辞漂移 {st.get('drift', 0)}——"
               "未验证与措辞漂移各自单列，都不进失败清单。")
    if result.get("unverified"):
        out.append(f"{len(result['unverified'])} 次「推送未验证」：`git push` 返回 0 但远端读不到或 tree 不一致，"
                   "待复查；既不当成功也不当失败，不阻塞默认退出码。")
    if result.get("wording_drift"):
        out.append(f"{len(result['wording_drift'])} 次只写「直连成功」的措辞漂移记录（q-450 中间态）："
                   "语义上是一次成功推送，单列不计失败。")
    if result["tree_mismatch"]:
        out.append(f"{len(result['tree_mismatch'])} 次推送详情标 `tree 不一致`：多为推送后本地又被并发提交推进，"
                   "属观察项；若集中在无并发窗口的时段，要查重放是否真改了树。")
    out.append("退出码：默认口径 "
               + ("PASS（新链缺口 0、漏推 0）" if result["ok"]
                  else "FAIL（新链缺口或漏推非 0）")
               + "；--strict 口径 "
               + ("PASS" if result["strict_ok"]
                  else f"FAIL（旧链 {len(result['legacy_push'])} + 无 sha {len(result['no_sha'])} 计入）"))
    return out


def render(result: dict[str, Any], bad_lines: int, journal_path: Path | str,
           now: str | None = None) -> str:
    now = now or datetime.now().astimezone().isoformat(timespec="seconds")
    cut = result["cutoff"] or "—"
    lines = [
        "# 推送留痕对账：journal 的每次 push 成功都要在 git log 找到 sha（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/push_journal_audit.py`",
        f"> 生成时间：{now}｜journal：`{Path(journal_path).as_posix()}`"
        f"（坏行 {bad_lines}，已跳过）｜窗口自第一条 push（{result.get('window_start') or cut}）",
        "> 只读审计：不改 journal、不碰 git 历史；远端 sha 由 API 重建，不参与判定。",
        "> 退出码：默认只认真缺口（本机本仓且对象库无此 sha）与漏推；旧链/外机外仓/重写遗留只报告。"
        "`--strict` 看全量。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in conclusions(result)]
    lines += [
        "",
        "## 口径",
        "",
        "- **local sha 优先**：`直连推送成功 local a → remote b（tree 一致）` 取第一个 hex 当 local；"
        "老格式 `直连推送成功 a→b` 同序。远端 sha 只作记录，不查本地 log——API 重放会重建远端提交。",
        "- **覆盖用祖先闭包**：一次 push 带走它之前的全部提交；逐条要求「每个 commit 一条 push 行」"
        "会把正常批量推送误判成缺口。",
        "- **历史重写单独列**：能被本地认出的第一条推送之前、查不到 sha 的成功事件，归入「旧链」；"
        "这些不是今天的漏账，但也不能当作对账通过（默认 rc 不计，`--strict` 计）。",
        "- **仓外来源分诊（q-777）**：cutoff 之后查不到 sha 的推送不再一律算缺口。"
        "`host` 不是本机、或 `repo`/`worktree` 不是本仓 → **foreign** 附表；"
        "本机本仓、但该 commit 在本地对象库里有（`git cat-file --batch-check` 非 missing）、"
        "只是不在任何 ref 上 → **重写遗留**（worktree/副本推送后主链被重写），单列不计缺口；"
        "整行无 host/target → **无来源**，单列不判；"
        "只有「本机本仓且本地对象库根本没有这个 sha」才是真缺口，仍使默认 rc=1。"
        "`--strict` 不看分诊，恢复全量语义。",
        "- **三态分开计数（q-460）**：`推送成功` / `推送未验证` / `推送失败` 分别进成功、未验证、"
        "失败三个桶；detail 含「推送未验证」的记录（`git push` 返回 0 但远端读不到或 tree 不一致）"
        "**不进 failed 列表**，单列待复查；只写「直连成功」的 3 条（q-450 中间态）单列「措辞漂移」，"
        "同样不计失败。只有这三种前缀之外的文本才是真失败。",
        "",
        "## 退出码口径",
        "",
        "- 默认：`rc=1` 只由**真缺口**（cutoff 之后、本机本仓、且本地对象库没有该 sha）与"
        "**有 commit 无 push** 触发；旧链、外机外仓、重写遗留与「无 sha」照实打印，但不再让脚本变红。",
        "- `--strict`：恢复 q-352 全量语义，旧链或无 sha 各一条即 `rc=1`，供零容忍巡检使用。",
        "",
        "## 三态计数（成功 / 未验证 / 失败）",
        "",
        "口径与 `ops/push_guard.push_verdict` 一致：推送命令成功且远端 tree 一致 → 成功；"
        "推送命令成功但远端读不到（403/超时）或 tree 不一致 → 未验证；推送命令本身失败 → 失败。"
        "「未验证」和「措辞漂移」各自单列，都不计入失败。",
        "",
        "| 状态 | 条数 | 处理 |",
        "|---|---|---|",
        _md_row(["成功", (result.get("states") or {}).get("ok", 0), "对账对象：按 local sha 查 git log"]),
        _md_row(["未验证", (result.get("states") or {}).get("unverified", 0), "待复查，不计失败"]),
        _md_row(["失败", (result.get("states") or {}).get("failed", 0), "推送本身失败，不是留痕缺口"]),
        _md_row(["措辞漂移", (result.get("states") or {}).get("drift", 0), "q-450 中间态，单列，不计失败"]),
        "",
    ]
    if result.get("unverified"):
        lines += ["未验证明细：", ""]
        lines += [_md_row([e["ts"], e["detail"]]) for e in result["unverified"]]
        lines.append("")
    if result.get("wording_drift"):
        lines += ["措辞漂移明细（语义=成功，仅缺「推送」二字）：", ""]
        lines += [_md_row([e["ts"], e["detail"]]) for e in result["wording_drift"]]
        lines.append("")
    lines += [
        "## 有 push 无 commit",
        "",
    ]
    if not result["push_without_commit"]:
        lines.append("- 无。")
    else:
        legacy = {id(e) for e in result["legacy_push"]}
        n_cand = (len(result["post_cutoff_push"]) + len(result.get("foreign_push") or [])
                  + len(result.get("detached_push") or []) + len(result.get("unattributed_push") or []))
        lines += [
            f"- 共 {len(result['push_without_commit'])} 条（其中旧链 {len(result['legacy_push'])}，"
            f"{cut} 之后 {n_cand}：真缺口 {len(result['post_cutoff_push'])}、外机外仓 "
            f"{len(result.get('foreign_push') or [])}、重写遗留 "
            f"{len(result.get('detached_push') or [])}、无来源 "
            f"{len(result.get('unattributed_push') or [])}）。",
            "",
            "| 时间 | local sha | remote sha | 归类 |",
            "|---|---|---|---|",
        ]
        for e in result["push_without_commit"][:200]:
            if id(e) in legacy:
                tag = "旧链（重写前）"
            else:
                tag = TRIAGE_LABEL.get(str(e.get("triage")), "**新链缺口**")
            lines.append(_md_row([e["ts"], e["local"], e["remote"], tag]))
        if len(result["push_without_commit"]) > 200:
            lines.append(f"- 只列前 200 条（共 {len(result['push_without_commit'])}）。")
    lines += ["", "## 仓外来源附表（foreign：外机 / 外仓，不计缺口）", ""]
    if not result.get("foreign_push"):
        lines.append("- 无。")
    else:
        lines += ["| 时间 | local sha | host | repo/target | 理由 |", "|---|---|---|---|---|"]
        for e in result["foreign_push"]:
            lines.append(_md_row([e["ts"], e["local"], e.get("host"),
                                 e.get("repo") or e.get("target"), e.get("reason")]))
    lines += ["", "## 重写遗留（detached：本仓库对象库有、当前 ref 不可达，不计缺口）", ""]
    if not result.get("detached_push"):
        lines.append("- 无。")
    else:
        lines += ["| 时间 | local sha | 说明 |", "|---|---|---|"]
        for e in result["detached_push"]:
            lines.append(_md_row([e["ts"], e["local"], e.get("reason")]))
    lines += ["", "## 无来源字段（unattributed：不判缺口）", ""]
    if not result.get("unattributed_push"):
        lines.append("- 无。")
    else:
        lines += ["| 时间 | local sha | detail |", "|---|---|---|"]
        for e in result["unattributed_push"]:
            lines.append(_md_row([e["ts"], e["local"], e["detail"][:80]]))
    lines += ["", "## 有 commit 无 push", ""]
    if not result["commit_without_push"]:
        lines.append(f"- 无：窗口内 {result['commits']} 个 commit 全被祖先闭包覆盖。")
    else:
        lines += [
            f"- 共 {len(result['commit_without_push'])} 个：",
            "",
            "| commit | 提交信息 |",
            "|---|---|",
        ]
        for c in result["commit_without_push"][:200]:
            lines.append(_md_row([c["short"], c["subject"][:70]]))
    lines += ["", "## 成功但没记 sha（无法对账）", ""]
    if not result["no_sha"]:
        lines.append("- 无。")
    else:
        lines += ["| 时间 | detail |", "|---|---|"]
        for e in result["no_sha"]:
            lines.append(_md_row([e["ts"], e["detail"]]))
    lines += ["", "## tree 不一致（观察项，不算配对失败）", ""]
    if not result["tree_mismatch"]:
        lines.append("- 无。")
    else:
        lines.append(f"- 共 {len(result['tree_mismatch'])} 条；推送详情同时标了 `tree 不一致`，"
                     "先排查并发提交窗口，再怀疑重放改树。")
        for e in result["tree_mismatch"][:30]:
            lines.append(f"- {e['ts']}：{e['detail']}")
    lines += [
        "",
        "## 局限",
        "",
        "- journal 是并发追加写的，末尾可能有半行；坏行计数照实报，不修补。",
        "- 只覆盖 `action=push`；直接 `git push` 不经 journal 的路径不在账上，"
        "本脚本无法发现（那正是「有 commit 无 push」在该路径下的形态）。",
        "- 旧链段的提交在本地已不存在，无法证明其内容仍在远端；只能记「不可对账」。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="推送 journal ↔ 本地 git log 对账（只读）")
    parser.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    parser.add_argument("--repo", default=str(PROJECT_ROOT))
    parser.add_argument("--since", default=None,
                        help="git log 起点；缺省用 journal 第一条 push 的时间")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="全量语义：旧链/无 sha 也让 rc=1（q-352 原行为）")
    parser.add_argument("--local-host", default=None,
                        help="本机主机名（默认 socket.gethostname）；用于把外机推送分到 foreign")
    args = parser.parse_args(argv)

    if args.local_host:
        globals()["LOCAL_HOST"] = args.local_host
    rows, bad = load_journal(args.journal)
    events = push_events(rows)
    if not events:
        print("journal 里没有 push 事件，停机", file=sys.stderr)
        return 2
    since = args.since or min(str(e["ts"]) for e in events)
    commits = git_log(args.repo, since)
    result = audit(rows, commits, repo=args.repo)
    text = render(result, bad, args.journal)

    for c in conclusions(result):
        print(f"- {c}", flush=True)
    print(f"push 事件 {len(result['events'])}｜成功 {len(result['success'])}｜"
          f"未验证 {len(result['unverified'])}｜失败 {len(result['failed'])}｜"
          f"措辞漂移 {len(result['wording_drift'])}｜"
          f"有push无commit {len(result['push_without_commit'])}"
          f"（旧链 {len(result['legacy_push'])} / 真缺口 {len(result['post_cutoff_push'])}"
          f" / 外机外仓 {len(result['foreign_push'])} / 重写遗留 {len(result['detached_push'])}"
          f" / 无来源 {len(result['unattributed_push'])}）｜"
          f"有commit无push {len(result['commit_without_push'])}｜"
          f"无sha {len(result['no_sha'])}｜tree不一致 {len(result['tree_mismatch'])}", flush=True)
    ok = result["strict_ok"] if args.strict else result["ok"]
    print(f"退出码口径：{'--strict（旧链/无sha 也计）' if args.strict else '默认（只认新链缺口+漏推）'}"
          f" → {'PASS' if ok else 'FAIL'}", flush=True)
    if not args.no_write:
        Path(args.md_out).write_text(text, encoding="utf-8")
        print(f"写入 {args.md_out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
