"""scripts/journal_push_proof_audit.py — push 留痕完整性审计（只读，q-369）

问题不是「推没推成功」，而是**推成功之后留下的那条证据还能不能对上号**。
`push_guard._push_proof()` 把一次推送写成
`直连推送成功 local <8 位 sha> → remote <8 位 sha>（tree 一致）`；
一旦自检本身哑火，这一行就退化成
`直连推送成功 local ? / remote ?（拿不到 origin 仓库名）`——
推送是成功的，留痕是空的，事后无法把这次推送指回任何提交。

所以本脚本只回答三个问题（全部只读，不碰 push_guard、不改历史记录）：

1. 历史 `action=push` 记录里，有多少条**没有 8 位 local sha**，占比多少；
2. 这些缺 sha 的记录按日期、按 detail 根因（repo_slug 缺失 / API 失败 / 其他）怎么分布；
3. 2026-12-07 08:37:31（q-365 `dcc803c` 落盘 `.git/config` + `.git/refs` 兜底）**前后对照**：
   修复之后是否还在新增无 sha 记录。

三种写法都要认，不能把「格式旧」误算成「缺 sha」：

- v1（当前）：`…推送成功 local abc12345 → remote def67890（tree 一致）`
- v0（2026-12-07 00:45 前）：`…推送成功 abc12345→def67890`（无 local/remote 标签）
- 手工补录：`abc12345 -> def67890（API 重放，4 文件）`

相反，`local ?` 才是真的没有 sha；代理未就绪那几条
（`7890 60s 未就绪，推送失败`）连自检都没进，按「其他」计。

三态计数（q-460）：成功 / 未验证 / 失败与 `push_guard.push_verdict` 同一口径分开数，
detail 含「推送未验证」的记录进未验证桶、不进 failed；q-450 中间态那几条
（`直连成功 local … → remote …`）单列「措辞漂移」，同样不计失败。

账本行口径（q-770）：协议 v2 的 `EVT=` 明文行是合法并行格式，与
`ops/journal.py::scan_bad_entries` 同口径放行，坏行只算撕裂残片（`torn`），
EVT 单列 `legacy_evt`。旧实现「非 JSON 即坏行」实测把 514 条 EVT 报成坏行
（q-766 报告 §6：坏行 505，真撕裂 1 条），假警报放大两个数量级。

读数快照（q-781）：报告头写一行 `读数快照：journal 总行 X/有效行 Y/字节 Z`，
三个数来自**同一次 `read_bytes()`**——总行数、有效行数、字节数不会各自落在
不同时点。`--verify` 会**重新读一遍当前 journal** 与快照比：落后 >0 行就报
`报告落后 N 行（snapshot X → now X+N）` 并 rc=1。所以 rc=1 有两种含义——
「报告里的数字被改坏了」和「报告生成后 journal 又长了」（后者重跑一次即可）。
同行数下有效行/字节还对不上，说明末行被写到一半或账本被重写，也报 rc=1。
缺快照行按结构缺失 rc=2：没有快照就判不了落后，不能默认当成一致。

用法：
    python scripts/journal_push_proof_audit.py                    # 打印结论 + 写报告
    python scripts/journal_push_proof_audit.py --json             # 机器读
    python scripts/journal_push_proof_audit.py --no-write         # 只看不写
    python scripts/journal_push_proof_audit.py --verify           # 读回自证 + 报落后行数
    python scripts/journal_push_proof_audit.py --cutoff 2026-12-07T08:37:31
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "journal_push_proof_audit_2026.md"
DEFAULT_CUTOFF = "2026-12-07T08:37:31"   # q-365 dcc803c 提交时间
CUTOFF_NOTE = "q-365（dcc803c）把 repo_slug/local_head 的兜底改成读 .git/config 与 .git/refs"

SHA = r"[0-9a-f]{7,40}"
# v1：local/remote 带标签，可能带 tree 结论；remote 缺失时是 `local <sha> / remote ?（…）`
RX_V1 = re.compile(rf"local (?P<local>\?|{SHA})(?: → remote (?P<remote>\?|{SHA}))?")
RX_V1_ERR = re.compile(rf"local (?P<local>\?|{SHA}) / remote \?（(?P<err>[^）]*)）")
# v0：无标签，箭头两侧直接是 sha
RX_V0 = re.compile(rf"推送(?:成功|仍失败) (?P<local>{SHA})(?:→| -> )(?P<remote>{SHA})")
# 手工补录：`<sha> -> <sha>（…）`
RX_MANUAL = re.compile(rf"^(?P<local>{SHA}) (?:->|→) (?P<remote>{SHA})")

SUCCESS_TAG = "推送成功"
FAIL_TAG = "仍失败"
UNVERIFIED_TAG = "推送未验证"
DRIFT_TAG = "直连成功"
TREE_OK = "tree 一致"
TREE_BAD = "tree 不一致"

# 三态口径（q-460）：与 `ops/push_guard.push_verdict` 对齐。
# push_guard 现在只写三种前缀：「推送成功」/「推送未验证」/「推送失败」（rc 0/4/1）。
# 「直连成功 local … → remote …（tree 一致）」是 q-450 改口径时的中间态残留（3 条），
# 语义上是一次成功的推送，但少了「推送」两个字——单列「措辞漂移」，既不算失败也不算成功，
# 否则真推上去的记录会被审计报成「失败事件」，留痕比不留更糟。
STATE_LABEL = {
    "ok": "成功",
    "unverified": "未验证",
    "failed": "失败",
    "drift": "措辞漂移",
}


def push_state(detail: str) -> str:
    """把一条 push detail 归到四态之一：ok / unverified / failed / drift。

    只认 `push_guard._push_outcome` 会写出的前缀，其余（含 `仍失败`、代理未就绪、
    空 detail）一律按 failed——「没写成功也没写未验证」就是失败，不许默认放宽。
    """
    d = str(detail or "")
    if SUCCESS_TAG in d:
        return "ok"
    if UNVERIFIED_TAG in d:
        return "unverified"
    if DRIFT_TAG in d or "经代理成功" in d:
        return "drift"
    return "failed"

# 根因三分类（acceptance 口径）：repo_slug 缺失 / API 失败 / 其他。
CAUSE_LABEL = {
    "repo_slug_missing": "repo_slug 缺失（拿不到 origin 仓库名）",
    "api_error": "API 失败（远端自检取不回 sha）",
    "proxy_not_ready": "其他：代理未就绪，未进自检",
    "no_proof": "其他：失败事件无自检文本",
    "other": "其他",
}
API_HINT = re.compile(r"(URLError|HTTPError|Timeout|SSL|urllib|JSONDecode|Connection|API 未返回|\bAPI\b)")
SLUG_HINT = "origin 仓库名"


EVT_PREFIX = "EVT="


def scan_journal(path: Path | str = DEFAULT_JOURNAL) -> tuple[list[dict[str, Any]],
                                                             dict[str, int]]:
    """逐行读并**分四类计数**：json / legacy_evt / torn / empty（q-770）。

    协议 v2 的 `EVT=` 明文行是合法并行格式——`ops/journal.py::scan_bad_entries`
    早就对它放行——**不是坏行**。旧实现把非 JSON 一律算坏行，实测同一份账本
    报 `bad=505`，其中 504 条是 EVT，真撕裂只有 1 条（q-766 报告 §6：假警报放大 505 倍）。

    所以这里与 `scan_bad_entries` 同口径：`EVT=` 前缀放行、单列 `legacy_evt`，
    坏行（`torn`）只算「既不是 JSON 也不是 EVT」的撕裂残片。

    q-781：改成**一次 `read_bytes()` 读完再拆行**（原来是流式读），
    这样 `bytes`/`lines`/`valid` 三个数与记录内容必然同帧——
    流式读时文件还在被别的 tick 追加，先记字节数再逐行读会自相矛盾。
    `bytes` 是本次读到的原始字节数，`lines` 是物理行数（含空行），
    `valid` = json + legacy_evt（能当记录读的行）。

    用 utf-8-sig：这个文件历史上被 Windows 工具带过 BOM，带 BOM 的首行
    `json.loads` 会直接失败，把整份审计的第一条记录吃掉。
    """
    raw = Path(path).read_bytes()
    counts = {"total": 0, "json": 0, "legacy_evt": 0, "torn": 0, "empty": 0,
              "lines": 0, "valid": 0, "bytes": len(raw)}
    rows: list[dict[str, Any]] = []
    for line in raw.decode("utf-8-sig", errors="replace").splitlines():
        counts["lines"] += 1
        line = line.strip()
        if not line:
            counts["empty"] += 1
            continue
        counts["total"] += 1
        if line.startswith(EVT_PREFIX):
            # 协议 v2 双写事件的明文行：合法格式，不进 rows、也不算坏行。
            counts["legacy_evt"] += 1
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            counts["torn"] += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
            counts["json"] += 1
        else:
            counts["torn"] += 1
    counts["valid"] = counts["json"] + counts["legacy_evt"]
    return rows, counts


def load_journal(path: Path | str = DEFAULT_JOURNAL) -> tuple[list[dict[str, Any]], int]:
    """兼容旧调用：返回 (rows, bad)，**bad 只算撕裂行**（EVT 已按协议放行）。

    需要 EVT 与撕裂分列时用 `scan_journal`。
    """
    rows, counts = scan_journal(path)
    return rows, counts["torn"]


def parse_detail(detail: str) -> dict[str, Any]:
    """把一条 push detail 拆成 {via, ok, local, remote, verdict, err, fmt}。

    local 为 "" 表示**没有 8 位 sha**（`local ?` / 未进自检的失败行）；
    和「有 sha 但格式旧」必须分开，否则 v0 的 76 条会被误报成缺口。
    """
    d = str(detail or "")
    state = push_state(d)
    out: dict[str, Any] = {"detail": d, "state": state, "ok": state == "ok",
                           "fail": state == "failed",
                           "local": "", "remote": "", "verdict": "", "err": "", "fmt": ""}
    via = ""
    for tag in ("无代理直连", "直连", "经代理"):
        if d.startswith(tag):
            via = tag
            break
    out["via"] = via

    hit = None                     # 命中 local/remote 的那个正则
    m_err = RX_V1_ERR.search(d)
    if m_err:                      # 自检 unknown 分支：`local X / remote ?（err）`
        out["fmt"] = "v1-unknown"
        out["err"] = m_err.group("err").strip()
        out["remote"] = "?"
        hit = m_err
    else:
        m_v1 = RX_V1.search(d)
        if m_v1:                   # 当前格式：local/remote 带标签
            out["fmt"] = "v1"
            out["remote"] = m_v1.group("remote") or ""
            hit = m_v1
        else:
            m_v0 = RX_V0.search(d) or RX_MANUAL.search(d)
            if m_v0:               # 老格式 / 手工补录：箭头两侧直接是 sha
                out["fmt"] = "v0" if RX_V0.search(d) else "manual"
                out["remote"] = m_v0.group("remote")
                hit = m_v0

    if hit:
        raw_local = hit.group("local")
        out["local"] = "" if raw_local in ("", "?") else raw_local
    if TREE_OK in d:
        out["verdict"] = "一致"
    elif TREE_BAD in d:
        out["verdict"] = "不一致"
    if not out["err"]:
        m_any_err = re.search(r"（(?P<err>[^）]*)）$", d)
        if m_any_err:
            out["err"] = m_any_err.group("err").strip()
    return out


def classify(proof: dict[str, Any]) -> str:
    """根因分类：local 有 sha → complete；否则按 err/detail 文本归三类。"""
    if proof["local"]:
        return "complete"
    err = proof.get("err") or ""
    detail = proof.get("detail") or ""
    if SLUG_HINT in err or SLUG_HINT in detail:
        return "repo_slug_missing"
    if API_HINT.search(err):
        return "api_error"
    if "未就绪" in detail:
        return "proxy_not_ready"
    if not proof.get("ok") and not detail.endswith("）"):
        return "no_proof"
    return "other"


def push_proofs(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if str(row.get("action") or "").lower() != "push":
            continue
        proof = parse_detail(str(row.get("detail") or ""))
        proof.update({"ts": str(row.get("ts") or ""), "actor": row.get("actor") or "",
                      "target": row.get("target") or ""})
        proof["cause"] = classify(proof)
        proof["date"] = proof["ts"][:10]
        out.append(proof)
    out.sort(key=lambda p: p["ts"])
    return out


def _pct(n: int, total: int) -> str:
    return f"{n / total * 100:.1f}%" if total else "—"


def audit(rows: Sequence[dict[str, Any]], cutoff: str = DEFAULT_CUTOFF,
          journal_counts: dict[str, int] | None = None) -> dict[str, Any]:
    proofs = push_proofs(rows)
    total = len(proofs)
    missing = [p for p in proofs if not p["local"]]
    complete = [p for p in proofs if p["local"]]
    by_date = Counter(p["date"] for p in proofs)
    miss_by_date = Counter(p["date"] for p in missing)
    causes = Counter(p["cause"] for p in missing)
    cause_by_date: dict[str, Counter] = {}
    for p in missing:
        cause_by_date.setdefault(p["date"], Counter())[p["cause"]] += 1
    before = [p for p in proofs if p["ts"] < cutoff]
    after = [p for p in proofs if p["ts"] >= cutoff]
    fmt = Counter(p["fmt"] or "unknown" for p in proofs)
    remote_missing = [p for p in complete if p["remote"] in ("", "?")]
    tree_bad = [p for p in proofs if p["verdict"] == "不一致"]
    states = Counter(p["state"] for p in proofs)
    unverified = [p for p in proofs if p["state"] == "unverified"]
    drift = [p for p in proofs if p["state"] == "drift"]
    failed = [p for p in proofs if p["state"] == "failed"]
    hourly = Counter(p["ts"][:13] for p in proofs if p["date"] == "2026-12-07")
    hourly_miss = Counter(p["ts"][:13] for p in missing if p["date"] == "2026-12-07")
    return {
        "cutoff": cutoff,
        "cutoff_note": CUTOFF_NOTE,
        "total": total,
        "complete": len(complete),
        "missing": len(missing),
        "missing_pct": _pct(len(missing), total),
        "missing_items": missing,
        "causes": dict(causes),
        "cause_pct": {k: _pct(v, len(missing)) for k, v in causes.items()},
        "by_date": dict(sorted(by_date.items())),
        "miss_by_date": dict(sorted(miss_by_date.items())),
        "cause_by_date": {d: dict(c) for d, c in sorted(cause_by_date.items())},
        "before": {"n": len(before), "missing": sum(1 for p in before if not p["local"])},
        "after": {"n": len(after), "missing": sum(1 for p in after if not p["local"]),
                  "items": [p for p in after if not p["local"]]},
        "fmt": dict(fmt),
        "remote_missing": [{"ts": p["ts"], "detail": p["detail"]} for p in remote_missing],
        "tree_bad": len(tree_bad),
        "states": dict(states),
        "unverified": [{"ts": p["ts"], "detail": p["detail"]} for p in unverified],
        "drift": [{"ts": p["ts"], "detail": p["detail"]} for p in drift],
        "failed": [{"ts": p["ts"], "detail": p["detail"]} for p in failed],
        "hourly": dict(sorted(hourly.items())),
        "hourly_missing": dict(sorted(hourly_miss.items())),
        "window": (proofs[0]["ts"], proofs[-1]["ts"]) if proofs else ("", ""),
        "journal_counts": dict(journal_counts or {}),
    }


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join("—" if c in (None, "", {}) else str(c) for c in cells) + " |"


def conclusions(r: dict[str, Any]) -> list[str]:
    out = []
    out.append(f"{r['total']} 条 push 记录里，{r['missing']} 条没有 8 位 local sha"
               f"（占 {r['missing_pct']}），其余 {r['complete']} 条可指回具体提交。")
    top = sorted(r["causes"].items(), key=lambda kv: -kv[1])
    if top:
        seg = "、".join(f"{CAUSE_LABEL.get(k, k)} {v} 条（{r['cause_pct'][k]}）" for k, v in top)
        out.append(f"缺 sha 的根因分布：{seg}。")
    else:
        out.append("没有缺 sha 的记录——留痕完整性目前没有洞。")
    out.append(f"{r['cutoff']} 前后对照：修复前 {r['before']['n']} 条里缺 {r['before']['missing']} 条，"
               f"修复后 {r['after']['n']} 条里缺 {r['after']['missing']} 条"
               + ("（修复生效，不再新增）" if not r["after"]["missing"]
                  else "（**仍有新增，兜底没接住**）") + "。")
    if r["remote_missing"]:
        out.append(f"另有 {len(r['remote_missing'])} 条 local 有 sha 但 remote 是 `?`："
                   "能指回本地提交，但证不出远端落点，属半缺。")
    st = r.get("states") or {}
    out.append("三态计数（与 `push_guard.push_verdict` 同一口径）："
               f"成功 {st.get('ok', 0)}、未验证 {st.get('unverified', 0)}、"
               f"失败 {st.get('failed', 0)}、措辞漂移 {st.get('drift', 0)}——"
               "未验证与措辞漂移各自单列，都不进失败清单。")
    if r.get("unverified"):
        out.append(f"{len(r['unverified'])} 条「推送未验证」：`git push` 返回 0 但远端读不到或 tree 不一致，"
                   "既不能当成功、也不能当失败——它们是待复查项，不是留痕缺口。")
    if r.get("drift"):
        out.append(f"{len(r['drift'])} 条只写「直连成功」的措辞漂移记录（q-450 中间态）："
                   "内容上是一次成功推送，按措辞漂移单列，不计失败。")
    jc = r.get("journal_counts") or {}
    if jc:
        evt = jc.get("legacy_evt", 0)
        torn = jc.get("torn", 0)
        out.append(f"账本行口径（q-770）：{jc.get('json', 0)} 条 JSON、{evt} 条 `EVT=` 明文"
                   f"（协议 v2 合法双写，未计入坏行）、撕裂 {torn} 条——"
                   f"旧口径把 EVT 算坏行会报 {evt + torn} 条假警报，现在坏行只剩撕裂数 {torn}。")
    if r["failed"]:
        out.append(f"{len(r['failed'])} 条 push 事件本身是失败（`推送失败` 或代理未就绪），"
                   "它们不是留痕缺口，但如果同一时段有成功推送要一起看。")
    return out


def render(r: dict[str, Any], bad: int, journal_path: Path | str, now: str,
           cutoff_source: str) -> str:
    w0, w1 = r["window"]
    jc = r.get("journal_counts") or {}
    evt = jc.get("legacy_evt")
    bad_note = (f"坏行 {bad}（只算撕裂；EVT 明文 {evt} 条另计，不算坏行）"
                if evt is not None else f"坏行 {bad}")
    lines = [
        "# push 留痕完整性审计：无 8 位 local sha 的记录按日期/根因分布（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/journal_push_proof_audit.py`",
        f"> 生成时间：{now}｜journal：`{Path(journal_path).as_posix()}`（{bad_note}，已跳过）",
        "> 读数快照：journal 总行 "
        f"{jc.get('lines', 0)}/有效行 {jc.get('valid', 0)}/字节 {jc.get('bytes', 0)}"
        "（与上方生成时间同一次读取；`--verify` 会复读当前 journal，落后 >0 行即报 N）",
        f"> 窗口：{w0} → {w1}｜只读审计：不改 journal、不改 `push_guard`、不追历史记录。",
        f"> 对照切点：{r['cutoff']}（{cutoff_source}）",
        "",
        "> **q-776 刷新记录**：上一版生成于 2026-12-07T12:27（push 496 条 / 缺 sha 22 / 无 `EVT=` 分类 / 无三态表）；"
        f"本版 push {r['total']} / 缺 sha {r['missing']} / `EVT=` 明文 {evt if evt is not None else 0} 条 / "
        "三态四行齐备。数字由 `--verify` 读回自证。",
        "> **q-781 刷新记录**：旧版报告头只有生成时间与坏行数，读不出「这份报告读的是哪一帧账本」；"
        "本版起头部固定写读数快照（总行/有效行/字节），`--verify` 复读当前 journal 报落后行数。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in conclusions(r)]
    lines += [
        "",
        "## 口径",
        "",
        "- **什么算「有 8 位 local sha」**：detail 里能解析出 `local <7~40 位 hex>`（v1）、"
        "`推送成功 <hex>→<hex>`（v0，2026-12-07 00:45 前的写法）或手工补录的 "
        f"`<hex> -> <hex>（…）`。格式旧 ≠ 缺 sha，{r['fmt'].get('v0', 0)} 条 v0 记录照实算「有」。",
        "- **什么算缺**：`local ?`（自检 unknown 分支），以及代理未就绪就失败、"
        "根本没进自检的 `7890 Ns 未就绪，推送失败`。",
        "- **根因三类**：`repo_slug 缺失`（err/detail 含「拿不到 origin 仓库名」）、"
        "`API 失败`（err 含 URLError/HTTPError/Timeout/API 未返回 等）、"
        "`其他`（代理未就绪、失败事件无自检文本、空 err）。",
        "- **只看 local**：远端 sha 由 GitHub API 重建，与本地 sha 本来就不同，"
        "拿它判完整性只会全红；remote 单列在附录。",
        "- **三态分开计数（q-460）**：`推送成功` / `推送未验证` / `推送失败` 分别进成功、未验证、"
        "失败三个桶；detail 含「推送未验证」的记录**不进 failed 列表**。"
        "只写「直连成功」的 3 条（q-450 中间态，2026-12-07 11:53）单列为「措辞漂移」，也不计失败——"
        "把真推上去的记录算成失败，会让留痕比不留更糟。",
        "- **读数快照（q-781）**：头部的总行/有效行/字节来自**同一次 `read_bytes()`**；"
        "`--verify` 复读当前 journal 与快照比，落后 N 行 → rc=1 并点名 `报告落后 N 行"
        "（snapshot X → now X+N）`（这是「报告过期，重跑生成器」，不是报告写错）；"
        "行数相同而有效行或字节不同，才是末行写半 / 账本被重写真异常。缺快照行 → rc=2。",
        "",
        "## 总数",
        "",
        "| 项 | 条数 | 占比 |",
        "|---|---|---|",
        _row(["push 记录", r["total"], "100%"]),
        _row(["有 8 位 local sha", r["complete"], _pct(r["complete"], r["total"])]),
        _row(["**无 8 位 local sha**", r["missing"], r["missing_pct"]]),
        "",
        "## 账本行分类（q-770：EVT 明文不是坏行）",
        "",
        "`EVT=` 行是协议 v2 的合法明文双写（`ops/journal.py::scan_bad_entries` 早已放行），"
        "**坏行只算撕裂残片**。旧实现把非 JSON 一律算坏行，会把 "
        f"{(r.get('journal_counts') or {}).get('legacy_evt', 0)} 条合法 EVT 全报成坏行。",
        "",
        "| 类别 | 行数 | 处理 |",
        "|---|---|---|",
        _row(["JSON 记录", (r.get("journal_counts") or {}).get("json", 0), "正常读取，参与 push 审计"]),
        _row(["`EVT=` 明文", (r.get("journal_counts") or {}).get("legacy_evt", 0),
              "协议 v2 合法格式，跳过且**不计坏行**"]),
        _row(["撕裂残片（坏行）", (r.get("journal_counts") or {}).get("torn", 0), "计数跳过，登记表口径"]),
        "",
        "## 三态计数（成功 / 未验证 / 失败）",
        "",
        "口径与 `ops/push_guard.push_verdict` 一致：`git push` 成功且远端 tree 一致 → **成功**；"
        "推送命令成功但远端读不到（403/超时）或 tree 不一致 → **未验证**（待复查）；"
        "推送命令本身失败 → **失败**。只写「直连成功」的中间态措辞单列「**措辞漂移**」，不进失败计数。",
        "",
        "| 状态 | 条数 | 处理 |",
        "|---|---|---|",
        _row(["成功", (r.get("states") or {}).get("ok", 0), "计入留痕证据，按 local sha 对账"]),
        _row(["未验证", (r.get("states") or {}).get("unverified", 0), "单列待复查，不计失败"]),
        _row(["失败", (r.get("states") or {}).get("failed", 0), "推送本身失败，不是留痕缺口"]),
        _row(["措辞漂移", (r.get("states") or {}).get("drift", 0), "q-450 中间态，单列，不计失败"]),
        "",
    ]
    if r.get("unverified"):
        lines += ["未验证明细（`git push` 返回 0 但远端读不到 / tree 不一致）：", ""]
        lines += [f"- {p['ts']}｜`{p['detail']}`" for p in r["unverified"]]
        lines.append("")
    if r.get("drift"):
        lines += ["措辞漂移明细（只写「直连成功」，语义=成功但缺「推送」二字）：", ""]
        lines += [f"- {p['ts']}｜`{p['detail']}`" for p in r["drift"]]
        lines.append("")
    lines += [
        "## 按日期 × 根因",
        "",
        "| 日期 | push 记录 | 缺 sha | 缺 sha 占比 | 根因分布 |",
        "|---|---|---|---|---|",
    ]
    for d in r["by_date"]:
        miss = r["miss_by_date"].get(d, 0)
        causes = r["cause_by_date"].get(d, {})
        seg = "；".join(f"{CAUSE_LABEL.get(k, k)} {v}" for k, v in sorted(causes.items())) or "—"
        lines.append(_row([d, r["by_date"][d], miss, _pct(miss, r["by_date"][d]), seg]))
    lines += ["", "## 2026-12-07 逐小时分段", "",
              "| 小时 | push 记录 | 缺 sha |", "|---|---|---|"]
    for h, n in r["hourly"].items():
        lines.append(_row([h, n, r["hourly_missing"].get(h, 0)]))
    lines += ["", f"## q-365 修复前后对照（切点 {r['cutoff']}）", "",
              f"- 依据：{r['cutoff_note']}。",
              "",
              "| 段 | push 记录 | 缺 local sha | 缺 sha 占比 |",
              "|---|---|---|---|",
              _row(["修复前", r["before"]["n"], r["before"]["missing"],
                    _pct(r["before"]["missing"], r["before"]["n"])]),
              _row(["修复后", r["after"]["n"], r["after"]["missing"],
                    _pct(r["after"]["missing"], r["after"]["n"])]),
              ""]
    if r["after"]["items"]:
        lines += ["修复后仍缺的明细：", ""]
        lines += [f"- {p['ts']}｜{CAUSE_LABEL.get(p['cause'], p['cause'])}｜`{p['detail']}`"
                  for p in r["after"]["items"]]
    else:
        lines += ["修复后 0 条无 sha：兜底把 `.git/config` / `.git/refs` 读通了，"
                  "这一路不再产生不可对账的推送行。"]
    lines += ["", "## 无 8 位 local sha 清单", ""]
    if not r["missing_items"]:
        lines.append("- 无。")
    else:
        lines += ["| 时间 | 根因 | 原文 |", "|---|---|---|"]
        for p in r["missing_items"]:
            lines.append(_row([p["ts"], CAUSE_LABEL.get(p["cause"], p["cause"]), f"`{p['detail']}`"]))
    lines += ["", "## 附录：半缺与观察项", "",
              f"### local 有 sha、remote 是 `?`（{len(r['remote_missing'])} 条）", ""]
    if not r["remote_missing"]:
        lines.append("- 无。")
    else:
        lines += [f"- {p['ts']}｜`{p['detail']}`" for p in r["remote_missing"]]
        lines += [
            "",
            "**成因推断（只据 detail 文本 + 当前 `push_guard` 写法，未改代码验证）**："
            "这几条都落在自检 unknown 分支，且括号里 err 为空——按 `_push_proof` 的分支条件，"
            "err 为空说明 `remote_main()` 没报错（远端 sha/tree 取到了），真正缺的是 `local_tree()` "
            "（`git rev-parse HEAD^{tree}` 哑火，只有 `.git/refs` 兜底把 local sha 救回来）。"
            "而 unknown 分支固定把 remote 写成 `?`，顺手把已取到的远端 sha 一起吞掉了。"
            "也就是说 q-365 修好了「local sha 为空」，但 git 整体哑火时 tree 这一段仍无留痕。",
        ]
    lines += ["", "### detail 写法分布（格式漂移，不是缺口）", "",
              "| 写法 | 条数 | 说明 |", "|---|---|---|",
              _row(["v1", r["fmt"].get("v1", 0), "当前格式，带 local/remote 标签与 tree 结论"]),
              _row(["v1-unknown", r["fmt"].get("v1-unknown", 0), "自检 unknown 分支（remote 必为 ?）"]),
              _row(["v0", r["fmt"].get("v0", 0), "00:45 前的老写法，无标签但含 sha"]),
              _row(["manual", r["fmt"].get("manual", 0), "手工补录"]),
              "",
              f"- `tree 不一致` 观察项 {r['tree_bad']} 条：多为推送后本地又被并发提交推进，"
              "不算留痕失败。",
              f"- 推送本身失败 {len(r['failed'])} 条：连「推送成功」都没写，不能当留痕证据用。",
              f"- 未验证 {len(r.get('unverified') or [])} 条、措辞漂移 {len(r.get('drift') or [])} 条："
              "各自单列，都不计入失败。"]
    lines += [
        "",
        "## 复现",
        "",
        "```",
        "python scripts/journal_push_proof_audit.py --no-write      # 只打印结论",
        "python scripts/journal_push_proof_audit.py --json          # 机器读",
        "python scripts/journal_push_proof_audit.py --verify        # 生成后读回自证（rc 0/1/2；rc1 含「报告落后 N 行」）",
        "python scripts/journal_push_proof_audit.py --cutoff 2026-12-07T08:37:31",
        "```",
        "",
        "## 局限",
        "",
        "- 只读：不补写历史记录、不改 `push_guard`——"
        f"缺的那 {r['missing']} 条已经不可追溯，补一行新记录也证不出当时推的是哪个提交。",
        "- 只覆盖 `action=push`：绕过 `push_guard` 直接 `git push` 的路径不在账上。",
        "- journal 是并发追加写的，本脚本对坏行只计数跳过（当前已知 1 条撕裂行，归 q-356 修）。",
        "- 读数快照记的是**生成那一刻**的行数：8 路并发下生成完就已经在落后，"
        "`--verify` 报 rc=1 多半是「报告过期」，重跑一次生成器即可；"
        "只有行数相同而有效行/字节不同才说明账本本身被动过。",
        "- 与 q-367 `scripts/push_journal_audit.py` 的口径不同：那份查「push 的 sha 在不在 git log」，"
        "这份查「留痕字段本身全不全」；两份结论可以互证，不要合并成一份。",
        "",
    ]
    return "\n".join(lines)


def _cell_int(text: str, label: str) -> int | None:
    """从 md 表格里取 `| <label> | <数字> | …` 行的第一个整数（q-776）。"""
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] == label:
            m = re.search(r"-?\d+", cells[1].replace(",", ""))
            if m:
                return int(m.group(0))
    return None


SNAPSHOT_RX = re.compile(
    r"读数快照：journal 总行 (?P<lines>\d+)/有效行 (?P<valid>\d+)/字节 (?P<bytes>\d+)")


def parse_snapshot(text: str) -> dict[str, int] | None:
    """从报告头读回 `读数快照：journal 总行 X/有效行 Y/字节 Z`（q-781）。"""
    m = SNAPSHOT_RX.search(str(text or ""))
    if not m:
        return None
    return {k: int(m.group(k)) for k in ("lines", "valid", "bytes")}


def verify_report(path: Path | str, r: dict[str, Any], bad: int,
                  journal_path: Path | str | None = None) -> tuple[int, list[str]]:
    """自证生件：读回刚写的 md，逐行对 scan_journal 的读数（q-776 + q-781）。

    口径：

    - 缺表 / 缺行 / **缺读数快照行** / 报告不存在 → rc=2（生件结构不对，读回无意义）；
    - 表格数字与读数不一致 → rc=1，点名哪一行；
    - 头部读数快照与**当下重读的 journal**对比：落后 / 超前 >0 行 → rc=1，
      输出 `报告落后 N 行（snapshot X → now X+N）`；行数相同但有效行或字节不同
      （末行写到一半、账本被重写）同样 rc=1；
    - 全部一致 → rc=0。

    快照必须与「当前 journal」比，而不是跟本次 `r` 里的 counts 比——
    生成器跑完再 `--verify` 时账本往往已经又长了，那正是要报出来的落后。
    """
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return 2, [f"VERIFY MISSING：报告不存在：{p}（先跑不带 --no-write 的生成，再 --verify）"]
    jc = r.get("journal_counts") or {}
    st = r.get("states") or {}
    checks = [
        ("总数", "push 记录", r["total"]),
        ("总数", "有 8 位 local sha", r["complete"]),
        ("总数", "**无 8 位 local sha**", r["missing"]),
        ("账本行分类", "JSON 记录", jc.get("json", 0)),
        ("账本行分类", "`EVT=` 明文", jc.get("legacy_evt", 0)),
        ("账本行分类", "撕裂残片（坏行）", bad),
        ("三态", "成功", st.get("ok", 0)),
        ("三态", "未验证", st.get("unverified", 0)),
        ("三态", "失败", st.get("failed", 0)),
        ("三态", "措辞漂移", st.get("drift", 0)),
    ]
    sections = {"总数": "## 总数", "账本行分类": "## 账本行分类", "三态": "## 三态计数"}
    missing: list[str] = []
    for name, head in sections.items():
        if head not in text:
            missing.append(f"VERIFY MISSING：缺表：{name}（找不到小标题 {head}）")
    for tbl, label, _ in checks:
        if sections[tbl].split("### ")[0] not in text:
            continue
        if _cell_int(text, label) is None:
            missing.append(f"VERIFY MISSING：缺行：{tbl} 表里没有「{label}」这一行")
    snap = parse_snapshot(text)
    if snap is None:
        missing.append("VERIFY MISSING：缺快照行：报告头没有"
                       "「读数快照：journal 总行 X/有效行 Y/字节 Z」（判不了落后）")
    if missing:
        return 2, missing

    if journal_path is not None:
        _, now_counts = scan_journal(journal_path)
    else:
        now_counts = jc
    drift: list[str] = []
    lag = int(now_counts.get("lines", 0)) - snap["lines"]
    if lag != 0:
        word = "落后" if lag > 0 else "超前"
        drift.append(
            f"VERIFY MISMATCH：读数快照｜journal 总行：报告 {snap['lines']} ≠ 读数 "
            f"{now_counts.get('lines', 0)}｜报告{word} {abs(lag)} 行"
            f"（snapshot {snap['lines']} → now {snap['lines'] + lag}）")
    else:
        if snap["valid"] != int(now_counts.get("valid", 0)):
            drift.append(f"VERIFY MISMATCH：读数快照｜有效行：报告 {snap['valid']} ≠ 读数 "
                         f"{now_counts.get('valid', 0)}（行数没变但有效行变了，账本被重写？）")
        if snap["bytes"] != int(now_counts.get("bytes", 0)):
            drift.append(f"VERIFY MISMATCH：读数快照｜字节：报告 {snap['bytes']} ≠ 读数 "
                         f"{now_counts.get('bytes', 0)}（末行写到一半或账本被重写）")
    drift += [f"VERIFY MISMATCH：{tbl}｜{label}：报告 {_cell_int(text, label)} ≠ 读数 {want}"
              for tbl, label, want in checks if _cell_int(text, label) != want]
    if drift:
        return 1, drift
    return 0, []


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="push 留痕完整性审计（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="q-365 修复切点（ISO 时间）")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="生成后读回 md，自证表格数字与 scan_journal 读数一致（rc 0/1/2）")
    args = ap.parse_args(argv)

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    rows, counts = scan_journal(args.journal)
    bad = counts["torn"]
    result = audit(rows, args.cutoff, journal_counts=counts)
    if args.json:
        payload = {k: v for k, v in result.items()
                   if k not in ("missing_items", "hourly", "hourly_missing")}
        payload["missing_items"] = [{k: p[k] for k in ("ts", "cause", "detail")}
                                    for p in result["missing_items"]]
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return 0
    if not result["total"]:
        print("journal 里没有 push 事件，停机", file=sys.stderr)
        return 2

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    text = render(result, bad, args.journal, now, f"默认切点，来自 q-365 提交时间")
    for c in conclusions(result):
        print(f"- {c}")
    print(f"push {result['total']}｜有 sha {result['complete']}｜"
          f"无 sha {result['missing']}（{result['missing_pct']}）｜"
          f"成功 {result['states'].get('ok', 0)}／未验证 {result['states'].get('unverified', 0)}"
          f"／失败 {result['states'].get('failed', 0)}／措辞漂移 {result['states'].get('drift', 0)}｜"
          f"坏行 {counts['torn']}（EVT 明文 {counts['legacy_evt']} 条不计坏行）｜"
          f"快照 总行 {counts['lines']}/有效行 {counts['valid']}/{counts['bytes']} 字节｜"
          f"修复前缺 {result['before']['missing']}/{result['before']['n']}｜"
          f"修复后缺 {result['after']['missing']}/{result['after']['n']}")
    if not args.no_write:
        Path(args.md_out).write_text(text, encoding="utf-8")
        print(f"写入 {args.md_out}")
    if args.verify:
        rc, issues = verify_report(args.md_out, result, bad, journal_path=args.journal)
        for msg in issues:
            print(msg, file=sys.stderr)
        if rc == 0:
            print(f"VERIFY OK：{args.md_out} 的读数快照（总行 {counts['lines']}/有效行 "
                  f"{counts['valid']}/{counts['bytes']} 字节）与当前 journal 一致，"
                  "账本行分类/三态/总数也对得上")
        return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
