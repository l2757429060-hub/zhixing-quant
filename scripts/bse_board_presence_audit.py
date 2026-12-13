#!/usr/bin/env python3
"""scripts/bse_board_presence_audit.py — 北交所 920 整板缺席定性（q-724，只读）

背景（q-718 跑出来的）：09-05 的 eligible 名单有 315 只 920xxx（北交所），
今天 `data/` 下一份 `920*.csv` 都没有，也没有 `92` 子目录。这 315 只占了
q-718 全部 MISSING 的 86%。本脚本只回答一个问题：

**这 315 只是「池口径本来就不含北交所」、还是「整板数据被搬走/删掉」、还是「从来没落过盘」？**

判据（每条都要能落到文件上）：

1. **盘上存在性**：`data/` 全树 `920*.csv` 数量、是否存在 `92` 子目录；
2. **历史存在性**：`scripts/audit_research_universe.py` 的 `list_codes()` 遍历 `data/` 下
   *所有* 子目录（不是写死 00/30/60/68），所以 09-05 审计扫到 5518 个文件、eligible 含
   315 只 920 → 当天盘上必有 92 目录或 920 文件；
3. **现在的清单**：`ops/data_manifest.json`（12-07 18:19 生成）里 `data/92/` 条目数；
4. **口径证据**：抓取器是否支持 920 段（`utils/akshare_fetcher.py` 的 `('920000','920999')`）、
   选股侧是否把「北交所」当合法板块（`strategy/bucket_portfolio.py` 的 `BOARD_NAMES`）；
   任何配置/文档里是否明写「研究池不含北交所」；
5. **删除痕迹**：journal 里有没有 `data/92` 的删除/移动记录。

三态结论：

- `POLICY_EXCLUDED`：找到明写的口径排除 → 该改基线（把 920 从 eligible 剔掉），不是事故；
- `BOARD_REMOVED`：历史有、现在没有、且没有口径排除 → 整板被移走/删除，是数据事故；
- `NEVER_LANDED`：09-05 审计不该能扫到它们（如 list_codes 写死目录）→ 从未落盘。

证据不全（比如 manifest 缺、baseline 缺）时给 `UNDETERMINED`，并列出缺哪条，不许硬判。

只读：只读 CSV/JSON/源码与 journal，不写 `data/`、不重抓、不改配置。
退出码::

    0  审计完成（结论是哪一态都算完成）
    2  必要的证据文件缺失（baseline / data 目录），结论 UNDETERMINED

用法::

    python scripts/bse_board_presence_audit.py
    python scripts/bse_board_presence_audit.py --out-md reports/x.md --no-write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

DEFAULT_DATA = "data"
DEFAULT_BASELINE = "reports/data_quality/research_universe_audit_20260905.json"
DEFAULT_MANIFEST = "ops/data_manifest.json"
DEFAULT_JOURNAL = "data/logs/journal.jsonl"
DEFAULT_UNIVERSE_SCRIPT = "scripts/audit_research_universe.py"
DEFAULT_AK_FETCHER = "utils/akshare_fetcher.py"
DEFAULT_BUCKET = "strategy/bucket_portfolio.py"
DEFAULT_OUT_MD = "reports/bse_board_presence_2026.md"
DEFAULT_OUT_JSON = "reports/bse_board_presence_2026.json"
DEFAULT_POLICY_DOCS = ("GOAL.md", "AUTONOMY.md", "ops/agent_collab.md",
                       "strategy_lab/README.md", "ops/README.md")
POLICY_EXCLUDE_RE = re.compile(r"(不含|排除|剔除|不纳入|仅)[^。\n]{0,12}北交所|仅沪深")

POLICY_EXCLUDED = "POLICY_EXCLUDED"
BOARD_REMOVED = "BOARD_REMOVED"
NEVER_LANDED = "NEVER_LANDED"
UNDETERMINED = "UNDETERMINED"

EXIT_OK = 0
EXIT_NO_EVIDENCE = 2

BSE_PREFIX = "920"


@dataclass
class Presence:
    bse_files: int = 0
    dirs: list[str] = field(default_factory=list)
    has_92_dir: bool = False


@dataclass
class Audit:
    baseline_count: int = 0
    baseline_bse: int = 0
    presence: Presence = field(default_factory=Presence)
    manifest_92: int = -1          # -1 = manifest 缺失/读不动
    manifest_at: str = ""
    universe_lists_all_dirs: bool = False
    fetcher_supports_bse: bool = False
    policy_treats_bse: bool = False
    policy_exclusion_text: str = ""
    journal_deletion_hits: int = 0
    missing_evidence: list[str] = field(default_factory=list)
    verdict: str = UNDETERMINED
    reasons: list[str] = field(default_factory=list)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def scan_presence(data_dir: Path) -> Presence:
    p = Presence()
    if not data_dir.is_dir():
        return p
    p.dirs = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    p.has_92_dir = "92" in p.dirs
    p.bse_files = len(list(data_dir.rglob(f"{BSE_PREFIX}*.csv")))
    return p


def count_baseline_bse(baseline: Path) -> tuple[int, int]:
    text = _read_text(baseline)
    if not text:
        return 0, 0
    try:
        raw = json.loads(text)
    except ValueError:
        return 0, 0
    codes = raw.get("eligible_codes") or raw.get("codes") or []
    if isinstance(codes, dict):
        codes = list(codes)
    bse = [c for c in codes if str(c).startswith(BSE_PREFIX)]
    return len(codes), len(bse)


def manifest_92(manifest: Path) -> tuple[int, str]:
    text = _read_text(manifest)
    if not text:
        return -1, ""
    try:
        raw = json.loads(text)
    except ValueError:
        return -1, ""
    entries = raw.get("entries") or []
    n = sum(1 for e in entries if str(e.get("path", "")).startswith("data/92/"))
    return n, str(raw.get("generated_at", ""))


def universe_lists_all_dirs(script: Path) -> bool:
    """list_codes 是否遍历 data/ 下全部目录（是 → 09-05 能扫到 920 是硬证据）。"""
    text = _read_text(script)
    return bool(re.search(r"for\s+\w+\s+in\s+data_dir\.iterdir\(\)", text))


def fetcher_supports_bse(path: Path) -> bool:
    return "'920000'" in _read_text(path) or '"920000"' in _read_text(path)


def policy_treats_bse(path: Path) -> bool:
    text = _read_text(path)
    return "北交所" in text and "BOARD_NAMES" in text


def find_policy_exclusion(docs: Sequence[Path]) -> str:
    """在文档里找「明写不含北交所」的原文；找不到就返回空串（= 没有口径排除证据）。"""
    for p in docs:
        for line in _read_text(p).splitlines():
            if POLICY_EXCLUDE_RE.search(line):
                return line.strip()[:120]
    return ""


def journal_deletions(journal: Path) -> int:
    """journal 里 data/92 的删除/移动痕迹（只数含 delete/move 词的行）。"""
    if not journal.exists():
        return 0
    hits = 0
    with journal.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if "data/92" not in line:
                continue
            if any(w in line for w in ("delete", "remove", "rm ", "move", "搬", "删")):
                hits += 1
    return hits


def audit(data_dir: Path, baseline: Path, manifest: Path, journal: Path,
          universe: Path, fetcher: Path, bucket: Path,
          policy_docs: Sequence[Path] = ()) -> Audit:
    a = Audit()
    a.baseline_count, a.baseline_bse = count_baseline_bse(baseline)
    if a.baseline_count == 0:
        a.missing_evidence.append(f"基线缺失/无 eligible：{baseline}")
    if not data_dir.is_dir():
        a.missing_evidence.append(f"数据目录不存在：{data_dir}")
    a.presence = scan_presence(data_dir)
    a.manifest_92, a.manifest_at = manifest_92(manifest)
    if a.manifest_92 < 0:
        a.missing_evidence.append(f"manifest 缺失/读不动：{manifest}")
    a.universe_lists_all_dirs = universe_lists_all_dirs(universe)
    a.fetcher_supports_bse = fetcher_supports_bse(fetcher)
    a.policy_treats_bse = policy_treats_bse(bucket)
    a.policy_exclusion_text = find_policy_exclusion(policy_docs)
    a.journal_deletion_hits = journal_deletions(journal)
    a.verdict, a.reasons = classify(a)
    return a


def classify(a: Audit) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not a.missing_evidence and a.baseline_bse == 0:
        reasons.append("基线里根本没有 920xxx——问题不成立，重跑 q-718 看分母")
        return UNDETERMINED, reasons

    if a.presence.bse_files == 0 and a.presence.has_92_dir:
        reasons.append("有 92 目录但 0 个 920*.csv：板在目录在、文件没了")
    if a.presence.has_92_dir and a.presence.bse_files > 0:
        reasons.append("92 目录在且有文件——盘上并未缺席，q-718 的 MISSING 需要复跑核对")
        return UNDETERMINED, reasons

    # 口径排除：需要有明写的文字；只有「选股侧认识北交所」不算排除
    if a.policy_exclusion_text:
        reasons.append(f"找到口径排除原文：{a.policy_exclusion_text}")
        return POLICY_EXCLUDED, reasons

    if not a.universe_lists_all_dirs:
        reasons.append("09-05 审计的 list_codes 不是遍历全部目录，920 不可能被它扫到")
        return NEVER_LANDED, reasons

    # 到这里：09-05 必能扫到 920（list_codes 遍历全部目录），现在盘上 0 个
    reasons.append("09-05 审计 list_codes 遍历 data/ 全部子目录（硬证据：当天能扫到 920）")
    reasons.append(f"今天 data/ 下 920*.csv = {a.presence.bse_files}，92 目录 "
                   f"{'在' if a.presence.has_92_dir else '不在'}")
    if a.manifest_92 == 0:
        reasons.append(f"{a.manifest_at or 'manifest'} 时 data/92/ 条目已经是 0 → 缺席早于该时点")
    elif a.manifest_92 > 0:
        reasons.append(f"{a.manifest_at} 时 data/92/ 还有 {a.manifest_92} 条 → 是之后才没的")
    reasons.append(f"抓取器支持 920 段：{a.fetcher_supports_bse}；"
                   f"选股侧把北交所当合法板块：{a.policy_treats_bse}")
    reasons.append(f"journal 里 data/92 删除/移动记录：{a.journal_deletion_hits} 条")
    if a.journal_deletion_hits == 0:
        reasons.append("没有任何删除留痕 → 不能claim「谁删的」，只能说「盘上没了且有历史证据」")
    if a.missing_evidence:
        reasons.append("证据不全：" + "；".join(a.missing_evidence))
        return UNDETERMINED, reasons
    return BOARD_REMOVED, reasons


def render_markdown(a: Audit) -> str:
    L: list[str] = []
    add = L.append
    add("# 北交所 920 整板缺席定性（q-724，2026-12-08）")
    add("")
    add("## 结论")
    add("")
    if a.verdict == BOARD_REMOVED:
        add(f"**`BOARD_REMOVED`（整板被移走/删除，不是口径排除）**：09-05 的 eligible 名单里 "
            f"{a.baseline_bse} 只 920xxx，今天 `data/` 全树 `920*.csv` = {a.presence.bse_files}，"
            f"`92` 子目录{'在' if a.presence.has_92_dir else '不在'}；"
            f"`audit_research_universe.py` 的 `list_codes()` 遍历 `data/` 全部子目录，"
            f"所以 09-05 能扫到这 315 只本身就是「当天盘上有」的硬证据。")
    elif a.verdict == POLICY_EXCLUDED:
        add(f"**`POLICY_EXCLUDED`（口径排除）**：{a.policy_exclusion_text}")
    elif a.verdict == NEVER_LANDED:
        add("**`NEVER_LANDED`（从未落盘）**：09-05 审计的扫描口径并不能覆盖 920，"
            "那 315 只是名单侧写进来的，不是文件侧扫出来的。")
    else:
        add("**`UNDETERMINED`（证据不全，不硬判）**")
    add("")
    add("## 证据")
    add("")
    add("| 项 | 值 |")
    add("|---|---|")
    add(f"| 基线 eligible 只数 | {a.baseline_count} |")
    add(f"| 其中 920xxx | {a.baseline_bse} |")
    add(f"| 现在 data/ 下 920*.csv | {a.presence.bse_files} |")
    add(f"| data/ 子目录 | {', '.join(a.presence.dirs) or '-'} |")
    add(f"| 是否有 92 子目录 | {a.presence.has_92_dir} |")
    add(f"| manifest 里 data/92/ 条目 | {a.manifest_92 if a.manifest_92 >= 0 else '缺失'} "
        f"（{a.manifest_at or '-'}） |")
    add(f"| 09-05 审计 list_codes 遍历全部目录 | {a.universe_lists_all_dirs} |")
    add(f"| 抓取器支持 920 段 | {a.fetcher_supports_bse} |")
    add(f"| 选股侧把北交所当合法板块 | {a.policy_treats_bse} |")
    add(f"| journal 里 data/92 删除/移动记录 | {a.journal_deletion_hits} |")
    add("")
    add("## 推理链")
    add("")
    for r in a.reasons:
        add(f"- {r}")
    add("")
    add("## 建议（本任务不做，留给下一棒）")
    add("")
    add("- 若研究池本来就打算只看沪深：把 920xxx 从 `eligible_codes` 剔掉后重出一份基线，"
        "q-718 的回报立刻回到「只看沪深」，MISSING 从 365 降到 50。**这是最省事且诚实的一条**，"
        "但必须在 decisions_log 写清「池口径变更」，不能悄悄改。")
    add("- 若不能剔（北交所本来在策略可选板块里）：把 `92` 子目录的数据找回来，"
        "否则任何含北交所的选票/回测都会因为「文件不在」被静默排除，等于偷偷缩小了池子。")
    add("- 无论哪条，都要补一条 journal 留痕：整板何时、因何消失；现在 journal 里一条删除记录都没有，"
        "「谁删的」查不出来，只能查到「什么时候已经不在了」（manifest 12-07 18:19 已为 0）。")
    add("")
    add("## 边界")
    add("")
    add("- 只读：只读 CSV/JSON/源码/journal，不写 data/、不重抓、不改配置、不改基线。")
    add("- 不宣称「有人误删」：没有删除留痕，只能说盘上没了且有历史证据。")
    add("")
    return "\n".join(L)


def _now() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="seconds")


def dump_json(a: Audit) -> str:
    payload = {
        "schema": "bse-board-presence/v1",
        "generated_at_local": _now(),
        "verdict": a.verdict,
        "baseline_count": a.baseline_count,
        "baseline_bse": a.baseline_bse,
        "presence": {"bse_files": a.presence.bse_files, "dirs": a.presence.dirs,
                     "has_92_dir": a.presence.has_92_dir},
        "manifest_92": a.manifest_92,
        "manifest_at": a.manifest_at,
        "universe_lists_all_dirs": a.universe_lists_all_dirs,
        "fetcher_supports_bse": a.fetcher_supports_bse,
        "policy_treats_bse": a.policy_treats_bse,
        "journal_deletion_hits": a.journal_deletion_hits,
        "missing_evidence": a.missing_evidence,
        "reasons": a.reasons,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="北交所 920 整板缺席定性（只读）")
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--journal", default=DEFAULT_JOURNAL)
    ap.add_argument("--universe-script", default=DEFAULT_UNIVERSE_SCRIPT)
    ap.add_argument("--fetcher", default=DEFAULT_AK_FETCHER)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--policy-doc", action="append", default=None,
                    help="口径文档（可重复），默认 GOAL/AUTONOMY/agent_collab/lab README/ops README")
    ap.add_argument("--out-md", default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)

    docs = [Path(p) for p in (args.policy_doc or DEFAULT_POLICY_DOCS)]
    a = audit(Path(args.data_dir), Path(args.baseline), Path(args.manifest),
              Path(args.journal), Path(args.universe_script), Path(args.fetcher),
              Path(args.bucket), docs)
    md = render_markdown(a)
    if args.no_write:
        print(md)
    else:
        out = Path(args.out_md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        Path(args.out_json).write_text(dump_json(a) + "\n", encoding="utf-8")
        print(f"报告: {args.out_md}")
        print("结论:", a.verdict)
        for r in a.reasons:
            print(" -", r)
    return EXIT_NO_EVIDENCE if a.verdict == UNDETERMINED and a.missing_evidence else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
