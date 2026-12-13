"""ops/warn_audit.py —— 派工器 warn 噪声归并审计（q-761，只读）

问题：`journal.py` 的冷却键是 `(actor 家族, action, target 或 detail 首段)`，
派工器 warn 的 `target` 恒为空，所以不同 detail 只有「首个分类词」参与分键。
于是 journal stats 的「噪声 TOP5」只看得见一条 `dispatcher:<pid> warn → （target 空）`，
看不出「同一类问题 30 分钟里重复了多少次、合并倍率是多少、值不值得再收窗口」。

本脚本只读 `data/logs/journal.jsonl` 最近 N 小时（默认 6）里
`actor` 以 `dispatcher` 开头、`action=warn` 的行，做三件事：

1. 还原原始条数：q-466 的冷却把窗口内重复合并成一行，并在
   `同一问题窗内共 N 条（期间又 M 次｜xN）已合并｜首条 …｜<detail>` 里留下 N。
   `strip_wrapper()` 把这个壳剥掉，同时取出 N；没有壳的行算 1 条。
2. 按归一化粗键聚类：detail 去掉壳后，把时间戳、`pid 123`、`q-749` 和其他数字
   一律归一成占位符，再按 30 分钟分桶。输出每键的「原始条数 / 落盘行数 /
   窗口数 / 合并倍率」，`target` 空占比。
3. 与 journal 自己的冷却口径对账：直接 import `ops/journal.py` 的 `dedup_key()`，
   对比「journal 键数」与「本审计粗键数」，看现有冷却把哪些类并掉了、
   哪些类同键跨窗口还在反复。最后给出建议冷却键清单——**只建议，不改代码**。

rc：
  0 = 窗口内有可归并的噪声（某粗键原始条数 > 窗口数）
  1 = 窗口内无 dispatcher warn，或全部是一次性（无可归并）
  2 = 日志文件缺失/不可读

不改 dispatcher/journal 代码、不写 journal.jsonl、不碰 dedup.json；
只有 `--write` 会写报告（默认 reports/audit/warn_noise.md）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "audit" / "warn_noise.md"

WINDOW_SECONDS = 1800.0       # 与 journal.py DEDUP_WINDOW 对齐
LOOKBACK_HOURS = 6.0
CLOCK_SLACK = 60.0            # 允许 ts 比 now 略超前（时钟抖动）
KEY_MAX = 96                  # 粗键最长保留多少字符
TOP_N = 12

# 冷却收口行：同一问题窗内共 N 条（期间又 M 次｜xN）已合并｜首条 <ts>｜<detail>
# 注意括号里的「｜」会让按 ｜ 简单切分错位，必须用整段正则。
WRAP_RE = re.compile(
    r"^同一问题窗内共\s*(\d+)\s*条（期间又\s*(\d+)\s*次｜x(\d+)）已合并｜首条\s*([^｜]+)｜(.*)$"
)
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")
PID_RE = re.compile(r"(?i)pid\s*[=:：]?\s*\d+")
QID_RE = re.compile(r"q-\d+")
NUM_RE = re.compile(r"\d+")


def parse_ts(text: str) -> datetime | None:
    """解析 journal 的 ts；容忍秒/毫秒/时区后缀，坏值返回 None。"""
    s = (text or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def strip_wrapper(detail: str) -> tuple[str, int]:
    """剥掉冷却收口行的壳，返回 (原始 detail, 该窗原始条数)。

    `同一问题窗内共 16 条（期间又 15 次｜x16）已合并｜首条 <ts>｜reconcile｜…`
    → ("reconcile｜…", 16)。没有壳 → (detail, 1)。
    """
    text = (detail or "").strip()
    m = WRAP_RE.match(text)
    if not m:
        return text, 1
    total = int(m.group(1))
    return m.group(5).strip(), max(1, total)


def normalize_detail(detail: str) -> str:
    """粗键归一：去时间戳、pid、任务号与其余数字，留住问题分类的文字骨架。"""
    text = strip_wrapper(detail)[0]
    text = TS_RE.sub("<ts>", text)
    text = PID_RE.sub("pid #", text)
    text = QID_RE.sub("q-#", text)
    text = NUM_RE.sub("#", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:KEY_MAX]


def coarse_category(detail: str) -> str:
    """粗键的分类词（首个 ｜/：/| 之前那段），与 journal.detail_prefix 同源。"""
    text = strip_wrapper(detail)[0]
    for sep in ("｜", "|", "：", ":"):
        text = text.split(sep, 1)[0]
    return text.strip()[:24]


def bucket_of(ts: datetime) -> str:
    """30 分钟分桶（与冷却窗口同宽）：返回桶起点 ISO 串。"""
    minute = (ts.minute // 30) * 30
    return ts.replace(minute=minute, second=0, microsecond=0).isoformat()


def load_journal_module():
    """按文件路径加载 ops/journal.py，借用它真正的 dedup_key 口径，避免两套实现漂移。"""
    spec = importlib.util.spec_from_file_location("ops_journal_for_warn_audit",
                                                  ROOT / "ops" / "journal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_warn_rows(path: Path, now: datetime, hours: float) -> tuple[list[dict], str]:
    """读日志，返回 (窗口内 dispatcher warn 行, 错误)。错误非空表示不可读/缺失。"""
    if not path.exists():
        return [], f"日志不存在：{path}"
    cutoff = now - timedelta(hours=hours)
    horizon = now + timedelta(seconds=CLOCK_SLACK)
    rows: list[dict] = []
    bad = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return [], f"日志不可读：{exc}"
    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except ValueError:
            bad += 1
            continue
        if not isinstance(rec, dict):
            continue
        if not str(rec.get("actor") or "").startswith("dispatcher"):
            continue
        if str(rec.get("action") or "") != "warn":
            continue
        ts = parse_ts(str(rec.get("ts") or ""))
        if ts is None:
            continue
        # 统一到 naive 本地时间比较（journal ts 不带时区）
        if ts.tzinfo is not None:
            ts = ts.replace(tzinfo=None)
        if ts < cutoff or ts > horizon:
            continue
        rows.append({"ts": ts, "detail": str(rec.get("detail") or ""),
                     "target": str(rec.get("target") or ""),
                     "actor": str(rec.get("actor") or "")})
    return rows, ""


def audit(rows: list[dict], journal_mod=None) -> dict:
    """核心统计：还原原始条数、按粗键+30 分钟窗口聚类、与 journal 键对账。"""
    per_key: dict[str, dict] = {}
    windows: dict[str, set] = defaultdict(set)
    raw_total = 0
    wrap_lines = 0
    target_empty = 0
    journal_keys: set[str] = set()
    key_to_journal: dict[str, set] = defaultdict(set)
    journal_to_keys: dict[str, set] = defaultdict(set)

    for row in rows:
        underlying, count = strip_wrapper(row["detail"])
        ck = normalize_detail(row["detail"])
        raw_total += count
        if count > 1:
            wrap_lines += 1
        if not row["target"].strip():
            target_empty += 1
        windows[ck].add(bucket_of(row["ts"]))
        slot = per_key.setdefault(ck, {"key": ck, "category": coarse_category(row["detail"]),
                                       "lines": 0, "raw": 0, "first_ts": row["ts"],
                                       "last_ts": row["ts"], "samples": []})
        slot["lines"] += 1
        slot["raw"] += count
        slot["first_ts"] = min(slot["first_ts"], row["ts"])
        slot["last_ts"] = max(slot["last_ts"], row["ts"])
        if len(slot["samples"]) < 2 and underlying not in slot["samples"]:
            slot["samples"].append(underlying[:120])
        if journal_mod is not None:
            jk = journal_mod.dedup_key({"actor": row["actor"], "action": "warn",
                                        "target": row["target"], "detail": row["detail"]})
            journal_keys.add(jk)
            key_to_journal[ck].add(jk)
            journal_to_keys[jk].add(ck)

    for ck, slot in per_key.items():
        slot["windows"] = len(windows[ck])
        slot["merge_ratio"] = round(slot["raw"] / max(1, slot["windows"]), 2)
        slot["savings"] = slot["raw"] - slot["windows"]
        if journal_mod is not None:
            slot["journal_keys"] = sorted(key_to_journal.get(ck, ()))

    ordered = sorted(per_key.values(), key=lambda r: (-r["raw"], -r["lines"], r["key"]))
    suggested = [r for r in ordered if r["savings"] > 0]
    return {
        "rows": rows,
        "lines": len(rows),
        "wrap_lines": wrap_lines,
        "raw_total": raw_total,
        "window_total": sum(len(w) for w in windows.values()),
        "distinct_keys": len(per_key),
        "distinct_windows": len({(k, b) for k, w in windows.items() for b in w}),
        "target_empty": target_empty,
        "target_empty_ratio": (target_empty / len(rows)) if rows else 0.0,
        "merge_ratio": round(raw_total / max(1, sum(len(w) for w in windows.values())), 2),
        "top": ordered[:TOP_N],
        "suggested": suggested,
        "journal_keys": sorted(journal_keys),
        "key_to_journal": {k: sorted(v) for k, v in key_to_journal.items()},
        "journal_to_keys": {k: sorted(v) for k, v in journal_to_keys.items()},
    }


def rc_of(result: dict, error: str) -> int:
    if error:
        return 2
    return 0 if result.get("suggested") else 1


def render_report(result: dict, error: str, journal_path: Path, now: datetime,
                  hours: float, journal_window: float | None,
                  today_stats: tuple[int, int] | None) -> str:
    rc = rc_of(result, error)
    lines: list[str] = []
    add = lines.append
    add("# 派工器 warn 噪声归并审计（q-761）")
    add("")
    add(f"- 生成时间：{now.isoformat(timespec='seconds')}")
    add(f"- 日志：`{journal_path}`（只读）")
    start = now - timedelta(hours=hours)
    add(f"- 窗口：最近 {hours:g} 小时（{start.isoformat(timespec='seconds')} → "
        f"{now.isoformat(timespec='seconds')}）")
    add("- 口径：`actor` 以 `dispatcher` 开头 + `action=warn`；粗键 = detail 去壳后"
        "把时间戳/`pid`/`q-<id>`/数字归一成占位符；按 30 分钟分桶")
    add("")
    if error:
        add(f"**日志不可读：{error}**　rc=2")
        add("")
        add("## 复跑")
        add("")
        add("```")
        add("python ops/warn_audit.py --write")
        add("```")
        return "\n".join(lines) + "\n"

    if not result["lines"]:
        add("**窗口内没有 dispatcher warn**：无噪声可归并，rc=1。")
        add("")
        add("## 复跑")
        add("")
        add("```")
        add("python ops/warn_audit.py --write")
        add("```")
        return "\n".join(lines) + "\n"

    add("## 1. 总览")
    add("")
    add("| 指标 | 值 | 说明 |")
    add("|---|---|---|")
    add(f"| 落盘行数 | {result['lines']} | 日志里真实存在的行 |")
    add(f"| 还原原始条数 | {result['raw_total']} | 收口行里的 xN 累加后还原 |")
    add(f"| 30 分钟窗口数（键×窗） | {result['window_total']} | 同键同窗只该留 1 行 |")
    add(f"| 合并倍率 | {result['merge_ratio']} | 原始条数 / 窗口数 |")
    add(f"| 粗键数 | {result['distinct_keys']} | 归一化后的问题类别数 |")
    add(f"| target 空占比 | {result['target_empty_ratio']:.1%} "
        f"({result['target_empty']}/{result['lines']}) | 派工器现场 target 恒空 |")
    add("")
    add("## 2. TOP 粗键（按还原原始条数）")
    add("")
    add("| # | 粗键 | 分类词 | 落盘行 | 原始条数 | 窗口数 | 合并倍率 | 首条 | 末条 |")
    add("|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(result["top"], 1):
        key = r["key"].replace("|", "\\|")
        if len(key) > 64:
            key = key[:61] + "…"
        add(f"| {i} | `{key}` | {r['category']} | {r['lines']} | {r['raw']} | "
            f"{r['windows']} | {r['merge_ratio']} | {r['first_ts'].strftime('%m-%d %H:%M')} | "
            f"{r['last_ts'].strftime('%m-%d %H:%M')} |")
    add("")
    add("样例：")
    for i, r in enumerate(result["top"][:5], 1):
        if r["samples"]:
            add(f"{i}. `{r['samples'][0]}`")
    add("")
    add("## 3. 与 journal stats 冷却口径对账")
    add("")
    add(f"- journal 冷却窗口 = {int(journal_window) if journal_window else '?'}s；"
        f"本审计分桶 = {int(WINDOW_SECONDS)}s："
        f"{'一致' if journal_window and int(journal_window) == int(WINDOW_SECONDS) else '不一致，需下调口径'}")
    if today_stats is not None:
        total, disp = today_stats
        add(f"- 今日（{now.date().isoformat()}）warn 落盘总行 {total} 条（stats 同口径重算），"
            f"其中 dispatcher {disp} 条；本审计按当日 ts 重算 dispatcher warn "
            f"{result['today_lines']} 条：{'一致' if result['today_lines'] == disp else '不一致'}")
    add(f"- 冷却键数：journal {len(result['journal_keys'])} 个，本审计粗键 {result['distinct_keys']} 个。")
    wrap_key = next((jk for jk in result["journal_keys"]
                     if jk.split(chr(31))[-1].startswith("detail:同一问题窗内共")), None)
    if wrap_key:
        add(f"- 差异① 收口行自成一键：`{wrap_key.split(chr(31))[-1][:44]}` 这一键独占了 "
            f"{result['wrap_lines']} 行收口行（覆盖 "
            f"{len(result['journal_to_keys'].get(wrap_key, []))} 个粗键），"
            f"`journal.py stats` 的 TOP5 因此看不见具体分类。")
    multi = [(jk, cks) for jk, cks in result["journal_to_keys"].items()
             if len(cks) > 1 and jk != wrap_key]
    if multi:
        add(f"- 差异② journal 同键并多类（收口行除外，{len(multi)} 个键）：")
        for jk, cks in multi[:8]:
            cats = "、".join(sorted({c.split("｜", 1)[0][:24] for c in cks}))
            add(f"  - `{jk.split(chr(31))[-1][:40]}` ← {len(cks)} 个粗键：{cats}"
                f"（同属一类，属合理合并；但 `journal.py stats` 看不到这几种形态的分流）")
    else:
        add("- 差异② 无：现有冷却没有把不同问题类别并在一起（收口行除外）。")
    marginal = result["lines"] - result["window_total"]
    add(f"- 净效果：现有冷却把原始 {result['raw_total']} 条压成落盘 {result['lines']} 行"
        f"（倍率 {result['merge_ratio']}）；按本审计「粗键 + 30 分钟」再收一层，"
        f"落盘还能从 {result['lines']} 行降到 {result['window_total']} 行（再省 {marginal} 行）。")
    add("")
    add("## 4. 建议冷却键清单（只建议，不改代码）")
    add("")
    if not result["suggested"]:
        add("无：窗口内所有 dispatcher warn 都是每键仅一行，无需再收紧。")
    else:
        add("| 粗键 | 原始/窗口 | 建议 |")
        add("|---|---|---|")
        for r in result["suggested"][:TOP_N]:
            key = r["key"].replace("|", "\\|")
            if len(key) > 48:
                key = key[:45] + "…"
            advise = ("同键跨窗口反复出现：建议该分类词进冷却键后把窗口拉到 2h，"
                      "或连续 3 个窗口只补一条「持续 N 窗」汇总")
            if r["raw"] / max(1, r["windows"]) >= 10:
                advise = ("单窗内已合并（xN 生效），跨窗仍每窗重来：建议 2h 窗口 + "
                          "每键每窗只落一条带累计数的汇总")
            add(f"| `{key}` | {r['raw']}/{r['windows']} | {advise} |")
        add("")
        upstream = [r for r in result["suggested"] if r["category"] in {"口径差", "slot_task_mismatch"}]
        if upstream:
            add("另一类不是日志问题，是上游问题："
                f"{len(upstream)} 个粗键（{ '、'.join(sorted({r['category'] for r in upstream})) }）"
                "都源于「槽位已派、claim 没来」，冷却只能少写日志，不能消掉派出→未认领这件事；"
                "根治要落在派出/认领流程，不应靠调冷却窗口。")
    add("")
    add("## 5. 验收读数")
    add("")
    add(f"- rc={rc}（0 有噪声可归并 / 1 无 / 2 日志缺失）")
    add(f"- records={result['lines']}｜raw={result['raw_total']}｜"
        f"windows={result['window_total']}｜merge_ratio={result['merge_ratio']}｜"
        f"target_empty={result['target_empty_ratio']:.1%}｜keys={result['distinct_keys']}")
    add("")
    add("## 6. 复跑")
    add("")
    add("```")
    add("python ops/warn_audit.py            # 打屏，rc 同上")
    add("python ops/warn_audit.py --write    # 落盘本报告")
    add("python ops/warn_audit.py --hours 12 --now 2026-12-08T04:15:00")
    add("```")
    return "\n".join(lines) + "\n"


def today_warn_breakdown(path: Path, day: str) -> tuple[int, int]:
    """与 journal.py stats 同口径重算当天 warn：返回 (warn 总行数, 其中 dispatcher 行数)。

    stats 的「噪声 TOP5」是按 `(actor, action, target)` 聚合的，不会单独给
    dispatcher 一行；这里把两本账都算出来，报告里才能说清「和 stats 的哪个数字对上了」。
    """
    total = disp = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0, 0
    for line in lines:
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if not str(rec.get("ts") or "").startswith(day) or rec.get("action") != "warn":
            continue
        total += 1
        if str(rec.get("actor") or "").startswith("dispatcher"):
            disp += 1
    return total, disp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工器 warn 噪声归并审计（只读）")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL), help="journal.jsonl 路径")
    ap.add_argument("--hours", type=float, default=LOOKBACK_HOURS, help="回溯小时数（默认 6）")
    ap.add_argument("--now", default="", help="参考时间 ISO（默认当前本地时间）")
    ap.add_argument("--write", nargs="?", const=str(DEFAULT_REPORT), default="",
                    help="写报告（默认 reports/audit/warn_noise.md）")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="默认报告路径")
    ap.add_argument("--json", action="store_true", help="stdout 额外输出 JSON 摘要")
    args = ap.parse_args(argv)

    path = Path(args.path)
    now = parse_ts(args.now) if args.now else datetime.now()
    if now is None:
        print("warn_audit: --now 不是合法时间", file=sys.stderr)
        return 2

    rows, error = read_warn_rows(path, now, max(0.1, args.hours))
    journal_mod = None
    journal_window = None
    try:
        journal_mod = load_journal_module()
        journal_window = journal_mod.dedup_window()
    except Exception as exc:  # pragma: no cover - 只在仓库被破坏时发生
        print(f"warn_audit: 加载 ops/journal.py 失败：{exc}", file=sys.stderr)

    result = audit(rows, journal_mod)
    today_stats = today_warn_breakdown(path, now.date().isoformat()) if not error else (0, 0)
    # 独立两路：这一路数「6h 窗内且 ts 属今天」的行，today_stats 那一路直接扫全文按 ts 前缀数
    result["today_lines"] = sum(1 for r in rows if r["ts"].date() == now.date()) if not error else 0
    rc = rc_of(result, error)

    if error:
        print(f"warn_audit: {error}", file=sys.stderr)
    else:
        print(f"warn_audit: {result['lines']} 行｜原始 {result['raw_total']} 条｜"
              f"窗口 {result['window_total']}｜倍率 {result['merge_ratio']}｜"
              f"target 空 {result['target_empty_ratio']:.1%}｜粗键 {result['distinct_keys']}｜rc={rc}")
        for r in result["top"][:5]:
            print(f"  {r['raw']:>5} 条/{r['windows']:>3} 窗（{r['merge_ratio']}x）{r['key'][:80]}")

    if args.json:
        summary = {k: v for k, v in result.items() if k not in {"rows", "top", "suggested"}}
        summary["rc"] = rc
        print(json.dumps(summary, ensure_ascii=False, default=str))

    report_path = Path(args.write) if args.write else None
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        text = render_report(result, error, path, now, args.hours, journal_window,
                             today_stats if not error else None)
        report_path.write_text(text, encoding="utf-8")
        print(f"warn_audit: 报告已写入 {report_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
