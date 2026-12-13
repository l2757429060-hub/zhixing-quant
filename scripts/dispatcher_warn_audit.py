"""scripts/dispatcher_warn_audit.py — warn「空 target」三档归因（只读，q-570）

为什么需要它：
    `python ops/journal.py stats --date 2026-12-07` 报「error/warn 共 5368 条」，
    其中 5350 条 target 为空、几乎全是 dispatcher 的 reconcile / slot_task_mismatch。
    stats 只能告诉你「谁多」，说不清两件性质完全不同的事：

    ① 静默心跳噪声：派工器 5 秒一轮体检，同一句话（同一指纹）在冷却窗口内反复写。
       这类行**重复本身就是全部内容**，去掉重复不损失事实，降的是 journal 体积；
    ② 真丢 target：一次性、且 detail 里点名的对象（任务号 / 锁文件 / 进程）在同一
       actor 的其它事件里**是作为 target 落过盘的**——说明该字段本来就有，只是这一
       类告警写丢了。这类行按 target 过滤的消费方（tail/drift/报表）会整条漏掉。

既有 `scripts/dispatcher_noise_audit.py`（q-529）回答的是「谁在刷、还在不在刷」，
本脚本回答的是「丢字段还是重复」——两条口径互补，不互相替代；数字可交叉核对。

判定口径（写死在常量里，改口径要连报告一起重算）：
    - 指纹 fingerprint = (actor, action, 归一化 detail)：
      先遮掉 ISO 时间戳与裸数字（pid、条数、耗时），**保留任务号 q-123**，
      所以「q-444 的同一句话」是一种指纹，「q-449 的同一句话」是另一种；
    - 冷却窗口 cooldown（默认 1800s，与 journal 的合并窗口同量级）：
      同一指纹相邻两条间隔 **> cooldown** 才算新一段；间隔 == cooldown 仍算同一段；
    - 三档（按顺序判定，先中先算）：
        1. `with_target`   —— 带 target 的 warn/error，不属于本问题域（只计数）；
        2. `heartbeat`     —— target 为空，且同一指纹在一段内出现 ≥2 次（重复即噪声）；
        3. `target_lost`   —— target 为空、指纹只出现 1 次（一次性事实），且满足其一：
                             (a) 同 actor 同家族（detail 第一个「｜」之前）存在带 target 的
                                 warn 条目 —— 同一代码路径本来会写 target；
                             (b) detail 点名的对象（q-xxx / *.lock / *.py / pid）在同一 actor
                                 的其它事件里出现过非空 target —— 对象是可机器识别的，字段丢了；
        4. `other`         —— 其余（空 target 的一次性行、且对象在别处也没当过 target）。

退出码：0 无 target_lost｜2 有 target_lost（需要补字段）｜1 参数非法或 journal 读不出。

用法：
    python scripts/dispatcher_warn_audit.py
    python scripts/dispatcher_warn_audit.py --json
    python scripts/dispatcher_warn_audit.py --since 2026-12-07T00:00 --cooldown 1800
    python scripts/dispatcher_warn_audit.py --top 5 --examples 3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
JOURNAL_DEFAULT = ROOT / "data" / "logs" / "journal.jsonl"

WARN_ACTIONS = ("warn", "error")
DEFAULT_COOLDOWN_SEC = 1800
TOP_N = 8
EXAMPLES_N = 3

BUCKET_ORDER = ("with_target", "heartbeat", "target_lost", "other")
BUCKET_LABEL = {
    "with_target": "带 target（不在本问题域）",
    "heartbeat": "静默心跳噪声（空 target + 同指纹重复）",
    "target_lost": "真丢 target（一次性事实，对象在别处当过 target）",
    "other": "其他（空 target 的一次性行，对象别处也没当过 target）",
}

# 归一化时先保护、后还原的占位符
_TASK_RE = re.compile(r"q-\d+", re.IGNORECASE)
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T?\d{0,2}:?\d{0,2}:?\d{0,2}")
_DIGITS_RE = re.compile(r"\d+")
_TASK_TOKEN = "\x00{}\x00"          # 占位符本身**不能含数字**，否则会被 _DIGITS_RE 吃掉


def _task_token(i: int) -> str:
    """第 i 个任务号的占位符：用私用区字符编号，避开裸数字遮罩。"""
    return _TASK_TOKEN.format(chr(0xE000 + i))

# detail 里可被当作 target 的对象引用：任务号 / 点号路径 / 进程号
_OBJ_PATTERNS = (
    re.compile(r"q-\d+", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9_./\\-]*\.(?:lock|py|json|jsonl|md|csv|ps1)"),
    re.compile(r"b-\d+", re.IGNORECASE),
)


def _import_noise():
    """复用 q-529 的 journal 读取口径，避免两套坏行计数。"""
    try:
        from scripts.dispatcher_noise_audit import filter_window, load_rows, parse_ts
    except ImportError:                                  # 直接 `python scripts/xxx.py` 时
        from dispatcher_noise_audit import filter_window, load_rows, parse_ts
    return load_rows, parse_ts, filter_window


def normalize_detail(detail: object, task_ids: list[str] | None = None) -> str:
    """detail → 指纹正文。遮时间戳与裸数字，保留任务号（不同任务算不同指纹）。

    `task_ids` 可按出现顺序收集 detail 里点到的任务号，供 (b) 判据使用。
    """
    text = str(detail or "").strip()
    if not text:
        return ""
    text = _ISO_RE.sub("<ts>", text)
    kept: list[str] = []

    def _keep(m: re.Match) -> str:
        kept.append(m.group(0).lower())
        return _task_token(len(kept) - 1)

    text = _TASK_RE.sub(_keep, text)
    text = _DIGITS_RE.sub("#", text)
    for i, task in enumerate(kept):
        text = text.replace(_task_token(i), task)
    if task_ids is not None:
        task_ids.extend(kept)
    return " ".join(text.split())


def family_of(detail: object) -> str:
    """家族 = detail 第一个「｜/|」之前那段，**归一化后**再去掉具体任务号。

    家族只回答「哪一类告警」，所以 `额度熔断…q-301` 与 `…q-555` 必须同族；
    不归一化的话任务号会把同一类告警拆成一族一条，规则 (a) 永远对不上。
    """
    head = re.split(r"[｜|]", str(detail or ""), maxsplit=1)[0].strip()
    text = normalize_detail(head)
    return re.sub(r"q-\d+", "q-*", text)[:60]


def object_refs(detail: object) -> set[str]:
    """detail 里点名的对象：任务号、点号路径、b-xxx 条目。"""
    text = str(detail or "")
    refs: set[str] = set()
    for pat in _OBJ_PATTERNS:
        for hit in pat.findall(text):
            refs.add(hit.strip().lower())
    return {r for r in refs if r}


def burst_stats(stamps: list[datetime], cooldown_sec: int) -> dict:
    """按冷却窗口切段，返回段数 / 最长一段的条数 / 首末时间 / 最大段内间隔。"""
    if not stamps:
        return {"bursts": 0, "max_run": 0, "max_gap": None}
    ordered = sorted(stamps)
    runs: list[int] = [1]
    gaps: list[float] = []
    for prev, cur in zip(ordered, ordered[1:]):
        gap = (cur - prev).total_seconds()
        gaps.append(gap)
        if gap > cooldown_sec:
            runs.append(1)
        else:
            runs[-1] += 1
    return {
        "bursts": len(runs),
        "max_run": max(runs),
        "max_gap": max(gaps) if gaps else None,
    }


def build_groups(rows: list[dict], *, cooldown_sec: int, parse_ts) -> tuple:
    """把 warn/error 行按 (actor, action, 指纹) 聚合。

    返回 ``(组列表, 无时间戳行数, 每 actor 的 target 集合, 写过 target 的家族集合)``。
    """
    groups: dict[tuple, dict] = {}
    untimed = 0
    # 全量行（含非 warn 的 launch/claim/done）都参与「哪些对象当过 target」，
    # 否则对象对照永远只能在自己这一档 warn 里找，规则 (b) 会失效。
    actor_targets: dict[str, set[str]] = defaultdict(set)
    all_targets: set[str] = set()
    for rec in rows:
        target = str(rec.get("target") or "").strip()
        if target:
            actor = str(rec.get("actor") or "")
            actor_targets[actor].add(target.lower())
            all_targets.add(target.lower())
    for rec in rows:
        if str(rec.get("action") or "") not in WARN_ACTIONS:
            continue
        ts = parse_ts(rec.get("ts"))
        if ts is None:
            untimed += 1
            continue
        tasks: list[str] = []
        norm = normalize_detail(rec.get("detail"), tasks)
        actor = str(rec.get("actor") or "")
        action = str(rec.get("action") or "")
        target = str(rec.get("target") or "").strip()
        key = (actor, action, norm)
        g = groups.get(key)
        if g is None:
            g = groups[key] = {
                "actor": actor, "action": action, "fingerprint": norm,
                "family": family_of(rec.get("detail")),
                "count": 0, "stamps": [], "first": ts, "last": ts,
                "with_target": 0, "detail": str(rec.get("detail") or ""),
                "refs": set(), "targets": set(),
            }
        g["count"] += 1
        g["stamps"].append(ts)
        g["first"] = min(g["first"], ts)
        g["last"] = max(g["last"], ts)
        if target:
            g["with_target"] += 1
            g["targets"].add(target.lower())
        g["refs"].update(object_refs(rec.get("detail")))
    # 同一 actor 下哪些**家族**写过 target（规则 (a)：同一代码路径本来会写 target）
    family_with_target: set[tuple[str, str]] = set()
    for g in groups.values():
        if g["with_target"]:
            family_with_target.add((g["actor"], g["family"]))
    out: list[dict] = []
    for g in groups.values():
        stats = burst_stats(g["stamps"], cooldown_sec)
        g.update(stats)
        out.append(g)
    return out, untimed, actor_targets, family_with_target, all_targets


def classify(group: dict, actor_targets: dict[str, set[str]],
             family_with_target: set[tuple[str, str]], *,
             all_targets: set[str] | None = None,
             target_scope: str = "actor") -> str:
    """三档 + 其他。顺序有意义：先看有没有 target，再看是不是重复，最后才判丢字段。

    ``target_scope="actor"``（默认，按验收口径「同 actor 有带 target 的同类条目可对照」）
    只认同一 actor 的 target；``"global"`` 放宽到整本 journal（跨派工器实例同号也算可识别），
    用来量「换个口径会多出多少条」的敏感度。
    """
    if group["with_target"]:
        return "with_target"
    if group["max_run"] >= 2:
        return "heartbeat"
    if (group["actor"], group["family"]) in family_with_target:
        return "target_lost"
    pool = (all_targets or set()) if target_scope == "global" else actor_targets.get(group["actor"], set())
    if group["refs"] & pool:
        return "target_lost"
    return "other"


def audit(rows: list[dict], *, cooldown_sec: int = DEFAULT_COOLDOWN_SEC, parse_ts=None,
          target_scope: str = "actor") -> dict:
    """纯函数口径：喂 journal 行，出三档计数、TOP actor、放大倍数。"""
    if parse_ts is None:
        parse_ts, _, _ = _import_noise()
    if target_scope not in ("actor", "global"):
        raise ValueError(f"target_scope 只支持 actor/global：{target_scope}")
    groups, untimed, actor_targets, family_with_target, all_targets = build_groups(
        rows, cooldown_sec=cooldown_sec, parse_ts=parse_ts)
    for g in groups:
        g["bucket"] = classify(g, actor_targets, family_with_target,
                              all_targets=all_targets, target_scope=target_scope)
    # 组内多个 target（同指纹理论上不会）保守取第一个
    bucket_lines = Counter()
    bucket_groups = Counter()
    for g in groups:
        bucket_lines[g["bucket"]] += g["count"]
        bucket_groups[g["bucket"]] += 1
    total_lines = sum(bucket_lines.values())
    actor_lines = Counter()
    actor_buckets: dict[str, Counter] = defaultdict(Counter)
    for g in groups:
        actor_lines[g["actor"]] += g["count"]
        actor_buckets[g["actor"]][g["bucket"]] += g["count"]
    return {
        "total_lines": total_lines,
        "unique_fingerprints": len(groups),
        "untimed_lines": untimed,
        "cooldown_sec": cooldown_sec,
        "buckets": {b: {"lines": bucket_lines.get(b, 0),
                        "groups": bucket_groups.get(b, 0)} for b in BUCKET_ORDER},
        "amplification": round(total_lines / len(groups), 2) if groups else 0.0,
        "top_actors": [
            {"actor": a, "lines": n, "buckets": dict(actor_buckets[a])}
            for a, n in actor_lines.most_common(TOP_N)
        ],
        "groups": groups,
    }


def _fmt_ts(ts: datetime | None) -> str:
    return ts.strftime("%H:%M:%S") if ts else "-"


def examples_of(summary: dict, bucket: str, limit: int = EXAMPLES_N) -> list[dict]:
    """每档取条数最多的几条做样例（同档内按条数、再按时间倒序）。"""
    picked = [g for g in summary["groups"] if g["bucket"] == bucket]
    picked.sort(key=lambda g: (-g["count"], g["last"], g["actor"]))
    return picked[:limit]


def render_text(summary: dict, *, top: int = TOP_N, examples: int = EXAMPLES_N) -> str:
    lines: list[str] = []
    total = summary["total_lines"]
    uniq = summary["unique_fingerprints"]
    lines.append(f"journal warn/error 总行数：{total}｜去重指纹：{uniq}｜"
                 f"放大倍数：{summary['amplification']}x｜冷却窗口：{summary['cooldown_sec']}s")
    if summary["untimed_lines"]:
        lines.append(f"注意：{summary['untimed_lines']} 行没有可解析的 ts，未参与分段（单列计数）")
    lines.append("")
    lines.append("三档判定：")
    for b in BUCKET_ORDER:
        st = summary["buckets"][b]
        share = f"{st['lines'] / total * 100:5.1f}%" if total else "  -  "
        lines.append(f"  {b:<12} {st['lines']:>6} 条（{share}）｜{st['groups']:>4} 个指纹｜"
                     f"{BUCKET_LABEL[b]}")
    lines.append("")
    lines.append(f"刷屏 TOP{min(top, len(summary['top_actors']))} actor：")
    for row in summary["top_actors"][:top]:
        detail = "｜".join(f"{k}={v}" for k, v in sorted(row["buckets"].items(), key=lambda kv: -kv[1]))
        lines.append(f"  {row['lines']:>6} 条｜{row['actor']:<18}｜{detail}")
    for bucket in ("heartbeat", "target_lost", "other"):
        picked = examples_of(summary, bucket, examples)
        if not picked:
            continue
        lines.append("")
        lines.append(f"样例（{BUCKET_LABEL[bucket]}）：")
        for g in picked:
            times = f"{_fmt_ts(g['first'])}~{_fmt_ts(g['last'])}"
            runs = f"段数={g['bursts']} 最长一段={g['max_run']}"
            lines.append(f"  [{g['count']} 条｜{g['actor']}｜{times}｜{runs}] {g['detail'][:120]}")
    cross = summary.get("cross_scope")
    if cross:
        lines.append("")
        lines.append(f"口径敏感度（target_scope=global）：真丢 target 变为 "
                     f"{cross['target_lost_lines']} 条 / {cross['target_lost_groups']} 个指纹"
                     f"（相对默认口径多 {cross['added_groups']} 组）")
        for text in cross["added_examples"]:
            lines.append(f"  例：{text}")
    return "\n".join(lines)


def advice(summary: dict) -> list[str]:
    """收敛建议：只针对三档里量最大的那一档，不写通用套话。"""
    buckets = summary["buckets"]
    out: list[str] = []
    hb, lost = buckets["heartbeat"]["lines"], buckets["target_lost"]["lines"]
    if hb:
        worst = [g for g in summary["groups"] if g["bucket"] == "heartbeat"]
        worst.sort(key=lambda g: -g["count"])
        out.append(
            f"心跳档 {hb} 条：TOP 指纹「{worst[0]['detail'][:60]}」重复 {worst[0]['count']} 次、"
            f"最长一段 {worst[0]['max_run']} 条。同一段内只留首条 + 段末汇总即可，"
            f"不必改告警内容；派工器重启会清 `_MISMATCH_STATE`，重启潮就是刷屏潮。")
    if lost:
        worst = [g for g in summary["groups"] if g["bucket"] == "target_lost"]
        worst.sort(key=lambda g: -g["count"])
        out.append(
            f"真丢 target 档 {lost} 条、{len(worst)} 个指纹：以「{worst[0]['family']}」为主，"
            f"detail 里点名 {sorted(worst[0]['refs'])[:3]}，但 target 为空。"
            f"这些对象在同一 actor 的其它事件里是 target，补上字段即可被 target 过滤的消费方看到。")
    if not hb and not lost:
        out.append("两档皆空：当前窗口内没有重复刷屏，也没有丢 target 的一次性事实。")
    return out


def main(argv: list[str] | None = None) -> int:
    load_rows, parse_ts, filter_window = _import_noise()
    ap = argparse.ArgumentParser(description="dispatcher warn 空 target 三档审计（只读）")
    ap.add_argument("--journal", default=str(JOURNAL_DEFAULT))
    ap.add_argument("--since", default=None, help="只算 ts >= 该时间（含端点）")
    ap.add_argument("--until", default=None, help="只算 ts <= 该时间（含端点）")
    ap.add_argument("--cooldown", type=int, default=DEFAULT_COOLDOWN_SEC,
                    help=f"同指纹分段窗口秒数（默认 {DEFAULT_COOLDOWN_SEC}）")
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--examples", type=int, default=EXAMPLES_N)
    ap.add_argument("--target-scope", choices=("actor", "global"), default="actor",
                    help="判定『对象在别处当过 target』时看同 actor（默认，验收口径）还是整本 journal")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.cooldown <= 0:
        print("BAD_ARG --cooldown 必须是正整数", file=sys.stderr)
        return 1
    path = Path(args.journal)
    rows, bad = load_rows(path)
    rows = filter_window(rows, args.since, args.until)
    summary = audit(rows, cooldown_sec=args.cooldown, parse_ts=parse_ts,
                    target_scope=args.target_scope)
    summary["journal"] = str(path)
    summary["bad_lines"] = bad
    if args.target_scope == "actor":
        wide = audit(rows, cooldown_sec=args.cooldown, parse_ts=parse_ts, target_scope="global")
        narrow_keys = {(g["actor"], g["action"], g["fingerprint"]) for g in summary["groups"]
                       if g["bucket"] == "target_lost"}
        added = [g for g in wide["groups"] if g["bucket"] == "target_lost"
                 and (g["actor"], g["action"], g["fingerprint"]) not in narrow_keys]
        added.sort(key=lambda g: -g["count"])
        summary["cross_scope"] = {
            "scope": "global",
            "target_lost_lines": wide["buckets"]["target_lost"]["lines"],
            "target_lost_groups": wide["buckets"]["target_lost"]["groups"],
            "added_groups": len(added),
            "added_examples": [g["detail"][:160] for g in added[:3]],
        }
    if args.json:
        payload = dict(summary)
        payload["groups"] = [
            {k: v for k, v in g.items() if k not in ("stamps", "targets")} | {"refs": sorted(g["refs"])}
            for g in summary["groups"]
        ]
        payload["groups"].sort(key=lambda g: -g["count"])
        for g in payload["groups"]:
            for field in ("first", "last"):
                if isinstance(g.get(field), datetime):
                    g[field] = g[field].isoformat(timespec="seconds")
        payload["schema"] = 1
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_text(summary, top=args.top, examples=args.examples))
        print("")
        print("收敛建议：")
        for line in advice(summary):
            print(f"  - {line}")
        if bad:
            print(f"  - journal 有 {bad} 行坏行，已跳过（不影响结论，但说明历史上有撕裂写入）")
    return 2 if summary["buckets"]["target_lost"]["lines"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
