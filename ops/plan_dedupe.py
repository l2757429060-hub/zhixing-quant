#!/usr/bin/env python3
"""ops/plan_dedupe.py — 计划池重复度审计（只报不删）

背景（b-400 / q-512）：`ops/backlog.json` 里 12 条 open + 20 条 queued，同一个实体被拆成
好几条——最典型的是"首条 forward 快照"那条：核验、独立重算审计、落盘审计、两日跟踪、
T+0 体检、cadence_obs 同源核验……每一条单独看都成立，合起来看是**一份证据六份工单**。
池子里重复条目有两个真实代价：(1) 8 路并行时它们同时被发出，做的却是同一件事，白烧预算；
(2) 谁先做完谁先 close，后来的人看到 `done` 就以为这条没做过，其实只核了一个角度。

本文件只做一件事：**把可疑的重复对算出来、分组、报给人看**。它从不写 `backlog.json`，
不调用 `queue.py` 的 done/close/delete，也不在报告里给"该删哪条"的结论——删不删是人的决定，
agent 只负责把"这几条像同一个人写的"这件事变成可复核的数字。

口径（改口径要连同 tests 一起改，别让报告和脚本两套说法）：
  1. 标题归一化：全角→半角、转小写、日期/时间/数字统一成 `#`、去掉标点与虚词（的/与/和/在/后…）。
     这一步是为了让"12-07 首条快照核验"和"12-08 首条快照跟踪"在同一天平上比较。
  2. 标题相似度 = 字符 n-gram 的 Dice 系数 `2|A∩B|/(|A|+|B|)`。用 Dice 而不是 Jaccard，
     是因为池子里标题长度差异大（8 字 vs 40 字），Jaccard 会系统性压低长标题的相似度。
  3. files 相似度 = max(全路径 Jaccard, 路径 token Jaccard)。两侧 files 都为空时返回 None，
     **不当作 0 也不当作 1**：空 files 的条目很多（32 条里 12 条是空），把它当 0 会污名化
     所有"还没定文件"的条目，当 1 又会把两个空文件的无关条目凑成一对。
  4. 组合分 = w_title*标题 + w_files*files（files=None 时退化为纯标题分，并记 files_neutral）。
     标题分本身 = Dice + **同实体加成**：两条标题共享的 bigram 里，若该 bigram 在池子里出现的
     条数 ≤ rare_freq_ratio*N（默认 0.4），说明它不是「的/核验/脚本」这种满池皆是的词，而是
     「快照/cadence/gitlock」这种实体词，每共享一个加 rare_unit（封顶 rare_cap）。
     这一步是实跑调出来的：纯 Dice 在 35 条池子里最高的首条快照对只有 0.42，而"快照"出现
     在 12 条标题里——不区分词的稀有度，同一实体就被长尾表述稀释掉了。
  5. 角度签名：从标题里匹配 ANGLE_LEXICON。同组内签名一致 → "同角度重复"（更像真重复），
     签名不同 → "同实体不同角度"（同一份证据的不同切面）。两类都只报。
  6. 聚类用并查集，对组合分 ≥ threshold 的对连线；组内再按角度签名拆桶。
     组名取组内**共同字符 bigram**（所有条目都含有的）拼成标签，拼不出来就用最短标题。

用法：
    python ops/plan_dedupe.py                       # 打印今日清单
    python ops/plan_dedupe.py --threshold 0.6       # 收紧阈值
    python ops/plan_dedupe.py --md reports/plan_dedupe_2026.md --json reports/plan_dedupe_2026.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKLOG = ROOT / "ops" / "backlog.json"
DEFAULT_THRESHOLD = 0.50     # 组合分达到这个值才连线；0.50 是实跑调出来的（见报告）
DEFAULT_W_TITLE = 0.72       # 标题权重；files 重叠最多把分抬 0.28
DEFAULT_MIN_GROUP = 2        # 单条不成组
DEFAULT_RARE_RATIO = 0.4     # bigram 出现在 ≤ 40% 标题里才算「实体词」
DEFAULT_RARE_UNIT = 0.06     # 每共享一个实体词加的分
DEFAULT_RARE_CAP = 0.24      # 加成封顶
NEAR_BAND = 0.08             # 近阈值带宽度：threshold-0.08 ~ threshold 的对单独列出

# 角度词表：值是这个词的"规范角度"。同义词收在一组，避免"审计/核验"被当成两件事。
ANGLE_LEXICON: dict[str, tuple[str, ...]] = {
    "audit": ("审计", "复核", "体检", "校验", "核对", "比对", "对账", "重算", "复查", "核验"),
    "timing": ("时点", "时间戳", "不可回填", "回填", "predicted_at", "trade_date", "落盘时刻"),
    "track": ("跟踪", "追", "两日", "T+0", "T+1", "周报", "周内"),
    "provenance": ("溯源", "同源", "可追溯", "来源", "出处", "口径"),
    "slippage": ("滑点", "成交价", "盘口", "1 tick", "一 tick"),
    "impl": ("新增", "实现", "加 ", "子命令", "脚本", "重构", "修复", "补 "),
    "quota": ("配额", "并发", "压测", "冷却", "限流", "退避"),
}

# 虚词/结构词：去掉它们，否则"的/与/和"会让所有中文标题都长得像
STOP_CHARS = set("的了与和及或在后前中上下为是对从到把被就也都很更又再还只")

FULLWIDTH = {ord(c): ord(c) - 0xFEE0 for c in "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ＋－＿（）"}
_DATE_RE = re.compile(r"\d{4}[-/年]\d{1,2}([-/月]\d{1,2})?日?|\d{1,2}[-/月]\d{1,2}日?|\d{1,2}:\d{2}")
_NUM_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff#]+", re.UNICODE)


# ------------------------------------------------------------------ 基础算子


def normalize_text(text: str) -> str:
    """标题归一化：日期/时间/数字→`#`，标点→空格，去虚词。下划线保留（用于切英文复合词）。"""
    s = (text or "").translate(FULLWIDTH).lower()
    s = _DATE_RE.sub("#", s)
    s = _NUM_RE.sub("#", s)
    s = _PUNCT_RE.sub(" ", s)
    s = "".join(ch for ch in s if ch not in STOP_CHARS)
    return re.sub(r"\s+", " ", s).strip()


_ASCII_RE = re.compile(r"^[a-z0-9_]+$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def features_of(text: str) -> frozenset[str]:
    """标题特征集：中文取字符 bigram，英文取整词（按 `_` 切）。

    为什么英文不用字符 bigram：`predicted_cost` 一个词会产生 14 个相邻 bigram，
    两条只是碰巧引用同一个字段名的任务会被算成"高度相似"（第一版实跑把
    「台账字段覆盖率体检」并进了「首条快照」组）；而 `ed`/`te`/`ic` 这类跨词碎片
    又全是不带信息的噪声。整词粒度下一个词只算一个特征，跟字符数无关。
    """
    feats: set[str] = set()
    for chunk in normalize_text(text).split():
        if _ASCII_RE.match(chunk):
            for tok in chunk.split("_"):
                if len(tok) >= 2 and tok != "#":
                    feats.add(tok)
            continue
        # 中英混排：按字符类切段，中文段取 bigram
        for seg in re.findall(r"[a-z]+|[\u4e00-\u9fff]+", chunk):
            if re.fullmatch(r"[a-z]+", seg):
                if len(seg) >= 2:
                    feats.add(seg)
            elif len(seg) >= 2:
                feats.update(seg[i:i + 2] for i in range(len(seg) - 1))
            elif seg:
                feats.add(seg)
    return frozenset(feats)


def char_ngrams(text: str, n: int = 2) -> frozenset[str]:
    """兼容入口（保留旧名）：中文 bigram + 英文整词，见 `features_of`。"""
    if n == 2:
        return features_of(text)
    s = normalize_text(text)
    if len(s) < n:
        return frozenset([s]) if s else frozenset()
    return frozenset(s[i:i + n] for i in range(len(s) - n + 1))


def dice(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def path_tokens(paths: list[str]) -> tuple[set[str], set[str]]:
    """返回 (全路径集合, 路径 token 集合)。

    token 把 `scripts/forward_ledger_daily.py` 拆成 scripts / forward / ledger / daily / py，
    这样"同一目录下两个相邻脚本"也能看出相关性，不至于因为文件名不同而判 0。
    """
    full = {p.strip().lower() for p in paths or [] if p and p.strip()}
    tokens: set[str] = set()
    for p in full:
        for tok in re.split(r"[/\\_.\-]+", p):
            if len(tok) >= 2:
                tokens.add(tok)
    return full, tokens


def file_similarity(full_a: set[str], tok_a: set[str],
                    full_b: set[str], tok_b: set[str]) -> float | None:
    if not full_a or not full_b:
        return None
    return max(jaccard(full_a, full_b), jaccard(tok_a, tok_b))


def angles_of(title: str) -> frozenset[str]:
    hit = {angle for angle, words in ANGLE_LEXICON.items()
           if any(w.lower() in (title or "").lower() for w in words)}
    return frozenset(hit) or frozenset({"-"})


# ------------------------------------------------------------------ 条目与配对


@dataclass
class Item:
    id: str
    title: str
    status: str
    priority: int
    files: list[str]
    grams: frozenset[str] = field(init=False)
    norm: str = field(init=False)
    full_paths: set[str] = field(init=False)
    path_toks: set[str] = field(init=False)
    angles: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        self.norm = normalize_text(self.title)
        self.grams = char_ngrams(self.title)
        self.full_paths, self.path_toks = path_tokens(self.files)
        self.angles = angles_of(self.title)


def load_items(backlog_path: Path, statuses: tuple[str, ...] = ("open", "queued")) -> list[Item]:
    data = json.loads(Path(backlog_path).read_text(encoding="utf-8"))
    out: list[Item] = []
    for row in data.get("items", []):
        if row.get("status") not in statuses:
            continue
        out.append(Item(id=row.get("id") or "?", title=row.get("title") or "",
                        status=row["status"], priority=int(row.get("priority") or 5),
                        files=list(row.get("files") or [])))
    return out


def doc_freq(items: list[Item]) -> dict[str, int]:
    """bigram → 出现在多少条标题里（池内 df）。"""
    df: dict[str, int] = {}
    for it in items:
        for g in it.grams:
            df[g] = df.get(g, 0) + 1
    return df


def rare_max_df(n_items: int, ratio: float = DEFAULT_RARE_RATIO) -> int:
    """「稀有」的 df 门槛。

    小池子必须收紧：N=2 时按比例算出的门槛是 1，可两条标题共享的任何词 df 都是 2，
    于是每个词都被当实体词、加成直接打满——合成的"完全不同"一对也会被凑成重复。
    所以取 min(N-2, ratio*N) 并保底 1（N≤4 一律 1，等于"只认只在一条里出现的词"）。
    """
    if n_items <= 4:
        return 1
    return max(1, min(n_items - 2, int(round(n_items * ratio))))


def rare_fragments(norm: str, shared: set[str]) -> list[str]:
    """把共享的稀有特征按在 norm 里的**连续位置**合并成片段。

    为什么要合：中文 bigram 相邻重叠（"首条真实"→首条/条真/真实），按"个数"计分
    会把一个词打成 3 份加成；按片段计分，一个连续词块只值 unit 分。
    """
    if not norm or not shared:
        return []
    spans: list[tuple[int, int]] = []
    for f in shared:
        if len(f) == 2 and all("\u4e00" <= c <= "\u9fff" for c in f):
            start = norm.find(f)
            while start >= 0:
                spans.append((start, start + 2))
                start = norm.find(f, start + 1)
        else:
            idx = norm.find(f)
            if idx >= 0:
                spans.append((idx, idx + len(f)))
    if not spans:
        return []
    spans.sort()
    frags, cur_s, cur_e = [], spans[0][0], spans[0][1]
    for s, e in spans[1:]:
        if s <= cur_e:            # 重叠或相邻 → 同一片段
            cur_e = max(cur_e, e)
        else:
            frags.append(norm[cur_s:cur_e])
            cur_s, cur_e = s, e
    frags.append(norm[cur_s:cur_e])
    return frags


def entity_bonus(a: Item, b: Item, df: dict[str, int], max_df: int,
                 unit: float = DEFAULT_RARE_UNIT, cap: float = DEFAULT_RARE_CAP) -> tuple[float, list[str]]:
    """同实体加成：共享的「池内稀有连续片段」每个 unit 分，封顶 cap。"""
    shared = {g for g in (a.grams & b.grams) if df.get(g, 0) <= max_df}
    frags_a = rare_fragments(a.norm, shared)
    frags_b = rare_fragments(b.norm, shared)
    frags = frags_a if len(frags_a) >= len(frags_b) else frags_b
    return min(cap, unit * len(frags)), frags


def score_pair(a: Item, b: Item, w_title: float = DEFAULT_W_TITLE,
               df: dict[str, int] | None = None, max_df: int = 2,
               rare_unit: float = DEFAULT_RARE_UNIT,
               rare_cap: float = DEFAULT_RARE_CAP) -> dict:
    t_sim = dice(a.grams, b.grams)
    if df is None:
        bonus, frags = 0.0, []
    else:
        bonus, frags = entity_bonus(a, b, df, max_df, rare_unit, rare_cap)
    t_eff = min(1.0, t_sim + bonus)
    f_sim = file_similarity(a.full_paths, a.path_toks, b.full_paths, b.path_toks)
    if f_sim is None:
        score, f_neutral = t_eff, True
    else:
        score, f_neutral = w_title * t_eff + (1.0 - w_title) * f_sim, False
    return {
        "a": a.id, "b": b.id, "score": round(score, 4),
        "title_sim": round(t_sim, 4),
        "title_eff": round(t_eff, 4),
        "entity_bonus": round(bonus, 4),
        "shared_rare": frags[:6],
        "files_sim": None if f_sim is None else round(f_sim, 4),
        "files_neutral": f_neutral,
        "same_angle": a.angles == b.angles,
        "angles_a": sorted(a.angles), "angles_b": sorted(b.angles),
    }


def all_pairs(items: list[Item], w_title: float,
              df: dict[str, int] | None = None,
              max_df: int | None = None) -> list[dict]:
    df = doc_freq(items) if df is None else df
    max_df = rare_max_df(len(items)) if max_df is None else max_df
    rows = [score_pair(items[i], items[j], w_title, df, max_df)
            for i in range(len(items)) for j in range(i + 1, len(items))]
    rows.sort(key=lambda r: (-r["score"], r["a"], r["b"]))
    return rows


class _UF:
    def __init__(self, keys: list[str]) -> None:
        self.parent = {k: k for k in keys}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _lcs(a: str, b: str) -> str:
    """最长公共子串（O(len(a)*len(b))，标题长度几十，够用）。"""
    if not a or not b:
        return ""
    best, end, prev = 0, 0, [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best, end = cur[j], i
        prev = cur
    return a[end - best:end]


def group_label(members: list[Item]) -> str:
    """组名 = 组内**覆盖率最高**的公共片段（最多两个，用 ` / ` 连）。

    先按"有多少条成员含这个子串"排，再按长度排——不能只看 LCS 长度：8 条组里最长的
    LCS 可能是只被 2 条含有的长串（第一版实跑就因为 predicted_cost 给整组起了名），
    而被 6 条含有的「首条」「快照」才是这组的实体名。
    """
    norm = [m.norm for m in members]
    cands: set[str] = set()
    for i in range(len(norm)):
        for j in range(i + 1, len(norm)):
            cand = _lcs(norm[i], norm[j])
            if len(cand) >= 2:
                cands.add(cand)
    # 候选不能只取 LCS：带"快照"的 5 条互相之间的 LCS 都比"快照"长，
    # 于是"快照"永远不会作为 LCS 出现，而它恰恰是覆盖 5 条的实体词。
    for m in members:
        cands.update(g for g in m.grams if len(g) >= 2)

    def cover(c: str) -> int:
        return sum(1 for n in norm if c in n)

    ranked = sorted(cands, key=lambda c: (-cover(c), len(c), c))
    floor = max(2, int(0.5 * len(members)))
    picked: list[str] = []
    for c in ranked:
        if cover(c) < floor:
            continue
        if any(c in p or p in c for p in picked):
            continue
        picked.append(c)
        if len(picked) == 2:
            break
    if picked:
        return " / ".join(picked)
    return min((m.title for m in members), key=len)


def audit(items: list[Item], threshold: float = DEFAULT_THRESHOLD,
          w_title: float = DEFAULT_W_TITLE, min_group: int = DEFAULT_MIN_GROUP,
          rare_ratio: float = DEFAULT_RARE_RATIO) -> dict:
    max_df = rare_max_df(len(items), rare_ratio)
    df = doc_freq(items)
    pairs = all_pairs(items, w_title, df, max_df)
    above = [p for p in pairs if p["score"] >= threshold]
    uf = _UF([i.id for i in items])
    for p in above:
        uf.union(p["a"], p["b"])

    buckets: dict[str, list[Item]] = {}
    for it in items:
        buckets.setdefault(uf.find(it.id), []).append(it)

    groups: list[dict] = []
    for root, members in buckets.items():
        if len(members) < min_group:
            continue
        members = sorted(members, key=lambda m: (m.status, m.priority, m.id))
        inner = [p for p in above
                 if p["a"] in {m.id for m in members} and p["b"] in {m.id for m in members}]
        same_pairs = [p for p in inner if p["same_angle"]]
        cross_pairs = [p for p in inner if not p["same_angle"]]
        kind = "同角度重复" if same_pairs and not cross_pairs else (
            "同实体不同角度" if cross_pairs and not same_pairs else "混合")
        top = max((p["score"] for p in inner), default=0.0)
        id_set = {m.id for m in members}
        member_best: dict[str, float] = {}
        for p in inner:
            member_best[p["a"]] = max(member_best.get(p["a"], 0.0), p["score"])
            member_best[p["b"]] = max(member_best.get(p["b"], 0.0), p["score"])
        # 边缘成员：与组内最好的连线都不到组内最高分的 65%，说明它是被一个字段名
        # 顺带拉进来的，不是这个实体的主体（报告里标 ⚠，供人判断要不要看）
        edge = {mid for mid in id_set if member_best.get(mid, 0.0) < top * 0.65}
        groups.append({
            "root": root,
            "label": group_label(members),
            "kind": kind,
            "size": len(members),
            "ids": [m.id for m in members],
            "members": [{"id": m.id, "status": m.status, "priority": m.priority,
                         "title": m.title, "files": m.files,
                         "angles": sorted(m.angles),
                         "edge": m.id in edge} for m in members],
            "edge_ids": sorted(edge),
            "max_score": inner[0]["score"] if inner else None,
            "pairs": inner[:6],
        })
    groups.sort(key=lambda g: (-g["size"], -(g["max_score"] or 0)))

    dup_like = [p for p in above if p["same_angle"]]
    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "backlog": str(DEFAULT_BACKLOG),
        "item_count": len(items),
        "statuses": sorted({i.status for i in items}),
        "params": {"threshold": threshold, "w_title": w_title, "min_group": min_group,
                   "rare_max_df": max_df, "rare_ratio": rare_ratio},
        "pairs_total": len(pairs),
        "pairs_above": len(above),
        "dup_pairs_same_angle": len(dup_like),
        "group_count": len(groups),
        "groups": groups,
        "top_pairs": pairs[:12],
        # 近阈值带：差一点点没连上的对。不藏起来——它们往往是同一实体但换了说法，
        # 阈值调低就能抓，但会连带引入误报，所以交给人看一眼再决定要不要调。
        "near_pairs": [p for p in pairs
                       if threshold - NEAR_BAND <= p["score"] < threshold][:10],
        "near_band": NEAR_BAND,
        "items": [{"id": i.id, "status": i.status, "priority": i.priority,
                   "title": i.title, "files": i.files, "angles": sorted(i.angles)}
                  for i in items],
    }
    # 「首条快照」专项：标题同时命中快照/forward 与 audit 类词的条目有几条
    snap = [i for i in items
            if ("快照" in i.title or "forward" in i.title.lower())
            and ("audit" in i.angles)]
    result["forward_snapshot_audit"] = {
        "count": len(snap),
        "ids": [i.id for i in snap],
        "titles": [i.title for i in snap],
    }
    return result


# ------------------------------------------------------------------ 输出


def _fmt_pair(p: dict) -> str:
    fs = "—" if p["files_sim"] is None else f"{p['files_sim']:.2f}"
    rare = (" rare=" + "/".join(p["shared_rare"])) if p.get("shared_rare") else ""
    return (f"{p['a']} ↔ {p['b']}  score={p['score']:.3f} "
            f"(title={p['title_sim']:.2f}{rare} files={fs}"
            f"{'·中性' if p['files_neutral'] else ''})")


def render_text(res: dict) -> str:
    lines = [
        f"计划池重复度审计（open+queued {res['item_count']} 条，阈值 {res['params']['threshold']}，"
        f"title 权重 {res['params']['w_title']}，实体词 df≤{res['params']['rare_max_df']}）",
        f"候选对 {res['pairs_above']} / 全部 {res['pairs_total']}；"
        f"成组 {res['group_count']} 组；同角度重复对 {res['dup_pairs_same_angle']}",
        "",
    ]
    for g in res["groups"]:
        lines.append(f"[{g['kind']}] {g['label']}（{g['size']} 条，最高 {g['max_score']}）")
        for m in g["members"]:
            mark = " ⚠边缘" if m.get("edge") else ""
            lines.append(f"   - {m['id']} [{m['status']}/P{m['priority']}] {m['title']}{mark}")
        if g["pairs"]:
            lines.append("   > " + "; ".join(_fmt_pair(p) for p in g["pairs"][:3]))
        lines.append("")
    if res["near_pairs"]:
        lines.append(f"近阈值带（{res['params']['threshold'] - res['near_band']:.2f}~"
                     f"{res['params']['threshold']:.2f}，差一点没连上）：")
        for p in res["near_pairs"][:5]:
            lines.append("   ~ " + _fmt_pair(p))
        lines.append("")
    fa = res["forward_snapshot_audit"]
    lines.append(f"首条快照审计专项：{fa['count']} 条 → {', '.join(fa['ids']) or '无'}")
    if not res["groups"]:
        lines.append("（阈值内没有成组的条目：池子当前没有可报的重复簇）")
    lines.append("只报不删：本脚本不写 backlog.json，不产生 close/delete 动作。")
    return "\n".join(lines)


def render_markdown(res: dict) -> str:
    p = res["params"]
    thr = p["threshold"]
    out = [
        "# 计划池重复度审计（2026-12-07，q-512 / b-400）",
        "",
        "> 只报不删。本报告由 `ops/plan_dedupe.py` 生成，脚本对 `ops/backlog.json` 只读，"
        "不调用 queue 的 done/close/delete；\"该不该合并\"是人的决定，agent 只交数字。",
        "",
        "## 一、口径（可被下一个人复核，改口径要连 tests 一起改）",
        "",
        f"- 范围：`backlog.json` 里 status ∈ {res['statuses']} 的 {res['item_count']} 条",
        "- 标题特征：归一化（全角→半角、日期/时间/数字→`#`、去标点与虚词）后，中文取字符 "
        "bigram，英文取整词（按 `_` 切）——英文不用字符 bigram，否则 `predicted_cost` "
        "一个词就贡献 14 个相邻 2-gram，会把只共享字段名的两条不同任务算成高度相似",
        "- 标题相似度：特征集 Dice 系数 `2|A∩B|/(|A|+|B|)`",
        "- 同实体加成：共享特征里，在池内出现条数 ≤ "
        f"{p['rare_max_df']}（{p['rare_ratio']:.0%}×N）的算「实体词」，按**连续片段**每段 +0.06、封顶 0.24",
        "- files 相似度：全路径 Jaccard 与路径 token Jaccard 取大；两侧 files 都空记 **中性**"
        "（不按 0 算，避免惩罚还没定文件的条目）",
        f"- 组合分 = {p['w_title']}×标题分 + {round(1 - p['w_title'], 2)}×files（files 中性时退化为纯标题）",
        f"- 连线阈值 {thr}（并查集聚类）；组内按角度签名分「同角度重复 / 同实体不同角度」；"
        f"与组内最高连线的分不到 65% 的成员标 ⚠边缘（它是被一个字段名顺带拉进来的）",
        f"- 近阈值带 {thr - res['near_band']:.2f}~{thr:.2f} 的对单列：不藏起来，也不为抓它们调低阈值",
        "",
        "## 二、今日清单",
        "",
    ]
    if not res["groups"]:
        out.append("阈值内没有成组的条目。")
    for g in res["groups"]:
        out.append(f"### {g['label']}｜{g['kind']}｜{g['size']} 条（最高分 {g['max_score']}）")
        out.append("")
        out.append("| id | 状态 | P | 标题 | 角度 |")
        out.append("|---|---|---|---|---|")
        for m in g["members"]:
            mark = " ⚠" if m.get("edge") else ""
            out.append(f"| {m['id']} | {m['status']} | {m['priority']} | {m['title']}{mark} | "
                       f"{'/'.join(m['angles'])} |")
        out.append("")
        if g["pairs"]:
            out.append("组内候选对：")
            out.append("")
            for pr in g["pairs"]:
                out.append(f"- {_fmt_pair(pr)}")
            out.append("")
    out += ["## 三、全局高分对（前 12）", "",
            "| 对 | 组合分 | 标题 | 实体词片段 | files | 同角度 |",
            "|---|---|---|---|---|---|"]
    for pr in res["top_pairs"]:
        fs = "—" if pr["files_sim"] is None else f"{pr['files_sim']:.2f}"
        out.append(f"| {pr['a']}↔{pr['b']} | {pr['score']:.3f} | {pr['title_sim']:.2f} | "
                   f"{'/'.join(pr['shared_rare'][:3]) or '—'} | {fs} | "
                   f"{'是' if pr['same_angle'] else '否'} |")
    out += ["", f"## 四、近阈值带（{thr - res['near_band']:.2f}~{thr:.2f}）", "",
            "这些对差一点没过线：它们很可能也是同一实体，只是换了说法（「核验」vs「核对」、"
            "「首条」vs「首个」）。调低阈值能抓，但会连带把不相干的对拉进来，所以单列给人看。", ""]
    if res["near_pairs"]:
        for pr in res["near_pairs"]:
            out.append(f"- {_fmt_pair(pr)}")
    else:
        out.append("- 无")
    fa = res["forward_snapshot_audit"]
    out += [
        "",
        "## 五、首条快照审计专项",
        "",
        f"标题同时命中「快照/forward」与 audit 角度词的条目：**{fa['count']} 条**"
        f"（{', '.join(fa['ids']) if fa['ids'] else '无'}）。",
        "",
        "按本报告的连线口径，其中真正落在同一个簇（同一实体）的是 "
        f"**{res['groups'][0]['size'] if res['groups'] else 0} 条**：",
        "",
    ]
    if res["groups"]:
        main_ids = res["groups"][0]["ids"]
        for m in res["groups"][0]["members"]:
            out.append(f"- {m['id']}｜{m['title']}")
        rest = [i for i in fa["ids"] if i not in main_ids]
        # 近阈值带里、且另一端在簇内的条目：它是"同一实体但没够分"，不能算相邻角度
        near_rel = {i for i in rest
                    if any(i in (p["a"], p["b"]) and ({p["a"], p["b"]} & set(main_ids))
                           for p in res["near_pairs"])}
        if near_rel:
            out += ["", f"**疑似重复但没过阈值**（{len(near_rel)} 条：{', '.join(sorted(near_rel))}）："
                        "它们是同一实体，只是措辞差得多、落在近阈值带里。报告不替人决定合并，"
                        "但也不把它们归进「相邻角度」——那是两回事。"]
        adj = [i for i in rest if i not in near_rel]
        if adj:
            angle_map = {row["id"]: row.get("angles") or ["-"] for row in res["items"]}
            adj_desc = "、".join(f"{i}（{'/'.join(angle_map.get(i, ['-']))}）" for i in adj)
            out += ["", f"剩下 {len(adj)} 条是**相邻角度**，不在同一簇：{adj_desc}。"
                        "每条只覆盖同一份证据的一个切面（滑点/跟踪/审计自身），"
                        "不是同一件事的重复工单。"]
    out += ["", "## 六、没有做的事", "",
            "- 没有合并、没有删除、没有改 `backlog.json`、没有把任何一条标成 blocked。",
            "- 没有为「看起来干净」去抬高阈值：阈值、权重、稀有度都以文件形式写在上面，可被下一个人复核。"]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="计划池重复度审计（只报不删）")
    ap.add_argument("--backlog", default=str(DEFAULT_BACKLOG))
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--w-title", type=float, default=DEFAULT_W_TITLE)
    ap.add_argument("--min-group", type=int, default=DEFAULT_MIN_GROUP)
    ap.add_argument("--md", default="", help="写 markdown 报告")
    ap.add_argument("--json", default="", help="写 json 明细")
    args = ap.parse_args(argv)

    items = load_items(Path(args.backlog))
    res = audit(items, threshold=args.threshold, w_title=args.w_title, min_group=args.min_group)
    res["backlog"] = str(args.backlog)
    print(render_text(res))
    if args.md:
        Path(args.md).write_text(render_markdown(res) + "\n", encoding="utf-8")
        print(f"\n[md] {args.md}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
        print(f"[json] {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
