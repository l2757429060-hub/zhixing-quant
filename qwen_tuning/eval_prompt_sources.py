"""分层评测集的题源：空闲提示、真实日线合成、模板生成。

拆成独立模块的理由：题源（从哪找题、怎么保证不撞训练集）和组装（配比、缺口、
泄漏审计）是两件事，混在一个文件里既超提交规模上限，也不方便单独替换题源。

三类题源，优先真实：

1. `free_prompts`：已存在语料里、但没进训练集的 prompt（`seeds.jsonl` + 蒸馏 `samples.jsonl`）；
2. `synth_ai_review`：用 `data/60/<代码>.csv` 的真实日线算 5 日涨幅、量比、5 日线位置、
   距 20 日高点，拼成候选案例——所有数字都来自真实行情，不编造；
3. `synth_factor`：想法池 × 提问模板，逐条查重，撞训练集的丢弃。

本模块只读，不写样本、不训练。
"""
from __future__ import annotations

import collections
import json
import random
import unicodedata
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEEDS = PROJECT_ROOT / "qwen_tuning" / "seeds.jsonl"
DISTILL = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch" / "samples.jsonl"
SPLIT_DIR = PROJECT_ROOT / "data" / "qwen_tuning" / "split"
TRAIN = SPLIT_DIR / "train.jsonl"
#: 评测题不能与「模型真的学过或要留给最终验收」的提示重合：
#: - train / 语料池 / 旧散装 train,val：梯度真的更新过，用了就是量记忆；
#: - sealed：最终 unbiased 验收集，逐轮评测占了它，那一关就废了；
#: - 故意**不放** split/val：val 只做 eval_loss 前向观测，没有梯度，题面依然干净，
#:   而且 val 里存着第一批种子题，排除它会逼评测集退化成合成题（2026-12-07 实测：
#:   只查 train 有 60/149 落在 val/sealed；全查则 free 只剩 16 条）。
HELD_OUT_FILES = (
    SPLIT_DIR / "train.jsonl",
    SPLIT_DIR / "sealed.jsonl",
    PROJECT_ROOT / "data" / "qwen_tuning" / "train.jsonl",
    PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl",
    PROJECT_ROOT / "data" / "qwen_tuning" / "corpus" / "train_mix.jsonl",
)
DAILY_DIR = PROJECT_ROOT / "data" / "60"
HOT_STOCKS = PROJECT_ROOT / "data" / "signal_cache" / "hot_stocks_20261204.json"

FACTOR_TEMPLATES = (
    "研究想法：{idea}",
    "研究想法：{idea}\n额外约束：只能使用当日及之前的数据，窗口不超过 60。",
    "研究想法：{idea}\n要求：在单只股票日线上能稳定求值，注意除零和缺失值。",
)

FALLBACK_IDEAS = (
    "20日反转", "60日动量", "换手率波动", "量价相关", "振幅收缩",
    "VWAP偏离", "成交额变化", "波动率反转", "高低点距离", "尾盘强度",
    "缩量回踩", "放量突破", "均线粘合", "连阳后休整", "跳空缺口回补", "筹码集中度",
)


# ---------- 基础 ----------

def normalize_prompt(text: str) -> str:
    """与 qwen_tuning.dataset_split.normalize_prompt 一致：NFKC + casefold + 去标点空白。"""
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(ch for ch in folded
                   if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "Z"})


def user_of(row: dict[str, Any]) -> str:
    if isinstance(row.get("user"), str) and row["user"].strip():
        return row["user"]
    for msg in row.get("messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            return content if isinstance(content, str) else ""
    return ""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def prompt_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("task") or ""), normalize_prompt(user_of(row))


def train_keys() -> set[tuple[str, str]]:
    """模型会碰到的全部 (task, 归一化提示)：train + val + sealed + 语料 + 旧散装集。

    评测集与它必须零交集，否则量的是记忆不是能力（2026-12-07 修正口径）。
    """
    return {prompt_key(row) for path in HELD_OUT_FILES for row in read_jsonl(path)}


# ---------- 题源 1：空闲提示 ----------

def free_prompts(keys: set[tuple[str, str]]) -> dict[str, list[str]]:
    """语料里存在、但没进训练集的提示（按任务）。"""
    out: dict[str, list[str]] = collections.defaultdict(list)
    seen: dict[str, set[str]] = collections.defaultdict(set)
    for row in read_jsonl(DISTILL) + read_jsonl(SEEDS):
        key = prompt_key(row)
        if not key[1] or key in keys:
            continue
        task, norm = key
        if norm in seen[task]:
            continue
        seen[task].add(norm)
        out[task].append(user_of(row).strip())
    return out


# ---------- 题源 2：真实日线合成 ai_review ----------

def read_bars(path: Path) -> list[dict[str, float]]:
    """读 data/60 日线（date,open,high,low,close,volume,amount,turnover,market_cap）。"""
    rows: list[dict[str, float]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    if not lines:
        return rows
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            rows.append({
                "close": float(parts[4]), "high": float(parts[2]), "low": float(parts[3]),
                "volume": float(parts[5]), "turnover": float(parts[7]),
            })
        except ValueError:
            continue
    return rows


def hot_stock_list() -> list[dict[str, str]]:
    if not HOT_STOCKS.exists():
        return []
    payload = json.loads(HOT_STOCKS.read_text(encoding="utf-8"))
    stocks = ((payload.get("data") or {}).get("stocks")) or []
    return [s for s in stocks if s.get("代码") and s.get("名称")]


def _case_prompt(code: str, name: str, theme: str, bars: list[dict[str, float]]) -> str | None:
    if len(bars) < 25:
        return None
    closes = [b["close"] for b in bars]
    vol = [b["volume"] for b in bars]
    last_close = closes[-1]
    ret5 = (last_close / closes[-6] - 1) * 100 if closes[-6] else 0.0
    ma5 = sum(closes[-5:]) / 5
    vol_ratio = (vol[-1] / (sum(vol[-6:-1]) / 5)) if sum(vol[-6:-1]) else 0.0
    high20 = max(b["high"] for b in bars[-20:])
    draw = (last_close / high20 - 1) * 100 if high20 else 0.0
    turnover = bars[-1]["turnover"]

    vol_desc = "今日放量" if vol_ratio >= 1.5 else ("今日缩量" if vol_ratio <= 0.7 else "量能持平")
    ma_desc = "收盘站在5日线上方" if last_close >= ma5 else "收盘跌破5日线"
    if draw <= -8:
        pressure = "上方套牢盘密集"
    elif draw <= -2:
        pressure = "上方有套牢盘"
    else:
        pressure = "已接近20日高点"
    who = f"{code}（{name}）" if name else code
    return (
        f"候选：{who}，近5日涨幅{ret5:+.1f}%，"
        f"{vol_desc}（量比{vol_ratio:.2f}），换手{turnover:.1f}%，{ma_desc}，"
        f"距20日高点{draw:+.1f}%，{pressure}。题材：{theme}。"
    )


def synth_ai_review(limit: int, rng: random.Random) -> list[str]:
    """先热点股（带名称/题材），不够再按代码序补；数字全部来自真实日线。"""
    candidates: list[tuple[str, str, str]] = [
        (s["代码"], s["名称"], s.get("题材归因") or "无") for s in hot_stock_list()
    ]
    seen = {code for code, _, _ in candidates}
    if DAILY_DIR.exists():
        for path in sorted(DAILY_DIR.glob("*.csv")):
            code = path.stem
            if code in seen or not code.isdigit():
                continue
            candidates.append((code, "", "无"))
            seen.add(code)
    rng.shuffle(candidates)

    cases: list[str] = []
    for code, name, theme in candidates:
        if len(cases) >= limit:
            break
        prompt = _case_prompt(code, name, theme, read_bars(DAILY_DIR / f"{code}.csv"))
        if prompt:
            cases.append(prompt)
    return cases


# ---------- 题源 3：模板生成 factor ----------

def idea_pool() -> list[str]:
    try:
        from overnight.optimize import base_ideas  # type: ignore

        ideas = [str(x) for x in base_ideas() if str(x).strip()]
        if ideas:
            return ideas
    except Exception:  # noqa: BLE001 - 想法池不可用时退回内置
        pass
    return list(FALLBACK_IDEAS)


def synth_factor(limit: int, keys: set[tuple[str, str]], rng: random.Random) -> list[str]:
    """想法池 × 模板；逐条查重，撞训练集或已选的都丢。"""
    pool: list[str] = []
    for idea in idea_pool():
        for tpl in FACTOR_TEMPLATES:
            prompt = tpl.format(idea=idea)
            if ("factor_expr", normalize_prompt(prompt)) in keys:
                continue
            pool.append(prompt)
    rng.shuffle(pool)
    return pool[:limit]


# ---------- 题源 4：模板生成公告（公告正文语料缺失时的唯一来源） ----------

#: 卖点/期限都写在正文里，守卫（horizon 必须可回溯）能直接吃，不需要人工标注。
ANNOUNCE_ARCHETYPES = (
    ("关于回购公司股份方案的公告",
     "公司拟使用自有资金以集中竞价方式回购股份，回购价格不超过{price}元/股，"
     "拟回购金额{low}万元至{high}万元，回购期限为自董事会审议通过之日起{months}个月。"),
    ("关于股东减持股份计划的公告",
     "持股{ratio}%的股东计划自公告披露之日起{months}个月内，"
     "通过集中竞价方式减持不超过{pct}%的公司股份，减持原因为自身资金需求。"),
    ("关于收到政府补助的公告",
     "公司收到与收益相关的政府补助{low}万元，预计计入当期损益，"
     "补助对应的项目建设期为{months}个月。"),
    ("2024年度业绩预告",
     "公司预计2024年度归属于上市公司股东的净利润为{low}万元至{high}万元，"
     "同比变动{chg}%，业绩预告的有效期为公告后{months}个月。"),
    ("关于签订重大合同的公告",
     "公司与客户签订金额{money}万元的重大合同，合同履行期限为{months}个月，"
     "预计对本年度经营业绩产生积极影响。"),
    ("关于2024年度利润分配预案的公告",
     "公司拟以总股本为基数，每10股派发现金红利{cash}元（含税），"
     "分红实施期限为股东大会审议通过后{months}个月内。"),
    ("关于部分生产线临时停产的公告",
     "受设备检修影响，公司部分生产线自{day}日起临时停产，"
     "预计停产时间{months}个月，复产时间另行公告。"),
    ("关于公开发行可转换公司债券的公告",
     "公司拟公开发行可转换公司债券，募集资金不超过{money}万元，"
     "债券存续期限为{years}年。"),
)


def synth_announcement(limit: int, keys: set[tuple[str, str]], rng: random.Random) -> list[str]:
    """按事件原型随机填数生成公告题；数字随机是为了和训练集里的 58 条种子错开。"""
    pool: list[str] = []
    seen_norm: set[str] = set()
    for title, body_tpl in ANNOUNCE_ARCHETYPES:
        for _ in range(max(limit, 8)):
            body = body_tpl.format(
                price=rng.choice((8, 12, 15, 18, 25, 32, 45)),
                low=rng.choice((500, 800, 1200, 2000, 3500, 5000)),
                high=rng.choice((12000, 20000, 30000, 50000, 80000)),
                months=rng.choice((3, 6, 9, 12, 18, 24)),
                years=rng.choice((3, 5, 6)),
                ratio=rng.choice((5, 8, 12, 15)),
                pct=rng.choice((1, 2, 3, 5)),
                chg=rng.choice((-60, -35, 20, 45, 80, 120)),
                cash=rng.choice((1, 2, 3, 5, 8, 10)),
                money=rng.choice((3000, 8000, 15000, 26000, 40000)),
                day=rng.choice(("2026年3月5日", "2026年4月12日", "2026年5月20日", "2026年6月8日")),
            )
            prompt = f"标题：{title} 正文：{body}"
            norm = normalize_prompt(prompt)
            if ("announcement_extract", norm) in keys or norm in seen_norm:
                continue
            seen_norm.add(norm)
            pool.append(prompt)
    rng.shuffle(pool)
    return pool[:limit]
