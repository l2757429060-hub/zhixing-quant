#!/usr/bin/env python3
"""scripts/pick_concentration_profile.py — 名单集中度画像器（q-638 准备件）

为什么存在：
「季度档是否更接近随机的前一半」这类判断，要先把「一批 picks 集中到什么程度」量化成
可比数字。本脚本只做这一件事——对任意 picks 名单（等权 / 自带权重 / 归一化 score）
算三个画像指标，并和「等权 30 只」的解析理论值逐项对照：

- HHI（赫芬达尔指数，Σw²）：等权 30 只 = 1/30 = 0.033333
  · 单票满仓 = 1.0（上界）
  · 越小越分散；< 1/30 说明比等权 30 更散（如等权 50 只）
- 前 5 权重占比：等权 30 只 = 5/30 = 1/6 ≈ 0.166667
- 行业覆盖：覆盖几个行业 / 单行业最大权重占比
  另给随机同规模抽样的行业覆盖分位（Monte Carlo，固定种子可复算），
  回答「这批名单的行业分散度，在随机同规模抽样里排在百分之几」。

口径约束：
- 纯函数、只读：不读生产台账、不读 strategy/，只吃调用方显式传入的名单与行业映射；
- 同一代码的多个条目**先合并成一个头寸**（权重相加），再算 HHI/前 5 占比；
  否则 30 条「全是同一只票」会被算成等权 30 只（HHI=1/30），把满仓误读成分散；
  合并条数记在 `duplicate_entries`，原始条数仍是 `n`；
- 缺行业标签的票单独计数（unmapped），不进行业覆盖分母——不把未知当已知；
- 空名单不抛异常，返回全零画像 + verdict="空名单"；
- 权重必须非负且和为正，否则 ValueError（不静默修正成等权，免得悄悄改口径）。

用法：
    python scripts/pick_concentration_profile.py --picks <picks.json> [--industry-map <json>] [--json]
    python scripts/pick_concentration_profile.py --codes 600025,601838 --industry-map <json>

退出口径：0 = 出画像；2 = 输入不可解析/非法
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

REF_N = 30  # 对照基准：等权 30 只
REF_HHI = 1.0 / REF_N
REF_TOP5 = 5.0 / REF_N


def normalize_weights(weights: Sequence[float]) -> list[float]:
    """把原始权重归一化成和为 1 的比例。非负 + 和为正，否则 ValueError。"""
    raw = [float(w) for w in weights]
    if any(w < 0 for w in raw):
        raise ValueError("权重不能为负：%r" % (raw,))
    total = sum(raw)
    if total <= 0:
        raise ValueError("权重和必须为正，拿到 %r" % (total,))
    return [w / total for w in raw]


def equal_weights(n: int) -> list[float]:
    """等权 n 只。n<=0 返回空列表（空名单是合法输入）。"""
    if n < 0:
        raise ValueError("n 不能为负：%r" % (n,))
    return [1.0 / n] * n if n else []


def hhi(weights: Sequence[float]) -> float:
    """赫芬达尔指数 Σw²（权重需已归一化）。空列表返回 0.0。"""
    return float(sum(w * w for w in weights))


def top_k_share(weights: Sequence[float], k: int = 5) -> float:
    """权重最大的前 k 只占比之和（权重需已归一化）。"""
    if k <= 0:
        raise ValueError("k 必须为正：%r" % (k,))
    return float(sum(sorted(weights, reverse=True)[:k]))


def aggregate_by_code(codes: Sequence[str], weights: Sequence[float]) -> dict[str, Any]:
    """同一代码多条合并成一个头寸（权重相加）。空代码不合并，按条独立计。

    返回 {"codes": [...], "weights": [...], "duplicate_entries": int}：
    duplicate_entries = 被合并掉的冗余条目数（原始条数 - 合并后头寸数）。
    """
    if len(codes) != len(weights):
        raise ValueError("codes 与 weights 长度不一致：%d vs %d"
                         % (len(codes), len(weights)))
    merged: dict[str, float] = {}
    unnamed: list[float] = []
    for code, w in zip(codes, weights):
        code = str(code) if code else ""
        if not code:
            unnamed.append(float(w))
            continue
        merged[code] = merged.get(code, 0.0) + float(w)
    return {
        "codes": list(merged.keys()) + [""] * len(unnamed),
        "weights": list(merged.values()) + unnamed,
        "duplicate_entries": len(codes) - len(unnamed) - len(merged),
    }


def industry_profile(codes: Sequence[str], weights: Sequence[float],
                     industry_map: dict[str, str] | None) -> dict[str, Any]:
    """行业覆盖画像：覆盖行业数 / 各行业权重占比 / 单行业最大占比 / 缺标签票数。"""
    industry_map = industry_map or {}
    total = sum(weights)
    per_industry: dict[str, float] = {}
    unmapped_w = 0.0
    unmapped_n = 0
    for code, w in zip(codes, weights):
        ind = industry_map.get(str(code))
        if not ind:
            unmapped_w += w
            unmapped_n += 1
            continue
        per_industry[ind] = per_industry.get(ind, 0.0) + w
    mapped_total = total - unmapped_w
    shares = ({ind: (w / mapped_total if mapped_total > 0 else 0.0)
               for ind, w in per_industry.items()} if per_industry else {})
    return {
        "industry_count": len(per_industry),
        "industry_shares": {k: round(v, 6) for k, v in
                            sorted(shares.items(), key=lambda kv: -kv[1])},
        "max_industry_share": round(max(shares.values()), 6) if shares else 0.0,
        "unmapped_count": unmapped_n,
        "unmapped_weight": round(unmapped_w / total, 6) if total > 0 else 0.0,
    }


def concentration_profile(holdings: Sequence[dict[str, Any]],
                          industry_map: dict[str, str] | None = None,
                          weight_mode: str = "auto") -> dict[str, Any]:
    """名单集中度画像。holdings 每项至少 {"code": ...}，可选 "weight" / "score"。

    weight_mode:
      auto   —— 有 weight 用 weight，否则等权
      equal  —— 强制等权
      score  —— 用 score 归一化（score 必须全部非负）
    空名单返回全零画像，不抛异常。
    """
    n = len(holdings)
    codes = [str(h.get("code") or "") for h in holdings]
    if n == 0:
        return {
            "n": 0, "code_count": 0, "unique_positions": 0, "duplicate_entries": 0,
            "hhi": 0.0, "hhi_ref": round(REF_HHI, 6), "hhi_ratio": None,
            "top5_share": 0.0, "top5_ref": round(REF_TOP5, 6), "top5_ratio": None,
            "top1_share": 0.0,
            "industry_count": 0, "industry_shares": {},
            "max_industry_share": 0.0, "unmapped_count": 0, "unmapped_weight": 0.0,
            "verdict": "空名单", "weight_mode": weight_mode,
        }

    if weight_mode not in ("auto", "equal", "score"):
        raise ValueError("weight_mode 只能是 auto/equal/score，拿到 %r" % (weight_mode,))
    has_weight = any(h.get("weight") is not None for h in holdings)
    has_score = any("score" in h for h in holdings)
    if weight_mode == "equal":
        used = "equal"
        w = equal_weights(n)
    elif weight_mode == "score":
        used = "score"
        w = normalize_weights([float(h.get("score") or 0) for h in holdings])
    elif has_weight:
        used = "weight"
        w = normalize_weights([float(h.get("weight") or 0) for h in holdings])
    elif has_score:
        used = "score"
        w = normalize_weights([float(h.get("score") or 0) for h in holdings])
    else:
        used = "equal"
        w = equal_weights(n)

    # 同一代码多条先合并成头寸，再量化——不然「全同票」会被算成等权 n 只
    merged = aggregate_by_code(codes, w)
    w = merged["weights"]
    codes = merged["codes"]

    h = hhi(w)
    t5 = top_k_share(w, 5)
    t1 = top_k_share(w, 1)
    ratio = h / REF_HHI
    verdict = ("比等权 30 更分散" if ratio < 0.9
               else "与等权 30 相当" if ratio <= 1.1
               else "比等权 30 更集中")
    prof: dict[str, Any] = {
        "n": n,
        "code_count": len({c for c in codes if c}),
        "unique_positions": len(w),
        "duplicate_entries": merged["duplicate_entries"],
        "hhi": round(h, 6),
        "hhi_ref": round(REF_HHI, 6),
        "hhi_ratio": round(ratio, 4),
        "top5_share": round(t5, 6),
        "top5_ref": round(REF_TOP5, 6),
        "top5_ratio": round(t5 / REF_TOP5, 4),
        "top1_share": round(t1, 6),
        "verdict": verdict,
        "weight_mode": used,
    }
    prof.update(industry_profile(codes, w, industry_map))
    return prof


def random_industry_quantile(codes: Sequence[str], universe: Sequence[str],
                             industry_map: dict[str, str], n_random: int = 500,
                             seed: int = 0) -> dict[str, Any]:
    """行业覆盖度的随机分位：从 universe 里随机抽同样多只，看覆盖行业数的分布。

    返回 {actual, p_value_low, p_value_high, random_min, random_median, random_max, n_random}。
    - p_value_low  = 随机抽样中覆盖行业数 <= 实际值的比例（越接近 0 越集中）
    - p_value_high = 随机抽样中覆盖行业数 >= 实际值的比例（越接近 0 越分散）
    只计有行业标签的票；实际覆盖数按映射后去重统计，与 industry_profile 同口径。
    """
    mapped_universe = [str(c) for c in universe if industry_map.get(str(c))]
    actual = len({industry_map[str(c)] for c in codes if industry_map.get(str(c))})
    k = min(len(codes), len(mapped_universe))
    if k == 0 or not mapped_universe:
        return {"actual": actual, "p_value_low": None, "p_value_high": None,
                "random_min": None, "random_median": None, "random_max": None,
                "n_random": 0}
    rng = random.Random(seed)
    draws: list[int] = []
    for _ in range(n_random):
        sample = rng.sample(mapped_universe, k)
        draws.append(len({industry_map[c] for c in sample}))
    draws.sort()
    return {
        "actual": actual,
        "p_value_low": round(sum(1 for d in draws if d <= actual) / len(draws), 4),
        "p_value_high": round(sum(1 for d in draws if d >= actual) / len(draws), 4),
        "random_min": draws[0],
        "random_median": draws[len(draws) // 2],
        "random_max": draws[-1],
        "n_random": len(draws),
    }


def load_industry_map(path: Path) -> dict[str, str]:
    """读行业映射：兼容裸 {code: 行业} 与仓库常见的 {"meta": ..., "map": {code: 行业}}。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("map", "industry", "mapping"):
            if isinstance(data.get(key), dict):
                return {str(k): str(v) for k, v in data[key].items()}
        if all(isinstance(v, str) for v in data.values()):
            return {str(k): v for k, v in data.items()}
    raise ValueError("行业映射结构不支持：%s" % path)


def load_holdings(path: Path) -> list[dict[str, Any]]:
    """从 picks JSON 取名单：支持 {"top": [...]} / {"holdings": [...]} / 裸列表。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("top", "holdings", "picks"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError("picks JSON 里找不到 top/holdings/picks 列表：%s" % path)
    if isinstance(data, list):
        return data
    raise ValueError("picks JSON 结构不支持：%s" % path)


def load_universe_codes(path: Path) -> list[str]:
    """参考池代码：支持裸列表 / {"top":[...]} / 行业映射（取键）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(x.get("code") or x) if isinstance(x, dict) else str(x) for x in data]
    if isinstance(data, dict):
        for key in ("top", "holdings", "picks"):
            if isinstance(data.get(key), list):
                return [str(x.get("code") or x) if isinstance(x, dict) else str(x)
                        for x in data[key]]
        for key in ("map", "industry", "mapping"):
            if isinstance(data.get(key), dict):
                return [str(k) for k in data[key]]
        if all(isinstance(v, str) for v in data.values()):
            return [str(k) for k in data]
    raise ValueError("参考池结构不支持：%s" % path)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="名单集中度画像（HHI / 前5占比 / 行业覆盖）")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--picks", help="picks JSON 路径（含 top/holdings 列表）")
    src.add_argument("--codes", help="逗号分隔的代码列表")
    ap.add_argument("--industry-map", help="code→行业 JSON 路径（可选）")
    ap.add_argument("--universe", help="随机分位用的参考池（JSON 列表或 picks 文件），可选")
    ap.add_argument("--weight-mode", default="auto", choices=["auto", "equal", "score"])
    ap.add_argument("--n-random", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args(argv)

    try:
        if args.picks:
            holdings = load_holdings(Path(args.picks))
        else:
            holdings = [{"code": c.strip()} for c in (args.codes or "").split(",") if c.strip()]
        industry_map = load_industry_map(Path(args.industry_map)) if args.industry_map else None
        profile = concentration_profile(holdings, industry_map, args.weight_mode)
        if args.universe and industry_map:
            universe = load_universe_codes(Path(args.universe))
            # 随机分位也按「合并后的头寸数」抽样，否则重复条目会把 k 放大
            uniq_codes = list(dict.fromkeys(
                str(h.get("code") or "") for h in holdings if h.get("code")))
            profile["industry_quantile"] = random_industry_quantile(
                uniq_codes, universe, industry_map, args.n_random, args.seed)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(profile, ensure_ascii=False, indent=2))
        return 0
    print("名单集中度画像｜n=%d（合并后 %d 个头寸，合并掉 %d 条重复）｜权重口径=%s"
          % (profile["n"], profile["unique_positions"],
             profile["duplicate_entries"], profile["weight_mode"]))
    print("  HHI=%.6f（等权30=%.6f，比值 %s）→ %s"
          % (profile["hhi"], profile["hhi_ref"],
             "n/a" if profile["hhi_ratio"] is None else "%.2fx" % profile["hhi_ratio"],
             profile["verdict"]))
    print("  前5占比=%.4f（等权30=%.4f）｜第一大占比=%.4f"
          % (profile["top5_share"], profile["top5_ref"], profile["top1_share"]))
    print("  行业覆盖=%d 个｜单行业最大占比=%.4f｜缺标签 %d 只（权重 %.2f%%）"
          % (profile["industry_count"], profile["max_industry_share"],
             profile["unmapped_count"], profile["unmapped_weight"] * 100))
    if "industry_quantile" in profile:
        q = profile["industry_quantile"]
        print("  随机同规模抽样：覆盖 %s 个（中位 %s）｜集中侧分位 %s｜分散侧分位 %s"
              % (q["actual"], q["random_median"], q["p_value_low"], q["p_value_high"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
