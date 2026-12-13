"""q-427 行业中性打分对照名单 —— **只观测，不进评分、不进纸面收益**。

台账每日快照多写一列 ``neutral_observational``：把当日生产 consensus 名单按
「行业内 rank → 正态分位」重排后取前 30，与生产前 30 对照重叠。它只进观测列：

* 不改 ``predictions.consensus``（``forward_score`` 仍只认生产名单）；
* 不进 ``predicted_cost.basket``；
* 不改任何策略/评分代码；实验口径见 ``strategy_lab/industry_neutral_ab.py``。

口径与 lab 完全一致：行业内第 r 名（0 起）取 ``(n-r-0.5)/n`` 分位点，同分按全市场
名次破平（不引入随机性）。行业来源优先级：通达信一级行业（``tdxhy.cfg`` +
``tdxzs.cfg``）→ 申万一级（``data/industry_sw_map.json``）→ 板块标签
（``data/industry_map.json``，标 ``degraded``，口径只到主板/创业板/科创板）。
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

TOP_N = 30
DEFAULT_TDX_CACHE = Path(os.environ.get("ASTOCK_TDX_CACHE", r"D:\tdx\T0002\hq_cache"))


def _load_tdx_industry(cache_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    """通达信本地行业文件 → {代码: 一级行业名}；缺文件即抛错，交给下一级兜底。"""
    name_by_code: dict[str, str] = {}
    for fn in ("tdxzs.cfg", "tdxzs3.cfg"):
        path = Path(cache_dir) / fn
        if not path.exists():
            continue
        for raw in path.read_text(encoding="gbk", errors="ignore").splitlines():
            parts = [p.strip() for p in raw.strip().split("|")]
            if len(parts) < 6:
                continue
            tcode = parts[-1]
            if len(tcode) == 5 and tcode[0] == "T" and tcode[1:].isdigit():
                name_by_code.setdefault(tcode, parts[0])
    if not name_by_code:
        raise RuntimeError(f"行业代码表缺失或为空：{cache_dir}")
    path = Path(cache_dir) / "tdxhy.cfg"
    if not path.exists():
        raise RuntimeError(f"缺少 {path}")
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="gbk", errors="ignore").splitlines():
        parts = [p.strip() for p in raw.strip().split("|")]
        if len(parts) < 3:
            continue
        name = name_by_code.get(parts[2][:5])
        if name:
            out[parts[1].zfill(6)] = name
    return out, {"source": "tdx", "codes": len(out), "groups": len(set(out.values())),
                 "degraded": False, "reason": None}


def _load_from_json(path: Path, source: str) -> tuple[dict[str, str], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    mapping = data.get("map") if isinstance(data, dict) and "map" in data else data
    imap = {str(k).zfill(6): str(v) for k, v in mapping.items()}
    if not imap:
        raise RuntimeError(f"{path} 为空")
    return imap, {"source": source, "codes": len(imap),
                  "groups": len(set(imap.values())), "degraded": False, "reason": None}


def load_industry_map(
    data_dir: Any = None, tdx_cache: Any = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """按优先级取行业映射；全不可用时返回空表并标 degraded（不猜行业）。"""
    data_path = Path(data_dir) if data_dir is not None else Path("data")
    errors: list[str] = []
    try:
        return _load_tdx_industry(Path(tdx_cache or DEFAULT_TDX_CACHE))
    except Exception as exc:  # noqa: BLE001 — 兜底链：出错就降级，不能因此中断落盘
        errors.append(f"tdx: {type(exc).__name__}: {exc}")
    for name, source in (("industry_sw_map.json", "sw"),
                         ("industry_map.json", "board")):
        path = data_path / name
        if not path.exists():
            continue
        try:
            imap, meta = _load_from_json(path, source)
            if source == "board":
                meta.update(degraded=True, reason="板块级兜底（只到主板/创业板/科创板）")
            if errors:
                meta["reason"] = "；".join(errors) + (f"；{meta['reason']}" if meta.get("reason") else "")
            return imap, meta
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return {}, {"source": "none", "codes": 0, "groups": 0, "degraded": True,
                "reason": "；".join(errors) or "无可用行业映射"}


def industry_quantile_scores(ranked: Sequence[str], imap: dict[str, str]) -> dict[str, float]:
    """行业内 rank → 正态分位；缺行业归属的进 UNKNOWN，不丢票。"""
    groups: dict[str, list[str]] = defaultdict(list)
    for code in ranked:
        groups[str(imap.get(code, "UNKNOWN"))].append(code)
    nd = NormalDist()
    out: dict[str, float] = {}
    for codes in groups.values():
        n = len(codes)
        for r, code in enumerate(codes):
            out[code] = nd.inv_cdf((n - r - 0.5) / n)
    return out


def neutral_picks(ranked: Sequence[str], imap: dict[str, str], top_n: int = TOP_N) -> list[str]:
    """按行业相对分位取前 top_n；同分按全市场名次破平。"""
    z = industry_quantile_scores(ranked, imap)
    rank_at = {code: i for i, code in enumerate(ranked)}
    return sorted(ranked, key=lambda c: (-z[c], rank_at[c]))[:top_n]


def build_neutral_observation(
    consensus: Sequence[dict], data_dir: Any = None, top_n: int = TOP_N,
    imap: dict[str, str] | None = None, industry_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生产 consensus（按排名）→ 行业中性对照名单 + 与生产前 N 的重叠。

    ``consensus`` 为空时返回空名单并把原因写进 ``degraded``，绝不凑数。
    """
    ranked = [str(item.get("code", "")).zfill(6) for item in consensus
              if str(item.get("code", "")).strip()]
    by_code = {str(item.get("code", "")).zfill(6): item for item in consensus}
    production = ranked[:top_n]
    if imap is None:
        imap, meta = load_industry_map(data_dir)
    else:
        meta = industry_meta or {"source": "injected", "codes": len(imap),
                                 "groups": len(set(imap.values())),
                                 "degraded": False, "reason": None}
    if not ranked:
        picks: list[str] = []
    elif not imap:
        # 无行业可分组时退化为原排名（等价于不做中性化），必须标出来
        picks = production
    else:
        picks = neutral_picks(ranked, imap, top_n)
    overlap = sorted(set(picks) & set(production))
    neutral_rows = [
        {"rank": i + 1, "code": code,
         "name": str(by_code.get(code, {}).get("name", "")),
         "industry": str(imap.get(code, "UNKNOWN"))}
        for i, code in enumerate(picks)
    ]
    reasons: list[str] = []
    if not ranked:
        reasons.append("no_predictions")
    if not imap:
        reasons.append("no_industry_map: 已退化为原排名")
    if meta.get("degraded"):
        reasons.append(str(meta.get("reason") or "行业映射降级"))
    return {
        "observational_only": True,
        "purpose": "industry-neutral score arm, observation only (not scored, not in paper returns)",
        "top_n": top_n,
        "production_basis": f"predictions.consensus[0:{top_n}] by rank",
        "production_picks": production,
        "neutral_picks": neutral_rows,
        "overlap_vs_production": {
            "count": len(overlap),
            "ratio": round(len(overlap) / max(1, len(production)), 4),
            "production_count": len(production),
            "neutral_count": len(picks),
            "codes": overlap,
        },
        "industry_map": {"source": meta.get("source"), "codes": meta.get("codes"),
                         "groups": meta.get("groups"), "degraded": bool(meta.get("degraded"))},
        "degraded": bool(reasons),
        "degraded_reason": "；".join(reasons) or None,
    }


def hash_view(block: dict[str, Any]) -> dict[str, Any]:
    """进内容哈希的视图：只取名单本体与计数，剔除本机路径等不可复现的信息。"""
    return {
        "top_n": block.get("top_n"),
        "production_picks": block.get("production_picks"),
        "neutral_codes": [row.get("code") for row in (block.get("neutral_picks") or [])],
        "overlap": (block.get("overlap_vs_production") or {}).get("count"),
        "industry_source": (block.get("industry_map") or {}).get("source"),
        "degraded": block.get("degraded"),
    }
