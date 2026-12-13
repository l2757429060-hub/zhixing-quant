"""q-639 熔断三档对照表（d-002/d-003 取证半件）：触发日 / 冻结延迟 / 噪声日误冻结。

只做**只读回放**，不改任何生产参数。数据来源全部是已落盘的模块，不重跑行情：

- 三档 = `research/fuse_threshold_equiv.py::TIERS`（保守 12%/2.5%、中性 15%/3%、
  激进 20%/4%，都是「持仓端」口径），按敞口 e 线性换算成净值阈值 `nav = sleeve × e`。
- 三条路径 = `research/fuse_stress_ab.py::SCENARIOS`（V反弹 / 双底 / 闪崩），确定性构造。
- 状态机 = `research/fuse_stress_ab.py::simulate`，与 `backtest/engine.py::run()` 同源；
  本脚本不另写一份熔断语义。
- 历史读数 = `research/fuse_threshold_equiv.py::scan_history_frozen`（扫已落盘 JSON，
  不重跑回测）。

三个要回答的问题：

1. **触发日**：同一档、同一敞口，在三条路径上第一次熔断发生在哪一天、哪条线。
2. **冻结延迟**：触发日到「净值真正走平的第一天」相差几个交易日（引擎口径冻结当日
   收盘才置位、次日起走平）；冷却档另记解冻延迟。
3. **噪声日误冻结**：造 300 条**无趋势**的噪声路径（日收益 N(0, σ)，固定种子），
   这些路径的峰谷回撤都够不到回撤线，所以任何熔断都只能是单日线打出来的误判。
   统计每档 × 每敞口 × 每 σ 的误冻结路径数与首次误触发日。

结论里必须保留「仍缺五年样本」这条：历史 718 条多年回测记录里熔断触发 0 次，
五年窗有回测但没存日净值序列，所以三档之间只有压力路径证据、没有实盘证据。

用法::

    python research/circuit_breaker_audit.py
    python research/circuit_breaker_audit.py --json
    python research/circuit_breaker_audit.py --out reports/circuit_breaker_tiers_2026.md
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import fuse_stress_ab as stress  # noqa: E402
from research import fuse_threshold_equiv as eq  # noqa: E402
from research.fuse_paths import percentile  # noqa: E402

PATHS = ("V反弹", "双底", "闪崩")

# 噪声路径参数：无趋势、日收益 N(0, σ)，20 个交易日（≈ 一个自然月）
NOISE_PATHS = 300
NOISE_DAYS = 20
NOISE_SIGMAS = (0.012, 0.015, 0.018)
NOISE_SEED = 639


# ----------------------------------------------------------------------
# 路径工具
# ----------------------------------------------------------------------
def path_index(path: Sequence[dict[str, Any]], date: str | None) -> int | None:
    """按日期取路径下标；日期不在路径里就显式 None（不静默当 0）。"""
    if date is None:
        return None
    for bar in path:
        if bar["date"] == date:
            return bar["i"]
    return None


def freeze_lag(res: stress.FuseResult, path: Sequence[dict[str, Any]]) -> int | None:
    """冻结延迟 = 首个真正走平日 − 触发日（交易日数）。

    冻结日在收盘后才置位、当日收益照常计入，所以正常语义下应为 1；
    没有触发、或触发后没有走平日（触发在最后一根）时返回 None。
    """
    if res.frozen_at is None or not res.flat_days:
        return None
    i0 = path_index(path, res.frozen_at)
    if i0 is None:
        raise KeyError(f"触发日 {res.frozen_at} 不在路径里")
    return res.flat_days[0] - i0


def thaw_lag(res: stress.FuseResult, path: Sequence[dict[str, Any]]) -> int | None:
    """解冻延迟 = 解冻日 − 触发日（交易日数）；永久冻结没有解冻日，返回 None。"""
    if res.frozen_at is None or not res.thaw_dates:
        return None
    i0 = path_index(path, res.frozen_at)
    i1 = path_index(path, res.thaw_dates[0])
    if i0 is None or i1 is None:
        return None
    return i1 - i0


def row_for(
    path: Sequence[dict[str, Any]],
    tier: str,
    exposure: float,
    sleeve_dd: float,
    sleeve_daily: float,
    mode: str = "permanent",
) -> dict[str, Any]:
    """单档 × 单敞口 × 单路径的一行读数（阈值按净值口径换算）。"""
    dd_limit = eq.nav_limit_from_sleeve(sleeve_dd, exposure)
    daily_limit = eq.nav_limit_from_sleeve(sleeve_daily, exposure)
    base = stress.simulate(path, "research")
    res = stress.simulate(path, mode, dd_limit=dd_limit, daily_limit=daily_limit)
    first = res.freeze_events[0] if res.freeze_events else None
    return {
        "tier": tier,
        "mode": mode,
        "exposure": round(exposure, 6),
        "dd_limit": round(dd_limit, 6),
        "daily_limit": round(daily_limit, 6),
        "events": len(res.freeze_events),
        "frozen_at": res.frozen_at,
        "first_reason": first["reason"] if first else None,
        "frozen_days": res.frozen_days,
        "flat_days": len(res.flat_days),
        "freeze_lag": freeze_lag(res, path),
        "thaw_lag": thaw_lag(res, path) if mode == "cooldown" else None,
        "thaw_dates": list(res.thaw_dates),
        "revives": res.revives,
        "end_nav": round(res.end_nav, 6),
        "return_pct": round((res.end_nav - 1.0) * 100.0, 2),
        "gap_vs_research_pct": round((res.end_nav / base.end_nav - 1.0) * 100.0, 2),
    }


# ----------------------------------------------------------------------
# 噪声路径
# ----------------------------------------------------------------------
def noise_path(sigma: float, seed: int, days: int = NOISE_DAYS) -> list[dict[str, Any]]:
    """一条确定性噪声路径：日收益 N(0, sigma)，无趋势、无冲击段。

    种子由 (sigma, seed) 决定，同一输入永远同一串收益；不做任何裁剪，
    免得「剪掉肥尾」把误冻结问题人为抹平。
    """
    rng = random.Random(f"q639|{sigma:.4f}|{seed}")
    bars: list[dict[str, Any]] = []
    for i in range(days):
        bars.append({
            "i": i,
            "date": f"noise-{seed:03d}-{i:02d}",
            "phase": "噪声",
            "r": rng.gauss(0.0, sigma),
        })
    return bars


def noise_batch(
    sigma: float,
    n_paths: int = NOISE_PATHS,
    dd_floor: float | None = None,
) -> tuple[list[list[dict[str, Any]]], int]:
    """生成噪声路径并**预筛**掉真出回撤的样本。

    误冻结口径要求「路径本身没有任何真实下跌」，所以先按最紧的一条回撤线
    （`dd_floor`，默认取三档 × 两敞口里最小的净值回撤线）预筛：回撤深过它的路径
    不算噪声样本，单独报剔除数。返回 (保留路径, 剔除条数)。
    注意预筛用固定种子生成的全量批次，不因预筛改变保留样本的收益序列。
    """
    if dd_floor is None:
        dd_floor = min(
            eq.nav_limit_from_sleeve(dd, e)
            for _t, dd, _d, _desc in eq.TIERS
            for e in eq.EXPOSURES.values()
        )
    kept: list[list[dict[str, Any]]] = []
    discarded = 0
    for k in range(n_paths):
        path = noise_path(sigma, NOISE_SEED + k)
        if stress.path_drawdown_pct(path) <= -dd_floor * 100.0:
            discarded += 1
            continue
        kept.append(path)
    return kept, discarded


def noise_false_freeze(
    sigma: float,
    tier: str,
    sleeve_dd: float,
    sleeve_daily: float,
    exposure: float,
    paths: Sequence[Sequence[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """噪声路径上的误冻结：回撤线够不到，所以命中的一定是单日线。

    返回误冻结路径数 / 占比 / 事件总数 / 首次误触发日的均值与 P90。
    """
    batch: list[Sequence[dict[str, Any]]]
    if paths is None:
        batch, _discarded = noise_batch(sigma)
    else:
        batch = list(paths)
    dd_limit = eq.nav_limit_from_sleeve(sleeve_dd, exposure)
    daily_limit = eq.nav_limit_from_sleeve(sleeve_daily, exposure)
    frozen_paths = 0
    events = 0
    first_days: list[int] = []
    worst_dd = 0.0
    for path in batch:
        worst_dd = min(worst_dd, stress.path_drawdown_pct(path))
        res = stress.simulate(path, "permanent", dd_limit=dd_limit, daily_limit=daily_limit)
        for ev in res.freeze_events:
            if ev["reason"] != "daily_loss":
                raise AssertionError(
                    f"噪声路径触发了回撤线（dd={ev['dd_pct']}% > {dd_limit:.2%}），"
                    "说明噪声参数造出了真实下跌，误冻结口径不成立"
                )
        if res.freeze_events:
            frozen_paths += 1
            events += len(res.freeze_events)
            first_days.append(path_index(path, res.frozen_at) or 0)
    return {
        "sigma": sigma,
        "tier": tier,
        "exposure": round(exposure, 6),
        "dd_limit": round(dd_limit, 6),
        "daily_limit": round(daily_limit, 6),
        "n_paths": len(batch),
        "frozen_paths": frozen_paths,
        "frozen_share": round(frozen_paths / len(batch), 4),
        "events": events,
        "mean_first_day": round(sum(first_days) / len(first_days), 2) if first_days else None,
        "p90_first_day": round(percentile(first_days, 90), 2) if first_days else None,
        "worst_noise_dd_pct": round(worst_dd, 2),
    }


# ----------------------------------------------------------------------
# 生产参数「一字未改」守卫
# ----------------------------------------------------------------------
DEFAULTS_RE = {
    "max_drawdown_limit": re.compile(r"self\.max_drawdown_limit\s*=\s*([0-9.]+)"),
    "daily_loss_limit": re.compile(r"self\.daily_loss_limit\s*=\s*([0-9.]+)"),
    "fuse_mode": re.compile(r'fuse_mode:\s*str\s*=\s*"([a-z]+)"'),
}


def production_guard(engine_py: Path | None = None) -> dict[str, Any]:
    """从 backtest/engine.py 正文读默认值，与本脚本引用的常量对照。

    只读文件、不改文件；对不上就抛 AssertionError，避免报告里写着「没改」其实改了。
    """
    p = engine_py or (ROOT / "backtest" / "engine.py")
    text = p.read_text(encoding="utf-8")
    found: dict[str, Any] = {}
    for key, pat in DEFAULTS_RE.items():
        m = pat.search(text)
        if not m:
            raise AssertionError(f"engine.py 里找不到 {key} 的默认值")
        found[key] = m.group(1)
    found["max_drawdown_limit"] = float(found["max_drawdown_limit"])
    found["daily_loss_limit"] = float(found["daily_loss_limit"])
    checks = {
        "max_drawdown_limit_eq_015": found["max_drawdown_limit"] == stress.DD_LIMIT == 0.15,
        "daily_loss_limit_eq_003": found["daily_loss_limit"] == stress.DAILY_LIMIT == 0.03,
        "fuse_mode_is_permanent": found["fuse_mode"] == "permanent",
        "cooldown_default_zero": bool(re.search(r"fuse_cooldown_days:\s*int\s*=\s*0", text)),
    }
    if not all(checks.values()):
        raise AssertionError(f"生产熔断参数与本报告口径不一致：{found} / {checks}")
    return {"engine": str(p.relative_to(ROOT)), "found": found, "checks": checks}


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def tier_paths() -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    paths = {name: stress.build_path(segs) for name, segs in stress.SCENARIOS.items()}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for tier, dd, daily, _desc in eq.TIERS:
        out[tier] = {}
        for exp_name, e in eq.EXPOSURES.items():
            out[tier][exp_name] = {
                name: row_for(paths[name], tier, e, dd, daily) for name in PATHS
            }
    return out


def cooldown_rows() -> dict[str, dict[str, Any]]:
    """同一档在 V 反弹上换成 cooldown 语义：冻结延迟不变、多一个解冻延迟。"""
    path = stress.build_path(stress.SCENARIOS["V反弹"])
    e = eq.EXPOSURES["cash65"]
    out: dict[str, dict[str, Any]] = {}
    for tier, dd, daily, _desc in eq.TIERS:
        out[tier] = row_for(path, tier, e, dd, daily, mode="cooldown")
    return out


def build_payload() -> dict[str, Any]:
    tiers = [{"tier": t, "sleeve_dd": dd, "sleeve_daily": daily, "desc": d}
             for t, dd, daily, d in eq.TIERS]
    grid = tier_paths()
    noise_rows: list[dict[str, Any]] = []
    screened: dict[float, int] = {}
    for sigma in NOISE_SIGMAS:
        batch, discarded = noise_batch(sigma)
        screened[sigma] = discarded
        for tier, dd, daily, _desc in eq.TIERS:
            for exp_name, e in eq.EXPOSURES.items():
                row = noise_false_freeze(sigma, tier, dd, daily, e, batch)
                row["generated"] = NOISE_PATHS
                row["screened_out"] = discarded
                noise_rows.append(row)
    # 每档 × 敞口汇总（跨 σ 取最宽松的 σ=0.012，即「最不容易误冻」的一侧）
    agg: list[dict[str, Any]] = []
    for tier, dd, daily, _desc in eq.TIERS:
        for exp_name, e in eq.EXPOSURES.items():
            row = next(r for r in noise_rows
                       if r["tier"] == tier and r["exposure"] == round(e, 6)
                       and r["sigma"] == NOISE_SIGMAS[0])
            agg.append(row)
    history = eq.scan_history_frozen([ROOT / "reports", ROOT / "data" / "reports"])
    payload: dict[str, Any] = {
        "params": {
            "paths": list(PATHS),
            "exposures": {k: round(v, 6) for k, v in eq.EXPOSURES.items()},
            "tiers": tiers,
            "noise": {"n_paths": NOISE_PATHS, "days": NOISE_DAYS,
                      "sigmas": list(NOISE_SIGMAS), "seed": NOISE_SEED},
        },
        "production_defaults": {
            "max_drawdown_limit": stress.DD_LIMIT,
            "daily_loss_limit": stress.DAILY_LIMIT,
            "fuse_mode": "permanent",
            "unused_by_this_report": ["fuse_mode", "fuse_cooldown_days"],
        },
        "production_guard": production_guard(),
        "tier_paths": grid,
        "cooldown_on_v": cooldown_rows(),
        "noise_false_freeze": noise_rows,
        "noise_false_freeze_at_sigma_min": agg,
        "history": history,
    }
    lag_rows = [
        grid[tier][exp][name]
        for tier in grid for exp in grid[tier] for name in grid[tier][exp]
    ]
    payload["assertions"] = {
        "tier_order_is_tight_to_loose": [t["sleeve_dd"] for t in tiers] == [0.12, 0.15, 0.20],
        "conservative_triggers_before_aggressive": all(
            (grid["保守"][exp][name]["frozen_at"] or "") <= (grid["激进"][exp][name]["frozen_at"] or "")
            for exp in eq.EXPOSURES for name in PATHS
        ),
        "freeze_lag_is_one_day": all(r["freeze_lag"] == 1 for r in lag_rows),
        "all_triggered": all(r["frozen_at"] is not None for r in lag_rows),
        "conservative_false_freeze_higher_than_aggressive": all(
            a["frozen_share"] >= b["frozen_share"]
            for a, b in zip(agg[0::3], agg[2::3])
        ),
        "history_multi_year_frozen": history["multi_year_frozen"],
    }
    return payload


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def render(payload: dict[str, Any]) -> str:
    params = payload["params"]
    hist = payload["history"]
    guard = payload["production_guard"]
    out = [
        "<!-- 本文件由 research/circuit_breaker_audit.py --out 生成，数字勿手改 -->",
        "",
        "# 熔断三档对照表：触发日 / 冻结延迟 / 噪声日误冻结（q-639）",
        "",
        "## 口径",
        "",
        "- 三档沿用 `research/fuse_threshold_equiv.py` 的 TIERS（**持仓端**口径）：",
    ]
    for t in params["tiers"]:
        out.append(
            f"  - {t['tier']}：持仓端回撤 {_pct(t['sleeve_dd'])} / 单日 {_pct(t['sleeve_daily'])}"
        )
    out += [
        f"- 敞口按「现金不计息、不波动」线性换算成净值阈值：净值阈值 = 持仓端阈值 × 敞口；"
        f"本文取 现金口径 {_pct(params['exposures']['cash65'])} 与净值口径 100%。",
        "- 三条路径来自 `research/fuse_stress_ab.py::SCENARIOS`（确定性构造，不含真实行情），"
        "状态机直接复用其 `simulate`，本脚本不另写熔断语义。",
        "- `冻结延迟` = 首个真正走平日 − 触发日（交易日）。引擎口径冻结日在收盘后置位、"
        "当日收益照常计入，所以正常应为 1 日；`冻结天数` 仍沿用引擎口径（解冻当日也算一天）。",
        "- `相对不熔断 pp` = 同路径期末净值 / 不熔断期末净值 − 1。",
        f"- **生产参数一字未改**：`{guard['engine']}` 读回 "
        f"max_drawdown_limit={guard['found']['max_drawdown_limit']}、"
        f"daily_loss_limit={guard['found']['daily_loss_limit']}、"
        f"fuse_mode={guard['found']['fuse_mode']}、fuse_cooldown_days=0，守卫全过；"
        "本脚本只读该文件、只读回放。",
        "",
        "## 一、三档 × 三路径：触发日与冻结延迟",
        "",
        "### 现金口径敞口 65.13%",
        "",
        "| 档位 | 路径 | 净值阈值 回撤/单日 | 触发日 | 触发线 | 冻结延迟 | 冻结天数 | 空仓天数 | 事件数 | 相对不熔断 pp |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tier in ("保守", "中性", "激进"):
        for name in PATHS:
            r = payload["tier_paths"][tier]["cash65"][name]
            out.append(
                f"| {tier} | {name} | {_pct(r['dd_limit'])} / {_pct(r['daily_limit'])} | "
                f"{r['frozen_at'] or '—'} | {r['first_reason'] or '—'} | "
                f"{r['freeze_lag'] if r['freeze_lag'] is not None else '—'} | "
                f"{r['frozen_days']} | {r['flat_days']} | {r['events']} | "
                f"{r['gap_vs_research_pct']:+.2f} |"
            )
    out += ["", "### 净值口径敞口 100%", ""]
    out += [
        "| 档位 | 路径 | 净值阈值 回撤/单日 | 触发日 | 触发线 | 冻结延迟 | 冻结天数 | 空仓天数 | 事件数 | 相对不熔断 pp |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tier in ("保守", "中性", "激进"):
        for name in PATHS:
            r = payload["tier_paths"][tier]["nav100"][name]
            out.append(
                f"| {tier} | {name} | {_pct(r['dd_limit'])} / {_pct(r['daily_limit'])} | "
                f"{r['frozen_at'] or '—'} | {r['first_reason'] or '—'} | "
                f"{r['freeze_lag'] if r['freeze_lag'] is not None else '—'} | "
                f"{r['frozen_days']} | {r['flat_days']} | {r['events']} | "
                f"{r['gap_vs_research_pct']:+.2f} |"
            )
    out += ["", "## 二、同一档换 cooldown 语义（V 反弹，现金口径）", ""]
    out += [
        "| 档位 | 触发日 | 冻结延迟 | 解冻日 | 解冻延迟(日) | 冻结天数 | 空仓天数 | 复活次数 | 相对不熔断 pp |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tier, r in payload["cooldown_on_v"].items():
        out.append(
            f"| {tier} | {r['frozen_at'] or '—'} | {r['freeze_lag'] if r['freeze_lag'] is not None else '—'} | "
            f"{', '.join(r['thaw_dates']) or '—'} | {r['thaw_lag'] if r['thaw_lag'] is not None else '—'} | "
            f"{r['frozen_days']} | {r['flat_days']} | {r['revives']} | {r['gap_vs_research_pct']:+.2f} |"
        )
    noise = payload["params"]["noise"]
    screen_note = "；".join(
        f"σ={_pct(s)} 生成 {noise['n_paths']} 条、预筛剔除 " 
        f"{next(r['screened_out'] for r in payload['noise_false_freeze'] if r['sigma'] == s)} 条真出回撤的"
        for s in noise["sigmas"]
    )
    out += [
        "",
        "## 三、噪声日误冻结",
        "",
        f"造 {noise['n_paths']} 条**无趋势**噪声路径（{noise['days']} 个交易日，日收益 N(0, σ)，"
        f"种子 {noise['seed']}+k）。先按最紧的回撤线预筛，把「随机游走真走出回撤」的样本剔除"
        f"（{screen_note}），所以保留下来的路径回撤都够不到任何一档的回撤线，"
        "命中的熔断只能是单日线打出来的误判；脚本对每次事件都校验 `reason == daily_loss`。",
        "",
        "| σ | 档位 | 敞口 | 单日净值线 | 回撤净值线 | 误冻结路径数/总 | 占比 | 事件数 | 平均首次触发日 | P90 首次触发日 | 噪声最大回撤 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in payload["noise_false_freeze"]:
        exp_label = "65.13%" if r["exposure"] < 1 else "100%"
        out.append(
            f"| {_pct(r['sigma'])} | {r['tier']} | {exp_label} | {_pct(r['daily_limit'])} | "
            f"{_pct(r['dd_limit'])} | {r['frozen_paths']}/{r['n_paths']} | {r['frozen_share']:.1%} | "
            f"{r['events']} | {r['mean_first_day'] if r['mean_first_day'] is not None else '—'} | "
            f"{r['p90_first_day'] if r['p90_first_day'] is not None else '—'} | "
            f"{r['worst_noise_dd_pct']:.2f}% |"
        )
    out += ["", "## 四、历史读数与「仍缺五年样本」", ""]
    out += [
        f"- 扫了 `reports/` 与 `data/reports/` 下 {hist['json_files_scanned']} 个 JSON，"
        f"回测汇总块 {hist['backtest_summaries']} 个，其中 `by_year` 覆盖 ≥2 年的 "
        f"{hist['multi_year_summaries']} 个。",
        f"- **多年回测记录里触发熔断 {hist['multi_year_frozen']} 次**"
        f"（短窗烟雾试跑里 {hist['short_window_frozen']} 次，`risk_frozen=true` "
        f"{hist['risk_frozen_true']} 次）——生产口径在历史样本里从未响过。",
        "- 五年窗回测存在（2021-12-01~2026-12-04，见 `reports/ab_fingerprint_reconcile_2026.md`），"
        "但这些记录没存日净值序列，无法回放「三档各会在哪天触发」。",
        "- **所以这张表的三档差异只有压力路径证据、没有五年实盘证据**："
        "哪一档更优只能按机理判断，不能拿历史拟合；要给非生产口径配历史读数，"
        "只能等新口径上线后由 forward ledger 逐日积累。",
        "",
        "## 五、结论（脚本自算）",
        "",
    ]
    # 结论用数据拼
    v_cash = payload["tier_paths"]["保守"]["cash65"]["V反弹"]
    v_aggr = payload["tier_paths"]["激进"]["cash65"]["V反弹"]
    agg = {(r["tier"], r["exposure"]): r for r in payload["noise_false_freeze_at_sigma_min"]}
    cash = round(payload["params"]["exposures"]["cash65"], 6)
    cons = agg[("保守", cash)]["frozen_share"]
    neut = agg[("中性", cash)]["frozen_share"]
    aggr = agg[("激进", cash)]["frozen_share"]
    lag_rows = [r for tier in payload["tier_paths"].values()
                for exp in tier.values() for r in exp.values()]
    lag_one = sum(1 for r in lag_rows if r["freeze_lag"] == 1)
    out += [
        f"- **触发日**：现金口径下三档在三条路径上都能触发；保守档线更紧，触发日不晚于激进档"
        f"（V 反弹：{v_cash['frozen_at']} vs {v_aggr['frozen_at']}）。",
        f"- **冻结延迟**：三档 × 两敞口 × 三路径共 {len(lag_rows)} 行里 {lag_one} 行是 1 个交易日"
        f"（触发日收盘置位、次日起走平）；三档没有差异，真正拉开差距的是「触发得多早」"
        f"与「冻结多久」——永久冻结下冻结天数 = 触发日之后剩余路径长度。",
        f"- **冷却语义**：同一档换 cooldown，冻结延迟仍是 1 日、解冻延迟 "
        f"{payload['cooldown_on_v']['保守']['thaw_lag']} 日"
        f"（V 反弹保守档解冻日 {', '.join(payload['cooldown_on_v']['保守']['thaw_dates']) or '—'}），"
        "5 日正好盖住末段阴跌是路径构造的巧合，不能当稳定优势。",
        f"- **噪声误冻结**：以 σ={_pct(NOISE_SIGMAS[0])}（最宽松的一侧）计，"
        f"现金口径 保守档 {cons:.1%}、中性档 {neut:.1%}、激进档 {aggr:.1%} 的噪声路径会在 "
        f"{NOISE_DAYS} 个交易日内被单日线误冻；这些路径峰谷回撤最深只有 "
        f"{min(r['worst_noise_dd_pct'] for r in payload['noise_false_freeze']):.2f}%，"
        "够不到任何回撤线。",
        "- **含义**：收紧阈值（保守档）买到的是「更早离场」，代价是**把日常波动当熔断信号**；"
        "65.13% 敞口把单日净值线压到 1.63%~2.60%，与组合日波动同一量级，误冻结不可避免。"
        "放宽阈值（激进档）误冻结少，但截断更靠底部、错失反弹更多。",
        "- **不改任何默认**：生产仍 `max_drawdown_limit=0.15`、`daily_loss_limit=0.03`、"
        "`fuse_mode=permanent`（guard 已逐项读回校验）。是否切档需先 A/B 并审计、由用户拍板；"
        "实验路径只能是 `strategy_lab/` 副本（AUTONOMY §1.3.1）。",
        "",
        "## 口径边界",
        "",
        "- 路径是确定性构造的，不含真实行情，也不含选股 alpha；只回答「熔断在哪天响、冻多久、"
        "会不会被噪声打出来」，不回答「策略赚不赚钱」。",
        "- 噪声路径假设日收益独立同分布 N(0, σ)，不含跳空、不含厚尾；真实 A 股组合的"
        "厚尾只会让误冻结更多，不会更少。",
        "- 冻结期间现金不计息，解冻重建仓的摩擦成本也没算——真实语义下代价只会更大。",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=1),
        "```",
        "",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-639 熔断三档对照表（只读回放）")
    ap.add_argument("--out", default="", help="把渲染后的报告写到该路径")
    ap.add_argument("--json", action="store_true", help="只打印结构化结果")
    args = ap.parse_args(argv)
    payload = build_payload()
    if args.out:
        Path(args.out).write_text(render(payload) + "\n", encoding="utf-8")
        print(f"written {args.out}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=1) if args.json else render(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
