r"""把"原有策略"和"模型调优"放在同一条时间线上，供看板展示。

数据来源（只读）：
- data/reports/ml_factor/backtest_*.json        原有选股策略的回测汇总
- data/reports/overnight/validation_best_*.json 最新候选因子的样本内/样本外验证
- <run>/rounds.jsonl                            Qwen 自训练每轮综合分
- data/reports/sidechain/{registry,overlay,loop}.json 侧链因子与挂载情况

对外只暴露 :func:`build`，返回可直接 json.dumps 的字典。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from qwen_tuning import train_control

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "data" / "reports"


def _latest(pattern: str, folder: str) -> Path | None:
    paths = sorted((REPORTS / folder).glob(pattern), key=lambda p: p.stat().st_mtime)
    return paths[-1] if paths else None


def _read_json(path: Path | None) -> dict[str, Any]:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _num(value: Any) -> float | None:
    """把 '13.05%' / '-9.24%' / 0.79 统一成数值。"""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("%", "").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _mtime(path: Path | None) -> str | None:
    if not path or not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def baseline_strategy() -> dict[str, Any]:
    """原策略口径：B1 原版 0AMV 冻结规则的三折复核（不是 120 股 ML 链路）。"""
    path = PROJECT_ROOT / "reports" / "b1_original_amv_frozen_folds_20260905.json"
    data = _read_json(path if path.exists() else None)
    folds: list[dict[str, Any]] = []
    for fold in data.get("folds") or []:
        base = fold.get("baseline") or {}
        window = fold.get("window") or []
        folds.append({
            "window": window,
            "annual_return": _num(base.get("annual_return")),
            "max_drawdown": _num(base.get("max_drawdown")),
            "sharpe": _num(base.get("sharpe_ratio")),
            "win_rate": _num(base.get("win_rate")),
            "trades": base.get("total_trades"),
        })
    annuals = [f["annual_return"] for f in folds if f["annual_return"] is not None]
    trades = [f["trades"] for f in folds if isinstance(f["trades"], (int, float))]
    win_weighted = None
    if folds and sum(trades):
        win_weighted = sum((f["win_rate"] or 0) * (f["trades"] or 0) for f in folds) / sum(trades)
    return {
        "source": str(path) if path.exists() else None,
        "as_of": _mtime(path if path.exists() else None),
        "name": "B1 原版0AMV（冻结规则）",
        "period": {"start": folds[0]["window"][0] if folds else None,
                   "end": folds[-1]["window"][-1] if folds else None},
        "folds": folds,
        "annual_return": round(sum(annuals) / len(annuals), 2) if annuals else None,
        "annual_range": [min(annuals), max(annuals)] if annuals else None,
        "total_trades": sum(trades) if trades else None,
        "win_rate": round(win_weighted, 1) if win_weighted is not None else None,
        "note": "三折全为负；当前股票池、非 point-in-time，不能当作上线证书。",
    }


def ml_reference() -> dict[str, Any]:
    """120 股 ML 链路回测：README 明确说只做链路验证，不作策略结论。"""
    path = _latest("backtest_*.json", "ml_factor")
    data = _read_json(path)
    summary = data.get("summary") or {}
    factor = data.get("factor") or {}
    return {
        "source": str(path) if path else None,
        "as_of": _mtime(path),
        "name": factor.get("name") or "ml_factor",
        "period": data.get("period") or {},
        "annual_return": _num(summary.get("annual_return")),
        "max_drawdown": _num(summary.get("max_drawdown")),
        "sharpe": _num(summary.get("sharpe_ratio")),
        "win_rate": _num(summary.get("win_rate")),
        "trades": summary.get("total_trades"),
        "note": "120 只股票、存在幸存者偏差，README 明确说不作策略结论。",
    }


def candidate_validation() -> dict[str, Any]:
    path = _latest("validation_best_*.json", "overnight")
    data = _read_json(path)
    backtests = data.get("backtests") or {}
    rows: list[dict[str, Any]] = []
    for key, item in backtests.items():
        rows.append({
            "key": key,
            "segment": "样本外 2026" if key.startswith("oos_") else "样本内 2024-2025",
            "annual_return": _num(item.get("annual_return")),
            "total_return": _num(item.get("total_return")),
            "max_drawdown": _num(item.get("max_drawdown")),
            "sharpe": _num(item.get("sharpe")),
            "win_rate": _num(item.get("win_rate")),
            "trades": item.get("trades"),
        })
    best = max((r for r in rows if r["segment"].startswith("样本内")),
               key=lambda r: r["annual_return"] or -999, default=None)
    oos = None
    if best:
        # 用同一档位做样本内/样本外对照，避免 top5 对 top10 的口径错位
        suffix = best["key"].split("_", 2)[-1] if best["key"].startswith("2024_2025_") else ""
        oos = next((r for r in rows if r["key"] == "oos_2026_" + suffix), None)
    if oos is None:
        oos = max((r for r in rows if r["segment"].startswith("样本外")),
                  key=lambda r: r["annual_return"] or -999, default=None)
    ic = []
    for name, item in (data.get("ic") or {}).items():
        ic.append({"period": name, "mean_ic": item.get("mean_ic"), "n": item.get("n")})
    return {
        "source": str(path) if path else None,
        "as_of": _mtime(path),
        "name": data.get("name"),
        "expression": data.get("expression"),
        "generated_at": data.get("generated_at"),
        "backtests": rows,
        "best_in_sample": best,
        "best_oos": oos,
        "ic": ic,
    }


def tuning_progress() -> dict[str, Any]:
    run = train_control.latest_run()
    rows = _read_jsonl(run / "rounds.jsonl") if run else []
    scored = [r for r in rows if isinstance(r.get("score"), dict)]
    baseline = None
    for row in reversed(rows):
        if row.get("baseline_score") is not None:
            baseline = _num(row.get("baseline_score"))
            break
    scores = [_num((r.get("score") or {}).get("score")) for r in scored]
    scores = [s for s in scores if s is not None]
    promoted = sum(1 for r in scored if r.get("promoted") and r.get("baseline_score") is not None)
    identical = sum(1 for s in scores if baseline is not None and abs(s - baseline) < 1e-9)
    series = []
    for r in scored[-30:]:
        series.append({
            "round": r.get("round"),
            "score": _num((r.get("score") or {}).get("score")),
            "promoted": bool(r.get("promoted")),
            "schema": _num((r.get("score") or {}).get("schema")),
            "quality": _num((r.get("score") or {}).get("quality")),
        })
    last = scored[-1] if scored else {}
    return {
        "run": run.name if run else None,
        "rounds": len(rows),
        "scored_rounds": len(scored),
        "promoted": promoted,
        "baseline_score": baseline,
        "last_round": last.get("round"),
        "last_score": _num((last.get("score") or {}).get("score")),
        "max_score": max(scores) if scores else None,
        "identical_to_baseline": identical,
        "gate": 0.02,
        "series": series,
    }


def sidechain_progress() -> dict[str, Any]:
    registry = _read_json(REPORTS / "sidechain" / "registry.json")
    overlay = _read_json(REPORTS / "sidechain" / "overlay.json")
    loop = _read_json(REPORTS / "sidechain" / "loop.json")
    rows = _read_jsonl(REPORTS / "sidechain" / "rounds.jsonl")
    items = (registry.get("items") or {}).values()
    counts = {"proposed": 0, "validated": 0, "promoted": 0, "rejected": 0}
    for item in items:
        status = str(item.get("status") or "")
        if status in counts:
            counts[status] += 1
    last = rows[-1] if rows else {}
    return {
        "registry_updated_at": registry.get("updated_at"),
        "counts": counts,
        "overlay_count": overlay.get("count") or len(overlay.get("factors") or []),
        "loop_round": loop.get("round"),
        "loop_stage": loop.get("stage"),
        "last_round": last.get("round"),
        "last_promoted": last.get("promoted"),
        "last_validated": last.get("validated"),
        "last_overlay": last.get("overlay_count"),
        "note": "侧链只新增文件与配置，不改 strategy/ 下原有策略实现；回测为样本内。",
    }


def build() -> dict[str, Any]:
    base = baseline_strategy()
    ml = ml_reference()
    cand = candidate_validation()
    tune = tuning_progress()
    side = sidechain_progress()

    lines: list[str] = []
    folds = base.get("folds") or []
    if folds:
        fold_text = " / ".join(
            f"{f['window'][0][:7]}~{f['window'][-1][:7]} {f['annual_return']:+.2f}%"
            for f in folds if f.get("annual_return") is not None
        )
        lines.append(
            f"{base.get('name')} 三折年化 {fold_text}，全为负；"
            f"合计 {base.get('total_trades')} 笔、加权胜率 {base.get('win_rate')}%。"
        )
    if ml.get("annual_return") is not None:
        lines.append(
            f"ML 因子链路回测 {ml.get('period', {}).get('start', '—')} ~ "
            f"{ml.get('period', {}).get('end', '—')} 年化 {ml['annual_return']:.2f}%、"
            f"回撤 {ml.get('max_drawdown'):.2f}%、夏普 {ml.get('sharpe')}；"
            "但只有 120 只股票、存在幸存者偏差，README 明确说不作策略结论。"
        )
    best = cand.get("best_in_sample")
    if best:
        lines.append(
            f"最新候选 {cand.get('name')}（{best['key']}）：样本内年化 {best['annual_return']:.2f}%、"
            f"回撤 {best['max_drawdown']:.2f}%、夏普 {best['sharpe']}；"
            "这是和 ML 链路同一 120 股研究口径，不和 B1 直接比。"
        )
    oos = cand.get("best_oos")
    if oos:
        lines.append(
            f"同一候选样本外 2026（{oos['key']}）：年化 {oos['annual_return']:.2f}%、"
            f"回撤 {oos['max_drawdown']:.2f}%、夏普 {oos['sharpe']}，"
            f"{'通过' if (oos['annual_return'] or 0) > 0 else '没有通过'}。"
        )
    lines.append(
        f"Qwen 自训练 {tune['rounds']} 轮，晋升 {tune['promoted']} 轮；"
        f"最高综合分 {tune['max_score'] if tune['max_score'] is not None else '—'}、"
        f"基准 {tune['baseline_score'] if tune['baseline_score'] is not None else '—'}，"
        f"要达到基准 +{tune['gate']:.2f} 才晋升。"
    )
    if tune["identical_to_baseline"]:
        lines.append(
            f"其中 {tune['identical_to_baseline']} 轮综合分与基准完全相同，分数没有区分度，"
            "这些轮次不能视为有效调优。"
        )
    lines.append(
        f"侧链累计挂载 {side['overlay_count']} 个因子，第 {side['loop_round']} 轮仍在跑；"
        "这些是样本内回测，不能当成实盘收益。"
    )

    baseline_negative = bool(
        folds and all((f.get("annual_return") or 0) < 0 for f in folds if f.get("annual_return") is not None)
    )
    headline = (
        "模型调优 0 晋升；原策略 B1 三折全为负，"
        f"候选因子样本内 {best['annual_return']:.2f}%、2026 样本外 {oos['annual_return']:.2f}%，"
        "还没有形成可上线的正贡献。"
    ) if (best and oos) else "模型调优还没有把原策略推过晋升线。"
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline": base,
        "ml_reference": ml,
        "candidate": cand,
        "tuning": tune,
        "sidechain": side,
        "verdict": {
            "tuning_improved": tune["promoted"] > 0,
            "baseline_negative": baseline_negative,
            "candidate_in_sample_positive": bool(best and (best.get("annual_return") or -999) > 0),
            "candidate_oos_positive": bool(oos and (oos.get("annual_return") or -999) > 0),
            "headline": headline,
            "lines": lines,
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
