"""独立适配层：把侧链 overlay 选股接进主系统，但不改 strategy/ 下任何文件。

三层职责：
    1. 计算：复用 sidechain.select，产出当日候选（只读 overlay.json 里的晋升因子）；
    2. 适配：转成主选股 results 的结构 {策略名: [{'code','name','signals':[...]}]}；
    3. 合并：merge_results() 可把侧链结果并进主流程结果，可选写盘。

命令行：
    python -m sidechain.adapter --top-n 20 --stocks 300
    python -m sidechain.adapter --merge-json data/output/main_results.json --out ...
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sidechain.registry import PROJECT_ROOT, SC_ROOT

ADAPTER_DIR = SC_ROOT / "adapter"
STRATEGY_KEY = "sidechain_overlay"

# 信号可复用的窗口：当天生成过就直接读，避免每次重跑 300 只 × 3 因子
REUSE_HOURS = 12


def _latest_signal_file() -> Path | None:
    folder = SC_ROOT / "signals"
    if not folder.exists():
        return None
    files = sorted(folder.glob("signals_*.json"))
    return files[-1] if files else None


def _signal_is_fresh(path: Path) -> bool:
    age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
    return age <= timedelta(hours=REUSE_HOURS)


def load_recent_signals() -> dict[str, Any] | None:
    path = _latest_signal_file()
    if not path or not _signal_is_fresh(path):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    data["path"] = str(path)
    data["reused"] = True
    return data


def selector_results(payload: dict[str, Any], key: str = STRATEGY_KEY) -> dict[str, Any]:
    """把侧链候选转成主系统 results 的结构。"""
    rows = []
    factors = payload.get("factors") or []
    fnames = [f.get("name") for f in factors]
    for item in payload.get("candidates") or []:
        rows.append({
            "code": item.get("code"),
            "name": item.get("name"),
            "signals": [{
                "category": "factor_overlay",
                "strategy": key,
                "score": item.get("score"),
                "rank": item.get("rank"),
                "factors": fnames,
                "as_of": payload.get("as_of"),
                "source": "sidechain_overlay",
            }],
        })
    return {key: rows}


def factor_stats(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """每个晋升因子的历史逐笔概率（样本量、胜率、盈亏比、期望）。"""
    from sidechain.registry import Registry

    reg = Registry()
    ids = {f.get("id") for f in payload.get("factors") or []}
    out = []
    for item in reg.promoted():
        if item.get("id") not in ids:
            continue
        bt = (item.get("metrics") or {})
        out.append({
            "id": item.get("id"),
            "name": item.get("name"),
            "score": bt.get("score"),
            "trades": bt.get("trades"),
            "win_rate": bt.get("win_rate"),
            "annual_return": bt.get("annual_return"),
            "max_drawdown": bt.get("max_drawdown"),
        })
    return out


def merge_results(base: dict[str, Any], side: dict[str, Any], *,
                  key: str = STRATEGY_KEY, dedupe: bool = True) -> dict[str, Any]:
    """把侧链 results 并进主流程结果；返回新 dict，不修改入参。"""
    out = {k: (v if isinstance(v, list) else []) for k, v in (base or {}).items()}
    extra = side.get(key) or []
    if not dedupe:
        out.setdefault(key, []).extend(extra)
        return out
    seen = {str(row.get("code")) for rows in out.values() for row in rows if isinstance(row, dict)}
    merged = []
    for row in extra:
        code = str(row.get("code"))
        if code in seen:
            # 已由原有策略选中：不重复造行，只在信号里标注“共振”
            for rows in out.values():
                for exist in rows:
                    if str(exist.get("code")) == code:
                        for sig in exist.setdefault("signals", []):
                            sig["sidechain_resonance"] = True
                        break
            continue
        merged.append(row)
        seen.add(code)
    if merged:
        out[key] = merged
    return out


def run(top_n: int = 20, stocks: int = 300, start: str | None = None,
        end: str | None = None, reuse: bool = True) -> dict[str, Any]:
    payload = load_recent_signals() if reuse else None
    if not payload:
        from sidechain import select as side_select

        payload = side_select.run(top_n=top_n, stocks=stocks, start=start, end=end)
        payload["reused"] = False

    payload["selector_results"] = selector_results(payload)
    payload["factor_stats"] = factor_stats(payload)
    payload["note"] = ("独立适配层：只读 overlay 与晋升因子；strategy/ 下原有策略实现未修改，"
                       "接入主流程时用 merge_results() 或 --merge-json。")

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(payload.get("as_of") or datetime.now().strftime("%Y-%m-%d")).replace("-", "")
    path = ADAPTER_DIR / f"picks_{stamp}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    payload["path"] = str(path)
    return payload


def load_main_results(path: str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("results"), dict):
        return data["results"]
    if isinstance(data, dict):
        return data
    raise ValueError("主流程 JSON 需是 {策略名: [...]} 或 {'results': {...}}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="侧链独立适配层：把晋升因子选股接进主系统")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--stocks", type=int, default=300)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--no-reuse", action="store_true", help="强制重算，不读当天已有信号")
    parser.add_argument("--merge-json", default=None, help="主流程 results JSON，合并后输出")
    parser.add_argument("--out", default=None, help="合并结果写盘路径")
    parser.add_argument("--print", action="store_true", help="打印候选明细")
    args = parser.parse_args(argv)

    out = run(top_n=args.top_n, stocks=args.stocks, start=args.start,
              end=args.end, reuse=not args.no_reuse)
    summary = {
        "as_of": out.get("as_of"),
        "candidates": len(out.get("candidates") or []),
        "factors": [f.get("id") for f in out.get("factors") or []],
        "reused": out.get("reused"),
        "path": out.get("path"),
    }
    if args.print:
        summary["top"] = out.get("candidates", [])[:10]
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.merge_json:
        base = load_main_results(args.merge_json)
        merged = merge_results(base, out["selector_results"])
        target = Path(args.out) if args.out else ADAPTER_DIR / f"merged_{datetime.now():%Y%m%d_%H%M}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"results": merged}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"merged -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["run", "selector_results", "merge_results", "factor_stats", "load_main_results"]
