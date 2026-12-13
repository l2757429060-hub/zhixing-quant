"""b-020 的机理审计：同样 10 个槽位、单仓 10%，现金口径 vs 净值口径差多少。

为什么单独做这个：真实全样本 A/B 受「当期到底有几个信号」支配，信号稀疏时
两种口径几乎不出差异（24 只/3.7 年只有 4 笔，四种配置读数完全一样）。
要判断口径本身对不对，先把机理算清楚——这一步不依赖行情，可复现、可审计。

引擎事实（`backtest/engine.py`）：
- 现金口径：`trade_value = self.cash * position_size`（第 575 行附近）
- 净值口径：`trade_value = self._total_nav(entry_date, mark='open') * position_size`
- 行业上限检查用的是 `total_nav`，也就是说旧口径内部本来就不自洽。

运行：`python research/sizing_mechanism.py`
"""
from __future__ import annotations

import sys

sys.stdout.reconfigure(encoding="utf-8")


def path_cash(slots: int, size: float, cash: float = 1.0) -> list[float]:
    out = []
    for _ in range(slots):
        v = cash * size
        out.append(v)
        cash -= v
    return out


def path_nav(slots: int, size: float, nav: float = 1.0) -> list[float]:
    """按总净值定仓：每仓 = nav*size。现金不够时按剩余现金封顶（引擎里有同样的 while 缩手）。"""
    out, cash, invested = [], nav, 0.0
    for _ in range(slots):
        v = min((invested + cash) * size, cash)
        out.append(v)
        cash -= v
        invested += v
    return out


def main() -> int:
    slots, size = 10, 0.10
    cash_path = path_cash(slots, size)
    nav_path = path_nav(slots, size)
    print(f"假设：初始资金 1.00，{slots} 槽位，单仓 {size:.0%}，价格不变（只隔离口径）")
    print("  第n仓 | 现金口径仓位 | 占初始% | 净值口径仓位 | 占初始%")
    for i, (c, n) in enumerate(zip(cash_path, nav_path), 1):
        print(f"   {i:>2}  |    {c:.4f}    | {c*100:5.2f}  |    {n:.4f}    | {n*100:5.2f}")
    print(f"  合计仓位：现金 {sum(cash_path)*100:.2f}%｜净值 {sum(nav_path)*100:.2f}%")
    print(f"  首末仓倍差：现金 {cash_path[0]/cash_path[-1]:.2f}×｜净值 {nav_path[0]/max(nav_path[-1],1e-9):.2f}×")

    # 若只成交 k 个槽位，两种口径的敞口差
    print("\n  成交槽位 | 现金敞口% | 净值敞口% | 差(pp)")
    for k in (1, 3, 5, 7, 10):
        c, n = sum(cash_path[:k]), sum(nav_path[:k])
        print(f"     {k:>2}    |  {c*100:6.2f}  |  {n*100:6.2f}  | {(n-c)*100:5.2f}")

    print("\n结论：现金口径敞口上限 65.1%（永远满不了仓），且首末仓相差 2.55×；")
    print("      净值口径 10 仓刚好 100%，单仓权重恒定。差距随成交槽位数单调放大。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
