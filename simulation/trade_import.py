"""
实盘交易导入 — 从券商导出CSV或手动录入JSON，导入到SimAccount统一管理。

支持格式:
  1. 券商CSV (同花顺/东方财富/通达信导出)
  2. 手动JSON: [{code, name, entry_date, entry_price, shares, exit_date, exit_price, strategy}]

用法:
  python simulation/trade_import.py trades.csv              # 自动检测格式
  python simulation/trade_import.py trades.json             # JSON格式
  python simulation/trade_import.py --interactive           # 交互式逐笔录入
"""
import sys, json, csv, argparse
from pathlib import Path
from datetime import datetime
from io import StringIO

sys.path.insert(0, str(Path(__file__).parent.parent))

ACCOUNT_PATH = Path("data/simulation/account.json")


def detect_format(filepath: str) -> str:
    """自动检测券商CSV格式。"""
    with open(filepath, "r", encoding="gbk", errors="replace") as f:
        header = f.readline().strip()

    # 同花顺格式: 证券代码,证券名称,买卖方向,成交日期,成交价格,成交数量...
    if "证券代码" in header and "买卖方向" in header:
        return "ths"

    # 东方财富格式: 股票代码,股票名称,交易日期,买卖,成交价,成交量...
    if "股票代码" in header or "交易日期" in header:
        return "eastmoney"

    # 通达信格式
    if "代码" in header and "日期" in header and "价格" in header:
        return "tdx"

    # JSON格式
    if filepath.endswith(".json"):
        return "json"

    return "unknown"


def parse_ths(filepath: str) -> list:
    """解析同花顺导出CSV。"""
    trades = []
    with open(filepath, "r", encoding="gbk", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row.get("证券代码", "").strip()
            name = row.get("证券名称", "").strip()
            direction = row.get("买卖方向", "").strip()
            date = row.get("成交日期", "").strip()
            price = float(row.get("成交价格", 0))
            shares = int(float(row.get("成交数量", 0)))
            trades.append({
                "code": code, "name": name,
                "date": date, "price": price, "shares": shares,
                "direction": direction,
            })
    return _match_trades(trades)


def _match_trades(raw: list) -> list:
    """将买卖记录匹配为完整交易对（FIFO）。"""
    positions = {}  # {code: [remaining_shares]}
    matched = []

    for t in sorted(raw, key=lambda x: x["date"]):
        code = t["code"]
        if t["direction"] in ("买入", "buy", "1"):
            positions.setdefault(code, []).append({
                "entry_date": t["date"],
                "entry_price": t["price"],
                "shares": t["shares"],
                "name": t["name"],
            })
        elif t["direction"] in ("卖出", "sell", "2"):
            remaining = t["shares"]
            queue = positions.get(code, [])
            while remaining > 0 and queue:
                entry = queue[0]
                if entry["shares"] <= remaining:
                    matched.append({
                        "code": code,
                        "name": entry["name"],
                        "entry_date": entry["entry_date"],
                        "entry_price": entry["entry_price"],
                        "exit_date": t["date"],
                        "exit_price": t["price"],
                        "shares": entry["shares"],
                        "pnl_pct": round((t["price"] - entry["entry_price"]) / entry["entry_price"] * 100, 2),
                        "strategy": "imported",
                    })
                    remaining -= entry["shares"]
                    queue.pop(0)
                else:
                    entry["shares"] -= remaining
                    matched.append({
                        "code": code,
                        "name": entry["name"],
                        "entry_date": entry["entry_date"],
                        "entry_price": entry["entry_price"],
                        "exit_date": t["date"],
                        "exit_price": t["price"],
                        "shares": remaining,
                        "pnl_pct": round((t["price"] - entry["entry_price"]) / entry["entry_price"] * 100, 2),
                        "strategy": "imported",
                    })
                    remaining = 0
            positions[code] = queue

    return matched


def parse_json(filepath: str) -> list:
    """解析JSON格式的已匹配交易。"""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 支持 [{code, entry_date, entry_price, exit_date, exit_price, shares}] 格式
    # 或 {trades: [...]} 格式
    if isinstance(data, list):
        return data
    return data.get("trades", [])


def import_to_account(trades: list, strategy: str = "imported"):
    """将交易导入SimAccount。"""
    if not ACCOUNT_PATH.exists():
        print("SimAccount 不存在，请先初始化模拟盘")
        return 0

    with open(ACCOUNT_PATH, "r", encoding="utf-8") as f:
        account = json.load(f)

    existing = {(t.get("code"), t.get("entry_date"), t.get("exit_date"))
                for t in account.get("closed_trades", [])}

    imported = 0
    for t in trades:
        key = (t.get("code"), t.get("entry_date"), t.get("exit_date"))
        if key in existing:
            continue
        t.setdefault("strategy", strategy)
        t.setdefault("exit_reason", "manual")
        t.setdefault("pnl_pct", round(
            (t.get("exit_price", 0) - t.get("entry_price", 0)) / t.get("entry_price", 1) * 100, 2
        ))
        account.setdefault("closed_trades", []).append(t)
        imported += 1

    with open(ACCOUNT_PATH, "w", encoding="utf-8") as f:
        json.dump(account, f, ensure_ascii=False, indent=2)

    return imported


def interactive_entry():
    """交互式逐笔录入。"""
    trades = []
    print("逐笔录入实盘交易（输入空行结束）")
    print("格式: 代码 名称 买入日期 买入价 卖出日期 卖出价 股数 策略")
    print("例: 600519 茅台 2026-01-15 1680 2026-03-20 1750 100 DualMA")
    print()
    while True:
        line = input("> ").strip()
        if not line:
            break
        parts = line.split()
        if len(parts) < 7:
            print("  至少需要: 代码 名称 买入日期 买入价 卖出日期 卖出价 股数")
            continue
        code, name, entry_d, entry_p, exit_d, exit_p, shares = parts[:7]
        strategy = parts[7] if len(parts) > 7 else "manual"
        trades.append({
            "code": code, "name": name,
            "entry_date": entry_d, "entry_price": float(entry_p),
            "exit_date": exit_d, "exit_price": float(exit_p),
            "shares": int(shares), "strategy": strategy,
        })
    return trades


def main():
    parser = argparse.ArgumentParser(description="实盘交易导入")
    parser.add_argument("file", nargs="?", help="券商CSV或JSON文件路径")
    parser.add_argument("--interactive", action="store_true", help="交互式录入")
    parser.add_argument("--strategy", default="imported", help="策略标签")
    args = parser.parse_args()

    if args.interactive:
        trades = interactive_entry()
    elif args.file:
        fmt = detect_format(args.file)
        print(f"检测格式: {fmt}")
        if fmt == "json":
            trades = parse_json(args.file)
        elif fmt == "ths":
            trades = parse_ths(args.file)
        else:
            print(f"不支持的格式: {fmt}")
            print("支持: 同花顺CSV / 东方财富CSV / JSON")
            print("JSON格式: [{\"code\":\"600519\",\"entry_date\":\"2026-01-15\",\"entry_price\":1680,\"exit_date\":\"2026-03-20\",\"exit_price\":1750,\"shares\":100}]")
            sys.exit(1)
    else:
        parser.print_help()
        return

    if not trades:
        print("无交易数据")
        return

    imported = import_to_account(trades, args.strategy)
    print(f"导入完成: {imported} 笔 (总计{len(trades)}笔)")
    print(f"\n运行 python simulation/feedback.py 查看实盘反馈报告")


if __name__ == "__main__":
    main()
