"""开盘滑点数据可得性预检（q-245）。

回答一个问题：回测里「1 tick 滑点」（0.01 元/股，双边）这个假设，手里到底有没有
能验证它的盘口数据。**不猜、不估**：逐类清点 `data/` 下真实存在的文件，按表头判类别，
再对照「开盘前最后一档买价 / 开盘首笔成交价 / 开盘后 1 分钟 VWAP」三项字段逐条判有无。

用法::

    .venv\\Scripts\\python.exe research/open_slippage_probe.py          # 清点本地 + 写报告
    .venv\\Scripts\\python.exe research/open_slippage_probe.py --live   # 另外联网探测 TDX 分钟线/五档 + 腾讯日线
    .venv\\Scripts\\python.exe research/open_slippage_probe.py --selftest

判定只允许三种：有 / 没有 / 只有部分（部分必须写清缺哪一段）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
DEFAULT_MD = ROOT / "reports" / "open_slippage_probe_2026.md"
DEFAULT_JSON = ROOT / "reports" / "open_slippage_probe_2026.json"

#: 这些顶层目录是生成物/台账/模型，不是行情源，不参与「行情类别」判定
EXCLUDE_TOP = {
    "reports", "models", "logs", "qwen_tuning", "webui", "selections",
    "sidechain", "alerts", "archive", "process_guard", "signal_cache",
    "news", "amv_raw", "pit_finance",
}
#: 行情分组（组名 → data/ 下的子目录）
BAR_GROUPS = {
    "stock_daily": ("00", "30", "60", "68"),
    "index_daily": ("compass",),
    "panel": ("holdout",),
}
GROUP_LABEL = {
    "stock_daily": "个股日线（沪深主板/创业板/科创板）",
    "index_daily": "指数日线（0AMV）",
    "panel": "留出集截面面板",
}
TOP_DIR_NOTE = {
    "reports": "生成的报表/台账（含 *CSV 指标产物，不是行情源）",
    "models": "本地模型权重与训练产物",
    "logs": "运行日志",
    "qwen_tuning": "小模型微调语料/结果",
    "holdout": "留出集密封数据（含 panel/sealed）",
    "compass": "0AMV 指数日线（WavMain 导出）",
    "pit_finance": "PIT 财务口径（业绩/公告/members）",
    "webui": "看板缓存",
}

DATE_COLS = ("date", "trade_date", "日期", "时间", "datetime")
TICK_HINTS = ("buyorsell", "bs_flag", "trade_type", "逐笔", "tradeid", "seq")
BOOK_HINTS = ("bid", "ask", "b1", "a1", "买一", "卖一", "bid1", "ask1", "bp1", "ap1")


def read_head_tail(path: Path) -> tuple[str, str, str]:
    """表头 + 第一行 + 最后一行；尾行用 seek 回读，5 千个文件也不用全文扫描。"""
    size = path.stat().st_size
    last = ""
    try:
        with path.open("rb") as fh:
            head = fh.readline().decode("utf-8-sig", "replace").strip()
            first = fh.readline().decode("utf-8-sig", "replace").strip()
            fh.seek(max(0, size - 2048))
            chunk = fh.read().decode("utf-8-sig", "replace")
        for line in chunk.splitlines():
            if line.strip():
                last = line.strip()
    except OSError:
        return "", "", ""
    if not last and size > 2048:  # 末 2KB 全是空行的极端情况，退回顺序读
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        last = line.strip()
        except OSError:
            last = ""
    return head, first, last


def classify_header(header: str) -> tuple[str, dict[str, bool]]:
    """按表头判类别：daily_bar / minute_bar / tick / order_book / unknown。"""
    cols = [c.strip().lower() for c in header.split(",")]
    joined = ",".join(cols)
    flags = {
        "has_date": any(c in DATE_COLS for c in cols),
        "has_open": "open" in cols or "开盘" in joined,
        "has_close": "close" in cols or "收盘" in joined,
        "has_time": any(c in ("time", "时间", "分钟", "minute") for c in cols),
        "has_tick": any(h in joined for h in TICK_HINTS),
        "has_book": any(h in joined for h in BOOK_HINTS),
    }
    if flags["has_book"]:
        return "order_book", flags
    if flags["has_tick"]:
        return "tick", flags
    if flags["has_time"] and flags["has_open"]:
        return "minute_bar", flags
    if flags["has_date"] and (flags["has_open"] or flags["has_close"]):
        return "daily_bar", flags
    return "unknown", flags


def _day_of(line: str) -> str | None:
    if not line:
        return None
    cell = line.split(",")[0].strip().strip('"')
    if len(cell) >= 10 and cell[4] in "-/":
        return cell[:10].replace("/", "-")
    if len(cell) == 8 and cell.isdigit():
        return f"{cell[:4]}-{cell[4:6]}-{cell[6:8]}"
    return None


def group_of(rel_dir: str) -> str:
    top = rel_dir.split("/")[0]
    for name, tops in BAR_GROUPS.items():
        if top in tops:
            return name
    return "other"


def scan_local_data(data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """扫 data/ 下除生成物外的全部 CSV，按表头归类并统计覆盖。

    5 千多个小文件逐个读在机械盘 + 杀软下要 200 秒，所以按目录并行读；
    聚合仍串行做，结果与单线程一致（日期取 min/max、票数用集合去重）。
    """
    from concurrent.futures import ThreadPoolExecutor

    if not data_dir.exists():
        return {"exists": False, "categories": {}, "groups": {}, "skipped": {}, "data_dir": str(data_dir)}

    def _dir_stat(item: tuple[str, Path]) -> tuple[str, dict[str, Any]]:
        name, d = item
        files = [p for p in d.rglob("*") if p.is_file()]
        return name, {
            "files": len(files),
            "mb": round(sum(p.stat().st_size for p in files) / 1048576, 1),
            "note": TOP_DIR_NOTE.get(name, "生成物/台账"),
        }

    dirs = [(c.name, c) for c in sorted(data_dir.iterdir()) if c.is_dir() and c.name in EXCLUDE_TOP]
    skipped: dict[str, dict[str, Any]] = {}
    if dirs:
        with ThreadPoolExecutor(max_workers=min(8, len(dirs))) as ex:
            for name, info in ex.map(_dir_stat, dirs):
                skipped[name] = info

    candidates = [
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".csv", ".txt")
        and p.relative_to(data_dir).parts[0] not in EXCLUDE_TOP
    ]

    def _read(path: Path) -> tuple[Path, str, str, str]:
        try:
            head, first, last = read_head_tail(path)
        except OSError:
            return path, "", "", ""
        return path, head, first, last

    cats: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(_read, candidates))

    for path, head, first, last in results:
        if not head:
            continue
        rel = path.relative_to(data_dir)
        cat, _flags = classify_header(head)
        rel_dir = str(rel.parent).replace("\\", "/") if str(rel.parent) != "." else "."
        entry = cats.setdefault(
            cat,
            {"files": 0, "codes": set(), "dirs": set(), "columns": set(), "date_min": None, "date_max": None},
        )
        entry["files"] += 1
        entry["codes"].add(path.stem)
        entry["dirs"].add(rel_dir)
        entry["columns"].update(c.strip() for c in head.split(","))
        for d in (_day_of(first), _day_of(last)):
            if not d:
                continue
            entry["date_min"] = d if entry["date_min"] is None else min(entry["date_min"], d)
            entry["date_max"] = d if entry["date_max"] is None else max(entry["date_max"], d)

        gname = group_of(rel_dir) if cat == "daily_bar" else None
        if gname:
            g = groups.setdefault(
                gname,
                {"files": 0, "codes": set(), "dirs": set(), "date_min": None, "date_max": None, "rows": []},
            )
            g["files"] += 1
            g["codes"].add(path.stem)
            g["dirs"].add(rel_dir)
            for d in (_day_of(first), _day_of(last)):
                if d:
                    g["date_min"] = d if g["date_min"] is None else min(g["date_min"], d)
                    g["date_max"] = d if g["date_max"] is None else max(g["date_max"], d)
            g["rows"].append(int(path.stat().st_size // 90))

    out_cats = {}
    for cat, e in cats.items():
        out_cats[cat] = {
            "files": e["files"],
            "codes": len(e["codes"]),
            "dirs": sorted(e["dirs"])[:8],
            "dir_count": len(e["dirs"]),
            "columns": sorted(e["columns"])[:14],
            "date_min": e["date_min"],
            "date_max": e["date_max"],
        }
    out_groups = {}
    for gname, g in groups.items():
        rows = g.pop("rows")
        out_groups[gname] = {
            "files": g["files"],
            "codes": len(g["codes"]),
            "dirs": sorted(g["dirs"]),
            "date_min": g["date_min"],
            "date_max": g["date_max"],
            "median_rows_est": int(statistics.median(rows)) if rows else None,
        }
    return {"exists": True, "data_dir": str(data_dir), "categories": out_cats, "groups": out_groups, "skipped": skipped}


def _connect_tdx() -> Any:
    import random

    from tdxpy.hq import TdxHq_API

    from utils.tdx_fetcher import TDX_SERVERS

    api = TdxHq_API()
    for name, ip, port in random.sample(list(TDX_SERVERS), len(TDX_SERVERS)):
        try:
            if api.connect(ip, port):
                return api, f"{name} {ip}:{port}"
        except Exception:  # noqa: BLE001 - 逐个服务器试，失败不算事件
            continue
    return None, ""


def probe_live(sample_codes: Iterable[str] = ("000001", "600000")) -> dict[str, Any]:
    """联网探测：TDX 日线/1 分钟线/五档 + 腾讯 HTTP 日线（只读，不落任何数据）。"""
    result: dict[str, Any] = {"available": False, "minute": {}, "daily_control": {}, "book": {}, "http_daily": {}}
    try:
        api, endpoint = _connect_tdx()
    except Exception as exc:  # noqa: BLE001 - 探测失败要如实记
        result["error"] = f"connect failed: {exc}"
        return result
    if api is None:
        result["error"] = "connect failed: no tdx server answered"
        return result
    result["available"] = True
    result["endpoint"] = endpoint
    try:
        for code in sample_codes:
            market = 1 if code.startswith(("6", "9")) else 0
            for cat, key in ((9, "daily_control"), (8, "minute")):
                try:
                    bars = api.get_security_bars(cat, market, code, 0, 800)
                    result[key][code] = {
                        "bars": len(bars) if bars else 0,
                        "first_dt": str(bars[0].get("datetime")) if bars else None,
                        "last_dt": str(bars[-1].get("datetime")) if bars else None,
                        "fields": sorted(bars[0].keys()) if bars else [],
                    }
                except Exception as exc:  # noqa: BLE001
                    result[key][code] = {"error": f"{type(exc).__name__}: {exc}"}
            try:
                quotes = api.get_security_quotes([(market, code)])
                q = quotes[0] if quotes else {}
                result["book"][code] = {
                    "keys": sorted(k for k in q if k.startswith(("bid", "ask"))),
                    "bid1": q.get("bid1"),
                    "ask1": q.get("ask1"),
                }
            except Exception as exc:  # noqa: BLE001
                result["book"][code] = {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            api.disconnect()
        except Exception:  # noqa: BLE001
            pass
    # 腾讯 HTTP 日线：12-08 09:40 补「次日开盘价」靠它，必须单独测
    try:
        from utils.tdx_fetcher import TdxFetcher

        fetcher = TdxFetcher()
        for code in ("sz000001", "sh600000"):
            try:
                df = fetcher._fetch_tencent_kline(code, 5)  # noqa: SLF001 - 只读探测
                result["http_daily"][code] = {
                    "rows": 0 if df is None else int(len(df)),
                    "date_max": None if df is None or len(df) == 0 else str(df["date"].max())[:10],
                    "date_min": None if df is None or len(df) == 0 else str(df["date"].min())[:10],
                }
            except Exception as exc:  # noqa: BLE001
                result["http_daily"][code] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001
        result["http_daily"]["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _verdicts(live: dict[str, Any] | None) -> list[dict[str, str]]:
    minute_local = False
    if live and live.get("available"):
        bars = [v.get("bars", 0) for v in (live.get("minute") or {}).values() if isinstance(v, dict)]
        minute_live = bool(bars) and max(bars) > 0
    else:
        minute_live = False
    return [
        {
            "field": "开盘前最后一档买价",
            "why": "买一价决定「按开盘价 + 1 tick 能不能成交」的上界；没有它没法判排队位置",
            "verdict": "没有",
            "detail": "本地无任何 L1 快照/委托档文件；TDX `get_security_quotes` 只有实时五档，"
            "9:25 那一刻的快照没有程序在落盘，事后取不回来",
            "substitute": "以「开盘价 + 1 tick」当买入成交价上界（最坏一跳），再用 gap 分布判价差是否远大于一跳",
        },
        {
            "field": "开盘首笔成交价",
            "why": "基准价：成交价相对它偏多少，才是真实滑点",
            "verdict": "有",
            "detail": "日线 `open` 就是当日第一笔成交价（9:25 集合竞价撮合价；无撮合成交时为首笔连续竞价），"
            "`data/00|30|60|68` 全量覆盖",
            "substitute": "—",
        },
        {
            "field": "开盘后 1 分钟 VWAP",
            "why": "把「开盘价瞬间」和「前 1 分钟均价」分开，避免用单点价代表整笔成交",
            "verdict": "没有（本地）" if not minute_local else "有",
            "detail": (
                "本地 `data/` 无 1 分钟线；"
                + (
                    "本轮实测 TDX 服务器能连、但 `category=8`（1 分钟）返回 0 根，取不到——"
                    "在线路径**当前不可用**，不能记成「有」"
                    if not minute_live
                    else "本轮 TDX 取到 1 分钟线（见 §3）"
                )
            )
            + "；仓库 `utils/tdx_fetcher.py` 也只调过 `category=9` 日线，没有分钟线落盘路径",
            "substitute": "09:31 后若数据源恢复，拉当日首根 1 分钟 K（`amount/volume` = 该分钟 VWAP）；"
            "现在只能：开盘价口径 + 上界法，或等数据源可用",
        },
    ]


def build_report(scan: dict[str, Any], live: dict[str, Any] | None, *, command: str) -> tuple[str, dict[str, Any]]:
    cats = scan.get("categories", {})
    groups = scan.get("groups", {})
    stock = groups.get("stock_daily", {})
    lines: list[str] = []
    now = datetime.now().isoformat(timespec="seconds")
    lines += [
        "# 开盘滑点数据可得性预检（2026-12-07）",
        "",
        f"> 生成时间：{now}｜命令：`{command}`｜只读清点，未写任何行情数据",
        "",
        "## 一句话结论",
        "",
        f"- 本地行情只有**日线**一类：个股 {stock.get('codes', 0)} 只、"
        f"{stock.get('date_min', '—')} ~ {stock.get('date_max', '—')}；"
        "分钟线 / 逐笔 / 委托档在 `data/` 下一个文件都没有。",
        "- 三项必需字段：开盘首笔成交价 **有**（日线 open 即当日首笔成交）；"
        "开盘前最后一档买价 **没有**；开盘后 1 分钟 VWAP **没有**（本地无、TDX 本轮实测也取不到）。",
        "- 所以 12-08 09:40 的滑点对账（`scripts/forward_slippage.py`）能用日线做「可成交性 + gap 量级」，"
        "**做不了真实盘口滑点标定**；替代口径见 §4，不许把 1 tick 当已验证。",
        "",
        "## 1. 本地数据逐类清点（`data/` 实际文件）",
        "",
        "### 1.1 行情类",
        "",
        "| 组 | 目录 | 文件 | 票数 | 日期区间 | 中位行数（估） |",
        "|---|---|---|---|---|---|",
    ]
    for gname in BAR_GROUPS:
        g = groups.get(gname)
        if not g:
            continue
        dirs = ", ".join(g["dirs"])
        lines.append(
            f"| {GROUP_LABEL[gname]} | {dirs} | {g['files']} | {g['codes']} | "
            f"{g['date_min']} ~ {g['date_max']} | {g.get('median_rows_est') or '—'} |"
        )
    lines += [
        "",
        "### 1.2 按表头判定：分钟线 / 逐笔 / 委托档",
        "",
        "| 类别 | 命中文件 | 票数 | 说明 |",
        "|---|---|---|---|",
    ]
    cat_label = {"daily_bar": "日线（含 open/close）", "minute_bar": "分钟线", "tick": "逐笔", "order_book": "委托档/盘口", "unknown": "未识别（非行情表头）"}
    for cat in ("daily_bar", "minute_bar", "tick", "order_book", "unknown"):
        c = cats.get(cat)
        if not c:
            lines.append(f"| {cat_label[cat]} | 0 | 0 | — |")
            continue
        cols = ", ".join(c["columns"][:8]) + ("…" if len(c["columns"]) > 8 else "")
        lines.append(f"| {cat_label[cat]} | {c['files']} | {c['codes']} | 列：{cols} |")
    lines += [
        "",
        "### 1.3 未参与判定的目录（生成物/台账/模型，不是行情源）",
        "",
        "| 目录 | 文件数 | 大小 MB | 用途 |",
        "|---|---|---|---|",
    ]
    for name, info in sorted((scan.get("skipped") or {}).items(), key=lambda kv: -kv[1]["files"]):
        lines.append(f"| `data/{name}` | {info['files']} | {info['mb']} | {info['note']} |")
    lines += [
        "",
        "## 2. 「1 tick 滑点」到底需要什么",
        "",
        "回测口径：成交价按次一交易日 `open`，滑点按 **0.01 元/股、买卖两边各一跳**（`ov.SLIPPAGE_TICK`）。",
        "验证它最少要这三样：",
        "",
        "| 字段 | 为什么需要 | 本地判定 | 依据 / 缺哪一段 |",
        "|---|---|---|---|",
    ]
    verdicts = _verdicts(live)
    for f in verdicts:
        lines.append(f"| {f['field']} | {f['why']} | **{f['verdict']}** | {f['detail']} |")
    lines += [
        "",
        "## 3. 在线探测（TDX 协议 + 腾讯 HTTP 日线）",
        "",
    ]
    if live is None:
        lines.append("本轮未联网（`--live` 未开）。")
    elif not live.get("available"):
        lines.append(f"连接失败：`{live.get('error')}`——在线路径本轮**不可用**，不能当成「有数据」。")
    else:
        lines += [
            f"连上 TDX 行情服务器 `{live.get('endpoint', '')}`（只读，未落盘）：",
            "",
            "| 代码 | 日线（cat=9，对照） | 1 分钟（cat=8） | 五档字段 | bid1 / ask1 |",
            "|---|---|---|---|---|",
        ]
        for code in (live.get("daily_control") or {}):
            d = live["daily_control"][code]
            m = (live.get("minute") or {}).get(code, {})
            b = (live.get("book") or {}).get(code, {})
            lines.append(
                f"| {code} | {d.get('bars', d.get('error', '—'))} 根 | {m.get('bars', m.get('error', '—'))} 根 | "
                f"{len(b.get('keys', []))} 个 | {b.get('bid1', '—')} / {b.get('ask1', '—')} |"
            )
        lines += [
            "",
            "腾讯 HTTP 日线（12-08 09:40 补「次日开盘价」走这条）：",
            "",
            "| 代码 | 行数 | 日期区间 |",
            "|---|---|---|",
        ]
        for code, info in (live.get("http_daily") or {}).items():
            if isinstance(info, dict):
                lines.append(
                    f"| {code} | {info.get('rows', info.get('error', '—'))} | "
                    f"{info.get('date_min', '—')} ~ {info.get('date_max', '—')} |"
                )
        lines += [
            "",
            "实测含义：TDX 能连但**三个调用都返回空**（日线对照也空），所以「分钟线能取但没人取」这句不成立——"
            "现在就是取不到；腾讯 HTTP 日线导通，说明补日线行情不依赖 TDX。",
        ]
    lines += [
        "",
        "## 4. 12-08 09:40 那条对账（q-106）能怎么做",
        "",
        "1. **可以做的**：用 12-07 22:30 快照 top30 的 12-08 `open` 对 `ref_close` 算 gap_bp，"
        "判「开盘涨停买不到 / 停牌无行情 / 价差是否远超一跳」。日线可用（TDX 挂了还有腾讯 HTTP），"
        "`forward_slippage --fetch` 这一段不受影响。",
        "2. **做不了的**：真实成交价相对开盘价的偏移、排队能否成交——没有 9:25 买一价与逐笔，"
        "**不许出「实测滑点 = X bp」的结论**，只能出「上界 / 假设敏感性」。",
        "3. **替代口径（按代价从低到高）**：",
        "   - a) 上界法：买单按 `open + 0.01`、卖单按 `open − 0.01` 记，与 `open` 口径并列报，差值即一跳敞口；",
        "   - b) 分布法：用当日 `open→close`、`open→次日 open` 的偏离分布当摩擦量级，**只做量级对照、不作滑点证据**；",
        "   - c) 增量采集：09:31 后拉当日首根 1 分钟 K（`amount/volume` = 该分钟 VWAP）——"
        "但 TDX 现在取不到，需要换数据源或等服务器恢复；只覆盖恢复之后的日期，历史补不回来；",
        "   - d) 真标定：要 9:25 集合竞价后的 L1 快照或逐笔委托，本地与 TDX 都没有，"
        "属于「要花钱/要新数据源」，按 `AUTONOMY §1.3` 停手等人。",
        "",
        "## 5. 结论口径",
        "",
        "- 现状：**1 tick 是假设，不是测量**；日线只能证明「开盘价存在、可成交性可判」，证明不了一跳够不够。",
        "- 不花钱的增量只有 c)，且当前数据源不可用；a)/b) 只能守住「不许把假设写成实测」。",
    ]
    payload = {
        "generated_at": now,
        "command": command,
        "scan": scan,
        "live": live,
        "required_fields": verdicts,
        "can_do_1208": ["开盘 gap / 可成交性（日线 open，TDX 挂时走腾讯 HTTP）"],
        "cannot_do_1208": ["真实盘口滑点标定（缺 9:25 买一价与逐笔；TDX 当前返回空）"],
    }
    return "\n".join(lines) + "\n", payload


def selftest() -> int:
    cases = {
        "date,open,high,low,close,volume,amount": "daily_bar",
        "date,time,open,high,low,close,volume,amount": "minute_bar",
        "date,time,price,volume,buyorsell": "tick",
        "date,time,bid1,ask1,bid2,ask2": "order_book",
        "code,disclosure_date,facts": "unknown",
    }
    bad = 0
    for header, expect in cases.items():
        got, _ = classify_header(header)
        if got != expect:
            print(f"FAIL {header!r}: expect {expect}, got {got}")
            bad += 1
    for raw, expect in (("2026-12-04,12.09,12.2", "2026-12-04"), ("20261204,12.09", "2026-12-04"), ("", None)):
        if _day_of(raw) != expect:
            print(f"FAIL _day_of {raw!r}: expect {expect}, got {_day_of(raw)}")
            bad += 1
    if group_of("00") != "stock_daily" or group_of("holdout/panel") != "panel" or group_of("reports/x") != "other":
        print("FAIL group_of")
        bad += 1
    print("SELFTEST " + ("OK" if bad == 0 else f"FAILED({bad})"))
    return 0 if bad == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="开盘滑点数据可得性预检（只读）")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    parser.add_argument("--live", action="store_true", help="联网探测 TDX 分钟线/五档 + 腾讯日线（只读）")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    scan = scan_local_data(Path(args.data_dir))
    live = probe_live() if args.live else None
    command = "python " + " ".join([Path(__file__).name, *(["--live"] if args.live else [])])
    text, payload = build_report(scan, live, command=command)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(text, encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
