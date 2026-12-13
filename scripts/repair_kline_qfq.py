# -*- coding: utf-8 -*-
"""
日线数据修复 — 将全部个股 CSV 统一为腾讯 qfq（前复权）口径。

背景：
  2026-05-25 起日线更新切换到腾讯 qfq 源（00:00 时间戳），与更早的
  不复权历史序列（15:00 时间戳）并存，造成同一自然日双行、OHLC 冲突，
  且复权口径在 2026-06-26 处断裂；北交所文件另有本地计算复权序列
  （带微秒时间戳的浮点价格）混入；少量文件含 2074/2075 未来日期垃圾行。

修复策略：
  沪深（00/30/60/68）：腾讯 fqkline 分页拉取全历史 qfq，整体替换价格骨架。
  北交所（92）：腾讯 newfqkline（fqkline 对 bj 只返回当日 1 根），窗口内
    整体替换；窗口更早的本地行，仅保留与下载口径一致的"好序列"（按时间戳
    格式识别）；无法判定一致时截断，宁可丢旧史也不混口径。
  amount / turnover 从旧文件按自然日保留（复权不改变成交额/换手率）。
  volume 手 → 股（×100），market_cap 填 0（市值走独立缓存）。
  写盘前过 canonicalize_daily_bars 校验（同日 OHLCV 冲突直接失败）。
  JSONL 进度日志，断点续跑。

用法：
  .venv/Scripts/python.exe scripts/repair_kline_qfq.py [--limit N] [--codes ...]
                                                       [--workers 6] [--dry-run]
                                                       [--dirs 00,30,60,68,92]
"""
import argparse
import json
import logging
import os
import tempfile
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.kline_schema import KLINE_COLUMNS, canonicalize_daily_bars

DATA_DIR = Path("data")
STOCK_DIRS = ["00", "30", "60", "68", "92"]  # 88=TDX行业指数（非个股）跳过
PROGRESS_LOG = Path("logs/repair_kline_qfq.jsonl")
FQKLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
NEWFQKLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://stock.finance.qq.com/",
}
PAGE_YEARS = 3          # fqkline 单页约 640-800 根，3 年一页
EARLIEST_YEAR = 1990
MAX_PAGES = 14
MATCH_TOL = 0.005       # 本地行与下载收盘价一致性容差（0.5%）

# 全局限速：跨线程共享请求节拍（比日常全量更新更保守），失败时指数退避。
import threading
_pace_lock = threading.Lock()
_last_req = [0.0]
_PACE_SEC = 0.35
_BACKOFFS = (2, 8, 30)

# WAF 探测：非 JSON 响应（挑战页）视为被风控
class WafBlocked(Exception):
    pass

logger = logging.getLogger("repair_kline_qfq")


def _paced_get(session: requests.Session, url: str) -> requests.Response:
    with _pace_lock:
        wait = _PACE_SEC - (time.monotonic() - _last_req[0])
        if wait > 0:
            time.sleep(wait)
        _last_req[0] = time.monotonic()
    return session.get(url, timeout=15, headers=HEADERS)


def market_code_of(code: str) -> str:
    if code.startswith("6"):
        return "sh" + code
    if code.startswith(("8", "9")):
        return "bj" + code
    return "sz" + code


def _get_klines(session: requests.Session, url: str, market_code: str,
                retries: int = 2):
    """请求 K 线接口并解析 qfqday/day；网络层面失败返回 None；WAF 挑战抛出。"""
    for attempt in range(retries + 1):
        try:
            resp = _paced_get(session, url)
            if resp.status_code == 501 or "waf.tencent.com" in resp.text[:500]:
                raise WafBlocked("腾讯WAF挑战页")
            data = resp.json()
            stock_data = data.get("data", {}).get(market_code, {})
            if isinstance(stock_data, dict):
                return stock_data.get("qfqday", []) or stock_data.get("day", [])
            return []
        except WafBlocked:
            raise
        except Exception as exc:
            if attempt >= retries:
                logger.warning("  拉取失败 %s: %s", market_code, exc)
                return None
            time.sleep(_BACKOFFS[min(attempt, len(_BACKOFFS) - 1)])
    return None


def fetch_full_history_szsh(session, market_code, earliest_local):
    """沪深：fqkline 按 3 年分页拉全历史。"""
    today = datetime.now().date()
    start_year = max(EARLIEST_YEAR,
                     int(earliest_local[:4]) if earliest_local else today.year - 6)
    all_rows = {}
    pages = 0
    for i in range(MAX_PAGES):
        page_start = f"{start_year + i * PAGE_YEARS:04d}-01-01"
        page_end_year = start_year + (i + 1) * PAGE_YEARS - 1
        page_end = f"{page_end_year:04d}-12-31"
        if page_start > str(today):
            break
        if page_end > str(today):
            page_end = str(today)
        url = f"{FQKLINE_URL}?param={market_code},day,{page_start},{page_end},800,qfq"
        klines = _get_klines(session, url, market_code)
        if klines is None:
            return None, pages
        pages += 1
        for item in klines:
            if isinstance(item, list) and len(item) >= 6:
                all_rows[str(item[0])[:10]] = item
        if page_end_year >= today.year:
            break
    return sorted(all_rows.values(), key=lambda x: str(x[0])), pages


def fetch_full_history_bj(session, market_code):
    """北交所：newfqkline 单发（不支持日期分页，封顶 ~640-800 根）。"""
    url = f"{NEWFQKLINE_URL}?param={market_code},day,,,2000,qfq"
    klines = _get_klines(session, url, market_code)
    if klines is None:
        return None, 0
    rows = [item for item in klines if isinstance(item, list) and len(item) >= 6]
    return sorted(rows, key=lambda x: str(x[0])), 1


def read_local(path: Path):
    """读旧文件 → (rows_df, aux{date:(amount,turnover)}, earliest, latest)。"""
    aux = {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return None, aux, None, None
    if df.empty or "date" not in df.columns:
        return None, aux, None, None

    df = df.copy()
    df["_norm_date"] = pd.to_datetime(
        df["date"].astype(str), format="mixed", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    df = df[df["_norm_date"].notna()]

    amounts = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0.0)
    turnovers = pd.to_numeric(df.get("turnover", 0), errors="coerce").fillna(0.0)
    for key, amount, turnover in zip(df["_norm_date"], amounts, turnovers):
        if key not in aux or (aux[key][0] == 0 and amount > 0):
            aux[key] = (float(amount), float(turnover))

    dates = df["_norm_date"]
    return df, aux, (dates.min() if len(dates) else None), (dates.max() if len(dates) else None)


def build_records(klines, aux):
    """腾讯 K 线数组 → 标准 schema 记录列表。"""
    records = []
    for item in klines:
        day = str(item[0])[:10]
        try:
            amount, turnover = aux.get(day, (0.0, 0.0))
            records.append({
                "date": day,
                "open": float(item[1]),
                "high": float(item[3]),
                "low": float(item[4]),
                "close": float(item[2]),
                "volume": int(float(item[5]) * 100),  # 手 → 股
                "amount": amount,
                "turnover": turnover,
                "market_cap": 0,
            })
        except (TypeError, ValueError):
            continue
    return records


def bj_pick_legacy_rows(local_df, klines, download_min: str) -> tuple:
    """北交所：从下载窗口之前的本地行中挑出与下载口径一致的序列。

    用重叠区判定每个时间戳格式与下载收盘价的一致率，选出"好格式"，
    只保留该格式且日期早于 download_min 的行。返回 (rows, good_fmt, match_stats)。
    """
    dl_close = {}
    for item in klines:
        try:
            dl_close[str(item[0])[:10]] = float(item[2])
        except (TypeError, ValueError):
            continue

    local_df = local_df.copy()
    # 时间戳格式 = 空格后的时间部分；无时间部分（纯日期）归为同一类
    local_df["_fmt"] = local_df["date"].astype(str).str.strip().str.extract(
        r"^\S+\s+(.*)$", expand=False
    ).fillna("(date-only)")
    overlap = local_df[local_df["_norm_date"].isin(dl_close.keys())]
    fmt_stats = {}
    for fmt, group in overlap.groupby("_fmt"):
        closes = pd.to_numeric(group["close"], errors="coerce")
        matches = sum(
            abs(c - dl_close[d]) / dl_close[d] <= MATCH_TOL
            for d, c in zip(group["_norm_date"], closes)
            if pd.notna(c) and dl_close.get(d)
        )
        fmt_stats[fmt] = (matches, len(group))

    good_fmt = None
    if fmt_stats:
        # 一致率最高且至少有 3 个重叠样本的格式
        best = max(fmt_stats.items(), key=lambda kv: (kv[1][0] / max(kv[1][1], 1), kv[1][0]))
        if best[1][0] >= 3 and best[1][0] / best[1][1] >= 0.8:
            good_fmt = best[0]

    if good_fmt is None:
        return [], None, fmt_stats

    legacy = local_df[
        (local_df["_norm_date"] < download_min) & (local_df["_fmt"] == good_fmt)
    ]
    rows = []
    for _, r in legacy.iterrows():
        try:
            rows.append({
                "date": r["_norm_date"],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(float(r["volume"])),
                "amount": float(r.get("amount", 0) or 0),
                "turnover": float(r.get("turnover", 0) or 0),
                "market_cap": 0,
            })
        except (TypeError, ValueError):
            continue
    return rows, good_fmt, fmt_stats


def repair_one(code: str, path: Path, dry_run: bool = False,
               allow_history_shortening: bool = False) -> dict:
    """修复单只股票，返回状态记录。任何失败都保留旧文件不动。"""
    record = {"code": code, "status": "pending"}
    local_df, aux, earliest, latest = read_local(path)
    record["old_latest"] = latest

    session = requests.Session()
    is_bj = code.startswith(("8", "9"))
    try:
        if is_bj:
            klines, pages = fetch_full_history_bj(session, market_code_of(code))
        else:
            klines, pages = fetch_full_history_szsh(session, market_code_of(code), earliest)
    except WafBlocked:
        record.update(status="waf_blocked", pages=0)
        return record
    if klines is None:
        record.update(status="fetch_failed", pages=pages)
        return record
    if not klines:
        record.update(status="empty_download", pages=pages)
        return record

    records = build_records(klines, aux)
    if not records:
        record.update(status="empty_download", pages=pages)
        return record

    download_min = min(r["date"] for r in records)
    download_max = max(r["date"] for r in records)

    legacy_kept = 0
    if is_bj and local_df is not None and earliest and earliest < download_min:
        legacy_rows, good_fmt, fmt_stats = bj_pick_legacy_rows(local_df, klines, download_min)
        # 好序列中同样可能存在同日重复（不同格式混杂）；canonicalize 会拦截
        # 冲突，这里先按日期去重（好格式内部口径一致，保留首行）。
        seen = set()
        for row in legacy_rows:
            if row["date"] not in seen:
                seen.add(row["date"])
                records.append(row)
        legacy_kept = len(seen)
        record["bj_good_fmt"] = good_fmt
        record["bj_fmt_stats"] = {k: list(v) for k, v in fmt_stats.items()}
        record["bj_legacy_kept"] = legacy_kept

    df = pd.DataFrame(records, columns=KLINE_COLUMNS)
    try:
        df = canonicalize_daily_bars(df)
    except Exception as exc:
        record.update(status="schema_rejected", error=str(exc)[:200])
        return record

    record.update(
        pages=pages, rows=len(df),
        new_earliest=str(df["date"].min().date()),
        new_latest=str(df["date"].max().date()),
        download_min=download_min, download_max=download_max,
        history_shortened=bool(earliest and str(df["date"].min().date()) > earliest),
    )

    # 复权源不能覆盖全部本地历史时，直接写入会把可用历史悄悄截短。
    # 默认保留旧文件；只有人工明确确认后才允许这类替换。
    if record["history_shortened"] and not allow_history_shortening:
        record["status"] = "history_shortened_blocked"
        return record

    if dry_run:
        record["status"] = "dry_run_ok"
        return record

    try:
        out = df.copy()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        # 先在同一目录落临时文件，再原子替换，避免中断时留下半个 CSV。
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".tmp",
            dir=path.parent, delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            out.to_csv(tmp, index=False)
        os.replace(tmp_path, path)
    except Exception as exc:
        try:
            if 'tmp_path' in locals() and tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        record.update(status="write_failed", error=str(exc)[:200])
        return record

    record["status"] = "ok"
    return record


def load_done() -> set:
    done = set()
    if PROGRESS_LOG.exists():
        with open(PROGRESS_LOG, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok":
                    done.add(rec.get("code"))
    return done


CIRCUIT_BREAK_N = 30  # 连续 N 只 waf_blocked 且 0 成功即熔断，避免空耗请求加深封锁


def run_batch(pending, log_fh, args, label=""):
    """跑一批待修复股票，返回状态统计。"""
    stats = {"ok": 0, "failed": 0, "waf_blocked": 0, "streak_blocked": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                repair_one, code, path, args.dry_run,
                args.allow_history_shortening
            ): code
            for code, path in pending
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                record = future.result()
            except Exception as exc:
                record = {"code": futures[future], "status": "crash",
                          "error": str(exc)[:200]}
            log_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_fh.flush()
            status = record["status"]
            if status in ("ok", "dry_run_ok"):
                stats["ok"] += 1
                stats["streak_blocked"] = 0
            elif status == "waf_blocked":
                stats["waf_blocked"] += 1
                stats["streak_blocked"] += 1
            else:
                stats["failed"] += 1
                logger.warning("  [%d/%d]%s %s %s", i, len(pending), label,
                               record["code"], status)
            if i % 200 == 0:
                logger.info("  进度%s [%d/%d] %s", label, i, len(pending), stats)
            if stats["streak_blocked"] >= CIRCUIT_BREAK_N:
                logger.warning("WAF 连锁熔断: 连续 %d 只被拦且 0 成功，"
                               "中止本轮剩余请求，等待冷却窗口后再续跑",
                               stats["streak_blocked"])
                stats["circuit_break"] = True
                pool.shutdown(wait=False, cancel_futures=True)
                break
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--codes", type=str, default="")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--dirs", type=str, default=",".join(STOCK_DIRS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-history-shortening", action="store_true",
        help="允许复权数据覆盖并缩短既有历史；默认拒绝这类写入"
    )
    parser.add_argument("--cooldown", type=int, default=180,
                        help="WAF 受挫后的冷却秒数")
    parser.add_argument("--max-rounds", type=int, default=6,
                        help="WAF 受挫后的最大重试轮数")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    targets = []
    if args.codes:
        for code in args.codes.split(","):
            code = code.strip()
            targets.append((code, DATA_DIR / code[:2] / f"{code}.csv"))
    else:
        for sub in args.dirs.split(","):
            for path in sorted((DATA_DIR / sub.strip()).glob("*.csv")):
                targets.append((path.stem, path))
    done = load_done()
    pending = [(c, p) for c, p in targets if c not in done]
    # 断点续跑时 --limit 应作用于"待处理"列表（此前作用于全量 targets，
    # 续跑时命中的全是已完成股票，导致 limit 形同虚设）。
    if args.limit:
        pending = pending[:args.limit]
    logger.info("修复目标 %d 只，已完成 %d 只，待处理 %d 只",
                len(targets), len(done), len(pending))

    PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    total = {"ok": 0, "failed": 0}
    with open(PROGRESS_LOG, "a", encoding="utf-8") as log_fh:
        for round_no in range(args.max_rounds):
            if not pending:
                break
            if round_no > 0:
                logger.info("WAF 冷却 %ds 后第 %d 轮重试，剩余 %d 只...",
                            args.cooldown, round_no + 1, len(pending))
                time.sleep(args.cooldown)
                # 每轮额外放松节拍，逐步退避
                global _PACE_SEC
                _PACE_SEC = min(_PACE_SEC * 1.5, 1.2)

            round_stats = run_batch(pending, log_fh, args,
                                    label=f"[轮{round_no + 1}]")
            total["ok"] += round_stats["ok"]
            total["failed"] += round_stats["failed"]
            done = load_done()
            pending = [(c, p) for c, p in pending if c not in done]
            if round_stats.get("circuit_break"):
                logger.warning("熔断生效，退出全部轮次；稍后续跑或等待自动化调度")
                break
            if round_stats["waf_blocked"] == 0 or not pending:
                break

    logger.info("完成: ok=%d failed=%d 剩余未修=%d 耗时 %.0fs",
                total["ok"], total["failed"], len(pending), time.time() - t0)


if __name__ == "__main__":
    main()
