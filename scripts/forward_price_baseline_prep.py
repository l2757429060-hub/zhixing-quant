"""scripts/forward_price_baseline_prep.py — 前瞻开盘基准价预置（q-603 / b-487，q-634 扩码表）

为什么要有这一份：22:30 选股归档一旦落盘，首条前瞻快照的 T+0 对账需要「当日收盘价」
作为基准。收盘价若等到那时现取，就会被下一次开盘覆盖（腾讯/新浪快照只给「最新价」，
次日就变了），事后无法复现「当时对的是哪根收盘」。所以先把**当日要对账的所有票**的
收盘价钉成一份带时间戳的文件，条条可查来源。

候选口径 = **300 回测池 ∪ 当日生产归档 consensus 码**（q-634）：
- 300 池：`factor_discovery.evaluator.load_universe(300, "data")`，与回测/评估同一份
  四板均衡抽样（200/30/60/68，seed=42）。
- 当日归档：`data/reports/selections/<trade_date>_*/selection.json` 的 `consensus`，
  只取生产归档（`stats.guards_skipped=True` / `synthetic_data` 的夹具不算，口径与
  `scripts/baseline_vs_selection_check.py::archive_skip_reason` 同源）。
  12-07 首条快照的入选票实测 132 只，只有 **3 只**落在 300 池里；只预置 300 池的话，
  22:30 对账会因 129 只 `PICK_NO_BASELINE` 直接判 FAIL（q-623 核对器）。
- 当日归档还没落盘（22:30 前）：打 `WARN` 后只预置 300 池；`--require-archive` 则
  拒绝落盘（22:30 链用这条，避免把 15:52 的 300 池版本当最终版）。

本脚本**只读**候选与归档，不写 forward 台账、不改 selection.json / 任何归档文件。

价格来源：腾讯行情 `qt.gtimg.cn`（一次可带几十个代码，300 只只要 5 个批次）。
字段口径（实测 v_sz000001 拆 '~' 后）：[3]=当前价（收盘后即当日收盘价）、
[4]=昨收、[30]=行情时间戳 YYYYMMDDHHMMSS。行情时间戳的日期与 `--trade-date` 不符
（比如上午取到的是昨日收盘）时，脚本会拒绝落盘并给出原因，不拿隔日价冒充当日价。

缺失价一律记 `null`，**不填 0**：0 会被下游当成合法价格，算出 -100% 的假收益。
0 或空串同样按缺失处理（涨跌停无量的票也可能报 0）。

幂等：同一 `--trade-date`、同一码表、同一批价格重跑，文件**一个字节都不变**
（内容相同就不再写盘，`collected_at` 保留首次采集时间；否则每次重跑都会换时间戳，
「两次输出逐位相同」永远做不到）。价格变了（例如盘中跑过一次）才覆盖写入。

用法::

    python scripts/forward_price_baseline_prep.py                    # 300 池 ∪ 当日归档 consensus
    python scripts/forward_price_baseline_prep.py --trade-date 2026-12-07
    python scripts/forward_price_baseline_prep.py --require-archive   # 22:30 链：归档没落盘就拒绝
    python scripts/forward_price_baseline_prep.py --no-archive        # 只取 300 池（旧口径）
    python scripts/forward_price_baseline_prep.py --dry-run           # 只打印核对结果，不写盘
    python scripts/forward_price_baseline_prep.py --check             # 校验已有文件与今日并集一致

退出码：0=成功/幂等；1=行情取不到/日期不符/（--require-archive 时）归档缺失；2=校验不通过。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "forward"
SELECTIONS_DIR = ROOT / "data" / "reports" / "selections"
SOURCE = "tencent:qt.gtimg.cn（[3]=当前价/收盘价，[4]=昨收，[30]=行情时间戳）"
BATCH = 60                       # 一次带多少个代码；60 实测稳定，300 只 = 5 个批次
QUOTE_URL = "http://qt.gtimg.cn/q={q}"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
RETRIES = 2


def output_path(trade_date: str) -> Path:
    """文件名口径：price_baseline_<YYYYMMDD>.json（去掉连字符，与 b-487 一致）。"""
    return OUT_DIR / f"price_baseline_{trade_date.replace('-', '')}.json"


def market_prefix(code: str) -> str:
    """六位代码加市场前缀：60/68 → sh，00/30 → sz（四板均衡池只需这两类）。"""
    return "sh" if code.startswith(("60", "68")) else "sz"


def parse_quote_line(line: str) -> dict | None:
    """把一行 `v_sz000001="51~平安银行~000001~12.18~..."` 解析成 dict。

    返回 {code, name, close, prev_close, quote_ts}；行不合法/代码缺失返回 None。
    close 为 None 当且仅当行情给的是 0 或空——缺失就记缺失，不造数。
    """
    if "~" not in line:
        return None
    seg = line.split("~")
    if len(seg) < 31:
        return None
    code = seg[2].strip()
    if not code.isdigit() or len(code) != 6:
        return None
    raw_close = seg[3].strip()
    raw_prev = seg[4].strip()
    close = float(raw_close) if raw_close else None
    prev = float(raw_prev) if raw_prev else None
    if close is not None and close <= 0:
        close = None          # 0/负价 = 没有成交价，按缺失处理，绝不落 0
    if prev is not None and prev <= 0:
        prev = None
    return {"code": code, "name": seg[1].strip(), "close": close,
            "prev_close": prev, "quote_ts": seg[30].strip()}


def parse_response(body: str) -> dict[str, dict]:
    """整段响应 → {code: quote}。逐行解析，坏行跳过（缺一只票比整批失败好）。"""
    quotes: dict[str, dict] = {}
    for line in body.splitlines():
        line = line.strip().rstrip(";")
        if not line.startswith("v_"):
            continue
        q = parse_quote_line(line)
        if q:
            quotes[q["code"]] = q
    return quotes


def fetch_batch(codes: list[str], opener=None) -> dict[str, dict]:
    """取一批代码的行情；带 2 次重试，全失败返回空 dict（调用方决定是否落盘）。"""
    opener = opener or urllib.request.urlopen
    q = ",".join(f"{market_prefix(c)}{c}" for c in codes)
    last: Exception | None = None
    for attempt in range(RETRIES + 1):
        try:
            req = urllib.request.Request(QUOTE_URL.format(q=q), headers={"User-Agent": UA})
            body = opener(req, timeout=15).read().decode("gbk", "replace")
            return parse_response(body)
        except Exception as exc:  # noqa: BLE001 —— 网络层错误类型太杂，一律当可重试
            last = exc
            if attempt < RETRIES:
                time.sleep(1.5 * (attempt + 1))
    print(f"FETCH_FAIL 批次取数失败：{type(last).__name__} {str(last)[:120]}", file=sys.stderr)
    return {}


def collect_quotes(codes: list[str], fetch=fetch_batch) -> dict[str, dict]:
    """按 BATCH 切片逐批取行情，合并成 {code: quote}；缺的代码不出现在结果里。"""
    out: dict[str, dict] = {}
    for i in range(0, len(codes), BATCH):
        out.update(fetch(codes[i:i + BATCH]))
    return out


def quote_dates(quotes: dict[str, dict]) -> dict[str, int]:
    """统计行情时间戳里出现的日期（YYYYMMDD），用来核对「这批价到底是哪天的」。"""
    dates: dict[str, int] = {}
    for q in quotes.values():
        ts = q.get("quote_ts") or ""
        if len(ts) >= 8 and ts[:8].isdigit():
            dates[ts[:8]] = dates.get(ts[:8], 0) + 1
    return dates


def build_payload(codes: list[str], quotes: dict[str, dict], trade_date: str,
                  collected_at: str, *, pool_size: int | None = None,
                  archive_id: str | None = None) -> dict:
    """拼落盘 payload：码表按 codes 顺序（池序在前、归档新码在后），缺价的 close 记 None。

    保持 codes 顺序是为了「code 与当日候选一致」能用一次逐位比对证明；
    JSON 侧 sort_keys=False，保证两次构建的字节完全一致。
    `archive_added_codes` = 总码数 − 池只数，一眼看出归档补了多少只、是不是覆盖了入选票。
    """
    rows = []
    for code in codes:
        q = quotes.get(code) or {}
        rows.append({
            "code": code,
            "name": q.get("name") or None,
            "close": q.get("close"),
            "prev_close": q.get("prev_close"),
            "quote_ts": q.get("quote_ts") or None,
        })
    pool_n = len(codes) if pool_size is None else int(pool_size)
    missing = [r["code"] for r in rows if r["close"] is None]
    return {
        "trade_date": trade_date,
        "collected_at": collected_at,
        "source": SOURCE,
        "universe_codes": len(codes),
        "pool_codes": pool_n,
        "archive_added_codes": len(codes) - pool_n,
        "archive_id": archive_id,
        "priced_codes": len(codes) - len(missing),
        "missing_codes": missing,
        "rows": rows,
    }


def dump(payload: dict) -> str:
    """稳定序列化：表头每字段一行、rows 每只票一行（紧凑但可 diff），末尾换行。

    不整份 indent=1：300 只票会膨胀成 2000+ 行，提交规模超生成物上限，也没人愿意
    diff 一份每字段换行的 JSON。逐行一票既保留可读性，又让两次输出逐位可比。
    """
    head = ["{"]
    for key in ("trade_date", "collected_at", "source", "universe_codes", "pool_codes",
                "archive_added_codes", "archive_id", "priced_codes", "missing_codes"):
        head.append(f" {json.dumps(key)}: {json.dumps(payload[key], ensure_ascii=False)},")
    head.append(' "rows": [')
    rows = [f"  {json.dumps(row, ensure_ascii=False, sort_keys=True)}" for row in payload["rows"]]
    body = ",\n".join(rows) if rows else ""
    tail = [" ]", "}"]
    if body:
        return "\n".join(head) + "\n" + body + "\n" + "\n".join(tail) + "\n"
    return "\n".join(head + tail) + "\n"


def same_prices(old: dict, new: dict) -> bool:
    """价格集合是否没变（幂等判据）。只比 close/prev_close，不比采集时间/行情时间戳。"""
    if old.get("trade_date") != new.get("trade_date"):
        return False
    if [r.get("code") for r in old.get("rows") or []] != [r["code"] for r in new["rows"]]:
        return False
    old_px = [(r.get("close"), r.get("prev_close")) for r in old["rows"]]
    new_px = [(r["close"], r["prev_close"]) for r in new["rows"]]
    return old_px == new_px


def write_idempotent(path: Path, payload: dict) -> tuple[str, Path | None]:
    """写盘但内容没变就不碰文件。返回 (动作, 备份路径)，动作 ∈ written/idempotent。"""
    text = dump(payload)
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and same_prices(old, payload):
            return "idempotent", None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return "written", None


def archive_skip_reason(archive: Path) -> str:
    """这个归档能不能当「当日生产来源」；空串 = 可用。

    口径抄 `scripts/baseline_vs_selection_check.py::archive_skip_reason`（q-623）：
    夹具池（`stats.guards_skipped=True` / `synthetic_data`）不是全市场，不能拿来对账。
    两份实现必须同判，`tests/test_forward_price_baseline_prep.py` 有一条交叉断言钉住。
    """
    try:
        payload = json.loads((Path(archive) / "selection.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 —— 读不出按不可用，不赌它是生产
        return f"unreadable:{type(exc).__name__}"
    if not isinstance(payload, dict):
        return "unreadable:not_dict"
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return "synthetic"
    return ""


def latest_production_archive(trade_date: str,
                              selections_dir: Path = SELECTIONS_DIR) -> tuple[Path | None, list[tuple[str, str]]]:
    """当日最新生产归档 → (目录, [(被跳过的夹具名, 原因)])；没有可用归档返回 (None, 跳过表)。

    按目录名倒序（`YYYY-MM-DD_HHMMSS_ffffff` 天然时序），取第一个非夹具归档。
    不猜、不回落别的日期：只认 `trade_date_` 前缀。
    """
    selections_dir = Path(selections_dir)
    if not selections_dir.is_dir():
        return None, []
    prefix = f"{trade_date}_"
    candidates = sorted(
        (p for p in selections_dir.iterdir()
         if p.is_dir() and p.name.startswith(prefix) and (p / "selection.json").exists()),
        key=lambda p: p.name, reverse=True,
    )
    skipped: list[tuple[str, str]] = []
    chosen: Path | None = None
    for path in candidates:          # 倒序遍历全量：chosen 是最新可用，skipped 收齐当日夹具
        reason = archive_skip_reason(path)
        if reason:
            skipped.append((path.name, reason))
            continue
        if chosen is None:
            chosen = path
    return chosen, skipped


def archive_consensus_codes(archive: Path) -> list[str]:
    """归档 `consensus` 里的代码，保序去重；坏条目（非 dict / 无 code）跳过。"""
    payload = json.loads((Path(archive) / "selection.json").read_text(encoding="utf-8"))
    items = payload.get("consensus")
    if not isinstance(items, list):
        return []
    seen: set[str] = set()
    codes: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()
        if not code or code in seen:
            continue
        seen.add(code)
        codes.append(code)
    return codes


def union_codes(pool_codes: list[str], archive_codes: list[str]) -> list[str]:
    """并集：300 池保持原顺序在前，归档里池外的新码按 consensus 顺序追加。

    顺序稳定是为了「两次构建逐位相同」的幂等判据：池序不变，新码顺序只由归档决定。
    """
    seen = set(pool_codes)
    out = list(pool_codes)
    for code in archive_codes:
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


def load_universe_codes(n: int = 300, data_dir: str = "data") -> list[str]:
    """当日候选名单 = 300 只均衡池。import 放函数里，测试不必背 pandas 依赖。"""
    sys.path.insert(0, str(ROOT))
    from factor_discovery.evaluator import load_universe
    return load_universe(n, str(ROOT / data_dir))


def check_existing(path: Path, codes: list[str], *, require_archive: bool = False,
                   archive_id: str | None = None) -> int:
    """`--check`：已有文件是否能直接用于对账——码表一致、价格非空为正、无 0 冒充。

    `require_archive`：要求文件确实是按当日生产归档生成的（`archive_id` 非空且等于
    当日最新归档）。15:52 那份只有 300 池的文件会在这里被判失败，避免它被当最终版。
    """
    if not path.exists():
        print(f"CHECK_FAIL 文件不存在：{path}")
        return 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    file_archive = payload.get("archive_id") or None
    if require_archive and not file_archive:
        print("CHECK_FAIL 文件没有 archive_id（只按 300 池生成，没覆盖当日入选票）")
        return 2
    if archive_id and file_archive != archive_id:
        print(f"CHECK_FAIL 文件的 archive_id={file_archive!r}，当日最新生产归档是 {archive_id}"
              "（归档换了或文件漏了入选票，需重跑预置）")
        return 2
    rows = payload.get("rows") or []
    got = [r.get("code") for r in rows]
    if got != codes:
        only_new = sorted(set(codes) - set(got))[:5]
        only_old = sorted(set(got) - set(codes))[:5]
        print(f"CHECK_FAIL 码表与当日候选不一致（文件 {len(got)} 只 / 候选 {len(codes)} 只；"
              f"候选多出 {only_new}，文件多出 {only_old}）")
        return 2
    bad = [r["code"] for r in rows if r.get("close") is not None and r["close"] <= 0]
    if bad:
        print(f"CHECK_FAIL {len(bad)} 只 close ≤ 0（应记 null）：{bad[:5]}")
        return 2
    zero_filled = [r["code"] for r in rows if "close" not in r]
    if zero_filled:
        print(f"CHECK_FAIL {len(zero_filled)} 只缺 close 字段：{zero_filled[:5]}")
        return 2
    filled = sum(1 for r in rows if r.get("close"))
    pool_n = payload.get("pool_codes")
    added = payload.get("archive_added_codes")
    print(f"CHECK_OK {path.name}｜{payload.get('trade_date')}｜{filled}/{len(rows)} 只有价｜"
          f"池 {pool_n}＋归档补 {added}｜归档 {file_archive}｜"
          f"采集 {payload.get('collected_at')}｜来源 {payload.get('source')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="前瞻收盘基准价预置（300 池 ∪ 当日生产归档 consensus，只读候选/不写台账）")
    ap.add_argument("--trade-date", default=datetime.now().strftime("%Y-%m-%d"),
                    help="基准价的交易日（默认今天，上海时钟）")
    ap.add_argument("--universe", type=int, default=300, help="回测池只数（默认 300）")
    ap.add_argument("--selections-dir", default=str(SELECTIONS_DIR),
                    help="当日归档根目录（默认 data/reports/selections）")
    ap.add_argument("--require-archive", action="store_true",
                    help="当日生产归档必须已落盘，否则不落盘（22:30 链用）")
    ap.add_argument("--no-archive", action="store_true", help="只取 300 池，忽略当日归档")
    ap.add_argument("--out", default="", help="输出路径（默认 data/forward/price_baseline_YYYYMMDD.json）")
    ap.add_argument("--dry-run", action="store_true", help="只取数并打印核对结果，不写盘")
    ap.add_argument("--check", action="store_true", help="只校验已有文件与当日并集是否一致")
    args = ap.parse_args(argv)

    path = Path(args.out) if args.out else output_path(args.trade_date)
    pool_codes = load_universe_codes(args.universe)
    archive_path, skipped = (None, [])
    archive_codes: list[str] = []
    if not args.no_archive:
        archive_path, skipped = latest_production_archive(args.trade_date, Path(args.selections_dir))
        if archive_path is not None:
            archive_codes = archive_consensus_codes(archive_path)
            if not archive_codes:
                print(f"WARN 归档 {archive_path.name} 的 consensus 为空，码表只含 300 池"
                      "（归档可能是空仓日，核对器会另判 PICKS_EMPTY）")
        else:
            tail = (f"；跳过的夹具 {len(skipped)} 个" if skipped else "")
            if args.require_archive:
                print(f"ABORT {args.trade_date} 的生产归档还没落盘（--require-archive）"
                      f"｜扫描 {args.selections_dir}{tail}", file=sys.stderr)
                return 1
            print(f"WARN {args.trade_date} 的生产归档还没落盘（22:30 前属预期），"
                  f"只预置 300 池{tail}；归档落盘后必须重跑本脚本补入选票")
    archive_id = archive_path.name if archive_path is not None else None
    codes = union_codes(pool_codes, archive_codes)

    if args.check:
        if args.require_archive and not archive_id:
            print(f"CHECK_FAIL 当日生产归档还没落盘，无法判定文件覆盖了入选票"
                  f"（{args.selections_dir}）")
            return 2
        return check_existing(path, codes, require_archive=args.require_archive,
                              archive_id=archive_id)

    quotes = collect_quotes(codes)
    if not quotes:
        print("ABORT 一只票的行情都没取到（网络不通？），不落盘——空文件比没有更糟",
              file=sys.stderr)
        return 1
    dates = quote_dates(quotes)
    want = args.trade_date.replace("-", "")
    if dates and want not in dates:
        print(f"ABORT 行情日期 {sorted(dates)} 与 --trade-date {args.trade_date} 不符"
              f"（不拿隔日价冒充当日收盘）", file=sys.stderr)
        return 1

    collected_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload = build_payload(codes, quotes, args.trade_date, collected_at,
                            pool_size=len(pool_codes), archive_id=archive_id)
    print(f"FETCH {payload['priced_codes']}/{len(codes)} 只有价，缺 {len(payload['missing_codes'])} 只"
          f"（池 {len(pool_codes)}＋归档补 {payload['archive_added_codes']}，"
          f"归档 {archive_id or '无'}；行情日期 {sorted(dates)}，采集 {collected_at}）")
    for code in payload["missing_codes"][:10]:
        print(f"  MISSING {code} → close=null")
    if args.dry_run:
        print(f"DRY_RUN 未写盘（目标 {path}）")
        return 0
    action, _ = write_idempotent(path, payload)
    if action == "idempotent":
        print(f"IDEMPOTENT {path.name} 价格与已有文件一致，未改动（逐字节相同）")
    else:
        print(f"WRITTEN {path}（{payload['priced_codes']}/{len(codes)} 只有价）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
