"""价格源可用性矩阵探测（只读）：腾讯 / 新浪 / akshare 三源。

q-615。目的不是"再选一次价格源"，而是把三个端点的可观测差异钉死：
成功率、延迟、单批可带代码数、返回字段口径（收盘价在第几列、是否带行情日期）。

约束：
- 只读：不发单、不写台账、不写缓存，唯一输出是 stdout（markdown 或 --json）。
- `--dry-run` 完全离线（注入假 opener 的固定夹具），可在无网/CI 里跑通。
- akshare 的失败不吞：端点挂掉时按失败降级记录（RemoteDisconnected 原样入表），
  不重试到超预算，也不拿旧数据冒充。

用法：
    python scripts/price_source_probe.py                # 真机 3 次 × 3 源
    python scripts/price_source_probe.py --json         # 机器可读
    python scripts/price_source_probe.py --dry-run      # 离线夹具
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36")

TENCENT_URL = "https://qt.gtimg.cn/q={symbols}"
SINA_URL = "https://hq.sinajs.cn/list={symbols}"
SINA_REFERER = "https://finance.sina.com.cn"

# 默认样本：沪主板 / 深主板 / 创业板 / 保险 / 白酒 / 新能源车
DEFAULT_CODES = ["600519", "000001", "300750", "601318", "000858", "002594"]

# 批次阶梯用的"够真"代码：四个真实代码段，命中率约 50%~90%
BATCH_LADDER = [6, 30, 100]


def market_symbol(code: str) -> str:
    """6 位代码 → sh/sz/bj 前缀（与 data_sources/base.py 同口径）。"""
    if len(code) != 6 or not code.isdigit():
        return code
    if code.startswith("6"):
        return f"sh{code}"
    if code.startswith(("8", "9")):
        return f"bj{code}"
    return f"sz{code}"


def _f(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ── 解析层：字段位置是"口径"本身，写死成常量便于核对 ────────────────────────


def parse_tencent(text: str) -> Dict[str, dict]:
    """v_sh600519="..." 逐行解析。~ 分隔，0 基索引见 TENCENT_LAYOUT。"""
    out: Dict[str, dict] = {}
    for line in text.split(";"):
        line = line.strip()
        if not line or '"' not in line or "=" not in line:
            continue
        head, body = line.split("=", 1)
        key = head.strip().split("_")[-1]  # v_sh600519 → sh600519
        if len(key) < 2:
            continue
        code = key[2:]
        vals = body.strip().strip('"').split("~")
        if len(vals) < 40:
            continue
        out[code] = {
            "name": vals[1],
            "price": _f(vals[3]),
            "prev_close": _f(vals[4]),
            "open": _f(vals[5]),
            "high": _f(vals[33]),
            "low": _f(vals[34]),
            "change_pct": _f(vals[32]),
            "stamp": vals[30] if len(vals) > 30 else "",
            "date": "",  # 腾讯不单列行情日期
        }
    return out


def parse_sina(text: str) -> Dict[str, dict]:
    """var hq_str_sh600519="..."; 逗号分隔，日期在 0 基第 30 列。"""
    out: Dict[str, dict] = {}
    for line in text.split(";"):
        line = line.strip()
        if not line or "=" not in line or '"' not in line:
            continue
        head, body = line.split("=", 1)
        key = head.strip().replace("var hq_str_", "")
        if len(key) < 2:
            continue
        code = key[2:]
        vals = body.strip().strip('"').split(",")
        if len(vals) < 32:
            continue
        out[code] = {
            "name": vals[0],
            "price": _f(vals[3]),
            "prev_close": _f(vals[2]),
            "open": _f(vals[1]),
            "high": _f(vals[4]),
            "low": _f(vals[5]),
            "volume": _f(vals[8]),
            "amount": _f(vals[9]),
            "date": vals[30],
            "time": vals[31],
            "stamp": f"{vals[30]} {vals[31]}",
        }
    return out


def parse_akshare(df) -> Dict[str, dict]:
    """akshare stock_zh_a_spot_em()：DataFrame，'最新价'列，无行情日期列。"""
    out: Dict[str, dict] = {}
    cols = list(getattr(df, "columns", []))
    if "代码" not in cols or "最新价" not in cols:
        return out
    for _, row in df.iterrows():
        code = str(row["代码"]).zfill(6)
        out[code] = {
            "name": row.get("名称", ""),
            "price": _f(str(row["最新价"])),
            "date": "",  # 东财快照无日期列，日期隐含在"本次请求时间"
            "stamp": "",
        }
    return out


# ── 拉取层：真实网络与假 opener 两条路，接口一致 ─────────────────────────────


def http_get(url: str, headers: Optional[dict] = None, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url)
    req.add_header("User-Agent", UA)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("gbk", "replace")


class FakeOpener:
    """离线夹具：按 url 片段返回固定响应，可指定抛错模拟端点挂掉。"""

    def __init__(self, fixtures: Dict[str, str], fail: Optional[Dict[str, str]] = None,
                 delay: float = 0.001):
        self.fixtures = fixtures
        self.fail = fail or {}
        self.delay = delay
        self.hits: List[str] = []

    def __call__(self, url: str, headers: Optional[dict] = None,
                 timeout: float = 10.0) -> str:
        self.hits.append(url)
        time.sleep(self.delay)
        for needle, exc_name in self.fail.items():
            if needle in url:
                exc = {"RemoteDisconnected": ConnectionError(
                    "('Connection aborted.', RemoteDisconnected('Remote end closed "
                    "connection without response'))"),
                    "URLError": urllib.error.URLError("simulated")}.get(exc_name)
                raise exc if exc else RuntimeError(exc_name)
        for needle, text in self.fixtures.items():
            if needle in url:
                return text
        raise urllib.error.URLError("no fixture for " + url[:60])


# ── 探测主体 ────────────────────────────────────────────────────────────────


@dataclass
class Attempt:
    ok: bool
    latency_ms: float
    matched: int
    error: str = ""


@dataclass
class SourceResult:
    name: str
    endpoint: str
    attempts: List[Attempt] = field(default_factory=list)
    close_col: str = ""
    date_col: str = ""
    batch_probe: List[dict] = field(default_factory=list)
    batch_note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        if not self.attempts:
            return 0.0
        return sum(1 for a in self.attempts if a.ok) / len(self.attempts)

    @property
    def latency_ms(self) -> Optional[float]:
        ok = [a.latency_ms for a in self.attempts if a.ok]
        return round(statistics.median(ok), 1) if ok else None


def run_attempts(fetch: Callable[[], Dict[str, dict]], codes: Sequence[str],
                 attempts: int, pause: float = 0.4) -> List[Attempt]:
    """同一源连探 N 次；任何异常都降级成失败记录，不抛出。"""
    recs: List[Attempt] = []
    for i in range(attempts):
        t0 = time.perf_counter()
        try:
            parsed = fetch()
            matched = sum(1 for c in codes if c in parsed)
            ok = matched > 0
            err = "" if ok else "EMPTY_RESPONSE"
        except Exception as exc:  # noqa: BLE001 — 端点错误必须入表而非中断
            matched, ok = 0, False
            err = f"{type(exc).__name__}: {str(exc)[:140]}"
        recs.append(Attempt(ok=ok, latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                            matched=matched, error=err))
        if i < attempts - 1:
            time.sleep(pause)
    return recs


def ladder(fetch_codes: Callable[[Sequence[str]], int], sizes: Sequence[int],
           universe: Sequence[str] = ()) -> List[dict]:
    """单批可带代码数：请求 n 个，数回了几条有效行。异常记 -1。

    优先用本地真实代码表（data/stock_names.json，只读），这样"少了几条"
    才能判定是端点截断还是候选里本来就有未上市代码。
    """
    rows = []
    for n in sizes:
        codes = _ladder_codes(n, universe)
        t0 = time.perf_counter()
        try:
            got = fetch_codes(codes)
        except Exception as exc:  # noqa: BLE001
            rows.append({"requested": n, "returned": -1, "latency_ms": round(
                (time.perf_counter() - t0) * 1000, 1), "error": type(exc).__name__})
            continue
        rows.append({"requested": n, "returned": got,
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": ""})
        time.sleep(0.4)
    return rows


def load_universe(path: str = "data/stock_names.json") -> List[str]:
    """读本地代码表（只读）。读不到就退回空表 → 合成候选。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(data, dict):
        data = list(data.keys())
    return [c for c in data if isinstance(c, str) and len(c) == 6 and c.isdigit()]


def _ladder_codes(n: int, universe: Sequence[str] = ()) -> List[str]:
    """真实代码表够长就用它；否则按真实代码段拼 n 个候选（命中率就是信息）。"""
    if len(universe) >= n:
        return list(universe[:n])
    pools = [list(range(600000, 600040)), list(range(1, 41)),
             list(range(300001, 300041)), list(range(601000, 601020))]
    codes: List[str] = []
    for i in range(n):
        pool = pools[i % len(pools)]
        codes.append(f"{pool[(i // len(pools)) % len(pool)]:06d}")
    return codes


def probe_tencent(attempts: int, codes: Sequence[str], get=http_get,
                  universe: Sequence[str] = ()) -> SourceResult:
    def fetch():
        syms = ",".join(market_symbol(c) for c in codes)
        return parse_tencent(get(TENCENT_URL.format(symbols=syms)))

    def fetch_n(sample: Sequence[str]) -> int:
        syms = ",".join(market_symbol(c) for c in sample)
        return len(parse_tencent(get(TENCENT_URL.format(symbols=syms))))

    res = SourceResult(
        name="腾讯 qt.gtimg.cn", endpoint="https://qt.gtimg.cn/q=<symbols>",
        attempts=run_attempts(fetch, codes, attempts),
        close_col="0 基第 4 列（~ 分隔字段 3，现价）",
        date_col="无独立行情日期；~ 字段 30 是 14 位时间戳，收盘后不前进，只能当刷新时间",
    )
    res.batch_probe = ladder(fetch_n, BATCH_LADDER, universe=universe)
    res.batch_note = "单次 GET 逗号拼接，批次阶梯见下"
    return res


def probe_sina(attempts: int, codes: Sequence[str], get=http_get,
               universe: Sequence[str] = ()) -> SourceResult:
    headers = {"Referer": SINA_REFERER}

    def fetch():
        syms = ",".join(market_symbol(c) for c in codes)
        return parse_sina(get(SINA_URL.format(symbols=syms), headers=headers))

    def fetch_n(sample: Sequence[str]) -> int:
        syms = ",".join(market_symbol(c) for c in sample)
        return len(parse_sina(get(SINA_URL.format(symbols=syms), headers=headers)))

    res = SourceResult(
        name="新浪 hq.sinajs.cn", endpoint="https://hq.sinajs.cn/list=<symbols>",
        attempts=run_attempts(fetch, codes, attempts),
        close_col="0 基第 4 列（逗号分隔字段 3，现价）",
        date_col="0 基第 31 列=日期(YYYY-MM-DD)，第 32 列=时间(HH:MM:SS)",
    )
    res.extra["requires_referer"] = True
    res.batch_probe = ladder(fetch_n, BATCH_LADDER, universe=universe)
    res.batch_note = "必须带 Referer: https://finance.sina.com.cn，否则 403"
    return res


def _ak_fetch() -> Dict[str, dict]:
    import akshare as ak  # 延迟导入：没装/装坏时给 import 失败而不是启动即崩

    return parse_akshare(ak.stock_zh_a_spot_em())


def probe_akshare(attempts: int, codes: Sequence[str]) -> SourceResult:
    res = SourceResult(
        name="akshare stock_zh_a_spot_em", endpoint="东财 push2 全市场快照",
        attempts=run_attempts(_ak_fetch, codes, attempts),
        close_col="DataFrame 列名「最新价」",
        date_col="无行情日期列（日期只能取请求本机时间）",
    )
    try:
        import akshare as ak  # noqa: F401
        ver = getattr(ak, "__version__", "?")
    except Exception:  # noqa: BLE001
        ver = "not-installed"
    res.extra["akshare_version"] = ver
    res.batch_note = "一次调用即全市场（约 5000+ 行）；成功时返回行数即单批规模"
    res.batch_probe = [{"requested": "全市场", "returned": (
        res.attempts[0].matched if res.attempts and res.attempts[0].ok else -1),
        "error": res.attempts[0].error if res.attempts else "NO_ATTEMPT"}]
    return res


def tencent_stamp_drift(get=http_get, gap: float = 4.0) -> dict:
    """腾讯字段 30 是行情时间还是服务器时钟：连取两次，比时间戳与价格。"""
    url = TENCENT_URL.format(symbols=market_symbol("600519"))
    try:
        a = parse_tencent(get(url)).get("600519", {})
        time.sleep(gap)
        b = parse_tencent(get(url)).get("600519", {})
        return {"stamp_1": a.get("stamp", ""), "stamp_2": b.get("stamp", ""),
                "price_1": a.get("price"), "price_2": b.get("price"),
                "advances": a.get("stamp") != b.get("stamp"),
                "price_changed": a.get("price") != b.get("price")}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}


# ── 渲染 ────────────────────────────────────────────────────────────────────


def render_matrix(results: Sequence[SourceResult], meta: dict) -> str:
    ok = [r for r in results if r.success_rate > 0]
    lines = ["# 价格源可用性矩阵（%s）" % meta.get("generated_at", ""), ""]
    lines.append("| 源 | 成功率 | 中位延迟 | 单批规模 | 收盘价列位 | 行情日期 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in results:
        rate = f"{r.success_rate:.0%}（{sum(a.ok for a in r.attempts)}/{len(r.attempts)}）"
        lat = f"{r.latency_ms:.0f} ms" if r.latency_ms is not None else "—"
        batch = {x["requested"]: x for x in r.batch_probe}
        if isinstance(next(iter(batch or [0])), int):
            scale = " / ".join(f"{k}→{v['returned']}" for k, v in batch.items())
        else:
            scale = str(batch.get("全市场", {}).get("returned", "—"))
        lines.append(f"| {r.name} | {rate} | {lat} | {scale} | {r.close_col} | "
                     f"{'有' if r.date_col.startswith('0 基第 31') else '无'} |")
    lines += ["", "## 明细", ""]
    for r in results:
        lines.append(f"### {r.name}")
        lines.append(f"- 端点：`{r.endpoint}`；延迟={r.latency_ms} ms；成功率={r.success_rate:.0%}")
        for i, a in enumerate(r.attempts, 1):
            lines.append(f"  - 第 {i} 次：{'OK' if a.ok else 'FAIL'} 命中 {a.matched} 只，"
                         f"{a.latency_ms} ms" + (f"，{a.error}" if a.error else ""))
        lines.append(f"- 收盘价：{r.close_col}")
        lines.append(f"- 行情日期：{r.date_col}")
        if r.batch_note:
            lines.append(f"- 批次：{r.batch_note}")
        if r.extra.get("requires_referer"):
            lines.append("- 必需请求头：`Referer: https://finance.sina.com.cn`")
        if r.extra.get("akshare_version"):
            lines.append(f"- akshare 版本：{r.extra['akshare_version']}")
        lines.append("")
    drift = meta.get("tencent_stamp_drift") or {}
    if drift:
        lines.append("## 腾讯字段 30 漂移校验")
        if drift.get("error"):
            lines.append(f"- 校验失败：{drift['error']}")
        else:
            if drift["advances"] and not drift["price_changed"]:
                verdict = "时间戳在动、价格不动 → 是服务器时钟，不能当行情日期"
            elif not drift["advances"] and not drift["price_changed"]:
                verdict = ("两次取到同一时间戳且价格不动 → 是数据侧静态刷新时间，"
                           "不能当行情日期")
            else:
                verdict = "价格在变 → 需人工复核时间戳语义"
            lines.append(f"- {drift['stamp_1']} → {drift['stamp_2']}；"
                         f"价格 {drift['price_1']} → {drift['price_2']}；{verdict}")
    lines.append("")
    failed = [r.name for r in results if r.success_rate == 0]
    part_ok = "、".join(r.name for r in ok) + " 可用" if ok else "无源可用"
    part_fail = "；" + "、".join(failed) + " 不可用" if failed else ""
    lines.append(f"结论：{part_ok}{part_fail}。")
    return "\n".join(lines)


def _meta_now() -> dict:
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _fixtures() -> Dict[str, str]:
    tencent = (
        'v_sh600519="1~贵州茅台~600519~1532.88~1513.00~1518.00~43230~24019~19211~'
        '1532.00~4~1531.00~2~1530.90~1~1530.11~1~1530.10~2~1532.88~1~1532.90~2~'
        '1532.94~3~1532.95~44~1532.98~11~~20261207161442~19.88~1.31~1532.88~'
        '1507.50~1532.88/43230/6585975168~43230~658598~0.35~23.32~~1532.88~'
        '1507.50~1.68~19162.25~19162.25";\n'
        'v_sz000001="1~平安银行~000001~11.52~11.40~11.41~...~20261207161442~'
        '0.12~1.05~11.55~11.38~";'
    )
    sina = (
        'var hq_str_sh600519="贵州茅台,1518.000,1513.000,1532.880,1532.880,1507.500,'
        '1532.000,1532.880,4323007,6585975168.000,400,1532.000,200,1531.000,100,'
        '1530.900,100,1530.110,200,1530.100,129,1532.880,200,1532.900,300,1532.940,'
        '4400,1532.950,1100,1532.980,2026-12-07,15:34:58,00,D|2600|3985488.00";\n'
        'var hq_str_sz000001="平安银行,11.410,11.400,11.520,11.550,11.380,11.510,'
        '11.520,12345678,142000000.000,100,11.510,200,11.500,300,11.490,400,11.480,'
        '500,11.470,100,11.520,200,11.530,300,11.540,400,11.550,500,11.560,'
        '2026-12-07,15:34:58,00";'
    )
    return {"qt.gtimg.cn": tencent, "hq.sinajs.cn": sina}


def run(dry_run: bool = False, attempts: int = 3,
        codes: Sequence[str] = DEFAULT_CODES) -> dict:
    if dry_run:
        get = FakeOpener(_fixtures(), delay=0.002)
        universe: List[str] = []
    else:
        get = http_get
        universe = load_universe()

    results = [probe_tencent(attempts, codes, get=get, universe=universe),
               probe_sina(attempts, codes, get=get, universe=universe)]
    if dry_run:
        res = SourceResult(
            name="akshare stock_zh_a_spot_em", endpoint="东财 push2 全市场快照",
            attempts=[Attempt(ok=False, latency_ms=123.4, matched=0,
                              error="ConnectionError: RemoteDisconnected (dry-run 模拟)")],
            close_col="DataFrame 列名「最新价」", date_col="无行情日期列")
        res.extra["akshare_version"] = "dry-run"
        res.batch_probe = [{"requested": "全市场", "returned": -1, "error": "TRY_LATER"}]
        results.append(res)
        drift = {"stamp_1": "20261207161442", "stamp_2": "20261207161446",
                 "price_1": 1532.88, "price_2": 1532.88,
                 "advances": True, "price_changed": False}
    else:
        results.append(probe_akshare(attempts, codes))
        drift = tencent_stamp_drift(get=get)
    meta = _meta_now()
    meta["dry_run"] = dry_run
    meta["attempts"] = attempts
    meta["codes"] = list(codes)
    meta["tencent_stamp_drift"] = drift
    rows = []
    for r in results:
        row = dict(r.__dict__)
        row["attempts"] = [a.__dict__ for a in r.attempts]
        row["success_rate"] = round(r.success_rate, 3)
        row["latency_ms"] = r.latency_ms
        rows.append(row)
    return {"meta": meta, "results": rows,
            "matrix": render_matrix(results, meta)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="价格源可用性矩阵探测（只读）")
    ap.add_argument("--dry-run", action="store_true", help="离线夹具，不联网")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--json", action="store_true", help="输出 JSON 而非 markdown")
    ap.add_argument("--codes", default=",".join(DEFAULT_CODES))
    args = ap.parse_args(argv)
    codes = [c.strip() for c in args.codes.split(",") if c.strip()]
    payload = run(dry_run=args.dry_run, attempts=args.attempts, codes=codes)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(payload["matrix"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
