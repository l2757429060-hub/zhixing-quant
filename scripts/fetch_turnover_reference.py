#!/usr/bin/env python
"""抓取换手拆解所需的静态参考数据：行业 / 总市值 / PE / PB。

为什么单独拿这份数据：`data/industry_map.json` 里只有「沪市主板/深市主板/创业板/科创板」
四个板块名（134 只），没有行业分类，无法支撑「行业轮动」这一块拆解。
百度股市通接口在本机被反爬（ResultCode=10003）；东方财富排行榜接口可用，
但整表翻页（60 页）会在第 10 页左右被限频，所以改用**批量快照**接口
`ulist.np/get`：一次 50 个 secid，300 只股票池只要 6 次请求。
字段：`f100`＝所属行业、`f20`＝总市值（元）、`f9`＝市盈率(动)、`f23`＝市净率。

注意：本机存在 DOUBAO_OFFICE_*_PROXY 环境代理，requests 默认 trust_env=True 会被
代理截断（RemoteDisconnected），必须 `session.trust_env = False`——与
`utils/tdx_fetcher.py::_http_session` 保持同一处理。

口径与限制（写进报告，不许假装是 PIT）：
- **行业是「当前」行业**，不是历史时点行业；行业归属对 A 股相对稳定，这里当静态代理。
- 市值/PE/PB 也是抓取当日快照；历史时点值用价格折算：
  市值_t ≈ 市值_now × close_t/close_now，EP_t ≈ EP_now × close_now/close_t。
  等于假设股本与 EPS 在窗口内不变——对 20 个月窗口可接受，报告里要标注。

产出：`data/turnover_decomp_reference.json`
用法::

    .venv\\Scripts\\python.exe scripts\\fetch_turnover_reference.py [--refresh]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HERE = Path(__file__).resolve().parent
OUT = PROJECT_ROOT / "data" / "turnover_decomp_reference.json"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Referer": "https://quote.eastmoney.com/",
}
URL = ("https://push2.eastmoney.com/api/qt/ulist.np/get?secids={secids}"
       "&fields=f12,f14,f100,f20,f9,f23&fltt=2&invt=2")
CHUNK = 50
SLEEP = 1.2


def secid(code: str) -> str:
    """东财 secid：沪市(60/68/90) 前缀 1，其余前缀 0。"""
    return f"1.{code}" if code[:2] in ("60", "68", "90") else f"0.{code}"


def _num(value) -> float | None:
    return value if isinstance(value, (int, float)) else None


def fetch_batch(codes: list[str]) -> dict[str, dict]:
    """按 50 只一批拉快照，返回 {code: {...}}；单批失败重试一次。"""
    import requests  # 局部导入：不抓数据时模块可离线 import

    session = requests.Session()
    session.trust_env = False  # 绕开本机 DOUBAO_OFFICE_*_PROXY
    items: dict[str, dict] = {}
    for start in range(0, len(codes), CHUNK):
        chunk = codes[start:start + CHUNK]
        url = URL.format(secids=",".join(secid(c) for c in chunk))
        rows = None
        for attempt in (1, 2):
            try:
                resp = session.get(url, headers=HEADERS, timeout=15)
                rows = (resp.json().get("data") or {}).get("diff") or []
                break
            except Exception as exc:  # noqa: BLE001 - 只记录原因，不吞异常
                print(f"  批 {start}-{start + len(chunk)} 第 {attempt} 次失败："
                      f"{type(exc).__name__}: {exc}", flush=True)
                time.sleep(3.0)
        if rows is None:
            continue
        for row in rows:
            code = str(row.get("f12") or "")
            if not code:
                continue
            items[code] = {
                "code": code,
                "name": row.get("f14") or "",
                "industry": (row.get("f100") or "").strip(),
                "mcap_yuan": _num(row.get("f20")),
                "pe": _num(row.get("f9")),
                "pb": _num(row.get("f23")),
            }
        print(f"  批 {start // CHUNK + 1}：{len(rows)} 只｜累计 {len(items)}/{len(codes)}",
              flush=True)
        time.sleep(SLEEP)
    return items


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="抓行业/市值/估值参考数据")
    parser.add_argument("--refresh", action="store_true", help="忽略已有文件重新抓")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)

    from scripts import oos_validate as ov

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    if OUT.exists() and not args.refresh:
        old = json.loads(OUT.read_text(encoding="utf-8"))
        covered = set((old.get("items") or {}).keys()) & set(codes)
        if len(covered) >= len(codes) * 0.9:
            print(f"已存在 {OUT}（覆盖 {len(covered)}/{len(codes)}，抓取于 "
                  f"{old.get('fetched_at')}）；要重抓加 --refresh", flush=True)
            return 0
        print(f"已有文件只覆盖 {len(covered)}/{len(codes)}，补抓...", flush=True)

    print(f"回测股票池 {len(codes)} 只；按 {CHUNK} 只一批拉东财快照...", flush=True)
    items = fetch_batch(list(codes))
    missing = sorted(set(codes) - set(items))
    industries = sorted({v["industry"] for v in items.values() if v["industry"]})
    payload = {
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "eastmoney push2 ulist.np (f100 行业 / f20 总市值 / f9 PE / f23 PB)",
        "point_in_time": False,
        "note": ("行业与市值/估值均为抓取当日快照，非历史时点值；历史折算见模块注释。"
                 "data/industry_map.json 只有板块名，故另建本文件，未改动 data/。"),
        "universe_n": len(codes),
        "n_items": len(items),
        "n_industries": len(industries),
        "industries": industries,
        "missing": missing,
        "items": items,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {OUT}｜{len(items)}/{len(codes)} 只｜{len(industries)} 个行业｜"
          f"缺失 {len(missing)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
