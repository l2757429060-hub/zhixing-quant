"""picks 换手可推导器（q-782，只读）：从连续两份 picks 推导双边换手，校后一份自报值。

为什么需要：
    `strategy_lab/sidechain_runner.py` 在每份 picks 的 `reconciliation.turnover_vs_prev`
    里自报「与上一份有效名单的双边换手」，口径是
    `len(当前名单 ^ 上一份名单) / max(1, len(上一份名单))`；
    而注释与文档又说「与 parity.compare 同口径」，但 `parity.py` 的分母是固定 `top_n=30`。
    两处口径只有在名单满 30 名时才等价——目前 lab 基线每期只有 5~8 名，分母不同会让
    同一个对称差读出完全不同的换手（2/7=0.2857 vs 2/30=0.0667）。
    自报值此前没有任何独立核对手段：错了只会被当成 alpha 或成本口径的一部分继承下去。

本脚本补的是**产物口径**：只读两份已经落盘的 picks JSON，按名单集合差自己算一遍换手，
再跟后一份的自报值比。不跑引擎、不 import strategy_lab、不改 strategy/。

口径：
    * 名单键：条目里 `code` 优先；两侧都只有 `name` 才退回按 name；一侧 code 一侧 name
      属于键口径不同，判不了（rc=2）。
    * 双边换手 = |上期名单 ^ 本期名单| / 分母。分母可选
      `prev`（默认，= 上一份名单数，sidechain_runner 口径）、`cur`、`min`、`max`、
      `top_n`（= `--top-n`，parity.py 口径）。分母是几、分子是几都必须打出来。
    * 自报值取后一份的 `reconciliation.turnover_vs_prev`（缺失/为 null 即判不了）。
    * 相符判定留 4 位小数容差（自报值 `round(..., 4)`，默认 `--tol 1e-4`）。

rc：
    * 0：推导值与自报值相符（|差| <= tol）。
    * 1：不符——点名推导值与自报值，并给出分子/分母。
    * 2：判不了——文件缺失/坏 JSON/空名单/非 ok 状态/不同源（exp 不同、日期逆序、
      自报 prev_picks_date 与上期 trade_date 不一致）/自报值缺失/键口径不同。

用法：
    python ops/picks_turnover.py --prev <上期.json> --cur <本期.json>
    python ops/picks_turnover.py --exp _baseline --date 2026-12-04
    python ops/picks_turnover.py --scan --root reports/strategy_lab/sidechain/_baseline \\
        --md-out reports/picks_turnover_verify.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXIT_MATCH, EXIT_MISMATCH, EXIT_UNDECIDABLE = 0, 1, 2
DEFAULT_TOL = 1e-4
DEFAULT_ROOT = PROJECT_ROOT / "reports" / "strategy_lab" / "sidechain"
DENOMINATORS = ("prev", "cur", "min", "max", "top_n")
LIST_KEYS = ("top", "picks", "selections")

VERDICT = {EXIT_MATCH: "MATCH", EXIT_MISMATCH: "MISMATCH", EXIT_UNDECIDABLE: "UNAVAILABLE"}


class PicksError(Exception):
    """输入不可读 / 不符合约定。code 直接进报告。"""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _load(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PicksError("MISSING_FILE", f"{path} 读不到：{exc}") from exc
    except ValueError as exc:
        raise PicksError("BAD_JSON", f"{path} 不是合法 JSON：{exc}") from exc
    if not isinstance(doc, dict):
        raise PicksError("BAD_SCHEMA", f"{path} 顶层不是对象")
    return doc


def _rows(doc: dict[str, Any], path: Path) -> tuple[str, list[dict[str, Any]]]:
    for key in LIST_KEYS:
        val = doc.get(key)
        if isinstance(val, list):
            return key, val
    raise PicksError("NO_LIST", f"{path} 里没有 top/picks/selections 列表")


def _status_ok(doc: dict[str, Any]) -> bool:
    return str(doc.get("status", "ok")).lower() == "ok"


def load_picks(path: Path) -> dict[str, Any]:
    """读一份 picks，返回名单键集合与自报字段；不写盘。"""
    doc = _load(path)
    list_key, rows = _rows(doc, path)
    items = [r for r in rows if isinstance(r, dict)]
    if not items:
        raise PicksError("EMPTY_LIST", f"{path} 的 {list_key} 为空（{len(rows)} 行）")

    codes, names = [], []
    for row in items:
        code, name = row.get("code"), row.get("name")
        if isinstance(code, str) and code.strip():
            codes.append(code.strip())
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    if len(codes) == len(items):
        kind, keys = "code", codes
    elif not codes and len(names) == len(items):
        kind, keys = "name", names
    else:
        raise PicksError("MIXED_KEYS", f"{path} 部分条目有 code 部分没有，键口径不齐")

    recon = doc.get("reconciliation")
    reported = recon.get("turnover_vs_prev") if isinstance(recon, dict) else None
    prev_date = recon.get("prev_picks_date") if isinstance(recon, dict) else None
    return {
        "path": str(path),
        "exp": doc.get("exp"),
        "schema": doc.get("schema"),
        "status": str(doc.get("status", "ok")),
        "status_ok": _status_ok(doc),
        "trade_date": str(doc.get("trade_date") or ""),
        "key_kind": kind,
        "codes": keys,
        "n": len(keys),
        "reported": reported if isinstance(reported, (int, float)) else None,
        "reported_raw": reported,
        "prev_picks_date": str(prev_date) if prev_date else None,
    }


class ValueRule(Exception):
    """参数/口径不合法。"""


def derive(prev_codes: Sequence[str], cur_codes: Sequence[str],
           denominator: str = "prev", top_n: int = 30) -> dict[str, Any]:
    """双边换手 = 对称差条数 / 分母；返回分子/分母/值，供报告逐项复算。"""
    if denominator not in DENOMINATORS:
        raise ValueRule(f"未知分母口径：{denominator}")
    prev_set, cur_set = set(prev_codes), set(cur_codes)
    diff = prev_set ^ cur_set
    if denominator == "prev":
        den = len(prev_set)
    elif denominator == "cur":
        den = len(cur_set)
    elif denominator == "min":
        den = min(len(prev_set), len(cur_set))
    elif denominator == "max":
        den = max(len(prev_set), len(cur_set))
    else:
        den = top_n
    den = max(1, den)
    return {
        "numerator": len(diff),
        "denominator": den,
        "denominator_mode": denominator,
        "value": len(diff) / den,
        "entered": sorted(cur_set - prev_set),
        "left": sorted(prev_set - cur_set),
    }


def verify_pair(prev_path: Path, cur_path: Path, denominator: str = "prev",
                top_n: int = 30, tol: float = DEFAULT_TOL) -> dict[str, Any]:
    """比对一对相邻 picks，返回完整结果（含 rc）。"""
    result: dict[str, Any] = {
        "prev_path": str(prev_path),
        "cur_path": str(cur_path),
        "denominator_mode": denominator,
        "top_n": top_n,
        "tol": tol,
        "rc": EXIT_UNDECIDABLE,
        "reason": "",
    }
    try:
        prev = load_picks(prev_path)
        cur = load_picks(cur_path)
    except PicksError as exc:
        result.update(code=exc.code, reason=exc.detail)
        return result

    result["prev"], result["cur"] = prev, cur

    # 不同源：只在能确定时判死；缺 status != ok 同样判不了
    for side, doc in (("上期", prev), ("本期", cur)):
        if not doc["status_ok"]:
            result["reason"] = f"{side} status={doc['status']}，不是 ok，名单不可信"
            return result
    if prev["exp"] != cur["exp"]:
        result["reason"] = f"exp 不同源：上期 {prev['exp']!r} vs 本期 {cur['exp']!r}"
        return result
    if prev["key_kind"] != cur["key_kind"]:
        result["reason"] = (f"键口径不同：上期按 {prev['key_kind']}、本期按 {cur['key_kind']}")
        return result
    if not (prev["trade_date"] and cur["trade_date"] and prev["trade_date"] < cur["trade_date"]):
        result["reason"] = (f"日期不是上期<本期：{prev['trade_date'] or '?'} vs "
                            f"{cur['trade_date'] or '?'}")
        return result
    if cur["prev_picks_date"] and cur["prev_picks_date"] != prev["trade_date"]:
        result["reason"] = (f"本期自报 prev_picks_date={cur['prev_picks_date']}，"
                            f"与上期 trade_date={prev['trade_date']} 不一致")
        return result

    try:
        derived = derive(prev["codes"], cur["codes"], denominator, top_n)
    except ValueRule as exc:
        result.update(code="BAD_DENOMINATOR", reason=str(exc))
        return result
    result["derived"] = derived

    if cur["reported"] is None:
        result.update(code="NO_SELF_REPORT",
                      reason=f"本期自报 turnover_vs_prev={cur['reported_raw']!r}，无可比值")
        return result

    diff = derived["value"] - float(cur["reported"])
    result["reported"] = float(cur["reported"])
    result["diff"] = diff
    if abs(diff) <= tol:
        result.update(rc=EXIT_MATCH, reason="相符（在 4 位小数容差内）")
    else:
        result.update(rc=EXIT_MISMATCH,
                      reason=(f"不符：推导 {derived['value']:.4f} "
                              f"({derived['numerator']}/{derived['denominator']}) vs "
                              f"自报 {float(cur['reported']):.4f}，差 {diff:+.4f}"))
    return result


def scan_dir(root: Path, pattern: str = "picks_*.json", denominator: str = "prev",
             top_n: int = 30, tol: float = DEFAULT_TOL) -> list[dict[str, Any]]:
    """按文件名日期顺序，逐对相邻 ok picks 核验。"""
    files = sorted(p for p in root.glob(pattern) if p.is_file())
    docs = []
    for path in files:
        try:
            doc = load_picks(path)
        except PicksError:
            continue
        if doc["status_ok"]:
            docs.append((path, doc))
    return [verify_pair(docs[i - 1][0], docs[i][0], denominator, top_n, tol)
            for i in range(1, len(docs))]


def _fmt(result: dict[str, Any]) -> str:
    prev = result.get("prev") or {}
    cur = result.get("cur") or {}
    left = prev.get("trade_date") or Path(result["prev_path"]).name
    right = cur.get("trade_date") or Path(result["cur_path"]).name
    lines = [
        f"[{VERDICT[result['rc']]}] {left} -> {right}"
        f"｜N 上期={prev.get('n', '?')} 本期={cur.get('n', '?')}"
        f"｜分母={result['denominator_mode']}"
    ]
    derived = result.get("derived")
    if derived:
        lines.append(
            f"  推导 {derived['value']:.4f} = {derived['numerator']}/{derived['denominator']}"
            f"（进 {len(derived['entered'])} 出 {len(derived['left'])}）"
            f"｜自报 {result.get('reported', 'n/a')}"
            f"｜差 {result.get('diff', 0.0):+.4f}（tol {result['tol']:g}）"
        )
    lines.append(f"  判定：{result['reason']}")
    return "\n".join(lines)


def render_md(results: list[dict[str, Any]], denominator: str, top_n: int,
              tol: float = DEFAULT_TOL) -> str:
    ok = sum(1 for r in results if r["rc"] == EXIT_MATCH)
    bad = sum(1 for r in results if r["rc"] == EXIT_MISMATCH)
    junk = sum(1 for r in results if r["rc"] == EXIT_UNDECIDABLE)
    lines = [
        "# picks 换手自报值可推导性核验（q-782）",
        "",
        "> 自动生成，勿手改。重跑：`python ops/picks_turnover.py --scan \\",
        ">   --root reports/strategy_lab/sidechain/_baseline "
        "--md-out reports/picks_turnover_verify.md`",
        "",
        f"口径：双边换手 = |上期名单 ^ 本期名单| / 分母（本次分母 = `{denominator}`，"
        f"`top_n={top_n}`）；自报值取后一份 `reconciliation.turnover_vs_prev`；"
        f"容差 {tol:g}（4 位小数）。",
        "",
        f"## 总计：{ok} 相符 / {bad} 不符 / {junk} 判不了（共 {len(results)} 对）",
        "",
        "| 上期 | 本期 | N 上期/本期 | 对称差 | 分母 | 推导 | 自报 | 差 | 判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        prev, cur = r.get("prev") or {}, r.get("cur") or {}
        d = r.get("derived") or {}
        rep = r.get("reported")
        diff = r.get("diff")
        lines.append(
            f"| {prev.get('trade_date', '?')} | {cur.get('trade_date', '?')} "
            f"| {prev.get('n', '?')}/{cur.get('n', '?')} "
            f"| {d.get('numerator', '-')} "
            f"| {d.get('denominator', '-')} "
            f"| {d.get('value', 0):.4f} "
            f"| {'—' if rep is None else f'{rep:.4f}'} "
            f"| {'—' if diff is None else f'{diff:+.4f}'} "
            f"| {VERDICT[r['rc']]} |"
        )
    lines.append("")
    return "\n".join(lines)


def _auto_pair(exp: str, root: Path, date: str | None) -> tuple[Path, Path]:
    files = sorted(root.glob(f"{exp}/picks_*.json"))
    ok = []
    for path in files:
        try:
            if load_picks(path)["status_ok"]:
                ok.append(path)
        except PicksError:
            continue
    if not ok:
        raise PicksError("NO_PICKS", f"{root / exp} 下没有 status=ok 的 picks")
    if date:
        cur = [p for p in ok if date.replace("-", "") in p.name]
        if not cur:
            raise PicksError("NO_PICKS", f"{exp} 没有 {date} 的 ok picks")
        idx = ok.index(cur[-1])
    else:
        idx = len(ok) - 1
    if idx == 0:
        raise PicksError("NO_PREV", f"{ok[idx].name} 之前没有可比的 ok picks（缺上期）")
    return ok[idx - 1], ok[idx]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="picks 双边换手可推导器（只读）")
    ap.add_argument("--prev", help="上期 picks JSON")
    ap.add_argument("--cur", help="本期 picks JSON")
    ap.add_argument("--exp", help="按实验名自动取最近两份（如 _baseline）")
    ap.add_argument("--date", help="配合 --exp 指定本期日期（YYYY-MM-DD 或 YYYYMMDD）")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="sidechain 根目录")
    ap.add_argument("--denominator", default="prev", choices=DENOMINATORS,
                    help="分母口径：prev(默认，sidechain 口径)/cur/min/max/top_n(parity 口径)")
    ap.add_argument("--top-n", type=int, default=30, help="denominator=top_n 时的分母")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL, help="相符容差")
    ap.add_argument("--scan", action="store_true", help="扫目录内全部相邻 ok picks")
    ap.add_argument("--md-out", help="把结果写成 markdown 报告")
    ap.add_argument("--json-out", help="把结果写成 JSON")
    args = ap.parse_args(argv)

    root = Path(args.root)
    try:
        if args.scan:
            results = scan_dir(root, denominator=args.denominator, top_n=args.top_n,
                               tol=args.tol)
            if not results:
                print("UNAVAILABLE: 目录内不足两份 ok picks")
                return EXIT_UNDECIDABLE
        elif args.exp:
            prev_path, cur_path = _auto_pair(args.exp, root, args.date)
            results = [verify_pair(prev_path, cur_path, args.denominator, args.top_n, args.tol)]
        elif args.prev and args.cur:
            results = [verify_pair(Path(args.prev), Path(args.cur), args.denominator,
                                   args.top_n, args.tol)]
        else:
            ap.error("要么给 --prev/--cur，要么给 --exp，要么 --scan")
            return EXIT_UNDECIDABLE
    except PicksError as exc:
        print(f"UNAVAILABLE {exc.code}: {exc.detail}")
        return EXIT_UNDECIDABLE

    for r in results:
        print(_fmt(r))
    print(f"合计 {len(results)} 对｜相符 {sum(r['rc'] == 0 for r in results)}"
          f"｜不符 {sum(r['rc'] == 1 for r in results)}"
          f"｜判不了 {sum(r['rc'] == 2 for r in results)}")

    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(
            render_md(results, args.denominator, args.top_n, args.tol), encoding="utf-8")
        print(f"写入 {args.md_out}")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps({"denominator": args.denominator, "top_n": args.top_n,
                        "results": results}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"写入 {args.json_out}")

    # 多对时：任一不符 rc=1；否则全部判不了才 2
    if any(r["rc"] == EXIT_MISMATCH for r in results):
        return EXIT_MISMATCH
    if any(r["rc"] == EXIT_MATCH for r in results):
        return EXIT_MATCH
    return EXIT_UNDECIDABLE


if __name__ == "__main__":
    sys.exit(main())
