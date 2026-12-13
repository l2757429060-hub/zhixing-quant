"""scripts/consensus_weight_derive.py — consensus 权重可推导性预演（q-627 / b-511）。

背景：b-504（q-620）确认台账链路 0 处写 ``weight``，但下游判据要「权重」。本脚本只回答
**「如果按 1/入选数 推导，能不能自洽」**，不改台账、不改判据、不碰生产：

- 逐条 record：``weight_i = 1/N``（N=该条入选只数），核 ``Σ weight = 1``（容差 1e-9）；
- 条目**没有** weight → 记 ``DERIVED``（推导值可用，但这是补写前的降级态）；
- 条目有 weight 且与 1/N 相对差 > 1e-6 → ``MISMATCH``（报 code 与相对差）；
- 任何一条 Σ 偏离 > 1e-9 → ``FAIL``；
- 台账不存在 / 读不出 → ``NOT_READY``，退出码 3。

只读：不打开写句柄，跑前跑后台账 sha256 必须一致（脚本自己核）。

用法::

    .venv\\Scripts\\python.exe scripts\\consensus_weight_derive.py
    .venv\\Scripts\\python.exe scripts\\consensus_weight_derive.py --ledger data\\reports\\paper_ledger\\paper_ledger.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUM_TOL = 1e-9           # Σ weight 的容差（accept 钉死）
REL_TOL = 1e-6           # 单票 weight 与 1/N 的相对差容差（accept 钉死）
DEFAULT_LEDGERS = (
    PROJECT_ROOT / "reports" / "paper_ledger_2026.json",
    PROJECT_ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json",
)
DEFAULT_MD = PROJECT_ROOT / "reports" / "consensus_weight_derive_2026.md"

RC_OK, RC_BAD, RC_NOT_READY = 0, 1, 3


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive_record(record: dict[str, Any], sum_tol: float = SUM_TOL,
                  rel_tol: float = REL_TOL) -> dict[str, Any]:
    """单条 record：按 1/N 推权重并校验。返回 {status, n, target, sum, rows, ...}。

    ``rows`` 逐只：code / given / derived / rel_diff / code_tag（OK|DERIVED|MISMATCH）。
    """
    picks = record.get("picks") or []
    n = len(picks)
    if n == 0:
        return {"status": "FAIL", "reason": "无入选条目，1/N 无定义", "n": 0,
                "target": None, "sum": None, "rows": []}
    target = 1.0 / n
    rows: list[dict[str, Any]] = []
    n_mismatch = 0
    missing = 0
    for p in picks:
        code = str(p.get("code", "?"))
        given = p.get("weight")
        if given is None:
            missing += 1
            rows.append({"code": code, "given": None, "derived": target,
                         "rel_diff": None, "tag": "DERIVED"})
            continue
        try:
            g = float(given)
        except (TypeError, ValueError):
            n_mismatch += 1
            rows.append({"code": code, "given": None, "raw": given, "derived": target,
                         "rel_diff": None, "tag": "MISMATCH"})
            continue
        rel = abs(g - target) / target
        tag = "OK" if rel <= rel_tol else "MISMATCH"
        if tag == "MISMATCH":
            n_mismatch += 1
        rows.append({"code": code, "given": g, "derived": target,
                     "rel_diff": rel, "tag": tag})
    total = float(sum(r["derived"] if r["given"] is None else r["given"] for r in rows))
    if abs(total - 1.0) > sum_tol:
        status = "FAIL"
    elif n_mismatch:
        status = "MISMATCH"
    elif missing:
        status = "DERIVED"
    else:
        status = "PASS"
    return {"status": status, "n": n, "target": target, "sum": total,
            "n_missing": missing, "n_mismatch": n_mismatch,
            "sum_diff": total - 1.0, "rows": rows}


def load_ledger(path: Path) -> dict[str, Any] | None:
    """读台账；不存在/坏 JSON 返回 None（调用方判 NOT_READY，不抛）。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run(ledgers: Sequence[Path] = DEFAULT_LEDGERS) -> dict[str, Any]:
    out: list[dict[str, Any]] = []
    for path in ledgers:
        data = load_ledger(path)
        if data is None:
            out.append({"ledger": str(path), "ok": False, "reason": "台账不存在或读不出",
                        "records": []})
            continue
        records = data.get("records") or []
        rows = []
        for i, rec in enumerate(records):
            d = derive_record(rec)
            rows.append({"index": i, "kind": rec.get("kind"),
                         "signal_date": rec.get("signal_date"), **d})
        out.append({"ledger": str(path), "ok": True, "n_records": len(records),
                    "records": rows})
    return {"ledgers": out}


def overall_rc(payload: dict[str, Any]) -> int:
    if all(not lg["ok"] for lg in payload["ledgers"]):
        return RC_NOT_READY
    for lg in payload["ledgers"]:
        for r in lg["records"]:
            if r["status"] in ("FAIL", "MISMATCH"):
                return RC_BAD
    return RC_OK


def render(payload: dict[str, Any], before: dict[str, str], after: dict[str, str]) -> str:
    lines = [
        "# consensus 权重可推导性预演（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts\\consensus_weight_derive.py`",
        f"> 判据：weight_i = 1/N；Σ weight 容差 {SUM_TOL:.0e}；单票相对差容差 {REL_TOL:.0e}",
        "> 只读：不改台账、不改判据、不碰 `strategy/`；`promotion_allowed=false`",
        "",
        "## 结论",
        "",
    ]
    rc = overall_rc(payload)
    lines.append(f"- 总判：**{'PASS' if rc == RC_OK else ('FAIL/MISMATCH' if rc == RC_BAD else 'NOT_READY')}**"
                 f"（rc={rc}）")
    for lg in payload["ledgers"]:
        if not lg["ok"]:
            lines.append(f"- `{lg['ledger']}`：{lg['reason']} → 跳过")
            continue
        n = lg["n_records"]
        ok = sum(1 for r in lg["records"] if r["status"] in ("PASS", "DERIVED"))
        lines.append(f"- `{lg['ledger']}`：{n} 条 record，{ok} 条可直接推权重")
    lines += ["", "## 逐条明细", "",
              "| 台账 | # | kind | signal_date | N | 1/N | Σ weight | 差值 | 缺 weight | 状态 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for lg in payload["ledgers"]:
        if not lg["ok"]:
            continue
        for r in lg["records"]:
            tgt = "—" if r["target"] is None else f"{r['target']:.6f}"
            tot = "—" if r["sum"] is None else f"{r['sum']:.12f}"
            dif = "—" if r.get("sum_diff") is None else f"{r['sum_diff']:+.1e}"
            lines.append(f"| {Path(lg['ledger']).name} | {r['index']} | {r['kind']} | "
                         f"{r['signal_date']} | {r['n']} | {tgt} | {tot} | {dif} | "
                         f"{r.get('n_missing', 0)} | {r['status']} |")
    lines += ["", "## 与 1/N 不一致的单票（若台账里已写 weight）", ""]
    any_rows = False
    for lg in payload["ledgers"]:
        if not lg["ok"]:
            continue
        for r in lg["records"]:
            for row in r["rows"]:
                if row["tag"] == "MISMATCH":
                    any_rows = True
                    lines.append(f"- `{Path(lg['ledger']).name}` #{r['index']} {row['code']}："
                                 f"given={row['given']}、1/N={row['derived']:.6f}、"
                                 f"相对差={row['rel_diff']}")
    if not any_rows:
        lines.append("- 无（当前台账 0 处写 weight，全部按 DERIVED 口径）")
    lines += ["", "## 只读校验", "",
              "| 台账 | sha256 跑前 | sha256 跑后 | 一致 |", "|---|---|---|---|"]
    for lg in payload["ledgers"]:
        name = Path(lg["ledger"]).name
        lines.append(f"| {name} | {before.get(name, '—')[:16]} | {after.get(name, '—')[:16]} | "
                     f"{'是' if before.get(name) == after.get(name) else '否'} |")
    lines += ["", "## 说明",
              "- 本脚本只回答「按 1/入选数 能否自洽」，**不主张**把 weight 写进台账；"
              "补写 vs 判据删权重两条路径的代价见 `reports/consensus_weight_gap_2026.md`（b-504）。",
              "- `DERIVED` = 台账无 weight、用 1/N 推导；`MISMATCH` = 已有 weight 与 1/N 相对差 >1e-6；"
              "`FAIL` = Σ 偏离 >1e-9；三种都不是「已把台账补好」。", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="consensus weight 可推导性预演（只读）")
    ap.add_argument("--ledger", action="append", default=None,
                    help="可重复；缺省扫默认两份台账")
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    paths = [Path(p) for p in (a.ledger or DEFAULT_LEDGERS)]
    before = {p.name: sha256(p) for p in paths if Path(p).exists()}
    payload = run(paths)
    after = {p.name: sha256(p) for p in paths if Path(p).exists()}

    md_path = Path(a.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload, before, after), encoding="utf-8")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                    encoding="utf-8")

    rc = overall_rc(payload)
    for lg in payload["ledgers"]:
        if not lg["ok"]:
            print(f"NOT_READY {lg['ledger']}｜{lg['reason']}")
            continue
        print(f"{Path(lg['ledger']).name}｜{lg['n_records']} 条")
        for r in lg["records"]:
            print(f"  #{r['index']} {r['kind']} {r['signal_date']} N={r['n']} "
                  f"Σ={r['sum']:.12f} 差={r['sum_diff']:+.1e} {r['status']}")
    print(f"rc={rc}｜md={md_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
