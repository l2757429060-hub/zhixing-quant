"""名单指纹落盘：同一信号日每份生产归档一份可复算指纹（q-506）。

问题：12-04 有 9 个生产归档（18:20~20:40，另 4 个夹具档被排除），top30 名单逐档不同，
`find_source_archive` 取「当日最新生产档」——快照事后想复现「为什么是这 30 只」，
只落 `source_archive` 不够，还要把名单序列与折算集合一起落盘。

口径（事先写死，写进报告）：
1. 归档筛选与 `pipeline/forward_ledger.find_source_archive`（q-279）一致：
   目录名 `<date>_` 开头、存在 selection.json、`stats.guards_skipped` 不为真、非 synthetic，
   不可读按不可用；同日按目录名倒序，`production[0]` 即「实际取档」。
2. 指纹覆盖三元组：
   - `source_archive`：归档目录名（run_id）；
   - `top_k`：前 30 名的 code 序列 + 逐位 composite_score，保持原顺序（同分并列段不重排）；
   - `folds`：全表中被 ai_veto×0.3 / industry_overweight×0.7 折算过的 code 集合
     （ScoreStage 的 ai_boost×1.2 一并记录，12-04 命中 0）。
3. sha256 的输入是 canonical JSON（sort_keys=True、separators=(",",":")、UTF-8、allow_nan=False）；
   composite 统一 round 到 6 位后转 float，同一份 selection.json 两次算出的 sha 必须一致。
4. 除 `archive_sha256` 外另算 `roster_sha256`（只含 top_k 的 (code, composite) 序列，不含 run_id/折算集合），
   用来区分「只是换了次跑」与「名单本身变了」。
5. 只读：不写台账、不改归档、不碰 `strategy/` 与生产参数；promotion_allowed=false。

运行：
    python scripts/roster_fingerprint.py --date 2026-12-04
    python scripts/roster_fingerprint.py --date 2026-12-04 --top-k 30 --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data"
DEFAULT_OUT = ROOT / "reports" / "roster_fingerprint_2026.md"
TOP_K = 30
SCORE_DECIMALS = 6
SCORE_TOL = 1e-9
# pipeline/stages.py ScoreStage 的折算系数（顺序也是报告里的展示顺序）
FOLDS = (
    ("ai_veto", 0.3),
    ("industry_overweight", 0.7),
    ("ai_boost", 1.2),
)


# ------------------------------------------------------------------ 读盘
def _score(value: Any) -> float | None:
    """composite 归一：None 保持 None，数字统一 round 到 6 位再转 float（int 20 → 20.0）。"""
    if value is None:
        return None
    return float(round(float(value), SCORE_DECIMALS))


def _skip_reason(path: Path) -> str:
    """归档不能当生产来源的原因；空串表示可用。与 forward_ledger._archive_skip_reason 同口径。"""
    try:
        payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — 读不出按不可用，不赌它是生产
        return f"unreadable: {type(exc).__name__}"
    stats = payload.get("stats") or {}
    if stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or meta.get("synthetic") is True:
        return "synthetic"
    return ""


def scan_archives(data_dir: Path, trade_date: str) -> tuple[list[Path], list[tuple[str, str]]]:
    """当日归档按目录名倒序扫描 → ``(生产归档列表, [(被跳过的目录名, 原因)])``。"""
    base = Path(data_dir) / "reports" / "selections"
    if not base.is_dir():
        return [], []
    prefix = f"{trade_date}_"
    candidates = sorted(
        (p for p in base.iterdir()
         if p.is_dir() and p.name.startswith(prefix) and (p / "selection.json").is_file()),
        key=lambda p: p.name,
        reverse=True,
    )
    production: list[Path] = []
    skipped: list[tuple[str, str]] = []
    for p in candidates:
        reason = _skip_reason(p)
        if reason:
            skipped.append((p.name, reason))
        else:
            production.append(p)
    return production, skipped


def load_archive(path: Path) -> dict[str, Any]:
    """把 selection.json 收成「指纹要用的最小视图」：全表 (code, score, flags) + 元信息。"""
    payload = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    meta = payload.get("evaluation_metadata") or {}
    stats = payload.get("stats") or {}
    rows = [{
        "code": str(item.get("code") or ""),
        "score": _score(item.get("composite_score")),
        "flags": {flag: bool(item.get(flag)) for flag, _ in FOLDS},
    } for item in (payload.get("consensus") or []) if isinstance(item, dict)]
    return {
        "run_id": path.name,
        "path": str(path),
        "signal_date": meta.get("signal_date"),
        "guards_skipped": bool(stats.get("guards_skipped")),
        "n_roster": len(rows),
        "rows": rows,
    }


# ------------------------------------------------------------------ 指纹
def canonical_dumps(obj: Any) -> str:
    """稳定序列化：排序键、紧凑分隔、UTF-8 中文不转义、NaN 直接报错。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def sha256_of(obj: Any) -> str:
    return hashlib.sha256(canonical_dumps(obj).encode("utf-8")).hexdigest()


def build_components(archive: dict[str, Any], top_k: int = TOP_K) -> dict[str, Any]:
    """三元组的落盘形态 + 每个折算集合的 code 清单（排序后，便于人读/比对）。"""
    rows = archive["rows"][:top_k]
    folds = {
        flag: sorted({r["code"] for r in archive["rows"] if r["flags"].get(flag)})
        for flag, _ in FOLDS
    }
    top_k_view = [{"code": r["code"], "composite_score": r["score"]} for r in rows]
    return {
        "source_archive": archive["run_id"],
        "signal_date": archive["signal_date"],
        "top_k": top_k_view,
        "folds": folds,
        "top_k_size": len(top_k_view),
        "n_roster": archive["n_roster"],
    }


def fingerprints(components: dict[str, Any]) -> dict[str, str]:
    """archive 指纹覆盖三元组；roster 指纹只看 top_k 的 (code, composite) 序列。"""
    return {
        "archive_sha256": sha256_of({
            "source_archive": components["source_archive"],
            "signal_date": components["signal_date"],
            "top_k": components["top_k"],
            "folds": components["folds"],
        }),
        "roster_sha256": sha256_of({"top_k": components["top_k"]}),
    }


def boundary(archive: dict[str, Any], top_k: int = TOP_K) -> dict[str, Any]:
    """第 top_k 名的分数与同分并列段——名单能复算到「哪几名」的边界。"""
    rows = archive["rows"]
    if len(rows) < top_k:
        return {"kth_score": None, "tie_block_size": len(rows),
                "tie_block_range": [0, max(len(rows) - 1, 0)], "n_below_in_tie": 0}
    kth = rows[top_k - 1]["score"]
    if kth is None:
        return {"kth_score": None, "tie_block_size": 1,
                "tie_block_range": [top_k - 1, top_k - 1], "n_below_in_tie": 0}
    idxs = [i for i, r in enumerate(rows)
            if r["score"] is not None and abs(r["score"] - kth) <= SCORE_TOL]
    return {
        "kth_score": kth,
        "tie_block_size": len(idxs),
        "tie_block_range": [idxs[0], idxs[-1]],
        "n_below_in_tie": sum(1 for i in idxs if i >= top_k),
    }


def _forward_pick(selections_dir: Path, trade_date: str) -> tuple[str | None, str]:
    """实跑 `find_source_archive` 拿「实际取档」；拿不到（缺依赖/异常）就退回本地口径。"""
    if str(ROOT) not in sys.path:  # 从 scripts/ 起跑时仓库根不在 sys.path 上，惰性导入会失败
        sys.path.insert(0, str(ROOT))
    try:
        from pipeline.forward_ledger import find_source_archive  # noqa: PLC0415 — 惰性导入，别拖累只读脚本
    except Exception:  # noqa: BLE001 — 缺 pandas 等依赖时退回本地同口径
        return None, "local_scan"
    try:
        picked = find_source_archive(selections_dir, trade_date)
    except Exception:  # noqa: BLE001 — 生产函数抛错不猜，退回本地同口径
        return None, "local_scan"
    return (picked.name if picked is not None else "", "pipeline.forward_ledger")


def analyze(data_dir: Path, trade_date: str, top_k: int = TOP_K) -> dict[str, Any]:
    selections = Path(data_dir) / "reports" / "selections"
    production, skipped = scan_archives(data_dir, trade_date)
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    payload: dict[str, Any] = {
        "meta": {
            "generated_at": generated_at,
            "date": trade_date,
            "top_k": top_k,
            "data_dir": str(data_dir),
            "algorithm": "sha256/canonical-json",
            "score_decimals": SCORE_DECIMALS,
            "fold_spec": [{"flag": flag, "multiplier": mult} for flag, mult in FOLDS],
            "promotion_allowed": False,
        },
        "groups": {
            "production": [p.name for p in production],
            "skipped": [[name, reason] for name, reason in skipped],
        },
        "archives": [],
    }
    if not production:
        payload["pick"] = {"run_id": None, "rule": "none"}
        payload["checks"] = {"n_production": 0, "deterministic": True,
                             "n_distinct_archive": 0, "n_distinct_roster": 0,
                             "distinct_ok": False}
        payload["verdict"] = {"code": "no_production_archive",
                              "text": f"{trade_date} 没有生产归档（全被夹具/日期口径筛掉）。"}
        return payload

    forward_name, rule = _forward_pick(selections, trade_date)
    local_pick = production[0].name
    rule = rule if forward_name == local_pick else "local_scan"
    if forward_name not in (None, "") and forward_name != local_pick:
        rule = f"mismatch(local={local_pick},forward={forward_name})"

    for path in production:
        archive = load_archive(path)
        components = build_components(archive, top_k)
        fp1 = fingerprints(components)
        fp2 = fingerprints(build_components(load_archive(path), top_k))  # 同输入第二次
        payload["archives"].append({
            "run_id": archive["run_id"],
            "signal_date": archive["signal_date"],
            "n_roster": archive["n_roster"],
            "top_k_size": components["top_k_size"],
            "top_k_head": components["top_k"][:3],
            "fold_counts": {flag: len(components["folds"][flag]) for flag, _ in FOLDS},
            "archive_sha256": fp1["archive_sha256"],
            "roster_sha256": fp1["roster_sha256"],
            "same_input_same_sha": fp1 == fp2,
            "boundary": boundary(archive, top_k),
            "is_pick": archive["run_id"] == local_pick,
        })

    n = len(payload["archives"])
    distinct_archive = len({a["archive_sha256"] for a in payload["archives"]})
    distinct_roster = len({a["roster_sha256"] for a in payload["archives"]})
    deterministic = all(a["same_input_same_sha"] for a in payload["archives"])
    payload["pick"] = {"run_id": local_pick, "rule": rule}
    payload["checks"] = {
        "n_production": n,
        "deterministic": deterministic,
        "n_distinct_archive": distinct_archive,
        "n_distinct_roster": distinct_roster,
        "distinct_ok": distinct_archive == n,
        "all_same_roster": distinct_roster == 1,
    }
    payload["verdict"] = verdict(payload)
    return payload


def verdict(p: dict[str, Any]) -> dict[str, str]:
    c, meta = p["checks"], p["meta"]
    k = meta["top_k"]
    n = c["n_production"]
    text = (f"{n} 个生产归档给出 {c['n_distinct_archive']} 个互不相同的 archive 指纹"
            f"（去重后{'' if c['distinct_ok'] else '不'}等于档数）；只看 top{k} 名单本身也有 "
            f"{c['n_distinct_roster']} 种（roster 指纹）；同输入算两次 sha "
            f"{'一致' if c['deterministic'] else '不一致'}。")
    if c["distinct_ok"] and not c["all_same_roster"]:
        text += f"→ 名单取决于取哪一档归档（{p['pick']['run_id']}），快照必须按三元组落盘才可复算。"
        code = "fingerprints_distinct"
    elif c["all_same_roster"]:
        text += f"→ {n} 档的 top{k} 逐位同名单，篮子不依赖取档时刻。"
        code = "roster_identical"
    else:
        text += "→ 有归档指纹重复，等同输入不可区分，需查序列化口径。"
        code = "fingerprint_collision"
    return {"code": code, "text": text}


# ------------------------------------------------------------------ 渲染
def _short(sha: str) -> str:
    return sha[:12]


def render(p: dict[str, Any]) -> str:
    meta, c = p["meta"], p["checks"]
    k = meta["top_k"]
    lines = [
        f"# 名单指纹落盘：{meta['date']} 生产归档 top{k} 的可复算指纹（q-506）", "",
        f"> 自动生成，勿手改。重跑：`python scripts/roster_fingerprint.py --date {meta['date']}`",
        f"> 生成 {meta['generated_at']}｜算法 `{meta['algorithm']}`；composite 统一 round 到 "
        f"{meta['score_decimals']} 位｜只读 selection.json，仅取生产归档｜`promotion_allowed=false`", "",
        "## 一句话", "", p["verdict"]["text"], "",
    ]
    if p["archives"]:
        lines += [
            "## 每档指纹（archive 含 source_archive/折算集合，roster 只看 top{0} 名单）".format(k), "",
            "| 归档 | 全表票数 | top{0} | archive_sha256 | roster_sha256 | AI 否决×0.3 | 行业集中×0.7 | "
            "AI 加强×1.2 | 取档 |".format(k),
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for a in p["archives"]:
            lines.append(
                f"| {a['run_id']} | {a['n_roster']} | {a['top_k_size']} | `{_short(a['archive_sha256'])}` | "
                f"`{_short(a['roster_sha256'])}` | {a['fold_counts']['ai_veto']} | "
                f"{a['fold_counts']['industry_overweight']} | {a['fold_counts']['ai_boost']} | "
                f"{'是' if a['is_pick'] else ''} |")
        lines.append("")
        b = [a for a in p["archives"] if a["is_pick"]]
        if b:
            a = b[0]
            bd = a["boundary"]
            kth = "—" if bd["kth_score"] is None else f"{bd['kth_score']:.2f}"
            lines += [
                "## 名次边界", "",
                f"取档 `{a['run_id']}` 的第 {k} 名 composite = {kth}"
                f"（下标 {bd['tie_block_range'][0]}~{bd['tie_block_range'][1]} 共 {bd['tie_block_size']} 只同分，"
                f"其中 {bd['n_below_in_tie']} 只在边界外）。同分段跨过第 {k} 名时，"
                f"「为什么是这 {k} 只」还取决于段内原顺序——指纹里的 top{k} 序列就是钉这个的。", "",
                f"取档那份的完整指纹：`archive_sha256 = {a['archive_sha256']}`、"
                f"`roster_sha256 = {a['roster_sha256']}`。", "",
            ]
    lines += [
        "## 复现一份快照必须落哪三元组", "",
        "指纹的 sha256 输入只有这三件（缺任何一件都对不上本表的 sha）：", "",
        f"1. **source_archive** —— 归档目录名（如 `{p['pick']['run_id']}`），即 `find_source_archive` "
        "当日取到的那一档；",
        f"2. **top{k} 序列** —— 前 {k} 名的 code 顺序 + 逐位 `composite_score`（并列段保持原顺序，不重排）；",
        "3. **折算 code 集合** —— 全表里被 `ai_veto×0.3`、`industry_overweight×0.7` 折算过的 code 清单"
        "（另附 `ai_boost×1.2`，本日命中 0）。", "",
        "换句话说：只落 `source_archive` 能回答「绑的是哪一档」，但回答不了「这一档为什么是这 "
        f"{k} 只」；三元组一起落盘，事后用本脚本重算 sha 即可逐位核对。", "",
    ]
    lines += [
        "## 一致性自查", "",
        f"- 生产归档 {c['n_production']} 个、被跳过 {len(p['groups']['skipped'])} 个"
        f"（{('、'.join(f'{n}({r})' for n, r in p['groups']['skipped']) or '无')}）；",
        f"- archive 指纹互不相同：{c['n_distinct_archive']}/{c['n_production']}；"
        f"roster 指纹互不相同：{c['n_distinct_roster']}/{c['n_production']}；",
        f"- 同输入算两次 sha 一致：{'是' if c['deterministic'] else '否'}；",
        f"- 实际取档 `{p['pick']['run_id']}`，取档口径来源：`{p['pick']['rule']}`。", "",
        "## 读法 / 边界", "",
        "- 只读核验：不写台账、不改归档、不碰 `strategy/` 与生产参数，不产生交易口径。",
        "- 指纹只证明「这份归档算出来的名单是这一份」，**不评价名单好坏**，也不是收益证据。",
        "- 归档目录被补写/替换时 sha 会变——这正是要的：指纹变了就说明快照不可原样复算。", "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生产归档 top_k 名单的落盘指纹（q-506）")
    ap.add_argument("--date", default="2026-12-04")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--json", action="store_true", dest="as_json", help="只打印 JSON，不写报告")
    args = ap.parse_args(argv)

    payload = analyze(Path(args.data_dir), args.date, args.top_k)
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
        return 0 if payload["checks"]["distinct_ok"] else 3
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(render(payload), encoding="utf-8")
    print(payload["verdict"]["text"])
    print(f"报告：{args.out}")
    if not payload["archives"]:
        return 2
    return 0 if payload["checks"]["distinct_ok"] and payload["checks"]["deterministic"] else 3


if __name__ == "__main__":
    sys.exit(main())
