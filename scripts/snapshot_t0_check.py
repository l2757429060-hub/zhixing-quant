#!/usr/bin/env python3
"""scripts/snapshot_t0_check.py — 首条前瞻快照 T+0 体检（q-543 / backlog b-431）

22:30 快照链落盘后，一条命令回答「这条预测能不能当证据看」。只读：不写台账、
不重建快照、不改 pipeline。四类核对，逐项 PASS / DIFF / SKIP：

1. **名单**：台账记录的 ``predictions.consensus`` 与来源归档 ``selection.json`` 的
   ``consensus`` 逐位比对（rank / code / name / score，前 30 位严格比，条数单独比）。
   另核对 ``predicted_cost.basket.codes`` 是否等于 consensus 前 30（同一份记录里两套
   名单并排落盘，漏算/错位会直接歪掉成本口径）。
2. **权重**：``model_fingerprint.artifacts`` 描述符与磁盘制品逐一比对（.pt 权重的
   size / sha256_12、lora safetensors 的 size），并用描述符重算指纹和与落盘
   ``fingerprint`` 对账——权重换了但指纹没变，等于快照在撒谎。
   注：本仓库没有「每股持仓权重」字段，权重口径就是模型制品指纹，报告里写明。
3. **backfill**：必须为 0；且 ``predicted_at`` 的日期 == trade_date、时点 >= 22:30
   （早于收盘后落盘的记录即便标 0 也不算真前瞻）。
4. **字段契约**：``REQUIRED_FIELDS`` 一个不缺；记录没有计划外的多列；consensus
   条目列齐（缺列/多列都报）；``consensus_count``/``matched_count`` 与列表长度一致。

**坏样本归因（q-552）**：归档定位不猜。记录声明的 ``source_archive`` 缺文件 → 不回落
其它同日归档，只报「归因断裂」；声明归档在读但 JSON 坏 / 结构不认识 → 记 CANNOT_RUN
并继续跑权重 / backfill / 字段三项（一份坏归档不该让整张体检单消失）；同日多归档只
观测不误判，表头写明实际比对的是哪一个。

退出码::

    0  PASS   四项全过
    1  DIFF   至少一条差异（逐条打差异表），含「声明归档缺失但同日另有归档」
    2  CANNOT_RUN  台账/归档读不懂（坏 JSON、结构不认识）；其余三项照跑
    3  SKIP   文件不在（当日记录未落盘、归档缺失），不当通过

用法（到点一条命令）::

    .venv\\Scripts\\python.exe scripts\\snapshot_t0_check.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\snapshot_t0_check.py --date 2026-12-04 --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import REQUIRED_FIELDS, ledger_path  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TOP_N = 30
SCORE_TOL = 1e-9
ML_FACTOR_DIR_REL = Path("models") / "ml_factor"
LORA_ADAPTER_DIR_REL = Path("models") / "qwen_tuning" / "qwen35_4b_lora"

#: 新 schema 的记录列（缺一列即契约破口）。
CORE_RECORD_KEYS = (
    "record_type", "schema_version", "run_id", "trade_date", "predicted_at",
    "factor_snapshot_version", "model_fingerprint", "data_cutoff", "backfill",
    "source_archive", "predictions_status", "input_summary", "predictions",
    "amv_timing", "disclaimer", "content_hash",
)
#: 允许额外出现的列（新旧版本差异，不算多列）。
OPTIONAL_RECORD_KEYS = ("predicted_cost", "neutral_observational", "cadence_obs", "captured_at")
CONSENSUS_KEYS = (
    "rank", "code", "name", "composite_score", "strategies",
    "macd_status", "strongest_signal", "industry", "resonance",
)

PASS, DIFF, SKIP, CANNOT_RUN = "PASS", "DIFF", "SKIP", "CANNOT_RUN"


def _fallback_min_pick_time() -> time:
    try:  # 口径唯一来源；导入失败只降级常量，不阻断体检
        from scripts.forward_e2e_audit import MIN_PICK_TIME
        return MIN_PICK_TIME
    except Exception:  # noqa: BLE001
        return time(22, 30)


MIN_PICK_TIME = _fallback_min_pick_time()


# ── 读取 ─────────────────────────────────────────────────────────────────────

def load_records(path: Path) -> list[dict[str, Any]]:
    """读台账；坏 JSON 直接抛 ValueError（带路径），交给调用方记 CANNOT_RUN。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}：{exc}") from exc
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError(f"台账结构不认识：{type(records).__name__}")
    return [r for r in records if isinstance(r, dict)]


def pick_record_detail(
    records: list[dict[str, Any]], trade_date: str,
) -> tuple[dict[str, Any] | None, str]:
    """当日记录 + 为什么选了它（归因留痕）。优先 backfill=0 那条；同组取 predicted_at 最新。"""
    same = [r for r in records if str(r.get("trade_date")) == trade_date]
    if not same:
        return None, ""
    forward = [r for r in same if _as_int(r.get("backfill")) == 0]
    pool = forward or same
    chosen = max(pool, key=lambda r: str(r.get("predicted_at") or ""))
    note = (f"同日 {len(same)} 条（backfill=0 {len(forward)} 条）"
            f"｜采用 backfill={'0' if forward else '非 0'} 里 predicted_at 最新的一条")
    return chosen, note


def pick_record(records: list[dict[str, Any]], trade_date: str) -> dict[str, Any] | None:
    """当日记录：优先 backfill=0 那条；同组取 predicted_at 最新。"""
    return pick_record_detail(records, trade_date)[0]


def _read_selection(path: Path) -> tuple[dict[str, Any] | None, str, str]:
    """读一份 selection.json → (payload, state, detail)。任何坏法都不抛，交给归因。"""
    if not path.is_file():
        return None, "missing", f"{path} 不存在"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, "bad_json", f"{path}：{exc}"
    if not isinstance(payload, dict):
        return None, "bad_structure", f"{path}：顶层是 {type(payload).__name__}，不是对象"
    if "consensus" in payload and not isinstance(payload["consensus"], list):
        return None, "bad_structure", f"{path}：consensus 不是列表"
    out = dict(payload)
    out["_archive_name"] = path.parent.name
    out["_archive_path"] = str(path)
    return out, "ok", ""


def resolve_archive(data_dir: Path, trade_date: str, source_archive: str | None) -> dict[str, Any]:
    """定位「该比对的那份归档」，把归因理由一起带回来：不猜、不回落别的同日归档。

    返回 ``state``：
      ok / fallback  读到且可用（fallback = 记录没声明，只能取同日最新，表头必须写明）
      missing        声明归档（或同日归档）不在磁盘
      bad_json       文件在但 JSON 解析失败
      bad_structure  能解析但顶层不是对象 / consensus 不是列表
    """
    selections = data_dir / "reports" / "selections"
    same_day = sorted((p for p in selections.iterdir()
                       if p.is_dir() and p.name.startswith(f"{trade_date}_")),
                      key=lambda p: p.name) if selections.is_dir() else []

    if source_archive:
        path = selections / str(source_archive) / "selection.json"
        payload, state, detail = _read_selection(path)
        return {"_resolution": True, "payload": payload, "state": state,
                "declared": str(source_archive),
                "used": path.parent.name if payload else None,
                "used_path": str(path), "detail": detail,
                "others": [d.name for d in same_day if d.name != str(source_archive)]}

    last: tuple[str, str, str] = ("missing", "", "")
    for d in reversed(same_day):
        payload, state, detail = _read_selection(d / "selection.json")
        if payload is not None:
            return {"_resolution": True, "payload": payload, "state": "fallback",
                    "declared": None, "used": d.name, "used_path": str(d / "selection.json"),
                    "detail": f"记录未声明 source_archive，回落同日最新 {d.name}",
                    "others": [x.name for x in same_day if x.name != d.name]}
        last = (state, detail, str(d / "selection.json"))
    if same_day:
        state, detail, path = last
        return {"_resolution": True, "payload": None, "state": state, "declared": None,
                "used": None, "used_path": path, "detail": detail,
                "others": [d.name for d in same_day]}
    return {"_resolution": True, "payload": None, "state": "missing", "declared": None,
            "used": None, "used_path": str(selections / f"{trade_date}_*" / "selection.json"),
            "detail": f"{selections} 下没有 {trade_date}_ 开头的归档目录",
            "others": []}


def _as_resolution(archive: dict[str, Any] | None) -> dict[str, Any]:
    """兼容两种入参：resolve_archive() 的定位结果，或裸 payload（旧调用 / 单测直接喂）。"""
    if isinstance(archive, dict) and archive.get("_resolution"):
        return archive
    if isinstance(archive, dict):
        return {"_resolution": True, "payload": archive, "state": "ok",
                "declared": None, "used": archive.get("_archive_name"),
                "used_path": archive.get("_archive_path", ""), "detail": "", "others": []}
    return {"_resolution": True, "payload": None, "state": "missing", "declared": None,
            "used": None, "used_path": "", "detail": "调用方未提供归档", "others": []}


# ── 小工具 ───────────────────────────────────────────────────────────────────

def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    return None


def _rows(**kw: Any) -> dict[str, Any]:
    return kw


def _sha256_12(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:12]


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _codes(items: Iterable[dict[str, Any]]) -> list[str]:
    return [str((it or {}).get("code") or "") for it in items]


def recompute_fingerprint(model_fingerprint: dict[str, Any]) -> str:
    """用记录自述的 ranking_version + artifacts 重算权重指纹校验和。"""
    descriptor = {
        "ranking_version": model_fingerprint.get("ranking_version"),
        "artifacts": model_fingerprint.get("artifacts"),
    }
    return _sha256_12(_canonical(descriptor).encode("utf-8"))


# ── 四项核对（纯函数，单测直接喂） ────────────────────────────────────────────

def check_picks(record: dict, archive: dict | None) -> dict[str, Any]:
    """名单逐位核对：archive consensus → snapshot consensus；再核 basket 前 30。

    归因优先：只有确实读到了「该比对的那份归档」才逐位比；缺失 / 坏文件一律先说明
    原因，绝不拿别的同日归档凑数，也不让一份坏归档把整张体检单吞掉。
    """
    preds = (record.get("predictions") or {})
    snap = [it for it in (preds.get("consensus") or []) if isinstance(it, dict)]
    rows: list[dict[str, Any]] = []
    status = PASS

    resolved = _as_resolution(archive)
    state = resolved["state"]
    declared = resolved.get("declared")
    expected = f"归档 {declared}/selection.json" if declared else "同日归档 selection.json"

    if state == "missing":
        others = resolved.get("others") or []
        if others:  # 声明归档没了、但同日有别的：归因断裂，且不回落比对（防止假 PASS）
            rows.append(_rows(rank="-", field="source_archive", expected=expected,
                              actual=f"声明归档缺失（同日另有 {'、'.join(others)}，不回落比对）",
                              verdict=DIFF))
            return {"name": "名单", "status": DIFF, "rows": rows}
        rows.append(_rows(rank="-", field="source_archive", expected=expected,
                          actual=f"缺失（{resolved.get('detail')}）", verdict=SKIP))
        return {"name": "名单", "status": SKIP, "rows": rows}
    if state in ("bad_json", "bad_structure"):
        kind = "坏 JSON" if state == "bad_json" else "结构不认识"
        rows.append(_rows(rank="-", field="source_archive", expected=expected,
                          actual=f"{kind}（{resolved.get('detail')}）", verdict=CANNOT_RUN))
        return {"name": "名单", "status": CANNOT_RUN, "rows": rows}

    payload = resolved.get("payload") or {}
    if "consensus" not in payload:
        rows.append(_rows(rank="-", field="source_archive consensus", expected="consensus 列表",
                          actual=f"归档里没有该键（{resolved.get('used_path')}）",
                          verdict=CANNOT_RUN))
        return {"name": "名单", "status": CANNOT_RUN, "rows": rows}

    others = resolved.get("others") or []
    rows.append(_rows(rank="-", field="比对依据",
                      expected=(f"source_archive={declared}" if declared else "记录未声明"),
                      actual=f"{resolved.get('used') or '?'}（{resolved.get('detail') or '与声明一致'}）",
                      verdict=PASS))
    if others:
        shown = "、".join(others[:3]) + (f" 等 {len(others)} 个" if len(others) > 3 else "")
        rows.append(_rows(rank="-", field="同日归档", expected="1 个",
                          actual=f"{len(others) + 1} 个：已用 {resolved.get('used')}、其余 {shown}"
                                 "（已按声明选定，其余未比对）",
                          verdict=PASS))

    src = [it for it in (payload.get("consensus") or []) if isinstance(it, dict)]
    rows.append(_rows(rank="-", field="consensus 条数",
                      expected=f"{len(src)}（前 {min(len(src), TOP_N)} 条严格比对）",
                      actual=str(len(snap)),
                      verdict=PASS if len(src) == len(snap) else DIFF))
    if len(src) != len(snap):
        status = DIFF

    for idx in range(min(len(src), len(snap), TOP_N)):
        a, b = src[idx], snap[idx]
        for field in ("code", "name", "composite_score"):
            left, right = a.get(field), b.get(field)
            same = (abs(left - right) <= SCORE_TOL
                    if field == "composite_score" and isinstance(left, (int, float))
                    and isinstance(right, (int, float)) else left == right)
            if not same:
                status = DIFF
                rows.append(_rows(rank=str(idx + 1), field=field,
                                  expected=str(left), actual=str(right), verdict=DIFF))
        if _as_int(b.get("rank")) != idx + 1:
            status = DIFF
            rows.append(_rows(rank=str(idx + 1), field="rank",
                              expected=str(idx + 1), actual=str(b.get("rank")), verdict=DIFF))

    cost = record.get("predicted_cost")
    basket = ((cost or {}).get("basket") or {}) if isinstance(cost, dict) else {}
    basket_codes = basket.get("codes")
    if isinstance(basket_codes, list) and basket_codes:
        want = _codes(snap[:TOP_N])
        got = [str(c) for c in basket_codes]
        if got != want:
            status = DIFF
            pos = next((i for i, (x, y) in enumerate(zip(want, got)) if x != y),
                       min(len(want), len(got)))
            rows.append(_rows(rank=str(pos + 1), field="basket.codes",
                              expected=(want[pos] if pos < len(want) else "（无）"),
                              actual=(got[pos] if pos < len(got) else "（无）"), verdict=DIFF))
        rows.append(_rows(rank="-", field="basket 前30 与 consensus 前30",
                          expected=f"一致（{len(want)} 只）",
                          actual=("一致" if got == want else f"{len(got)} 只，有漂移"),
                          verdict=PASS if got == want else DIFF))
    else:
        rows.append(_rows(rank="-", field="predicted_cost.basket",
                          expected="记录含成本篮子", actual="无该列/空", verdict=SKIP))

    return {"name": "名单", "status": status, "rows": rows}


def check_weights(record: dict, data_dir: Path) -> dict[str, Any]:
    """权重：制品描述符 vs 磁盘，且指纹校验和自洽（权重换了指纹没变 = 撒谎）。"""
    fp = record.get("model_fingerprint")
    rows: list[dict[str, Any]] = []
    if not isinstance(fp, dict) or not isinstance(fp.get("artifacts"), dict):
        rows.append(_rows(rank="-", field="model_fingerprint",
                          expected="含 artifacts 描述符", actual=str(fp)[:60], verdict=SKIP))
        return {"name": "权重", "status": SKIP, "rows": rows}

    status = PASS
    artifacts = fp["artifacts"]
    ml = artifacts.get("ml_factor")
    lora = artifacts.get("lora_adapter")

    if isinstance(ml, dict) and ml.get("file"):
        path = data_dir / ML_FACTOR_DIR_REL / str(ml["file"])
        if not path.is_file():
            status = DIFF
            rows.append(_rows(rank="-", field="ml_factor 文件", expected=str(ml["file"]),
                              actual="磁盘缺文件", verdict=DIFF))
        else:
            raw = path.read_bytes()
            for field, actual in (("size", path.stat().st_size), ("sha256_12", _sha256_12(raw))):
                want = ml.get(field)
                same = want == actual if field == "size" else str(want) == str(actual)
                if not same:
                    status = DIFF
                rows.append(_rows(rank="-", field=f"ml_factor.{field}", expected=str(want),
                                  actual=str(actual), verdict=PASS if same else DIFF))
    else:
        rows.append(_rows(rank="-", field="ml_factor", expected="权重制品描述符",
                          actual="缺（无 .pt 权重）", verdict=SKIP))

    if isinstance(lora, dict) and lora.get("dir"):
        path = data_dir / LORA_ADAPTER_DIR_REL.parent / str(lora["dir"]) / "adapter_model.safetensors"
        if not path.is_file():
            status = DIFF
            rows.append(_rows(rank="-", field="lora_adapter 文件", expected=str(lora["dir"]),
                              actual="磁盘缺文件", verdict=DIFF))
        else:
            want, actual = lora.get("safetensors_size"), path.stat().st_size
            if want != actual:
                status = DIFF
            rows.append(_rows(rank="-", field="lora_adapter.safetensors_size",
                              expected=str(want), actual=str(actual),
                              verdict=PASS if want == actual else DIFF))
    else:
        rows.append(_rows(rank="-", field="lora_adapter", expected="适配器描述符",
                          actual="缺（未记录）", verdict=SKIP))

    # 指纹校验和：用记录自述的 ranking_version + artifacts 重算，与 fingerprint 对账
    recomputed = recompute_fingerprint(fp)
    same = str(fp.get("fingerprint")) == recomputed
    if not same:
        status = DIFF
    rows.append(_rows(rank="-", field="fingerprint 校验和", expected=str(fp.get("fingerprint")),
                      actual=recomputed, verdict=PASS if same else DIFF))

    return {"name": "权重", "status": status, "rows": rows}


def check_backfill(record: dict) -> dict[str, Any]:
    """backfill=0 + 落盘时点：当日、22:30 后。"""
    rows: list[dict[str, Any]] = []
    status = PASS

    flag = _as_int(record.get("backfill"))
    same = flag == 0
    if not same:
        status = DIFF
    rows.append(_rows(rank="-", field="backfill", expected="0", actual=str(record.get("backfill")),
                      verdict=PASS if same else DIFF))

    moment = _parse_iso(record.get("predicted_at"))
    trade_date = str(record.get("trade_date") or "")
    if moment is None:
        status = DIFF
        rows.append(_rows(rank="-", field="predicted_at", expected="带时区 ISO 时间",
                          actual=str(record.get("predicted_at")), verdict=DIFF))
    else:
        date_same = moment.date().isoformat() == trade_date
        if not date_same:
            status = DIFF
        rows.append(_rows(rank="-", field="predicted_at 日期", expected=trade_date,
                          actual=moment.date().isoformat(), verdict=PASS if date_same else DIFF))
        late = moment.time() >= MIN_PICK_TIME
        if not late:
            status = DIFF
        rows.append(_rows(rank="-", field="predicted_at 时点", expected=f">= {MIN_PICK_TIME:%H:%M}",
                          actual=f"{moment.time():%H:%M}", verdict=PASS if late else DIFF))

    return {"name": "backfill", "status": status, "rows": rows}


def check_fields(record: dict) -> dict[str, Any]:
    """字段契约：必需列、计划外多列、consensus 条目列、计数字段。"""
    rows: list[dict[str, Any]] = []
    status = PASS

    missing = [k for k in REQUIRED_FIELDS if k not in record]
    for key in missing:
        rows.append(_rows(rank="-", field=f"记录缺列 {key}", expected="存在", actual="缺失",
                          verdict=DIFF))
    if missing:
        status = DIFF

    unknown = [k for k in record if k not in CORE_RECORD_KEYS and k not in OPTIONAL_RECORD_KEYS]
    for key in unknown:
        status = DIFF
        rows.append(_rows(rank="-", field=f"计划外多列 {key}", expected="无", actual="存在",
                          verdict=DIFF))
    if not missing and not unknown:
        rows.append(_rows(rank="-", field="记录列", expected=f"核心 {len(CORE_RECORD_KEYS)} 列齐全",
                          actual="无缺列、无多列", verdict=PASS))

    preds = record.get("predictions") or {}
    consensus = [it for it in (preds.get("consensus") or []) if isinstance(it, dict)]
    for idx, item in enumerate(consensus[:TOP_N]):
        lack = [k for k in CONSENSUS_KEYS if k not in item]
        extra = [k for k in item if k not in CONSENSUS_KEYS]
        if lack or extra:
            status = DIFF
            rows.append(_rows(rank=str(idx + 1), field="consensus 条目列",
                              expected="、".join(CONSENSUS_KEYS),
                              actual=f"缺 {lack or '无'}；多 {extra or '无'}", verdict=DIFF))
            break

    for count_key, items_key in (("consensus_count", "consensus"), ("matched_count", "matched")):
        want = preds.get(count_key)
        actual = len(preds.get(items_key) or [])
        same = want == actual
        if not same:
            status = DIFF
        rows.append(_rows(rank="-", field=count_key, expected=str(actual),
                          actual=str(want), verdict=PASS if same else DIFF))

    return {"name": "字段契约", "status": status, "rows": rows}


# ── 编排 ─────────────────────────────────────────────────────────────────────

def run(trade_date: str, data_dir: Path | None = None) -> dict[str, Any]:
    data_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    result: dict[str, Any] = {"date": trade_date, "items": [], "error": "",
                             "record": None, "record_note": "", "archive": {}}
    try:
        records = load_records(ledger_path(data_dir))
    except FileNotFoundError:
        result["error"] = f"台账不存在：{ledger_path(data_dir)}"
        return result
    except ValueError as exc:
        result["error"] = f"台账读不懂：{exc}"
        return result

    record, note = pick_record_detail(records, trade_date)
    if record is None:
        result["error"] = f"{trade_date} 台账里没有记录（当日快照还没落盘）"
        return result
    result["record"] = record
    result["record_note"] = note

    # 归档坏不等于体检中断：定位结果连同归因一起进结果，名单项自己报 CANNOT_RUN，
    # 权重 / backfill / 字段三项照样跑完。
    resolved = resolve_archive(data_dir, trade_date, record.get("source_archive"))
    result["archive"] = {k: v for k, v in resolved.items() if k != "payload"}

    result["items"] = [
        check_picks(record, resolved),
        check_weights(record, data_dir),
        check_backfill(record),
        check_fields(record),
    ]
    return result


def verdict_of(result: dict[str, Any]) -> str:
    if result.get("error"):
        return CANNOT_RUN if "读不懂" in result["error"] else "SKIP"
    items = result.get("items") or []
    if any(i.get("status") == DIFF for i in items):
        return DIFF
    if any(i.get("status") == CANNOT_RUN for i in items):
        return CANNOT_RUN
    if any(i.get("status") == SKIP for i in items):
        return SKIP
    return PASS


def exit_code(result: dict[str, Any]) -> int:
    if result.get("error"):
        return 2 if "读不懂" in result["error"] else 3
    return {PASS: 0, DIFF: 1, CANNOT_RUN: 2, SKIP: 3}[verdict_of(result)]


def render(result: dict[str, Any]) -> str:
    lines = [f"# 快照 T+0 体检 {result['date']}"]
    verdict = verdict_of(result)
    if result.get("error"):
        lines.append(f"结论：SKIP｜{result['error']}")
        return "\n".join(lines)
    record = result.get("record") or {}
    lines.append(
        f"结论：{verdict}｜run_id={record.get('run_id')}｜archive={record.get('source_archive')}"
        f"｜backfill={record.get('backfill')}｜落盘 {record.get('predicted_at')}"
    )
    if result.get("record_note"):
        lines.append(f"取样：{result['record_note']}")
    arch = result.get("archive") or {}
    if arch:
        lines.append(f"归档：{arch.get('used') or '（未读到）'}｜状态={arch.get('state')}"
                     f"｜声明={arch.get('declared') or '无'}")
        if arch.get("detail"):
            lines.append(f"归因：{arch['detail']}")
    for item in result.get("items") or []:
        head = [f"", f"[{item['name']}] {item['status']}"]
        lines.extend(head)
        rows = item.get("rows") or []
        if rows:
            lines.append("  | 位次 | 字段 | 期望（来源） | 实际（快照） | 结论 |")
            lines.append("  |---|---|---|---|---|")
            for r in rows:
                lines.append(f"  | {r['rank']} | {r['field']} | {r['expected']} | "
                             f"{r['actual']} | {r['verdict']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="首条前瞻快照 T+0 体检（只读）")
    parser.add_argument("--date", required=True, help="trade_date，如 2026-12-07")
    parser.add_argument("--data-dir", default=None, help="data 目录（默认仓库 data/）")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    result = run(args.date, Path(args.data_dir) if args.data_dir else None)
    if args.json:
        print(json.dumps({**result, "verdict": verdict_of(result)}, ensure_ascii=False, indent=2))
    else:
        print(render(result))
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
