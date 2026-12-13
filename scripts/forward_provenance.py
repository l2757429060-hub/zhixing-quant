"""scripts/forward_provenance.py — forward 首条快照的「四锚点」证据链自检（q-479）

要回答的问题只有一个：**台账里那条快照，能不能被外部证据串成一条谁都改不了的链？**

四根锚点（顺序即时间轴，按时间先后排列）：

    ① holdout 封存：``data/holdout/sealed`` 的 manifest 登记 sha256 == 实读字节 sha256，
       且 ``sealed_at`` 早于快照的 ``predicted_at``（封存先于预测，才谈得上「没偷看」）；
    ② 归档文件：``data/reports/selections/<source_archive>/selection.json`` 的 **mtime**
       （唯一不可事后修饰的物理时间戳）与内容 sha256，mtime ≤ ``predicted_at``（先归档、后预测）；
    ③ 台账记录：按 ``pipeline.forward_ledger._content_hash(_hash_body(record))`` 重算
       与记录里存的 ``content_hash`` 一致，台账文件本身也给 sha256 + mtime；
    ④ journal 见证：``data/logs/journal.jsonl`` 里第一条提到该归档的非噪声事件（或本工具
       自己写的 ``snapshot_provenance`` 公证行），事件时间不得早于 ``predicted_at``。
       有 ``action=snapshot`` 的落盘事件时**优先取它**（那是唯一为这条快照作证的记录，
       q-490）；没有才退回「第一条提及」的旧口径。

**链摘要（可复算）**：把四根锚点按上面的顺序拼成
``"<步号>.<step>|<sha256>|<ts>"``，每行一段用 ``\\n`` 连接，再取 sha256。
报告里写出这条公式，任何人拿四个 (step, sha256, ts) 都能复算出同一个 ``chain_digest``；
``--record`` 把它连同三个哈希写进 journal 一行——下一次再跑，公证行的哈希必须与当前值逐位相等，
不等就说明台账/归档/封存被封存后被改写过。

``backfill=0`` 判据（唯一口径 ``pipeline.forward_ledger.forward_eligible``）：
``backfill == 0`` 且 ``predicted_at`` 的日期 ≤ ``trade_date`` 且引用归档的生成日 ≤ ``trade_date``。
本脚本不复制这条判据，只调用它；报告里对每条记录标注 ``forward_eligible`` 结果。

退出码（与 ``forward_chronology_check.py`` 同构）：
    0  四根锚点齐全、哈希全对、时间轴不倒挂
    1  任一锚点缺失 / 哈希不符 / 时间倒挂（严格判定，不放过）
    2  台账不可读或没有任何快照记录（没有可判定的对象，不当 PASS）

只读：不写台账、不改归档、不碰 holdout。唯一写盘口是 ``--record``（默认关闭），只追加
journal 一行 ``snapshot_provenance``，且只在 rc=0 时写。

    .venv\\Scripts\\python.exe scripts/forward_provenance.py
    .venv\\Scripts\\python.exe scripts/forward_provenance.py --index 2 --json
    .venv\\Scripts\\python.exe scripts/forward_provenance.py --report   # 落 reports/forward_provenance_2026.md
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_SELECTIONS = ROOT / "data" / "reports" / "selections"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_SEALED = ROOT / "data" / "holdout" / "sealed"
DEFAULT_REPORT = ROOT / "reports" / "forward_provenance_2026.md"

PASS, FAIL = "PASS", "FAIL"

#: 噪声动作：派工器心跳、拿锁、补槽位这一类，与「谁在什么时候写下这条快照」无关。
NOISE_ACTIONS = frozenset({
    "warn", "error", "reap", "gitlock", "gitunlock", "gitlock_reclaim", "gitlock_warn",
    "launch", "hold", "enroll", "reconcile", "repair", "defer", "undefer",
    "patrol", "patrol_hourly", "digest", "guard", "incident",
})

#: 公证行里的哈希字段：下次跑要逐位比对，不等即视为被改写。
NOTARY_FIELDS = ("record_hash", "archive_hash", "holdout_hash", "chain")


def _sha256_bytes(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _sha256_file(path: Path) -> str | None:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError:
        return None


def _parse_dt(value: object) -> datetime | None:
    """ISO → 带时区 datetime；纯日期按本地时区 00:00；解析不了返回 None。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return parsed


def _mtime(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone()


def _iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.astimezone().isoformat(timespec="seconds")


def chain_digest(links: list[dict[str, Any]]) -> tuple[str, str]:
    """四根锚点 → (chain_material, chain_digest)。

    材料格式固定为 ``"<步号>.<step>|<sha256>|<ts>"`` 逐行：报告与文档都引用这一条，
    复算时不需要读本脚本的其它逻辑。
    """
    material = "\n".join(
        f"{i + 1}.{link['step']}|{link.get('sha256') or '-'}|{link.get('ts') or '-'}"
        for i, link in enumerate(links)
    )
    return material, _sha256_bytes(material.encode("utf-8"))


# ── 台账 ────────────────────────────────────────────────────────────────


def load_records(path: Path) -> list[dict[str, Any]] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None
    records = payload.get("records") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return None
    return [r for r in records if isinstance(r, dict)]


def _forward_eligible(record: dict[str, Any]) -> bool:
    """唯一口径来自 pipeline.forward_ledger；导入失败时按三条判据本地兜底并标注。"""
    try:
        from pipeline.forward_ledger import forward_eligible  # noqa: PLC0415

        return bool(forward_eligible(record))
    except Exception:  # noqa: BLE001 — 测试/裁剪环境没有 pipeline 时，只用不降级的保守判据
        if record.get("backfill", 0) != 0:
            return False
        try:
            day = date.fromisoformat(str(record.get("trade_date") or ""))
            if date.fromisoformat(str(record.get("predicted_at") or "")[:10]) > day:
                return False
            generated = str((record.get("data_cutoff") or {}).get("archive_generated_at") or "")
            return not generated or date.fromisoformat(generated[:10]) <= day
        except ValueError:
            return False


def _record_hash(record: dict[str, Any]) -> tuple[str | None, str]:
    """按台账口径重算 content_hash；返回 (重算值, 错误说明)。"""
    try:
        from pipeline.forward_ledger import _content_hash, _hash_body  # noqa: PLC0415

        return _content_hash(_hash_body(record)), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"无法按台账口径重算（{type(exc).__name__}: {exc}）"


# ── 归档 / journal / holdout ─────────────────────────────────────────────


def resolve_archive(record: dict[str, Any], selections: Path) -> Path | None:
    source = str(record.get("source_archive") or "")
    if not source:
        return None
    p = Path(source)
    return p if p.is_absolute() else selections / p


def find_witness(rows: list[dict[str, Any]], archive_name: str, trade_date: str,
                 floor: datetime | None = None) -> dict[str, Any] | None:
    """journal 里最早一条提到该归档（或「日期 + forward」）的非噪声事件。

    不预设它在预测之后——先取最早的提及，再由调用方判「早于归档 mtime / 早于 predicted_at」，
    否则一条伪造的早见证会被时间过滤悄悄丢掉，倒挂就查不出来了。

    q-490：**显式 ``snapshot`` 事件优先**。``forward_ledger_daily.py`` 写台账成功后会追加一条
    ``action=snapshot`` 的事件，那是唯一「为这条快照作证」的记录；同一天的 progress/done 行
    只是旁证（例如 00:23 的「今晚 22:30 才落盘」前置说明），时间必然早于 predicted_at——
    按「最早匹配」会把它当成见证，把真见证挤成「倒挂」。所以只要存在 snapshot 行，
    就只在 snapshot 行里取最早一条；一条都没有才退回旧口径（老台账无 snapshot 事件时行为不变）。
    """
    snapshot_best: dict[str, Any] | None = None
    generic_best: dict[str, Any] | None = None
    for row in rows:
        action = str(row.get("action") or "")
        if action in NOISE_ACTIONS:
            continue
        text = " ".join(str(row.get(k) or "") for k in ("detail", "target", "task"))
        if archive_name and archive_name in text:
            hit = True
        else:
            hit = bool(trade_date and trade_date in text and "forward" in text.lower())
        if not hit:
            continue
        ts = _parse_dt(row.get("ts"))
        if ts is None or (floor is not None and ts < floor):
            continue
        slot = "snapshot_best" if action == "snapshot" else "generic_best"
        best = snapshot_best if slot == "snapshot_best" else generic_best
        if best is None or ts < (_parse_dt(best.get("ts")) or ts):
            if slot == "snapshot_best":
                snapshot_best = row
            else:
                generic_best = row
    return snapshot_best if snapshot_best is not None else generic_best


def _get_verify_sealed() -> Callable[[Path], tuple[list[dict[str, Any]], list[str]]]:
    """holdout 封存校验的唯一口径是 ops/holdout_guard.py，不在这里复写哈希逻辑。"""
    spec = importlib.util.spec_from_file_location(
        "_holdout_guard_for_forward_provenance", ROOT / "ops" / "holdout_guard.py")
    if spec is None or spec.loader is None:  # pragma: no cover — 文件被删才会到这
        raise ImportError("ops/holdout_guard.py 加载不了")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_sealed


def load_journal(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _notary_values(detail: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for field in NOTARY_FIELDS:
        m = re.search(rf"{field}=([0-9a-f]{{64}})", detail or "")
        if m:
            out[field] = m.group(1)
    return out


# ── 主判定 ──────────────────────────────────────────────────────────────


def check_snapshot(record: dict[str, Any], *, index: int, ledger_path: Path,
                   selections: Path, journal_rows: list[dict[str, Any]],
                   sealed: Path, verify_sealed: Callable | None = None) -> dict[str, Any]:
    """四根锚点逐条判定 + 时间轴单调性 + 链摘要。"""
    predicted_at = _parse_dt(record.get("predicted_at"))
    archive = resolve_archive(record, selections)
    ledger_mtime = _mtime(ledger_path) if ledger_path.exists() else None
    links: list[dict[str, Any]] = []

    # ① holdout 封存
    verify = verify_sealed or _get_verify_sealed()
    try:
        entries, problems = verify(sealed)
    except Exception as exc:  # noqa: BLE001 — 校验器崩了按缺失处理，不把工具崩掉
        entries, problems = [], [f"holdout 校验器异常（{type(exc).__name__}: {exc}）"]
    entry = next((e for e in entries if str(e.get("artifact") or "").startswith("result_")), None)
    if entry is None:
        entry = entries[0] if entries else None
    link_holdout = {
        "step": "holdout_seal",
        "label": "holdout 封存",
        "path": str(sealed),
        "sha256": str(entry.get("sha256") or "") if entry else None,
        "ts": str(entry.get("sealed_at") or "") if entry else None,
        "detail": (f"{entry.get('artifact')}（登记 {entry.get('size_bytes')} B）" if entry
                   else "manifest 没有可用的封存条目"),
        "status": PASS, "reason": "",
    }
    if problems:
        link_holdout.update(status=FAIL, reason="；".join(problems))
    elif entry is None:
        link_holdout.update(status=FAIL, reason="manifest 无封存条目")
    elif _parse_dt(entry.get("sealed_at")) is None:
        link_holdout.update(status=FAIL, reason="sealed_at 缺失或不可解析")
    links.append(link_holdout)

    # ② 归档文件
    link_archive = {"step": "archive_selection", "label": "归档文件", "path": None,
                    "sha256": None, "ts": None, "detail": "", "status": FAIL, "reason": ""}
    if archive is None:
        link_archive["reason"] = "source_archive 为空，找不到归档"
    else:
        selection = archive / "selection.json"
        link_archive["path"] = str(selection)
        if not selection.exists():
            link_archive["reason"] = f"{archive.name}/selection.json 缺失"
        else:
            sha = _sha256_file(selection)
            mtime = _mtime(selection)
            link_archive.update(sha256=sha, ts=_iso(mtime),
                                detail=f"mtime 秒级 {mtime.isoformat(timespec='milliseconds')}",
                                status=PASS)
            if predicted_at is not None and mtime > predicted_at:
                link_archive.update(status=FAIL,
                                    reason=f"先预测后补归档（mtime 晚 {abs((predicted_at - mtime).total_seconds()):.1f}s）")
    links.append(link_archive)

    # ③ 台账记录
    recomputed, why = _record_hash(record)
    recorded = str(record.get("content_hash") or "")
    link_ledger = {
        "step": "ledger_record",
        "label": "台账记录",
        "path": str(ledger_path),
        "sha256": recomputed,
        "ts": _iso(ledger_mtime),
        "detail": (f"记录 content_hash={recorded[:12]}…（重算 {('一致' if recomputed == recorded else '不一致')}）"
                   f"｜台账文件 sha256={(_sha256_file(ledger_path) or '-')[:12]}…"),
        "status": PASS, "reason": "",
    }
    if recomputed is None:
        link_ledger.update(status=FAIL, reason=why or "重算失败")
    elif recorded != recomputed:
        link_ledger.update(status=FAIL, reason=f"content_hash 不符：记录 {recorded[:12]}… vs 重算 {recomputed[:12]}…")
    elif predicted_at is not None and ledger_mtime is not None and ledger_mtime < predicted_at:
        link_ledger.update(status=FAIL,
                           reason=f"台账文件 mtime 早于记录 predicted_at {abs((predicted_at - ledger_mtime).total_seconds()):.1f}s")
    links.append(link_ledger)

    # ④ journal 见证
    archive_name = str(record.get("source_archive") or "")
    witness = None
    if journal_rows and archive_name:
        witness = find_witness(journal_rows, archive_name, str(record.get("trade_date") or ""))
    link_journal = {"step": "journal_witness", "label": "journal 见证", "path": str(DEFAULT_JOURNAL),
                    "sha256": None, "ts": None, "detail": "", "status": FAIL, "reason": ""}
    if witness is None:
        link_journal["reason"] = ("journal 里没有提到该归档的非噪声事件（见证缺失，链断在这一环）"
                                  if archive_name else "source_archive 为空，无从匹配 journal 见证")
    else:
        line = json.dumps(witness, ensure_ascii=False, sort_keys=True)
        link_journal.update(
            sha256=_sha256_bytes(line.encode("utf-8")), ts=str(witness.get("ts") or ""),
            detail=f"{witness.get('action')}@{witness.get('actor')}：{str(witness.get('detail') or '')[:80]}",
            status=PASS)
        ts = _parse_dt(witness.get("ts"))
        arch = _parse_dt(link_archive["ts"])
        if ts is None:
            link_journal.update(status=FAIL, reason="见证行 ts 不可解析")
        elif arch is not None and ts < arch:
            link_journal.update(status=FAIL,
                                reason=f"见证行早于归档 mtime {abs((arch - ts).total_seconds()):.1f}s（它见不到这份归档）")
        elif predicted_at is not None and ts < predicted_at:
            link_journal.update(status=FAIL,
                                reason=f"见证行早于 predicted_at {abs((predicted_at - ts).total_seconds()):.1f}s（倒挂）")
        elif str(witness.get("action") or "") == "snapshot_provenance":
            notary = _notary_values(str(witness.get("detail") or ""))
            mismatched = [f for f in ("record_hash", "archive_hash", "holdout_hash")
                          if notary.get(f) and notary[f] != (link_ledger["sha256"] if f == "record_hash"
                                                             else link_archive["sha256"] if f == "archive_hash"
                                                             else link_holdout["sha256"])]
            if mismatched:
                link_journal.update(status=FAIL,
                                    reason="公证行哈希与当前值不符（过早公证后被改写）：" + "、".join(mismatched))
            else:
                link_journal["detail"] += "（公证行哈希逐位相符）"
    links.append(link_journal)

    # 时间轴：封存 ≤ 归档 ≤ predicted_at ≤ 见证；台账 mtime ≥ predicted_at
    # 逐条判定已覆盖大部分，这里再集中比一遍，防止某条判定漏看时间
    timeline_inversions: list[str] = []
    holdout = _parse_dt(links[0]["ts"])
    arch = _parse_dt(links[1]["ts"])
    if predicted_at is None:
        timeline_inversions.append("predicted_at 缺失或不可解析，时间轴无法判定")
    else:
        if holdout and holdout > predicted_at:
            timeline_inversions.append(f"封存 {_iso(holdout)} 晚于预测 {_iso(predicted_at)}")
        if arch and arch > predicted_at:
            timeline_inversions.append(f"归档 {_iso(arch)} 晚于预测 {_iso(predicted_at)}")
        if ledger_mtime and ledger_mtime < predicted_at:
            timeline_inversions.append(f"台账 mtime {_iso(ledger_mtime)} 早于预测 {_iso(predicted_at)}")
        wit = _parse_dt(links[3]["ts"])
        if wit and wit < predicted_at:
            timeline_inversions.append(f"见证 {_iso(wit)} 早于预测 {_iso(predicted_at)}")

    material, digest = chain_digest(links)
    breakpoints = [l["label"] for l in links if l["status"] != PASS]
    rc = 1 if (breakpoints or timeline_inversions) else 0
    if rc == 0:
        verdict = f"PASS｜四根锚点齐全、哈希一致、时间轴不倒挂（chain {digest[:16]}…）"
    else:
        parts = []
        if breakpoints:
            parts.append("断了 " + "、".join(breakpoints))
        if timeline_inversions:
            parts.append("倒挂：" + "；".join(timeline_inversions))
        verdict = "FAIL｜" + "｜".join(parts)

    return {
        "index": index,
        "trade_date": record.get("trade_date"),
        "predicted_at": record.get("predicted_at"),
        "backfill": record.get("backfill"),
        "forward_eligible": _forward_eligible(record),
        "source_archive": record.get("source_archive"),
        "record_hash": recorded,
        "recomputed_hash": recomputed,
        "links": links,
        "chain_material": material,
        "chain_digest": digest,
        "timeline_inversions": timeline_inversions,
        "rc": rc,
        "verdict": verdict,
    }


def check_all(path: Path, selections: Path, journal: Path, sealed: Path,
              *, index: int | None = None, trade_date: str | None = None,
              everything: bool = False,
              verify_sealed: Callable | None = None) -> dict[str, Any]:
    records = load_records(path)
    if records is None:
        return {"rc": 2, "verdict": f"UNKNOWN 台账缺失或不可解析：{path}", "results": [], "records": 0}
    if not records:
        return {"rc": 2, "verdict": "UNKNOWN 台账没有任何快照记录，无法判定证据链", "results": [], "records": 0}

    if trade_date:
        targets = [(i + 1, r) for i, r in enumerate(records) if str(r.get("trade_date")) == trade_date]
    elif index:
        targets = [(index, records[index - 1])] if 1 <= index <= len(records) else []
    elif everything:
        targets = list(enumerate(records, start=1))
    else:
        targets = [(1, records[0])]

    journal_rows = load_journal(journal)
    results = [check_snapshot(rec, index=i, ledger_path=path, selections=selections,
                              journal_rows=journal_rows, sealed=sealed, verify_sealed=verify_sealed)
               for i, rec in targets]
    if not results:
        return {"rc": 2, "verdict": f"UNKNOWN 台账里没有匹配的记录（index={index} trade_date={trade_date}）",
                "results": [], "records": len(records)}
    rc = max(r["rc"] for r in results)
    verdict = "；".join(f"#{r['index']} {r['verdict']}" for r in results)
    return {"rc": rc, "verdict": verdict, "results": results, "records": len(records),
            "first_eligible_index": next((i + 1 for i, r in enumerate(records) if _forward_eligible(r)), None)}


# ── 输出 ────────────────────────────────────────────────────────────────


def render(result: dict[str, Any]) -> str:
    lines = [result["verdict"], ""]
    lines.append("  #1 归档文件 mtime  | 台账 content sha256 | journal 见证时间 | holdout 封存哈希")
    for row in result["results"]:
        lines.append(f"  #{row['index']} trade_date={row['trade_date']} backfill={row['backfill']} "
                     f"forward_eligible={row['forward_eligible']} archive={row['source_archive']}")
        for link in row["links"]:
            sha = (link.get("sha256") or "-")[:12]
            lines.append(f"    {link['status']:<4} {link['step']:<17} sha256={sha}… ts={link.get('ts') or '-'}"
                         f"｜{link['reason'] or link['detail']}")
        lines.append(f"    chain_digest={row['chain_digest']}")
        for detail in row["timeline_inversions"]:
            lines.append(f"    倒挂：{detail}")
    return "\n".join(lines)


def _fmt_table(rows: list[dict[str, Any]]) -> list[str]:
    out = ["| 锚点 | 状态 | sha256 | 时间 | 证据 |", "|---|---|---|---|---|"]
    for link in rows:
        sha = f"`{(link.get('sha256') or '-')[:16]}…`"
        claim = link.get("reason") or link.get("detail") or ""
        if claim and len(claim) > 120:
            claim = claim[:117] + "…"
        out.append(f"| {link['label']} | {link['status']} | {sha} | {link.get('ts') or '-'} | {claim} |")
    return out


def render_report(payload: dict[str, Any]) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# forward 首条快照的证据链自检（q-479）",
        "",
        f"> 生成：{now}｜命令：`.venv\\Scripts\\python.exe scripts/forward_provenance.py --report`",
        "> 只读：不写台账、不改归档、不碰 holdout；本报告由脚本重算，勿手改。",
        "",
        "## 一、这条链要证明什么",
        "",
        "台账自己写的 `predicted_at` 只是一句自述。要让它变成可核验的证据，必须让**四个互相独立的锚点**",
        "在时间轴上互相咬住：",
        "",
        "1. **holdout 封存**（`data/holdout/sealed/manifest.json`）：登记 sha256 与实读字节一致，`sealed_at` 早于预测；",
        "2. **归档文件**（`data/reports/selections/<archive>/selection.json`）：mtime 是唯一不可事后修饰的物理时间戳，必须早于预测；",
        "3. **台账记录**：`content_hash` 按 `pipeline.forward_ledger` 口径重算一致，台账文件 mtime 不早于预测；",
        "4. **journal 见证**（`data/logs/journal.jsonl`）：第一条提到该归档的非噪声事件，时间不得早于预测。",
        "",
        "四者按 ①→②→③→④ 拼成链摘要（可复算公式见 §四）；任一环缺失、哈希不符或时间倒挂即判 FAIL。",
        "",
        "`backfill=0` 判据（唯一口径 `pipeline.forward_ledger.forward_eligible`）：",
        "`backfill == 0` 且 `predicted_at` 的日期 ≤ `trade_date` 且归档生成日 ≤ `trade_date`。"
        "本脚本不复制这条判据、只调用它；下表逐条标注 `forward_eligible` 结果。",
        "",
        "## 二、实跑结果",
        "",
        f"台账记录数 **{payload.get('records', 0)}**，"
        f"首个 `forward_eligible` 记录序号 **{payload.get('first_eligible_index') or '无'}**。",
        "",
    ]
    for row in payload["results"]:
        lines += [
            f"### 快照 #{row['index']}（trade_date={row['trade_date']}）",
            "",
            f"- `backfill={row['backfill']}`｜`forward_eligible={row['forward_eligible']}`"
            f"｜`predicted_at={row['predicted_at']}`｜归档 `{row['source_archive'] or '—'}`",
            f"- 判定：**{row['verdict']}**",
            "",
        ]
        lines += _fmt_table(row["links"])
        lines += ["", f"- chain_digest：`{row['chain_digest']}`"]
        if row["timeline_inversions"]:
            lines.append("- 时间倒挂：" + "；".join(row["timeline_inversions"]))
        lines.append("")

    lines += [
        "## 三、结论（按证据说话，不按期望说话）",
        "",
    ]
    for row in payload["results"]:
        lines.append(
            f"- 快照 #{row['index']}（trade_date={row['trade_date']}）：`backfill={row['backfill']}`、"
            f"`forward_eligible={row['forward_eligible']}` → **{row['verdict'].split('｜')[0]}**"
            + (f"（{'；'.join(row['timeline_inversions'])}）" if row["timeline_inversions"] else "")
        )
    eligible = payload.get("first_eligible_index")
    lines += [
        "",
        (f"- 台账现有记录里第一个 `forward_eligible=True` 的是 **#{eligible}**；"
         "它才是 A 级证据的第一个候选。" if eligible else
         "- 台账现有记录里**没有** `forward_eligible=True` 的行——口径上还没有一条真实前瞻，"
         "12-07 22:30 落盘的那条才是第一个对象。"),
        "- 若那时仍报 FAIL，最可能是三处：归档 mtime 与 predicted_at 差出小时级（补跑复用旧归档）、"
        "journal 没有 22:3x 的见证行、holdout 封存时间晚于预测。三者都指向「这条不是实时观测」。",
        "",
        "## 四、链摘要怎么复算",
        "",
        "```",
        "material = \"\\n\".join(f\"{i+1}.{step}|{sha256}|{ts}\" for i, link in enumerate(links))",
        "chain_digest = sha256(material.encode()).hexdigest()",
        "```",
        "",
        "四个 `(step, sha256, ts)` 就在上表里；任何人拿同一份台账/归档/manifest/journal 都能算出同一个摘要。",
        "`--record` 会把摘要与三个哈希追加进 journal 一行 `snapshot_provenance`（默认关闭）；",
        "下一次再跑时，公证行的 `record_hash/archive_hash/holdout_hash` 必须与当前值逐位相等，",
        "不等即说明封存之后台账或归档被改写——这就是这条链要抓的东西。",
        "",
        "## 五、边界",
        "",
        "- mtime 是本机文件系统时间：能证明「文件在什么时候被写到磁盘」，证明不了「内容由谁生成」。",
        "- journal 见证是**观测**，不是签名：它证明「有人在那个时刻看到了这份归档」，不证明归档内容正确。",
        "- 本脚本不改台账、不改归档、不碰 holdout；`snapshot_provenance` 是唯一的写盘口，且只在 rc=0 时写。",
        "",
    ]
    return "\n".join(lines) + "\n"


def append_notary(result_rows: list[dict[str, Any]], journal_path: Path, *,
                  actor: str | None = None) -> int:
    """把 PASS 的快照公证进 journal（唯一写盘口）。路径必须显式传入，绝不落到默认日志。"""
    spec = importlib.util.spec_from_file_location(
        "_journal_for_forward_provenance", ROOT / "ops" / "journal.py")
    if spec is None or spec.loader is None:  # pragma: no cover
        print("journal 模块加载失败，未公证", file=sys.stderr)
        return 0
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    written = 0
    for row in result_rows:
        if row["rc"] != 0:
            continue
        detail = (f"forward_provenance PASS｜trade_date={row['trade_date']}"
                  f"｜archive={row['source_archive']}｜record_hash={row['record_hash']}"
                  f"｜archive_hash={row['links'][1]['sha256']}"
                  f"｜holdout_hash={row['links'][0]['sha256']}"
                  f"｜chain={row['chain_digest']}｜by q-479")
        module.log("snapshot_provenance", detail, target=str(row["source_archive"] or ""),
                   actor_id=actor, path=journal_path)
        written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 首条快照的证据链自检（只读，默认不写盘）")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--selections", default=str(DEFAULT_SELECTIONS))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--sealed", default=str(DEFAULT_SEALED))
    ap.add_argument("--index", type=int, default=None, help="台账记录序号（1 起；默认第 1 条）")
    ap.add_argument("--trade-date", default=None, help="只查这个 trade_date")
    ap.add_argument("--all", action="store_true", help="逐条检查台账里的全部记录")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--report", nargs="?", const=str(DEFAULT_REPORT), default=None,
                    help="落盘 markdown 报告（默认 reports/forward_provenance_2026.md）")
    ap.add_argument("--record", action="store_true", help="rc=0 时把链摘要公证进 journal（默认关）")
    ap.add_argument("--actor", default=None, help="公证行的 actor（缺省读 ASTOCK_ACTOR）")
    args = ap.parse_args(argv)

    everything = args.all or (bool(args.report) and not args.index and not args.trade_date)
    payload = check_all(Path(args.ledger), Path(args.selections), Path(args.journal),
                        Path(args.sealed), index=args.index, trade_date=args.trade_date,
                        everything=everything)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render(payload))
    if args.report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_report(payload), encoding="utf-8")
        print(f"报告已落盘：{out}")
    if args.record:
        n = append_notary(payload["results"], Path(args.journal), actor=args.actor)
        print(f"公证：写入 {n} 条 snapshot_provenance" + ("（无 PASS 记录，不写）" if not n else ""))
    return int(payload["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
