"""Append-only paper-observation records for daily B1 signals.

The ledger records signals and their next-session theoretical fill only.  It
does not represent a broker order, a fill, or a real account position.

Two layers are kept separate:

* :func:`record_b1_observation` — one immutable per-run B1 paper signal file
  (legacy entry point, called from ``pipeline.stages.OutputStage``).
* Daily snapshot ledger — one append-only record per trading day holding that
  day's factor / portfolio predictions, the visible input summary and a SHA256
  content hash.  Re-running the same trading day with the same model is
  idempotent: no duplicate row is appended.  :func:`verify_daily_snapshot`
  replays a stored record, recomputes the hash and raises on mismatch.

Provenance contract (每条前瞻记录必须自带，缺任一字段即视为损坏行)::

    trade_date            交易日 (YYYY-MM-DD)
    predicted_at          生成时间戳，带时区 (Asia/Shanghai, +08:00)
    factor_snapshot_version 当日因子/排序快照版本
    model_fingerprint     模型指纹：权重/版本描述符 + 短指纹
    run_id                本次落盘运行唯一标识 (uuid4 hex)
    backfill              0=真实前瞻记录, 1=事后补录（统计时必须单独剔除）
    data_cutoff           数据截止时间（信号日期 / 归档生成时间）

幂等键: ``(trade_date, model_fingerprint.fingerprint)`` —— 同一天同一模型
只允许一条；同一天换了模型指纹才允许追加新行，旧行保留不覆盖。

当日落盘下闸（q-257）：交易日 16:00 ≤ 现在 < 22:30 且 ``trade_date`` 就是今天时，
:func:`record_daily_snapshot` 抛 :class:`LedgerWriteGateError`，不写台账。原因是这段窗口里
当日日线已更新、但当日选股归档要到 22:30 才生成，写进去只会得到 ``archive_not_found`` 的
空记录；幂等键 ``(trade_date, model_fingerprint)`` 会把它钉死，22:30 的真实记录判成
``already_present``，PASS 链 / FAIL 审计随之失真。补录（``trade_date``≠今天）、周末、
22:30:00 之后都不受这条闸影响。

成本预估（q-219，可选字段，写入即进哈希）::

    predicted_cost        fixed_1pct 与 event_m 两口径并排，含篮子 ADV20 / 当日成交额 / m
                          与三档换手锚下的 bp；缺当日 amount 记 null + degraded=true，
                          不拿前一日数据顶替，不回填历史行

两套篮子并排（q-308 / q-297 建议 B）:

    打分篮子  ``predictions.consensus``     全量（12-04 生产归档 132 只），
              是 ``forward_score`` 算兑现的名单，等权 1/N；
    成本篮子  ``predicted_cost.basket``     自带 ``codes``（consensus 排名前 30）与
              ``rule`` / ``consensus_count``，是流动性口径真正看过的名单，等权 1/30。

两套名单不再靠口头约定：记录里直接能对账「哪 30 只进了成本模型、全量有多少只」。
``codes`` 一进 ``predicted_cost`` 就进内容哈希；旧行没有该键，哈希正文不变。

调仓频率双档观测列（q-472，``cadence_obs``，只观测）::

    cadence_obs  monthly / quarterly 两套纸面组合并排：各自当前 top30 名单、
                 当日双边换手与累计双边换手、换仓次数与缺数天数。
                 名单口径 = ``predictions.consensus`` 前 30（与 ``predicted_cost.basket``
                 同一份名单），换仓点 = 每个自然月/自然季的**首个观测日**落盘。
                 只观测：不改评分、不改 ``predicted_cost``、不改 ``forward_score`` 的
                 纸面结算口径，也不改任何默认策略；**不进内容哈希**（见 ``_hash_body``），
                 否则补录旧日期会让已写行的哈希变值。

行业中性观测列（q-427，``observational_only=true``）::

    neutral_observational  行业中性打分对照名单：生产 consensus 前 30 vs
                           行业内正态分位重排前 30，含 overlap_vs_production。
                           只观测：不改 predictions、不进 predicted_cost、
                           不参与 forward_score 的纸面收益；旧行无此键，哈希不变。
                           实现见 ``pipeline/neutral_observational.py``。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from time import monotonic as _monotonic, sleep as _sleep
from typing import Any, Sequence

from pipeline.amv_gate import B1_STRATEGIES
from pipeline.neutral_observational import build_neutral_observation, hash_view

SHANGHAI = timezone(timedelta(hours=8))

# ── Daily snapshot ledger layout ──────────────────────────────────────────────
LEDGER_DIRNAME = "forward_ledger"
LEDGER_FILENAME = "daily_snapshots.json"
_SCHEMA_VERSION = 1

#: 损坏行校验必备字段（冻结接口约定，勿删减）。
REQUIRED_FIELDS = (
    "trade_date",
    "predicted_at",
    "factor_snapshot_version",
    "model_fingerprint",
    "run_id",
    "backfill",
)

#: 模型权重制品相对 data_dir 的位置（不存在则记 None，不报错）。
ML_FACTOR_DIR_REL = Path("models") / "ml_factor"
LORA_ADAPTER_DIR_REL = Path("models") / "qwen_tuning" / "qwen35_4b_lora"

# ── 成本预估字段（q-219）：q-205 的事件级分母与 1% 固定口径并排 ────────────────
#: q-180 平方根冲击系数：10bp @ 10% 参与率。
COST_K_BP = 31.62
#: q-180 固定成本：佣金 3 + 1 tick 10.62 + 印花 5。
COST_FIXED_BP = 18.62
#: 名义单日参与率（1% 档），event_m 档把它乘上 m。
COST_BETA_NOMINAL = 0.01
#: ADV20 窗口；与 q-192 一致，**只用 trade_date 之前的 20 个有效成交额**（不含当日）。
COST_ADV20_WINDOW = 20
#: 换算成 bp 时用的**单次调仓**换手锚（q-180 报告的单次双边换手中位数，不是本期预测）。
COST_TURN_ANCHORS = {"unit": 1.0, "quarterly_median": 1.88, "monthly_median": 1.93}
COST_ANCHOR_SOURCE = (
    "q-180（reports/impact_nonlinear_2026.md）单次双边换手中位数：季度 1.88 / 月度 1.93；"
    "unit=1.0 为归一化基准。三者都是历史值，不是本期换手预测"
)
COST_SCHEMA = "cost_band_v1"
#: 成本篮子上限：与 q-180/q-192 的 top30 篮子对齐，只取 consensus 前 30 名。
COST_BASKET_MAX = 30
COST_BASKET_RULE = "consensus 排名前 30（与 q-180/q-192 top30 篮子对齐）；不足 30 用全部"
#: 成本篮子的来源字段名：与 ``predictions.consensus``（打分篮子）并排标注，别混为一谈。
COST_BASKET_SOURCE = "predictions.consensus"
#: 成本字段按「当日收盘数据」算：15:00 收盘后可得，早于快照 21:00 数据截止。
COST_DATA_CUTOFF_LOCAL = "21:00+08:00"

# ── 调仓频率双档观测（q-472）：月度 / 季度两套纸面组合并排 ────────────────────
CADENCE_SCHEMA = "cadence_obs_v1"
#: 观测篮子与成本篮子同口径：consensus 前 30。
CADENCE_TOP_N = COST_BASKET_MAX
#: (代号, 中文标签, 换仓规则说明)。顺序即落盘顺序，月前季后。
CADENCE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("monthly", "月度", "自然月首个观测日落盘时换仓，月内其余日子持有不动"),
    ("quarterly", "季度", "自然季首个观测日落盘时换仓，季内其余日子持有不动"),
)
CADENCE_TURNOVER_CALIBER = (
    "双边：当日名单变更的买入只数 + 卖出只数，除以变更前名单只数；"
    "30 只全换一遍 = 2.0（与 q-180 单次双边换手 1.88/1.93 同一量纲）"
)


def _candidate(signal: dict, strategy: str) -> dict:
    detail = signal.get('signals', [{}])[0] if signal.get('signals') else {}
    return {
        'code': str(signal.get('code', '')),
        'name': str(signal.get('name', '')),
        'strategy': strategy,
        'close': detail.get('close'),
        'category': detail.get('category'),
        'reasons': detail.get('reasons', []),
    }


def record_b1_observation(ctx, raw_b1_results: dict) -> Path:
    """Write one immutable observation file and return its path."""
    timing = ctx.stats.get('amv_timing', {})
    active = timing.get('status') == 'validated' and timing.get('allow_new_entries') is True
    candidates = [
        _candidate(signal, strategy)
        for strategy, signals in raw_b1_results.items()
        if strategy in B1_STRATEGIES
        for signal in signals
    ]
    now = datetime.now()
    state = 'eligible' if active and candidates else ('suppressed_by_amv' if candidates else 'no_b1_signal')
    record = {
        'observed_at': now.isoformat(timespec='seconds'),
        'observation_type': 'paper_signal_only',
        'state': state,
        'theoretical_fill': 'next executable trading-session open',
        'amv_timing': timing,
        'b1_candidates': candidates,
        'disclaimer': 'No broker order, fill, holding, or realised return is recorded here.',
    }
    output_dir = Path(ctx.data.data_dir) / 'reports' / 'forward_observations'
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'b1_{now.strftime("%Y-%m-%d_%H%M%S_%f")}.json'
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return output


# ═════════════════════════════════════════════════════════════════════════════
# Daily snapshot ledger
# ═════════════════════════════════════════════════════════════════════════════


class LedgerHashMismatchError(AssertionError):
    """Replayed record recomputed to a different content hash than what was written."""


class LedgerFileCorruptError(RuntimeError):
    """台账整文件无法解析为 JSON（与单行损坏不同：整文件损坏无法在不丢证据的前提下续跑）。"""


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_data_dir(data_dir: Any = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    # 与 DataContext 默认 "data" 一致：相对仓库根目录解析。
    return _root() / "data"


def ledger_path(data_dir: Any = None) -> Path:
    """Absolute path of the daily snapshot ledger file."""
    return _resolve_data_dir(data_dir) / "reports" / LEDGER_DIRNAME / LEDGER_FILENAME


def _canonical_dumps(obj: Any) -> str:
    """Stable serialisation for hashing: sorted keys, compact separators."""
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str,
    )


def _sha256_short(raw: bytes, n: int = 12) -> str:
    return hashlib.sha256(raw).hexdigest()[:n]


def _hash_body(record: dict) -> dict:
    """Fields covered by the content hash (excludes write metadata and the hash itself)."""
    body = {
        "trade_date": record.get("trade_date"),
        "source_archive": record.get("source_archive"),
        "input_summary": record.get("input_summary"),
        "predictions": record.get("predictions"),
        "amv_timing": record.get("amv_timing"),
        "factor_snapshot_version": record.get("factor_snapshot_version"),
        "data_cutoff": record.get("data_cutoff"),
        "model_fingerprint": record.get("model_fingerprint"),
    }
    # q-219 追加字段：只有真的写了才进哈希正文。旧记录没有这个键，哈希保持原值，
    # verify_daily_snapshot 才能继续通过历史行。
    if "predicted_cost" in record:
        body["predicted_cost"] = record.get("predicted_cost")
    # q-427 观测列同理：只哈希名单本体（hash_view），不哈希本机路径，
    # 旧记录无此键 → 哈希保持原值。
    if "neutral_observational" in record:
        body["neutral_observational"] = hash_view(record.get("neutral_observational"))
    # q-472 的 ``cadence_obs`` **刻意不进哈希**：它由台账历史逐日推演而来，补录/追加
    # 一条旧日期记录就会让已写行的重算值变掉，把 verify_daily_snapshot 判成哈希不一致。
    # 观测列可随时用 build_cadence_observation 重算核对，不需要哈希兜底。
    return body


def _content_hash(body: dict) -> str:
    return hashlib.sha256(_canonical_dumps(body).encode("utf-8")).hexdigest()


def _archive_skip_reason(archive: Path) -> str:
    """归档不能当生产来源的原因；空串表示可用。

    ``pipeline/pipeline.py`` 在 ``SELECTION_SKIP_GUARDS=1`` 或 ``synthetic_data``
    时会跳过数据质量与 AMV 门禁，并把 ``stats.guards_skipped=True`` 写进归档。
    这类归档的候选池是夹具、不是全市场：2026-12-04 实测夹具
    ``valid=38 / consensus=1``，同日生产归档 ``valid=4984 / consensus=132``。
    只按目录名取最新，就会把「1 只夹具票」当成整天的前瞻名单（台账 #1 正是如此）。
    """
    try:
        payload = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — 读不出按不可用，不赌它是生产
        return f"unreadable: {type(exc).__name__}"
    stats = payload.get("stats") or {}
    if stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or meta.get("synthetic") is True:
        return "synthetic"
    return ""


def scan_source_archives(
    selections_dir: Path, trade_date: str,
) -> tuple[list[Path], list[tuple[str, str]]]:
    """当日归档按目录名倒序扫描 → ``(生产归档列表, [(被跳过的目录名, 原因)])``。"""
    if not selections_dir.exists():
        return [], []
    prefix = f"{trade_date}_"
    candidates = sorted(
        (p for p in selections_dir.iterdir()
         if p.is_dir() and p.name.startswith(prefix) and (p / "selection.json").exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    production: list[Path] = []
    skipped: list[tuple[str, str]] = []
    for p in candidates:
        reason = _archive_skip_reason(p)
        if reason:
            skipped.append((p.name, reason))
        else:
            production.append(p)
    return production, skipped


def find_source_archive(selections_dir: Path, trade_date: str) -> Path | None:
    """Latest **production** selection archive for ``trade_date``.

    夹具/离线归档（``stats.guards_skipped``）不参与选择——它们的候选池不是全市场，
    写进台账会把当日前瞻名单缩成几只（见 ``_archive_skip_reason``）。
    """
    production, _ = scan_source_archives(selections_dir, trade_date)
    return production[0] if production else None


def _clean_consensus(item: dict, rank: int) -> dict:
    return {
        "rank": rank,
        "code": str(item.get("code", "")),
        "name": str(item.get("name", "")),
        "composite_score": item.get("composite_score"),
        "strategies": list(item.get("strategies") or item.get("source_strategies") or []),
        "macd_status": item.get("macd_status"),
        "strongest_signal": item.get("strongest_signal"),
        "industry": item.get("industry"),
        "resonance": item.get("resonance"),
    }


def _clean_matched(item: dict) -> dict:
    return {
        "code": item.get("stock_code") or item.get("code"),
        "name": item.get("stock_name") or item.get("name"),
        "strategy": item.get("strategy"),
        "category": item.get("category"),
        "close": item.get("close"),
        "similarity_score": item.get("similarity_score"),
        "matched_case": item.get("matched_case"),
    }


def _latest_artifact(directory: Path, suffix: str) -> Path | None:
    if not directory.exists():
        return None
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix == suffix]
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime)
    return files[-1]


def _model_descriptors(data_dir: Path) -> dict[str, Any]:
    """快照记录时点可见的模型权重/版本描述符；制品缺失记 None，不抛错。"""
    ml_pt = _latest_artifact(data_dir / ML_FACTOR_DIR_REL, ".pt")
    ml_factor: dict[str, Any] = None
    if ml_pt is not None:
        raw = ml_pt.read_bytes()
        ml_factor = {
            "file": ml_pt.name,
            "size": ml_pt.stat().st_size,
            "mtime": datetime.fromtimestamp(ml_pt.stat().st_mtime, SHANGHAI)
            .isoformat(timespec="seconds"),
            "sha256_12": _sha256_short(raw),
        }

    lora_dir = data_dir / LORA_ADAPTER_DIR_REL
    lora: dict[str, Any] = None
    if lora_dir.is_dir():
        safetensors = lora_dir / "adapter_model.safetensors"
        if safetensors.exists():
            stat = safetensors.stat()
            lora = {
                "dir": lora_dir.name,
                "safetensors_size": stat.st_size,
                "safetensors_mtime": datetime.fromtimestamp(stat.st_mtime, SHANGHAI)
                .isoformat(timespec="seconds"),
            }
    return {"ml_factor": ml_factor, "lora_adapter": lora}


def _build_model_fingerprint(ranking_version: str | None, descriptors: dict[str, Any]) -> dict[str, Any]:
    """模型指纹：排序/因子版本 + 权重制品描述符，短指纹用于幂等键比对。"""
    descriptor = {"ranking_version": ranking_version, "artifacts": descriptors}
    fingerprint = _sha256_short(_canonical_dumps(descriptor).encode("utf-8"))
    return {"fingerprint": fingerprint, **descriptor}


def _validate_trade_date(trade_date: str) -> str:
    try:
        datetime.strptime(trade_date, "%Y-%m-%d")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"trade_date 格式必须为 YYYY-MM-DD: {trade_date!r}") from exc
    return trade_date


def _resolve_backfill(trade_date: str, backfill: bool | int | None) -> int:
    """backfill=1 表示事后补录。

    显式传入时以传入为准；未传入时按「预测生成日 vs 信号日」判定，而不是只跟
    最近已收盘交易日比日期——旧口径下周六补跑周五的记录会因为 trade_date 等于
    latest_completed 而被记成 0，事后补录就这样混进了「真实前瞻」组。

    新口径：只有当天（上海时区）收盘后给当天 trade_date 落盘才算前瞻，
    周末补跑、隔天补跑、漏跑次日找回一律记 1（宁可低估证据，不能高估）。
    """
    if backfill is not None:
        return 1 if backfill else 0
    from utils.trading_calendar import latest_completed_trading_day, shanghai_now
    latest = latest_completed_trading_day().isoformat()
    today = shanghai_now().date().isoformat()
    return 0 if trade_date == latest == today else 1


def _stock_amount_path(code: str, data_dir: Path) -> Path | None:
    """个股日线 CSV 路径：``data/<代码前两位>/<代码>.csv``，找不到再扫一层分片目录。"""
    code = str(code).strip()
    if len(code) != 6 or not code.isdigit():
        return None
    direct = data_dir / code[:2] / f"{code}.csv"
    if direct.exists():
        return direct
    for shard in sorted(data_dir.glob(f"*/{code}.csv")):
        return shard
    return None


def _amount_series(path: Path) -> list[tuple[str, float]]:
    """(日期, 成交额) 逐行，按日期倒序；空值/非正数/非有限值跳过，不补不插值。"""
    rows: list[tuple[str, float]] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                day = str(row.get("date") or "").strip()[:10]
                try:
                    amount = float(row.get("amount"))
                except (TypeError, ValueError):
                    continue
                if day and math.isfinite(amount) and amount > 0:
                    rows.append((day, amount))
    except OSError:
        return []
    rows.sort(key=lambda item: item[0], reverse=True)
    return rows


def basket_liquidity(codes: Sequence[str], trade_date: str, data_dir: Any = None) -> dict[str, Any]:
    """篮子的 ADV20 / 当日成交额与 m=ADV20/当日（q-192 口径，不看当日之前以外的数据）。

    * ADV20 = trade_date **之前** 20 个有效成交额的均值（不含当日，避免偷看当日）；
    * 当日成交额 = trade_date 当天的 amount；
    * 只用满足「ADV20 满 20 日 + 当日有成交额」的票求和，**不做部分补全**：
      任一只票缺当日 amount 或 ADV20 不足 20 日，m 记 None 并标 degraded。
    """
    data_dir = _resolve_data_dir(data_dir)
    adv_total = 0.0
    day_total = 0.0
    n_adv = 0
    n_day = 0
    missing_adv: list[str] = []
    missing_day: list[str] = []
    for code in codes:
        code = str(code).strip()
        path = _stock_amount_path(code, data_dir)
        rows = _amount_series(path) if path is not None else []
        prior = [amount for day, amount in rows if day < trade_date][:COST_ADV20_WINDOW]
        if len(prior) < COST_ADV20_WINDOW:
            missing_adv.append(code)
        else:
            adv_total += sum(prior) / COST_ADV20_WINDOW
            n_adv += 1
        day_amount = next((amount for day, amount in rows if day == trade_date), None)
        if day_amount is None:
            missing_day.append(code)
        else:
            day_total += day_amount
            n_day += 1
    # 任一票缺当日 amount 或 ADV20 不足 20 日 → m 记 None（不做部分补全，缺就标缺）
    m = (
        adv_total / day_total
        if (day_total > 0 and not missing_adv and not missing_day)
        else None
    )
    return {
        "adv20_cny": adv_total if n_adv else None,
        "day_amount_cny": day_total if n_day else None,
        "m_adv_over_day": m,
        "adv20_covered": n_adv,
        "day_amount_covered": n_day,
        "missing_adv20": missing_adv,
        "missing_day_amount": missing_day,
    }


def _cost_bp(turn: float, m: float) -> float:
    """q-180 平方根冲击 + 固定成本；``p = 0.5×turn×beta×m``，冲击只施加在单边成交上。"""
    if turn <= 0:
        return COST_FIXED_BP
    p = 0.5 * turn * COST_BETA_NOMINAL * m
    return COST_FIXED_BP + 0.5 * COST_K_BP * math.sqrt(max(p, 0.0))


def predicted_cost_block(
    codes: Sequence[str],
    trade_date: str,
    data_dir: Any = None,
    computed_at: str | None = None,
) -> dict[str, Any]:
    """快照的 ``predicted_cost``：fixed_1pct 与 event_m 两个口径并排。

    * ``fixed_1pct`` —— q-180 原口径，参与率分母固定 1%（m=1）；
    * ``event_m`` —— q-205 口径，把 m=篮子 ADV20/当日成交额 乘进参与率。

    两个口径都按 q-180 的单次换手锚（1.0 归一化 / 季度 1.88 / 月度 1.93 双边单位）报 bp；
    换手锚是历史参照，不是本期换手预测，所以字段名是 ``cost_bp_by_turn_anchor``。

    ``basket`` 自带 ``codes``（≤30）与 ``rule`` / ``source`` / ``consensus_count``：
    成本篮子只看 consensus 前 30，而 ``predictions.consensus``（打分篮子）是全量，
    两套名单并排落盘，事后才能对账「成本模型漏算了哪些票」（q-297 建议 B）。
    """
    computed_at = computed_at or datetime.now(SHANGHAI).isoformat(timespec="seconds")
    requested = [str(code).strip() for code in codes if str(code).strip()]
    codes = requested[:COST_BASKET_MAX]
    liquidity = basket_liquidity(codes, trade_date, data_dir)
    m = liquidity["m_adv_over_day"]
    degraded_reasons: list[str] = []
    if not codes:
        degraded_reasons.append("basket_empty")
    if liquidity["missing_day_amount"]:
        degraded_reasons.append(
            f"missing_day_amount:{len(liquidity['missing_day_amount'])}只"
            f"({','.join(liquidity['missing_day_amount'][:5])})"
        )
    if liquidity["missing_adv20"]:
        degraded_reasons.append(
            f"missing_adv20:{len(liquidity['missing_adv20'])}只"
            f"({','.join(liquidity['missing_adv20'][:5])})"
        )
    fixed_cost = {name: round(_cost_bp(turn, 1.0), 4) for name, turn in COST_TURN_ANCHORS.items()}
    fixed_drag = {name: round(_cost_bp(turn, 1.0) * turn, 4) for name, turn in COST_TURN_ANCHORS.items()}
    event_cost = (
        {name: round(_cost_bp(turn, m), 4) for name, turn in COST_TURN_ANCHORS.items()}
        if m is not None else None
    )
    event_drag = (
        {name: round(_cost_bp(turn, m) * turn, 4) for name, turn in COST_TURN_ANCHORS.items()}
        if m is not None else None
    )
    diff = (
        {name: round(event_cost[name] - fixed_cost[name], 4) for name in COST_TURN_ANCHORS}
        if event_cost is not None else None
    )
    return {
        "schema": COST_SCHEMA,
        "computed_at": computed_at,
        "trade_date": trade_date,
        "data_cutoff_local": COST_DATA_CUTOFF_LOCAL,
        "basket": {
            "size": len(codes),
            "rule": COST_BASKET_RULE,
            "source": COST_BASKET_SOURCE,
            # 与 predictions.consensus（打分篮子）并排：全量多少只、成本篮子取前几只。
            "consensus_count": len(requested),
            "codes": list(codes),
            "adv20_covered": liquidity["adv20_covered"],
            "day_amount_covered": liquidity["day_amount_covered"],
        },
        "liquidity": {
            "adv20_cny": round(liquidity["adv20_cny"], 2) if liquidity["adv20_cny"] else None,
            "day_amount_cny": round(liquidity["day_amount_cny"], 2) if liquidity["day_amount_cny"] else None,
            "m_adv_over_day": round(m, 6) if m is not None else None,
        },
        "model": {
            "k_bp": COST_K_BP,
            "fixed_bp": COST_FIXED_BP,
            "beta_nominal": COST_BETA_NOMINAL,
            "adv20_window": COST_ADV20_WINDOW,
            "formula": "cost_bp = fixed_bp + 0.5*k_bp*sqrt(0.5*turn*beta_nominal*m)",
            "adv20_definition": "trade_date 之前 20 个有效成交额均值（不含当日）",
        },
        "turn_anchor_source": COST_ANCHOR_SOURCE,
        "calibers": {
            "fixed_1pct": {"m": 1.0, "cost_bp_by_turn_anchor": fixed_cost, "drag_bp_by_turn_anchor": fixed_drag},
            "event_m": (
                {"m": round(m, 6), "cost_bp_by_turn_anchor": event_cost, "drag_bp_by_turn_anchor": event_drag}
                if event_cost is not None else
                {"m": None, "cost_bp_by_turn_anchor": None, "drag_bp_by_turn_anchor": None}
            ),
        },
        "diff_bp_by_turn_anchor": diff,
        "degraded": bool(degraded_reasons),
        "degraded_reason": "；".join(degraded_reasons) if degraded_reasons else None,
    }


def _period_key(day: date, cadence: str) -> tuple[int, int]:
    """换仓周期键：月度=(年,月)，季度=(年,季)。"""
    if cadence == "monthly":
        return day.year, day.month
    return day.year, (day.month - 1) // 3 + 1


def _cadence_basket(consensus: Sequence[dict] | None, top_n: int = CADENCE_TOP_N) -> list[dict]:
    """consensus（按排名）→ 前 ``top_n`` 只的观测名单；重复代码只留第一次出现。"""
    rows: list[dict] = []
    seen: set[str] = set()
    for item in consensus or []:
        code = str(item.get("code", "")).strip()
        if not code or code in seen:
            continue
        seen.add(code)
        rows.append({
            "rank": len(rows) + 1,
            "code": code,
            "name": str(item.get("name", "")),
        })
        if len(rows) >= top_n:
            break
    return rows


def _cadence_history(history: Sequence[dict] | None, trade_date: str) -> list[tuple[str, list[dict]]]:
    """台账历史 → ``trade_date`` 之前、每个交易日只留一份名单的升序序列。

    同一交易日若因模型指纹不同写了多行，按追加顺序取**最后一行**（与幂等键
    ``(trade_date, fingerprint)`` 的语义一致：同日后写的才是当天最终口径）。
    """
    picked: dict[str, dict] = {}
    for record in history or []:
        day = str(record.get("trade_date") or "")
        if not day or day >= trade_date:
            continue
        try:
            date.fromisoformat(day)
        except ValueError:
            continue
        picked[day] = record
    series: list[tuple[str, list[dict]]] = []
    for day in sorted(picked):
        consensus = (picked[day].get("predictions") or {}).get("consensus") or []
        series.append((day, _cadence_basket(consensus)))
    return series


def _simulate_cadence(
    cadence: str,
    label: str,
    rule: str,
    series: Sequence[tuple[str, list[dict]]],
    today_rows: list[dict],
    trade_date: str,
    top_n: int,
) -> dict[str, Any]:
    """单档（月度/季度）纸面组合的逐日推演：只读历史 + 只读当日名单。

    换手口径见 ``CADENCE_TURNOVER_CALIBER``；缺数据日一律记 ``null``，
    不拿 0 冒充「没动」——0 会被误读成「持有且无交易」，而实际是「不知道」。
    """
    held: list[dict] | None = None
    held_codes: list[str] | None = None
    last_period: tuple[int, int] | None = None
    pending_rebalance = False
    inception: str | None = None
    last_reb: str | None = None
    reb_count = 0
    cumulative = 0.0
    covered = 0
    missing_days = 0
    skipped_before_inception = 0
    obs_days = 0
    last_change: dict[str, Any] | None = None
    today_turnover: float | None = None
    today_state: dict[str, Any] = {"rebalanced": False, "note": None, "added": [], "removed": []}
    reasons: list[str] = []

    steps = list(series) + [(trade_date, today_rows)]
    for day, rows in steps:
        obs_days += 1
        codes = [row["code"] for row in rows]
        is_today = day == trade_date
        turnover: float | None = None
        note: str
        rebalanced = False

        if held is None:
            if codes:
                held, held_codes = rows, codes
                inception, last_period = day, _period_key(date.fromisoformat(day), cadence)
                note = "inception"
                # 建仓日没有「上一份名单」，换手不是 0 而是未知
                turnover = None
            else:
                note = "no_predictions_before_inception"
                skipped_before_inception += 1
                if is_today:
                    missing_days += 1
        else:
            period = _period_key(date.fromisoformat(day), cadence)
            if period != last_period:
                last_period = period
                pending_rebalance = True
            if pending_rebalance:
                if codes:
                    prev_codes = held_codes or []
                    prev_set, new_set = set(prev_codes), set(codes)
                    added = [code for code in codes if code not in prev_set]
                    removed = [code for code in prev_codes if code not in new_set]
                    turnover = round(
                        (len(added) + len(removed)) / max(len(prev_codes), 1), 4,
                    )
                    last_change = {
                        "date": day,
                        "added": added,
                        "removed": removed,
                        "turnover_two_sided": turnover,
                    }
                    held, held_codes = rows, codes
                    last_reb = day
                    reb_count += 1
                    pending_rebalance = False
                    rebalanced = True
                    note = "rebalance"
                else:
                    note = "rebalance_without_predictions"
                    missing_days += 1
            else:
                turnover = 0.0
                note = "hold"

        if turnover is not None:
            covered += 1
            cumulative += turnover
        if note in ("rebalance_without_predictions", "no_predictions_before_inception"):
            if "缺当日预测" not in reasons:
                reasons.append("缺当日预测：换手记 null，不按 0 计")

        if is_today:
            today_turnover = turnover
            today_state = {
                "rebalanced": rebalanced,
                "note": note,
                "added": (last_change or {}).get("added", []) if rebalanced else [],
                "removed": (last_change or {}).get("removed", []) if rebalanced else [],
            }

    if missing_days:
        reasons.append(
            f"{missing_days} 个观测日缺名单：累计换手是下界（null 日不计入），不是完整累计"
        )
    if not steps[0][1] and held is None:
        reasons.append("历史无任何可用名单：本档尚未建仓")

    coverage = {
        "days": obs_days,
        "first_date": series[0][0] if series else trade_date,
        "inception_date": inception,
        "last_rebalance_date": last_reb,
        "rebalance_count": reb_count,
        "missing_days": missing_days,
        "skipped_before_inception": skipped_before_inception,
    }
    return {
        "cadence": cadence,
        "label": label,
        "rebalance_rule": rule,
        "top_n": top_n,
        "as_of": trade_date,
        "coverage": coverage,
        "basket": held or [],
        "basket_codes": held_codes or [],
        "turnover_two_sided": {
            "today": today_turnover,
            "cumulative": round(cumulative, 4) if covered else None,
            "covered_days": covered,
            "cumulative_is_lower_bound": bool(missing_days),
            "caliber": CADENCE_TURNOVER_CALIBER,
        },
        "today": today_state,
        "last_change": last_change,
        "degraded": bool(reasons),
        "degraded_reason": "；".join(reasons) or None,
    }


def build_cadence_observation(
    trade_date: str,
    consensus: Sequence[dict] | None,
    history: Sequence[dict] | None = None,
    top_n: int = CADENCE_TOP_N,
) -> dict[str, Any]:
    """``cadence_obs``：月度/季度两套纸面组合的当日名单与双边换手（只观测）。

    纯函数式输入：当日 ``predictions.consensus`` + 台账历史记录（不含当日）。
    同一份输入重跑逐位一致（不含时间戳、不含本机路径）。
    """
    _validate_trade_date(trade_date)
    today_rows = _cadence_basket(consensus, top_n)
    series = _cadence_history(history, trade_date)
    cadences = {
        cadence: _simulate_cadence(
            cadence, label, rule, series, today_rows, trade_date, top_n,
        )
        for cadence, label, rule in CADENCE_SPECS
    }
    reasons: list[str] = []
    if not today_rows:
        reasons.append("today_predictions_empty: 当日无可用预测名单，换手与名单均不可判")
    if not series:
        reasons.append("no_prior_snapshot: 历史无更早台账行，本日只能建仓、无法算换手")
    return {
        "observational_only": True,
        "schema": CADENCE_SCHEMA,
        "purpose": "monthly / quarterly paper rebalance cadence, observation only",
        "trade_date": trade_date,
        "top_n": top_n,
        "source_basis": "predictions.consensus 按排名前 30（与 predicted_cost.basket 同一名单口径）",
        "history": {
            "records": len(series),
            "first_date": series[0][0] if series else None,
            "last_date": series[-1][0] if series else None,
        },
        "cadences": cadences,
        "not_in_content_hash": True,
        "note": "只观测：不改评分 / 成本 / paper 结算口径与默认策略",
        "degraded": bool(reasons),
        "degraded_reason": "；".join(reasons) or None,
    }


# ── selection.json 字段契约（q-568）───────────────────────────────────────────
#: 归档字段契约名：写侧（``pipeline/stages.py::_archive``）与读侧（本文件）共用一套口径。
ARCHIVE_CONTRACT = "selection_v1"
#: 契约字段：forward 记录必须从归档原件抄到这两列，缺失不得静默记 None。
CONTRACT_FIELDS = ("signal_date", "point_in_time_complete")


def resolve_archive_contract(meta: dict, trade_date: str) -> dict[str, Any]:
    """从归档 ``evaluation_metadata`` 解出契约字段，缺失给保守值并标出处（纯函数）。

    q-568 的口径是「不许用 None 冒充抄到了」：

    * ``signal_date`` — 必须是 ``YYYY-MM-DD`` 字符串；缺失或类型不对时退回
      ``trade_date``（``scan_source_archives`` 只挑 ``f"{trade_date}_"`` 前缀的目录，
      目录日期本身即交易日），``signal_date_source=archive_dir_name``；
    * ``point_in_time_complete`` — 只有归档自报 ``True`` 才算数；缺失/非 bool 一律
      ``False``，``point_in_time_complete_source=absent_default_false``。
      宁可写「不完整」，绝不假认证。

    ``problems`` 逐条记缺失原因，落进 ``input_summary["contract"]``，与
    ``scripts/forward_record_field_check.py`` 的 archive-side MISSING 同口径。
    不改写入参（``meta`` 原样保留）。
    """
    problems: list[str] = []
    if not isinstance(meta, dict):
        meta = {}
        problems.append("evaluation_metadata_absent")

    raw_signal = meta.get("signal_date")
    signal_ok = False
    if isinstance(raw_signal, str):
        try:
            datetime.strptime(raw_signal, "%Y-%m-%d")
            signal_ok = True
        except ValueError:
            signal_ok = False
    if signal_ok:
        signal_date, signal_source = raw_signal, "evaluation_metadata"
    else:
        signal_date, signal_source = trade_date, "archive_dir_name"
        problems.append(f"signal_date_missing_or_invalid={raw_signal!r}")

    raw_pit = meta.get("point_in_time_complete")
    if isinstance(raw_pit, bool):
        pit, pit_source = raw_pit, "evaluation_metadata"
    else:
        pit, pit_source = False, "absent_default_false"
        problems.append(f"point_in_time_complete_missing_or_non_bool={raw_pit!r}")

    return {
        "signal_date": signal_date,
        "point_in_time_complete": pit,
        "signal_date_source": signal_source,
        "point_in_time_complete_source": pit_source,
        "problems": problems,
    }


def build_daily_snapshot(
    trade_date: str,
    data_dir: Any = None,
    archive_path: Path | str | None = None,
    backfill: bool | int | None = None,
    with_neutral: bool = True,
    with_cadence: bool = True,
    cadence_history: Sequence[dict] | None = None,
) -> dict:
    """Assemble one immutable daily snapshot record (does not write the ledger).

    Predictions come from the day's latest selection archive.  When no archive
    exists the record is still written with an empty prediction set and an
    explicit ``predictions_status`` flag, so a missing run is visible rather
    than silently faked.

    ``with_neutral`` (q-427) 追加观测列 ``neutral_observational``：行业中性打分
    的对照名单，只观测，不参与评分、不进 predicted_cost、不影响纸面收益。
    """
    _validate_trade_date(trade_date)
    data_dir = _resolve_data_dir(data_dir)
    selections_dir = data_dir / "reports" / "selections"
    production, non_production = scan_source_archives(selections_dir, trade_date)
    if archive_path:
        archive: Path | None = Path(archive_path)
        archive_is_production = Path(archive_path) in production
    else:
        archive = production[0] if production else None
        archive_is_production = archive is not None

    archives_on_date = 0
    if selections_dir.exists():
        archives_on_date = sum(
            1 for p in selections_dir.iterdir()
            if p.is_dir() and p.name.startswith(f"{trade_date}_")
        )

    summary: dict[str, Any] = {
        "valid_candidates": None,
        "signal_date": None,
        "point_in_time_complete": None,
        "contract": None,
        "ranking_version": None,
        "ranking_frozen_on": None,
        "archives_on_date": archives_on_date,
        "production_archives": len(production),
        "non_production_archives": [
            {"name": name, "reason": reason} for name, reason in non_production
        ],
    }
    amv_timing: Any = None
    consensus: list[dict] = []
    matched: list[dict] = []
    archive_name: str | None = None
    predictions_status = "ok"
    archive_generated_at: str | None = None

    if archive is not None:
        archive_name = archive.name
        summary["source_archive_production"] = archive_is_production
        try:
            payload = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
            meta = payload.get("evaluation_metadata") or {}
            stats = payload.get("stats") or {}
            summary["valid_candidates"] = stats.get("valid")
            contract = resolve_archive_contract(meta, trade_date)
            summary["signal_date"] = contract["signal_date"]
            summary["point_in_time_complete"] = contract["point_in_time_complete"]
            summary["contract"] = {
                "name": ARCHIVE_CONTRACT,
                "signal_date_source": contract["signal_date_source"],
                "point_in_time_complete_source": contract["point_in_time_complete_source"],
                "problems": contract["problems"],
            }
            summary["ranking_version"] = meta.get("ranking_version")
            summary["ranking_frozen_on"] = meta.get("ranking_frozen_on")
            archive_generated_at = meta.get("generated_at")
            amv_timing = stats.get("amv_timing")
            consensus = [
                _clean_consensus(it, i + 1)
                for i, it in enumerate(payload.get("consensus") or [])
            ]
            matched = [_clean_matched(it) for it in (payload.get("matched") or [])]
        except Exception as exc:  # noqa: BLE001 — 归档损坏须落盘标注，不得吞掉
            predictions_status = f"archive_unreadable: {type(exc).__name__}: {exc}"
        if not archive_is_production:
            predictions_status = (
                "non_production_archive: 指定归档自报跳过门禁"
                f"（{_archive_skip_reason(archive) or 'unknown'}），不能当生产前瞻"
            )
    else:
        if non_production:
            reasons = "、".join(sorted({reason for _, reason in non_production}))
            predictions_status = (
                f"no_production_archive: 当日 {len(non_production)} 个归档全为夹具/离线运行"
                f"（{reasons}），拒绝当来源"
            )
        else:
            predictions_status = "archive_not_found"

    factor_snapshot_version = summary["ranking_version"]
    model_fingerprint = _build_model_fingerprint(factor_snapshot_version, _model_descriptors(data_dir))
    # 成本预估：用当日篮子（归档的 consensus 名单）与当日收盘数据算，与预测同批落盘。
    predicted_cost = predicted_cost_block(
        [item.get("code") for item in consensus], trade_date, data_dir,
    )

    record: dict[str, Any] = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": _SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "trade_date": trade_date,
        "predicted_at": datetime.now(SHANGHAI).isoformat(timespec="seconds"),
        "factor_snapshot_version": factor_snapshot_version,
        "model_fingerprint": model_fingerprint,
        "data_cutoff": {
            "signal_date": summary["signal_date"],
            "archive_generated_at": archive_generated_at,
            "data_as_of": trade_date,
        },
        "backfill": _resolve_backfill(trade_date, backfill),
        "source_archive": archive_name,
        "predictions_status": predictions_status,
        "input_summary": summary,
        "predictions": {
            "consensus": consensus,
            "matched": matched,
            "consensus_count": len(consensus),
            "matched_count": len(matched),
        },
        "amv_timing": amv_timing,
        "predicted_cost": predicted_cost,
        "disclaimer": "Paper prediction snapshot only; no broker order, fill, holding, or realised return is recorded here.",
    }
    if with_neutral:
        record["neutral_observational"] = build_neutral_observation(consensus, data_dir)
    if with_cadence:
        history = cadence_history
        history_error: str | None = None
        if history is None:
            try:
                history = list_snapshots(data_dir)
            except Exception as exc:  # noqa: BLE001 — 台账读不出只降级观测列，不能阻断落盘
                history = []
                history_error = f"{type(exc).__name__}: {exc}"
        record["cadence_obs"] = build_cadence_observation(trade_date, consensus, history)
        if history_error:
            block = record["cadence_obs"]
            block["history"]["unreadable"] = history_error
            block["degraded"] = True
            block["degraded_reason"] = f"台账历史读不出（{history_error}）：本日换手只能记 null"
    record["content_hash"] = _content_hash(_hash_body(record))
    return record


# ── 旧格式一次性迁移 ──────────────────────────────────────────────────────────


def migrate_legacy(record: dict[str, Any]) -> dict[str, Any]:
    """把旧格式快照记录映射到新 schema（纯函数：不改入参，不臆造版本/指纹）。

    字段映射口径：

    * ``predicted_at``            ← ``captured_at``
    * ``run_id``                  ← ``source_archive``
    * ``data_cutoff.signal_date`` ← ``trade_date``（同值）
    * ``factor_snapshot_version`` ← 归档元数据 ``ranking_version``；读不到时写
      可追溯串 ``legacy:<source_archive>``，不编一个不存在的版本号
    * ``model_fingerprint``       ← legacy 标记指纹 ``legacy-<source_archive>``，
      绝不伪造真实权重指纹
    * ``backfill``                ← 保持原 truthy 语义（``true → 1``），不得翻成 0

    其余字段（``predictions`` / ``amv_timing`` / ``input_summary`` …）逐字保留。
    """
    if not isinstance(record, dict):
        raise TypeError(f"legacy 记录必须是 JSON 对象: {type(record).__name__}")

    source_archive = record.get("source_archive")
    summary = record.get("input_summary") or {}
    ranking_version = summary.get("ranking_version")

    factor_version = ranking_version or f"legacy:{source_archive}"
    fingerprint: dict[str, Any] = {
        "fingerprint": f"legacy-{source_archive}",
        "legacy": True,
        "ranking_version": ranking_version,
    }

    migrated: dict[str, Any] = {**record}
    migrated.update({
        "record_type": record.get("record_type", "daily_forecast_snapshot"),
        "schema_version": record.get("schema_version", _SCHEMA_VERSION),
        "run_id": source_archive,
        "predicted_at": record.get("captured_at"),
        "factor_snapshot_version": factor_version,
        "model_fingerprint": fingerprint,
        "data_cutoff": {
            "signal_date": record.get("trade_date"),
            "archive_generated_at": record.get("captured_at"),
            "data_as_of": record.get("trade_date"),
        },
        "backfill": 1 if record.get("backfill") else 0,
    })
    migrated["content_hash"] = _content_hash(_hash_body(migrated))
    return migrated


# ── 损坏行校验 / 容忍读取 ────────────────────────────────────────────────────


def _record_problems(record: Any) -> str | None:
    """返回损坏原因；None 表示通过校验。

    必备字段必须“键存在”；除时间戳/日期/运行 ID 外，显式 ``None`` 属于
    可接受的降级值（例如归档缺失导致因子版本未知），不按损坏行处理。
    """
    if not isinstance(record, dict):
        return "record 不是 JSON 对象"

    for field in REQUIRED_FIELDS:
        if field not in record:
            return f"缺少必备字段: {field}"

    if not str(record["trade_date"]):
        return "trade_date 为空"
    try:
        datetime.strptime(str(record["trade_date"]), "%Y-%m-%d")
    except ValueError:
        return f"trade_date 格式非法: {record['trade_date']!r}"

    predicted_at = record.get("predicted_at")
    try:
        parsed = datetime.fromisoformat(str(predicted_at))
    except ValueError:
        return f"predicted_at 不是合法 ISO 时间: {predicted_at!r}"
    if parsed.tzinfo is None:
        return "predicted_at 缺少时区信息"

    if not record.get("run_id"):
        return "run_id 为空"

    fingerprint = record.get("model_fingerprint")
    if isinstance(fingerprint, dict) and not fingerprint.get("fingerprint"):
        return "model_fingerprint 缺少 fingerprint 短指纹"

    if record.get("backfill") not in (0, 1, False, True):
        return f"backfill 取值非法: {record.get('backfill')!r}"
    return None


def _load_raw_ledger(path: Path) -> dict:
    if not path.exists():
        return {"version": _SCHEMA_VERSION, "records": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LedgerFileCorruptError(
            f"台账整文件无法解析（非单行损坏，须人工核查后再续跑）: {path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise LedgerFileCorruptError(f"台账根节点不是 JSON 对象: {path}")
    data.setdefault("version", _SCHEMA_VERSION)
    data.setdefault("records", [])
    return data


def _load_ledger(path: Path) -> dict:
    """读取台账：有效行进 ``records``，损坏行进 ``_corrupt_records``（不持久化）。"""
    data = _load_raw_ledger(path)
    valid: list[dict] = []
    corrupt: list[dict] = []
    for index, raw in enumerate(data.get("records") or []):
        problem = _record_problems(raw)
        if problem is None:
            valid.append(raw)
        else:
            corrupt.append({"index": index, "reason": problem, "raw": raw})
    data["records"] = valid
    data["_corrupt_records"] = corrupt
    return data


#: 台账跨进程写锁的最长等待（q-854）。落盘器单次 record 通常 <2s，
#: 120s 足够覆盖两进程同时 record 的排队；等不到就抛 TimeoutError，不静默丢写。
LEDGER_LOCK_TIMEOUT_SECONDS = 120.0


@contextmanager
def _ledger_write_lock(path: Path, timeout: float = LEDGER_LOCK_TIMEOUT_SECONDS):
    """同一台账文件的跨进程互斥锁（q-854）：Windows 走 msvcrt，POSIX 走 flock。

    ``record_daily_snapshot`` 是「读台账 → 判重 → 整文件重写」，两个进程同时进来时
    两边都能在对方写盘前读到「没有这条」，各自 append 后互相覆盖，且**两边都自报 written**。
    锁文件与台账同目录（``daily_snapshots.json.lock``），只锁那一个字节，不锁数据文件本身。
    """
    lock_path = path.with_name(path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a+b")
    try:
        _acquire_handle_lock(handle, timeout)
        try:
            yield
        finally:
            _release_handle_lock(handle)
    finally:
        handle.close()


def _acquire_handle_lock(handle, timeout: float) -> None:
    deadline = _monotonic() + max(0.0, float(timeout))
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if _monotonic() >= deadline:
                    raise TimeoutError(
                        f"台账写锁等待超时（{timeout:.0f}s）：另一进程仍持有 {handle.name}")
                _sleep(0.05)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _release_handle_lock(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass  # 解锁失败不掩盖业务结果；进程退出时句柄关闭即释放


def _save_ledger(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in data.items() if not k.startswith("_")}
    # q-854：临时文件名必须每进程唯一。固定 ``daily_snapshots.json.tmp`` 时，
    # 两个 record 会同时往同一个 tmp 里写、互相截断，最后 os.replace 可能把半截文件扶正。
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".",
                                    suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _is_legacy_record(record: Any) -> bool:
    """未通过新 schema 校验，但带旧格式痕迹（``captured_at`` / ``source_archive``）。"""
    if _record_problems(record) is None:
        return False
    return bool(isinstance(record, dict) and (record.get("captured_at") or record.get("source_archive")))


def migrate_ledger(data_dir: Any = None) -> dict[str, Any]:
    """一次性迁移台账内旧格式记录；幂等：已迁移行不动，极端坏行跳过。

    仅在确有旧行需要迁移时，先把原台账备份为同目录
    ``<ledger 文件名>.bak-<YYYYMMDDHHMMSS>``，再原子写回。

    Returns:
        ``{"migrated", "already_ok", "skipped", "backup"}``。
    """
    path = ledger_path(data_dir)
    data = _load_raw_ledger(path)
    records = data.get("records") or []

    migrated_rows: list[dict] = []
    already_ok = 0
    skipped = 0
    migrated_count = 0

    for raw in records:
        if _record_problems(raw) is None:
            already_ok += 1
            migrated_rows.append(raw)
            continue
        if _is_legacy_record(raw):
            migrated_rows.append(migrate_legacy(raw))
            migrated_count += 1
        else:
            skipped += 1
            migrated_rows.append(raw)

    summary: dict[str, Any] = {
        "migrated": migrated_count,
        "already_ok": already_ok,
        "skipped": skipped,
        "backup": None,
    }
    if migrated_count == 0:
        return summary

    backup: Path | None = None
    if path.exists():
        backup = path.with_name(
            path.name + f".bak-{datetime.now(SHANGHAI).strftime('%Y%m%d_%H%M%S')}"
        )
        shutil.copy2(path, backup)

    data["records"] = migrated_rows
    _save_ledger(path, data)
    summary["backup"] = str(backup) if backup else None
    return summary


def list_snapshots(data_dir: Any = None) -> list[dict]:
    """All valid stored snapshot records, in append order."""
    path = ledger_path(data_dir)
    if not path.exists():
        return []
    return list(_load_ledger(path).get("records", []))


def list_corrupt_records(data_dir: Any = None) -> list[dict]:
    """损坏行清单（索引 / 原因 / 原始内容）；整文件损坏时抛 LedgerFileCorruptError。"""
    path = ledger_path(data_dir)
    if not path.exists():
        return []
    return list(_load_ledger(path).get("_corrupt_records", []))


def forward_eligible(record: dict[str, Any]) -> bool:
    """一条记录能不能算「真实前瞻」（A 级证据只认这一组）。

    三条同时成立才算：``backfill=0``、``predicted_at`` 的日期不晚于 ``trade_date``
    （当日收盘后落盘是前瞻，隔天补跑就是补录）、引用的归档生成日也不晚于
    ``trade_date``（缺该字段的老记录不因此被否，但时间戳缺失一律按「不是前瞻」）。

    宁可低估证据，不能高估：``backfill`` 标记写错了也蒙不过这一关。
    """
    if record.get("backfill", 0) != 0:
        return False
    trade_date = str(record.get("trade_date") or "")
    predicted_at = str(record.get("predicted_at") or "")
    try:
        if date.fromisoformat(predicted_at[:10]) > date.fromisoformat(trade_date):
            return False
    except ValueError:
        return False

    generated = str((record.get("data_cutoff") or {}).get("archive_generated_at") or "")
    if generated:
        try:
            if date.fromisoformat(generated[:10]) > date.fromisoformat(trade_date):
                return False
        except ValueError:
            return False
    return True


def split_records(records: list[dict]) -> dict[str, list[dict]]:
    """把台账记录拆成三组：真实前瞻 / 事后补录 / 标签异常。

    ``mislabelled`` 指 ``backfill=0`` 但时间戳不满足前瞻条件的记录（典型是隔天
    补跑却把 backfill 写成 0）。旧行原样保留，只在统计口径里单列，供人工核查。
    统计绩效时只应取 ``forward``。
    """
    forward: list[dict] = []
    backfill: list[dict] = []
    mislabelled: list[dict] = []
    for record in records:
        if record.get("backfill", 0) != 0:
            backfill.append(record)
        elif forward_eligible(record):
            forward.append(record)
        else:
            mislabelled.append(record)
    return {"forward": forward, "backfill": backfill, "mislabelled": mislabelled}


def _fingerprint_of(record: dict) -> str | None:
    fp = record.get("model_fingerprint")
    return fp.get("fingerprint") if isinstance(fp, dict) else None


# ── 当日落盘下闸（q-257）─────────────────────────────────────────────────────
#: 当日选股归档的生成时刻：22:30 的每日链从这里开始写当天行。
GATE_OPEN_TIME = time(22, 30)
#: 16:00 收盘后日线已更新，但归档还没生成——早于这一刻不应写「今天」。
GATE_CLOSE_TIME = time(16, 0)


class LedgerWriteGateError(RuntimeError):
    """当日快照在 22:30 下闸前被请求写入（当日归档尚未生成，写进去会被幂等键钉死）。"""

    def __init__(self, trade_date: str, reason: str):
        self.trade_date = trade_date
        super().__init__(reason)


def _gate_now() -> datetime:
    """下闸用的当前时刻；单测 monkeypatch 这一个入口即可冻结时钟。"""
    from utils.trading_calendar import shanghai_now
    return shanghai_now()


def _is_trading_day_or_false(day: date) -> bool:
    """今天是否交易日；日历未覆盖等无法判定时按「否」处理，不把门禁变成新的写入阻断。"""
    from utils.trading_calendar import is_trading_day
    try:
        return bool(is_trading_day(day))
    except Exception:  # noqa: BLE001 — 未知年份只是判定不了，不是数据错误
        return False


def write_gate_reason(trade_date: str, now: datetime | None = None) -> str | None:
    """当日快照该不该被下闸拦下：返回拒写原因，``None`` 表示放行。

    只挡一种情况：``trade_date`` 是今天、今天是交易日、且现在落在
    ``[16:00, 22:30)``。其余（补录、周末、22:30 之后、16:00 之前）一律放行。
    """
    moment = now or _gate_now()
    moment = (
        moment.replace(tzinfo=SHANGHAI) if moment.tzinfo is None
        else moment.astimezone(SHANGHAI)
    )
    today = moment.date().isoformat()
    if str(trade_date) != today:
        return None
    if not _is_trading_day_or_false(moment.date()):
        return None
    if GATE_CLOSE_TIME <= moment.time() < GATE_OPEN_TIME:
        return (
            f"{trade_date} 的当日快照在 22:30 下闸前不得落盘（当前 {moment.strftime('%H:%M:%S')}）："
            "16:00 收盘后日线已更新、但当日选股归档要到 22:30 才生成；"
            "此时写当天行会拼出 archive_not_found 的空记录，并被幂等键"
            " (trade_date, model_fingerprint) 钉死，22:30 的真实记录只会判 already_present，"
            "PASS 链 / FAIL 审计随之失真"
        )
    return None


def backfill_gate_reason(trade_date: str, backfill: Any, now: datetime | None = None) -> str | None:
    """当日不接受 backfill≠0 的写入：要补历史就把 ``trade_date`` 指到那一天。

    2026-12-07 事故（q-257）：06:57 往当天写了一条 ``backfill=1 / archive_not_found``
    的空记录，把「当日有没有有效前瞻」判成「有」，22:35 的自动补跑直接不触发，
    首条 ``backfill=0`` 的验收也被它挡在后面。当日行的唯一真源必须是 22:30 的
    每日链，其它来源想写就得借 ``allow_today_backfill=True`` 显式开口子并留痕。
    """
    if backfill in (None, False, 0, "0", ""):
        return None
    moment = now or _gate_now()
    moment = (
        moment.replace(tzinfo=SHANGHAI) if moment.tzinfo is None
        else moment.astimezone(SHANGHAI)
    )
    if str(trade_date) != moment.date().isoformat():
        return None
    if not _is_trading_day_or_false(moment.date()):
        return None   # 非交易日没有 22:30 每日链，当天补录不构成「把没有写成有」
    return (
        f"{trade_date} 是今天，不接受 backfill={backfill} 的写入：当日行只能由 22:30 "
        "每日链以 backfill=0 落盘（否则会把「当日无有效前瞻」误判成「已有」）。"
        "补历史请把 --date 指到那一天"
    )


def record_daily_snapshot(
    trade_date: str | None = None,
    data_dir: Any = None,
    archive_path: Path | str | None = None,
    backfill: bool | int | None = None,
    allow_today_backfill: bool = False,
    with_neutral: bool = True,
) -> tuple[Path, dict, bool]:
    """Append today's snapshot for ``trade_date``; idempotent per (day, model).

    Returns ``(ledger_path, record, created)``.  ``created`` is ``False`` when
    an existing record for that day + model was kept (append-only: no
    overwrite, no duplicate row).  Raises :class:`LedgerWriteGateError` when
    ``trade_date`` is today and the 16:00–22:30 write gate is still closed.
    """
    if trade_date is None:
        from utils.trading_calendar import latest_completed_trading_day
        trade_date = latest_completed_trading_day().isoformat()
    _validate_trade_date(trade_date)

    # 下闸先于 build：16:00-22:30 写当天行会把空记录钉死在幂等键上（q-257）。
    gate = write_gate_reason(trade_date)
    if gate:
        raise LedgerWriteGateError(trade_date, gate)
    # 当日 backfill 锁：06:57 那条 backfill=1 的空记录就是把「有」写在了「没有」上（q-257）。
    bf_gate = backfill_gate_reason(trade_date, backfill)
    if bf_gate and not allow_today_backfill:
        raise LedgerWriteGateError(trade_date, bf_gate)

    path = ledger_path(data_dir)
    ledger = _load_ledger(path)

    candidate = build_daily_snapshot(
        trade_date, data_dir=data_dir,
        archive_path=archive_path, backfill=backfill, with_neutral=with_neutral,
        cadence_history=ledger["records"],
    )
    candidate_fp = _fingerprint_of(candidate)

    # q-854：判重与写入必须在同一把跨进程锁内完成。build 放锁外（它最慢、且只读），
    # 锁内重新读台账再判一次：并发的第二个进程会看到第一进程刚写的行，按 already_present
    # 返回，而不是两边都 append、后写覆盖先写却都自报 written。
    with _ledger_write_lock(path):
        ledger = _load_ledger(path)
        existing = next(
            (r for r in ledger["records"]
             if r.get("trade_date") == trade_date and _fingerprint_of(r) == candidate_fp),
            None,
        )
        if existing is not None:
            return path, existing, False

        ledger["records"].append(candidate)
        _save_ledger(path, ledger)
    return path, candidate, True


def verify_daily_snapshot(trade_date: str | None = None, data_dir: Any = None) -> list[dict]:
    """Replay stored record(s) for ``trade_date`` and recompute their hash.

    Raises :class:`LedgerHashMismatchError` on any mismatch, ``FileNotFoundError``
    when the ledger is absent, ``KeyError`` when the date has no record.
    Corrupt rows for other dates are skipped rather than failing the batch.
    """
    if trade_date is None:
        from utils.trading_calendar import latest_completed_trading_day
        trade_date = latest_completed_trading_day().isoformat()

    path = ledger_path(data_dir)
    if not path.exists():
        raise FileNotFoundError(f"forward ledger 不存在: {path}")

    records = [r for r in _load_ledger(path)["records"] if r.get("trade_date") == trade_date]
    if not records:
        raise KeyError(f"forward ledger 中无 {trade_date} 的记录")

    for record in records:
        expected = record.get("content_hash")
        actual = _content_hash(_hash_body(record))
        if expected != actual:
            raise LedgerHashMismatchError(
                f"{trade_date} 哈希不一致: 写入={expected} 重算={actual} "
                f"(source_archive={record.get('source_archive')})"
            )
    return records
