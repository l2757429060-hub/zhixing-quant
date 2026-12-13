"""公告/研报文本因子：LLM 结构化抽取 → 衰减打分 → IC 评估 → 回测。

只做“文本事件 → 每日分数”的离线特征，不让模型直接选股。抽取结果落
SQLite 缓存，同一公告、同一模型只调用一次本地 LLM。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from factor_discovery.evaluator import (
    DEFAULT_FORWARD_DAYS,
    DEFAULT_MIN_IC,
    DEFAULT_MIN_DAYS,
    DEFAULT_TEST,
    DEFAULT_TRAIN,
    DEFAULT_VAL,
    _segment_stats,
    _z_threshold,
    load_universe,
)
from factor_discovery.factor_backtest import load_factor_panel, run_factor_backtest
from strategy.alpha_search import evaluate_ic
from utils.llm_client import LLMClient, LLMError, parse_json_object

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = PROJECT_ROOT / "data" / "reports" / "factor_discovery" / "text_events.sqlite"
PROMPT_VERSION = "v1"

EVENT_TYPES = {
    "buyback", "shareholder_increase", "shareholder_decrease",
    "earnings_forecast", "major_contract", "dividend", "suspension", "other",
}

EXTRACTION_SYSTEM_PROMPT = """你是 A 股公告信息抽取器。只输出一个 JSON 对象，不要解释、不要 Markdown。
字段：
event_type: buyback/shareholder_increase/shareholder_decrease/earnings_forecast/major_contract/dividend/suspension/other
direction: 利好=1，利空=-1，无法判断=0
strength: 0 到 1，事件力度（金额/比例/超预期程度）
confidence: 0 到 1，抽取置信度
amount_yuan: 金额（元），没有就 null
ratio_pct: 比例（百分比数值，如 2.5 表示 2.5%），没有就 null
horizon_days: 影响期限（天），默认 20
summary: 30 字以内中文摘要
不要编造公告里没有的数字。"""

EXTRACTION_PROMPT = """公告标题：{title}
公告日期：{ann_date}
公告正文：
{text}

请抽取事件并输出 JSON。"""


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def validate_event(payload: dict[str, Any]) -> dict[str, Any]:
    """清洗模型输出，非法枚举回落到 other，数值统一夹到合理区间。"""
    if not isinstance(payload, dict):
        raise ValueError("抽取结果不是 JSON 对象")
    if "event" in payload and isinstance(payload["event"], dict):
        payload = payload["event"]
    event_type = str(payload.get("event_type") or "other").lower()
    if event_type not in EVENT_TYPES:
        event_type = "other"
    try:
        direction = int(payload.get("direction", 0))
    except (TypeError, ValueError):
        direction = 0
    if direction not in (-1, 0, 1):
        direction = 0

    def _optional_number(key: str) -> float | None:
        value = payload.get(key)
        if value in (None, "", "null"):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    return {
        "event_type": event_type,
        "direction": direction,
        "strength": round(_clamp(payload.get("strength"), 0, 1, 0.5), 3),
        "confidence": round(_clamp(payload.get("confidence"), 0, 1, 0.5), 3),
        "amount_yuan": _optional_number("amount_yuan"),
        "ratio_pct": _optional_number("ratio_pct"),
        "horizon_days": int(_clamp(payload.get("horizon_days"), 1, 120, 20)),
        "summary": str(payload.get("summary") or "")[:80],
    }


def event_score(event: dict[str, Any]) -> float:
    return round(
        int(event.get("direction", 0))
        * float(event.get("strength", 0))
        * float(event.get("confidence", 0)),
        4,
    )


class AnnouncementExtractor:
    def __init__(
        self,
        client: LLMClient | None = None,
        *,
        cache_path: str | Path | None = None,
        max_tokens: int = 400,
        task: str | None = None,
    ):
        if client is None:
            from qwen_tuning.integration import enabled, client_for
            if enabled(task or "announcement_extract"):
                client = client_for(task or "announcement_extract")
        self.client = client or LLMClient()
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE
        self.max_tokens = max_tokens

    def _key(self, record: dict[str, Any]) -> str:
        text = str(record.get("text") or "")[:3000]
        raw = (
            f"{record.get('code', '')}|{record.get('ann_date', '')}|"
            f"{record.get('title', '')}|{text}|{self.client.model}|{PROMPT_VERSION}"
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _connect(self) -> sqlite3.Connection:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.cache_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS extractions ("
            "key TEXT PRIMARY KEY, payload TEXT, model TEXT, created_at TEXT)"
        )
        return conn

    def _read(self, key: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT payload FROM extractions WHERE key = ?", (key,)
                ).fetchone()
            return json.loads(row[0]) if row else None
        except (sqlite3.Error, json.JSONDecodeError):
            return None
        finally:
            conn.close()

    def _write(self, key: str, payload: dict[str, Any]) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO extractions VALUES (?, ?, ?, ?)",
                    (
                        key, json.dumps(payload, ensure_ascii=False),
                        self.client.model, datetime.now().isoformat(timespec="seconds"),
                    ),
                )
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def extract_record(self, record: dict[str, Any]) -> dict[str, Any]:
        key = self._key(record)
        payload = self._read(key)
        if payload is None:
            text = str(record.get("text") or "")[:3000]
            prompt = EXTRACTION_PROMPT.format(
                title=str(record.get("title") or "")[:100],
                ann_date=str(record.get("ann_date") or ""),
                text=text,
            )
            response = self.client.chat(
                prompt,
                system=EXTRACTION_SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=self.max_tokens,
                json_object=True,
            )
            try:
                payload = validate_event(parse_json_object(response.content))
            except (LLMError, ValueError):
                # 本地小模型偶尔会多写一句解释；低温重试一次，仍失败则抛出
                response = self.client.chat(
                    prompt + "\n只输出一个 JSON 对象，不要任何解释或 Markdown。",
                    system=EXTRACTION_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_tokens=self.max_tokens,
                    json_object=True,
                )
                payload = validate_event(parse_json_object(response.content))
            self._write(key, payload)

        return {
            "code": str(record.get("code") or "").zfill(6),
            "ann_date": str(record.get("ann_date") or ""),
            "title": str(record.get("title") or ""),
            "event": payload,
            "score": event_score(payload),
            "model": self.client.model,
        }

    def extract_file(
        self,
        path: str | Path,
        *,
        out: str | Path | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """读取 JSONL（code/ann_date/title/text），逐条抽取并写回 JSONL。"""
        records: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if limit:
            records = records[:limit]

        events: list[dict[str, Any]] = []
        errors: list[str] = []
        for index, record in enumerate(records, 1):
            try:
                events.append(self.extract_record(record))
            except (LLMError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{record.get('code', '')} {record.get('ann_date', '')}: {exc}")
            if index % 20 == 0:
                print(f"  已处理 {index}/{len(records)}，成功 {len(events)}，失败 {len(errors)}")

        if out:
            out_path = Path(out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                for event in events:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
        if errors:
            print(f"[警告] {len(errors)} 条抽取失败，首条: {errors[0]}")
        return events


def load_events(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def build_text_panel(
    events: Sequence[dict[str, Any]],
    price_panel: pd.DataFrame,
    *,
    decay_days: int = 20,
    window_days: int | None = None,
) -> pd.DataFrame:
    """把事件按指数衰减铺到逐股日线上；同一天多个事件分数相加。"""
    if decay_days < 1:
        raise ValueError("decay_days 必须 >= 1")
    window = window_days or decay_days * 4
    frame = price_panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["code"] = frame["code"].astype(str).str.zfill(6)
    frame["factor"] = 0.0

    grouped_events: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for event in events:
        code = str(event.get("code") or "").zfill(6)
        if not code:
            continue
        event_date = pd.to_datetime(event.get("ann_date"), errors="coerce")
        if pd.isna(event_date):
            continue
        try:
            score = float(event.get("score", 0))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(score) or score == 0:
            continue
        grouped_events.setdefault(code, []).append((event_date.normalize(), score))

    for code, group in frame.groupby("code", sort=False):
        events_for_code = grouped_events.get(code)
        if not events_for_code:
            continue
        dates = group["date"].to_numpy(dtype="datetime64[ns]")
        values = np.zeros(len(group), dtype=float)
        for event_date, score in events_for_code:
            delta = (dates - np.datetime64(event_date, "ns")).astype("timedelta64[D]").astype(int)
            mask = (delta >= 0) & (delta <= window)
            values[mask] += score * np.exp(-delta[mask] / decay_days)
        frame.loc[group.index, "factor"] = values
    return frame


class PanelFactor:
    """把 long 面板包装成 evaluate_ic 需要的逐股 alpha 对象。"""

    def __init__(self, panel: pd.DataFrame, value_col: str = "factor"):
        frame = panel[["date", "code", value_col]].copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame["code"] = frame["code"].astype(str).str.zfill(6)
        self.values: dict[str, pd.Series] = {}
        for code, group in frame.groupby("code"):
            series = pd.Series(
                pd.to_numeric(group[value_col], errors="coerce").to_numpy(),
                index=group["date"],
            )
            self.values[code] = series[~series.index.duplicated(keep="last")]

    def eval(self, df: pd.DataFrame):
        code = df.attrs.get("code")
        if code is None or str(code).zfill(6) not in self.values:
            return np.full(len(df), np.nan)
        dates = pd.to_datetime(df["date"]).dt.normalize()
        return self.values[str(code).zfill(6)].reindex(dates).to_numpy(dtype=float)


def evaluate_text_panel(
    panel: pd.DataFrame,
    *,
    codes: Iterable[str] | None = None,
    train: tuple[str, str] = DEFAULT_TRAIN,
    val: tuple[str, str] = DEFAULT_VAL,
    test: tuple[str, str] = DEFAULT_TEST,
    forward_days: int = DEFAULT_FORWARD_DAYS,
    min_ic: float = DEFAULT_MIN_IC,
    min_days: int = DEFAULT_MIN_DAYS,
    data_dir: str = "data",
) -> dict[str, Any]:
    universe = sorted(set(str(c).zfill(6) for c in codes)) if codes else sorted(
        set(panel["code"].astype(str).str.zfill(6))
    )
    if not universe:
        raise ValueError("面板里没有股票")

    factor = PanelFactor(panel)
    segments = {
        label: _segment_stats(
            evaluate_ic(
                factor,
                universe,
                *span,
                forward_days=forward_days,
                n_stocks=len(universe),
                data_dir=data_dir,
            )
        )
        for label, span in (("train", train), ("val", val), ("test", test))
    }
    train_ic = float(segments["train"]["mean_ic"])
    direction = 1 if train_ic >= 0 else -1
    for label in ("train", "val", "test"):
        segments[label]["ic_adj"] = round(direction * segments[label]["mean_ic"], 5)
        segments[label]["t_stat"] = round(direction * segments[label]["t_stat"], 3)

    reasons: list[str] = []
    if segments["train"]["status"] != "ok":
        reasons.append("训练段样本不足")
    if abs(train_ic) < min_ic:
        reasons.append(f"|训练IC|={abs(train_ic):.3f} < {min_ic}")
    if segments["train"]["n"] < min_days:
        reasons.append(f"训练段有效天数={segments['train']['n']} < {min_days}")
    z_threshold = _z_threshold(1)
    if abs(segments["train"]["t_stat"]) < z_threshold:
        reasons.append(f"训练t={segments['train']['t_stat']:.2f} < 阈值{z_threshold:.2f}")
    if segments["val"]["status"] != "ok":
        reasons.append("验证段样本不足")
    elif segments["val"]["ic_adj"] <= 0:
        reasons.append("验证段方向不一致")

    return {
        "n_trials": 1,
        "z_threshold": round(z_threshold, 3),
        "universe_size": len(universe),
        "forward_days": forward_days,
        "train": list(train),
        "val": list(val),
        "test": list(test),
        "results": [{
            "name": "text_event_score",
            "expression": "text_event_score",
            "direction": direction,
            "train": segments["train"],
            "val": segments["val"],
            "test": segments["test"],
            "eligible": not reasons,
            "reason": "；".join(reasons) if reasons else "通过训练/验证门禁",
        }],
    }


def run_text_backtest(
    events: Sequence[dict[str, Any]],
    *,
    start: str,
    end: str,
    stocks: int = 120,
    top_n: int = 20,
    rebalance: str = "monthly",
    decay_days: int = 20,
    data_dir: str = "data",
    codes: Sequence[str] | None = None,
) -> dict[str, Any]:
    universe = list(codes) if codes else load_universe(stocks, data_dir)
    panel_start = min(start, DEFAULT_TRAIN[0])
    panel_end = max(end, DEFAULT_TEST[1])
    price_panel = load_factor_panel("1", universe, panel_start, panel_end, data_dir=data_dir)
    text_panel = build_text_panel(events, price_panel, decay_days=decay_days)
    evaluation = evaluate_text_panel(
        text_panel,
        codes=universe,
        data_dir=data_dir,
    )
    backtest = run_factor_backtest(
        name="text_event_score",
        panel=text_panel,
        direction=int(evaluation["results"][0]["direction"]),
        start=start,
        end=end,
        top_n=top_n,
        stocks=len(universe),
        rebalance=rebalance,
        data_dir=data_dir,
        codes=universe,
    )
    return {"evaluation": evaluation, "backtest": backtest, "decay_days": decay_days}


__all__ = [
    "AnnouncementExtractor",
    "PanelFactor",
    "build_text_panel",
    "evaluate_text_panel",
    "event_score",
    "load_events",
    "run_text_backtest",
    "validate_event",
]
